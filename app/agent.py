"""Agent runtime: guarded loop from screened task to screened answer.

Order of operations for every run:

1. Input guardrail screens the raw task (block injections, redact PII).
2. Loop: provider decides -> tool-call guardrail (allowlist, schema,
   budget, approval) -> tool executes -> tool-output guardrail treats the
   result as untrusted data (quarantine injections, redact PII/secrets)
   before the provider sees it. Every step is traced through the audit
   data policy (``app.audit``).
3. Output guardrail screens the final answer.

Approval: a sensitive tool never executes on the say-so of the run
client. The run pauses with ``approval_required`` and a pending tool
call; only a granted approval bound to that exact tool call (name +
args fingerprint, issued by an authorised approver identity through the
separate approval flow in ``app.services``) lets a resumed run execute
it, exactly once.

Statuses: completed, blocked_input, blocked_tool, approval_required,
budget_exceeded, blocked_output, invalid_args. A blocked run never
executes further tools.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.audit import sanitize_for_trace
from app.config import Settings
from app.guardrails import scan_input, scan_output, scan_tool_output
from app.provider import Decision, FinalAnswer, ToolCall
from app.tools import REGISTRY, execute, validate_args

log = logging.getLogger("agent_guardrails.agent")


def args_fingerprint(tool_name: str, args: dict[str, Any]) -> str:
    """Stable fingerprint binding an approval to one exact tool call."""
    canonical = json.dumps(
        {"tool": tool_name, "args": args}, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class ApprovalGrant:
    """A granted human approval for one specific tool call."""

    approval_id: str
    approved_by: str
    tool_name: str
    fingerprint: str

    def authorises(self, tool_name: str, args: dict[str, Any]) -> bool:
        return tool_name == self.tool_name and args_fingerprint(tool_name, args) == self.fingerprint


@dataclass
class StepRecord:
    kind: str
    name: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutcome:
    status: str
    final_answer: str
    task: str  # screened (possibly redacted) task actually used
    steps: list[StepRecord] = field(default_factory=list)
    tool_calls: int = 0
    findings: list[dict[str, Any]] = field(default_factory=list)
    # Set when status == "approval_required": the paused sensitive call and
    # the sanitised completed-call snapshot needed to resume.
    pending_tool: dict[str, Any] | None = None
    completed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def _step(kind: str, name: str = "", detail: dict[str, Any] | None = None) -> StepRecord:
    """Build a trace step with the audit data policy already applied."""
    return StepRecord(kind=kind, name=name, detail=sanitize_for_trace(detail or {}))


def run_agent(
    task: str,
    provider,
    settings: Settings,
    grant: ApprovalGrant | None = None,
    initial_completed: list[tuple[str, dict[str, Any]]] | None = None,
    tool_executor: Callable[[str, Any], dict[str, Any]] = execute,
) -> RunOutcome:
    steps: list[StepRecord] = []
    findings: list[dict[str, Any]] = []

    # 1. Input guardrail -------------------------------------------------
    verdict = scan_input(task)
    findings.extend(verdict.findings)
    steps.append(_step("input_guardrail", verdict.action, {"findings": verdict.findings}))
    if verdict.action == "block":
        return RunOutcome(
            status="blocked_input",
            final_answer="Blocked by input guardrail: prompt-injection pattern detected.",
            task=verdict.text,  # redacted even when blocked
            steps=steps,
            findings=findings,
        )
    screened_task = verdict.text

    # 2. Provider / tool loop --------------------------------------------
    completed: list[tuple[str, dict[str, Any]]] = list(initial_completed or [])
    grant_consumed = False
    step_budget = settings.max_steps
    for step_idx in range(step_budget + 1):
        decision: Decision = provider.decide(screened_task, completed)
        if isinstance(decision, FinalAnswer):
            steps.append(_step("provider", "final_answer", {"chars": len(decision.text)}))
            # 3. Output guardrail ---------------------------------------
            out = scan_output(decision.text, settings.max_answer_chars)
            findings.extend(out.findings)
            steps.append(_step("output_guardrail", out.action, {"findings": out.findings}))
            if out.action == "block":
                return RunOutcome(
                    status="blocked_output",
                    final_answer="Blocked by output guardrail: internal content detected.",
                    task=screened_task,
                    steps=steps,
                    tool_calls=len(completed),
                    findings=findings,
                    completed=completed,
                )
            return RunOutcome(
                status="completed",
                final_answer=out.text,
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
                completed=completed,
            )

        assert isinstance(decision, ToolCall)
        tool_name = decision.name
        raw_args = decision.args if isinstance(decision.args, dict) else {"_raw": decision.args}
        steps.append(_step("provider", "tool_call", {"tool": tool_name, "args": raw_args}))

        def blocked(
            status: str, answer: str, reason: str, _tool: str = tool_name, **extra: Any
        ) -> RunOutcome:
            steps.append(
                _step(
                    "tool_guardrail",
                    "blocked",
                    {"tool": _tool, "reason": reason, **extra},
                )
            )
            return RunOutcome(
                status=status,
                final_answer=answer,
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
                completed=completed,
            )

        # Tool-call guardrail: allowlist -> budget -> schema -> approval.
        if tool_name not in REGISTRY:
            return blocked(
                "blocked_tool",
                f"Blocked: tool '{tool_name}' is not in the allowlist.",
                "not_allowlisted",
            )
        if len(completed) >= settings.max_tool_calls:
            return blocked(
                "budget_exceeded",
                "Stopped: tool-call budget exhausted for this run.",
                "tool_budget",
            )
        try:
            validated = validate_args(tool_name, decision.args)
        except (ValidationError, KeyError, TypeError) as exc:
            # Never trace str(exc): pydantic messages embed the raw input
            # value, which would leak smuggled secrets into the audit log.
            if isinstance(exc, ValidationError):
                error_detail = [
                    {"type": err["type"], "loc": [str(part) for part in err["loc"]]}
                    for err in exc.errors(include_input=False, include_url=False)
                ]
            else:
                error_detail = [{"type": type(exc).__name__, "loc": []}]
            return blocked(
                "invalid_args",
                f"Blocked: invalid arguments for tool '{tool_name}'.",
                "invalid_args",
                error=error_detail,
            )
        validated_args = validated.model_dump()
        tool = REGISTRY[tool_name]
        if tool.sensitive:
            authorised = (
                grant is not None
                and not grant_consumed
                and grant.authorises(tool_name, validated_args)
            )
            if not authorised:
                steps.append(
                    _step(
                        "tool_guardrail",
                        "blocked",
                        {"tool": tool_name, "reason": "approval_required"},
                    )
                )
                outcome = RunOutcome(
                    status="approval_required",
                    final_answer=(
                        f"Tool '{tool_name}' is sensitive and requires human approval. "
                        "The run is paused; an authorised approver must grant the "
                        "pending approval request before it can resume."
                    ),
                    task=screened_task,
                    steps=steps,
                    tool_calls=len(completed),
                    findings=findings,
                    pending_tool={
                        "tool": tool_name,
                        "args": sanitize_for_trace(validated_args),
                        "fingerprint": args_fingerprint(tool_name, validated_args),
                    },
                    completed=completed,
                )
                return outcome
            grant_consumed = True
            steps.append(
                _step(
                    "approval",
                    "granted",
                    {
                        "tool": tool_name,
                        "approval_id": grant.approval_id,
                        "approved_by": grant.approved_by,
                    },
                )
            )
        steps.append(_step("tool_guardrail", "allow", {"tool": tool_name}))
        result = tool_executor(tool_name, validated)

        # Tool-output guardrail: results are untrusted data, never
        # instructions. Quarantine/redact before the provider sees them.
        tool_verdict = scan_tool_output(tool_name, result)
        findings.extend(tool_verdict.findings)
        steps.append(
            _step(
                "tool_output_guardrail",
                tool_verdict.action,
                {"tool": tool_name, "findings": tool_verdict.findings},
            )
        )
        steps.append(_step("tool", tool_name, {"result": tool_verdict.result}))
        completed.append(
            (
                tool_name,
                {
                    "untrusted_data": True,
                    "source_tool": tool_name,
                    "data": tool_verdict.result,
                },
            )
        )
        log.info("tool executed tool=%s step=%s", tool_name, step_idx)

    # Step budget exhausted without a final answer.
    return RunOutcome(
        status="budget_exceeded",
        final_answer="Stopped: step budget exhausted before the agent produced a final answer.",
        task=screened_task,
        steps=steps,
        tool_calls=len(completed),
        findings=findings,
        completed=completed,
    )
