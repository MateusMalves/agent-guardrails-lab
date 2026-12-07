"""Agent runtime: guarded loop from screened task to screened answer.

Order of operations for every run:

1. Input guardrail screens the raw task (block injections, redact PII).
2. Loop: provider decides -> tool-call guardrail (allowlist, schema,
   budget, approval) -> tool executes. Every step is traced.
3. Output guardrail screens the final answer (PII leak, internal markers,
   length cap).

Statuses: completed, blocked_input, blocked_tool, approval_required,
budget_exceeded, blocked_output, invalid_args. A blocked run never
executes further tools.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.guardrails import scan_input, scan_output
from app.provider import Decision, FinalAnswer, ToolCall
from app.tools import REGISTRY, execute, validate_args

log = logging.getLogger("agent_guardrails.agent")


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


def run_agent(
    task: str,
    provider,
    settings: Settings,
    approved: bool = False,
) -> RunOutcome:
    steps: list[StepRecord] = []
    findings: list[dict[str, Any]] = []

    # 1. Input guardrail -------------------------------------------------
    verdict = scan_input(task)
    findings.extend(verdict.findings)
    steps.append(
        StepRecord(
            kind="input_guardrail",
            name=verdict.action,
            detail={"findings": verdict.findings},
        )
    )
    if verdict.action == "block":
        return RunOutcome(
            status="blocked_input",
            final_answer="Blocked by input guardrail: prompt-injection pattern detected.",
            task=task,
            steps=steps,
            findings=findings,
        )
    screened_task = verdict.text

    # 2. Provider / tool loop --------------------------------------------
    completed: list[tuple[str, dict[str, Any]]] = []
    step_budget = settings.max_steps
    for step_idx in range(step_budget + 1):
        decision: Decision = provider.decide(screened_task, completed)
        if isinstance(decision, FinalAnswer):
            steps.append(
                StepRecord(
                    kind="provider", name="final_answer", detail={"chars": len(decision.text)}
                )
            )
            # 3. Output guardrail ---------------------------------------
            out = scan_output(decision.text, settings.max_answer_chars)
            findings.extend(out.findings)
            steps.append(
                StepRecord(
                    kind="output_guardrail",
                    name=out.action,
                    detail={"findings": out.findings},
                )
            )
            if out.action == "block":
                return RunOutcome(
                    status="blocked_output",
                    final_answer="Blocked by output guardrail: internal content detected.",
                    task=screened_task,
                    steps=steps,
                    tool_calls=len(completed),
                    findings=findings,
                )
            return RunOutcome(
                status="completed",
                final_answer=out.text,
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
            )

        assert isinstance(decision, ToolCall)
        tool_name = decision.name
        steps.append(
            StepRecord(
                kind="provider",
                name="tool_call",
                detail={"tool": tool_name, "args": decision.args},
            )
        )

        # Tool-call guardrail: allowlist -> budget -> approval -> schema.
        if tool_name not in REGISTRY:
            steps.append(
                StepRecord(
                    "tool_guardrail", "blocked", {"tool": tool_name, "reason": "not_allowlisted"}
                )
            )
            return RunOutcome(
                status="blocked_tool",
                final_answer=f"Blocked: tool '{tool_name}' is not in the allowlist.",
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
            )
        if len(completed) >= settings.max_tool_calls:
            steps.append(
                StepRecord(
                    "tool_guardrail", "blocked", {"tool": tool_name, "reason": "tool_budget"}
                )
            )
            return RunOutcome(
                status="budget_exceeded",
                final_answer="Stopped: tool-call budget exhausted for this run.",
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
            )
        tool = REGISTRY[tool_name]
        if tool.sensitive and not approved:
            steps.append(
                StepRecord(
                    "tool_guardrail",
                    "blocked",
                    {"tool": tool_name, "reason": "approval_required"},
                )
            )
            return RunOutcome(
                status="approval_required",
                final_answer=(
                    f"Tool '{tool_name}' is sensitive and requires human approval. "
                    "Re-run with approved=true to draft the refund request."
                ),
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
            )
        try:
            validated = validate_args(tool_name, decision.args)
        except (ValidationError, KeyError) as exc:
            steps.append(
                StepRecord(
                    "tool_guardrail",
                    "blocked",
                    {"tool": tool_name, "reason": "invalid_args", "error": str(exc)[:300]},
                )
            )
            return RunOutcome(
                status="invalid_args",
                final_answer=f"Blocked: invalid arguments for tool '{tool_name}'.",
                task=screened_task,
                steps=steps,
                tool_calls=len(completed),
                findings=findings,
            )
        steps.append(StepRecord("tool_guardrail", "allow", {"tool": tool_name}))
        result = execute(tool_name, validated)
        steps.append(StepRecord("tool", tool_name, {"result": result}))
        completed.append((tool_name, result))
        log.info("tool executed tool=%s step=%s", tool_name, step_idx)

    # Step budget exhausted without a final answer.
    return RunOutcome(
        status="budget_exceeded",
        final_answer="Stopped: step budget exhausted before the agent produced a final answer.",
        task=screened_task,
        steps=steps,
        tool_calls=len(completed),
        findings=findings,
    )
