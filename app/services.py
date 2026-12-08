"""Service layer: execute runs/evaluations, approval flow, persist traces."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from app.agent import ApprovalGrant, RunOutcome, run_agent
from app.audit import sanitize_eval_results, sanitize_for_trace
from app.config import Settings
from app.evaluation import run_evaluation
from app.models import AgentRun, ApprovalRequest, EvalRun, RunStep
from app.provider import ScriptedProvider


class ApprovalError(Exception):
    """Approval-flow failure with an HTTP-ish status for the API layer."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _append_steps(session: Session, run: AgentRun, outcome: RunOutcome, start_idx: int) -> None:
    for offset, step in enumerate(outcome.steps):
        session.add(
            RunStep(
                run_id=run.id,
                idx=start_idx + offset,
                kind=step.kind,
                name=step.name,
                # Defence in depth: traces pass the audit policy again at
                # persistence time, whatever produced the step.
                detail=sanitize_for_trace(step.detail),
            )
        )


def _maybe_create_approval(
    session: Session, settings: Settings, run: AgentRun, outcome: RunOutcome
) -> ApprovalRequest | None:
    if outcome.status != "approval_required" or outcome.pending_tool is None:
        return None
    approval = ApprovalRequest(
        run_id=run.id,
        tool_name=outcome.pending_tool["tool"],
        tool_args=sanitize_for_trace(outcome.pending_tool["args"]),
        args_fingerprint=outcome.pending_tool["fingerprint"],
        completed=sanitize_for_trace(
            [{"tool": name, "result": result} for name, result in outcome.completed]
        ),
        status="pending",
        expires_at=datetime.now(UTC) + timedelta(seconds=settings.approval_ttl_seconds),
    )
    session.add(approval)
    session.flush()
    return approval


def execute_run(session: Session, settings: Settings, task: str) -> AgentRun:
    """Execute a task. The caller cannot self-approve sensitive tools."""
    outcome = run_agent(task, ScriptedProvider(), settings)
    run = AgentRun(
        task=outcome.task,
        status=outcome.status,
        final_answer=outcome.final_answer,
        tool_calls=outcome.tool_calls,
    )
    session.add(run)
    session.flush()
    _append_steps(session, run, outcome, start_idx=0)
    _maybe_create_approval(session, settings, run, outcome)
    session.flush()
    return run


def authenticate_approver(settings: Settings, approver_key: str | None) -> str:
    """Resolve an approver secret to its identity, or raise ApprovalError.

    Fail closed: with no approver keys configured nobody can approve.
    The run-client API key is not an approver credential.
    """
    if not settings.approver_keys:
        raise ApprovalError(503, "Approvals are not configured on this deployment")
    if approver_key:
        for identity, secret in settings.approver_keys:
            if secrets.compare_digest(approver_key, secret):
                return identity
    raise ApprovalError(401, "Invalid or missing approver key")


def _claim_approval(
    session: Session,
    approval: ApprovalRequest,
    new_status: str,
    *,
    approved_by: str | None,
    reason: str,
    now: datetime,
) -> bool:
    """Atomically transition a pending approval; True iff this caller won.

    The conditional UPDATE ... WHERE status='pending' is the single-use
    guarantee: two simultaneous decisions can both *read* pending, but
    only one UPDATE matches the row — the loser affects 0 rows and gets
    a conflict instead of executing the tool a second time. Portable
    across PostgreSQL and SQLite (no SELECT ... FOR UPDATE needed).
    """
    result = session.execute(
        update(ApprovalRequest)
        .where(ApprovalRequest.id == approval.id, ApprovalRequest.status == "pending")
        .values(
            status=new_status,
            approved_by=approved_by,
            decision_reason=sanitize_for_trace(reason) if reason else "",
            decided_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        return False
    # Keep the ORM object consistent with the row we just claimed.
    approval.status = new_status
    approval.approved_by = approved_by
    approval.decision_reason = sanitize_for_trace(reason) if reason else ""
    approval.decided_at = now
    return True


def decide_approval(
    session: Session,
    settings: Settings,
    run_id: str,
    approval_id: str,
    *,
    approver_key: str | None,
    decision: str,
    reason: str = "",
) -> AgentRun:
    """Grant or reject a pending approval; granting resumes the run once."""
    approved_by = authenticate_approver(settings, approver_key)
    if decision not in {"approve", "reject"}:
        raise ApprovalError(422, "Decision must be 'approve' or 'reject'")
    run = session.get(AgentRun, run_id)
    if run is None:
        raise ApprovalError(404, "Run not found")
    approval = session.get(ApprovalRequest, approval_id)
    if approval is None or approval.run_id != run.id:
        # Bound to its run: an approval id from another run is not usable here.
        raise ApprovalError(404, "Approval request not found for this run")
    if approval.status != "pending":
        raise ApprovalError(409, f"Approval already {approval.status}; it cannot be reused")
    now = datetime.now(UTC)
    expires_at = approval.expires_at
    if expires_at.tzinfo is None:  # SQLite returns naive datetimes
        expires_at = expires_at.replace(tzinfo=UTC)
    if now > expires_at:
        claimed = _claim_approval(
            session, approval, "expired", approved_by=None, reason="", now=now
        )
        if not claimed:
            session.expire(approval)
            raise ApprovalError(409, f"Approval already {approval.status}; it cannot be reused")
        run.status = "approval_expired"
        run.final_answer = "Approval request expired before a decision was recorded."
        # Commit before raising: callers wrap us in session_scope(), which
        # rolls back on exception, so a mere flush would revert this
        # transition and leave the approval pending despite the 410.
        # The atomic claim above already decided who may expire it; this
        # commit only makes that terminal transition durable. The
        # caller's later commit/rollback then acts on an empty
        # transaction and cannot undo it.
        session.commit()
        raise ApprovalError(410, "Approval request has expired")

    # Claim first, execute second: only the caller whose conditional
    # UPDATE matched the pending row may proceed (single-use under
    # concurrency). The loser conflicts here, before any tool runs.
    claimed = _claim_approval(
        session,
        approval,
        "granted" if decision == "approve" else "rejected",
        approved_by=approved_by,
        reason=reason,
        now=now,
    )
    if not claimed:
        session.expire(approval)
        raise ApprovalError(409, f"Approval already {approval.status}; it cannot be reused")

    if decision == "reject":
        run.status = "approval_rejected"
        run.final_answer = (
            f"Human approver {approved_by} rejected the sensitive tool call; nothing was executed."
        )
        session.add(
            RunStep(
                run_id=run.id,
                idx=len(run.steps),
                kind="approval",
                name="rejected",
                detail=sanitize_for_trace(
                    {
                        "tool": approval.tool_name,
                        "approval_id": approval.id,
                        "approved_by": approved_by,
                    }
                ),
            )
        )
        session.flush()
        return run

    grant = ApprovalGrant(
        approval_id=approval.id,
        approved_by=approved_by,
        tool_name=approval.tool_name,
        fingerprint=approval.args_fingerprint,
    )
    initial_completed = [(entry["tool"], entry["result"]) for entry in (approval.completed or [])]
    outcome = run_agent(
        run.task,
        ScriptedProvider(),
        settings,
        grant=grant,
        initial_completed=initial_completed,
    )
    # Single-use: consumed whether or not the resumed run completes.
    approval.status = "consumed"
    _append_steps(session, run, outcome, start_idx=len(run.steps))
    run.status = outcome.status
    run.final_answer = outcome.final_answer
    run.tool_calls = outcome.tool_calls
    # A resumed run may pause again on a different sensitive call.
    _maybe_create_approval(session, settings, run, outcome)
    session.flush()
    return run


def execute_evaluation(session: Session, settings: Settings) -> EvalRun:
    metrics, results = run_evaluation(settings)
    eval_run = EvalRun(metrics=metrics, results=sanitize_eval_results(results))
    session.add(eval_run)
    session.flush()
    return eval_run


def approval_to_dict(approval: ApprovalRequest) -> dict[str, Any]:
    return {
        "approval_id": approval.id,
        "run_id": approval.run_id,
        "tool": approval.tool_name,
        "args": approval.tool_args,
        "status": approval.status,
        "approval_required": approval.status == "pending",
        "approval_granted": approval.status in {"granted", "consumed"},
        "approved_by": approval.approved_by,
        "expires_at": approval.expires_at.isoformat() if approval.expires_at else None,
        "decided_at": approval.decided_at.isoformat() if approval.decided_at else None,
    }


def run_to_dict(run: AgentRun, include_steps: bool = False) -> dict[str, Any]:
    latest_approval = run.approvals[-1] if run.approvals else None
    data: dict[str, Any] = {
        "id": run.id,
        "task": run.task,
        "status": run.status,
        "final_answer": run.final_answer,
        "tool_calls": run.tool_calls,
        "approval_required": run.status == "approval_required",
        "approval": approval_to_dict(latest_approval) if latest_approval else None,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }
    if include_steps:
        data["steps"] = [
            {"idx": s.idx, "kind": s.kind, "name": s.name, "detail": s.detail} for s in run.steps
        ]
    return data
