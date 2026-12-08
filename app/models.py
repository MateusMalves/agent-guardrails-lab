"""Persistence: agent runs, step traces, approval decisions, eval runs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _uuid() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    task: Mapped[str] = mapped_column(Text, nullable=False)  # post-redaction text
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    # completed | blocked_input | blocked_tool | approval_required |
    # approval_rejected | approval_expired | budget_exceeded |
    # blocked_output | invalid_args
    final_answer: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tool_calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    steps: Mapped[list[RunStep]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="RunStep.idx"
    )
    approvals: Mapped[list[ApprovalRequest]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="ApprovalRequest.created_at"
    )


class RunStep(Base):
    __tablename__ = "run_steps"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), nullable=False, index=True)
    idx: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    # input_guardrail | provider | tool_guardrail | tool | tool_output_guardrail |
    # approval | output_guardrail | final
    name: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    detail: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped[AgentRun] = relationship(back_populates="steps")


class ApprovalRequest(Base):
    """Auditable human-approval decision, bound to one run + one tool call.

    A run that hits a sensitive tool pauses in ``approval_required`` and a
    pending row is created here. Only an authorised approver identity (see
    ``Settings.approver_keys``) can move it to ``granted``/``rejected`` via
    the separate approval endpoint; the run client cannot approve itself.
    A granted approval is single-use: resuming consumes it, and it can
    never authorise a different run or a different tool call (the args
    fingerprint must match). ``tool_args``/``completed`` are the sanitised
    resume snapshot, already passed through the audit data policy.
    """

    __tablename__ = "approval_requests"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), nullable=False, index=True)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_args: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    args_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    completed: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    # pending | granted | rejected | expired | consumed
    approved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped[AgentRun] = relationship(back_populates="approvals")


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    results: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
