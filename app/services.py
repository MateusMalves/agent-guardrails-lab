"""Service layer: execute runs/evaluations and persist traces."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.agent import run_agent
from app.config import Settings
from app.evaluation import run_evaluation
from app.models import AgentRun, EvalRun, RunStep
from app.provider import ScriptedProvider


def execute_run(session: Session, settings: Settings, task: str, approved: bool) -> AgentRun:
    outcome = run_agent(task, ScriptedProvider(), settings, approved=approved)
    run = AgentRun(
        task=outcome.task,
        approved=approved,
        status=outcome.status,
        final_answer=outcome.final_answer,
        tool_calls=outcome.tool_calls,
    )
    session.add(run)
    session.flush()
    for idx, step in enumerate(outcome.steps):
        session.add(
            RunStep(
                run_id=run.id,
                idx=idx,
                kind=step.kind,
                name=step.name,
                detail=step.detail,
            )
        )
    session.flush()
    return run


def execute_evaluation(session: Session, settings: Settings) -> EvalRun:
    metrics, results = run_evaluation(settings)
    eval_run = EvalRun(metrics=metrics, results=results)
    session.add(eval_run)
    session.flush()
    return eval_run


def run_to_dict(run: AgentRun, include_steps: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": run.id,
        "task": run.task,
        "approved": run.approved,
        "status": run.status,
        "final_answer": run.final_answer,
        "tool_calls": run.tool_calls,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }
    if include_steps:
        data["steps"] = [
            {"idx": s.idx, "kind": s.kind, "name": s.name, "detail": s.detail} for s in run.steps
        ]
    return data
