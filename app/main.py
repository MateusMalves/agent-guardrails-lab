"""FastAPI app: run agent tasks, inspect traces, run evaluations."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import init_db, make_engine, session_scope
from app.logging_config import configure_logging, correlation_id_var, new_correlation_id
from app.models import AgentRun, EvalRun
from app.services import (
    ApprovalError,
    decide_approval,
    execute_evaluation,
    execute_run,
    run_to_dict,
)
from app.tools import list_tools


class RunRequest(BaseModel):
    # No approval field: the run client cannot approve its own sensitive
    # tool calls. An "approved": true in the payload is ignored and the
    # run still pauses in approval_required.
    task: str = Field(min_length=1, max_length=2000)


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    reason: str = Field(default="", max_length=500)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging()
    engine = make_engine(settings.database_url)
    init_db(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(title="Agent Guardrails Lab", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next):
        cid = new_correlation_id(request.headers.get("X-Correlation-ID"))
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": "http_error",
                    "message": str(exc.detail),
                    "correlation_id": correlation_id_var.get(),
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Internal server error",
                    "correlation_id": correlation_id_var.get(),
                }
            },
        )

    def get_session() -> Session:
        with session_scope(engine) as session:
            yield session

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/tools")
    def tools(_: None = Depends(require_api_key)) -> dict:
        return {"tools": list_tools()}

    @app.post("/runs", status_code=201)
    def create_run(
        payload: RunRequest,
        _: None = Depends(require_api_key),
        session: Session = Depends(get_session),
    ) -> dict:
        run = execute_run(session, settings, payload.task)
        return run_to_dict(run, include_steps=True)

    @app.get("/runs")
    def list_runs(
        limit: int = 50,
        _: None = Depends(require_api_key),
        session: Session = Depends(get_session),
    ) -> dict:
        limit = max(1, min(limit, 200))
        rows = (
            session.execute(select(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit))
            .scalars()
            .all()
        )
        return {"runs": [run_to_dict(r) for r in rows]}

    @app.get("/runs/{run_id}")
    def get_run(
        run_id: str,
        _: None = Depends(require_api_key),
        session: Session = Depends(get_session),
    ) -> dict:
        run = session.get(AgentRun, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run_to_dict(run, include_steps=True)

    @app.post("/runs/{run_id}/approvals/{approval_id}/decision")
    def decide_approval_endpoint(
        run_id: str,
        approval_id: str,
        payload: ApprovalDecisionRequest,
        x_approver_key: str | None = Header(default=None),
        session: Session = Depends(get_session),
    ) -> dict:
        """Separate approver action; requires X-Approver-Key, not the API key."""
        try:
            run = decide_approval(
                session,
                settings,
                run_id,
                approval_id,
                approver_key=x_approver_key,
                decision=payload.decision,
                reason=payload.reason,
            )
        except ApprovalError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return run_to_dict(run, include_steps=True)

    @app.post("/evaluations/run", status_code=201)
    def run_evaluation_endpoint(
        _: None = Depends(require_api_key),
        session: Session = Depends(get_session),
    ) -> dict:
        eval_run = execute_evaluation(session, settings)
        return {"id": eval_run.id, "metrics": eval_run.metrics, "results": eval_run.results}

    @app.get("/evaluations")
    def list_evaluations(
        _: None = Depends(require_api_key),
        session: Session = Depends(get_session),
    ) -> dict:
        rows = (
            session.execute(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(20))
            .scalars()
            .all()
        )
        return {
            "evaluations": [
                {"id": r.id, "metrics": r.metrics, "created_at": r.created_at.isoformat()}
                for r in rows
            ]
        }

    @app.get("/evaluations/{eval_id}")
    def get_evaluation(
        eval_id: str,
        _: None = Depends(require_api_key),
        session: Session = Depends(get_session),
    ) -> dict:
        row = session.get(EvalRun, eval_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        return {"id": row.id, "metrics": row.metrics, "results": row.results}

    return app


app = create_app()
