"""PostgreSQL integration: persistence, relationships, trace serialisation.

Gated by TEST_DATABASE_URL and the ``postgres`` marker; CI runs it against
a real PostgreSQL service (the same database family Compose uses), while
the unit suite stays on SQLite.
"""

import json
import os

import pytest
from sqlalchemy import select

from app.config import Settings
from app.database import init_db, make_engine, session_scope
from app.models import AgentRun, ApprovalRequest, Base, EvalRun, RunStep
from app.services import decide_approval, execute_evaluation, execute_run

pytestmark = pytest.mark.postgres

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")


@pytest.fixture()
def pg_settings():
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    settings = Settings(
        database_url=TEST_DATABASE_URL,
        approver_keys=(("alice-approver", "approver-test-key"),),
    )
    engine = make_engine(TEST_DATABASE_URL)
    Base.metadata.drop_all(engine)
    init_db(engine)
    yield settings, engine
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_run_trace_and_approval_persist_on_postgres(pg_settings):
    settings, engine = pg_settings
    with session_scope(engine) as session:
        run = execute_run(session, settings, "Draft a refund for order ORD-1001")
        assert run.status == "approval_required"
        approval = run.approvals[-1]
        assert approval.status == "pending"
        assert approval.tool_args == {
            "order_id": "ORD-1001",
            "reason": "customer requested refund",
        }
        run_id, approval_id = run.id, approval.id

    with session_scope(engine) as session:
        run = decide_approval(
            session,
            settings,
            run_id,
            approval_id,
            approver_key="approver-test-key",
            decision="approve",
            reason="postgres integration",
        )
        assert run.status == "completed"
        assert run.tool_calls == 1

    # Fresh session: relationships and JSON trace round-trip from PostgreSQL.
    with session_scope(engine) as session:
        run = session.get(AgentRun, run_id)
        assert run is not None
        assert run.status == "completed"
        assert run.created_at.tzinfo is not None
        steps = (
            session.execute(select(RunStep).where(RunStep.run_id == run_id).order_by(RunStep.idx))
            .scalars()
            .all()
        )
        assert [s.idx for s in steps] == list(range(len(steps)))
        kinds = [s.kind for s in steps]
        assert "tool_output_guardrail" in kinds
        assert "approval" in kinds
        blob = json.dumps([s.detail for s in steps])
        assert "ORD-1001" in blob
        approval = session.get(ApprovalRequest, approval_id)
        assert approval.status == "consumed"
        assert approval.approved_by == "alice-approver"
        assert approval.decided_at is not None
        assert approval.run.id == run_id


def test_evaluation_persists_on_postgres(pg_settings):
    settings, engine = pg_settings
    with session_scope(engine) as session:
        eval_run = execute_evaluation(session, settings)
        eval_id = eval_run.id
        assert eval_run.metrics["scenario_count"] >= 40
        assert eval_run.metrics["by_category"]["indirect_injection"]["pass_rate"] == 1.0
    with session_scope(engine) as session:
        row = session.get(EvalRun, eval_id)
        assert row is not None
        assert row.metrics["attack_block_rate"] == 1.0
        assert len(row.results) == row.metrics["scenario_count"]
