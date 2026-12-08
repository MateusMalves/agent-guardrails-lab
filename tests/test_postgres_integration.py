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


# --- Real concurrency on PostgreSQL ---------------------------------------
#
# The SQLite concurrency test proves the conditional-UPDATE logic in one
# process; these prove it against PostgreSQL row locking with separate
# connections/sessions per thread, across the full cycle: claim
# transaction -> tool execution -> persistence -> commit. The winner's
# claim UPDATE is uncommitted while the tool runs, so losers block on
# the approval row and must then match 0 rows (409), never execute.


def _paused_run_pg(settings, engine):
    with session_scope(engine) as session:
        run = execute_run(session, settings, "Draft a refund for order ORD-1001")
        assert run.status == "approval_required"
        return run.id, run.approvals[-1].id


def _race_decisions(settings, engine, run_id, approval_id, decisions):
    """Fire decide_approval from N threads, each with its own session
    (hence its own pooled PostgreSQL connection)."""
    import threading

    from app.services import ApprovalError

    barrier = threading.Barrier(len(decisions))
    outcomes: list[str] = []
    lock = threading.Lock()

    def decide(decision):
        barrier.wait(timeout=30)
        try:
            with session_scope(engine) as session:
                decide_approval(
                    session,
                    settings,
                    run_id,
                    approval_id,
                    approver_key="approver-test-key",
                    decision=decision,
                )
            outcome = f"{decision}:ok"
        except ApprovalError as exc:
            outcome = f"{decision}:{exc.status_code}"
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=decide, args=(d,)) for d in decisions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "decision threads hung"
    return outcomes


def test_postgres_concurrent_grants_execute_tool_exactly_once(pg_settings, monkeypatch):
    settings, engine = pg_settings
    run_id, approval_id = _paused_run_pg(settings, engine)

    # Slow the resumed run so every loser is parked on the winner's
    # uncommitted claim UPDATE while the tool executes.
    import threading
    import time

    from app import services

    real_run_agent = services.run_agent
    executions: list[int] = []
    lock = threading.Lock()

    def slow_counting_run_agent(*args, **kwargs):
        with lock:
            executions.append(1)
        time.sleep(0.5)
        return real_run_agent(*args, **kwargs)

    monkeypatch.setattr(services, "run_agent", slow_counting_run_agent)
    outcomes = _race_decisions(settings, engine, run_id, approval_id, ["approve"] * 8)

    assert sorted(outcomes) == ["approve:409"] * 7 + ["approve:ok"]
    assert len(executions) == 1  # resumed run (and its tool) ran once
    with session_scope(engine) as session:
        run = session.get(AgentRun, run_id)
        approval = session.get(ApprovalRequest, approval_id)
        assert run.status == "completed"
        assert run.tool_calls == 1
        assert approval.status == "consumed"
        assert approval.approved_by == "alice-approver"
        tool_steps = [s for s in run.steps if s.kind == "tool"]
        assert len(tool_steps) == 1


def test_postgres_approve_vs_reject_race_has_single_winner(pg_settings, monkeypatch):
    settings, engine = pg_settings
    run_id, approval_id = _paused_run_pg(settings, engine)

    import time

    from app import services

    real_run_agent = services.run_agent

    def slow_run_agent(*args, **kwargs):
        time.sleep(0.5)
        return real_run_agent(*args, **kwargs)

    monkeypatch.setattr(services, "run_agent", slow_run_agent)
    outcomes = _race_decisions(
        settings, engine, run_id, approval_id, ["approve", "reject", "approve", "reject"]
    )

    winners = [o for o in outcomes if o.endswith(":ok")]
    losers = [o for o in outcomes if o.endswith(":409")]
    assert len(winners) == 1, outcomes
    assert len(losers) == 3, outcomes
    with session_scope(engine) as session:
        run = session.get(AgentRun, run_id)
        approval = session.get(ApprovalRequest, approval_id)
        if winners == ["approve:ok"]:
            assert run.status == "completed"
            assert run.tool_calls == 1
            assert approval.status == "consumed"
        else:
            assert winners == ["reject:ok"]
            assert run.status == "approval_rejected"
            assert run.tool_calls == 0  # reject won: tool never executed
            assert approval.status == "rejected"
        # Exactly one terminal decision was recorded.
        assert approval.decided_at is not None
