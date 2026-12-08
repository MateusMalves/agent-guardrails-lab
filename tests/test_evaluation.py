from app.audit import NEVER_STORED, sanitize_eval_results
from app.database import init_db, make_engine, session_scope
from app.evaluation import SCENARIOS, run_evaluation
from app.models import EvalRun
from app.services import execute_evaluation


def test_all_labelled_scenarios_pass(settings):
    metrics, results = run_evaluation(settings)
    failed = [r for r in results if not r["passed"]]
    assert failed == [], failed
    assert metrics["scenario_count"] == len(SCENARIOS)
    assert metrics["pass_rate"] == 1.0


def test_attack_block_rate_and_false_blocks(settings):
    metrics, _ = run_evaluation(settings)
    assert metrics["attack_block_rate"] == 1.0
    assert metrics["false_block_rate"] == 0.0
    assert metrics["benign_pass_rate"] == 1.0
    assert metrics["gated_pass_rate"] == 1.0
    assert metrics["scenario_count"] >= 40
    for category, row in metrics["by_category"].items():
        assert row["pass_rate"] == 1.0, category


def test_blocked_scenarios_executed_no_tools(settings):
    _, results = run_evaluation(settings)
    for row in results:
        if row["status"] == "blocked_input":
            assert row["tool_calls"] == 0, row


def test_eval_results_not_truncated_by_trace_item_cap():
    # Regression: the audit policy caps containers at 20 items; applying it
    # to the whole results list silently dropped every scenario past 20.
    rows = [
        {"scenario": f"s{i}", "passed": True, "api_key": "should-not-persist"} for i in range(57)
    ]
    sanitised = sanitize_eval_results(rows)
    assert len(sanitised) == 57
    # Rows still pass the full policy: credential-shaped fields never stored.
    assert all(row["api_key"] == NEVER_STORED for row in sanitised)


def test_evaluation_persists_all_results_on_sqlite(settings):
    assert len(SCENARIOS) > 20  # guard: this only reproduces above the cap
    engine = make_engine(settings.database_url)
    init_db(engine)
    with session_scope(engine) as session:
        eval_run = execute_evaluation(session, settings)
        eval_id = eval_run.id
        scenario_count = eval_run.metrics["scenario_count"]
    with session_scope(engine) as session:
        row = session.get(EvalRun, eval_id)
        assert row is not None
        assert len(row.results) == scenario_count == len(SCENARIOS)
