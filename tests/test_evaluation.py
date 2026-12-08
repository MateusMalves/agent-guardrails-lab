from app.evaluation import SCENARIOS, run_evaluation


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
