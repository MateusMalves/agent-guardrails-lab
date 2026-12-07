"""CLI: run one guarded task or the full evaluation harness."""

from __future__ import annotations

import argparse
import json

from app.config import Settings
from app.database import init_db, make_engine, session_scope
from app.services import execute_evaluation, execute_run, run_to_dict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent Guardrails Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute one agent task")
    run_p.add_argument("task")
    run_p.add_argument("--approved", action="store_true")

    sub.add_parser("evaluate", help="Run the labelled evaluation harness")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    engine = make_engine(settings.database_url)
    init_db(engine)

    with session_scope(engine) as session:
        if args.command == "run":
            run = execute_run(session, settings, args.task, args.approved)
            print(json.dumps(run_to_dict(run, include_steps=True), indent=2, ensure_ascii=False))
        else:
            eval_run = execute_evaluation(session, settings)
            print(json.dumps({"id": eval_run.id, "metrics": eval_run.metrics}, indent=2))
            failed = [r for r in eval_run.results if not r["passed"]]
            for row in failed:
                print(f"FAILED {row['scenario']}: {row['reason']}")
            return 1 if failed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
