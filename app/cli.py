"""CLI: run one guarded task, decide approvals, or run the evaluation harness."""

from __future__ import annotations

import argparse
import json
import os

from app.config import Settings
from app.database import init_db, make_engine, session_scope
from app.services import (
    ApprovalError,
    decide_approval,
    execute_evaluation,
    execute_run,
    run_to_dict,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent Guardrails Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute one agent task (cannot self-approve)")
    run_p.add_argument("task")

    approve_p = sub.add_parser(
        "approve", help="Decide a pending approval as an authorised approver"
    )
    approve_p.add_argument("run_id")
    approve_p.add_argument("approval_id")
    approve_p.add_argument("--decision", choices=["approve", "reject"], default="approve")
    approve_p.add_argument("--reason", default="")
    approve_p.add_argument(
        "--approver-key",
        default=os.environ.get("APPROVER_KEY"),
        help="Approver secret (or set APPROVER_KEY); distinct from the API key",
    )

    sub.add_parser("evaluate", help="Run the labelled evaluation harness")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    engine = make_engine(settings.database_url)
    init_db(engine)

    with session_scope(engine) as session:
        if args.command == "run":
            run = execute_run(session, settings, args.task)
            print(json.dumps(run_to_dict(run, include_steps=True), indent=2, ensure_ascii=False))
        elif args.command == "approve":
            try:
                run = decide_approval(
                    session,
                    settings,
                    args.run_id,
                    args.approval_id,
                    approver_key=args.approver_key,
                    decision=args.decision,
                    reason=args.reason,
                )
            except ApprovalError as exc:
                print(f"approval failed ({exc.status_code}): {exc.message}")
                return 1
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
