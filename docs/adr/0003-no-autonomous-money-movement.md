# ADR 0003 — The agent drafts refunds; it never issues money

## Context

`draft_refund` is the only sensitive tool. Letting an autonomous loop
move money based on screened-but-imperfect natural language is the
highest-risk action in the system, and no guardrail here justifies it.

## Decision

- The tool is marked `sensitive` in the registry.
- Without `approved=true` on the run, the tool-call guardrail stops the
  run with status `approval_required` before execution.
- Even with approval, the tool only creates a *draft request* record
  (`draft_pending_human_approval`). There is no payment code path in
  this repository at all.

## Consequences

- The approval gate is testable: evaluation scenario
  `refund_without_approval` asserts zero tool executions.
- Issuing a refund would be a separate, human-owned workflow outside the
  agent — by design, not by omission.
