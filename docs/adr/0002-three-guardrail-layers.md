# ADR 0002 — Guardrails at input, tool-call, tool-output and output layers

## Context

A single filter at the API edge cannot cover the distinct failure modes
of an agent: hostile instructions in the task, a provider proposing a
dangerous or malformed tool call, and PII leaking in the final answer.

## Decision

Four layers, each with its own policy:

1. **Input** — injection patterns block the run before any tool exists;
   PII is redacted and the run continues (a support ticket quoting a
   customer email is still legitimate work).
2. **Tool-call** — allowlist, pydantic schema validation, per-run
   step/tool budgets, and a human-approval gate for sensitive tools.
3. **Tool-output** — tool results are untrusted data: injection strings
   are quarantined and PII/secrets redacted before the provider sees
   them (indirect injection; see ADR 0004).
4. **Output** — internal-marker leaks block; PII leaks are redacted;
   overlong answers are truncated.

Every verdict is written to the run trace with its findings.

## Consequences

- False positives are measurable per layer: the evaluation harness
  reports `false_block_rate` on benign scenarios separately from
  `attack_block_rate`.
- Regex/heuristic detectors are deliberately simple and documented as
  such; they are a floor, not a safety proof. A production system would
  add a classifier model and policy engine behind the same verdicts.
