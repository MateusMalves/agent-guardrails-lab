# ADR 0001 — Deterministic scripted provider behind an LLM-shaped seam

## Context

An agent demo wired to a paid LLM API cannot run in CI, costs money per
test, and produces non-deterministic results that make guardrail
regressions hard to pin down.

## Decision

The runtime depends on a provider interface with one method,
`decide(task, completed) -> ToolCall | FinalAnswer`. The shipped
implementation, `ScriptedProvider`, is a rule-based planner that extracts
intents (order ids, SKUs, refund/policy requests) from the screened task
and walks them in order. Same input, same trace, every time.

## Consequences

- Guardrails, budgets, approval gates and tracing are tested end to end
  without any model call.
- A real provider (any tool-use LLM API) implements the same method; the
  harness, metrics and API do not change.
- Honest limit: the scripted planner is *not* evidence about real LLM
  behaviour. It proves the runtime and guardrail machinery, not model
  quality. The README states this explicitly.
