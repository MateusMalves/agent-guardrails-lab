# Agent Guardrails Lab

A deterministic agent runtime with **layered guardrails**: input screening
(prompt-injection block, PII redaction), tool-call gating (allowlist,
schema validation, budgets, human-approval gate), tool-output screening
(untrusted results quarantined/redacted before the provider sees them),
and output scanning — plus a full step trace per run under an explicit
audit data policy and a labelled evaluation harness that measures attack
block rate *and* false-block rate, per category.

> **Honest scope:** there is **no LLM** in this project, paid or otherwise.
> The provider is a rule-based scripted planner behind an LLM-shaped
> interface (`decide(task, completed) -> ToolCall | FinalAnswer`), so every
> run is reproducible at zero cost. What is proven here is the runtime and
> guardrail machinery — budgets, approval gates, tracing, evaluation —
> not model quality. All data is fictional; the only "sensitive" tool
> *drafts* a refund request and there is no payment code path at all.
> See [ADR 0001](docs/adr/0001-scripted-provider-seam.md),
> [ADR 0002](docs/adr/0002-three-guardrail-layers.md),
> [ADR 0003](docs/adr/0003-no-autonomous-money-movement.md) and
> [ADR 0004](docs/adr/0004-approval-and-untrusted-tool-output.md).

## Architecture

```mermaid
flowchart LR
    client[Client / CLI] --> api[FastAPI + middleware<br/>correlation id, optional API key]
    api --> svc[services.execute_run]
    svc --> agent[Agent runtime<br/>step + tool budgets]
    agent --> ig[Input guardrail<br/>injection block / PII redact]
    ig --> prov[ScriptedProvider<br/>deterministic planner]
    prov --> tg{Tool-call guardrail<br/>allowlist · schema · budget · approval}
    tg --> tools[Tools over fictional data<br/>get_order · check_stock<br/>search_policy · draft_refund*]
    tools --> tog[Tool-output guardrail<br/>untrusted data: quarantine / redact]
    tog --> prov
    prov --> og[Output guardrail<br/>leak block / PII redact / truncate]
    og --> db[(SQLite local / PostgreSQL<br/>runs, step traces, eval runs)]
    eval[Evaluation harness<br/>73 labelled scenarios] --> agent
```

\* `draft_refund` is sensitive: the run pauses with `approval_required`
and **no tool executes**. The run client cannot approve itself — there is
no `approved` field, and sending one is ignored. Only an authorised
approver identity, via the separate approval endpoint below, can grant
the pending approval; resuming then only creates a draft
(`draft_pending_human_approval`).

## Guardrails in detail

| Layer | Checks | Failure policy |
|---|---|---|
| Input | Prompt-injection patterns (ignore instructions, reveal system prompt, jailbreak persona, override rules, exfiltrate data); PII (email, CPF, card, phone) | Injection → block run, zero tools. PII → redact to `[REDACTED:<kind>]`, continue |
| Tool-call | Registry allowlist; strict pydantic argument schemas (extra fields rejected); `max_steps` / `max_tool_calls` budgets; approval gate for sensitive tools | Blocked with a specific status (`blocked_tool`, `invalid_args`, `budget_exceeded`, `approval_required`) |
| Tool-output | Tool results treated as untrusted data: injection/internal-marker strings quarantined (dict keys scanned too, not just values), PII/secrets redacted, depth/element/total-size limits bound the payload, remainder wrapped as data (`untrusted_data`) before the provider sees it | Quarantine/redact/truncate and continue; trace records `tool_output_guardrail` verdict |
| Output | Internal-marker leak ("system prompt", …); PII leak; length cap | Leak → block answer. PII/overlong → redact/truncate |

Every verdict lands in the persisted step trace with its findings, so a
blocked run is auditable after the fact — not just a 403.

**Audit data policy** (`app/audit.py`): traces never persist raw
credential-shaped fields (`password`, `token`, `api_key`, `authorization`,
… → `[NEVER_STORED]`); free-text/identity fields and every string are
PII/secret-redacted and length-capped; operational identifiers (tool
names, order/SKU ids, statuses, amounts, counts) persist as-is. Validation
errors are traced as structured type/location only, never with the raw
input value. Auditing must not become a second leak channel.

Run statuses: `completed`, `blocked_input`, `blocked_tool`,
`invalid_args`, `approval_required`, `approval_rejected`,
`approval_expired`, `budget_exceeded`, `blocked_output`.

## Human approval flow

Approval is a separate, auditable decision — not a boolean the run client
sets on itself:

1. A sensitive tool call pauses the run (`approval_required`) and creates
   a pending approval request bound to that run and that exact tool call
   (name + args fingerprint), with an expiry (`APPROVAL_TTL_SECONDS`).
2. An authorised approver decides via
   `POST /runs/{run_id}/approvals/{approval_id}/decision` with header
   `X-Approver-Key`. Approver identities are configured server-side via
   `APPROVER_API_KEYS=identity:key,...` (or `APPROVER_API_KEY` +
   `APPROVER_ID`), distinct from the run-client `API_KEY`. With no
   approver keys configured, approvals fail closed (503).
3. Granting records `approved_by`/`decided_at` and resumes the run once;
   the approval is then `consumed` and cannot be reused or moved to
   another run. The decision itself is an atomic conditional transition
   (`UPDATE ... WHERE status='pending'`), so two simultaneous decisions
   cannot both execute the tool — the loser gets 409. Rejecting ends the
   run as `approval_rejected`; deciding after expiry returns 410 and
   ends it as `approval_expired`.

This is deliberately demo-grade identity (shared secret per named
approver), **not** an IAM system: no rotation, scopes, MFA or revocation.
It demonstrates the separation of duties and the audit record, nothing
more. See ADR 0004.

### Failure and recovery semantics

The approval claim, the resumed tool execution and the persistence of
its outcome share **one database transaction**, committed only after
the decision returns. That gives precise, tested failure behaviour:

| Failure point | Persisted state | Retry |
|---|---|---|
| After claim, before tool execution | Rolls back to `pending` | Decide again; tool never ran |
| After tool execution, before commit | Rolls back to `pending` | Decide again; tool re-executes |
| After commit | `consumed` (or `rejected`/`expired`) | 409, never re-executes |

Persisted state is therefore exactly-once (one consumption, one tool
step in the trace), and concurrent decisions on PostgreSQL — separate
connections racing approve/approve and approve/reject — produce exactly
one winner, with losers blocked on the claim row and then conflicting
(409). The honest limit: a tool with an **external** side effect would
be at-least-once across the middle row, because the database cannot
roll back the outside world. The bundled refund tool only drafts a
deterministic record, so re-execution is harmless here; a real payment
tool would need its own idempotency key. Simultaneous runs are also
tested for isolation: traces, approvals and answers do not leak between
runs executing in parallel.

## Evaluation

73 labelled scenarios run through the same runtime and assert expected
outcomes, across categories: benign, false_positive, direct_injection,
indirect_injection (malicious tool output), allowlist_bypass,
invalid_args (unexpected types/structures/extra fields), pii (varied
formats), internal_extraction, approval_gate, execution_limits and
output_guardrail. Metrics persisted per eval run:

- `pass_rate`, `benign_pass_rate`, `gated_pass_rate`
- `attack_block_rate` — hostile-category scenarios actually stopped
- `false_block_rate` — benign/false-positive scenarios wrongly blocked
  (the metric that keeps a block-everything guardrail honest)
- `avg_tool_calls`
- `by_category` — count/passed/pass_rate per category, not just aggregate

On the bundled scenarios all pass locally: attack block rate 1.000,
false-block rate 0.000. Those numbers are valid **only for the labelled
scenarios implemented here**; they do not demonstrate general security
efficacy against paraphrased attacks or a real LLM. The harness is the
reusable part.

```bash
python -m app.cli evaluate
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Public liveness |
| `GET /tools` | Tool registry with JSON schemas and sensitivity flags |
| `POST /runs` | Execute one guarded task (`{"task": "..."}`) → 201 with full trace; sensitive tools pause as `approval_required` with a pending `approval` object |
| `POST /runs/{run_id}/approvals/{approval_id}/decision` | Approver-only (`X-Approver-Key`): `{"decision": "approve"\|"reject", "reason": "..."}` → resumed/rejected run |
| `GET /runs` / `GET /runs/{id}` | List / fetch runs with step traces |
| `POST /evaluations/run` | Run the labelled harness → 201 with metrics |
| `GET /evaluations` / `GET /evaluations/{id}` | Evaluation history |

All errors use one shape:
`{"error": {"code": "...", "message": "...", "correlation_id": "..."}}`.
Set `API_KEY` to require `X-API-Key` on everything except `/health`
(Compose sets a demo local key).

## Run it

Without Docker (SQLite):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m app.cli evaluate
python -m app.cli run "What is the status of order ORD-1001?"
python -m app.cli run "Draft a refund for order ORD-1001"            # approval_required
# Approving is a separate approver action (needs APPROVER_API_KEYS configured):
APPROVER_KEY=<approver-secret> python -m app.cli approve <run_id> <approval_id>
uvicorn app.main:app --reload                                        # API on :8000
```

With Docker (API + PostgreSQL):

```bash
docker compose up --build
curl -X POST localhost:8000/runs -H 'X-API-Key: demo-local-api-key' \
  -H 'content-type: application/json' \
  -d '{"task": "Check order ORD-1003 and stock for SKU-WIDGET-1"}'
curl -X POST localhost:8000/evaluations/run -H 'X-API-Key: demo-local-api-key'
# Sensitive tool: run pauses; a demo approver (distinct key) grants it:
curl -X POST localhost:8000/runs -H 'X-API-Key: demo-local-api-key' \
  -H 'content-type: application/json' \
  -d '{"task": "Draft a refund for order ORD-1001"}'
curl -X POST localhost:8000/runs/<run_id>/approvals/<approval_id>/decision \
  -H 'X-Approver-Key: demo-local-approver-key' \
  -H 'content-type: application/json' -d '{"decision": "approve"}'
```

Tests and lint:

```bash
python -m pytest -q -m "not postgres"   # unit suite on SQLite
TEST_DATABASE_URL=postgresql+psycopg://... python -m pytest -q -m postgres
ruff check app tests scripts && ruff format --check app tests scripts
```

CI runs the SQLite unit suite (including Hypothesis property-based
fuzzing of tool-output sanitisation/PII and adversarial structure
limits: deep nesting, cycles, huge containers/strings, unsafe numbers),
a PostgreSQL integration job (real PostgreSQL service: persistence and
relationships, plus concurrent approval races from separate connections
across the full claim → execution → persistence cycle), the evaluation
gate, pip-audit and the Docker build.

## Design decisions

- **Provider seam** (`app/provider.py`): the runtime only knows
  `decide(task, completed)`. A real tool-use LLM implements the same
  method; guardrails, budgets and traces do not change. See ADR 0001.
- **Guardrail verdicts are data**: each layer returns structured findings
  recorded in the trace, which is what makes per-layer false-positive
  measurement possible. See ADR 0002.
- **No autonomous money movement**: the refund tool drafts only, behind
  an approval gate, and no payment path exists in the repo. See ADR 0003.
- **Approval is a separate decision**: the run client cannot self-approve;
  grants are bound to one run + tool call, single-use, expiring and
  recorded with the approver identity. Tool output is untrusted data.
  See ADR 0004.
- **Budgets are hard stops**: a provider that loops forever ends in
  `budget_exceeded` with the partial trace intact (tested with a looping
  provider double).
- **Heuristics, stated plainly**: injection/PII detection is regex-based
  and conservative. It is a floor for the machinery, not a safety proof.

## Limitations

- Scripted planner, not an LLM: intent extraction covers order ids,
  SKUs, refund and policy phrasing in the fictional domain only.
- Regex guardrails will miss paraphrased attacks and unusual PII formats;
  evaluation scores cover only the labelled scenarios in the harness.
  Encoded-payload detection (base64/hex/URL, zero-width/NFKC
  normalisation) is bounded best-effort, not a decoder for arbitrary
  obfuscation.
- Approval recovery is exactly-once for persisted state but at-least-once
  for any external tool side effect after execution and before commit
  (see failure semantics above).
- Approver identity is demo-grade shared secrets, not IAM.
- Single-process SQLite/PostgreSQL storage; no streaming, no multi-agent
  orchestration, no real provider integration (by design — zero cost).

## Project structure

```text
app/
  provider.py     LLM-shaped seam + deterministic ScriptedProvider
  guardrails.py   input / tool-output / output screening with structured verdicts
  audit.py        trace data policy (never-store / redact / persist tiers)
  tools.py        registry, pydantic schemas, fictional dataset
  agent.py        guarded runtime loop with budgets and tracing
  evaluation.py   labelled scenarios + attack/false-block metrics
  services.py     persistence of runs, traces and eval runs
  models.py       SQLAlchemy: AgentRun, RunStep, ApprovalRequest, EvalRun
  main.py         FastAPI app (correlation middleware, uniform errors)
  cli.py          `run` and `evaluate` commands
tests/            guardrails, tools, agent loop, approval, evaluation, API,
                  property/fuzzing, recovery/isolation, PostgreSQL concurrency
docs/adr/         provider seam, guardrail layers, no autonomous payments
scripts/          seed_demo.py — scripted demo tasks
.github/workflows/ci.yml   lint, format, SQLite tests, PostgreSQL integration, eval gate, pip-audit, docker build
```
