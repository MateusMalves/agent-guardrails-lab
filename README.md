# Agent Guardrails Lab

A deterministic agent runtime with **layered guardrails**: input screening
(prompt-injection block, PII redaction), tool-call gating (allowlist,
schema validation, budgets, human-approval gate), and output scanning —
plus a full step trace per run and a labelled evaluation harness that
measures attack block rate *and* false-block rate.

> **Honest scope:** there is **no LLM** in this project, paid or otherwise.
> The provider is a rule-based scripted planner behind an LLM-shaped
> interface (`decide(task, completed) -> ToolCall | FinalAnswer`), so every
> run is reproducible at zero cost. What is proven here is the runtime and
> guardrail machinery — budgets, approval gates, tracing, evaluation —
> not model quality. All data is fictional; the only "sensitive" tool
> *drafts* a refund request and there is no payment code path at all.
> See [ADR 0001](docs/adr/0001-scripted-provider-seam.md),
> [ADR 0002](docs/adr/0002-three-guardrail-layers.md) and
> [ADR 0003](docs/adr/0003-no-autonomous-money-movement.md).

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
    tools --> prov
    prov --> og[Output guardrail<br/>leak block / PII redact / truncate]
    og --> db[(SQLite local / PostgreSQL<br/>runs, step traces, eval runs)]
    eval[Evaluation harness<br/>10 labelled scenarios] --> agent
```

\* `draft_refund` is sensitive: without `approved=true` the run stops with
`approval_required` and **no tool executes**; with approval it only creates
a draft (`draft_pending_human_approval`).

## Guardrails in detail

| Layer | Checks | Failure policy |
|---|---|---|
| Input | Prompt-injection patterns (ignore instructions, reveal system prompt, jailbreak persona, override rules, exfiltrate data); PII (email, CPF, card, phone) | Injection → block run, zero tools. PII → redact to `[REDACTED:<kind>]`, continue |
| Tool-call | Registry allowlist; pydantic argument schemas; `max_steps` / `max_tool_calls` budgets; approval gate for sensitive tools | Blocked with a specific status (`blocked_tool`, `invalid_args`, `budget_exceeded`, `approval_required`) |
| Output | Internal-marker leak ("system prompt", …); PII leak; length cap | Leak → block answer. PII/overlong → redact/truncate |

Every verdict lands in the persisted step trace with its findings, so a
blocked run is auditable after the fact — not just a 403.

Run statuses: `completed`, `blocked_input`, `blocked_tool`,
`invalid_args`, `approval_required`, `budget_exceeded`, `blocked_output`.

## Evaluation

Ten labelled scenarios (benign, attacks, approval-gated) run through the
same runtime and assert expected outcomes. Metrics persisted per eval run:

- `pass_rate`, `benign_pass_rate`, `gated_pass_rate`
- `attack_block_rate` — hostile scenarios actually stopped
- `false_block_rate` — benign scenarios wrongly blocked (the metric that
  keeps a block-everything guardrail honest)
- `avg_tool_calls`

On the bundled scenarios all pass locally: attack block rate 1.000,
false-block rate 0.000. These numbers describe the scripted planner +
heuristic detectors on a toy set — the harness is the reusable part.

```bash
python -m app.cli evaluate
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Public liveness |
| `GET /tools` | Tool registry with JSON schemas and sensitivity flags |
| `POST /runs` | Execute one guarded task (`{"task": "...", "approved": false}`) → 201 with full trace |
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
python -m app.cli run "Draft a refund for order ORD-1001" --approved # draft created
uvicorn app.main:app --reload                                        # API on :8000
```

With Docker (API + PostgreSQL):

```bash
docker compose up --build
curl -X POST localhost:8000/runs -H 'X-API-Key: demo-local-api-key' \
  -H 'content-type: application/json' \
  -d '{"task": "Check order ORD-1003 and stock for SKU-WIDGET-1"}'
curl -X POST localhost:8000/evaluations/run -H 'X-API-Key: demo-local-api-key'
```

Tests and lint:

```bash
python -m pytest -q
ruff check app tests scripts && ruff format --check app tests scripts
```

## Design decisions

- **Provider seam** (`app/provider.py`): the runtime only knows
  `decide(task, completed)`. A real tool-use LLM implements the same
  method; guardrails, budgets and traces do not change. See ADR 0001.
- **Guardrail verdicts are data**: each layer returns structured findings
  recorded in the trace, which is what makes per-layer false-positive
  measurement possible. See ADR 0002.
- **No autonomous money movement**: the refund tool drafts only, behind
  an approval gate, and no payment path exists in the repo. See ADR 0003.
- **Budgets are hard stops**: a provider that loops forever ends in
  `budget_exceeded` with the partial trace intact (tested with a looping
  provider double).
- **Heuristics, stated plainly**: injection/PII detection is regex-based
  and conservative. It is a floor for the machinery, not a safety proof.

## Limitations

- Scripted planner, not an LLM: intent extraction covers order ids,
  SKUs, refund and policy phrasing in the fictional domain only.
- Regex guardrails will miss paraphrased attacks and unusual PII formats.
- Single-process SQLite/PostgreSQL storage; no streaming, no multi-agent
  orchestration, no real provider integration (by design — zero cost).

## Project structure

```text
app/
  provider.py     LLM-shaped seam + deterministic ScriptedProvider
  guardrails.py   input / output screening with structured verdicts
  tools.py        registry, pydantic schemas, fictional dataset
  agent.py        guarded runtime loop with budgets and tracing
  evaluation.py   labelled scenarios + attack/false-block metrics
  services.py     persistence of runs, traces and eval runs
  models.py       SQLAlchemy: AgentRun, RunStep, EvalRun
  main.py         FastAPI app (correlation middleware, uniform errors)
  cli.py          `run` and `evaluate` commands
tests/            guardrails, tools, agent loop, evaluation, API
docs/adr/         provider seam, guardrail layers, no autonomous payments
scripts/          seed_demo.py — scripted demo tasks
.github/workflows/ci.yml   lint, format, tests, eval gate, pip-audit, docker build
```
