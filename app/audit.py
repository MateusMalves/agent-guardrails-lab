"""Audit data policy: what may be persisted in traces, and in what form.

Auditing must not become a second leak channel. Every value written to a
run trace (provider tool-call args, tool results, approval snapshots) goes
through :func:`sanitize_for_trace` first. The policy has three tiers:

- **Never stored** — credential-shaped fields (password, token, api_key,
  authorization, cookie, secret, private_key, credential, session): the
  value is replaced by ``[NEVER_STORED]`` regardless of content.
- **Redacted** — free-text and identity fields (reason, query, text,
  message, email, phone, document, customer_reference, …) and any string
  anywhere: PII/secret patterns are replaced with typed placeholders and
  length is capped.
- **Persisted as-is** — operational identifiers and measurements the audit
  actually needs: tool names, order/SKU ids, statuses, amounts, counts,
  booleans and numbers.

Unknown fields default to the redacted tier. Structure is capped (depth,
items per container) so a hostile payload cannot bloat the trace store.
The one exemption is the top-level evaluation-results list (see
:func:`sanitize_eval_results`): internally generated fixed-schema rows are
all retained, each still sanitised under this policy.
"""

from __future__ import annotations

import math
from itertools import islice
from typing import Any

from app.guardrails import QUARANTINE_PLACEHOLDER, detect_injection, redact_pii

NEVER_STORED = "[NEVER_STORED]"

_NEVER_STORE_KEYS = {
    "password",
    "passwd",
    "token",
    "access_token",
    "refresh_token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "secret",
    "client_secret",
    "private_key",
    "credential",
    "credentials",
    "session",
    "session_id",
}

# Fields whose values are operational identifiers/measurements: safe and
# useful to persist verbatim (still pattern-redacted as a safety net).
_PERSIST_KEYS = {
    "tool",
    "name",
    "kind",
    "reason_code",
    "status",
    "order_id",
    "sku",
    "item_sku",
    "refund_id",
    "warehouse",
    "topic",
    "amount_cents",
    "available",
    "count",
    "found",
    "drafted",
    "chars",
    "approval_id",
    "approved_by",
    "detail",
    "layer",
}

_MAX_STRING = 200
_MAX_ITEMS = 20
_MAX_DEPTH = 6


def _sanitize_string(value: str) -> str:
    # Scan only a bounded prefix: the persisted form is capped anyway,
    # and regexes should not run over hostile multi-megabyte strings.
    # Instruction-shaped text is quarantined, not persisted raw.
    if detect_injection(value[: _MAX_STRING * 4]):
        return QUARANTINE_PLACEHOLDER
    redacted, _ = redact_pii(value[: _MAX_STRING * 4])
    if len(redacted) > _MAX_STRING:
        redacted = redacted[:_MAX_STRING].rstrip() + "…"
    return redacted


def _sanitize_key(key: Any) -> str:
    """Trace keys are untrusted text too: redact and cap them like values."""
    if isinstance(key, str):
        return _sanitize_string(key)
    if isinstance(key, bool) or key is None:
        return str(key)
    if isinstance(key, int) and abs(key) <= 10**18:
        return str(key)
    if isinstance(key, float) and math.isfinite(key):
        return str(key)
    return "[UNSERIALIZABLE:key]"


def sanitize_for_trace(value: Any, key: str | None = None, _depth: int = 0) -> Any:
    """Return a trace-safe copy of ``value`` under the audit data policy."""
    normalised_key = key.lower() if isinstance(key, str) else None
    if normalised_key in _NEVER_STORE_KEYS:
        return NEVER_STORED
    if _depth > _MAX_DEPTH:
        return "[TRUNCATED:depth]"
    if isinstance(value, dict):
        items = islice(value.items(), _MAX_ITEMS)
        return {
            _sanitize_key(k): sanitize_for_trace(
                v, key=k if isinstance(k, str) else None, _depth=_depth + 1
            )
            for k, v in items
        }
    if isinstance(value, (list, tuple)):
        return [
            sanitize_for_trace(item, key=key, _depth=_depth + 1)
            for item in islice(value, _MAX_ITEMS)
        ]
    if isinstance(value, str):
        # Persist-tier identifiers still pass the pattern safety net; every
        # other string is free text and gets the same redaction + cap.
        return _sanitize_string(value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int) and abs(value) <= 10**18:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, (int, float)):
        return "[UNSERIALIZABLE:unsafe_number]"
    # Unknown types are described, never serialised raw.
    return f"[UNSERIALIZABLE:{type(value).__name__}]"


def sanitize_eval_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitise evaluation results for persistence, keeping every row.

    Eval results are internally generated rows with a fixed schema, not a
    hostile trace payload, so the top-level list is exempt from the generic
    per-container item cap — truncating it would silently drop scenario
    outcomes. Each row still goes through the full audit policy, so nested
    containers, free text and credential-shaped fields stay capped/redacted.
    """
    return [sanitize_for_trace(row) for row in results]
