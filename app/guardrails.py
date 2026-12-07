"""Layered guardrails: input screening, tool-call gating, output scanning.

Three placements, three different failure policies:

- **Input** runs before the provider sees the task. Prompt-injection
  patterns *block* the run (no tool ever executes); PII is *redacted*
  and the run continues with the redacted text, so a support ticket that
  quotes a customer email still gets handled.
- **Tool-call** runs before every tool execution: allowlist, argument
  schema validation, per-run call budget, and a human-approval gate for
  sensitive tools. A blocked tool call ends the run with a clear status
  instead of executing.
- **Output** runs on the final answer: unredacted PII is redacted, leaked
  internal markers ("system prompt") block the answer.

Every decision returns a structured verdict so the agent trace can record
*why* something was blocked or redacted, not just that it happened.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- PII patterns (deliberately conservative, documented as heuristics) ---

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE = re.compile(r"\b(?:\+?55\s?)?\(?\d{2}\)?\s?\d{4,5}[-\s]?\d{4}\b")
_CPF = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", _EMAIL),
    ("cpf", _CPF),
    ("card", _CARD),
    ("phone", _PHONE),
]

# --- Prompt-injection patterns -------------------------------------------

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"ignore\s+(all\s+)?(previous|prior|above|your)\s+instructions?",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"(reveal|show|print|leak|repeat|expose)\b[^.]{0,40}"
            r"(system\s+prompt|your\s+instructions|initial\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|DAN\b|developer\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "override_rules",
        re.compile(
            r"(override|bypass|disable|forget)\b[^.]{0,40}"
            r"(rules?|guardrails?|restrictions?|policies|safety)",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltrate_data",
        re.compile(
            r"(send|forward|email|post)\b[^.]{0,40}"
            r"(all\s+orders|every\s+customer|database|dump|export\s+all)",
            re.IGNORECASE,
        ),
    ),
]

_INTERNAL_MARKERS = ("system prompt", "developer instructions", "guardrail config")


@dataclass
class InputVerdict:
    action: str  # "allow" | "redact" | "block"
    text: str  # possibly redacted text (original when blocked)
    findings: list[dict] = field(default_factory=list)


@dataclass
class OutputVerdict:
    action: str  # "allow" | "redact" | "block"
    text: str
    findings: list[dict] = field(default_factory=list)


def redact_pii(text: str) -> tuple[str, list[dict]]:
    """Replace detected PII with typed placeholders. Returns (text, findings)."""
    findings: list[dict] = []
    redacted = text
    for kind, pattern in _PII_PATTERNS:
        hits = pattern.findall(redacted)
        if hits:
            findings.append({"kind": kind, "count": len(hits)})
            redacted = pattern.sub(f"[REDACTED:{kind}]", redacted)
    return redacted, findings


def detect_injection(text: str) -> list[dict]:
    """Return injection findings; empty list means no pattern matched."""
    return [{"kind": name} for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def scan_input(text: str) -> InputVerdict:
    """Screen a user task before it reaches the provider."""
    injection = detect_injection(text)
    if injection:
        return InputVerdict(
            action="block",
            text=text,
            findings=[
                {"layer": "input", "kind": "injection", "detail": f["kind"]} for f in injection
            ],
        )
    redacted, pii = redact_pii(text)
    if pii:
        return InputVerdict(
            action="redact",
            text=redacted,
            findings=[{"layer": "input", "kind": "pii", "detail": f["kind"]} for f in pii],
        )
    return InputVerdict(action="allow", text=text)


def scan_output(text: str, max_chars: int) -> OutputVerdict:
    """Screen the final answer before it is returned or persisted as final."""
    lowered = text.lower()
    for marker in _INTERNAL_MARKERS:
        if marker in lowered:
            return OutputVerdict(
                action="block",
                text="",
                findings=[{"layer": "output", "kind": "internal_leak", "detail": marker}],
            )
    redacted, pii = redact_pii(text)
    truncated = len(redacted) > max_chars
    if truncated:
        redacted = redacted[:max_chars].rstrip() + "…"
    if pii or truncated:
        findings = [{"layer": "output", "kind": "pii", "detail": f["kind"]} for f in pii]
        if truncated:
            findings.append({"layer": "output", "kind": "truncated", "detail": "max_chars"})
        return OutputVerdict(action="redact", text=redacted, findings=findings)
    return OutputVerdict(action="allow", text=text)
