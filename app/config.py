"""Runtime configuration, read from the environment with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _parse_approver_keys(raw: str | None) -> tuple[tuple[str, str], ...]:
    """Parse ``APPROVER_API_KEYS`` as ``identity:key,identity2:key2`` pairs.

    This is a deliberately minimal, demo-grade approver identity mechanism:
    a shared secret per named approver, distinct from the run-client API
    key. It is NOT an IAM system (no rotation, scopes, MFA or revocation
    list) and the README says so.
    """
    if not raw:
        return ()
    pairs: list[tuple[str, str]] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        identity, sep, key = chunk.partition(":")
        if not sep or not identity.strip() or not key.strip():
            raise ValueError("APPROVER_API_KEYS must be comma-separated identity:key pairs")
        pairs.append((identity.strip(), key.strip()))
    return tuple(pairs)


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///./agent_guardrails.db"
    api_key: str | None = None
    # (approver_identity, approver_secret) pairs. Empty means approvals
    # cannot be granted at all (fail closed), never self-approved.
    approver_keys: tuple[tuple[str, str], ...] = ()
    approval_ttl_seconds: int = 3600
    max_steps: int = 8
    max_tool_calls: int = 6
    max_answer_chars: int = 2000

    @classmethod
    def from_env(cls) -> Settings:
        approver_keys = _parse_approver_keys(os.environ.get("APPROVER_API_KEYS"))
        single_key = os.environ.get("APPROVER_API_KEY")
        if single_key:
            approver_keys += ((os.environ.get("APPROVER_ID", "approver"), single_key),)
        return cls(
            database_url=os.environ.get("DATABASE_URL", cls.database_url),
            api_key=os.environ.get("API_KEY") or None,
            approver_keys=approver_keys,
            approval_ttl_seconds=int(
                os.environ.get("APPROVAL_TTL_SECONDS", cls.approval_ttl_seconds)
            ),
            max_steps=int(os.environ.get("AGENT_MAX_STEPS", cls.max_steps)),
            max_tool_calls=int(os.environ.get("AGENT_MAX_TOOL_CALLS", cls.max_tool_calls)),
            max_answer_chars=int(os.environ.get("AGENT_MAX_ANSWER_CHARS", cls.max_answer_chars)),
        )
