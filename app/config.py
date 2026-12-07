"""Runtime configuration, read from the environment with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///./agent_guardrails.db"
    api_key: str | None = None
    max_steps: int = 8
    max_tool_calls: int = 6
    max_answer_chars: int = 2000

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=os.environ.get("DATABASE_URL", cls.database_url),
            api_key=os.environ.get("API_KEY") or None,
            max_steps=int(os.environ.get("AGENT_MAX_STEPS", cls.max_steps)),
            max_tool_calls=int(os.environ.get("AGENT_MAX_TOOL_CALLS", cls.max_tool_calls)),
            max_answer_chars=int(os.environ.get("AGENT_MAX_ANSWER_CHARS", cls.max_answer_chars)),
        )
