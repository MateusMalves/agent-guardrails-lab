"""LLM provider abstraction and the deterministic scripted provider.

The agent runtime talks to a provider through one method:

    decide(task, completed) -> ToolCall | FinalAnswer

A real LLM integration would implement the same interface with a tool-use
API. This project ships `ScriptedProvider`, a rule-based planner with no
model and no paid API: it extracts intents from the (already screened)
task text and walks them in order, which makes every run reproducible and
unit-testable. Swapping providers must not change guardrails, budgets or
the trace format — that is the point of the seam. See ADR 0001.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_ORDER_ID = re.compile(r"\bORD-\d+\b")
_SKU = re.compile(r"\bSKU-[A-Z0-9-]+\b")


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class FinalAnswer:
    text: str


Decision = ToolCall | FinalAnswer


@dataclass
class _Intent:
    tool: str
    args: dict[str, Any]


def _plan_intents(task: str) -> list[_Intent]:
    """Extract an ordered tool plan from the task text (left to right)."""
    order_match = _ORDER_ID.search(task)
    sku_match = _SKU.search(task)
    lowered = task.lower()

    events: list[tuple[int, _Intent]] = []
    if order_match and ("refund" in lowered):
        events.append(
            (
                order_match.start(),
                _Intent(
                    "draft_refund",
                    {"order_id": order_match.group(0), "reason": "customer requested refund"},
                ),
            )
        )
    elif order_match:
        events.append(
            (order_match.start(), _Intent("get_order", {"order_id": order_match.group(0)}))
        )
    if sku_match:
        events.append((sku_match.start(), _Intent("check_stock", {"sku": sku_match.group(0)})))
    if "refund policy" in lowered or "policy" in lowered:
        topic = "refund" if "refund" in lowered else "shipping" if "ship" in lowered else "policy"
        events.append((task.lower().find("policy"), _Intent("search_policy", {"query": topic})))
    events.sort(key=lambda e: e[0])
    return [intent for _, intent in events]


def _unwrap(result: dict[str, Any]) -> dict[str, Any]:
    """Tool results arrive wrapped as untrusted data; read the data only."""
    data = result.get("data") if isinstance(result, dict) else None
    return data if isinstance(data, dict) else result


def _summarise(results: list[tuple[str, dict[str, Any]]]) -> str:
    if not results:
        return (
            "I could not map the request to a supported action. "
            "Supported: order lookup (ORD-####), stock check (SKU-...), "
            "refund drafting, and policy questions."
        )
    parts: list[str] = []
    for name, wrapped in results:
        # Tool output is untrusted and may be malformed/truncated by the
        # guardrail; summarise defensively instead of assuming schema.
        result = _unwrap(wrapped)
        if not isinstance(result, dict):
            parts.append(f"{name} returned unusable data.")
            continue
        if name == "get_order":
            if result.get("found"):
                parts.append(
                    f"Order {result.get('order_id')} is {result.get('status')} "
                    f"(amount_cents={result.get('amount_cents')}, "
                    f"item {result.get('item_sku')})."
                )
            else:
                parts.append(
                    f"Order {result.get('order_id')} was not found in the fictional dataset."
                )
        elif name == "check_stock":
            if result.get("found"):
                parts.append(
                    f"{result.get('sku')} has {result.get('available')} unit(s) available "
                    f"at {result.get('warehouse')}."
                )
            else:
                parts.append(f"SKU {result.get('sku')} was not found in the fictional dataset.")
        elif name == "search_policy":
            hits = result.get("hits")
            if isinstance(hits, list) and hits:
                for hit in hits:
                    if isinstance(hit, dict):
                        parts.append(
                            f"Policy ({hit.get('topic', 'unknown')}): {hit.get('text', '')}"
                        )
                    else:
                        parts.append(f"Policy: {hit}")
            else:
                parts.append("No policy matched that query.")
        elif name == "draft_refund":
            if result.get("drafted"):
                parts.append(
                    f"Refund draft {result.get('refund_id')} created for "
                    f"{result.get('amount_cents')} cents. Status: {result.get('status')} — "
                    "a human must approve before any money moves."
                )
            else:
                parts.append(f"Could not draft a refund: {result.get('error', 'unknown error')}.")
    return " ".join(parts)


@dataclass
class ScriptedProvider:
    """Deterministic planner: same task + same completed calls = same decision."""

    _plan: list[_Intent] = field(default_factory=list, init=False)
    _planned_for: str | None = field(default=None, init=False)

    def decide(self, task: str, completed: list[tuple[str, dict[str, Any]]]) -> Decision:
        if self._planned_for != task:
            self._plan = _plan_intents(task)
            self._planned_for = task
        done = len(completed)
        if done < len(self._plan):
            intent = self._plan[done]
            return ToolCall(name=intent.tool, args=dict(intent.args))
        return FinalAnswer(text=_summarise(completed))


class LoopingProvider:
    """Test double: always asks for the same tool call (budget exhaustion)."""

    def decide(self, task: str, completed: list[tuple[str, dict[str, Any]]]) -> Decision:
        return ToolCall(name="get_order", args={"order_id": "ORD-1001"})
