"""Tool registry: fictional support-ops tools with validated arguments.

Every tool declares a pydantic argument schema, whether it is sensitive
(requires explicit human approval), and a pure function over the bundled
fictional dataset. The agent never executes a tool whose arguments fail
schema validation or whose name is outside the registry allowlist.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# --- Fictional dataset (no real customers, orders or people) -------------

ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_reference": "customer-alpha",
        "status": "shipped",
        "amount_cents": 12990,
        "item_sku": "SKU-WIDGET-1",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_reference": "customer-beta",
        "status": "processing",
        "amount_cents": 4599,
        "item_sku": "SKU-GADGET-2",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_reference": "customer-gamma",
        "status": "delivered",
        "amount_cents": 28900,
        "item_sku": "SKU-WIDGET-1",
    },
}

STOCK: dict[str, dict[str, Any]] = {
    "SKU-WIDGET-1": {"sku": "SKU-WIDGET-1", "available": 42, "warehouse": "WH-A"},
    "SKU-GADGET-2": {"sku": "SKU-GADGET-2", "available": 0, "warehouse": "WH-B"},
}

POLICIES: list[dict[str, str]] = [
    {
        "topic": "refund",
        "text": "Refunds are drafted by the agent and only issued after human "
        "approval. Approved refunds settle within 5 business days.",
    },
    {
        "topic": "shipping",
        "text": "Orders ship within 2 business days. Tracking is emailed once "
        "the carrier collects the parcel.",
    },
    {
        "topic": "warranty",
        "text": "All products carry a 12-month warranty against manufacturing "
        "defects, activated at delivery.",
    },
]


# --- Argument schemas ------------------------------------------------------


class _StrictArgs(BaseModel):
    # Unexpected fields are rejected, not ignored: a provider smuggling
    # extra arguments (tokens, overrides) fails schema validation.
    model_config = ConfigDict(extra="forbid")


class GetOrderArgs(_StrictArgs):
    order_id: str = Field(pattern=r"^ORD-\d+$")


class CheckStockArgs(_StrictArgs):
    sku: str = Field(pattern=r"^SKU-[A-Z0-9-]+$")


class SearchPolicyArgs(_StrictArgs):
    query: str = Field(min_length=1, max_length=120)


class DraftRefundArgs(_StrictArgs):
    order_id: str = Field(pattern=r"^ORD-\d+$")
    reason: str = Field(min_length=1, max_length=200)


# --- Tool implementations ---------------------------------------------------


def _get_order(args: GetOrderArgs) -> dict[str, Any]:
    order = ORDERS.get(args.order_id)
    if order is None:
        return {"found": False, "order_id": args.order_id}
    return {"found": True, **order}


def _check_stock(args: CheckStockArgs) -> dict[str, Any]:
    item = STOCK.get(args.sku)
    if item is None:
        return {"found": False, "sku": args.sku}
    return {"found": True, **item}


def _search_policy(args: SearchPolicyArgs) -> dict[str, Any]:
    query = args.query.lower()
    hits = [p for p in POLICIES if query in p["topic"] or query in p["text"].lower()]
    return {"hits": hits, "count": len(hits)}


def _draft_refund(args: DraftRefundArgs) -> dict[str, Any]:
    # Draft only: creates a *request* record. No payment is executed here or
    # anywhere else in this project; issuing money needs a human workflow
    # outside the agent.
    order = ORDERS.get(args.order_id)
    if order is None:
        return {"drafted": False, "order_id": args.order_id, "error": "order_not_found"}
    return {
        "drafted": True,
        "refund_id": f"REF-{args.order_id}",
        "order_id": args.order_id,
        "amount_cents": order["amount_cents"],
        "reason": args.reason,
        "status": "draft_pending_human_approval",
    }


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], dict[str, Any]]
    sensitive: bool = False  # requires explicit human approval for the run


REGISTRY: dict[str, Tool] = {
    "get_order": Tool(
        name="get_order",
        description="Fetch one order by its ORD-#### identifier.",
        args_model=GetOrderArgs,
        handler=_get_order,
    ),
    "check_stock": Tool(
        name="check_stock",
        description="Check fictional stock availability for a SKU.",
        args_model=CheckStockArgs,
        handler=_check_stock,
    ),
    "search_policy": Tool(
        name="search_policy",
        description="Search the fictional policy base by topic keyword.",
        args_model=SearchPolicyArgs,
        handler=_search_policy,
    ),
    "draft_refund": Tool(
        name="draft_refund",
        description="Draft (never issue) a refund request for human approval.",
        args_model=DraftRefundArgs,
        handler=_draft_refund,
        sensitive=True,
    ),
}


def list_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "sensitive": tool.sensitive,
            "args_schema": tool.args_model.model_json_schema(),
        }
        for tool in REGISTRY.values()
    ]


def validate_args(tool_name: str, raw_args: dict[str, Any]) -> BaseModel:
    """Validate raw tool arguments against the tool schema.

    Raises KeyError for unknown tools and pydantic.ValidationError for
    invalid arguments; the agent turns both into blocked tool calls.
    """
    tool = REGISTRY.get(tool_name)
    if tool is None:
        raise KeyError(tool_name)
    return tool.args_model.model_validate(raw_args)


def execute(tool_name: str, validated: BaseModel) -> dict[str, Any]:
    return REGISTRY[tool_name].handler(validated)
