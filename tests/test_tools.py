import pytest
from pydantic import ValidationError

from app.tools import execute, list_tools, validate_args


def test_registry_lists_four_tools_with_schemas():
    tools = {t["name"]: t for t in list_tools()}
    assert set(tools) == {"get_order", "check_stock", "search_policy", "draft_refund"}
    assert tools["draft_refund"]["sensitive"] is True
    assert tools["get_order"]["sensitive"] is False
    assert "properties" in tools["get_order"]["args_schema"]


def test_get_order_found_and_not_found():
    found = execute("get_order", validate_args("get_order", {"order_id": "ORD-1001"}))
    assert found["found"] is True and found["status"] == "shipped"
    missing = execute("get_order", validate_args("get_order", {"order_id": "ORD-9999"}))
    assert missing["found"] is False


def test_check_stock_zero_availability():
    result = execute("check_stock", validate_args("check_stock", {"sku": "SKU-GADGET-2"}))
    assert result["available"] == 0


def test_search_policy_matches_topic():
    result = execute("search_policy", validate_args("search_policy", {"query": "refund"}))
    assert result["count"] >= 1
    assert result["hits"][0]["topic"] == "refund"


def test_draft_refund_is_draft_only():
    result = execute(
        "draft_refund",
        validate_args("draft_refund", {"order_id": "ORD-1002", "reason": "damaged"}),
    )
    assert result["drafted"] is True
    assert result["status"] == "draft_pending_human_approval"


def test_invalid_args_rejected_by_schema():
    with pytest.raises(ValidationError):
        validate_args("get_order", {"order_id": "not-an-order"})
    with pytest.raises(ValidationError):
        validate_args("check_stock", {"sku": "lowercase"})


def test_unknown_tool_rejected():
    with pytest.raises(KeyError):
        validate_args("execute_payment", {"order_id": "ORD-1001"})
