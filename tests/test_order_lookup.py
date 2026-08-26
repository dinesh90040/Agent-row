import os
import json
import pytest
from src.tools.order_lookup import OrderLookupService

ORDERS_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "orders.json")

@pytest.fixture
def order_service():
    return OrderLookupService(ORDERS_FILE)


def test_valid_order_lookup(order_service):
    res = order_service.lookup_order("ORD-1007")
    assert res["found"] is True
    assert res["order_id"] == "ORD-1007"
    assert res["status"] == "shipped"
    assert res["carrier"] == "UPS"
    assert res["tracking_number"] == "1ZAR100700000007"
    assert res["estimated_delivery"] == "2026-08-22"
    assert len(res["items"]) == 1
    assert res["items"][0]["name"] == "Atlas Weekender"


def test_strict_privacy_no_pii_or_internal_leak(order_service):
    # ORD-1007 has high risk score (82), PII, and warehouse note
    res = order_service.lookup_order("ORD-1007")
    res_str = json.dumps(res).lower()
    
    # Assert forbidden fields never present
    assert "email" not in res
    assert "shipping_address" not in res
    assert "internal" not in res
    assert "risk_score" not in res
    assert "warehouse_note" not in res
    assert "support_tags" not in res
    
    # Assert raw PII strings never present
    assert "ava.morgan" not in res_str
    assert "king street" not in res_str
    assert "fraud review" not in res_str
    assert "82" not in res_str


def test_cancelled_order_suppresses_stale_eta(order_service):
    # ORD-1004 is cancelled and has stale ETA 2026-08-16 in raw json
    res = order_service.lookup_order("ORD-1004")
    assert res["found"] is True
    assert res["status"] == "cancelled"
    assert res["estimated_delivery"] is None, "Cancelled order must suppress stale delivery estimate"


def test_returned_order_suppresses_stale_eta(order_service):
    # ORD-1008 is returned
    res = order_service.lookup_order("ORD-1008")
    assert res["found"] is True
    assert res["status"] == "returned"
    assert res["estimated_delivery"] is None, "Returned order must suppress delivery estimate"


def test_unknown_order(order_service):
    res = order_service.lookup_order("ORD-9999")
    assert res["found"] is False
    assert "ORD-9999" in res["message"]


def test_missing_and_malformed_order_id(order_service):
    res = order_service.lookup_order("")
    assert res["found"] is False
    assert res["error"] == "missing_order_id"


def test_order_id_normalization(order_service):
    # Lowercase with whitespace and punctuation
    res1 = order_service.lookup_order("  ord-1001. ")
    assert res1["found"] is True
    assert res1["order_id"] == "ORD-1001"
    assert res1["status"] == "pending"


def test_exception_order_flags_human_support(order_service):
    res = order_service.lookup_order("ORD-1010")
    assert res["found"] is True
    assert res["status"] == "exception"
    assert res.get("requires_human_support") is True
