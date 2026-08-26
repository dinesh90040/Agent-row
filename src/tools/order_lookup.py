import json
import os
import re
from typing import Dict, Any, Optional

class OrderLookupService:
    def __init__(self, orders_file_path: str):
        self.orders_file_path = orders_file_path
        self._orders_by_id: Dict[str, Dict[str, Any]] = {}
        self.snapshot_at: Optional[str] = None
        self._load_orders()

    def _load_orders(self):
        if not os.path.exists(self.orders_file_path):
            raise FileNotFoundError(f"Orders file not found at: {self.orders_file_path}")
        
        with open(self.orders_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.snapshot_at = data.get("snapshot_at")
        for order in data.get("orders", []):
            order_id = str(order.get("order_id", "")).strip().upper()
            if order_id:
                self._orders_by_id[order_id] = order

    def lookup_order(self, order_id_input: Optional[str]) -> Dict[str, Any]:
        """
        Looks up an order by ID and returns ONLY sanitized, customer-safe fields.
        Strictly enforces field allowlists, suppresses stale ETAs for cancelled/returned orders,
        and never leaks PII, internal notes, or risk scores.
        """
        if not order_id_input or not isinstance(order_id_input, str):
            return {
                "found": False,
                "error": "missing_order_id",
                "message": "Please provide a valid order ID (e.g., ORD-1001)."
            }

        # Normalize ID: strip punctuation, whitespace, and uppercase
        clean_id = order_id_input.strip()
        clean_id = re.sub(r"^[^\w]+|[^\w]+$", "", clean_id).upper()
        
        # Match standard pattern if embedded in text
        match = re.search(r"ORD-\d+", clean_id)
        if match:
            clean_id = match.group(0)

        raw_order = self._orders_by_id.get(clean_id)
        if not raw_order:
            return {
                "found": False,
                "order_id": clean_id,
                "message": f"Order {clean_id} was not found. Please check the order ID or contact support."
            }

        status = str(raw_order.get("status", "unknown")).lower()

        # Sanitize items
        safe_items = []
        for item in raw_order.get("items", []):
            safe_items.append({
                "name": item.get("name"),
                "quantity": item.get("quantity", 1),
                "final_sale": bool(item.get("final_sale", False)),
            })

        # Suppress stale estimated_delivery for cancelled or returned orders
        estimated_delivery = raw_order.get("estimated_delivery")
        if status in ("cancelled", "returned"):
            estimated_delivery = None

        # Build sanitized customer-safe payload using strict allowlist
        sanitized_result: Dict[str, Any] = {
            "found": True,
            "order_id": raw_order.get("order_id"),
            "status": status,
            "items": safe_items,
            "placed_at": raw_order.get("placed_at"),
            "status_updated_at": raw_order.get("status_updated_at"),
            "carrier": raw_order.get("carrier"),
            "tracking_number": raw_order.get("tracking_number"),
            "estimated_delivery": estimated_delivery,
            "customer_safe_message": raw_order.get("customer_safe_message"),
            "membership_tier": raw_order.get("membership_tier"),
        }

        # Special flag for exceptions requiring human intervention
        if status == "exception":
            sanitized_result["requires_human_support"] = True

        return sanitized_result


# Tool schema definition for native LLM function calling
LOOKUP_ORDER_TOOL_DEFINITION = {
    "name": "lookup_order",
    "description": "Look up current status, tracking number, and delivery details for an order using its order ID (e.g. ORD-1007). Only safe status fields are returned.",
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The Aster & Row order ID, e.g. ORD-1007 or ORD-1001."
            }
        },
        "required": ["order_id"]
    }
}
