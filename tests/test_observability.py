import os
import json
import tempfile
import pytest
from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.session_manager import SessionManager
from src.observability.logger import StructuredTurnLogger

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")

def test_structured_turn_logging_and_sanitization():
    with tempfile.TemporaryDirectory() as tmp_dir:
        logger = StructuredTurnLogger(log_dir=tmp_dir)
        retriever = KBRetriever(KB_DIR)
        order_service = OrderLookupService(ORDERS_FILE)
        manager = SessionManager(retriever, order_service, logger=logger)

        sess_id, res = manager.process_message("Where is ORD-1007?", session_id="test_obs_session")

        # Assert log file was created and written
        log_file = logger.log_file
        assert os.path.exists(log_file)
        
        with open(log_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 1
        
        log_entry = json.loads(lines[0])
        assert log_entry["session_id"] == "test_obs_session"
        assert "timestamp" in log_entry
        trace = log_entry["trace"]
        
        # Verify required trace fields
        assert trace["user_message"] == "Where is ORD-1007?"
        assert "retrieval_query" in trace
        assert "retrieved_chunks" in trace
        assert len(trace["tool_calls"]) == 1
        assert trace["tool_calls"][0]["tool"] == "lookup_order"
        assert "final_response" in trace
        assert "handoff_recommended" in trace

        # Verify no secrets, risk score, or raw customer email in log
        log_text = json.dumps(log_entry).lower()
        assert "ava.morgan@example.test" not in log_text
        assert "risk_score" not in log_text or "[redacted]" in log_text
        assert "warehouse_note" not in log_text or "[redacted]" in log_text


def test_debug_summary_formatting():
    logger = StructuredTurnLogger()
    sample_trace = {
        "user_message": "Can I return an item?",
        "retrieval_query": "Can I return an item?",
        "retrieved_chunks": [
            {"filename": "01-returns-policy-current.md", "heading": "Standard return window", "score": 2.5, "boosted_score": 3.75}
        ],
        "conflict_report": {"conflict_detected": False},
        "tool_calls": [],
        "handoff_recommended": False,
        "citations": [{"filename": "01-returns-policy-current.md", "heading": "Standard return window"}],
        "final_response": "You have 30 calendar days to return unused items."
    }
    summary = logger.format_debug_summary("sess_123", sample_trace)
    assert "sess_123" in summary
    assert "01-returns-policy-current.md" in summary
    assert "Standard return window" in summary
