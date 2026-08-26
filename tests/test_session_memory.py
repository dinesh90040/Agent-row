import os
import pytest
from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.session_manager import SessionManager
from src.agent.llm_client import LLMClient

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")

@pytest.fixture
def session_manager():
    retriever = KBRetriever(KB_DIR)
    order_service = OrderLookupService(ORDERS_FILE)
    llm = LLMClient(provider="offline")
    return SessionManager(retriever, order_service, llm_client=llm, max_history_turns=4)



def test_multiturn_canada_shipping_context(session_manager):
    sess_id = "test-session-canada"
    
    # Turn 1
    _, res1 = session_manager.process_message("Do you ship internationally?", session_id=sess_id)
    assert "Canada" in res1.response or "international" in res1.response.lower()

    # Turn 2: Follow-up relying on prior topic
    _, res2 = session_manager.process_message("What about Canada, and how long does it take?", session_id=sess_id)
    assert "5–9 business days" in res2.response or "5-9 business days" in res2.response
    assert "06-international-shipping.md" in [c["filename"] for c in res2.citations]
    assert "duties" in res2.response.lower() or "taxes" in res2.response.lower()


def test_session_isolation(session_manager):
    sess_a = "session_user_a"
    sess_b = "session_user_b"

    # User A asks about Canada shipping
    session_manager.process_message("Do you ship to Canada?", session_id=sess_a)

    # User B asks about return policy
    _, res_b = session_manager.process_message("How long do I have to return an item?", session_id=sess_b)
    
    # User B should only get return policy info, with no Canada shipping artifacts in history
    assert "30 calendar days" in res_b.response
    assert "01-returns-policy-current.md" in [c["filename"] for c in res_b.citations]
    
    _, session_obj_b = session_manager.get_or_create_session(sess_b)
    assert len(session_obj_b.history) == 2
    assert "Canada" not in session_obj_b.history[0]["content"]


def test_session_history_capping(session_manager):
    sess_id = "test-capping"
    
    for i in range(5):
        session_manager.process_message(f"Question {i}", session_id=sess_id)

    _, session_obj = session_manager.get_or_create_session(sess_id)
    # Total messages in session history will grow, but agent uses max_history_turns (4 turns)
    assert len(session_obj.history) == 10  # 5 user + 5 assistant


def test_session_clear(session_manager):
    sess_id = "test-clear"
    session_manager.process_message("Hello", session_id=sess_id)
    
    cleared = session_manager.clear_session(sess_id)
    assert cleared is True
    
    _, session_obj = session_manager.get_or_create_session(sess_id)
    assert len(session_obj.history) == 0
