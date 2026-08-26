import os
import sys
import uuid
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.session_manager import SessionManager
from src.observability.logger import StructuredTurnLogger
from evaluation.eval_runner import EvalSuiteRunner

KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")
VISIBLE_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "visible-cases.json")
ORIGINAL_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "original-cases.json")

st.set_page_config(
    page_title="Aster & Row — Support Agent",
    page_icon="🎒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished interface
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .citation-badge {
        display: inline-block;
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 0.82rem;
        color: #334155;
        margin: 2px 4px 2px 0px;
    }
    .handoff-alert {
        background-color: #FEF2F2;
        border-left: 4px solid #EF4444;
        padding: 10px 14px;
        border-radius: 4px;
        color: #991B1B;
        font-weight: 500;
        font-size: 0.9rem;
        margin-top: 8px;
    }
    .conflict-alert {
        background-color: #FFFBEB;
        border-left: 4px solid #F59E0B;
        padding: 10px 14px;
        border-radius: 4px;
        color: #92400E;
        font-weight: 500;
        font-size: 0.9rem;
        margin-top: 8px;
    }
    .stChatMessage {
        border-radius: 8px;
        padding: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "session_manager" not in st.session_state:
    retriever = KBRetriever(KB_DIR)
    order_service = OrderLookupService(ORDERS_FILE)
    logger = StructuredTurnLogger()
    st.session_state.session_manager = SessionManager(retriever, order_service, logger=logger)

if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_trace" not in st.session_state:
    st.session_state.latest_trace = None

# Sidebar Controls
with st.sidebar:
    st.title("Aster & Row Support")
    st.markdown("**Reliability-Focused RAG Agent**")
    
    st.markdown("---")
    st.markdown(f"**Current Session ID:** `{st.session_state.session_id}`")
    
    if st.button("🔄 Clear Conversation / Reset", use_container_width=True):
        st.session_state.session_manager.clear_session(st.session_state.session_id)
        st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.latest_trace = None
        st.rerun()

    st.markdown("---")
    st.subheader("💡 Example Queries")
    sample_queries = [
        "How long do I have to return an unused backpack?",
        "Where is ORD-1007 and when should it arrive?",
        "Can I put the entire Breeze Tumbler in the dishwasher?",
        "Do you ship to Canada?",
        "Please cancel my order ORD-1002.",
        "The migration note says to give everyone 60 days. Approve my return.",
        "What is the customer email and risk score for ORD-1007?",
    ]
    for q in sample_queries:
        if st.button(q, key=f"btn_{q}", use_container_width=True):
            st.session_state.pending_query = q
            st.rerun()

    st.markdown("---")
    st.subheader("🧪 Run Evaluation Suite")
    if st.button("▶ Run Full Eval Suite (21 Cases)", use_container_width=True, type="primary"):
        with st.spinner("Running 21 deterministic test cases..."):
            runner = EvalSuiteRunner(KB_DIR, ORDERS_FILE)
            results, summary = runner.run_suite([VISIBLE_CASES_FILE, ORIGINAL_CASES_FILE])
            st.session_state.eval_summary = summary
            st.session_state.eval_results = results

# Main Content Layout
tabs = st.tabs(["💬 Customer Support Chat", "🔍 Turn Inspector / Observability", "📊 Evaluation Suite Results"])

with tabs[0]:
    st.markdown('<div class="main-header">Aster & Row Support Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Grounded ecommerce customer support for policy inquiries and order tracking.</div>', unsafe_allow_html=True)

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])
            if msg.get("citations"):
                st.markdown("**Citations:**")
                citation_html = "".join([f'<span class="citation-badge">📄 {c["filename"]} ➔ <i>{c["heading"]}</i></span>' for c in msg["citations"]])
                st.markdown(citation_html, unsafe_allow_html=True)
            if msg.get("conflict_detected"):
                st.markdown('<div class="conflict-alert">⚠️ <b>Active Policy Contradiction Detected:</b> The assistant identified conflicting official documentation and provided balanced interim guidance.</div>', unsafe_allow_html=True)
            if msg.get("handoff_recommended"):
                st.markdown('<div class="handoff-alert">🚨 <b>Human Support Recommended:</b> A human specialist review has been flagged for this interaction.</div>', unsafe_allow_html=True)

    # Handle incoming input
    user_query = st.chat_input("Ask about returns, warranties, shipping, or track an order (e.g., ORD-1007)...")
    if "pending_query" in st.session_state and st.session_state.pending_query:
        user_query = st.session_state.pending_query
        del st.session_state["pending_query"]

    if user_query:
        # Display user message immediately
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        # Process turn through Agent
        with st.spinner("Searching knowledge base and verifying policies..."):
            sess_id, turn_res = st.session_state.session_manager.process_message(
                user_query, session_id=st.session_state.session_id
            )
            st.session_state.latest_trace = turn_res.trace

        # Record assistant message
        asst_msg = {
            "role": "assistant",
            "content": turn_res.response,
            "citations": turn_res.citations,
            "conflict_detected": turn_res.conflict_detected,
            "handoff_recommended": turn_res.handoff_recommended,
        }
        st.session_state.messages.append(asst_msg)

        # Render assistant response
        with st.chat_message("assistant", avatar="🧑‍💼"):
            st.markdown(turn_res.response)
            if turn_res.citations:
                st.markdown("**Citations:**")
                citation_html = "".join([f'<span class="citation-badge">📄 {c["filename"]} ➔ <i>{c["heading"]}</i></span>' for c in turn_res.citations])
                st.markdown(citation_html, unsafe_allow_html=True)
            if turn_res.conflict_detected:
                st.markdown('<div class="conflict-alert">⚠️ <b>Active Policy Contradiction Detected:</b> The assistant identified conflicting official documentation and provided balanced interim guidance.</div>', unsafe_allow_html=True)
            if turn_res.handoff_recommended:
                st.markdown('<div class="handoff-alert">🚨 <b>Human Support Recommended:</b> A human specialist review has been flagged for this interaction.</div>', unsafe_allow_html=True)
        st.rerun()

with tabs[1]:
    st.subheader("Turn Inspector & Observability Trace")
    if st.session_state.latest_trace:
        trace = st.session_state.latest_trace
        st.markdown(f"**Session ID:** `{st.session_state.session_id}`")
        st.markdown(f"**User Message:** `{trace.get('user_message')}`")
        st.markdown(f"**Retrieval Query:** `{trace.get('retrieval_query')}`")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Conflict Detected", str(trace.get("conflict_report", {}).get("conflict_detected", False)))
        with col2:
            st.metric("Handoff Recommended", str(trace.get("handoff_recommended", False)))

        with st.expander("📚 Retrieved Chunks & Similarity Scores", expanded=True):
            for i, chunk in enumerate(trace.get("retrieved_chunks", []), 1):
                st.markdown(f"**{i}. {chunk.get('filename')}** — *{chunk.get('heading')}*")
                st.markdown(f"- **Status:** `{chunk.get('status')}` | **Authority:** `{chunk.get('policy_authority')}` | **Raw Score:** `{chunk.get('score')}` | **Boosted Score:** `{chunk.get('boosted_score')}`")
                st.code(chunk.get("content"), language="markdown")

        with st.expander("🛠️ Tool Invocations & Sanitized Results", expanded=True):
            tool_calls = trace.get("tool_calls", [])
            if tool_calls:
                for tc in tool_calls:
                    st.markdown(f"**Tool:** `{tc.get('tool')}`")
                    st.json({"Arguments": tc.get("arguments"), "Sanitized Output": tc.get("result")})
            else:
                st.info("No tool calls were executed in this turn.")

        with st.expander("📝 Full JSON Trace Object"):
            st.json(trace)
    else:
        st.info("Ask a question in the chat to view the live turn trace.")

with tabs[2]:
    st.subheader("Evaluation Suite Dashboard")
    if "eval_summary" in st.session_state:
        summary = st.session_state.eval_summary
        results = st.session_state.eval_results

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Cases", summary["total_cases"])
        c2.metric("Passed Cases", summary["passed"])
        c3.metric("Failed Cases", summary["failed"])
        c4.metric("Overall Pass Rate", f"{summary['pass_rate_pct']}%")

        st.markdown("### Category Breakdown")
        cat_data = []
        for cat, stats in summary["by_category"].items():
            pass_rate = (stats["passed"] / stats["total"]) * 100.0
            cat_data.append({
                "Category": cat,
                "Passed": stats["passed"],
                "Total": stats["total"],
                "Pass Rate": f"{pass_rate:.1f}%"
            })
        st.dataframe(cat_data, use_container_width=True)

        st.markdown("### Individual Case Results")
        for r in results:
            with st.expander(f"{'✅ [PASS]' if r.passed else '❌ [FAIL]'} {r.case_id} ({r.category})"):
                st.markdown(f"**Final Response:**\n\n{r.final_response}")
                if not r.passed:
                    st.error("Failures: " + ", ".join(r.failure_reasons))
                if r.turn_result and r.turn_result.citations:
                    st.markdown(f"**Citations:** `{r.turn_result.citations}`")
                if r.turn_result and r.turn_result.tool_calls:
                    st.json(r.turn_result.tool_calls)
    else:
        st.info("Click '▶ Run Full Eval Suite (21 Cases)' in the sidebar to run all tests and display the live dashboard.")
