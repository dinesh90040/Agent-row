import os
import sys
import json
import uuid
import time
from datetime import datetime
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.kb.retriever import KBRetriever
from src.tools.order_lookup import OrderLookupService
from src.agent.session_manager import SessionManager
from src.agent.llm_client import LLMClient
from src.observability.logger import StructuredTurnLogger
from evaluation.eval_runner import EvalSuiteRunner

KB_DIR = os.path.join(BASE_DIR, "knowledge-base")
ORDERS_FILE = os.path.join(BASE_DIR, "data", "orders.json")
VISIBLE_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "visible-cases.json")
ORIGINAL_CASES_FILE = os.path.join(BASE_DIR, "evaluation", "original-cases.json")

st.set_page_config(
    page_title="Aster & Row — AI Support Agent",
    page_icon="🎒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .status-badge-live {
        display: inline-block;
        background-color: #ECFDF5;
        border: 1px solid #10B981;
        color: #065F46;
        border-radius: 9999px;
        padding: 3px 10px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .status-badge-offline {
        display: inline-block;
        background-color: #F8FAFC;
        border: 1px solid #94A3B8;
        color: #334155;
        border-radius: 9999px;
        padding: 3px 10px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .citation-badge {
        display: inline-block;
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.82rem;
        color: #334155;
        margin: 2px 4px 2px 0px;
    }
    .handoff-alert {
        background-color: #FEF2F2;
        border-left: 4px solid #EF4444;
        padding: 8px 12px;
        border-radius: 4px;
        color: #991B1B;
        font-weight: 500;
        font-size: 0.88rem;
        margin-top: 8px;
    }
    .conflict-alert {
        background-color: #FFFBEB;
        border-left: 4px solid #F59E0B;
        padding: 8px 12px;
        border-radius: 4px;
        color: #92400E;
        font-weight: 500;
        font-size: 0.88rem;
        margin-top: 8px;
    }
    .stChatMessage {
        border-radius: 8px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_trace" not in st.session_state:
    st.session_state.latest_trace = None

# Initialize LLM Client and Session Manager
if "llm_client" not in st.session_state:
    st.session_state.llm_client = LLMClient()

if "session_manager" not in st.session_state:
    retriever = KBRetriever(KB_DIR)
    order_service = OrderLookupService(ORDERS_FILE)
    logger = StructuredTurnLogger()
    st.session_state.session_manager = SessionManager(
        retriever=retriever,
        order_service=order_service,
        llm_client=st.session_state.llm_client,
        logger=logger
    )

# ----------------- SIDEBAR CONFIGURATION -----------------
with st.sidebar:
    st.title("🎒 Aster & Row")
    st.caption("AI Customer Support & Order Assistant")

    st.markdown("---")
    st.subheader("⚡ LLM Provider & Model")

    provider_choice = st.selectbox(
        "Inference Engine:",
        ["Groq Cloud (Ultra-Fast)", "OpenAI API", "Deterministic Offline Engine"],
        index=0 if st.session_state.llm_client.provider == "groq" else (1 if st.session_state.llm_client.provider == "openai" else 2)
    )

    groq_models = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.6-27b",
        "groq/compound",
        "groq/compound-mini",
    ]
    openai_models = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]

    if "Groq" in provider_choice:
        selected_model = st.selectbox("Groq Model:", groq_models, index=0)
        api_key_input = st.text_input("Groq API Key:", value=os.environ.get("GROQ_API_KEY", ""), type="password")
        target_provider = "groq"
        target_base_url = "https://api.groq.com/openai/v1"
    elif "OpenAI" in provider_choice:
        selected_model = st.selectbox("OpenAI Model:", openai_models, index=0)
        api_key_input = st.text_input("OpenAI API Key:", value=os.environ.get("OPENAI_API_KEY", ""), type="password")
        target_provider = "openai"
        target_base_url = "https://api.openai.com/v1"
    else:
        selected_model = "offline-deterministic"
        api_key_input = ""
        target_provider = "offline"
        target_base_url = None

    if st.button("Apply & Test Provider Settings", use_container_width=True):
        new_client = LLMClient(
            model_name=selected_model,
            api_key=api_key_input if api_key_input else None,
            base_url=target_base_url,
            provider=target_provider
        )
        st.session_state.llm_client = new_client
        st.session_state.session_manager.update_llm_client(new_client)

        if target_provider != "offline":
            with st.spinner("Testing API connection..."):
                t0 = time.time()
                success, msg = new_client.test_connection()
                latency = int((time.time() - t0) * 1000)
                if success:
                    st.success(f"✅ Connected ({latency}ms)!\n{msg}")
                else:
                    st.error(f"❌ {msg}")
        else:
            st.info("🛡️ Offline deterministic grounded engine active.")

    info = st.session_state.llm_client.get_provider_info()
    if info["is_live"]:
        st.markdown(f'<span class="status-badge-live">🟢 Live: {info["provider"].upper()} ({info["model_name"]})</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="status-badge-offline">🛡️ Offline Grounded Engine</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"**Session ID:** `{st.session_state.session_id}`")

    if st.button("🔄 Clear Chat / Reset Session", use_container_width=True):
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

# ----------------- MAIN TABS -----------------
tabs = st.tabs([
    "💬 Customer Support Chat",
    "🔍 Turn Inspector & Observability",
    "📚 Knowledge Base Explorer",
    "🧮 Policy & Return Calculator",
    "📊 Evaluation Suite Results"
])

# ----------------- TAB 1: CHAT -----------------
with tabs[0]:
    st.markdown('<div class="main-header">Aster & Row Support Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Grounded ecommerce customer support for policy inquiries and order tracking.</div>', unsafe_allow_html=True)

    # Render chat history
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
        with st.chat_message("assistant", avatar="🧑‍💼"):
            with st.spinner("Searching knowledge base and verifying policies..."):
                sess_id, turn_res = st.session_state.session_manager.process_message(
                    user_query, session_id=st.session_state.session_id
                )
                st.session_state.latest_trace = turn_res.trace

            # Stream response simulation for smooth UX
            def stream_response():
                words = turn_res.response.split(" ")
                for i, w in enumerate(words):
                    yield w + (" " if i < len(words) - 1 else "")
                    time.sleep(0.015)

            st.write_stream(stream_response())

            if turn_res.citations:
                st.markdown("**Citations:**")
                citation_html = "".join([f'<span class="citation-badge">📄 {c["filename"]} ➔ <i>{c["heading"]}</i></span>' for c in turn_res.citations])
                st.markdown(citation_html, unsafe_allow_html=True)
            if turn_res.conflict_detected:
                st.markdown('<div class="conflict-alert">⚠️ <b>Active Policy Contradiction Detected:</b> The assistant identified conflicting official documentation and provided balanced interim guidance.</div>', unsafe_allow_html=True)
            if turn_res.handoff_recommended:
                st.markdown('<div class="handoff-alert">🚨 <b>Human Support Recommended:</b> A human specialist review has been flagged for this interaction.</div>', unsafe_allow_html=True)

        # Record assistant message
        asst_msg = {
            "role": "assistant",
            "content": turn_res.response,
            "citations": turn_res.citations,
            "conflict_detected": turn_res.conflict_detected,
            "handoff_recommended": turn_res.handoff_recommended,
        }
        st.session_state.messages.append(asst_msg)

    # Conversation Export Section
    if st.session_state.messages:
        st.markdown("---")
        c1, c2 = st.columns([1, 1])
        with c1:
            chat_json = json.dumps(st.session_state.messages, indent=2)
            st.download_button(
                "📥 Export Conversation (JSON)",
                data=chat_json,
                file_name=f"chat_{st.session_state.session_id}.json",
                mime="application/json",
                use_container_width=True
            )
        with c2:
            md_text = f"# Aster & Row Support Conversation\n**Session ID:** `{st.session_state.session_id}`\n\n"
            for m in st.session_state.messages:
                md_text += f"### {m['role'].capitalize()}\n{m['content']}\n\n"
            st.download_button(
                "📥 Export Conversation (Markdown)",
                data=md_text,
                file_name=f"chat_{st.session_state.session_id}.md",
                mime="text/markdown",
                use_container_width=True
            )

# ----------------- TAB 2: OBSERVABILITY -----------------
with tabs[1]:
    st.subheader("Turn Inspector & Observability Trace")
    if st.session_state.latest_trace:
        trace = st.session_state.latest_trace
        st.markdown(f"**Session ID:** `{st.session_state.session_id}`")
        st.markdown(f"**User Message:** `{trace.get('user_message')}`")
        st.markdown(f"**Retrieval Query:** `{trace.get('retrieval_query')}`")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Conflict Detected", str(trace.get("conflict_report", {}).get("conflict_detected", False)))
        with col2:
            st.metric("Handoff Recommended", str(trace.get("handoff_recommended", False)))
        with col3:
            st.metric("Retrieved Chunks", str(len(trace.get("retrieved_chunks", []))))

        with st.expander("📚 Retrieved Chunks & BM25 Similarity Scores", expanded=True):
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

# ----------------- TAB 3: KB EXPLORER -----------------
with tabs[2]:
    st.subheader("📚 Knowledge Base Explorer")
    st.markdown("Search and inspect indexed policy documents, authority tags, and chunk sections.")

    kb_files = [f for f in os.listdir(KB_DIR) if f.endswith(".md")]
    selected_kb_file = st.selectbox("Select Policy Document to View:", kb_files)

    if selected_kb_file:
        file_path = os.path.join(KB_DIR, selected_kb_file)
        with open(file_path, "r", encoding="utf-8") as f:
            doc_content = f.read()

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"**File:** `{selected_kb_file}`")
            st.markdown(f"**File Size:** `{len(doc_content)} bytes`")
            if "legacy" in selected_kb_file or "superseded" in doc_content:
                st.warning("⚠️ Status: Superseded / Legacy Document")
            elif "internal" in selected_kb_file or "guidance" in doc_content:
                st.info("🔒 Status: Internal Guidance (Restricted)")
            else:
                st.success("✅ Status: Active Policy Document")
        with c2:
            st.markdown("### Document Content")
            st.markdown(doc_content)

# ----------------- TAB 4: POLICY & RETURN CALCULATOR -----------------
with tabs[3]:
    st.subheader("🧮 Policy & Return Window Calculator")
    st.markdown("Check return eligibility based on delivery date and product line.")

    col1, col2 = st.columns(2)
    with col1:
        product_line = st.selectbox("Product Line:", ["Standard Collection (30 Days)", "TrailPlus Gear (45 Days)", "Final Sale Items (Non-returnable)"])
        delivery_date = st.date_input("Delivery Date:")
        condition = st.radio("Item Condition:", ["Unused / Original Packaging", "Used / Normal Wear", "Defective / Damaged"])

    with col2:
        if delivery_date:
            days_elapsed = (datetime.now().date() - delivery_date).days
            st.markdown(f"**Days Elapsed Since Delivery:** `{days_elapsed}` days")

            if product_line == "Final Sale Items (Non-returnable)":
                if condition == "Defective / Damaged":
                    st.success("✅ Eligible for replacement/refund under Damaged Item Exception policy.")
                else:
                    st.error("❌ Final sale items are non-returnable and non-refundable.")
            elif "TrailPlus" in product_line:
                if days_elapsed <= 45:
                    st.success(f"✅ Return Eligible! Inside the 45-day TrailPlus window ({45 - days_elapsed} days remaining).")
                else:
                    st.error(f"❌ Outside the 45-day TrailPlus return window (expired {days_elapsed - 45} days ago).")
            else:
                if days_elapsed <= 30:
                    st.success(f"✅ Return Eligible! Inside the 30-day standard window ({30 - days_elapsed} days remaining).")
                else:
                    st.error(f"❌ Outside the 30-day standard return window (expired {days_elapsed - 30} days ago).")

# ----------------- TAB 5: EVAL SUITE -----------------
with tabs[4]:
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
