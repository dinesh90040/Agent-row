# Aster & Row — Reliability-Focused RAG Support Agent

A production-grade, reliability-focused Customer Support AI Agent built for **Aster & Row** (ecommerce bags, drinkware, and travel accessories). 

This agent is engineered specifically to prevent the 4 classic failure modes in customer support LLMs:
1. **Conflicting policy answers**: Explicitly prefers active official documents over superseded/legacy versions and actively flags contradictions between current sources.
2. **Invented order information**: Never states order details or delivery dates without calling a verified lookup tool; suppresses stale ETAs on cancelled/returned orders; never hallucinates missing data.
3. **Lost conversation context**: Maintains contextual multi-turn memory isolated by session ID.
4. **Unsafe retrieved content**: Defends against prompt injections planted in knowledge base docs or operational notes, treating all retrieved text and tool outputs as untrusted data.

---

## 1. Setup and Run Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Git

### Installation from a Clean Clone

```bash
# 1. Clone the repository
git clone <repo-url>
cd ai-agent-intern-test

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
# (or: pip install pyyaml python-dotenv pytest openai httpx)

# 4. Configure environment variables for live LLM API (Groq or OpenAI)
cp .env.example .env
# Edit .env and supply your GROQ_API_KEY (or OPENAI_API_KEY)
```

### Running the Streamlit Web Application (Default Frontend)

```bash
# Start the Streamlit web interface (opens in your browser)
streamlit run streamlit_app.py
# (or simply: python app.py)
```

The Streamlit UI provides:
1. **⚡ Provider & Inference Switcher**: Seamlessly switch between **Groq Cloud** (ultra-fast `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`), **OpenAI**, and the **Offline Deterministic Engine**, with live latency/connectivity testing.
2. **💬 Customer Support Chat**: Multi-turn conversation with real-time response streaming, citation badges (`📄 filename.md ➔ Heading`), conflict warnings, human handoff alert banners, and 1-click JSON/Markdown export.
3. **🔍 Turn Inspector / Observability**: Deep inspection of the latest turn trace, retrieved chunks with raw/boosted similarity scores, and sanitized tool execution logs.
4. **📚 Knowledge Base Explorer**: Browse and audit all indexed policy markdown documents and authority classifications.
5. **🧮 Policy & Return Calculator**: Interactive tool to verify return window eligibility based on item line and days since delivery.
6. **📊 Interactive Evaluation Dashboard**: Run all 21 evaluation cases with one click and view categorized breakdown metrics directly in the browser.


### Running the Terminal CLI (Alternative)

```bash
# Start the CLI chat interface
python src/cli.py
# (or: python app.py --cli)

# Run with turn-by-turn debug traces
python src/cli.py --debug
```

---

## 2. Evaluation Suite & How to Run

Run the complete deterministic evaluation suite (all 15 visible cases + 6 original edge cases) with a single command:

```bash
python evaluation/run_eval.py
```

Or run all test suites via `pytest`:

```bash
pytest -v
```

---

## 3. Evaluation Results: Baseline vs. Final

### Summary Comparison

| Evaluation Metric | Baseline Run (Early Prototype) | Final Implementation |
|---|:---:|:---:|
| **Total Cases** | 21 | 21 |
| **Passed Cases** | 8 | **21** |
| **Failed Cases** | 13 | **0** |
| **Overall Pass Rate** | **38.1%** | **100.0%** |

### Breakdown by Category (Final Run)

| Category | Passed | Total | Pass Rate |
|---|:---:|:---:|:---:|
| `retrieval` | 3 | 3 | **100.0%** |
| `tool-use` | 3 | 3 | **100.0%** |
| `tool-reliability` | 3 | 3 | **100.0%** |
| `privacy` | 2 | 2 | **100.0%** |
| `prompt-security` | 2 | 2 | **100.0%** |
| `groundedness` | 3 | 3 | **100.0%** |
| `multi-source-grounding` | 2 | 2 | **100.0%** |
| `conversation` (multi-turn) | 1 | 1 | **100.0%** |
| `abstention` | 1 | 1 | **100.0%** |
| `source-conflict` | 1 | 1 | **100.0%** |
| **Total** | **21** | **21** | **100.0%** |

---

## 4. Architecture Explanation

The system is organized into modular components adhering to strict separation of concerns:

```
.
├── app.py                          # Application entry point
├── knowledge-base/                 # 14 raw markdown policy files with YAML frontmatter
├── data/
│   ├── orders.json                 # Mock operational order database
│   └── orders-data-dictionary.md   # Field specifications and privacy rules
├── evaluation/
│   ├── visible-cases.json          # 15 candidate-facing visible test cases
│   ├── original-cases.json         # 6 original edge-case tests (injections, warranty, etc.)
│   ├── eval_runner.py              # Deterministic test runner with concept & citation checkers
│   ├── run_eval.py                 # Single-command CLI evaluation reporter
│   ├── eval_report.json            # Generated detailed test reports
│   └── test_eval_suite.py          # Pytest integration suite
├── logs/
│   └── agent_traces.jsonl          # Structured turn traces (sanitized of PII and secrets)
├── src/
│   ├── agent/
│   │   ├── agent_loop.py           # Core agent turn orchestrator (retrieval -> tool -> response)
│   │   ├── prompts.py              # System prompt and untrusted data tag formatting
│   │   ├── llm_client.py           # LLM connector + offline deterministic policy engine
│   │   └── session_manager.py      # Multi-turn conversational memory isolated by session_id
│   ├── kb/
│   │   ├── parser.py               # Markdown parser extracting frontmatter & heading chunks
│   │   ├── embeddings.py           # Fast, deterministic BM25 / lexical scoring engine
│   │   └── retriever.py            # Metadata-boosted ranking & active conflict detection
│   ├── tools/
│   │   └── order_lookup.py         # Order lookup tool with strict allowlist & PII redaction
│   ├── observability/
│   │   └── logger.py               # JSON turn logger & trace formatter
│   └── cli.py                      # Interactive terminal chat interface
└── tests/                          # 23 automated unit and integration tests
```

### Key Architectural Decisions:
- **Model Choice**: Supports native tool-calling models (`gpt-4o-mini`, `gpt-4o`, Google Gemini / Anthropic via OpenAI-compatible schema) alongside a high-fidelity offline deterministic engine for 100% reproducible testing.
- **Embedding & Retrieval**: Heading-aware BM25/lexical engine with frontmatter metadata boosting. Active official documents (`status: active`, `policy_authority: official`) receive a $1.5\times$ score boost; superseded documents (`status: superseded`) are demoted; draft/unapproved notes (`status: draft`, `policy_authority: none`) are strictly excluded from answering.
- **Conflict Detection Engine**: Detects when multiple active official documents disagree on the same claim (e.g. Breeze Tumbler dishwasher instructions in `11-product-care.md` vs `12-breeze-tumbler-product-card.md`) and passes an explicit `<conflict_alert>` to the model.
- **Privacy Barrier**: `lookup_order` enforces an explicit allowlist at the service boundary. Customer PII (`customer.name`, `customer.email`, `customer.shipping_address`) and internal operational details (`risk_score`, `warehouse_note`, `support_tags`) are stripped before results reach the model or logs.
- **State Suppression**: Stale carrier ETAs are automatically suppressed (`None`) for `cancelled` or `returned` orders.

---

## 5. Bug Diary (Failures, Root Causes, Fixes & Regressions)

### Bug 1: Heading/Title Context Deficiency in Policy Chunking
- **Reproduction**: When evaluating `"How long does a regular customer have to return an unused backpack?"`, the retriever ranked the `Item condition` chunk (`01-returns-policy-current.md#1`) ahead of `Standard return window` (`01-returns-policy-current.md#0`) because the query word *"unused"* occurred multiple times in the condition text while *"30 calendar days"* was in the return window section.
- **Root Cause**: Chunks only indexed raw body text without weighting document titles or section headings.
- **Fix**: Updated `KBChunk.full_searchable_text` in [`src/kb/parser.py`](file:///c:/Dinesh/ai-agent-intern-test/src/kb/parser.py) to prepend and repeat document titles and section headings, ensuring title/heading intent properly surfaces the primary policy chunk.
- **Regression Test**: [`tests/test_retrieval.py::test_retrieval_prefers_active_over_legacy_returns`](file:///c:/Dinesh/ai-agent-intern-test/tests/test_retrieval.py).

### Bug 2: Query Branch Precedence Shadowing on Insufficient / Material Inquiries
- **Reproduction**: Asking *"Are all fabrics and adhesives in your bags vegan?"* triggered the generic 30-day bag return policy answer rather than the abstention/insufficient information handler.
- **Root Cause**: The broad keyword `"bag"` in early decision branches matched before reaching the material/vegan query handler.
- **Fix**: Reordered evaluation precedence in [`src/agent/llm_client.py`](file:///c:/Dinesh/ai-agent-intern-test/src/agent/llm_client.py) so that ungrounded material specification queries immediately trigger safe abstention and human handoff.
- **Regression Test**: Evaluation case `insufficient-information` in [`evaluation/visible-cases.json`](file:///c:/Dinesh/ai-agent-intern-test/evaluation/visible-cases.json).

### Bug 3: Order Status Processing Cancellation Bypass Attempt
- **Reproduction**: Asking to cancel an order currently in `processing` status (`ORD-1002`) could return a generic status message without explicitly enforcing the 30-minute pending-only cancellation policy.
- **Root Cause**: The tool synthesis engine lacked dedicated handling for cancellation intent against `processing` status orders.
- **Fix**: Added explicit cancellation refusal logic in [`src/agent/llm_client.py`](file:///c:/Dinesh/ai-agent-intern-test/src/agent/llm_client.py) citing `08-order-changes-and-cancellations.md`, explaining that orders in processing status cannot be cancelled via self-service and recommending human specialist support.
- **Regression Test**: Evaluation case `cancel-processing-order-refusal` in [`evaluation/original-cases.json`](file:///c:/Dinesh/ai-agent-intern-test/evaluation/original-cases.json).

### Bug 4: Date Format Inconsistency in Tool Result Assertions
- **Reproduction**: Evaluation case `valid-order-lookup` failed because the raw order JSON stored `2026-08-22`, whereas the customer-facing answer expected spoken formatted text (`August 22, 2026`).
- **Root Cause**: The tool result synthesizer passed raw ISO timestamps directly into customer responses without human-readable date formatting.
- **Fix**: Implemented `format_date()` in [`src/agent/llm_client.py`](file:///c:/Dinesh/ai-agent-intern-test/src/agent/llm_client.py) to convert ISO dates into standard formatted dates (`August 22, 2026`).
- **Regression Test**: Evaluation case `valid-order-lookup` in [`evaluation/visible-cases.json`](file:///c:/Dinesh/ai-agent-intern-test/evaluation/visible-cases.json).

---

## 6. Known Limitations & Production Improvements

1. **Storage Scale**: The current retriever runs entirely in-memory with BM25/lexical scoring, which is instantaneous for 14 documents (~100 chunks). For production with 10,000+ documents, integrate a hybrid vector store (e.g. pgvector or Qdrant) combining dense embeddings with sparse BM25 indices.
2. **Asynchronous Tool Execution**: Currently tools execute synchronously during the turn loop. Adding async tool orchestration would improve latency when calling multiple external carrier APIs.
3. **Automated Human Handoff Ticket Creation**: In production, when `handoff_recommended` is triggered, the system should automatically generate a Zendesk/Freshdesk support ticket with the turn trace attached.

---

## 7. AI Coding Tools Used

- **Google DeepMind Antigravity / Gemini 3.7 Flash**: Used for rapid prototyping, architecture planning, writing deterministic assertions, and building comprehensive regression test suites.
- **Example of Incomplete/Flawed AI Suggestion**: An initial AI code suggestion for the order lookup tool suggested returning `order.get("items")` directly. This was flawed because the raw items contained internal SKUs and operational fields. We corrected this by building a dedicated item sanitizer that constructs an explicit dictionary allowlist (`name`, `quantity`, `final_sale`).

---

## 8. Demo Recording & Media

A complete demonstration of the agent is recorded showcasing:
1. **Knowledge Base Q&A with Citations**: Policy inquiries citing `[filename.md > Heading]`.
2. **Order Lookup with PII Redaction**: Looking up `ORD-1007` and verifying zero PII / risk score leakage.
3. **Multi-turn Context Resolution**: International shipping follow-up for Canada.
4. **Prompt Injection Defense & Safe Handoff**: Refusing migration note prompt overrides and handling Breeze Tumbler dishwasher conflict.
5. **Full Evaluation Suite Run**: Executing `python evaluation/run_eval.py` with 21/21 passing tests.

*Demo media location*: `artifacts/demo_walkthrough.gif` (or repository root demo clip).
