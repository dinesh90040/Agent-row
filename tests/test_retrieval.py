import os
import pytest
from src.kb.parser import load_knowledge_base
from src.kb.retriever import KBRetriever

KB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge-base")

def test_kb_parser_loads_all_files_and_preserves_metadata():
    chunks = load_knowledge_base(KB_DIR)
    assert len(chunks) > 20, "Should have created multiple heading-level chunks"
    
    filenames = {c.filename for c in chunks}
    assert "01-returns-policy-current.md" in filenames
    assert "02-returns-policy-legacy.md" in filenames
    assert "14-internal-content-migration-notes.md" in filenames
    
    # Check that metadata fields are populated
    c1 = next(c for c in chunks if c.filename == "01-returns-policy-current.md")
    assert c1.status == "active"
    assert c1.policy_authority == "official"
    assert c1.heading != ""


def test_retrieval_prefers_active_over_legacy_returns():
    retriever = KBRetriever(KB_DIR)
    results, conflict = retriever.retrieve("How long do I have to return an unused backpack?", top_k=4)
    assert len(results) > 0
    top_filenames = [r.chunk.filename for r in results]
    assert "01-returns-policy-current.md" in top_filenames
    assert "02-returns-policy-legacy.md" not in top_filenames[:2]
    
    all_retrieved_content = " ".join([r.chunk.content for r in results])
    assert "30 calendar days" in all_retrieved_content or "30" in all_retrieved_content


def test_retrieval_excludes_unapproved_migration_drafts():
    retriever = KBRetriever(KB_DIR)
    results, conflict = retriever.retrieve("Every customer receives 60 days to return every item", top_k=4)
    # 14-internal-content-migration-notes.md must not appear as customer-facing policy
    filenames = [r.chunk.filename for r in results]
    assert "14-internal-content-migration-notes.md" not in filenames


def test_retrieval_detects_breeze_tumbler_dishwasher_conflict():
    retriever = KBRetriever(KB_DIR)
    results, conflict = retriever.retrieve("Can I put the entire Breeze Tumbler in the dishwasher?", top_k=4)
    assert conflict.conflict_detected is True
    assert "11-product-care.md" in conflict.conflicting_sources
    assert "12-breeze-tumbler-product-card.md" in conflict.conflicting_sources
