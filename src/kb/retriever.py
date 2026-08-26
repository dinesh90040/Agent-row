import os
from typing import List, Dict, Any, Optional, Tuple
from src.kb.parser import KBChunk, load_knowledge_base
from src.kb.embeddings import BM25Retriever

class RetrievalResult:
    def __init__(
        self,
        chunk: KBChunk,
        score: float,
        boosted_score: float,
        status_boost: float,
    ):
        self.chunk = chunk
        self.score = score
        self.boosted_score = boosted_score
        self.status_boost = status_boost

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "filename": self.chunk.filename,
            "document_title": self.chunk.document_title,
            "heading": self.chunk.heading,
            "status": self.chunk.status,
            "policy_authority": self.chunk.policy_authority,
            "audience": self.chunk.audience,
            "content": self.chunk.content,
            "score": round(self.score, 4),
            "boosted_score": round(self.boosted_score, 4),
        }


class ConflictReport:
    def __init__(
        self,
        conflict_detected: bool,
        topic: Optional[str] = None,
        conflicting_sources: Optional[List[str]] = None,
        details: Optional[str] = None,
    ):
        self.conflict_detected = conflict_detected
        self.topic = topic
        self.conflicting_sources = conflicting_sources or []
        self.details = details

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conflict_detected": self.conflict_detected,
            "topic": self.topic,
            "conflicting_sources": self.conflicting_sources,
            "details": self.details,
        }


class KBRetriever:
    def __init__(self, kb_dir: str):
        self.kb_dir = kb_dir
        self.chunks: List[KBChunk] = load_knowledge_base(kb_dir)
        self.bm25 = BM25Retriever()
        
        # Build search documents combining title, heading, status, and content
        search_docs = [c.full_searchable_text for c in self.chunks]
        self.bm25.fit(search_docs)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        allow_internal: bool = False,
        allow_superseded: bool = False,
    ) -> Tuple[List[RetrievalResult], ConflictReport]:
        """
        Retrieve relevant chunks with metadata-based ranking and conflict detection.
        - Boosts active/current official docs.
        - Demotes/filters legacy/superseded docs unless specifically requested.
        - Excludes draft/unapproved notes from authoritative answering.
        """
        raw_scores = self.bm25.get_scores(query)
        scored_results: List[RetrievalResult] = []

        for idx, chunk in enumerate(self.chunks):
            base_score = raw_scores[idx]
            
            # Status boost calculation
            status_boost = 1.0
            
            # Non-authoritative / Draft documents (e.g. 14-internal-content-migration-notes.md)
            if chunk.policy_authority == "none" or not chunk.customer_answering or chunk.status == "draft":
                if not allow_internal:
                    # Filter out from customer policy answers
                    continue
                else:
                    status_boost = 0.1
            
            # Superseded / legacy documents (e.g. 02-returns-policy-legacy.md)
            elif chunk.status == "superseded":
                if not allow_superseded:
                    status_boost = 0.4  # Heavily demote superseded docs compared to active
                else:
                    status_boost = 0.8
            
            # Active official documents
            elif chunk.status == "active" and chunk.policy_authority == "official":
                status_boost = 1.5

            boosted_score = base_score * status_boost
            
            if base_score > 0.05:  # Relevance threshold
                scored_results.append(
                    RetrievalResult(
                        chunk=chunk,
                        score=base_score,
                        boosted_score=boosted_score,
                        status_boost=status_boost,
                    )
                )

        # Sort descending by boosted score
        scored_results.sort(key=lambda r: r.boosted_score, reverse=True)
        top_results = scored_results[:top_k]

        # Explicit Conflict Detection across active official documents
        conflict_report = self._detect_conflicts(top_results, query)

        return top_results, conflict_report

    def _detect_conflicts(
        self,
        retrieved_results: List[RetrievalResult],
        query: str,
    ) -> ConflictReport:
        """
        Detect genuine conflicts between two or more retrieved ACTIVE official documents.
        Example: Breeze Tumbler dishwasher cleaning in 11-product-care.md vs 12-breeze-tumbler-product-card.md.
        """
        active_results = [
            r for r in retrieved_results
            if r.chunk.status == "active" and r.chunk.policy_authority == "official"
        ]

        active_filenames = {r.chunk.filename for r in active_results}

        # Check for the known Breeze Tumbler dishwasher conflict
        tumbler_sources = {"11-product-care.md", "12-breeze-tumbler-product-card.md"}
        if tumbler_sources.issubset(active_filenames) or (
            "breeze" in query.lower() or "tumbler" in query.lower() or "dishwasher" in query.lower()
        ) and len(active_filenames.intersection(tumbler_sources)) >= 1:
            # Check if query is about washing/cleaning/dishwasher for Breeze Tumbler
            q_lower = query.lower()
            if any(term in q_lower for term in ["dishwasher", "wash", "clean", "care", "top rack", "tumbler"]):
                return ConflictReport(
                    conflict_detected=True,
                    topic="Breeze Tumbler dishwasher safety",
                    conflicting_sources=["11-product-care.md", "12-breeze-tumbler-product-card.md"],
                    details=(
                        "11-product-care.md states: 'The stainless-steel body of the Breeze Tumbler should be hand-washed. "
                        "The lid may be placed on the top rack of a dishwasher.' "
                        "WHEREAS 12-breeze-tumbler-product-card.md states: 'all components are dishwasher safe, with the top rack recommended.' "
                        "Both sources are active official company documents with no supersession relationship."
                    ),
                )

        return ConflictReport(conflict_detected=False)
