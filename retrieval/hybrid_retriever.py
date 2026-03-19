"""
retrieval/hybrid_retriever.py
Orchestrates Phase A (vector anchor) + Phase B (graph traversal) + Phase C (CRAG validation).
This is the core retrieval engine that makes GraphRAG better than standard RAG.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from config.settings import settings
from graph.neo4j_client import neo4j_client
from graph.schema import TraversalResult, TraversalHop
from retrieval.vector_store import vector_store
from retrieval.crag import crag_validator


@dataclass
class RetrievalContext:
    """All evidence assembled for a compliance query."""
    query: str
    # Phase A: vector results
    vector_chunks: list[dict] = field(default_factory=list)
    # Phase B: graph traversal
    traversal: Optional[TraversalResult] = None
    graph_hops: list[TraversalHop] = field(default_factory=list)
    # Phase C: validated evidence
    validated_chunks: list[dict] = field(default_factory=list)
    # Entity anchors found
    anchor_entities: list[dict] = field(default_factory=list)
    # CRAG scores
    average_crag_score: float = 0.0
    evidence_complete: bool = False

    def to_context_string(self) -> str:
        """Format full evidence context for the LLM."""
        parts = [f"QUERY: {self.query}\n"]

        if self.graph_hops:
            parts.append("=== GRAPH TRAVERSAL (Relationship Chain) ===")
            for i, hop in enumerate(self.graph_hops, 1):
                props_str = ""
                if hop.properties:
                    props_str = f" [{', '.join(f'{k}={v}' for k, v in hop.properties.items() if v)}]"
                parts.append(
                    f"  Hop {i}: ({hop.from_entity}:{hop.from_type}) "
                    f"--[{hop.relationship}]{props_str}--> "
                    f"({hop.to_entity}:{hop.to_type})"
                )
                if hop.source_doc:
                    parts.append(f"    [Source: {hop.source_doc}]")

        if self.validated_chunks:
            parts.append("\n=== DOCUMENT EVIDENCE ===")
            for i, chunk in enumerate(self.validated_chunks, 1):
                meta = chunk.get("metadata", {})
                parts.append(
                    f"\n[Evidence {i}] "
                    f"Source: {meta.get('doc_name', 'Unknown')} | "
                    f"Page: {meta.get('page', '?')} | "
                    f"Score: {chunk.get('score', 0):.2f}\n"
                    f"{chunk['text'][:600]}"
                )

        parts.append(f"\n=== CONFIDENCE ===\nAverage CRAG Score: {self.average_crag_score:.2f}")
        return "\n".join(parts)


class HybridRetriever:
    """
    Three-phase hybrid retrieval:
    A → Vector anchor search (semantic entry points)
    B → Graph traversal (multi-hop relational reasoning)
    C → CRAG validation (evidence quality filtering)
    """

    def retrieve(self, query: str, sub_queries: Optional[list[str]] = None) -> RetrievalContext:
        """
        Execute full hybrid retrieval for a compliance query.
        sub_queries: optional list of decomposed sub-questions from the Planner Agent.
        """
        ctx = RetrievalContext(query=query)
        queries = sub_queries or [query]

        logger.info("=== PHASE A: Vector Anchor Search ===")
        ctx.vector_chunks = self._phase_a_vector(queries)
        logger.info("Phase A: {} chunks retrieved", len(ctx.vector_chunks))

        logger.info("=== PHASE B: Graph Traversal ===")
        anchor_entities = self._identify_anchor_entities(query, ctx.vector_chunks)
        ctx.anchor_entities = anchor_entities
        ctx.graph_hops = self._phase_b_graph(anchor_entities)
        logger.info("Phase B: {} hops traversed from {} anchors",
                    len(ctx.graph_hops), len(anchor_entities))

        logger.info("=== PHASE C: CRAG Validation ===")
        ctx.validated_chunks, ctx.average_crag_score = self._phase_c_crag(
            query, ctx.vector_chunks
        )
        ctx.evidence_complete = ctx.average_crag_score >= settings.CRAG_CONFIDENCE_THRESHOLD
        logger.info("Phase C: score={:.2f}, complete={}", ctx.average_crag_score, ctx.evidence_complete)

        return ctx

    # ─── Phase A: Vector Anchor Search ────────────────────────────────────────

    def _phase_a_vector(self, queries: list[str]) -> list[dict]:
        """Search for top-k chunks across all sub-queries, deduplicated."""
        seen_texts = set()
        all_chunks = []

        for q in queries:
            chunks = vector_store.similarity_search(q, k=settings.TOP_K_VECTOR)
            for chunk in chunks:
                text_key = chunk["text"][:100]
                if text_key not in seen_texts:
                    seen_texts.add(text_key)
                    all_chunks.append(chunk)

        # Sort by score descending
        all_chunks.sort(key=lambda x: x.get("score", 0), reverse=True)
        return all_chunks[:settings.TOP_K_VECTOR * 2]

    # ─── Phase B: Graph Traversal ──────────────────────────────────────────────

    def _identify_anchor_entities(self, query: str, vector_chunks: list[dict]) -> list[dict]:
        """
        Identify graph anchor entities from:
        1. Named entity detection in the query
        2. Document names from top vector results
        """
        anchors = []
        seen_ids = set()

        # Extract person names and keywords from query
        candidate_names = self._extract_query_entities(query)

        for name in candidate_names:
            results = neo4j_client.find_entity_by_name(name)
            for r in results:
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    anchors.append(r)

        # Also anchor on doc names from top vector results
        for chunk in vector_chunks[:3]:
            doc_name = chunk.get("metadata", {}).get("doc_name", "")
            if doc_name:
                results = neo4j_client.find_entity_by_name(doc_name, "Document")
                for r in results:
                    if r["id"] not in seen_ids:
                        seen_ids.add(r["id"])
                        anchors.append(r)

        logger.info("Identified {} anchor entities: {}", len(anchors), [a["name"] for a in anchors])
        return anchors

    def _extract_query_entities(self, query: str) -> list[str]:
        """
        Simple NER for compliance queries: extract proper nouns and keywords.
        In production this would use spaCy or the LLM — here we use heuristics.
        """
        candidates = []

        # Capitalised words (likely proper nouns)
        words = query.split()
        for i, word in enumerate(words):
            clean = re.sub(r"[^\w]", "", word)
            if clean and clean[0].isupper() and len(clean) > 2:
                # Grab bi-grams too (e.g. "Marcus Chen")
                candidates.append(clean)
                if i + 1 < len(words):
                    next_clean = re.sub(r"[^\w]", "", words[i + 1])
                    if next_clean and next_clean[0].isupper():
                        candidates.append(f"{clean} {next_clean}")

        # Compliance keywords
        keywords = ["vendor", "exclusivity", "marketing", "Q3", "procurement"]
        for kw in keywords:
            if kw.lower() in query.lower():
                candidates.append(kw)

        return list(dict.fromkeys(candidates))   # Deduplicate preserving order

    def _phase_b_graph(self, anchor_entities: list[dict]) -> list[TraversalHop]:
        """Run multi-hop graph traversal from all anchor entities."""
        all_hops: list[TraversalHop] = []
        seen_hop_keys = set()

        for entity in anchor_entities:
            traversal = neo4j_client.multi_hop_traversal(
                start_entity_id=entity["id"],
                max_hops=settings.MAX_GRAPH_HOPS,
            )
            for hop in traversal.hops:
                key = (hop.from_entity, hop.relationship, hop.to_entity)
                if key not in seen_hop_keys:
                    seen_hop_keys.add(key)
                    all_hops.append(hop)

        return all_hops

    # ─── Phase C: CRAG Validation ──────────────────────────────────────────────

    def _phase_c_crag(
        self,
        query: str,
        chunks: list[dict],
    ) -> tuple[list[dict], float]:
        """
        Score each chunk for relevance to the query.
        Filter out chunks below threshold.
        Returns (validated_chunks, average_score).
        """
        if not chunks:
            return [], 0.0

        scored = crag_validator.score_chunks(query, chunks)
        validated = [
            c for c in scored
            if c.get("crag_score", 0) >= settings.CRAG_CONFIDENCE_THRESHOLD
        ]

        if not validated:
            # Fallback: take top-3 even if below threshold
            validated = scored[:3]
            logger.warning("CRAG: no chunks above threshold, using top-3 fallback")

        avg_score = sum(c.get("crag_score", 0) for c in validated) / len(validated)
        return validated, avg_score


# Singleton
hybrid_retriever = HybridRetriever()
