"""
agents/retriever_agent.py
Retriever Agent — thin wrapper around HybridRetriever for use in LangGraph nodes.
Provides additional logging and state management for the agentic loop.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loguru import logger
from retrieval.hybrid_retriever import hybrid_retriever, RetrievalContext


class RetrieverAgent:
    """
    Wraps HybridRetriever with agent-level context:
    - Tracks iterations
    - Expands hop depth on retry
    - Logs retrieval quality metrics
    """

    def retrieve(
        self,
        query: str,
        sub_queries: list[str],
        iteration: int = 1,
    ) -> RetrievalContext:
        """
        Execute hybrid retrieval. On subsequent iterations (retry after low confidence),
        we expand sub-queries to cast a wider net.
        """
        if iteration > 1:
            # On retry: add broader fallback sub-queries
            fallback = [
                f"compliance policy restrictions related to: {query}",
                f"authority and approval rules for: {query}",
            ]
            sub_queries = list(dict.fromkeys(sub_queries + fallback))
            logger.info("[Retriever] Iteration {}: expanded to {} sub-queries", iteration, len(sub_queries))

        ctx = hybrid_retriever.retrieve(query=query, sub_queries=sub_queries)

        logger.info(
            "[Retriever] Result: {} vector chunks, {} graph hops, CRAG score={:.2f}, complete={}",
            len(ctx.vector_chunks),
            len(ctx.graph_hops),
            ctx.average_crag_score,
            ctx.evidence_complete,
        )
        return ctx


retriever_agent = RetrieverAgent()
