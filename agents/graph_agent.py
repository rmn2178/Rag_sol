"""
agents/graph_agent.py
LangGraph state machine — orchestrates the full GraphRAG compliance pipeline.

State flow:
  START → planner → retriever → critic → [CONFLICT | COMPLIANT | EXPAND | INSUFFICIENT] → END
                                  ↑_________|  (if confidence < threshold, expand hops)
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
from typing import TypedDict, Annotated, Optional
import operator

from langchain_ollama import OllamaLLM
from langgraph.graph import StateGraph, END
from loguru import logger

from config.settings import settings
from graph.schema import ComplianceDetermination
from retrieval.hybrid_retriever import hybrid_retriever, RetrievalContext
from agents.critic import critic_agent


# ─── Graph State ──────────────────────────────────────────────────────────────

class ComplianceState(TypedDict):
    """Shared state passed between all nodes in the graph."""
    query: str
    sub_queries: list[str]
    retrieval_ctx: Optional[RetrievalContext]
    determination: Optional[ComplianceDetermination]
    iteration: int          # How many retrieval loops we've done
    max_iterations: int
    status: str             # running | complete | error
    error: str
    elapsed_ms: float
    start_time: float


# ─── Node Functions ────────────────────────────────────────────────────────────

def planner_node(state: ComplianceState) -> ComplianceState:
    """
    Planner Agent: decomposes the compliance query into targeted sub-queries.
    Uses Ollama to generate sub-questions that cover entity lookups, 
    authority checks, and document relationships.
    """
    logger.info("[Planner] Decomposing query: {}", state["query"])

    llm = OllamaLLM(
        model=settings.OLLAMA_LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0.0,
        num_predict=512,
    )

    planner_prompt = f"""You are a compliance query planner.
Break the following compliance query into 3-4 specific sub-queries that will help retrieve relevant evidence.
Focus on: person roles/authority, document clauses, vendor restrictions, temporal validity.

Query: {state["query"]}

Return ONLY a JSON array of sub-query strings, no markdown:
["sub-query 1", "sub-query 2", "sub-query 3"]"""

    try:
        raw = llm.invoke(planner_prompt)
        # Extract JSON array
        import re, json
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            sub_queries = json.loads(match.group())
            # Validate it's a list of strings
            if isinstance(sub_queries, list) and all(isinstance(q, str) for q in sub_queries):
                logger.info("[Planner] Generated {} sub-queries", len(sub_queries))
                return {**state, "sub_queries": sub_queries}
    except Exception as e:
        logger.warning("[Planner] Decomposition failed, using original query: {}", e)

    # Fallback: use original query
    return {**state, "sub_queries": [state["query"]]}


def retriever_node(state: ComplianceState) -> ComplianceState:
    """
    Retriever Agent: executes Phase A + B + C hybrid retrieval.
    Uses sub_queries from the planner.
    """
    logger.info("[Retriever] Starting hybrid retrieval (iteration {})", state["iteration"] + 1)

    ctx = hybrid_retriever.retrieve(
        query=state["query"],
        sub_queries=state["sub_queries"],
    )

    return {**state, "retrieval_ctx": ctx, "iteration": state["iteration"] + 1}


def critic_node(state: ComplianceState) -> ComplianceState:
    """
    Critic Agent: reviews evidence and produces compliance determination.
    """
    logger.info("[Critic] Evaluating evidence...")
    ctx = state["retrieval_ctx"]
    determination = critic_agent.evaluate(state["query"], ctx)

    return {
        **state,
        "determination": determination,
        "elapsed_ms": (time.time() - state["start_time"]) * 1000,
    }


# ─── Routing Logic ─────────────────────────────────────────────────────────────

def route_after_critic(state: ComplianceState) -> str:
    """
    Decide next step after Critic evaluation.
    - If high confidence → END
    - If low confidence and iterations remaining → expand (re-retrieve)
    - If max iterations reached → END anyway
    """
    det = state["determination"]
    iteration = state["iteration"]
    max_iter = state["max_iterations"]

    if det is None:
        return "end"

    # High confidence: done
    if det.confidence >= settings.CRITIC_CONFIDENCE_THRESHOLD:
        logger.info("[Router] High confidence ({:.2f}) → END", det.confidence)
        return "end"

    # Low confidence but iterations remaining: expand retrieval
    if iteration < max_iter:
        logger.info(
            "[Router] Low confidence ({:.2f}), iteration {}/{} → expand",
            det.confidence, iteration, max_iter,
        )
        return "expand"

    # Max iterations: end anyway
    logger.info("[Router] Max iterations reached → END")
    return "end"


# ─── Build Graph ───────────────────────────────────────────────────────────────

def build_compliance_graph() -> StateGraph:
    """Construct the LangGraph state machine."""
    graph = StateGraph(ComplianceState)

    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("critic", critic_node)

    # Edges
    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "critic")

    # Conditional routing after critic
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "end": END,
            "expand": "retriever",  # Loop back for more evidence
        },
    )

    return graph.compile()


# ─── Main Entry Point ──────────────────────────────────────────────────────────

class ComplianceEngine:
    """High-level interface for running compliance queries."""

    def __init__(self):
        self._graph = build_compliance_graph()

    def query(self, query: str, max_iterations: int = 2) -> ComplianceDetermination:
        """
        Run a compliance query through the full GraphRAG pipeline.
        Returns a ComplianceDetermination with status, confidence, and evidence.
        """
        logger.info("=" * 60)
        logger.info("COMPLIANCE QUERY: {}", query)
        logger.info("=" * 60)

        initial_state: ComplianceState = {
            "query": query,
            "sub_queries": [],
            "retrieval_ctx": None,
            "determination": None,
            "iteration": 0,
            "max_iterations": max_iterations,
            "status": "running",
            "error": "",
            "elapsed_ms": 0.0,
            "start_time": time.time(),
        }

        try:
            final_state = self._graph.invoke(initial_state)
            det = final_state.get("determination")
            if det:
                det.hops_traversed = len(
                    final_state["retrieval_ctx"].graph_hops
                    if final_state.get("retrieval_ctx") else []
                )
                logger.info(
                    "Query complete: status={}, confidence={:.2f}, hops={}, time={:.0f}ms",
                    det.status, det.confidence, det.hops_traversed, final_state["elapsed_ms"],
                )
                return det
            else:
                raise ValueError("No determination produced")

        except Exception as e:
            logger.error("Compliance engine error: {}", e)
            return ComplianceDetermination(
                status="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                summary=f"System error: {str(e)}",
                recommended_action="Check system logs and retry.",
            )


# Singleton
engine = ComplianceEngine()
