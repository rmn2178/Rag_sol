"""
agents/planner.py
Planner Agent — decomposes a high-level compliance query into targeted sub-queries.
Exported as a standalone callable for use in the LangGraph node.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import re
from typing import Optional

from langchain_ollama import OllamaLLM
from loguru import logger

from config.settings import settings


PLANNER_PROMPT = """You are a compliance query planner for an enterprise knowledge graph system.

Your task: Break a compliance query into 3-4 specific sub-queries that together will retrieve all the evidence needed to answer the original question.

Each sub-query should target ONE of these evidence types:
1. PERSON AUTHORITY — Who is the person and what is their current role/authority level?
2. POLICY/CLAUSE — What does the relevant policy, resolution, or contract clause say?
3. TRANSACTION/EVENT — What exactly happened (the approval, the spend, the action)?
4. CONFLICT CHECK — Does the transaction/approval conflict with the policy?

Original query: {query}

Return ONLY a JSON array of 3-4 sub-query strings. No markdown, no explanation:
["sub-query 1", "sub-query 2", "sub-query 3", "sub-query 4"]"""


class PlannerAgent:
    def __init__(self):
        self._llm: Optional[OllamaLLM] = None

    def _get_llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM(
                model=settings.OLLAMA_LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.0,
                format="json",
                num_predict=512,
            )
        return self._llm

    def decompose(self, query: str) -> list[str]:
        """Decompose a compliance query into sub-queries."""
        prompt = PLANNER_PROMPT.format(query=query)
        llm = self._get_llm()

        try:
            raw = llm.invoke(prompt)
            cleaned = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if match:
                sub_queries = json.loads(match.group())
                if isinstance(sub_queries, list) and all(isinstance(q, str) for q in sub_queries):
                    logger.info("[Planner] Decomposed into {} sub-queries", len(sub_queries))
                    for i, sq in enumerate(sub_queries, 1):
                        logger.debug("  SQ{}: {}", i, sq)
                    return sub_queries
        except Exception as e:
            logger.warning("[Planner] Decomposition failed: {} — using original query", e)

        return [query]


planner_agent = PlannerAgent()
