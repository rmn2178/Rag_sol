"""
retrieval/crag.py
Corrective RAG (CRAG) — scores retrieved chunks for relevance to the query.
Filters noise before passing evidence to the Critic Agent.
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


CRAG_PROMPT = """You are a compliance evidence evaluator.
Score how relevant this document chunk is to answering the given compliance query.

Query: {query}

Document chunk (from: {source}, page: {page}):
{text}

Rate the relevance on a scale of 0.0 to 1.0:
- 1.0: Directly answers or provides key evidence for the query
- 0.8: Strongly relevant, provides supporting context
- 0.6: Moderately relevant, tangentially related
- 0.4: Weakly relevant, background info only
- 0.2: Barely relevant
- 0.0: Not relevant at all

Also briefly explain why (1 sentence).

Return ONLY this JSON (no markdown):
{{"score": 0.0, "reason": "..."}}"""


class CRAGValidator:
    """
    Corrective RAG validator.
    Scores each retrieved chunk for relevance to the compliance query.
    """

    def __init__(self):
        self._llm: Optional[OllamaLLM] = None

    def _get_llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM(
                model=settings.OLLAMA_LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.0,
                format="json",
                num_predict=256,
            )
        return self._llm

    def score_chunk(self, query: str, chunk: dict) -> dict:
        """Score a single chunk for relevance. Returns chunk with crag_score added."""
        meta = chunk.get("metadata", {})
        prompt = CRAG_PROMPT.format(
            query=query,
            source=meta.get("doc_name", "Unknown"),
            page=meta.get("page", "?"),
            text=chunk.get("text", "")[:800],
        )

        llm = self._get_llm()
        try:
            raw = llm.invoke(prompt)
            cleaned = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                data = json.loads(match.group())
                score = float(data.get("score", 0.5))
                reason = data.get("reason", "")
            else:
                score = 0.5
                reason = "Could not parse score"
        except Exception as e:
            logger.debug("CRAG score failed: {}", e)
            score = 0.5
            reason = "Scoring error"

        return {**chunk, "crag_score": score, "crag_reason": reason}

    def score_chunks(self, query: str, chunks: list[dict]) -> list[dict]:
        """Score all chunks and sort by crag_score descending."""
        scored = []
        for chunk in chunks:
            scored.append(self.score_chunk(query, chunk))
        scored.sort(key=lambda x: x.get("crag_score", 0), reverse=True)
        return scored


# Singleton
crag_validator = CRAGValidator()
