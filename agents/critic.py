"""
agents/critic.py
The Critic Agent — reviews assembled evidence, detects conflicts, scores confidence.
This is the core of what makes GraphRAG "provably compliant" vs "probably correct".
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
from graph.schema import ComplianceDetermination, ConflictType, TraversalResult
from retrieval.hybrid_retriever import RetrievalContext


# ─── Critic Prompt ─────────────────────────────────────────────────────────────

CRITIC_SYSTEM = """You are a senior compliance officer AI assistant.
Your job is to analyse retrieved evidence from a corporate compliance knowledge graph and determine:
1. Whether a compliance violation or conflict exists
2. What type of conflict it is
3. How confident you are (0.0–1.0)
4. A clear human-readable explanation with evidence citations
5. A recommended action

You must:
- Check temporal consistency (was the authority valid AT THE TIME of the action?)
- Detect contradictions between documents (approval exists but policy prohibits it)
- Check authority chains (did the person have permission to do what they did?)
- Flag missing evidence gaps (insufficient data = INSUFFICIENT_EVIDENCE, not COMPLIANT)

Status options:
- COMPLIANT: Evidence clearly shows no violation
- CONFLICT: Evidence shows a clear violation or contradiction
- INSUFFICIENT_EVIDENCE: Not enough evidence to determine either way

Return ONLY valid JSON with this structure:
{
  "status": "COMPLIANT|CONFLICT|INSUFFICIENT_EVIDENCE",
  "confidence": 0.0,
  "conflict_type": "AUTHORITY_OVERRIDE|TEMPORAL_VIOLATION|POLICY_CONTRADICTION|THRESHOLD_BREACH|EXCLUSIVITY_BREACH|null",
  "summary": "One paragraph plain-English determination",
  "reasoning_chain": ["Step 1: ...", "Step 2: ...", "Step 3: ..."],
  "conflicting_docs": [
    {"doc_a": "...", "doc_b": "...", "contradiction": "..."}
  ],
  "recommended_action": "What the compliance officer should do next"
}"""

CRITIC_USER = """Analyse this compliance evidence and determine the compliance status.

=== ORIGINAL QUERY ===
{query}

=== GRAPH TRAVERSAL CHAIN ===
{traversal_text}

=== DOCUMENT EVIDENCE ===
{evidence_text}

=== EVIDENCE QUALITY ===
Average CRAG confidence score: {crag_score:.2f}
Number of graph hops: {num_hops}
Number of evidence chunks: {num_chunks}

Return ONLY the JSON compliance determination. No markdown."""


class CriticAgent:
    """
    Reviews assembled evidence for compliance conflicts.
    The gatekeeper before any answer is generated.
    """

    def __init__(self):
        self._llm: Optional[OllamaLLM] = None

    def _get_llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM(
                model=settings.OLLAMA_LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.1,   # Slight temperature for nuanced reasoning
                format="json",
                num_predict=2048,
            )
        return self._llm

    def evaluate(self, query: str, ctx: RetrievalContext) -> ComplianceDetermination:
        """
        Core evaluation: review all evidence and produce a compliance determination.
        """
        if not ctx.validated_chunks and not ctx.graph_hops:
            return ComplianceDetermination(
                status="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                summary="No relevant evidence found in the knowledge base for this query.",
                recommended_action="Manually review source documents or ingest more data.",
            )

        traversal_text = self._format_traversal(ctx.graph_hops)
        evidence_text = self._format_evidence(ctx.validated_chunks)

        prompt_user = CRITIC_USER.format(
            query=query,
            traversal_text=traversal_text,
            evidence_text=evidence_text,
            crag_score=ctx.average_crag_score,
            num_hops=len(ctx.graph_hops),
            num_chunks=len(ctx.validated_chunks),
        )

        full_prompt = f"{CRITIC_SYSTEM}\n\n{prompt_user}"
        llm = self._get_llm()

        try:
            raw = llm.invoke(full_prompt)
            determination = self._parse_determination(raw, ctx)
            logger.info(
                "Critic: status={}, confidence={:.2f}",
                determination.status,
                determination.confidence,
            )
            return determination
        except Exception as e:
            logger.error("Critic evaluation failed: {}", e)
            return ComplianceDetermination(
                status="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                summary=f"Evaluation failed due to internal error: {e}",
                recommended_action="Retry query or check system logs.",
            )

    def _format_traversal(self, hops) -> str:
        if not hops:
            return "No graph traversal data available."
        lines = []
        for i, hop in enumerate(hops, 1):
            props_str = ""
            if hop.properties:
                props_str = f" [{', '.join(f'{k}={v}' for k, v in hop.properties.items() if v)}]"
            lines.append(
                f"Hop {i}: ({hop.from_entity} [{hop.from_type}]) "
                f"--[{hop.relationship}]{props_str}--> "
                f"({hop.to_entity} [{hop.to_type}])"
            )
            if hop.source_doc:
                lines[-1] += f"  ← Source: {hop.source_doc}"
        return "\n".join(lines)

    def _format_evidence(self, chunks: list[dict]) -> str:
        if not chunks:
            return "No document evidence available."
        parts = []
        for i, chunk in enumerate(chunks[:6], 1):   # Limit to avoid context overflow
            meta = chunk.get("metadata", {})
            score = chunk.get("crag_score", chunk.get("score", 0))
            parts.append(
                f"[Doc {i}] {meta.get('doc_name', 'Unknown')} "
                f"| Page {meta.get('page', '?')} "
                f"| Relevance: {score:.2f}\n"
                f"{chunk['text'][:500]}"
            )
        return "\n\n".join(parts)

    def _parse_determination(
        self,
        raw: str,
        ctx: RetrievalContext,
    ) -> ComplianceDetermination:
        """Parse LLM JSON output into a ComplianceDetermination."""
        cleaned = re.sub(r"```json|```", "", raw).strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)

        if not match:
            raise ValueError("No JSON found in Critic response")

        data = json.loads(match.group())

        # Parse conflict type safely
        conflict_type = None
        raw_ct = data.get("conflict_type")
        if raw_ct and raw_ct != "null":
            try:
                conflict_type = ConflictType(raw_ct)
            except ValueError:
                logger.debug("Unknown conflict type: {}", raw_ct)

        # Build evidence list from validated chunks
        evidence = []
        for chunk in ctx.validated_chunks:
            meta = chunk.get("metadata", {})
            evidence.append({
                "source": meta.get("doc_name", "Unknown"),
                "page": meta.get("page", "?"),
                "excerpt": chunk["text"][:200] + "...",
                "score": chunk.get("crag_score", chunk.get("score", 0)),
            })

        return ComplianceDetermination(
            status=data.get("status", "INSUFFICIENT_EVIDENCE"),
            confidence=float(data.get("confidence", 0.0)),
            conflict_type=conflict_type,
            summary=data.get("summary", ""),
            reasoning_chain=data.get("reasoning_chain", []),
            traversal=ctx.traversal,
            conflicting_docs=data.get("conflicting_docs", []),
            evidence=evidence,
            recommended_action=data.get("recommended_action", ""),
            hops_traversed=len(ctx.graph_hops),
        )


# Singleton
critic_agent = CriticAgent()
