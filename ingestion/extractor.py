"""
ingestion/extractor.py
Entity-Relation Extraction using Ollama (llama3.1:8b).
Reads document chunks and outputs structured graph-ready entities and relationships.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import re
import uuid
from typing import Optional

from langchain_ollama import OllamaLLM
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings
from graph.schema import (
    ExtractedEntity, ExtractedRelationship, ExtractionResult,
    NodeType, EdgeType,
)
from ingestion.parser import ParsedChunk


# ─── Extraction Prompt ─────────────────────────────────────────────────────────

EXTRACTION_SYSTEM_PROMPT = """You are a compliance knowledge graph builder.
Your job is to extract entities and relationships from corporate documents to build a knowledge graph for compliance analysis.

Extract the following entity types:
- Person: employees, executives, signatories (properties: name, employee_id, department)
- Role: job titles, positions (properties: title, authority_level, effective_date)
- Vendor: suppliers, contractors (properties: name, contract_id, category)
- Document: contracts, policies, agreements (properties: name, document_id, document_type, date)
- Clause: specific clauses in documents (properties: number, restriction_type, text_summary)
- Policy: company policies, board resolutions (properties: name, version, effective_date)
- Transaction: financial approvals, spend events (properties: amount, currency, date, category)
- SpendCategory: spend categories like "Marketing/Vendor", "IT Hardware" (properties: name)
- Resolution: board resolutions (properties: number, date, scope)

Extract the following relationship types:
- HAS_ROLE: (Person)-[HAS_ROLE {since, until}]->(Role)
- REPORTS_TO: (Person)-[REPORTS_TO]->(Person)
- APPROVED_BY: (Transaction)-[APPROVED_BY {date, channel}]->(Person)
- BOUND_BY: (Role)-[BOUND_BY]->(Policy)
- AUTHORISED_FOR: (Role)-[AUTHORISED_FOR {threshold}]->(SpendCategory)
- RESTRICTS: (Policy)-[RESTRICTS]->(SpendCategory or Vendor)
- CONTAINS_CLAUSE: (Document)-[CONTAINS_CLAUSE]->(Clause)
- CONFLICTS_WITH: (Clause or Transaction)-[CONFLICTS_WITH {description}]->(Clause or Policy)
- GOVERNED_BY: (Vendor or SpendCategory)-[GOVERNED_BY]->(Document)
- SUPERSEDES: (Policy)-[SUPERSEDES]->(Policy)

IMPORTANT RULES:
1. Generate stable IDs: use slugified names (e.g. "marcus-chen", "vendor-exclusivity-clause-7-3")
2. If two entities might conflict, add a CONFLICTS_WITH edge with a description
3. Return ONLY valid JSON, no markdown, no explanation
4. Extract conservatively — only what is explicitly stated in the text

Return this exact JSON structure:
{
  "entities": [
    {"id": "slug-id", "type": "Person|Role|Vendor|...", "name": "Display Name", "properties": {}}
  ],
  "relationships": [
    {"source_id": "slug-id", "target_id": "slug-id", "type": "HAS_ROLE", "properties": {}}
  ],
  "potential_conflicts": [
    {"description": "...", "entity_a": "slug-id", "entity_b": "slug-id"}
  ]
}"""


EXTRACTION_USER_TEMPLATE = """Extract entities and relationships from this corporate document chunk.

Document: {source_doc}
Page: {page}
Section: {section}
Element Type: {element_type}

--- TEXT ---
{text}
--- END TEXT ---

Return ONLY the JSON object. No markdown fences."""


class EntityRelationExtractor:
    """Extracts entities and relationships from document chunks using Ollama."""

    def __init__(self):
        self._llm: Optional[OllamaLLM] = None

    def _get_llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM(
                model=settings.OLLAMA_LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.0,          # Deterministic extraction
                format="json",            # Force JSON output mode
                num_predict=2048,
            )
        return self._llm

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def extract(self, chunk: ParsedChunk) -> ExtractionResult:
        """Extract entities and relationships from a single chunk."""
        if len(chunk.text.strip()) < 30:
            return ExtractionResult(chunk_id=str(uuid.uuid4()), source_doc=chunk.source_file)

        prompt = EXTRACTION_USER_TEMPLATE.format(
            source_doc=chunk.doc_name,
            page=chunk.page,
            section=chunk.section or "Unknown",
            element_type=chunk.element_type,
            text=chunk.text[:3000],   # Trim to avoid context overflow
        )

        llm = self._get_llm()
        try:
            full_prompt = f"{EXTRACTION_SYSTEM_PROMPT}\n\n{prompt}"
            raw = llm.invoke(full_prompt)
            return self._parse_response(raw, chunk)
        except Exception as e:
            logger.error("Extraction failed for chunk from {}: {}", chunk.source_file, e)
            return ExtractionResult(chunk_id=str(uuid.uuid4()), source_doc=chunk.source_file)

    def _parse_response(self, raw: str, chunk: ParsedChunk) -> ExtractionResult:
        """Parse LLM JSON response into typed extraction result."""
        # Strip markdown fences if present
        cleaned = re.sub(r"```json|```", "", raw).strip()

        # Find JSON object
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            logger.warning("No JSON found in extraction response")
            return ExtractionResult(chunk_id=str(uuid.uuid4()), source_doc=chunk.source_file)

        try:
            data = json.loads(match.group())
        except json.JSONDecodeError as e:
            logger.warning("JSON parse error: {}", e)
            return ExtractionResult(chunk_id=str(uuid.uuid4()), source_doc=chunk.source_file)

        entities = []
        for e in data.get("entities", []):
            try:
                node_type = NodeType(e.get("type", "Document"))
                entities.append(ExtractedEntity(
                    id=self._slugify(e.get("id", e.get("name", str(uuid.uuid4())))),
                    type=node_type,
                    name=e.get("name", "Unknown"),
                    properties=e.get("properties", {}),
                    source_doc=chunk.doc_name,
                    source_page=chunk.page,
                ))
            except (ValueError, KeyError) as ex:
                logger.debug("Skipping malformed entity: {} — {}", e, ex)

        relationships = []
        for r in data.get("relationships", []):
            try:
                edge_type = EdgeType(r.get("type", "REFERENCES"))
                relationships.append(ExtractedRelationship(
                    source_id=self._slugify(r.get("source_id", "")),
                    target_id=self._slugify(r.get("target_id", "")),
                    type=edge_type,
                    properties=r.get("properties", {}),
                    source_doc=chunk.doc_name,
                ))
            except (ValueError, KeyError) as ex:
                logger.debug("Skipping malformed relationship: {} — {}", r, ex)

        return ExtractionResult(
            entities=entities,
            relationships=relationships,
            potential_conflicts=data.get("potential_conflicts", []),
            chunk_id=str(uuid.uuid4()),
            source_doc=chunk.source_file,
        )

    @staticmethod
    def _slugify(text: str) -> str:
        """Convert a string to a stable slug ID."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s-]", "", text)
        text = re.sub(r"[\s_]+", "-", text)
        return text[:80]

    def extract_batch(self, chunks: list[ParsedChunk]) -> list[ExtractionResult]:
        """Extract from multiple chunks, logging progress."""
        results = []
        total = len(chunks)
        for i, chunk in enumerate(chunks, start=1):
            logger.info("Extracting chunk {}/{}", i, total)
            results.append(self.extract(chunk))
        return results


# Singleton
extractor = EntityRelationExtractor()
