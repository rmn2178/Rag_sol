"""
graph/schema.py
Defines all node types, edge types, and their expected properties.
This is the ontology of the compliance knowledge graph.
"""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel


# ─── Node Types ───────────────────────────────────────────────────────────────

class NodeType(str, Enum):
    PERSON       = "Person"
    ROLE         = "Role"
    DEPARTMENT   = "Department"
    VENDOR       = "Vendor"
    DOCUMENT     = "Document"
    CLAUSE       = "Clause"
    POLICY       = "Policy"
    TRANSACTION  = "Transaction"
    RESOLUTION   = "Resolution"
    SPEND_CATEGORY = "SpendCategory"
    DATE         = "Date"


# ─── Edge (Relationship) Types ─────────────────────────────────────────────────

class EdgeType(str, Enum):
    # Person relationships
    HAS_ROLE          = "HAS_ROLE"          # (Person)-[HAS_ROLE {since, until}]->(Role)
    REPORTS_TO        = "REPORTS_TO"        # (Person)-[REPORTS_TO]->(Person)
    MEMBER_OF         = "MEMBER_OF"         # (Person)-[MEMBER_OF]->(Department)

    # Approval / action
    APPROVED_BY       = "APPROVED_BY"       # (Transaction)-[APPROVED_BY {date, channel}]->(Person)
    SIGNED_BY         = "SIGNED_BY"         # (Document)-[SIGNED_BY]->(Person)

    # Authority / restriction
    BOUND_BY          = "BOUND_BY"          # (Role)-[BOUND_BY]->(Policy|Resolution)
    AUTHORISED_FOR    = "AUTHORISED_FOR"    # (Role)-[AUTHORISED_FOR {threshold}]->(SpendCategory)
    RESTRICTS         = "RESTRICTS"         # (Policy)-[RESTRICTS]->(SpendCategory|Vendor)

    # Document relationships
    CONTAINS_CLAUSE   = "CONTAINS_CLAUSE"   # (Document)-[CONTAINS_CLAUSE]->(Clause)
    SUPERSEDES        = "SUPERSEDES"        # (Policy)-[SUPERSEDES]->(Policy)
    REFERENCES        = "REFERENCES"        # (Clause)-[REFERENCES]->(Clause|Document)

    # Conflict / compliance
    CONFLICTS_WITH    = "CONFLICTS_WITH"    # (Clause|Transaction)-[CONFLICTS_WITH]->(Clause|Policy)
    GOVERNED_BY       = "GOVERNED_BY"       # (Vendor|SpendCategory)-[GOVERNED_BY]->(Document)

    # Temporal
    EFFECTIVE_FROM    = "EFFECTIVE_FROM"    # (Policy|Role)-[EFFECTIVE_FROM]->(Date)
    EFFECTIVE_UNTIL   = "EFFECTIVE_UNTIL"   # (Policy|Role)-[EFFECTIVE_UNTIL]->(Date)


# ─── Pydantic Models for Extracted Entities ────────────────────────────────────

class ExtractedEntity(BaseModel):
    id: str                        # Unique identifier (slug or UUID)
    type: NodeType
    name: str
    properties: dict = {}          # Additional key-value pairs
    source_doc: Optional[str] = None
    source_page: Optional[int] = None


class ExtractedRelationship(BaseModel):
    source_id: str                 # Entity ID
    target_id: str                 # Entity ID
    type: EdgeType
    properties: dict = {}          # e.g. {"since": "2024-10-01", "threshold": 50000}
    source_doc: Optional[str] = None


class ExtractionResult(BaseModel):
    """Output of the entity-relation extraction step for a single chunk."""
    entities: list[ExtractedEntity] = []
    relationships: list[ExtractedRelationship] = []
    potential_conflicts: list[dict] = []   # Pre-flagged contradictions
    chunk_id: str = ""
    source_doc: str = ""


# ─── Graph Traversal Result ────────────────────────────────────────────────────

class TraversalHop(BaseModel):
    """One hop in a multi-hop graph traversal."""
    from_entity: str
    from_type: str
    relationship: str
    to_entity: str
    to_type: str
    properties: dict = {}
    source_doc: Optional[str] = None
    page: Optional[int] = None


class TraversalResult(BaseModel):
    """Full multi-hop traversal chain."""
    query: str
    hops: list[TraversalHop] = []
    entry_entities: list[str] = []
    terminal_entities: list[str] = []
    total_hops: int = 0


# ─── Compliance Determination ──────────────────────────────────────────────────

class ConflictType(str, Enum):
    AUTHORITY_OVERRIDE   = "AUTHORITY_OVERRIDE"
    TEMPORAL_VIOLATION   = "TEMPORAL_VIOLATION"
    POLICY_CONTRADICTION = "POLICY_CONTRADICTION"
    THRESHOLD_BREACH     = "THRESHOLD_BREACH"
    EXCLUSIVITY_BREACH   = "EXCLUSIVITY_BREACH"


class ComplianceDetermination(BaseModel):
    """Final output of the Critic Agent."""
    status: str                            # COMPLIANT | CONFLICT | INSUFFICIENT_EVIDENCE
    confidence: float                      # 0.0 – 1.0
    conflict_type: Optional[ConflictType] = None
    summary: str = ""
    reasoning_chain: list[str] = []        # Human-readable hop descriptions
    traversal: Optional[TraversalResult] = None
    conflicting_docs: list[dict] = []      # [{doc_a, doc_b, contradiction}]
    evidence: list[dict] = []             # [{source, page, excerpt}]
    recommended_action: str = ""
    hops_traversed: int = 0
