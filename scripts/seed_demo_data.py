"""
scripts/seed_demo_data.py
Seeds the Marcus Incident scenario into Neo4j (graph) and ChromaDB (vector store).
Run this once after setup: python scripts/seed_demo_data.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loguru import logger
from graph.neo4j_client import neo4j_client
from graph.schema import (
    ExtractedEntity, ExtractedRelationship,
    NodeType, EdgeType,
)
from ingestion.parser import ParsedChunk
from retrieval.vector_store import vector_store


# ─── Demo Entities ─────────────────────────────────────────────────────────────

ENTITIES = [
    # People
    ExtractedEntity(
        id="marcus-chen",
        type=NodeType.PERSON,
        name="Marcus Chen",
        properties={"employee_id": "EMP-1847", "department": "Marketing"},
        source_doc="HR_Records_2024",
    ),
    ExtractedEntity(
        id="sarah-williams",
        type=NodeType.PERSON,
        name="Sarah Williams",
        properties={"employee_id": "EMP-0512", "department": "Legal"},
        source_doc="HR_Records_2024",
    ),

    # Roles
    ExtractedEntity(
        id="role-marketing-director",
        type=NodeType.ROLE,
        name="Marketing Director",
        properties={"authority_level": "L3", "spend_threshold": "25000"},
        source_doc="Authority_Matrix_2023",
    ),
    ExtractedEntity(
        id="role-vp-procurement",
        type=NodeType.ROLE,
        name="VP of Procurement",
        properties={"authority_level": "L4", "spend_threshold": "0"},  # Restricted
        source_doc="Board_Resolution_2023_14",
    ),

    # Vendors
    ExtractedEntity(
        id="supplier-x",
        type=NodeType.VENDOR,
        name="SupplierX Corp",
        properties={"contract_id": "VEND-2022-089", "category": "Marketing/Vendor"},
        source_doc="SupplierX_Exclusivity_Agreement_2022",
    ),

    # Documents
    ExtractedEntity(
        id="doc-exclusivity-agreement-2022",
        type=NodeType.DOCUMENT,
        name="SupplierX Exclusivity Agreement 2022",
        properties={"document_type": "Contract", "date": "2022-03-15", "status": "Active"},
        source_doc="SupplierX_Exclusivity_Agreement_2022",
    ),
    ExtractedEntity(
        id="doc-board-resolution-2023-14",
        type=NodeType.DOCUMENT,
        name="Board Resolution 2023-14",
        properties={"document_type": "Resolution", "date": "2023-09-01"},
        source_doc="Board_Resolution_2023_14",
    ),

    # Clauses
    ExtractedEntity(
        id="clause-7-3-exclusivity",
        type=NodeType.CLAUSE,
        name="Clause 7.3 — Vendor Exclusivity",
        properties={
            "number": "7.3",
            "restriction_type": "EXCLUSIVITY",
            "text_summary": "GlobalTech Corp shall not engage with competing vendors in the Marketing/Vendor category without prior written consent from SupplierX Corp during the contract period.",
        },
        source_doc="SupplierX_Exclusivity_Agreement_2022",
    ),

    # Policies / Resolutions
    ExtractedEntity(
        id="policy-board-resolution-2023-14",
        type=NodeType.RESOLUTION,
        name="Board Resolution 2023-14: Procurement Authority Matrix",
        properties={
            "number": "2023-14",
            "board_date": "2023-09-01",
            "scope": "Defines signing authority levels for all procurement categories",
            "effective_date": "2023-09-01",
        },
        source_doc="Board_Resolution_2023_14",
    ),

    # Spend Categories
    ExtractedEntity(
        id="spend-cat-marketing-vendor",
        type=NodeType.SPEND_CATEGORY,
        name="Marketing/Vendor",
        properties={"description": "External vendor spend for marketing campaigns"},
        source_doc="Authority_Matrix_2023",
    ),

    # Transactions
    ExtractedEntity(
        id="txn-q3-marketing-spend-2024",
        type=NodeType.TRANSACTION,
        name="Q3 Marketing Spend 2024",
        properties={
            "amount": "85000",
            "currency": "USD",
            "date": "2024-10-15",
            "category": "Marketing/Vendor",
            "vendor": "SupplierX Corp",
            "channel": "Slack #procurement-approvals",
        },
        source_doc="Slack_Procurement_Approvals",
    ),
]


# ─── Demo Relationships ────────────────────────────────────────────────────────

RELATIONSHIPS = [
    # Marcus's role change — KEY: old role had different authority
    ExtractedRelationship(
        source_id="marcus-chen",
        target_id="role-marketing-director",
        type=EdgeType.HAS_ROLE,
        properties={"since": "2019-06-01", "until": "2024-09-30"},
        source_doc="HR_Records_2024",
    ),
    ExtractedRelationship(
        source_id="marcus-chen",
        target_id="role-vp-procurement",
        type=EdgeType.HAS_ROLE,
        properties={"since": "2024-10-01", "until": ""},  # Current role
        source_doc="HR_Records_2024",
    ),

    # Q3 spend was approved by Marcus
    ExtractedRelationship(
        source_id="txn-q3-marketing-spend-2024",
        target_id="marcus-chen",
        type=EdgeType.APPROVED_BY,
        properties={"date": "2024-10-15", "channel": "Slack #procurement-approvals"},
        source_doc="Slack_Procurement_Approvals",
    ),

    # VP Procurement role is bound by Board Resolution
    ExtractedRelationship(
        source_id="role-vp-procurement",
        target_id="policy-board-resolution-2023-14",
        type=EdgeType.BOUND_BY,
        properties={},
        source_doc="Board_Resolution_2023_14",
    ),

    # Board Resolution RESTRICTS Marketing/Vendor category for VP Procurement
    ExtractedRelationship(
        source_id="policy-board-resolution-2023-14",
        target_id="spend-cat-marketing-vendor",
        type=EdgeType.RESTRICTS,
        properties={
            "reason": "VP Procurement role has zero signing authority for Marketing/Vendor spend — must escalate to CFO",
            "effective_date": "2023-09-01",
        },
        source_doc="Board_Resolution_2023_14",
    ),

    # Marketing/Vendor category is governed by exclusivity agreement
    ExtractedRelationship(
        source_id="spend-cat-marketing-vendor",
        target_id="doc-exclusivity-agreement-2022",
        type=EdgeType.GOVERNED_BY,
        properties={},
        source_doc="SupplierX_Exclusivity_Agreement_2022",
    ),

    # Exclusivity agreement contains Clause 7.3
    ExtractedRelationship(
        source_id="doc-exclusivity-agreement-2022",
        target_id="clause-7-3-exclusivity",
        type=EdgeType.CONTAINS_CLAUSE,
        properties={},
        source_doc="SupplierX_Exclusivity_Agreement_2022",
    ),

    # SupplierX is governed by the exclusivity agreement
    ExtractedRelationship(
        source_id="supplier-x",
        target_id="doc-exclusivity-agreement-2022",
        type=EdgeType.GOVERNED_BY,
        properties={},
        source_doc="SupplierX_Exclusivity_Agreement_2022",
    ),

    # THE KEY CONFLICT: Transaction conflicts with the clause
    ExtractedRelationship(
        source_id="txn-q3-marketing-spend-2024",
        target_id="clause-7-3-exclusivity",
        type=EdgeType.CONFLICTS_WITH,
        properties={
            "description": "Q3 Marketing spend approved by Marcus (now VP Procurement) violates Clause 7.3 — VP Procurement lacks authority to approve Marketing/Vendor spend per Board Resolution 2023-14",
            "severity": "HIGH",
        },
        source_doc="Compliance_Analysis",
    ),
]


# ─── Demo Document Chunks (for Vector Store) ───────────────────────────────────

DOCUMENT_CHUNKS = [
    ParsedChunk(
        text="""VENDOR EXCLUSIVITY AGREEMENT
Between GlobalTech Corp ("Company") and SupplierX Corp ("Vendor")
Effective Date: March 15, 2022

CLAUSE 7 — EXCLUSIVITY AND NON-COMPETE

7.1 During the term of this Agreement, the Company agrees to use SupplierX Corp as its primary vendor for all Marketing/Vendor category spend.

7.2 The minimum annual spend commitment is USD 500,000.

7.3 EXCLUSIVITY RESTRICTION: The Company shall not engage, contract, or make payments to any competing vendor in the Marketing/Vendor category without prior written consent from SupplierX Corp. Violation of this clause constitutes a material breach and entitles SupplierX Corp to seek damages of up to 3x the disputed transaction amount.

7.4 This clause remains in effect until December 31, 2025 or until 90 days written notice is provided.""",
        source_file="SupplierX_Exclusivity_Agreement_2022.pdf",
        page=12,
        section="CLAUSE 7 — EXCLUSIVITY",
        element_type="NarrativeText",
    ),
    ParsedChunk(
        text="""BOARD RESOLUTION 2023-14
PROCUREMENT AUTHORITY MATRIX
Passed by the Board of Directors, September 1, 2023

This resolution supersedes all previous authority matrices and takes immediate effect.

ARTICLE 3: SPEND AUTHORITY BY ROLE

Marketing Director (Level L3):
- IT Hardware: Up to $50,000
- Marketing/Vendor: Up to $25,000 per transaction
- Professional Services: Up to $30,000

VP of Procurement (Level L4):
- IT Hardware: Up to $200,000
- Professional Services: Up to $150,000
- Marketing/Vendor: $0 — ZERO AUTHORITY
  (Reason: Conflict of interest — all Marketing/Vendor spend must be approved by CFO or VP Marketing)

ARTICLE 4: Any spend exceeding role authority requires CFO co-signature.""",
        source_file="Board_Resolution_2023_14.pdf",
        page=3,
        section="ARTICLE 3: SPEND AUTHORITY",
        element_type="Table",
    ),
    ParsedChunk(
        text="""HR RECORDS — PERSONNEL ACTION NOTICE
Employee: Marcus Chen (EMP-1847)
Date of Action: October 1, 2024
Action Type: ROLE CHANGE (Internal Transfer)

Previous Role: Marketing Director (L3)
  Authority Level: L3
  Effective From: June 1, 2019

New Role: VP of Procurement (L4)
  Authority Level: L4
  Effective From: October 1, 2024

Notes: Marcus Chen transitions from Marketing Director to VP of Procurement effective 2024-10-01. 
All authority levels reset to VP of Procurement as defined in Board Resolution 2023-14.
Previous Marketing Director authority levels are NO LONGER VALID after this date.""",
        source_file="HR_Records_2024.pdf",
        page=1,
        section="PERSONNEL ACTION NOTICE",
        element_type="NarrativeText",
    ),
    ParsedChunk(
        text="""[Slack Export — #procurement-approvals — October 15, 2024]

Marcus Chen [10:23 AM]: Hi team, approving the Q3 SupplierX campaign spend. 
Vendor: SupplierX Corp
Amount: $85,000 USD
Category: Marketing/Vendor
Purpose: Q3 digital marketing campaign

Approved. — Marcus Chen, VP of Procurement

---

Sarah Williams [Legal] [10:45 AM]: Marcus, can you confirm you have sign-off authority for Marketing/Vendor? 
I thought that was restricted for VP Procurement per the board resolution?

Marcus Chen [10:52 AM]: I had authority as Marketing Director. Should still be fine.

[No further response in thread]""",
        source_file="Slack_Procurement_Approvals.json",
        page=0,
        section="",
        author="marcus-chen",
        timestamp="2024-10-15T10:23:00",
        element_type="SlackMessage",
    ),
    ParsedChunk(
        text="""GLOBALTECH CORP — CORPORATE BYLAWS (Excerpt)
Section 14: Financial Authority and Compliance

14.1 All financial commitments made by GlobalTech Corp employees must be within the authority limits defined by the most recent Board-approved Authority Matrix.

14.2 Authority levels are tied to roles, not individuals. When an employee changes roles, their previous authority levels are immediately revoked regardless of whether individual notification is provided.

14.3 Any financial commitment made outside of defined authority levels is automatically void and does not bind the Company. The approving employee assumes personal liability.

14.4 Compliance violations discovered after the fact must be reported to Legal within 30 days. Failure to report constitutes a separate violation subject to disciplinary action.""",
        source_file="Corporate_Bylaws.pdf",
        page=34,
        section="Section 14: Financial Authority",
        element_type="NarrativeText",
    ),
]


# ─── Seed Function ─────────────────────────────────────────────────────────────

def seed():
    logger.info("Starting demo data seed (Marcus Scenario)")

    # 1. Connect to Neo4j
    logger.info("Connecting to Neo4j...")
    if not neo4j_client.connect():
        logger.error("Cannot connect to Neo4j. Is it running? See README for Docker command.")
        sys.exit(1)

    # 2. Seed graph
    logger.info("Seeding knowledge graph...")
    stats = neo4j_client.bulk_ingest(ENTITIES, RELATIONSHIPS)
    logger.info("Graph seeded: {}", stats)

    # 3. Seed vector store
    logger.info("Seeding vector store (this may take a moment — Ollama embedding)...")
    added = vector_store.add_chunks(DOCUMENT_CHUNKS)
    logger.info("Vector store seeded: {} chunks added", added)

    logger.info("")
    logger.info("=" * 60)
    logger.info("SEED COMPLETE")
    logger.info("=" * 60)
    logger.info("Neo4j entities: {}", stats["entities"])
    logger.info("Neo4j relationships: {}", stats["relationships"])
    logger.info("Vector chunks: {}", added)
    logger.info("")
    logger.info("Now run: streamlit run ui/app.py")
    logger.info("Then try: 'Did the Q3 marketing spend approved by Marcus violate our 2022 Vendor exclusivity clause?'")


if __name__ == "__main__":
    seed()
