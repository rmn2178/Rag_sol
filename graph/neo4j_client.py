"""
graph/neo4j_client.py
Neo4j connection, schema setup, CRUD operations, and graph traversal queries.
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import Any, Optional
from loguru import logger
from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable

from config.settings import settings
from graph.schema import (
    ExtractedEntity, ExtractedRelationship,
    TraversalHop, TraversalResult,
)


class Neo4jClient:
    """Manages Neo4j connection and provides graph operations."""

    def __init__(self):
        self._driver: Optional[Driver] = None

    def connect(self) -> bool:
        try:
            self._driver = GraphDatabase.driver(
                settings.NEO4J_URI,
                auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
            )
            self._driver.verify_connectivity()
            logger.info("Connected to Neo4j at {}", settings.NEO4J_URI)
            self._setup_schema()
            return True
        except ServiceUnavailable as e:
            logger.error("Neo4j unavailable: {}", e)
            return False

    def close(self):
        if self._driver:
            self._driver.close()

    def _setup_schema(self):
        """Create constraints and indexes for all node types."""
        constraints = [
            "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (n:Person) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT role_id IF NOT EXISTS FOR (n:Role) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT vendor_id IF NOT EXISTS FOR (n:Vendor) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT clause_id IF NOT EXISTS FOR (n:Clause) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT policy_id IF NOT EXISTS FOR (n:Policy) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT transaction_id IF NOT EXISTS FOR (n:Transaction) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT resolution_id IF NOT EXISTS FOR (n:Resolution) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT spend_cat_id IF NOT EXISTS FOR (n:SpendCategory) REQUIRE n.id IS UNIQUE",
        ]
        with self._driver.session() as session:
            for cypher in constraints:
                try:
                    session.run(cypher)
                except Exception as e:
                    logger.debug("Constraint already exists or error: {}", e)
        logger.info("Neo4j schema setup complete")

    # ─── Write Operations ──────────────────────────────────────────────────────

    def upsert_entity(self, entity: ExtractedEntity) -> bool:
        """Create or update a node. Uses MERGE to avoid duplicates."""
        props = {
            "id": entity.id,
            "name": entity.name,
            "source_doc": entity.source_doc or "",
            **entity.properties,
        }
        cypher = f"""
            MERGE (n:{entity.type.value} {{id: $id}})
            SET n += $props
            RETURN n.id
        """
        try:
            with self._driver.session() as session:
                session.run(cypher, id=entity.id, props=props)
            return True
        except Exception as e:
            logger.error("Failed to upsert entity {}: {}", entity.id, e)
            return False

    def upsert_relationship(self, rel: ExtractedRelationship) -> bool:
        """Create or update a relationship between two nodes."""
        cypher = f"""
            MATCH (a {{id: $source_id}})
            MATCH (b {{id: $target_id}})
            MERGE (a)-[r:{rel.type.value}]->(b)
            SET r += $props
            RETURN type(r)
        """
        try:
            with self._driver.session() as session:
                result = session.run(
                    cypher,
                    source_id=rel.source_id,
                    target_id=rel.target_id,
                    props={**rel.properties, "source_doc": rel.source_doc or ""},
                )
                if result.peek() is None:
                    logger.warning(
                        "Relationship {} → {} not created: one or both nodes missing",
                        rel.source_id, rel.target_id,
                    )
                    return False
            return True
        except Exception as e:
            logger.error("Failed to upsert relationship: {}", e)
            return False

    def bulk_ingest(
        self,
        entities: list[ExtractedEntity],
        relationships: list[ExtractedRelationship],
    ) -> dict:
        """Bulk write entities then relationships. Returns stats."""
        stats = {"entities": 0, "relationships": 0, "errors": 0}
        for entity in entities:
            if self.upsert_entity(entity):
                stats["entities"] += 1
            else:
                stats["errors"] += 1
        for rel in relationships:
            if self.upsert_relationship(rel):
                stats["relationships"] += 1
            else:
                stats["errors"] += 1
        logger.info("Bulk ingest: {} entities, {} relationships, {} errors", **stats)
        return stats

    # ─── Read Operations ───────────────────────────────────────────────────────

    def find_entity_by_name(self, name: str, node_type: Optional[str] = None) -> list[dict]:
        """Fuzzy name search across all or specific node types."""
        type_filter = f":{node_type}" if node_type else ""
        cypher = f"""
            MATCH (n{type_filter})
            WHERE toLower(n.name) CONTAINS toLower($name)
            RETURN n.id AS id, n.name AS name, labels(n)[0] AS type, properties(n) AS props
            LIMIT 10
        """
        with self._driver.session() as session:
            result = session.run(cypher, name=name)
            return [dict(r) for r in result]

    def multi_hop_traversal(
        self,
        start_entity_id: str,
        max_hops: int = 6,
        target_types: Optional[list[str]] = None,
    ) -> TraversalResult:
        """
        BFS traversal from a start entity, up to max_hops deep.
        Returns all paths as TraversalHop chains.
        """
        target_filter = ""
        if target_types:
            labels = "|".join(target_types)
            target_filter = f"WHERE any(label IN labels(end) WHERE label IN [{', '.join(repr(t) for t in target_types)}])"

        cypher = f"""
            MATCH (start {{id: $start_id}})
            MATCH path = (start)-[*1..{max_hops}]-(end)
            {target_filter}
            WITH path, relationships(path) AS rels, nodes(path) AS nds
            UNWIND range(0, size(rels)-1) AS i
            RETURN
                nds[i].id AS from_id,
                nds[i].name AS from_name,
                labels(nds[i])[0] AS from_type,
                type(rels[i]) AS rel_type,
                properties(rels[i]) AS rel_props,
                nds[i+1].id AS to_id,
                nds[i+1].name AS to_name,
                labels(nds[i+1])[0] AS to_type,
                rels[i].source_doc AS source_doc
            ORDER BY i
        """
        hops: list[TraversalHop] = []
        seen = set()

        with self._driver.session() as session:
            result = session.run(cypher, start_id=start_entity_id)
            for record in result:
                key = (record["from_id"], record["rel_type"], record["to_id"])
                if key in seen:
                    continue
                seen.add(key)
                hops.append(TraversalHop(
                    from_entity=record["from_name"] or record["from_id"],
                    from_type=record["from_type"] or "Unknown",
                    relationship=record["rel_type"],
                    to_entity=record["to_name"] or record["to_id"],
                    to_type=record["to_type"] or "Unknown",
                    properties=dict(record["rel_props"] or {}),
                    source_doc=record["source_doc"],
                ))

        return TraversalResult(
            query=f"Traversal from {start_entity_id}",
            hops=hops,
            entry_entities=[start_entity_id],
            total_hops=len(hops),
        )

    def find_conflicts(self, entity_id: str) -> list[dict]:
        """Find all CONFLICTS_WITH relationships involving an entity."""
        cypher = """
            MATCH (a {id: $entity_id})-[r:CONFLICTS_WITH]-(b)
            RETURN
                a.name AS entity_a, labels(a)[0] AS type_a,
                b.name AS entity_b, labels(b)[0] AS type_b,
                r.description AS description,
                r.source_doc AS source_doc
        """
        with self._driver.session() as session:
            result = session.run(cypher, entity_id=entity_id)
            return [dict(r) for r in result]

    def get_authority_chain(self, person_id: str, event_date: Optional[str] = None) -> list[dict]:
        """
        Get the full authority chain for a person:
        Person → Role → Policy/Resolution → SpendCategory restrictions
        """
        cypher = """
            MATCH (p:Person {id: $person_id})-[hr:HAS_ROLE]->(r:Role)
            OPTIONAL MATCH (r)-[:BOUND_BY]->(pol)
            WHERE pol:Policy OR pol:Resolution
            OPTIONAL MATCH (pol)-[:RESTRICTS]->(sc:SpendCategory)
            OPTIONAL MATCH (r)-[:AUTHORISED_FOR]->(sc2:SpendCategory)
            RETURN
                p.name AS person,
                r.name AS role,
                hr.since AS role_since,
                hr.until AS role_until,
                collect(DISTINCT pol.name) AS bound_by_policies,
                collect(DISTINCT sc.name) AS restricted_categories,
                collect(DISTINCT {category: sc2.name, threshold: r.threshold}) AS authorised_for
        """
        with self._driver.session() as session:
            result = session.run(cypher, person_id=person_id)
            return [dict(r) for r in result]

    def get_all_nodes_edges(self) -> tuple[list[dict], list[dict]]:
        """Fetch all nodes and edges for UI graph visualisation."""
        nodes_cypher = """
            MATCH (n) RETURN n.id AS id, n.name AS name, labels(n)[0] AS type
            LIMIT 200
        """
        edges_cypher = """
            MATCH (a)-[r]->(b)
            RETURN a.id AS source, b.id AS target, type(r) AS label
            LIMIT 500
        """
        with self._driver.session() as session:
            nodes = [dict(r) for r in session.run(nodes_cypher)]
            edges = [dict(r) for r in session.run(edges_cypher)]
        return nodes, edges

    def clear_all(self):
        """Wipe the entire graph. Use only in tests/reset."""
        with self._driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.warning("Neo4j graph cleared")


# Singleton
neo4j_client = Neo4jClient()
