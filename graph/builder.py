"""
graph/builder.py
Orchestrates the full ingestion pipeline:
  Parse → Chunk → Extract → Embed → Store (Graph + Vector)
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
from dataclasses import dataclass
from loguru import logger

from ingestion.parser import parser, ParsedChunk
from ingestion.chunker import chunker
from ingestion.extractor import extractor
from graph.neo4j_client import neo4j_client
from retrieval.vector_store import vector_store


@dataclass
class IngestionStats:
    files_processed: int = 0
    chunks_created: int = 0
    chunks_embedded: int = 0
    entities_created: int = 0
    relationships_created: int = 0
    errors: int = 0


class GraphBuilder:
    """
    Full ingestion pipeline coordinator.
    Connects all components: Parser → Chunker → Extractor → Neo4j + ChromaDB.
    """

    def ingest_file(self, file_path: str | Path) -> IngestionStats:
        stats = IngestionStats()
        path = Path(file_path)

        try:
            logger.info("Ingesting: {}", path.name)

            # Step 1: Parse
            raw_chunks = parser.parse(path)
            logger.info("  Parsed: {} raw chunks", len(raw_chunks))

            # Step 2: Semantic chunking (split large chunks)
            chunks = chunker.chunk(raw_chunks)
            stats.chunks_created = len(chunks)
            logger.info("  Chunked: {} semantic chunks", len(chunks))

            # Step 3: Embed + store in vector DB
            added = vector_store.add_chunks(chunks)
            stats.chunks_embedded = added

            # Step 4: Extract entities + relationships
            extraction_results = extractor.extract_batch(chunks)
            all_entities = []
            all_rels = []
            for result in extraction_results:
                all_entities.extend(result.entities)
                all_rels.extend(result.relationships)

            # Step 5: Store in Neo4j
            graph_stats = neo4j_client.bulk_ingest(all_entities, all_rels)
            stats.entities_created = graph_stats["entities"]
            stats.relationships_created = graph_stats["relationships"]
            stats.errors = graph_stats["errors"]
            stats.files_processed = 1

            logger.info(
                "  Done: {} entities, {} rels, {} chunks embedded",
                stats.entities_created, stats.relationships_created, stats.chunks_embedded,
            )

        except Exception as e:
            logger.error("Ingestion failed for {}: {}", path.name, e)
            stats.errors += 1

        return stats

    def ingest_directory(self, directory: str | Path, reset: bool = False) -> IngestionStats:
        """Ingest all supported documents in a directory."""
        if reset:
            logger.warning("Resetting graph and vector store...")
            neo4j_client.clear_all()
            vector_store.reset()

        dir_path = Path(directory)
        supported = {".pdf", ".docx", ".txt", ".json", ".md"}
        files = [f for f in dir_path.rglob("*") if f.suffix.lower() in supported]

        total = IngestionStats()
        logger.info("Found {} files in {}", len(files), dir_path)

        for f in files:
            s = self.ingest_file(f)
            total.files_processed += s.files_processed
            total.chunks_created += s.chunks_created
            total.chunks_embedded += s.chunks_embedded
            total.entities_created += s.entities_created
            total.relationships_created += s.relationships_created
            total.errors += s.errors

        logger.info("Batch ingestion complete: {}", total)
        return total


graph_builder = GraphBuilder()
