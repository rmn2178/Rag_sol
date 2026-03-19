"""
scripts/ingest.py
CLI: ingest all documents from data/raw/ into the knowledge graph and vector store.
Usage: python scripts/ingest.py [--path data/raw/] [--reset]
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
from pathlib import Path
from loguru import logger

from graph.neo4j_client import neo4j_client
from ingestion.parser import parser
from ingestion.extractor import extractor
from retrieval.vector_store import vector_store


def ingest(data_dir: str, reset: bool = False):
    # Connect
    if not neo4j_client.connect():
        logger.error("Cannot connect to Neo4j. Is Docker running?")
        sys.exit(1)

    if reset:
        logger.warning("Resetting graph and vector store...")
        neo4j_client.clear_all()
        vector_store.reset()

    data_path = Path(data_dir)
    if not data_path.exists():
        logger.error("Directory not found: {}", data_path)
        sys.exit(1)

    # Find all supported files
    supported = {".pdf", ".docx", ".txt", ".json", ".md"}
    files = [f for f in data_path.rglob("*") if f.suffix.lower() in supported]

    if not files:
        logger.warning("No supported files found in {}", data_path)
        return

    logger.info("Found {} files to ingest", len(files))
    total_entities = 0
    total_relationships = 0
    total_chunks = 0

    for file_path in files:
        logger.info("Processing: {}", file_path.name)
        try:
            # Parse
            chunks = parser.parse(file_path)

            # Add to vector store
            added = vector_store.add_chunks(chunks)
            total_chunks += added

            # Extract entities and relationships
            results = extractor.extract_batch(chunks)
            all_entities = []
            all_relationships = []
            for result in results:
                all_entities.extend(result.entities)
                all_relationships.extend(result.relationships)

            # Ingest to graph
            stats = neo4j_client.bulk_ingest(all_entities, all_relationships)
            total_entities += stats["entities"]
            total_relationships += stats["relationships"]

            logger.info(
                "  {} → {} chunks, {} entities, {} relationships",
                file_path.name, added, stats["entities"], stats["relationships"],
            )

        except Exception as e:
            logger.error("Failed to process {}: {}", file_path.name, e)

    logger.info("")
    logger.info("=" * 50)
    logger.info("INGESTION COMPLETE")
    logger.info("Total chunks:        {}", total_chunks)
    logger.info("Total entities:      {}", total_entities)
    logger.info("Total relationships: {}", total_relationships)
    logger.info("=" * 50)


if __name__ == "__main__":
    parser_cli = argparse.ArgumentParser(description="Ingest documents into GraphRAG")
    parser_cli.add_argument("--path", default="data/raw/", help="Directory of documents to ingest")
    parser_cli.add_argument("--reset", action="store_true", help="Reset graph and vector store before ingesting")
    args = parser_cli.parse_args()
    ingest(args.path, args.reset)
