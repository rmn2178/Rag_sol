"""
retrieval/vector_store.py
ChromaDB-backed vector store using Ollama nomic-embed-text embeddings.
Handles document ingestion, similarity search, and metadata filtering.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import hashlib
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_ollama import OllamaEmbeddings
from loguru import logger

from config.settings import settings
from ingestion.parser import ParsedChunk


class VectorStore:
    """ChromaDB vector store with Ollama embeddings."""

    def __init__(self):
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._embeddings: Optional[OllamaEmbeddings] = None

    def _get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            persist_dir = os.path.abspath(settings.CHROMA_PERSIST_DIR)
            os.makedirs(persist_dir, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            logger.info("ChromaDB initialised at {}", persist_dir)
        return self._client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=settings.CHROMA_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "Collection '{}' has {} documents",
                settings.CHROMA_COLLECTION,
                self._collection.count(),
            )
        return self._collection

    def _get_embeddings(self) -> OllamaEmbeddings:
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(
                model=settings.OLLAMA_EMBED_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
            )
        return self._embeddings

    def _chunk_id(self, chunk: ParsedChunk) -> str:
        """Deterministic ID for deduplication."""
        content = f"{chunk.source_file}:{chunk.page}:{chunk.text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()

    # ─── Write ────────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[ParsedChunk]) -> int:
        """Embed and store chunks. Returns number of chunks added."""
        if not chunks:
            return 0

        collection = self._get_collection()
        embeddings_model = self._get_embeddings()

        # Deduplicate against existing
        ids = [self._chunk_id(c) for c in chunks]
        existing = set(collection.get(ids=ids)["ids"])
        new_chunks = [(c, i) for c, i in zip(chunks, ids) if i not in existing]

        if not new_chunks:
            logger.info("All {} chunks already in vector store", len(chunks))
            return 0

        texts = [c.text for c, _ in new_chunks]
        logger.info("Embedding {} new chunks with {}...", len(texts), settings.OLLAMA_EMBED_MODEL)

        # Batch embed (Ollama handles batches internally)
        embeddings = embeddings_model.embed_documents(texts)

        metadatas = []
        for chunk, _ in new_chunks:
            metadatas.append({
                "source_file": chunk.source_file,
                "doc_name": chunk.doc_name,
                "page": chunk.page,
                "section": chunk.section or "",
                "author": chunk.author or "",
                "timestamp": chunk.timestamp or "",
                "element_type": chunk.element_type,
            })

        collection.add(
            ids=[i for _, i in new_chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info("Added {} chunks to vector store", len(new_chunks))
        return len(new_chunks)

    # ─── Search ───────────────────────────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter_doc: Optional[str] = None,
    ) -> list[dict]:
        """
        Search for top-k semantically similar chunks.
        Returns list of {text, metadata, distance, score} dicts.
        """
        k = k or settings.TOP_K_VECTOR
        collection = self._get_collection()

        if collection.count() == 0:
            logger.warning("Vector store is empty — no results")
            return []

        embeddings_model = self._get_embeddings()
        query_embedding = embeddings_model.embed_query(query)

        where = {"doc_name": filter_doc} if filter_doc else None

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for text, meta, dist in zip(docs, metas, dists):
            # Convert cosine distance to similarity score (0–1)
            score = 1.0 - dist
            output.append({
                "text": text,
                "metadata": meta,
                "distance": dist,
                "score": round(score, 4),
            })

        return output

    def count(self) -> int:
        return self._get_collection().count()

    def reset(self):
        """Delete and recreate the collection."""
        client = self._get_client()
        try:
            client.delete_collection(settings.CHROMA_COLLECTION)
        except Exception:
            pass
        self._collection = None
        self._get_collection()
        logger.warning("Vector store reset")


# Singleton
vector_store = VectorStore()
