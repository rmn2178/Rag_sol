"""
ingestion/chunker.py
Semantic chunker — splits large ParsedChunks into model-friendly sizes
while preserving metadata and trying to keep sentences intact.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
from loguru import logger
from config.settings import settings
from ingestion.parser import ParsedChunk


class SemanticChunker:
    """
    Splits ParsedChunks that exceed CHUNK_SIZE into overlapping sub-chunks.
    Tries to split on sentence boundaries for better semantic coherence.
    """

    def __init__(self, chunk_size: int = None, overlap: int = None):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.overlap = overlap or settings.CHUNK_OVERLAP

    def chunk(self, chunks: list[ParsedChunk]) -> list[ParsedChunk]:
        """Process a list of raw ParsedChunks, splitting oversized ones."""
        result = []
        for chunk in chunks:
            if len(chunk.text) <= self.chunk_size * 4:
                # Roughly within token budget — keep as-is
                result.append(chunk)
            else:
                # Split into sub-chunks
                sub = self._split(chunk)
                result.extend(sub)
        return result

    def _split(self, chunk: ParsedChunk) -> list[ParsedChunk]:
        """Split a single large chunk into overlapping sub-chunks."""
        text = chunk.text
        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text)

        sub_chunks = []
        current_sentences = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)
            if current_len + sentence_len > self.chunk_size * 4 and current_sentences:
                # Flush current buffer
                sub_text = " ".join(current_sentences)
                sub_chunks.append(self._make_sub_chunk(chunk, sub_text, len(sub_chunks)))

                # Overlap: keep last N characters worth of sentences
                overlap_text = sub_text[-self.overlap * 4:]
                current_sentences = [overlap_text]
                current_len = len(overlap_text)

            current_sentences.append(sentence)
            current_len += sentence_len + 1

        # Flush remaining
        if current_sentences:
            sub_text = " ".join(current_sentences)
            if sub_text.strip():
                sub_chunks.append(self._make_sub_chunk(chunk, sub_text, len(sub_chunks)))

        logger.debug("Split 1 large chunk into {} sub-chunks", len(sub_chunks))
        return sub_chunks if sub_chunks else [chunk]

    def _make_sub_chunk(self, original: ParsedChunk, text: str, index: int) -> ParsedChunk:
        return ParsedChunk(
            text=text.strip(),
            source_file=original.source_file,
            page=original.page,
            section=original.section,
            author=original.author,
            timestamp=original.timestamp,
            element_type=original.element_type,
            metadata={**original.metadata, "sub_chunk_index": index},
        )


chunker = SemanticChunker()
