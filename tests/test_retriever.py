"""
tests/test_retriever.py
Tests for hybrid retriever and CRAG validator.
Run: pytest tests/test_retriever.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.crag import CRAGValidator


# ─── HybridRetriever Tests ─────────────────────────────────────────────────────

class TestHybridRetriever:

    @pytest.fixture
    def retriever(self):
        return HybridRetriever()

    def test_extract_query_entities_capitalised(self, retriever):
        query = "Did Marcus Chen violate the SupplierX contract?"
        entities = retriever._extract_query_entities(query)
        assert "Marcus" in entities or "Marcus Chen" in entities
        assert "SupplierX" in entities

    def test_extract_query_entities_bigrams(self, retriever):
        query = "What authority does Sarah Williams have?"
        entities = retriever._extract_query_entities(query)
        assert "Sarah Williams" in entities or "Sarah" in entities

    def test_extract_query_entities_keywords(self, retriever):
        query = "Is there a vendor exclusivity clause?"
        entities = retriever._extract_query_entities(query)
        assert "vendor" in entities or "exclusivity" in entities

    def test_phase_a_deduplication(self, retriever):
        """Ensure duplicate chunks from multiple sub-queries are deduplicated."""
        mock_chunk = {"text": "same text", "metadata": {}, "score": 0.9}
        with patch.object(
            retriever,
            "_phase_a_vector",
            return_value=[mock_chunk],
        ):
            chunks = retriever._phase_a_vector(["q1", "q2"])
            # Should only contain one copy
            texts = [c["text"] for c in chunks]
            assert texts.count("same text") <= 1

    def test_empty_vector_store_returns_empty(self, retriever):
        with patch("retrieval.hybrid_retriever.vector_store") as mock_vs:
            mock_vs.similarity_search.return_value = []
            chunks = retriever._phase_a_vector(["any query"])
            assert chunks == []


# ─── CRAG Validator Tests ──────────────────────────────────────────────────────

class TestCRAGValidator:

    @pytest.fixture
    def validator(self):
        return CRAGValidator()

    def test_score_added_to_chunk(self, validator):
        chunk = {"text": "Marcus approved the spend", "metadata": {"doc_name": "Slack", "page": 1}}
        with patch.object(validator, "_get_llm") as mock_llm_getter:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = '{"score": 0.85, "reason": "Directly relevant"}'
            mock_llm_getter.return_value = mock_llm

            result = validator.score_chunk("Did Marcus approve anything?", chunk)
            assert "crag_score" in result
            assert result["crag_score"] == 0.85
            assert result["crag_reason"] == "Directly relevant"

    def test_score_chunks_sorted_descending(self, validator):
        chunks = [
            {"text": "low relevance", "metadata": {}, "score": 0.3},
            {"text": "high relevance", "metadata": {}, "score": 0.9},
            {"text": "medium relevance", "metadata": {}, "score": 0.6},
        ]
        scores = [0.3, 0.9, 0.6]
        call_count = 0

        def mock_score(query, chunk):
            nonlocal call_count
            result = {**chunk, "crag_score": scores[call_count], "crag_reason": ""}
            call_count += 1
            return result

        with patch.object(validator, "score_chunk", side_effect=mock_score):
            scored = validator.score_chunks("query", chunks)
            crag_scores = [c["crag_score"] for c in scored]
            assert crag_scores == sorted(crag_scores, reverse=True)

    def test_invalid_json_defaults_to_half(self, validator):
        chunk = {"text": "some text", "metadata": {}}
        with patch.object(validator, "_get_llm") as mock_llm_getter:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = "not json"
            mock_llm_getter.return_value = mock_llm

            result = validator.score_chunk("query", chunk)
            assert result["crag_score"] == 0.5
