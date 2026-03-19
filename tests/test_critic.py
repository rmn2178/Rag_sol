"""
tests/test_critic.py
Tests for the Critic Agent — conflict detection and compliance determination.
Run: pytest tests/test_critic.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock

from agents.critic import CriticAgent
from graph.schema import ComplianceDetermination, ConflictType
from retrieval.hybrid_retriever import RetrievalContext
from graph.schema import TraversalHop


def make_mock_context(num_hops: int = 3, num_chunks: int = 2, crag_score: float = 0.82) -> RetrievalContext:
    ctx = RetrievalContext(query="test query")
    ctx.graph_hops = [
        TraversalHop(
            from_entity=f"Entity{i}",
            from_type="Person",
            relationship="HAS_ROLE",
            to_entity=f"Role{i}",
            to_type="Role",
        )
        for i in range(num_hops)
    ]
    ctx.validated_chunks = [
        {"text": f"Evidence chunk {i}", "metadata": {"doc_name": f"Doc{i}", "page": i}, "crag_score": crag_score}
        for i in range(num_chunks)
    ]
    ctx.average_crag_score = crag_score
    ctx.evidence_complete = crag_score >= 0.70
    return ctx


class TestCriticAgent:

    @pytest.fixture
    def critic(self):
        return CriticAgent()

    def test_empty_context_returns_insufficient(self, critic):
        ctx = RetrievalContext(query="test")
        result = critic.evaluate("test query", ctx)
        assert result.status == "INSUFFICIENT_EVIDENCE"
        assert result.confidence == 0.0

    def test_conflict_detection(self, critic):
        ctx = make_mock_context()
        mock_json = """{
            "status": "CONFLICT",
            "confidence": 0.92,
            "conflict_type": "AUTHORITY_OVERRIDE",
            "summary": "Marcus lacked authority to approve this spend.",
            "reasoning_chain": ["Step 1: Marcus role changed", "Step 2: New role has zero authority"],
            "conflicting_docs": [{"doc_a": "Slack", "doc_b": "Board Resolution", "contradiction": "Approval exists but authority was revoked"}],
            "recommended_action": "Escalate to Legal immediately"
        }"""

        with patch.object(critic, "_get_llm") as mock_llm_getter:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_json
            mock_llm_getter.return_value = mock_llm

            result = critic.evaluate("Did Marcus violate the policy?", ctx)
            assert result.status == "CONFLICT"
            assert result.confidence == 0.92
            assert result.conflict_type == ConflictType.AUTHORITY_OVERRIDE
            assert len(result.reasoning_chain) == 2
            assert len(result.conflicting_docs) == 1

    def test_compliant_determination(self, critic):
        ctx = make_mock_context()
        mock_json = """{
            "status": "COMPLIANT",
            "confidence": 0.88,
            "conflict_type": null,
            "summary": "The approval was within authority limits.",
            "reasoning_chain": ["Step 1: Role confirmed", "Step 2: Authority valid"],
            "conflicting_docs": [],
            "recommended_action": "No action required."
        }"""

        with patch.object(critic, "_get_llm") as mock_llm_getter:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_json
            mock_llm_getter.return_value = mock_llm

            result = critic.evaluate("Was the spend compliant?", ctx)
            assert result.status == "COMPLIANT"
            assert result.conflict_type is None
            assert result.confidence == 0.88

    def test_evidence_list_populated(self, critic):
        ctx = make_mock_context(num_chunks=3, crag_score=0.85)
        mock_json = """{
            "status": "COMPLIANT",
            "confidence": 0.85,
            "conflict_type": null,
            "summary": "OK",
            "reasoning_chain": [],
            "conflicting_docs": [],
            "recommended_action": ""
        }"""

        with patch.object(critic, "_get_llm") as mock_llm_getter:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = mock_json
            mock_llm_getter.return_value = mock_llm

            result = critic.evaluate("query", ctx)
            # Evidence should be populated from ctx.validated_chunks
            assert len(result.evidence) == 3
            assert result.evidence[0]["source"] == "Doc0"

    def test_malformed_llm_response_raises(self, critic):
        ctx = make_mock_context()
        with patch.object(critic, "_get_llm") as mock_llm_getter:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = "not json at all"
            mock_llm_getter.return_value = mock_llm

            # Should catch error and return INSUFFICIENT_EVIDENCE
            result = critic.evaluate("query", ctx)
            assert result.status == "INSUFFICIENT_EVIDENCE"

    def test_format_traversal_empty(self, critic):
        output = critic._format_traversal([])
        assert "No graph traversal" in output

    def test_format_traversal_with_hops(self, critic):
        hops = [
            TraversalHop(
                from_entity="Marcus",
                from_type="Person",
                relationship="HAS_ROLE",
                to_entity="VP Procurement",
                to_type="Role",
                source_doc="HR_Records",
            )
        ]
        output = critic._format_traversal(hops)
        assert "Marcus" in output
        assert "HAS_ROLE" in output
        assert "VP Procurement" in output
        assert "HR_Records" in output
