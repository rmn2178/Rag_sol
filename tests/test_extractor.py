"""
tests/test_extractor.py
Unit tests for entity-relation extraction.
Run: pytest tests/test_extractor.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock

from ingestion.extractor import EntityRelationExtractor
from ingestion.parser import ParsedChunk
from graph.schema import NodeType, EdgeType


@pytest.fixture
def extractor():
    return EntityRelationExtractor()


@pytest.fixture
def sample_chunk():
    return ParsedChunk(
        text="""Marcus Chen, VP of Procurement, approved the Q3 marketing spend of $85,000
        with SupplierX Corp on October 15, 2024. This approval was made via Slack.
        However, Board Resolution 2023-14 restricts VP Procurement from approving
        Marketing/Vendor category spend.""",
        source_file="test_doc.pdf",
        page=1,
        section="Procurement Records",
        element_type="NarrativeText",
    )


def test_slugify(extractor):
    assert extractor._slugify("Marcus Chen") == "marcus-chen"
    assert extractor._slugify("VP of Procurement") == "vp-of-procurement"
    assert extractor._slugify("Clause 7.3 — Exclusivity") == "clause-73--exclusivity"


def test_parse_response_valid(extractor, sample_chunk):
    mock_json = """{
        "entities": [
            {"id": "marcus-chen", "type": "Person", "name": "Marcus Chen", "properties": {"department": "Procurement"}},
            {"id": "supplier-x", "type": "Vendor", "name": "SupplierX Corp", "properties": {}}
        ],
        "relationships": [
            {"source_id": "txn-q3", "target_id": "marcus-chen", "type": "APPROVED_BY", "properties": {"date": "2024-10-15"}}
        ],
        "potential_conflicts": []
    }"""
    result = extractor._parse_response(mock_json, sample_chunk)
    assert len(result.entities) == 2
    assert result.entities[0].type == NodeType.PERSON
    assert result.entities[1].type == NodeType.VENDOR
    assert len(result.relationships) == 1
    assert result.relationships[0].type == EdgeType.APPROVED_BY


def test_parse_response_invalid_json(extractor, sample_chunk):
    result = extractor._parse_response("not json at all", sample_chunk)
    assert result.entities == []
    assert result.relationships == []


def test_parse_response_unknown_node_type(extractor, sample_chunk):
    mock_json = """{
        "entities": [{"id": "x", "type": "UnknownType", "name": "X", "properties": {}}],
        "relationships": [],
        "potential_conflicts": []
    }"""
    # Unknown type should be skipped gracefully
    result = extractor._parse_response(mock_json, sample_chunk)
    assert len(result.entities) == 0


def test_parse_response_with_fences(extractor, sample_chunk):
    mock_json = """```json
    {"entities": [], "relationships": [], "potential_conflicts": []}
    ```"""
    result = extractor._parse_response(mock_json, sample_chunk)
    assert result.entities == []
    assert result.relationships == []


def test_short_chunk_skipped(extractor):
    short_chunk = ParsedChunk(text="Hi", source_file="x.pdf", page=1)
    result = extractor.extract(short_chunk)
    # Should return empty result without calling LLM
    assert result.entities == []
    assert result.relationships == []
