"""Comprehensive tests for Phase 10 Evidence Retrieval Agent."""

from __future__ import annotations

from pathlib import Path

from src.agents.evidence_retrieval_agent import (
    EvidenceRetrievalAgent,
    EvidenceRetrievalConfig,
)
from src.workflows.state import GraphState


def test_evidence_retrieval_grounded_corpus():
    """Verify RAG retrieval returns verbatim excerpts and verifiable citations without fabrication."""
    agent = EvidenceRetrievalAgent(EvidenceRetrievalConfig(top_k=5))
    res = agent.retrieve("What do NDMA and OSDMA say about early warning systems and dewatering pumps?")
    assert res["status"] == "COMPLETED"
    assert len(res["retrieved_passages"]) >= 1
    assert len(res["citations"]) >= 1
    assert res["ai_summary"].startswith("AI-generated summary")
    assert "strictly separated" in res["provenance_separation_notice"]

    # Every citation must correspond to a real file path on disk
    for cit in res["citations"]:
        assert Path(cit["source_path"]).exists()


def test_empty_retrieval_handling(tmp_path):
    """Empty corpus or blank query returns EMPTY_RETRIEVAL with zero fabricated citations."""
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    agent = EvidenceRetrievalAgent()

    res_blank = agent.retrieve("   ")
    assert res_blank["status"] == "EMPTY_RETRIEVAL"
    assert res_blank["retrieved_passages"] == []
    assert res_blank["citations"] == []

    res_empty_corpus = agent.retrieve("flood warning", corpus_dir=empty_dir)
    assert res_empty_corpus["status"] == "EMPTY_RETRIEVAL"
    assert res_empty_corpus["citations"] == []


def test_evidence_retrieval_from_graph_state():
    """Agent constructs contextual query from flood_prediction and preserves GraphState."""
    state = GraphState(
        validation={"status": "PASSED"},
        flood_prediction={
            "status": "COMPLETED",
            "risk_level": "SEVERE",
            "risk_score": 84.0,
            "supporting_evidence": ["IMD Rainfall classification: 'Extremely Heavy Rain'"],
        },
        execution_metadata={"trace": "ev-1"},
    )
    out = EvidenceRetrievalAgent().run(state)
    assert out.retrieved_evidence["status"] == "COMPLETED"
    assert "SEVERE" in out.retrieved_evidence["query"]
    assert "evidence_retrieval_agent" in out.execution_metadata
    assert out.execution_metadata["trace"] == "ev-1"


def test_validation_failure_skips_retrieval():
    """Upstream validation failure skips retrieval cleanly."""
    state = GraphState(validation={"status": "FAILED", "errors": ["Invalid CRS"]})
    out = EvidenceRetrievalAgent().run(state)
    assert out.retrieved_evidence["status"] == "INSUFFICIENT_DATA"
    assert out.retrieved_evidence["citations"] == []
