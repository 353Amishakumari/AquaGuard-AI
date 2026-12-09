"""Comprehensive tests for Phase 10 Disaster Response Agent."""

from __future__ import annotations

from src.agents.disaster_response_agent import DisasterResponseAgent
from src.workflows.state import GraphState


def _sample_evidence() -> dict:
    return {
        "status": "COMPLETED",
        "retrieved_passages": [{"citation_id": "[1]", "text": "OSDMA pump SOP"}],
        "citations": [
            {
                "citation_id": "[1]",
                "organization": "OSDMA",
                "title": "OSDMA Flood SOP",
                "publication_date": "2023-05-01",
                "source_path": "data/documents/osdma_flood_sop.txt",
            },
            {
                "citation_id": "[2]",
                "organization": "NDMA",
                "title": "NDMA Guidelines",
                "publication_date": "2021-06-15",
                "source_path": "data/documents/ndma_guideline.txt",
            },
        ],
    }


def test_severe_risk_response_with_authority_notice():
    """SEVERE risk triggers escalation and never issues unsupported mandatory evacuation orders."""
    res = DisasterResponseAgent().generate_recommendations(
        flood_prediction={"status": "COMPLETED", "risk_level": "SEVERE", "risk_score": 88.0},
        uncertainty={"uncertainty_level": "LOW", "uncertainty_score": 0.12, "is_high_uncertainty": False},
        explanations={"top_drivers": [{"feature": "inundation_or_model", "direction": "increases_risk"}]},
        retrieved_evidence=_sample_evidence(),
    )
    assert res["status"] == "COMPLETED"
    assert res["risk_level"] == "SEVERE"
    assert res["authority_escalation_required"] is True
    assert "not a statutory government order" in res["authority_notice"].lower()
    assert len(res["recommendations"]["immediate"]) >= 2
    assert any(c["citation_id"] == "[1]" for c in res["citations_used"])
    assert len(res["explainability_focus_areas"]) == 1


def test_high_uncertainty_triggers_verification_guardrail():
    """High uncertainty inserts field-verification guardrail even at MODERATE risk."""
    res = DisasterResponseAgent().generate_recommendations(
        flood_prediction={"status": "COMPLETED", "risk_level": "MODERATE", "risk_score": 38.0},
        uncertainty={"uncertainty_level": "HIGH", "uncertainty_score": 0.65, "is_high_uncertainty": True},
        retrieved_evidence=_sample_evidence(),
    )
    assert res["authority_escalation_required"] is True
    assert "ground verification" in res["uncertainty_caveat"].lower()
    assert any("ground verification" in item["action"].lower() for item in res["recommendations"]["immediate"])


def test_insufficient_data_does_not_assume_zero_risk():
    """INSUFFICIENT_DATA returns safe data-acquisition guidance without fabricated directives."""
    out = DisasterResponseAgent().run(
        GraphState(
            validation={"status": "PASSED"},
            flood_prediction={"status": "INSUFFICIENT_DATA", "risk_level": "INSUFFICIENT_DATA"},
        )
    )
    rec = out.response_recommendations
    assert rec["status"] == "INSUFFICIENT_DATA"
    assert rec["authority_escalation_required"] is True
    assert "do not assume zero flood risk" in rec["recommendations"]["immediate"][0]["action"].lower()


def test_empty_rag_retrieval_never_fabricates_citations():
    """When RAG retrieves zero passages, citations_used stays empty and official portals advised."""
    res = DisasterResponseAgent().generate_recommendations(
        flood_prediction={"status": "COMPLETED", "risk_level": "LOW", "risk_score": 12.0},
        uncertainty={"uncertainty_level": "LOW", "uncertainty_score": 0.08},
        retrieved_evidence={"status": "EMPTY_RETRIEVAL", "retrieved_passages": [], "citations": []},
    )
    assert res["citations_used"] == []
    assert any("portals directly" in item["action"].lower() for item in res["recommendations"]["preparedness"])
