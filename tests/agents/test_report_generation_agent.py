"""Comprehensive tests for Phase 10 Report Generation Agent."""

from __future__ import annotations

from src.agents.report_generation_agent import ReportGenerationAgent
from src.workflows.state import GraphState


def _populated_state() -> GraphState:
    return GraphState(
        raw_inputs={"timestamp": "2019-05-04T12:00:00+00:00"},
        validation={"status": "PASSED", "errors": [], "warnings": []},
        flood_prediction={
            "status": "COMPLETED",
            "risk_level": "HIGH",
            "risk_score": 68.5,
            "flood_extent": {
                "inundated_percentage": 11.4,
                "inundated_pixel_count": 1825,
                "total_valid_pixels": 16000,
                "detection_method": "sar_dual_date_change_detection",
            },
            "explanation": "Assigned HIGH risk based on SAR inundation and heavy rainfall.",
            "data_limitations": ["Historical Cyclone Fani observation."],
            "provenance": {
                "observation_mode": "historical_analysis",
                "timestamp": "2019-05-04T12:00:00+00:00",
                "acquisition_date": "2019-05-04",
                "source": "Sentinel-1",
            },
        },
        uncertainty={
            "status": "COMPLETED",
            "uncertainty_level": "LOW",
            "uncertainty_score": 0.14,
            "uncertainty_type": "ALEATORIC",
            "calibrated_confidence": 0.94,
            "uncertainty_explanation": "Low entropy across 5 ensemble members.",
            "uncertainty_warnings": [],
        },
        explanations={
            "status": "COMPLETED",
            "explanation_method": "shap_tree_and_captum_ig",
            "top_drivers": [{"feature": "sar_delta_vv_db", "shap_value": 0.16}],
            "modality_contributions": [{"modality": "SAR_Radar", "relative_share_pct": 82.73}],
            "plain_language_summary": "SAR radar features dominate.",
            "scientific_disclaimer": "Associational only.",
            "warnings": [],
        },
        retrieved_evidence={
            "status": "COMPLETED",
            "query": "HIGH flood risk",
            "retrieved_passages": [{"citation_id": "[1]", "text": "OSDMA SOP"}],
            "citations": [
                {
                    "citation_id": "[1]",
                    "organization": "OSDMA",
                    "title": "OSDMA Flood SOP",
                    "publication_date": "2023-05-01",
                    "source_path": "data/documents/osdma_flood_sop.txt",
                }
            ],
            "ai_summary": "Grounded in OSDMA SOP.",
            "warnings": [],
        },
        response_recommendations={
            "status": "COMPLETED",
            "authority_escalation_required": True,
            "authority_notice": "Decision support only.",
            "recommendations": {
                "immediate": [{"action": "Stage dewatering pumps.", "citation_ids": ["[1]"]}],
                "short_term": [],
                "preparedness": [],
            },
        },
    )


def test_report_contains_all_required_sections():
    """Generated report includes all 11 required sections and historical disclosure."""
    agent = ReportGenerationAgent()
    out = agent.run(_populated_state())
    rep = out.generated_report
    assert rep["status"] == "COMPLETED"
    expected_keys = {
        "executive_summary",
        "data_validation_status",
        "flood_extent_findings",
        "flood_risk_classification",
        "uncertainty_assessment",
        "explainability_findings",
        "evidence_retrieval_results",
        "disaster_response_recommendations",
        "data_limitations",
        "historical_live_data_status",
        "source_citations",
    }
    assert expected_keys.issubset(set(rep["sections"].keys()))
    assert rep["sections"]["historical_live_data_status"]["is_live_operational_forecast"] is False
    assert "## 11. Source Citations" in rep["markdown_report"]
    assert "[1]" in rep["markdown_report"]


def test_pdf_export_bytes_and_file(tmp_path):
    """ReportGenerationAgent builds valid PDF bytes and writes PDF file."""
    agent = ReportGenerationAgent()
    out = agent.run(_populated_state())
    pdf_bytes = agent.generate_pdf_bytes(out.generated_report)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000

    pdf_file = agent.export_pdf(out.generated_report, tmp_path / "aquaguard_report.pdf")
    assert pdf_file.exists()
    assert pdf_file.stat().st_size > 1000
