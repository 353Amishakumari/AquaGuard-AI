"""End-to-end 7-agent LangGraph workflow integration tests."""

from __future__ import annotations

import numpy as np

from src.workflows.aquaguard_graph import run_aquaguard_workflow


def test_full_7_agent_workflow_e2e():
    """Run all 7 real agents end-to-end and verify complete intelligence report output."""
    vv = np.full((20, 20), -10.0, dtype=np.float32)
    vh = np.full((20, 20), -17.0, dtype=np.float32)
    dry_vv = np.full((20, 20), -10.0, dtype=np.float32)
    vv[:4, :] = -22.0
    vh[:4, :] = -28.0

    raw = {
        "satellite_images": {"VV": vv, "VH": vh, "dry_VV": dry_vv},
        "dem": np.full((20, 20), 18.0, dtype=np.float32),
        "slope": np.full((20, 20), 0.8, dtype=np.float32),
        "twi": np.full((20, 20), 13.0, dtype=np.float32),
        "rainfall": [15.0, 60.0, 125.0],
        "coordinates": {"lat": 20.25, "lon": 85.83},
        "crs": "EPSG:4326",
        "timestamp": "2019-05-04T12:00:00+00:00",
        "metadata": {"source": "Sentinel-1 + IMD", "acquisition_date": "2019-05-04"},
        "member_probabilities": np.array([[0.88], [0.90], [0.91], [0.89], [0.92]], dtype=np.float32),
    }

    result = run_aquaguard_workflow(raw_inputs=raw, max_retries=1)

    assert result["validation"]["status"] == "PASSED"
    assert result["flood_prediction"]["status"] == "COMPLETED"
    assert result["flood_prediction"]["risk_level"] in {"HIGH", "SEVERE"}
    assert result["uncertainty"]["status"] == "COMPLETED"
    assert result["explanations"]["status"] == "COMPLETED"
    assert result["retrieved_evidence"]["status"] == "COMPLETED"
    assert result["response_recommendations"]["status"] == "COMPLETED"
    assert result["generated_report"]["status"] == "COMPLETED"
    assert result["execution_metadata"]["workflow"]["status"] in {"COMPLETED", "COMPLETED_WITH_ERRORS"}
    assert "## 1. Executive Summary" in result["generated_report"]["markdown_report"]
    assert "## 11. Source Citations" in result["generated_report"]["markdown_report"]


def test_full_workflow_validation_gate_stops_downstream():
    """Invalid input dictionary triggers VALIDATION_FAILED without running agents 2-7."""
    result = run_aquaguard_workflow(raw_inputs={})
    assert result["validation"]["status"] == "FAILED"
    assert result.get("flood_prediction") is None
    assert result.get("uncertainty") is None
    assert result.get("explanations") is None
    assert result.get("retrieved_evidence") is None
    assert result.get("response_recommendations") is None
    assert result.get("generated_report") is None
    assert result["execution_metadata"]["workflow"]["status"] == "VALIDATION_FAILED"
