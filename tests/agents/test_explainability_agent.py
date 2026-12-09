"""Comprehensive tests for Phase 10 Explainability Agent."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.explainability_agent import (
    ExplainabilityAgent,
    ExplainabilityConfig,
    MULTIMODAL_19_FEATURES,
)
from src.workflows.aquaguard_graph import build_graph
from src.workflows.state import GraphState


def _sample_flood_prediction() -> dict:
    return {
        "status": "COMPLETED",
        "risk_level": "HIGH",
        "risk_score": 66.5,
        "hazard_assessment": {
            "assessed": True,
            "score": 66.5,
            "components": {
                "inundation_or_model": 75.0,
                "rainfall_forcing": 62.0,
                "terrain_susceptibility": 52.0,
            },
        },
        "exposure_assessment": {"assessed": False, "score": None, "status": "NOT_ASSESSED"},
        "vulnerability_assessment": {"assessed": False, "score": None, "status": "NOT_ASSESSED"},
        "scoring_methodology": {
            "pillar_weights_configured": {"hazard": 0.65, "exposure": 0.20, "vulnerability": 0.15},
            "hazard_weights_configured": {"inundation": 0.50, "rainfall": 0.30, "terrain": 0.20},
        },
    }


def test_component_attribution_when_no_tabular_features():
    """Without 19 tabular features, agent decomposes FloodRiskAgent pillars accurately."""
    agent = ExplainabilityAgent()
    res = agent.explain(
        flood_prediction=_sample_flood_prediction(),
        uncertainty={"uncertainty_level": "MODERATE", "uncertainty_score": 0.32},
        raw_inputs={"rainfall": [70.0]},
    )
    assert res["status"] == "COMPLETED"
    assert res["insufficient_data"] is False
    assert res["explanation_method"] == "risk_pillar_component_attribution"
    assert res["local_shap"] is None
    assert res["captum_attributions"] is None
    assert len(res["top_drivers"]) == 3
    assert res["top_drivers"][0]["feature"] == "inundation_or_model"
    assert sum(m["relative_share_pct"] for m in res["modality_contributions"]) == pytest.approx(100.0, abs=0.2)
    assert "do not establish physical hydrological causality" in res["scientific_disclaimer"].lower()


def test_phase8_shap_and_captum_integration_real_artifacts():
    """Verify real Phase 8 SHAP + Captum + MultimodalExplainer + Evaluator run when 19 features exist."""
    tabular = {
        "sar_event_vv_db": -21.0,
        "sar_event_vh_db": -27.5,
        "sar_delta_vv_db": -11.0,
        "sar_pol_ratio_event_db": -6.5,
        "elevation_m": 16.0,
        "slope_deg": 0.6,
        "aspect_deg": 120.0,
        "topographic_wetness_index": 13.5,
        "curvature": -0.4,
        "landcover_class": 50.0,
        "impervious_fraction": 0.78,
        "runoff_coefficient": 0.85,
        "distance_to_drainage_m": 140.0,
        "rainfall_1day_mm": 142.0,
        "rainfall_3day_mm": 360.4,
        "antecedent_precipitation_index_7d": 278.5,
        "flag_permanent_water": 0.0,
        "flag_urban_canyon": 0.0,
        "flag_steep_slope": 0.0,
    }
    agent = ExplainabilityAgent(ExplainabilityConfig(ig_steps=15, max_background_samples=50))
    res = agent.explain(
        flood_prediction=_sample_flood_prediction(),
        raw_inputs={"tabular_features": tabular},
    )
    assert res["status"] == "COMPLETED"
    assert res["explanation_method"] == "shap_tree_and_captum_ig"
    assert res["local_shap"] is not None
    assert len(res["local_shap"]["contributions"]) == len(MULTIMODAL_19_FEATURES)
    assert res["captum_attributions"] is not None
    assert res["captum_attributions"]["method"] == "IntegratedGradients"
    assert res["cross_method_consistency"] is not None
    assert len(res["modality_contributions"]) == 4


def test_insufficient_data_handling():
    """Upstream validation or prediction failure returns INSUFFICIENT_DATA without fabrication."""
    out_val = ExplainabilityAgent().run(
        GraphState(validation={"status": "FAILED", "errors": ["Missing SAR"]})
    )
    assert out_val.explanations["status"] == "INSUFFICIENT_DATA"
    assert out_val.explanations["insufficient_data"] is True
    assert out_val.explanations["top_drivers"] == []

    out_pred = ExplainabilityAgent().run(
        GraphState(
            validation={"status": "PASSED"},
            flood_prediction={"status": "INSUFFICIENT_DATA", "risk_level": "INSUFFICIENT_DATA", "risk_score": None},
        )
    )
    assert out_pred.explanations["status"] == "INSUFFICIENT_DATA"
    assert out_pred.explanations["local_shap"] is None


def test_error_handling_and_state_preservation(monkeypatch):
    """Unhandled exceptions are caught in state.errors and existing fields are preserved."""
    agent = ExplainabilityAgent()

    def boom(**_kwargs):
        raise RuntimeError("simulated xai crash")

    monkeypatch.setattr(agent, "explain", boom)
    state = GraphState(
        validation={"status": "PASSED"},
        flood_prediction=_sample_flood_prediction(),
        uncertainty={"status": "COMPLETED", "uncertainty_score": 0.2},
        errors=["prior_err"],
        execution_metadata={"trace": "xai-1"},
    )
    out = agent.run(state)
    assert out.explanations["status"] == "ERROR"
    assert any("simulated xai crash" in e for e in out.errors)
    assert "prior_err" in out.errors
    assert out.execution_metadata["trace"] == "xai-1"
    assert "explainability_agent" in out.execution_metadata


def test_langgraph_explainability_node_integration():
    """Verify ExplainabilityAgent executes smoothly downstream in LangGraph."""
    compiled = build_graph().compile()
    vv = np.full((20, 20), -10.0, dtype=np.float32)
    vh = np.full((20, 20), -17.0, dtype=np.float32)
    dry = np.full((20, 20), -10.0, dtype=np.float32)
    vv[:4, :] = -22.0
    vh[:4, :] = -28.0
    raw = {
        "satellite_images": {"VV": vv, "VH": vh, "dry_VV": dry},
        "dem": np.full((20, 20), 20.0, dtype=np.float32),
        "slope": np.full((20, 20), 1.0, dtype=np.float32),
        "twi": np.full((20, 20), 12.0, dtype=np.float32),
        "rainfall": [10.0, 50.0, 90.0],
        "coordinates": {"lat": 20.25, "lon": 85.83},
        "crs": "EPSG:4326",
        "timestamp": "2019-05-04T12:00:00+00:00",
        "metadata": {"source": "Sentinel-1", "acquisition_date": "2019-05-04"},
    }
    res = compiled.invoke(GraphState(raw_inputs=raw))
    assert res["explanations"]["status"] == "COMPLETED"
    assert len(res["explanations"]["top_drivers"]) >= 1
