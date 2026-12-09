"""Comprehensive tests for Phase 10 Flood Risk Analysis Agent."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.flood_risk_agent import (
    FloodRiskAgent,
    FloodRiskAnalysisAgent,
    RiskScoringConfig,
)
from src.workflows.aquaguard_graph import build_graph
from src.workflows.state import GraphState


def _make_base_inputs(
    vv_val: float = -10.0,
    vh_val: float = -17.0,
    dry_vv_val: float | None = None,
    flood_rows: int = 0,
    dem_val: float = 45.0,
    slope_val: float = 5.0,
    twi_val: float = 7.0,
    rainfall: list[float] | None = None,
    timestamp: str = "2019-05-04T12:00:00+00:00",
) -> dict:
    """Create valid physically grounded SAR + terrain + rainfall inputs."""
    vv = np.full((20, 20), vv_val, dtype=np.float32)
    vh = np.full((20, 20), vh_val, dtype=np.float32)
    if flood_rows > 0:
        vv[:flood_rows, :] = -22.0
        vh[:flood_rows, :] = -28.0

    sat = {"VV": vv, "VH": vh}
    if dry_vv_val is not None:
        sat["dry_VV"] = np.full((20, 20), dry_vv_val, dtype=np.float32)

    return {
        "satellite_images": sat,
        "dem": np.full((20, 20), dem_val, dtype=np.float32),
        "slope": np.full((20, 20), slope_val, dtype=np.float32),
        "twi": np.full((20, 20), twi_val, dtype=np.float32),
        "rainfall": [0.0, 1.0] if rainfall is None else rainfall,
        "coordinates": {"lat": 20.25, "lon": 85.83},
        "crs": "EPSG:4326",
        "timestamp": timestamp,
        "metadata": {
            "source": "Copernicus Sentinel-1 + IMD",
            "acquisition_date": "2019-05-04",
        },
    }


# ------------------------------------------------------------------
# Risk Level Scenario Tests
# ------------------------------------------------------------------
def test_low_risk_scenario():
    """Dry conditions, high elevation, steep slope, light rain, 0% inundation -> LOW."""
    raw = _make_base_inputs(
        vv_val=-9.0,
        vh_val=-16.0,
        dry_vv_val=-9.0,
        flood_rows=0,
        dem_val=65.0,
        slope_val=10.0,
        twi_val=4.0,
        rainfall=[0.0, 0.0, 1.0],
    )
    state = FloodRiskAgent().run(GraphState(raw_inputs=raw, validation={"status": "PASSED"}))
    pred = state.flood_prediction
    assert pred["status"] == "COMPLETED"
    assert pred["risk_level"] == "LOW"
    assert 0.0 <= pred["risk_score"] < 25.0
    assert pred["flood_extent"]["inundated_percentage"] == 0.0
    assert pred["recommended_actions"]


def test_moderate_risk_scenario():
    """Localized inundation + moderate rainfall + moderate terrain -> MODERATE."""
    raw = _make_base_inputs(
        vv_val=-9.0,
        vh_val=-16.0,
        dry_vv_val=-9.0,
        flood_rows=1,  # 20/400 = 5% -> ~53.6 inundation score
        dem_val=42.0,
        slope_val=5.5,
        twi_val=8.0,
        rainfall=[5.0, 10.0, 25.0],  # Moderate rain (~33 score)
    )
    # Lower inundation to 1.5% via flood_detection override for deterministic MODERATE band
    raw["flood_detection"] = {"inundated_percentage": 1.5, "model_name": "test_sar"}
    raw["satellite_images"]["dry_VV"] = np.full((20, 20), -9.0, dtype=np.float32)
    raw["satellite_images"]["VV"] = np.full((20, 20), -9.0, dtype=np.float32)

    state = FloodRiskAgent().run(GraphState(raw_inputs=raw, validation={"status": "PASSED"}))
    pred = state.flood_prediction
    assert pred["status"] == "COMPLETED"
    assert pred["risk_level"] == "MODERATE"
    assert 25.0 <= pred["risk_score"] < 50.0


def test_high_risk_scenario():
    """Significant ward-level inundation + heavy rainfall + low terrain -> HIGH."""
    raw = _make_base_inputs(
        vv_val=-9.5,
        vh_val=-16.5,
        dry_vv_val=-9.5,
        flood_rows=2,  # 40/400 = 10% inundated
        dem_val=25.0,
        slope_val=2.0,
        twi_val=11.0,
        rainfall=[20.0, 45.0, 80.0],  # Heavy rain
    )
    state = FloodRiskAgent().run(GraphState(raw_inputs=raw, validation={"status": "PASSED"}))
    pred = state.flood_prediction
    assert pred["status"] == "COMPLETED"
    assert pred["risk_level"] == "HIGH"
    assert 50.0 <= pred["risk_score"] < 75.0
    assert pred["flood_extent"]["inundated_percentage"] == pytest.approx(10.0, abs=0.1)


def test_severe_risk_scenario():
    """Widespread urban inundation (Cyclone-like) + extreme rain + floodplain -> SEVERE."""
    raw = _make_base_inputs(
        vv_val=-10.0,
        vh_val=-17.0,
        dry_vv_val=-10.0,
        flood_rows=5,  # 100/400 = 25% inundated
        dem_val=15.0,
        slope_val=0.5,
        twi_val=15.0,
        rainfall=[60.0, 120.0, 218.4],  # Extremely heavy rain (Cyclone Fani level)
    )
    raw["exposure"] = {"population_density": 9500, "built_up_fraction": 0.85}
    raw["vulnerability"] = {"drainage_deficit": 0.8, "social_vulnerability_index": 0.75}

    state = FloodRiskAgent().run(GraphState(raw_inputs=raw, validation={"status": "PASSED"}))
    pred = state.flood_prediction
    assert pred["status"] == "COMPLETED"
    assert pred["risk_level"] == "SEVERE"
    assert 75.0 <= pred["risk_score"] <= 100.0
    assert pred["exposure_assessment"]["assessed"] is True
    assert pred["vulnerability_assessment"]["assessed"] is True
    assert pred["provenance"]["observation_mode"] == "historical_analysis"


# ------------------------------------------------------------------
# Missing / Empty / Invalid / Insufficient Data Tests
# ------------------------------------------------------------------
def test_missing_flood_detection_output_falls_back_to_sar():
    """When pre-computed flood_detection is absent, agent uses SAR + rainfall + terrain."""
    raw = _make_base_inputs(
        vv_val=-10.0,
        vh_val=-17.0,
        dry_vv_val=-10.0,
        flood_rows=3,  # 15% inundated
        rainfall=[30.0, 75.0],
    )
    assert "flood_detection" not in raw
    state = FloodRiskAgent().run(GraphState(raw_inputs=raw))
    pred = state.flood_prediction
    assert pred["status"] == "COMPLETED"
    assert pred["risk_level"] in {"HIGH", "SEVERE"}
    assert any("No pre-computed flood detection output" in l for l in pred["data_limitations"])


def test_missing_satellite_imagery_without_detection_returns_insufficient_data():
    """Missing both SAR imagery and flood detection must return INSUFFICIENT_DATA."""
    raw = {
        "rainfall": [10.0],
        "coordinates": {"lat": 20.25, "lon": 85.83},
        "crs": "EPSG:4326",
        "timestamp": "2019-05-04T12:00:00+00:00",
        "metadata": {"source": "IMD", "acquisition_date": "2019-05-04"},
    }
    state = FloodRiskAgent().run(GraphState(raw_inputs=raw))
    pred = state.flood_prediction
    assert pred["status"] == "INSUFFICIENT_DATA"
    assert pred["risk_level"] == "INSUFFICIENT_DATA"
    assert pred["risk_score"] is None


def test_missing_satellite_imagery_with_flood_detection_succeeds():
    """Missing SAR imagery still works if pre-computed flood_detection is supplied."""
    raw = {
        "flood_detection": {
            "flood_probability": 0.82,
            "inundated_percentage": 12.0,
            "confidence": 0.91,
            "model_name": "multimodal_xgboost",
        },
        "rainfall": [90.0],
        "dem": np.full((5, 5), 20.0),
        "slope": np.full((5, 5), 1.0),
        "twi": np.full((5, 5), 12.0),
    }
    state = FloodRiskAgent().run(GraphState(raw_inputs=raw))
    pred = state.flood_prediction
    assert pred["status"] == "COMPLETED"
    assert pred["risk_level"] in {"HIGH", "SEVERE"}
    assert pred["confidence_score"] == pytest.approx(0.91, abs=1e-4)
    assert any("satellite imagery not provided" in l.lower() for l in pred["data_limitations"])


def test_empty_input_dictionary():
    """Empty dictionary must return INSUFFICIENT_DATA and never LOW risk."""
    state = FloodRiskAgent().run(GraphState(raw_inputs={}))
    pred = state.flood_prediction
    assert pred["status"] == "INSUFFICIENT_DATA"
    assert pred["risk_level"] == "INSUFFICIENT_DATA"
    assert pred["risk_score"] is None


def test_invalid_input_data():
    """Corrupted inputs (negative rainfall, NaN SAR, invalid probability) fail safely."""
    raw = {
        "satellite_images": {
            "VV": np.full((5, 5), np.nan),
            "VH": np.full((5, 5), np.nan),
        },
        "rainfall": [-15.0],
        "flood_detection": {"flood_probability": 1.8},
    }
    state = FloodRiskAgent().run(GraphState(raw_inputs=raw))
    pred = state.flood_prediction
    assert pred["status"] == "INSUFFICIENT_DATA"
    assert pred["risk_level"] == "INSUFFICIENT_DATA"
    assert pred["risk_score"] is None
    assert len(pred["data_limitations"]) >= 2


def test_insufficient_data_when_validation_failed():
    """If upstream validation status is FAILED, FloodRiskAgent refuses to fabricate risk."""
    raw = _make_base_inputs()
    state = GraphState(
        raw_inputs=raw,
        validation={"status": "FAILED", "errors": ["Missing CRS"]},
    )
    out = FloodRiskAgent().run(state)
    assert out.flood_prediction["status"] == "INSUFFICIENT_DATA"
    assert out.flood_prediction["risk_level"] == "INSUFFICIENT_DATA"
    assert out.flood_prediction["risk_score"] is None


# ------------------------------------------------------------------
# Boundary, Confidence, Hazard vs Exposure/Vulnerability Tests
# ------------------------------------------------------------------
def test_risk_score_boundaries_zero_and_hundred():
    """Verify exact 0.0 and 100.0 score boundaries map to LOW and SEVERE."""
    # Exact 0.0 scenario
    raw_zero = {
        "flood_detection": {"flood_probability": 0.0, "inundated_percentage": 0.0},
        "dem": np.full((4, 4), 80.0),
        "slope": np.full((4, 4), 15.0),
        "twi": np.full((4, 4), 3.0),
        "rainfall": [0.0],
    }
    res_zero = FloodRiskAgent().analyze(raw_zero)
    assert res_zero["risk_score"] == 0.0
    assert res_zero["risk_level"] == "LOW"

    # Exact 100.0 scenario
    raw_hundred = {
        "flood_detection": {"flood_probability": 1.0, "inundated_percentage": 40.0},
        "dem": np.full((4, 4), 10.0),
        "slope": np.full((4, 4), 0.0),
        "twi": np.full((4, 4), 18.0),
        "rainfall": [350.0],
        "exposure": {"score": 100.0},
        "vulnerability": {"score": 100.0},
    }
    res_hundred = FloodRiskAgent().analyze(raw_hundred)
    assert res_hundred["risk_score"] == 100.0
    assert res_hundred["risk_level"] == "SEVERE"


def test_confidence_score_handling():
    """Confidence is reported ONLY when supported by model outputs or SAR consensus."""
    # Case 1: Single-date SAR + rainfall + terrain (no model probs, no dry reference) -> None
    raw_no_conf = _make_base_inputs(vv_val=-10.0, vh_val=-17.0, dry_vv_val=None)
    # Give bimodal water so Otsu runs cleanly without uniform-zero
    raw_no_conf["satellite_images"]["VV"][:4, :] = -22.0
    res_no_conf = FloodRiskAgent().analyze(raw_no_conf)
    assert res_no_conf["status"] == "COMPLETED"
    assert res_no_conf["confidence_score"] is None
    assert res_no_conf["confidence_basis"] == "UNAVAILABLE_NO_MODEL_CONFIDENCE"

    # Case 2: Explicit model confidence supplied
    raw_with_conf = _make_base_inputs(vv_val=-10.0, dry_vv_val=None)
    raw_with_conf["flood_detection"] = {
        "probabilities": [0.05, 0.10, 0.25, 0.60],
        "confidence": 0.88,
        "model_name": "xgb_susceptibility",
    }
    res_with_conf = FloodRiskAgent().analyze(raw_with_conf)
    assert res_with_conf["confidence_score"] == pytest.approx(0.88, abs=1e-4)

    # Case 3: Missing exposure/vulnerability remain NOT_ASSESSED rather than 0
    assert res_with_conf["exposure_assessment"]["assessed"] is False
    assert res_with_conf["exposure_assessment"]["score"] is None
    assert res_with_conf["vulnerability_assessment"]["assessed"] is False
    assert res_with_conf["vulnerability_assessment"]["score"] is None


def test_optional_ml_model_mocked_integration(monkeypatch):
    """Verify optional tabular ML model pathway integrates cleanly when mocked."""
    agent = FloodRiskAgent(RiskScoringConfig(enable_pretrained_ml=True))

    def fake_ml(raw_inputs, limitations, evidence, invalid_issues):
        evidence.append("Mocked XGBoost prediction: High (confidence=0.93).")
        return {"score": 72.0, "confidence": 0.93, "predicted_class": "High"}

    monkeypatch.setattr(agent, "_run_optional_tabular_model", fake_ml)
    raw = _make_base_inputs(vv_val=-10.0, dry_vv_val=-10.0, flood_rows=2, rainfall=[70.0])
    res = agent.analyze(raw)
    assert res["status"] == "COMPLETED"
    assert res["confidence_score"] is not None
    assert any("Mocked XGBoost" in ev for ev in res["supporting_evidence"])


# ------------------------------------------------------------------
# Error Handling, State Preservation & LangGraph Integration
# ------------------------------------------------------------------
def test_error_handling(monkeypatch):
    """Exceptions raised inside analyze() are caught and recorded in state.errors."""
    agent = FloodRiskAgent()

    def boom(_raw):
        raise RuntimeError("simulated risk analysis failure")

    monkeypatch.setattr(agent, "analyze", boom)
    state = GraphState(raw_inputs={"rainfall": [10.0]}, validation={"status": "PASSED"})
    out = agent.run(state)
    assert out.flood_prediction["status"] == "ERROR"
    assert out.flood_prediction["risk_level"] == "INSUFFICIENT_DATA"
    assert any("simulated risk analysis failure" in err for err in out.errors)


def test_state_preservation():
    """Pre-existing state fields (errors, execution_metadata, raw_inputs) are preserved."""
    raw = _make_base_inputs(vv_val=-10.0, dry_vv_val=-10.0, flood_rows=2, rainfall=[50.0])
    initial = GraphState(
        raw_inputs=raw,
        validation={"status": "PASSED"},
        errors=["prior_warning_note"],
        execution_metadata={"trace_id": "abc-123"},
    )
    out = FloodRiskAnalysisAgent().run(initial)
    assert out.raw_inputs is initial.raw_inputs
    assert set(out.raw_inputs.keys()) == set(raw.keys())
    np.testing.assert_array_equal(out.raw_inputs["dem"], raw["dem"])
    assert out.validation == {"status": "PASSED"}
    assert "prior_warning_note" in out.errors
    assert out.execution_metadata["trace_id"] == "abc-123"
    assert "flood_risk_agent" in out.execution_metadata
    assert out.uncertainty is None
    assert out.generated_report is None


def test_langgraph_integration_valid_and_invalid():
    """End-to-end LangGraph execution runs FloodRiskAgent on valid inputs and skips on failure."""
    compiled = build_graph().compile()

    # 1. Valid multimodal inputs -> DataValidation PASSED -> FloodRiskAgent runs
    raw_valid = _make_base_inputs(
        vv_val=-10.0,
        vh_val=-17.0,
        dry_vv_val=-10.0,
        flood_rows=4,  # 20% inundated
        dem_val=18.0,
        slope_val=1.0,
        twi_val=13.0,
        rainfall=[30.0, 95.0, 150.0],
    )
    res_valid = compiled.invoke(GraphState(raw_inputs=raw_valid))
    assert res_valid["validation"]["status"] == "PASSED"
    assert res_valid["flood_prediction"]["status"] == "COMPLETED"
    assert res_valid["flood_prediction"]["risk_level"] in {"HIGH", "SEVERE"}
    assert res_valid["flood_prediction"]["flood_extent"]["inundated_percentage"] == pytest.approx(
        20.0, abs=0.1
    )

    # 2. Invalid empty inputs -> DataValidation FAILED -> FloodRiskAgent NOT executed
    res_invalid = compiled.invoke(GraphState(raw_inputs={}))
    assert res_invalid["validation"]["status"] == "FAILED"
    assert res_invalid.get("flood_prediction") is None
