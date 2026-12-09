"""Comprehensive tests for Phase 10 Uncertainty Assessment Agent."""

from __future__ import annotations

import builtins
import numpy as np
import pytest

from src.agents.uncertainty_agent import (
    DEFAULT_DEEP_ENSEMBLE_FEATURES,
    UncertaintyAgent,
    UncertaintyAssessmentAgent,
    UncertaintyConfig,
)
from src.workflows.aquaguard_graph import build_graph
from src.workflows.state import GraphState


def _make_calibration_data(n: int = 100, seed: int = 42) -> dict:
    """Create deterministic binary calibration dataset (probs + y_true)."""
    rng = np.random.default_rng(seed)
    y_cal = rng.choice([0, 1], size=n, p=[0.6, 0.4])
    p_cal = np.where(
        y_cal == 1,
        rng.uniform(0.80, 0.98, size=n),
        rng.uniform(0.02, 0.20, size=n),
    )
    return {"probs": p_cal, "y_true": y_cal, "alpha": 0.05}


def _make_valid_multimodal_raw(
    member_probs: np.ndarray | None = None,
    with_calibration: bool = False,
) -> dict:
    """Create valid raw_inputs compatible with DataValidationAgent + FloodRiskAgent."""
    vv = np.full((20, 20), -10.0, dtype=np.float32)
    vh = np.full((20, 20), -17.0, dtype=np.float32)
    dry_vv = np.full((20, 20), -10.0, dtype=np.float32)
    vv[:4, :] = -22.0
    vh[:4, :] = -28.0

    raw = {
        "satellite_images": {"VV": vv, "VH": vh, "dry_VV": dry_vv},
        "dem": np.full((20, 20), 20.0, dtype=np.float32),
        "slope": np.full((20, 20), 1.0, dtype=np.float32),
        "twi": np.full((20, 20), 12.0, dtype=np.float32),
        "rainfall": [15.0, 50.0, 95.0],
        "coordinates": {"lat": 20.25, "lon": 85.83},
        "crs": "EPSG:4326",
        "timestamp": "2019-05-04T12:00:00+00:00",
        "metadata": {"source": "Sentinel-1 + IMD", "acquisition_date": "2019-05-04"},
    }
    if member_probs is not None:
        raw["member_probabilities"] = member_probs
    if with_calibration:
        raw["calibration_data"] = _make_calibration_data()
    return raw


# ------------------------------------------------------------------
# Phase 7 Component Integration Tests
# ------------------------------------------------------------------
def test_deep_ensemble_and_estimator_integration():
    """Verify Deep Ensemble checkpoint path (mocked) integrates with UncertaintyEstimator."""
    agent = UncertaintyAgent()

    def fake_checkpoints(tabular_features, raw, warnings):
        # 5 members with slight spread around 0.90
        return np.array([[0.88], [0.90], [0.91], [0.89], [0.92]], dtype=np.float32)

    agent._run_deep_ensemble_checkpoints = fake_checkpoints  # type: ignore[method-assign]

    tabular = {col: 1.0 for col in DEFAULT_DEEP_ENSEMBLE_FEATURES}
    state = GraphState(
        raw_inputs={"tabular_features": tabular, "satellite_images": {"VV": np.zeros((2, 2))}},
        flood_prediction={"status": "COMPLETED", "risk_level": "SEVERE", "risk_score": 85.0},
    )
    out = agent.run(state)
    unc = out.uncertainty
    assert unc["status"] == "COMPLETED"
    assert unc["insufficient_data"] is False
    assert unc["decomposition"]["source"] == "DeepEnsemble_checkpoints"
    assert unc["decomposition"]["n_members"] == 5
    assert unc["decomposition"]["total_uncertainty_bits"] > 0.0
    assert unc["decomposition"]["epistemic_uncertainty_bits"] >= 0.0


def test_conformal_prediction_integration():
    """Verify SplitConformalClassifier produces conformal sets & exchangeability warning."""
    cal = _make_calibration_data(n=120)
    # 5 confident members near 0.96 -> singleton {1}, plus ambiguous sample 0.50 -> {0, 1}
    member_probs = np.array(
        [
            [0.96, 0.50],
            [0.97, 0.48],
            [0.95, 0.52],
            [0.96, 0.50],
            [0.96, 0.50],
        ],
        dtype=np.float32,
    )
    raw = _make_valid_multimodal_raw(member_probs=member_probs)
    raw["calibration_data"] = cal

    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 65.0},
        raw_inputs=raw,
    )
    assert res["status"] == "COMPLETED"
    pi = res["prediction_interval"]
    assert pi is not None
    assert pi["method"] == "SplitConformalClassifier"
    assert pi["n_calibration"] == 120
    assert len(pi["prediction_sets"]) == 2
    assert 1 in pi["prediction_sets"][0]
    assert pi["exchangeability_assumption_verified"] is False
    assert any("exchangeability" in w.lower() for w in res["uncertainty_warnings"])


def test_calibration_integration():
    """Verify ModelCalibrator computes ECE/MCE/Brier/NLL and separates raw vs calibrated confidence."""
    cal = _make_calibration_data(n=150)
    member_probs = np.full((5, 1), 0.92, dtype=np.float32)
    raw = _make_valid_multimodal_raw(member_probs=member_probs)
    raw["calibration_data"] = cal

    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "SEVERE", "risk_score": 88.0},
        raw_inputs=raw,
    )
    assert res["calibration_metrics"] is not None
    for key in ("ece", "mce", "brier_score", "nll", "bin_confidences", "bin_accuracies"):
        assert key in res["calibration_metrics"]
    assert res["raw_model_confidence"] == pytest.approx(0.92, abs=1e-4)
    assert res["calibrated_confidence"] is not None
    assert 0.0 <= res["calibrated_confidence"] <= 1.0


# ------------------------------------------------------------------
# Uncertainty Level Scenarios
# ------------------------------------------------------------------
def test_low_uncertainty_scenario():
    """Strong consensus near 0.98 yields LOW uncertainty."""
    member_probs = np.full((5, 1), 0.98, dtype=np.float32)
    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "SEVERE", "risk_score": 90.0},
        raw_inputs={"member_probabilities": member_probs},
    )
    assert res["status"] == "COMPLETED"
    assert res["uncertainty_level"] == "LOW"
    assert 0.0 <= res["uncertainty_score"] < 0.25
    assert res["is_high_uncertainty"] is False


def test_moderate_uncertainty_scenario():
    """Moderate probability spread around ~0.90 yields MODERATE uncertainty."""
    member_probs = np.array([[0.89], [0.90], [0.91], [0.90], [0.90]], dtype=np.float32)
    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 70.0},
        raw_inputs={"member_probabilities": member_probs},
    )
    assert res["status"] == "COMPLETED"
    assert res["uncertainty_level"] == "MODERATE"
    assert 0.25 <= res["uncertainty_score"] < 0.50
    assert res["is_high_uncertainty"] is False


def test_high_uncertainty_scenario():
    """Strong disagreement across ensemble members triggers HIGH/VERY HIGH uncertainty."""
    member_probs = np.array([[0.05], [0.95], [0.10], [0.90], [0.50]], dtype=np.float32)
    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "MODERATE", "risk_score": 48.0},
        raw_inputs={"member_probabilities": member_probs},
    )
    assert res["status"] == "COMPLETED"
    assert res["uncertainty_level"] in {"HIGH", "VERY HIGH"}
    assert res["uncertainty_score"] >= 0.50
    assert res["is_high_uncertainty"] is True
    assert res["uncertainty_type"] in {"EPISTEMIC", "MIXED"}


# ------------------------------------------------------------------
# Missing, Empty, Invalid, Insufficient, and No-Fabrication Tests
# ------------------------------------------------------------------
def test_missing_model_outputs_returns_insufficient_data():
    """Without model/ensemble probabilities, uncertainty must NOT be fabricated."""
    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "MODERATE", "risk_score": 40.0, "confidence_score": None},
        raw_inputs={"rainfall": [20.0]},
    )
    assert res["status"] == "INSUFFICIENT_DATA"
    assert res["insufficient_data"] is True
    assert res["uncertainty_score"] is None
    assert res["uncertainty_level"] == "INSUFFICIENT_DATA"
    assert res["prediction_interval"] is None
    assert res["calibrated_confidence"] is None


def test_missing_satellite_imagery():
    """Missing satellite imagery warns explicitly and avoids zero-uncertainty assumption."""
    # Without model outputs -> INSUFFICIENT_DATA + satellite warning
    res_no_model = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 60.0, "confidence_score": None},
        raw_inputs={"rainfall": [80.0]},
    )
    assert res_no_model["insufficient_data"] is True
    assert any("satellite imagery" in w.lower() for w in res_no_model["uncertainty_warnings"])

    # With ensemble probabilities but missing satellite imagery -> completes with explicit warning
    res_with_ens = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 65.0},
        raw_inputs={"member_probabilities": np.full((5, 1), 0.90, dtype=np.float32)},
    )
    assert res_with_ens["status"] == "COMPLETED"
    assert any("satellite imagery" in w.lower() for w in res_with_ens["uncertainty_warnings"])


def test_empty_input_dictionary():
    """Empty input dict + no flood_prediction must return INSUFFICIENT_DATA."""
    state = UncertaintyAgent().run(GraphState(raw_inputs={}))
    assert state.uncertainty["status"] == "INSUFFICIENT_DATA"
    assert state.uncertainty["insufficient_data"] is True
    assert state.uncertainty["uncertainty_score"] is None


def test_invalid_inputs():
    """Out-of-range / NaN probabilities or corrupted raw_inputs are rejected safely."""
    res1 = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_score": 50.0},
        raw_inputs={"member_probabilities": np.array([[1.5], [-0.2]])},
    )
    assert res1["status"] == "INSUFFICIENT_DATA"
    assert res1["uncertainty_score"] is None

    res2 = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED"},
        raw_inputs="not_a_dict",  # type: ignore[arg-type]
    )
    assert res2["status"] == "INSUFFICIENT_DATA"
    assert res2["insufficient_data"] is True


def test_insufficient_data_from_upstream_agents():
    """Upstream validation or flood_risk failure yields INSUFFICIENT_DATA without fabrication."""
    out_val_fail = UncertaintyAgent().run(
        GraphState(validation={"status": "FAILED", "errors": ["Missing CRS"]})
    )
    assert out_val_fail.uncertainty["status"] == "INSUFFICIENT_DATA"
    assert out_val_fail.uncertainty["insufficient_data"] is True
    assert out_val_fail.uncertainty["uncertainty_score"] is None

    out_flood_insuff = UncertaintyAgent().run(
        GraphState(
            validation={"status": "PASSED"},
            flood_prediction={"status": "INSUFFICIENT_DATA", "risk_level": "INSUFFICIENT_DATA", "risk_score": None},
        )
    )
    assert out_flood_insuff.uncertainty["status"] == "INSUFFICIENT_DATA"
    assert out_flood_insuff.uncertainty["insufficient_data"] is True


def test_missing_optional_dependencies_torch(monkeypatch):
    """If torch is unavailable, checkpoint inference degrades gracefully without crashing."""
    real_import = builtins.__import__

    def mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("Simulated missing torch")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    tabular = {col: 1.0 for col in DEFAULT_DEEP_ENSEMBLE_FEATURES}
    res = UncertaintyAgent(UncertaintyConfig(enable_deep_ensemble_checkpoints=True)).assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 60.0, "confidence_score": 0.90},
        raw_inputs={"tabular_features": tabular},
    )
    assert res["status"] == "COMPLETED"
    assert any("unavailable" in w.lower() for w in res["uncertainty_warnings"])


def test_no_fabricated_uncertainty_outputs():
    """When calibration data is absent, conformal sets and calibrated confidence remain None."""
    res = UncertaintyAgent().assess(
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 60.0, "confidence_score": 0.85},
        raw_inputs={"satellite_images": {"VV": np.zeros((4, 4)), "VH": np.zeros((4, 4))}},
    )
    assert res["status"] == "COMPLETED"
    assert res["prediction_interval"] is None
    assert res["conformal_prediction_set"] is None
    assert res["calibrated_confidence"] is None
    assert res["calibration_metrics"] is None
    assert any("uncalibrated" in w.lower() for w in res["uncertainty_warnings"])


# ------------------------------------------------------------------
# Error Handling, State Preservation & LangGraph Integration
# ------------------------------------------------------------------
def test_error_handling(monkeypatch):
    """Unhandled exceptions inside assess() are caught and recorded in state.errors."""
    agent = UncertaintyAgent()

    def boom(**_kwargs):
        raise RuntimeError("simulated uncertainty failure")

    monkeypatch.setattr(agent, "assess", boom)
    state = GraphState(
        validation={"status": "PASSED"},
        flood_prediction={"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 65.0},
    )
    out = agent.run(state)
    assert out.uncertainty["status"] == "ERROR"
    assert out.uncertainty["insufficient_data"] is True
    assert any("simulated uncertainty failure" in e for e in out.errors)


def test_state_preservation():
    """Existing GraphState fields are preserved untouched by UncertaintyAssessmentAgent."""
    flood_pred = {"status": "COMPLETED", "risk_level": "HIGH", "risk_score": 70.0, "confidence_score": 0.91}
    initial = GraphState(
        raw_inputs={"member_probabilities": np.full((3, 1), 0.91, dtype=np.float32)},
        validation={"status": "PASSED"},
        flood_prediction=flood_pred,
        errors=["prior_note"],
        execution_metadata={"trace_id": "uq-999"},
    )
    out = UncertaintyAssessmentAgent().run(initial)
    assert out.validation == {"status": "PASSED"}
    assert out.flood_prediction == flood_pred
    assert "prior_note" in out.errors
    assert out.execution_metadata["trace_id"] == "uq-999"
    assert "uncertainty_agent" in out.execution_metadata
    assert out.explanations is None
    assert out.generated_report is None


def test_langgraph_integration_end_to_end():
    """Verify DataValidation -> FloodRisk -> Uncertainty works end-to-end in LangGraph."""
    compiled = build_graph().compile()

    member_probs = np.array([[0.85], [0.87], [0.88], [0.86], [0.89]], dtype=np.float32)
    raw_valid = _make_valid_multimodal_raw(member_probs=member_probs, with_calibration=True)
    res = compiled.invoke(GraphState(raw_inputs=raw_valid))

    assert res["validation"]["status"] == "PASSED"
    assert res["flood_prediction"]["status"] == "COMPLETED"
    assert res["uncertainty"]["status"] == "COMPLETED"
    assert res["uncertainty"]["insufficient_data"] is False
    assert res["uncertainty"]["decomposition"]["n_members"] == 5
    assert res["uncertainty"]["prediction_interval"] is not None
    assert res["uncertainty"]["calibration_metrics"] is not None
    assert res["uncertainty"]["observation_mode"] == "historical_analysis"

    # Validation failure should NOT execute FloodRiskAgent or UncertaintyAgent
    res_fail = compiled.invoke(GraphState(raw_inputs={}))
    assert res_fail["validation"]["status"] == "FAILED"
    assert res_fail.get("flood_prediction") is None
    assert res_fail.get("uncertainty") is None
