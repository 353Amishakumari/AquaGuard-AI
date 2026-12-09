"""Automated Unit Tests for Calibration and Reliability Metrics."""

import pytest
import numpy as np

from src.uncertainty.calibration import ModelCalibrator


def test_calibration_perfect_model():
    """A model with probabilities perfectly matching empirical frequencies must have low ECE."""
    # Group into bins: 0.1, 0.5, 0.9
    y_01 = np.random.choice([0, 1], size=100, p=[0.9, 0.1])
    y_05 = np.random.choice([0, 1], size=100, p=[0.5, 0.5])
    y_09 = np.random.choice([0, 1], size=100, p=[0.1, 0.9])

    y_true = np.concatenate([y_01, y_05, y_09])
    probs = np.concatenate([np.full(100, 0.1), np.full(100, 0.5), np.full(100, 0.9)])

    res = ModelCalibrator.compute_calibration_curve(y_true, probs, n_bins=10)

    assert res["ece"] < 0.10, f"ECE too high for well-calibrated synthetic data: {res['ece']}"
    assert 0.0 <= res["brier_score"] <= 1.0
    assert res["nll"] > 0.0


def test_compare_models_calibration():
    """compare_models_calibration must compare multiple model probability outputs."""
    y_true = np.array([0, 0, 1, 1] * 25)
    model_a = np.array([0.1, 0.2, 0.8, 0.9] * 25)  # Well calibrated
    model_b = np.array([0.9, 0.9, 0.1, 0.1] * 25)  # Poorly calibrated

    comp = ModelCalibrator.compare_models_calibration(y_true, {"Model_A": model_a, "Model_B": model_b})

    assert "Model_A" in comp and "Model_B" in comp
    assert comp["Model_A"]["brier_score"] < comp["Model_B"]["brier_score"]
    assert comp["Model_A"]["ece"] < comp["Model_B"]["ece"]
