"""Automated Unit Tests for Split Conformal Prediction."""

import pytest
import numpy as np

from src.uncertainty.conformal_prediction import SplitConformalClassifier


def test_conformal_quantile_finite_sample_correction():
    """Verify finite-sample quantile calculation on synthetic calibration scores."""
    clf = SplitConformalClassifier(alphas=[0.10, 0.05])
    # 100 perfectly calibrated samples
    np.random.seed(42)
    y_cal = np.random.choice([0, 1], 100)
    # Good model: predicts true class with high prob 0.95
    p_cal = np.where(y_cal == 1, 0.95, 0.05)

    quantiles = clf.calibrate(p_cal, y_cal)
    assert 0.10 in quantiles and 0.05 in quantiles
    # Since model is confident (true prob 0.95, score 0.05), quantile should be small (~0.05)
    assert quantiles[0.05] < 0.15


def test_conformal_prediction_sets_structure():
    """Prediction sets must contain valid classes subset of {0, 1}."""
    clf = SplitConformalClassifier(alphas=[0.10, 0.05])
    y_cal = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1] * 10)
    p_cal = np.where(y_cal == 1, 0.9, 0.1)
    clf.calibrate(p_cal, y_cal)

    # Test samples: confident dry (0.01), confident flood (0.99), and ambiguous (0.50)
    p_test = np.array([0.01, 0.99, 0.50])
    sets = clf.predict_sets(p_test, alpha=0.05)

    assert len(sets) == 3
    # All elements must be in {0, 1}
    for s in sets:
        assert set(s).issubset({0, 1})
    assert 0 in sets[0]  # Confident dry should contain 0
    assert 1 in sets[1]  # Confident flood should contain 1


def test_conformal_coverage_guarantee():
    """Empirical coverage on i.i.d. test set must be approximately >= (1 - alpha)."""
    np.random.seed(123)
    n_cal = 500
    n_test = 500

    y_cal = np.random.choice([0, 1], n_cal)
    p_cal = np.where(y_cal == 1, np.random.uniform(0.7, 1.0, n_cal), np.random.uniform(0.0, 0.3, n_cal))

    y_test = np.random.choice([0, 1], n_test)
    p_test = np.where(y_test == 1, np.random.uniform(0.7, 1.0, n_test), np.random.uniform(0.0, 0.3, n_test))

    clf = SplitConformalClassifier(alphas=[0.10, 0.05, 0.01])
    clf.calibrate(p_cal, y_cal)
    eval_res = clf.evaluate_test(p_test, y_test)

    for alpha in [0.10, 0.05, 0.01]:
        info = eval_res["results_by_alpha"][f"alpha_{alpha:.2f}"]
        emp_cov = info["empirical_coverage"]
        nom_cov = 1.0 - alpha
        # Allow small statistical tolerance due to finite sample size
        assert emp_cov >= nom_cov - 0.03, f"Coverage failed for alpha={alpha}: emp={emp_cov}, nom={nom_cov}"


def test_conformal_rejects_uncalibrated_alpha():
    """Predicting with an uncalibrated alpha must raise ValueError."""
    clf = SplitConformalClassifier(alphas=[0.05])
    clf.calibrate(np.array([0.1]*20), np.array([0]*20))
    with pytest.raises(ValueError, match="Alpha 0.2 not calibrated"):
        clf.predict_sets(np.array([0.5]), alpha=0.20)


def test_conformal_k_greater_than_n_boundary():
    """When k = ceil((n+1)(1-alpha)) > n, quantile q must be capped safely at 1.0."""
    clf = SplitConformalClassifier(alphas=[0.01])
    # n = 20, (20 + 1) * 0.99 = 20.79 -> k = 21 > 20
    y_cal = np.array([0]*10 + [1]*10)
    p_cal = np.array([0.1]*10 + [0.9]*10)
    quantiles = clf.calibrate(p_cal, y_cal)
    assert quantiles[0.01] == 1.0
