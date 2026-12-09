"""Automated Unit Tests for Uncertainty Estimator (Information-Theoretic Decomposition)."""

import pytest
import numpy as np

from src.uncertainty.uncertainty_estimator import UncertaintyEstimator


def test_uncertainty_decomposition_perfect_agreement():
    """When all members predict identical probabilities, epistemic uncertainty (mutual info) must be zero."""
    # 5 members predicting identical probability 0.8 across 10 samples
    member_probs = np.full((5, 10), 0.8, dtype=np.float32)
    decomp = UncertaintyEstimator.decompose_uncertainty(member_probs)

    np.testing.assert_allclose(decomp["mean_prob"], 0.8)
    np.testing.assert_allclose(decomp["predictive_variance"], 0.0, atol=1e-6)
    np.testing.assert_allclose(decomp["epistemic_uncertainty"], 0.0, atol=1e-6)
    # Total uncertainty must equal aleatoric uncertainty
    np.testing.assert_allclose(decomp["total_uncertainty"], decomp["aleatoric_uncertainty"], atol=1e-6)


def test_uncertainty_decomposition_maximum_disagreement():
    """When members maximally disagree (half predict 0.0, half predict 1.0), epistemic uncertainty is maximal."""
    member_probs = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ], dtype=np.float32)

    decomp = UncertaintyEstimator.decompose_uncertainty(member_probs)

    np.testing.assert_allclose(decomp["mean_prob"], 0.5)
    # Each member has 0 entropy, so aleatoric entropy is 0
    np.testing.assert_allclose(decomp["aleatoric_uncertainty"], 0.0, atol=1e-5)
    # Total entropy for p=0.5 is exactly 1 bit
    np.testing.assert_allclose(decomp["total_uncertainty"], 1.0, atol=1e-5)
    # Epistemic = Total - Aleatoric = 1.0 bit
    np.testing.assert_allclose(decomp["epistemic_uncertainty"], 1.0, atol=1e-5)


def test_uncertainty_bounds():
    """All uncertainty components must lie in [0, 1] for binary classification."""
    np.random.seed(42)
    member_probs = np.random.uniform(0.0, 1.0, (5, 50))
    decomp = UncertaintyEstimator.decompose_uncertainty(member_probs)

    for k in ["total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty"]:
        arr = decomp[k]
        assert (arr >= 0.0).all(), f"{k} has negative values: min={arr.min()}"
        assert (arr <= 1.0001).all(), f"{k} exceeds 1 bit: max={arr.max()}"


def test_invalid_input_less_than_2_members():
    """Estimator must raise ValueError if fewer than 2 members are provided."""
    with pytest.raises(ValueError, match="At least 2 ensemble members required"):
        UncertaintyEstimator.decompose_uncertainty(np.array([[0.5, 0.6]]))
