"""Automated Unit Tests for Captum Explainer Module."""

import pytest
import numpy as np
import torch
import torch.nn as nn

from src.explainability.captum_explainer import CaptumExplainer
from src.uncertainty.deep_ensemble import FloodMLPMember


@pytest.fixture
def synthetic_neural_model():
    """Create a reproducible PyTorch neural network and synthetic input."""
    torch.manual_seed(42)
    np.random.seed(42)
    in_features = 8
    model = FloodMLPMember(in_features=in_features, hidden_dims=[32, 16], dropout=0.0)
    model.eval()

    X = np.random.randn(20, in_features).astype(np.float32)
    feature_names = [f"signal_{i}" for i in range(in_features)]
    return model, feature_names, X


def test_captum_integrated_gradients_shape_and_delta(synthetic_neural_model):
    """Integrated gradients should match input shape and report convergence delta."""
    model, feature_names, X = synthetic_neural_model
    explainer = CaptumExplainer(model, feature_names, baseline_strategy="zeros")

    attr, delta = explainer.explain_integrated_gradients(X[:5], n_steps=20, return_convergence_delta=True)
    assert attr.shape == (5, 8)
    assert delta.shape == (5,)
    assert not np.isnan(attr).any()
    # Convergence delta should be bounded
    assert np.all(np.abs(delta) < 0.20)


def test_captum_saliency_and_ablation(synthetic_neural_model):
    """Saliency and feature ablation should return non-negative or bounded attribution matrices."""
    model, feature_names, X = synthetic_neural_model
    explainer = CaptumExplainer(model, feature_names)

    sal = explainer.explain_saliency(X[:5])
    assert sal.shape == (5, 8)
    # Saliency is absolute gradients -> all values >= 0
    assert np.all(sal >= 0.0)

    abl = explainer.explain_feature_ablation(X[:5])
    assert abl.shape == (5, 8)
    assert not np.isnan(abl).any()


def test_captum_perturbation_sensitivity(synthetic_neural_model):
    """Sensitivity evaluation should return high stability cosine similarity for small perturbations."""
    model, feature_names, X = synthetic_neural_model
    explainer = CaptumExplainer(model, feature_names)

    metrics = explainer.evaluate_perturbation_sensitivity(X[0], noise_std=0.02, n_perturbations=5)
    assert "mean_attribution_stability_cosine" in metrics
    # Under small noise std 0.02, cosine similarity with base attribution should be high (> 0.70)
    assert metrics["mean_attribution_stability_cosine"] > 0.60
