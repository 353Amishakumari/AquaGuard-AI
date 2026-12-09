"""Automated Unit Tests for Explanation Evaluator Module."""

import pytest
import numpy as np

from src.explainability.explanation_evaluator import ExplanationEvaluator


def test_faithfulness_ablation_monotonicity():
    """Faithfulness evaluation should return increasing shifts as top features are ablated."""
    N, M = 30, 5
    np.random.seed(42)
    X = np.random.randn(N, M)
    # Simple linear decision boundary where feature 0 is critical
    predict_fn = lambda arr: 1.0 / (1.0 + np.exp(-(arr[:, 0] * 3.0 + arr[:, 1] * 2.0)))

    # Feature 0 has highest attribution
    attributions = np.zeros((N, M))
    attributions[:, 0] = 3.0
    attributions[:, 1] = 2.0
    attributions[:, 2:] = 0.1

    res = ExplanationEvaluator.evaluate_faithfulness_ablation(
        model_predict_fn=predict_fn,
        X=X,
        attributions=attributions,
        top_k_steps=[1, 2, 4],
    )

    assert "mean_prediction_shifts" in res
    assert "spearman_faithfulness_rho" in res
    assert len(res["mean_prediction_shifts"]) == 3
    # Spearman rho should be positive (monotonic increase in shift)
    assert res["spearman_faithfulness_rho"] > 0.5


def test_cross_method_consistency():
    """Cross-method evaluation should return high similarity for aligned attributions."""
    N, M = 20, 6
    np.random.seed(42)
    base_attr = np.random.randn(N, M)
    # Highly correlated secondary method (e.g. slight noise)
    other_attr = base_attr + np.random.normal(0, 0.05, size=(N, M))

    res = ExplanationEvaluator.evaluate_cross_method_consistency(
        attributions_method_a=base_attr,
        attributions_method_b=other_attr,
        feature_names=[f"f_{i}" for i in range(M)],
    )

    assert "mean_sample_cosine_similarity" in res
    assert "global_feature_rank_correlation" in res
    assert res["mean_sample_cosine_similarity"] > 0.85
    assert res["global_feature_rank_correlation"] > 0.85
