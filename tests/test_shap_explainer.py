"""Automated Unit Tests for SHAP Explainer Module."""

import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.explainability.shap_explainer import ShapExplainer


@pytest.fixture
def synthetic_data_and_model():
    """Create reproducible synthetic dataset and trained tree classifier."""
    np.random.seed(42)
    N, M = 150, 6
    X = np.random.randn(N, M)
    # Target heavily influenced by feature 0 and feature 1
    y = (X[:, 0] * 1.5 + X[:, 1] * 2.0 + np.random.randn(N) * 0.1 > 0).astype(int)

    feature_names = [f"feat_{i}" for i in range(M)]
    model = XGBClassifier(n_estimators=15, max_depth=3, random_state=42, eval_metric="logloss")
    model.fit(X, y)

    return model, feature_names, X, y


def test_shap_explainer_initialization(synthetic_data_and_model):
    """Explainer should initialize with valid expected_value and feature names."""
    model, feature_names, X, y = synthetic_data_and_model
    explainer = ShapExplainer(model, feature_names, model_type="tree", background_data=X[:50])

    assert explainer.explainer is not None
    assert explainer.expected_value is not None
    assert len(explainer.feature_names) == 6


def test_shap_explainer_values_shape_and_magnitude(synthetic_data_and_model):
    """Computed SHAP values must match sample dimensions and reflect dominant features."""
    model, feature_names, X, y = synthetic_data_and_model
    explainer = ShapExplainer(model, feature_names, model_type="tree")

    shap_vals = explainer.explain(X[:25])
    assert shap_vals.shape == (25, 6)
    assert not np.isnan(shap_vals).any()

    # Features 0 and 1 should have highest global importance
    df_imp = explainer.compute_global_importance(shap_vals)
    top_feats = list(df_imp["feature"].head(2))
    assert "feat_0" in top_feats or "feat_1" in top_feats


def test_shap_local_explanation(synthetic_data_and_model):
    """Local explanation should return structured dictionary with contributions."""
    model, feature_names, X, y = synthetic_data_and_model
    explainer = ShapExplainer(model, feature_names, model_type="tree")

    shap_vals = explainer.explain(X[:1])
    prob = float(model.predict_proba(X[:1])[0, 1])

    local_dict = explainer.get_local_explanation(
        X_sample=X[0],
        shap_values_sample=shap_vals[0],
        predicted_prob=prob,
        actual_label=int(y[0]),
    )

    assert "base_value" in local_dict
    assert "contributions" in local_dict
    assert len(local_dict["contributions"]) == 6
    assert abs(local_dict["predicted_probability"] - prob) < 1e-5
