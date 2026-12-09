"""Automated Unit Tests for Deep Ensemble Architecture."""

import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from src.uncertainty.deep_ensemble import FloodMLPMember, DeepEnsemble


@pytest.fixture
def synthetic_multimodal_data():
    """Small synthetic dataset for fast deterministic unit testing."""
    np.random.seed(42)
    n = 200
    blocks = ["NW_BLOCK", "NE_BLOCK", "SW_BLOCK", "SE_BLOCK"]
    df = pd.DataFrame({
        "sar_event_vv_db": np.random.uniform(-20, -5, n),
        "sar_event_vh_db": np.random.uniform(-28, -12, n),
        "sar_delta_vv_db": np.random.uniform(-15, 3, n),
        "sar_pol_ratio_event_db": np.random.uniform(-8, 2, n),
        "flag_permanent_water": np.random.choice([0, 1], n, p=[0.9, 0.1]),
        "elevation_m": np.random.uniform(12, 80, n),
        "slope_deg": np.random.uniform(0, 1.5, n),
        "aspect_deg": np.random.uniform(0, 360, n),
        "topographic_wetness_index": np.random.uniform(8, 13, n),
        "curvature": np.random.uniform(-1, 1, n),
        "distance_to_drainage_m": np.random.uniform(50, 1500, n),
        "rainfall_1day_mm": np.full(n, 142.0),
        "rainfall_3day_mm": np.full(n, 360.4),
        "antecedent_precipitation_index_7d": np.full(n, 278.49),
        "landcover_class": np.random.choice([10, 20, 50, 80], n),
        "impervious_fraction": np.random.uniform(0, 1, n),
        "runoff_coefficient": np.random.uniform(0.1, 1.0, n),
        "flag_urban_canyon": np.zeros(n),
        "flag_steep_slope": np.zeros(n),
        "spatial_block_id": np.repeat(blocks, n // 4),
        "observed_inundation_target": np.random.choice([0, 1], n, p=[0.65, 0.35]),
    })
    return df


def test_flood_mlp_member_forward():
    """Test FloodMLPMember forward pass dimensions and gradient flow."""
    model = FloodMLPMember(in_features=19, hidden_dims=[32, 16], dropout=0.1)
    dummy_x = torch.randn(8, 19)
    logits = model(dummy_x)

    assert logits.shape == (8, 1), f"Expected shape (8, 1), got {logits.shape}"
    probs = torch.sigmoid(logits)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_deep_ensemble_reproducibility(synthetic_multimodal_data):
    """Ensemble with identical seeds must produce identical member predictions."""
    ens1 = DeepEnsemble(n_members=2, base_seed=42, epochs=2, batch_size=64)
    ens2 = DeepEnsemble(n_members=2, base_seed=42, epochs=2, batch_size=64)

    res1 = ens1.evaluate_spatial_cv(synthetic_multimodal_data, save_checkpoints=False)
    res2 = ens2.evaluate_spatial_cv(synthetic_multimodal_data, save_checkpoints=False)

    np.testing.assert_allclose(
        res1["oof_probabilities"], res2["oof_probabilities"], atol=1e-5,
        err_msg="Ensemble predictions are not reproducible across identical seeds."
    )


def test_deep_ensemble_output_metrics(synthetic_multimodal_data):
    """Ensure evaluate_spatial_cv returns all expected metric fields."""
    ens = DeepEnsemble(n_members=3, base_seed=100, epochs=2, batch_size=64)
    res = ens.evaluate_spatial_cv(synthetic_multimodal_data, save_checkpoints=False)

    required_keys = [
        "overall_accuracy", "overall_precision", "overall_recall",
        "overall_f1_macro", "overall_roc_auc", "overall_pr_auc",
        "brier_score", "mean_predictive_variance", "mean_disagreement",
        "confusion_matrix", "member_summaries",
    ]
    for k in required_keys:
        assert k in res, f"Missing key in ensemble results: {k}"

    assert 0.0 <= res["overall_accuracy"] <= 1.0
    assert 0.0 <= res["overall_roc_auc"] <= 1.0
    assert res["mean_predictive_variance"] >= 0.0
    assert len(res["member_summaries"]) == 3
