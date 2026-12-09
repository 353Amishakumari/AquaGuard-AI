"""Automated Unit Tests for Multimodal Explainer Module."""

import pytest
import numpy as np
import pandas as pd

from src.explainability.multimodal_explainer import MultimodalExplainer


@pytest.fixture
def sample_multimodal_setup():
    """Setup feature names and synthetic attributions across 4 modalities."""
    feature_names = [
        "sar_event_vv_db", "sar_delta_vv_db",
        "elevation_m", "slope_deg",
        "rainfall_1day_mm", "rainfall_3day_mm",
        "landcover_class", "impervious_fraction",
    ]
    groups = {
        "SAR": ["sar_event_vv_db", "sar_delta_vv_db"],
        "DEM": ["elevation_m", "slope_deg"],
        "Rain": ["rainfall_1day_mm", "rainfall_3day_mm"],
        "LULC": ["landcover_class", "impervious_fraction"],
    }
    np.random.seed(42)
    N = 50
    # Make SAR features dominate
    attr = np.random.randn(N, len(feature_names))
    attr[:, :2] *= 4.0  # SAR inflated

    labels = np.random.choice([0, 1], size=N)
    return feature_names, groups, attr, labels


def test_multimodal_explainer_importance_shares(sample_multimodal_setup):
    """Shares across all modality groups must sum to 100%."""
    feature_names, groups, attr, labels = sample_multimodal_setup
    explainer = MultimodalExplainer(feature_names, groups)

    df_mod = explainer.compute_modality_importance(attr)
    assert len(df_mod) == 4
    assert "relative_share_pct" in df_mod.columns
    total_share = df_mod["relative_share_pct"].sum()
    assert abs(total_share - 100.0) < 1e-4

    # SAR should be top modality
    top_mod = df_mod.iloc[0]["modality"]
    assert top_mod == "SAR"


def test_multimodal_stratified_and_dominance(sample_multimodal_setup):
    """Stratified contributions and dominance array should return consistent shapes."""
    feature_names, groups, attr, labels = sample_multimodal_setup
    explainer = MultimodalExplainer(feature_names, groups)

    strat = explainer.compute_stratified_modality_contributions(attr, labels)
    assert "Dry_Land" in strat and "Inundated" in strat
    assert abs(strat["Dry_Land"]["relative_share_pct"].sum() - 100.0) < 1e-4

    dom = explainer.get_spatial_modality_dominance(attr)
    assert len(dom) == len(labels)
    assert set(dom).issubset(set(groups.keys()))
