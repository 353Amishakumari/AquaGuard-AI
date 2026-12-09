"""Automated Unit Tests for Uncertainty Visualizer."""

import pytest
import numpy as np
import pandas as pd
import rasterio
from pathlib import Path

from src.reports.uncertainty_visualizer import UncertaintyVisualizer


@pytest.fixture
def dummy_spatial_df():
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "longitude": np.random.uniform(85.73, 85.93, n),
        "latitude": np.random.uniform(20.18, 20.38, n),
        "observed_inundation_target": np.random.choice([0, 1], n),
    })
    return df


def test_visualizer_initialization():
    viz = UncertaintyVisualizer()
    for d in viz.out_dirs:
        assert d.exists(), f"Output directory {d} was not created."


def test_plot_reliability_diagram():
    viz = UncertaintyVisualizer()
    dummy_cal = {
        "bin_confidences": [0.1, 0.3, 0.5, 0.7, 0.9],
        "bin_accuracies": [0.12, 0.28, 0.52, 0.68, 0.88],
        "bin_counts": [20, 20, 20, 20, 20],
        "ece": 0.02,
        "brier_score": 0.05,
    }
    out_path = viz.plot_reliability_diagram(dummy_cal, model_name="TestModel")
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_export_spatial_uncertainty_maps(dummy_spatial_df):
    viz = UncertaintyVisualizer()
    n = len(dummy_spatial_df)
    uncertainty_dict = {
        "mean_prob": np.random.uniform(0, 1, n),
        "epistemic_uncertainty": np.random.uniform(0, 0.5, n),
        "aleatoric_uncertainty": np.random.uniform(0, 0.5, n),
    }
    conformal_sets = [[0] if p < 0.3 else ([1] if p > 0.7 else [0, 1]) for p in uncertainty_dict["mean_prob"]]

    paths = viz.export_spatial_uncertainty_maps(dummy_spatial_df, uncertainty_dict, conformal_sets)

    assert "figure" in paths and paths["figure"].exists()
    for fname in ["deep_ensemble_flood_prob.tif", "epistemic_uncertainty_mi.tif"]:
        assert fname in paths and paths[fname].exists()
        # Verify GeoTIFF metadata
        with rasterio.open(paths[fname]) as src:
            assert src.crs.to_epsg() == 4326
            assert src.shape == (400, 400)
