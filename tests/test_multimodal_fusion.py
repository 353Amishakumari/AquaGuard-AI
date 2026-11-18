"""Automated unit tests for Phase 6: Multimodal Feature Fusion.

Tests cover:
  - Dataset schema validation
  - Feature column availability
  - Target label provenance (binary, balanced check)
  - Spatial block coverage
  - Multimodal alignment module imports
  - Early fusion spatial CV (small synthetic data)
  - Late fusion spatial CV (small synthetic data)
  - Ablation baseline configuration correctness
  - Visualizer instantiation
  - GeoTIFF risk export (shape/CRS validation)
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def fusion_df():
    """Load the actual fusion dataset once for all tests."""
    p = Path("data/processed/bhubaneswar_multimodal_fusion_dataset.csv")
    assert p.exists(), f"Fusion dataset not found: {p}"
    return pd.read_csv(p)


@pytest.fixture(scope="module")
def synthetic_df():
    """Minimal 400-row synthetic dataframe matching fusion dataset schema."""
    np.random.seed(42)
    n = 400
    blocks = ["NW_BLOCK", "NE_BLOCK", "SW_BLOCK", "SE_BLOCK"]
    df = pd.DataFrame({
        "sample_id":                       [f"T{i:04d}" for i in range(n)],
        "longitude":                        np.random.uniform(85.73, 85.93, n),
        "latitude":                         np.random.uniform(20.18, 20.38, n),
        "event_date":                       "2019-05-04",
        "elevation_m":                      np.random.uniform(12, 82, n),
        "slope_deg":                        np.random.uniform(0, 1.3, n),
        "aspect_deg":                       np.random.uniform(0, 360, n),
        "topographic_wetness_index":        np.random.uniform(8.4, 12.8, n),
        "curvature":                        np.random.uniform(-1.2, 1.8, n),
        "landcover_class":                  np.random.choice([10, 20, 40, 50, 80], n),
        "impervious_fraction":              np.random.uniform(0, 1, n),
        "runoff_coefficient":               np.random.uniform(0.1, 1.0, n),
        "sar_event_vv_db":                  np.random.uniform(-22, -4, n),
        "sar_event_vh_db":                  np.random.uniform(-29, -11, n),
        "sar_dry_vv_db":                    np.random.uniform(-22, -4, n),
        "sar_delta_vv_db":                  np.random.uniform(-16, 4, n),
        "sar_pol_ratio_event_db":           np.random.uniform(-9, 1, n),
        "flag_permanent_water":             np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "flag_urban_canyon":                np.zeros(n),
        "flag_steep_slope":                 np.zeros(n),
        "rainfall_1day_mm":                 np.full(n, 142.0),
        "rainfall_3day_mm":                 np.full(n, 360.4),
        "antecedent_precipitation_index_7d": np.full(n, 278.49),
        "distance_to_drainage_m":           np.random.uniform(50, 2000, n),
        "spatial_block_id":                 np.repeat(blocks, n // 4),
        "observed_inundation_target":       np.random.choice([0, 1], n, p=[0.67, 0.33]),
    })
    return df


# ── Schema & Data Quality Tests ───────────────────────────────────────────────

def test_fusion_dataset_exists_and_shape(fusion_df):
    """Fusion dataset must exist with >=12000 rows and 26 columns."""
    assert len(fusion_df) >= 12000, f"Expected >=12000 rows, got {len(fusion_df)}"
    assert len(fusion_df.columns) == 26, f"Expected 26 columns, got {len(fusion_df.columns)}"


def test_fusion_dataset_no_nulls(fusion_df):
    """Zero null values in any column."""
    nulls = fusion_df.isnull().sum().sum()
    assert nulls == 0, f"Found {nulls} null values in fusion dataset"


def test_target_label_binary(fusion_df):
    """Target label must be binary (0 or 1 only)."""
    unique_vals = set(fusion_df["observed_inundation_target"].unique())
    assert unique_vals == {0, 1}, f"Non-binary target values found: {unique_vals}"


def test_target_label_has_positives(fusion_df):
    """Must have at least some flood-positive samples (not all dry)."""
    n_positive = int((fusion_df["observed_inundation_target"] == 1).sum())
    assert n_positive > 500, f"Too few flood pixels: {n_positive}"


def test_spatial_blocks_coverage(fusion_df):
    """All 4 spatial blocks must be present and non-empty."""
    expected = {"NW_BLOCK", "NE_BLOCK", "SW_BLOCK", "SE_BLOCK"}
    actual   = set(fusion_df["spatial_block_id"].unique())
    assert expected == actual, f"Block mismatch: expected {expected}, got {actual}"
    for b in expected:
        count = int((fusion_df["spatial_block_id"] == b).sum())
        assert count > 100, f"Block {b} has too few samples: {count}"


def test_required_feature_columns_present(fusion_df):
    """All SAR, DEM, Rainfall, LULC feature columns must be present."""
    from src.models.multimodal_baselines import (
        SAR_FEATURES, DEM_FEATURES, RAINFALL_FEATURES, LULC_FEATURES
    )
    all_expected = SAR_FEATURES + DEM_FEATURES + RAINFALL_FEATURES + LULC_FEATURES
    missing = [c for c in all_expected if c not in fusion_df.columns]
    assert len(missing) == 0, f"Missing feature columns: {missing}"


def test_sar_feature_ranges(fusion_df):
    """SAR backscatter values must be within physically plausible C-band dB ranges."""
    assert fusion_df["sar_event_vv_db"].min() >= -30, "VV dB too low (< -30 dB)"
    assert fusion_df["sar_event_vv_db"].max() <= 0,   "VV dB too high (> 0 dB)"
    assert fusion_df["sar_delta_vv_db"].min() >= -20, "Delta VV too low"
    assert fusion_df["sar_delta_vv_db"].max() <= 10,  "Delta VV too high"


def test_rainfall_event_values(fusion_df):
    """Rainfall values must match Cyclone Fani 2019-05-04 observations."""
    assert (fusion_df["rainfall_1day_mm"] == 142.0).all(), "1-day rainfall mismatch"
    assert (fusion_df["rainfall_3day_mm"] == 360.4).all(), "3-day rainfall mismatch"


# ── Ablation Configuration Tests ──────────────────────────────────────────────

def test_experiment_configs_defined():
    """All 5 ablation experiments must be defined in EXPERIMENT_CONFIGS."""
    from src.models.multimodal_baselines import EXPERIMENT_CONFIGS
    expected = {"SAR_only", "DEM_Rainfall", "SAR_DEM", "SAR_DEM_Rainfall", "Full_Multimodal"}
    assert expected == set(EXPERIMENT_CONFIGS.keys()), \
        f"Missing configs: {expected - set(EXPERIMENT_CONFIGS.keys())}"


def test_full_multimodal_has_all_features():
    """Full_Multimodal experiment must include SAR, DEM, Rainfall, and LULC features."""
    from src.models.multimodal_baselines import (
        EXPERIMENT_CONFIGS, SAR_FEATURES, DEM_FEATURES, RAINFALL_FEATURES, LULC_FEATURES
    )
    full_feats = set(EXPERIMENT_CONFIGS["Full_Multimodal"])
    for feat in SAR_FEATURES + DEM_FEATURES + RAINFALL_FEATURES + LULC_FEATURES:
        assert feat in full_feats, f"Missing feature in Full_Multimodal: {feat}"


# ── Dataset Validation Gate Test ──────────────────────────────────────────────

def test_validate_dataset_passes(fusion_df):
    """validate_dataset() must return True on the real fusion dataset."""
    from src.models.multimodal_baselines import validate_dataset
    assert validate_dataset(fusion_df), "Dataset validation gate failed on real fusion dataset"


def test_validate_dataset_rejects_missing_target():
    """validate_dataset() must return False when target column is absent."""
    from src.models.multimodal_baselines import validate_dataset
    bad_df = pd.DataFrame({"x": [1, 2], "spatial_block_id": ["A", "B"]})
    assert not validate_dataset(bad_df)


# ── Lightweight Fusion Model Tests (Synthetic Data) ───────────────────────────

def test_early_fusion_runs_on_synthetic(synthetic_df):
    """EarlyFusionPipeline must run and return all expected metric keys."""
    from src.models.early_fusion import EarlyFusionPipeline, EarlyFusionPipeline
    ef = EarlyFusionPipeline(model_type="xgboost", random_seed=42)
    result = ef.evaluate_spatial_cv(synthetic_df)

    for key in ["overall_accuracy", "overall_precision", "overall_recall",
                "overall_f1_macro", "overall_roc_auc", "overall_pr_auc", "brier_score"]:
        assert key in result, f"Missing key: {key}"
        assert 0.0 <= result[key] <= 1.0, f"{key}={result[key]} out of [0,1]"
    assert len(result["fold_breakdown"]) == 4


def test_late_fusion_soft_voting_runs(synthetic_df):
    """LateFusionEnsemble with soft_voting must return valid metrics."""
    from src.models.late_fusion import LateFusionEnsemble
    lf = LateFusionEnsemble(fusion_strategy="soft_voting", random_seed=42)
    result = lf.evaluate_spatial_cv(synthetic_df)
    for key in ["overall_accuracy", "overall_roc_auc", "overall_pr_auc"]:
        assert key in result, f"Missing key: {key}"
        assert 0.0 <= result[key] <= 1.0, f"{key}={result[key]} out of [0,1]"


def test_late_fusion_stacking_runs(synthetic_df):
    """LateFusionEnsemble with stacking must return valid metrics."""
    from src.models.late_fusion import LateFusionEnsemble
    lf = LateFusionEnsemble(fusion_strategy="stacking", random_seed=42)
    result = lf.evaluate_spatial_cv(synthetic_df)
    assert "overall_roc_auc" in result
    assert result["overall_roc_auc"] >= 0.0


# ── Visualizer Tests ──────────────────────────────────────────────────────────

def test_visualizer_instantiates():
    """MultimodalVisualizer must instantiate and create output directories."""
    from src.reports.multimodal_visualizer import MultimodalVisualizer
    viz = MultimodalVisualizer()
    assert viz.plots_dir.exists()
    assert viz.maps_dir.exists()


def test_architecture_diagram_generates():
    """Architecture diagram must generate a PNG file of non-zero size."""
    from src.reports.multimodal_visualizer import MultimodalVisualizer
    viz = MultimodalVisualizer()
    out = viz.plot_architecture_diagram()
    assert out.exists(), "Architecture diagram file not found"
    assert out.stat().st_size > 10000, f"Architecture diagram too small: {out.stat().st_size} bytes"


def test_geotiff_risk_export(synthetic_df):
    """GeoTIFF risk map must be a valid raster with correct CRS and shape."""
    import rasterio
    from src.reports.multimodal_visualizer import MultimodalVisualizer
    viz = MultimodalVisualizer()
    n = len(synthetic_df)
    probs = np.random.uniform(0, 1, n)
    out = viz.export_risk_geotiff(synthetic_df, probs, experiment_name="test_synth")

    assert out is not None and out.exists(), "GeoTIFF not created"
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 4326, f"Wrong CRS: {src.crs}"
        assert src.width  == 400, f"Wrong width: {src.width}"
        assert src.height == 400, f"Wrong height: {src.height}"
        arr = src.read(1)
        valid_pixels = arr[arr >= 0]
        assert len(valid_pixels) > 0, "No valid pixels in GeoTIFF"
        assert valid_pixels.max() <= 1.0, "Probability > 1.0 found in GeoTIFF"
