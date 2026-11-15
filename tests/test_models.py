"""Test suite for Phase 4 machine learning models, spatial CV, and metrics."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.preprocessing_pipeline import (
    FloodFeaturePipeline,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.models.spatial_cv import SpatialBlockCrossValidator, NaiveRandomCrossValidator
from src.models.classifiers import get_model_instances
from src.models.metrics import compute_multiclass_metrics


@pytest.fixture
def sample_multimodal_df():
    """Create a minimal synthetic DataFrame with exact feature columns for testing."""
    np.random.seed(42)
    n = 200
    blocks = ["NW_BLOCK", "NE_BLOCK", "SW_BLOCK", "SE_BLOCK"]
    df = pd.DataFrame({
        "sample_id": [f"S_{i}" for i in range(n)],
        "elevation_m": np.random.uniform(15, 80, n),
        "slope_deg": np.random.uniform(0.1, 2.5, n),
        "aspect_deg": np.random.uniform(0, 360, n),
        "topographic_wetness_index": np.random.uniform(4, 18, n),
        "landcover_class": np.random.choice([10, 30, 40, 50, 80], n),
        "impervious_fraction": np.random.uniform(0, 1, n),
        "runoff_coefficient": np.random.uniform(0.15, 0.85, n),
        "distance_to_drainage_m": np.random.uniform(10, 3000, n),
        "spatial_block_id": np.random.choice(blocks, n),
        "susceptibility_class": np.random.choice([0, 1, 2, 3], n),
    })
    return df


def test_feature_pipeline(sample_multimodal_df):
    pipe = FloodFeaturePipeline(FEATURE_COLUMNS)
    assert not pipe.is_fitted

    X_trans = pipe.fit_transform(sample_multimodal_df)
    assert pipe.is_fitted
    assert X_trans.shape == (len(sample_multimodal_df), len(FEATURE_COLUMNS))
    # Mean of scaled features should be close to 0, std close to 1
    np.testing.assert_allclose(X_trans.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(X_trans.std(axis=0), 1.0, atol=1e-6)


def test_spatial_cross_validator(sample_multimodal_df):
    cv = SpatialBlockCrossValidator()
    splits = list(cv.split(sample_multimodal_df))
    assert len(splits) == 4

    blocks_seen = set()
    for train_idx, test_idx, test_block in splits:
        blocks_seen.add(test_block)
        # Verify zero leakage (no intersection between train and test indices)
        assert len(set(train_idx).intersection(set(test_idx))) == 0
        assert len(train_idx) + len(test_idx) == len(sample_multimodal_df)
        # Verify that all test samples belong to the test_block
        test_blocks = sample_multimodal_df.iloc[test_idx]["spatial_block_id"].unique()
        assert list(test_blocks) == [test_block]

    assert blocks_seen == {"NW_BLOCK", "NE_BLOCK", "SW_BLOCK", "SE_BLOCK"}


def test_naive_random_cross_validator(sample_multimodal_df):
    cv = NaiveRandomCrossValidator(n_splits=4, random_state=42)
    splits = list(cv.split(sample_multimodal_df, target_col="susceptibility_class"))
    assert len(splits) == 4

    for train_idx, test_idx, fold_name in splits:
        assert len(set(train_idx).intersection(set(test_idx))) == 0
        assert len(train_idx) + len(test_idx) == len(sample_multimodal_df)


def test_model_instances_creation():
    models = get_model_instances(random_state=42)
    expected_models = {
        "Logistic_Regression",
        "Random_Forest",
        "XGBoost",
        "LightGBM",
        "Ensemble_SoftVoting",
    }
    assert set(models.keys()) == expected_models
    for name, clf in models.items():
        assert hasattr(clf, "fit")
        assert hasattr(clf, "predict")


def test_multiclass_metrics_computation():
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3, 0, 1, 1, 3])  # 7/8 correct
    y_prob = np.eye(4)[y_pred]  # one-hot probabilities

    m = compute_multiclass_metrics(y_true, y_pred, y_prob, n_classes=4)
    assert m["accuracy"] == 7.0 / 8.0
    assert 0.0 <= m["f1_macro"] <= 1.0
    assert 0.0 <= m["f1_weighted"] <= 1.0
    assert len(m["confusion_matrix"]) == 4


def test_quick_model_training_and_inference(sample_multimodal_df):
    pipe = FloodFeaturePipeline(FEATURE_COLUMNS)
    X = pipe.fit_transform(sample_multimodal_df)
    y = sample_multimodal_df[TARGET_COLUMN].values

    models = get_model_instances(random_state=42)
    # Test Logistic Regression and Random Forest
    for m_name in ["Logistic_Regression", "Random_Forest"]:
        clf = models[m_name]
        clf.fit(X, y)
        preds = clf.predict(X)
        probs = clf.predict_proba(X)

        assert preds.shape == (len(sample_multimodal_df),)
        assert probs.shape == (len(sample_multimodal_df), 4)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
