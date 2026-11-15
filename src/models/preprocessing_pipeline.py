"""Preprocessing and feature scaling pipeline for AquaGuard AI ML models."""

from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

from src.utils.logger import setup_logger

logger = setup_logger("models.preprocessing")

FEATURE_COLUMNS: List[str] = [
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "topographic_wetness_index",
    "landcover_class",
    "impervious_fraction",
    "runoff_coefficient",
    "distance_to_drainage_m",
]

TARGET_COLUMN: str = "susceptibility_class"
BLOCK_COLUMN: str = "spatial_block_id"
CLASS_NAMES: List[str] = ["Low", "Moderate", "High", "Very High"]


class FloodFeaturePipeline:
    """Handles feature extraction, scaling, and transformation strictly on training folds."""

    def __init__(self, feature_cols: List[str] = FEATURE_COLUMNS):
        self.feature_cols = feature_cols
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X: pd.DataFrame) -> "FloodFeaturePipeline":
        """Fit scaler on training data only to prevent data leakage."""
        X_subset = X[self.feature_cols].copy()
        self.scaler.fit(X_subset)
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before calling transform.")
        X_subset = X[self.feature_cols].copy()
        return self.scaler.transform(X_subset)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X).transform(X)

    def save(self, filepath: Path) -> Path:
        """Save fitted pipeline object."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        logger.info(f"Saved feature pipeline to {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> "FloodFeaturePipeline":
        """Load saved feature pipeline object."""
        if not filepath.exists():
            raise FileNotFoundError(f"Pipeline file not found: {filepath}")
        return joblib.load(filepath)
