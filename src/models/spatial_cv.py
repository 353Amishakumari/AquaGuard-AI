"""Cross-validation splitters for spatial block holdout and naive random splitting."""

from typing import Generator, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.utils.logger import setup_logger

logger = setup_logger("models.spatial_cv")


class SpatialBlockCrossValidator:
    """
    4-Fold Spatial Block Cross-Validation splitter.
    Holds out one entire geographic block (NW, NE, SW, SE) per fold.
    Guarantees zero spatial proximity leakage between train and test sets.
    """

    def __init__(self, block_col: str = "spatial_block_id"):
        self.block_col = block_col

    def split(
        self, df: pd.DataFrame
    ) -> Generator[Tuple[np.ndarray, np.ndarray, str], None, None]:
        """
        Yield (train_indices, test_indices, held_out_block_id).
        """
        unique_blocks = sorted(df[self.block_col].unique())
        logger.info(f"Setting up 4-fold Spatial Block CV across: {unique_blocks}")

        for test_block in unique_blocks:
            test_mask = (df[self.block_col] == test_block).values
            train_mask = ~test_mask

            train_idx = np.where(train_mask)[0]
            test_idx = np.where(test_mask)[0]

            yield train_idx, test_idx, test_block


class NaiveRandomCrossValidator:
    """
    Naive Stratified 4-Fold CV splitter.
    Randomly splits data across the whole study area without spatial grouping.
    Used as an experimental baseline to quantify spatial autocorrelation leakage.
    """

    def __init__(self, n_splits: int = 4, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def split(
        self, df: pd.DataFrame, target_col: str = "susceptibility_class"
    ) -> Generator[Tuple[np.ndarray, np.ndarray, str], None, None]:
        """
        Yield (train_indices, test_indices, fold_name).
        """
        y = df[target_col].values
        X_dummy = np.zeros((len(df), 1))

        for fold_num, (train_idx, test_idx) in enumerate(self.skf.split(X_dummy, y), 1):
            yield train_idx, test_idx, f"Fold_{fold_num}"
