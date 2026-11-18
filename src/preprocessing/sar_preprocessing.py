"""SAR Radiometric Calibration, dB Conversion, and Speckle Filtering for AquaGuard AI."""

from typing import Tuple, Optional
import numpy as np
from scipy.ndimage import uniform_filter, median_filter

from src.utils.logger import setup_logger

logger = setup_logger("preprocessing.sar")


class SARPreprocessor:
    """Preprocesses C-Band Sentinel-1 SAR imagery with radiometric calibration & filtering."""

    @staticmethod
    def linear_to_db(linear_array: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        """
        Convert linear radar backscatter cross-section to decibels (dB):
            sigma0_dB = 10 * log10(sigma0_linear + eps)
        """
        linear_safe = np.maximum(linear_array, eps)
        return (10.0 * np.log10(linear_safe)).astype(np.float32)

    @staticmethod
    def db_to_linear(db_array: np.ndarray) -> np.ndarray:
        """
        Convert decibel backscatter back to linear power scale:
            sigma0_linear = 10^(sigma0_dB / 10)
        """
        return np.power(10.0, db_array / 10.0).astype(np.float32)

    @staticmethod
    def apply_lee_filter(img: np.ndarray, window_size: int = 5, damping_factor: float = 1.0) -> np.ndarray:
        """
        Enhanced Lee speckle filter for multiplicative SAR noise reduction.
        Maintains structural edges and sharp flood boundaries while smoothing uniform water bodies.
        """
        img_mean = uniform_filter(img, size=window_size)
        img_sqr_mean = uniform_filter(img ** 2, size=window_size)
        img_variance = np.maximum(img_sqr_mean - img_mean ** 2, 0.0)

        overall_variance = np.var(img)
        # Weighting factor K
        weight = img_variance / (img_variance + overall_variance / damping_factor + 1e-7)
        weight = np.clip(weight, 0.0, 1.0)

        filtered = img_mean + weight * (img - img_mean)
        return filtered.astype(np.float32)

    @staticmethod
    def apply_median_filter(img: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Apply spatial median filter for speckle reduction."""
        return median_filter(img, size=window_size).astype(np.float32)

    @staticmethod
    def compute_dual_pol_ratio(
        vv: np.ndarray, vh: np.ndarray, units: str = "dB"
    ) -> np.ndarray:
        """
        Compute dual-polarization cross-ratio (VH / VV).
        - If units == 'dB': R_dB = VH_dB - VV_dB  (subtraction in logarithmic space)
        - If units == 'linear': R = VH / VV
        Strict check: Never mix linear and dB inputs!
        """
        if units.lower() == "db":
            # In dB scale, ratio is subtraction: log(a/b) = log(a) - log(b)
            return (vh - vv).astype(np.float32)
        elif units.lower() == "linear":
            return (vh / (vv + 1e-7)).astype(np.float32)
        else:
            raise ValueError(f"Unknown units '{units}'. Must be 'dB' or 'linear'.")

    @staticmethod
    def normalize_for_deep_learning(
        img_db: np.ndarray, min_db: float = -30.0, max_db: float = 0.0
    ) -> np.ndarray:
        """
        Min-Max scale SAR backscatter in dB to [0.0, 1.0] for PyTorch neural network input.
        Typical urban SAR backscatter ranges from -30 dB (smooth water) to 0 dB (dense buildings).
        """
        clipped = np.clip(img_db, min_db, max_db)
        normalized = (clipped - min_db) / (max_db - min_db)
        return normalized.astype(np.float32)
