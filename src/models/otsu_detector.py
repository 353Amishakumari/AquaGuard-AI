"""Otsu Adaptive Bimodal Thresholding for SAR Open-Water Inundation Detection."""

from typing import Dict, Any, Tuple, Optional
import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("models.otsu_detector")


class OtsuSARDetector:
    """
    Detects open flood water using Otsu bimodal histogram thresholding on SAR backscatter.
    
    Remote Sensing Limitations:
    - Urban radar shadows (behind multi-story buildings) have low backscatter and mimic water.
    - Smooth surfaces (airport runways, wide asphalt roads) act as specular reflectors.
    - Strong wind on open water creates capillary waves, increasing backscatter and causing false negatives.
    """

    def __init__(
        self,
        polarization: str = "VV",
        min_allowed_db: float = -26.0,
        max_allowed_db: float = -12.0,
    ):
        self.polarization = polarization.upper()
        self.min_allowed_db = min_allowed_db
        self.max_allowed_db = max_allowed_db

    def compute_otsu_threshold(self, img_db: np.ndarray, num_bins: int = 256) -> float:
        """
        Compute optimal threshold T that maximizes inter-class variance between water and non-water modes.
        """
        flat = img_db.flatten()
        # Filter finite values
        valid_vals = flat[np.isfinite(flat)]
        if len(valid_vals) == 0:
            raise ValueError("SAR image contains no finite values for thresholding.")

        counts, bin_edges = np.histogram(valid_vals, bins=num_bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

        total_weight = len(valid_vals)
        sum_total = np.sum(counts * bin_centers)

        weight_background = 0.0
        sum_background = 0.0
        max_inter_class_variance = -1.0
        best_threshold = bin_centers[0]

        for i in range(num_bins):
            weight_background += counts[i]
            if weight_background == 0:
                continue

            weight_foreground = total_weight - weight_background
            if weight_foreground == 0:
                break

            sum_background += counts[i] * bin_centers[i]

            mean_background = sum_background / weight_background
            mean_foreground = (sum_total - sum_background) / weight_foreground

            # Between-class variance
            var_between = (
                weight_background
                * weight_foreground
                * ((mean_background - mean_foreground) ** 2)
            )

            if var_between > max_inter_class_variance:
                max_inter_class_variance = var_between
                best_threshold = bin_centers[i]

        # Clamp threshold to physically plausible C-band SAR water bounds
        clamped_threshold = float(np.clip(best_threshold, self.min_allowed_db, self.max_allowed_db))
        return clamped_threshold

    def detect_water_mask(
        self, img_db: np.ndarray, custom_threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, float]:
        """
        Generate binary water mask: 1 = Inundated / Water-like, 0 = Dry / Non-water.
        Returns: (binary_mask, computed_threshold_db)
        """
        threshold = (
            custom_threshold
            if custom_threshold is not None
            else self.compute_otsu_threshold(img_db)
        )

        water_mask = (img_db <= threshold).astype(np.uint8)
        water_pixel_count = int(np.sum(water_mask))
        total_pixels = img_db.size
        water_fraction = (water_pixel_count / total_pixels) * 100.0

        logger.info(
            f"Otsu [{self.polarization}] Threshold: {threshold:.2f} dB | "
            f"Detected Water Pixels: {water_pixel_count}/{total_pixels} ({water_fraction:.2f}%)"
        )
        return water_mask, threshold
