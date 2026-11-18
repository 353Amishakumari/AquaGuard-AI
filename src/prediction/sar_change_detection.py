"""Dual-polarization SAR Backscatter Change Detection Engine for AquaGuard AI."""

from typing import Dict, Any, Tuple, Optional
import numpy as np

from src.utils.logger import setup_logger

logger = setup_logger("prediction.sar_change")


class SARChangeDetector:
    """
    Computes and categorizes multi-temporal SAR backscatter differences:
        Δσ⁰ = σ⁰_event - σ⁰_dry  (in dB)
    
    Physical Interpretation:
    - Significant negative change (Δσ⁰ < -3 dB): Standing water replaces rough ground or vegetation,
      causing specular reflection away from the radar antenna.
    - Positive change (Δσ⁰ > +2 dB): Increased soil moisture, wind-driven surface roughness on rivers,
      or double-bounce corner reflection in flooded vegetation.
    """

    def __init__(self, flood_change_threshold_db: float = -3.0, max_water_level_db: float = -14.0):
        self.flood_change_threshold = flood_change_threshold_db
        self.max_water_level_db = max_water_level_db

    def compute_difference(
        self,
        event_db: np.ndarray,
        dry_ref_db: np.ndarray,
    ) -> np.ndarray:
        """
        Compute pixel-wise backscatter difference map in dB:
            delta_sigma0 = event_db - dry_ref_db
        Strict check: Both inputs must have matching shapes and units (dB).
        """
        if event_db.shape != dry_ref_db.shape:
            raise ValueError(
                f"Shape mismatch: event raster {event_db.shape} vs dry reference {dry_ref_db.shape}"
            )
        delta_sigma0 = event_db - dry_ref_db
        return delta_sigma0.astype(np.float32)

    def classify_change_anomalies(
        self, delta_sigma0: np.ndarray
    ) -> Dict[str, Any]:
        """
        Segment the difference map into hydrological anomaly classes:
        - Definite Inundation: Δσ⁰ <= -3.0 dB
        - Moderate Moisture/Depression: -3.0 dB < Δσ⁰ <= -1.5 dB
        - Stable: -1.5 dB < Δσ⁰ < +1.5 dB
        - Positive Anomaly: Δσ⁰ >= +1.5 dB
        """
        classes = np.zeros(delta_sigma0.shape, dtype=np.uint8)

        mask_flood = delta_sigma0 <= self.flood_change_threshold
        mask_mod = (delta_sigma0 > self.flood_change_threshold) & (delta_sigma0 <= -1.5)
        mask_pos = delta_sigma0 >= 1.5

        classes[mask_mod] = 1
        classes[mask_flood] = 2  # High probability flood
        classes[mask_pos] = 3

        stats = {
            "total_pixels": delta_sigma0.size,
            "flooded_pixels": int(np.sum(mask_flood)),
            "flooded_area_percentage": float((np.sum(mask_flood) / delta_sigma0.size) * 100.0),
            "mean_delta_db": float(np.mean(delta_sigma0)),
            "min_delta_db": float(np.min(delta_sigma0)),
            "max_delta_db": float(np.max(delta_sigma0)),
        }
        return {"anomaly_raster": classes, "stats": stats, "delta_sigma0": delta_sigma0}

    def detect_inundation_mask(
        self,
        event_vv_db: np.ndarray,
        dry_vv_db: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Multi-criteria flood inundation detection:
        A pixel is flagged as flooded IF:
            (Δσ⁰_VV <= flood_change_threshold) AND (event_vv_db <= max_water_level_db)
        Returns: (binary_flood_mask, delta_sigma0_raster, statistics)
        """
        delta_sigma0 = self.compute_difference(event_vv_db, dry_vv_db)

        # Multi-criteria: significant drop AND low absolute backscatter
        inundation_mask = (
            (delta_sigma0 <= self.flood_change_threshold) & (event_vv_db <= self.max_water_level_db)
        ).astype(np.uint8)

        stats = {
            "inundated_pixel_count": int(np.sum(inundation_mask)),
            "inundation_percentage": float((np.sum(inundation_mask) / inundation_mask.size) * 100.0),
            "threshold_change_db": self.flood_change_threshold,
            "threshold_absolute_db": self.max_water_level_db,
        }
        logger.info(
            f"Change Detection: Inundated Pixels={stats['inundated_pixel_count']} "
            f"({stats['inundation_percentage']:.2f}%) [Δσ⁰ <= {self.flood_change_threshold} dB]"
        )
        return inundation_mask, delta_sigma0, stats
