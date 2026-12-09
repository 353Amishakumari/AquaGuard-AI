"""Multimodal Feature Attribution and Modality Group Contribution Analysis.

Aggregates feature-level attributions into domain-specific modalities:
1. SAR Radar (5 features)
2. DEM Topography & Hydrology (6 features)
3. Hydrometeorology & Rainfall (3 features)
4. Land Use & Surface Cover (5 features)
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger("explainability.multimodal")

DEFAULT_MODALITY_GROUPS = {
    "SAR_Radar": [
        "sar_event_vv_db",
        "sar_event_vh_db",
        "sar_delta_vv_db",
        "sar_pol_ratio_event_db",
        "flag_permanent_water",
    ],
    "DEM_Topography": [
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "topographic_wetness_index",
        "curvature",
        "distance_to_drainage_m",
    ],
    "Hydrometeorology": [
        "rainfall_1day_mm",
        "rainfall_3day_mm",
        "antecedent_precipitation_index_7d",
    ],
    "Landcover_Surface": [
        "landcover_class",
        "impervious_fraction",
        "runoff_coefficient",
        "flag_urban_canyon",
        "flag_steep_slope",
    ],
}


class MultimodalExplainer:
    """Computes group-level multimodal contributions from feature attributions."""

    def __init__(
        self,
        feature_names: List[str],
        modality_groups: Optional[Dict[str, List[str]]] = None,
    ):
        self.feature_names = list(feature_names)
        self.modality_groups = modality_groups or DEFAULT_MODALITY_GROUPS

        # Map each feature to its index in feature_names
        self.feature_idx_map = {feat: idx for idx, feat in enumerate(self.feature_names)}

        # Validate that grouped features exist in feature_names
        self.group_indices: Dict[str, List[int]] = {}
        for group_name, feats in self.modality_groups.items():
            valid_indices = [self.feature_idx_map[f] for f in feats if f in self.feature_idx_map]
            self.group_indices[group_name] = valid_indices

    def compute_modality_importance(self, attributions: np.ndarray) -> pd.DataFrame:
        """
        Compute global modality group importance share.

        Args:
            attributions: Array of shape [N, M] (e.g. SHAP or Integrated Gradients values).

        Returns:
            DataFrame with columns ['modality', 'mean_abs_attribution', 'relative_share_pct', 'feature_count'].
        """
        abs_attr = np.abs(attributions)
        total_mass = np.sum(abs_attr) + 1e-12

        records = []
        for group_name, indices in self.group_indices.items():
            if not indices:
                continue
            group_abs = np.sum(abs_attr[:, indices], axis=1)  # shape [N]
            mean_group_abs = float(np.mean(group_abs))
            share_pct = float((np.sum(abs_attr[:, indices]) / total_mass) * 100.0)

            records.append({
                "modality": group_name,
                "mean_abs_attribution": mean_group_abs,
                "relative_share_pct": share_pct,
                "feature_count": len(indices),
            })

        df_mod = pd.DataFrame(records).sort_values(by="relative_share_pct", ascending=False).reset_index(drop=True)
        return df_mod

    def compute_stratified_modality_contributions(
        self,
        attributions: np.ndarray,
        labels: np.ndarray,
        strata_names: Optional[Dict[int, str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Compute modality group shares stratified by class label (e.g. Dry Land vs Inundated).
        """
        strata_names = strata_names or {0: "Dry_Land", 1: "Inundated"}
        stratified_res = {}

        for label_val, name in strata_names.items():
            mask = (labels == label_val)
            if np.sum(mask) == 0:
                continue
            subset_attr = attributions[mask]
            df_mod = self.compute_modality_importance(subset_attr)
            stratified_res[name] = df_mod

        return stratified_res

    def get_spatial_modality_dominance(self, attributions: np.ndarray) -> np.ndarray:
        """
        For each sample, find which modality group has the highest absolute attribution.
        Returns array of modality group names [N].
        """
        group_names = list(self.group_indices.keys())
        N = attributions.shape[0]
        group_masses = np.zeros((N, len(group_names)))

        for g_idx, g_name in enumerate(group_names):
            indices = self.group_indices[g_name]
            if indices:
                group_masses[:, g_idx] = np.sum(np.abs(attributions[:, indices]), axis=1)

        dominant_indices = np.argmax(group_masses, axis=1)
        return np.array([group_names[i] for i in dominant_indices])
