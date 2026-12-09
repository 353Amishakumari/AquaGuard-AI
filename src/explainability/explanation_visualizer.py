"""Visualizer and Geospatial Cartographer for Explainable AI (XAI).

Generates publication-quality figures and georeferenced GeoTIFF attribution rasters.
Directories targeted:
- artifacts/explainability/
- research/experiments/phase8/plots/
- artifacts/maps/
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rasterio
from rasterio.transform import from_bounds

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("explainability.visualizer")


class ExplanationVisualizer:
    """Publication figure generator and GeoTIFF exporter for model explainability."""

    def __init__(
        self,
        output_dirs: Optional[List[Path]] = None,
        maps_dir: Optional[Path] = None,
    ):
        root = get_project_root()
        self.output_dirs = output_dirs or [
            root / "artifacts" / "explainability",
            root / "research" / "experiments" / "phase8" / "plots",
        ]
        self.maps_dir = maps_dir or (root / "artifacts" / "maps")

        for d in self.output_dirs:
            d.mkdir(parents=True, exist_ok=True)
        self.maps_dir.mkdir(parents=True, exist_ok=True)

    def _save_fig(self, fig: plt.Figure, filename: str) -> None:
        """Save matplotlib figure to all target publication directories."""
        for out_dir in self.output_dirs:
            p = out_dir / filename
            fig.savefig(p, dpi=300, bbox_inches="tight")
            logger.info(f"Saved figure to: {p}")
        plt.close(fig)

    def plot_shap_global_importance(
        self,
        df_importance: pd.DataFrame,
        top_n: int = 15,
        filename: str = "shap_global_feature_importance.png",
    ) -> None:
        """Horizontal bar plot of top-N features by mean absolute SHAP value."""
        df_top = df_importance.head(top_n).iloc[::-1]

        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(
            df_top["feature"],
            df_top["mean_abs_shap"],
            color="#1f77b4",
            edgecolor="#0d3d63",
            alpha=0.85,
        )
        ax.set_xlabel("Mean Absolute SHAP Value (Impact on Model Output Magnitude)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Multimodal Feature", fontsize=11, fontweight="bold")
        ax.set_title(
            f"Global Feature Importance — SHAP (Top {top_n} Features)\nAquaGuard AI Multimodal Flood Risk Model",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.5, axis="x")

        # Value annotations
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9)

        self._save_fig(fig, filename)

    def plot_multimodal_modality_shares(
        self,
        df_modalities: pd.DataFrame,
        filename: str = "multimodal_modality_contributions.png",
    ) -> None:
        """Donut and bar chart showing relative modality contributions."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

        # 1. Donut Chart
        wedges, texts, autotexts = ax1.pie(
            df_modalities["relative_share_pct"],
            labels=df_modalities["modality"],
            autopct="%1.1f%%",
            startangle=140,
            colors=colors[:len(df_modalities)],
            wedgeprops=dict(width=0.4, edgecolor="w", linewidth=2),
        )
        for at in autotexts:
            at.set_fontsize(10)
            at.set_fontweight("bold")
        ax1.set_title("Modality Attribution Share (%)", fontsize=12, fontweight="bold")

        # 2. Bar Chart of Mean Absolute Attribution
        bars = ax2.bar(
            df_modalities["modality"],
            df_modalities["mean_abs_attribution"],
            color=colors[:len(df_modalities)],
            edgecolor="black",
            alpha=0.85,
        )
        ax2.set_ylabel("Mean Absolute Attribution", fontsize=11, fontweight="bold")
        ax2.set_title("Modality Impact Magnitude", fontsize=12, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5, axis="y")
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.4f}", ha="center", fontsize=9)

        fig.suptitle("Multimodal Modality Group Attribution — AquaGuard AI", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        self._save_fig(fig, filename)

    def plot_captum_vs_shap_comparison(
        self,
        df_comparison: pd.DataFrame,
        filename: str = "captum_vs_shap_feature_comparison.png",
    ) -> None:
        """Side-by-side comparison of SHAP TreeExplainer vs Captum Integrated Gradients."""
        fig, ax = plt.subplots(figsize=(12, 8))

        top_df = df_comparison.head(12).iloc[::-1]
        y = np.arange(len(top_df))
        height = 0.35

        ax.barh(y - height / 2, top_df["shap_importance"], height, label="SHAP (TreeExplainer)", color="#1f77b4", alpha=0.85)
        ax.barh(y + height / 2, top_df["captum_ig_importance"], height, label="Captum (Integrated Gradients)", color="#ff7f0e", alpha=0.85)

        ax.set_yticks(y)
        ax.set_yticklabels(top_df["feature"], fontsize=10)
        ax.set_xlabel("Normalized Attribution Importance", fontsize=11, fontweight="bold")
        ax.set_title("Cross-Method Explainability: SHAP vs Captum Integrated Gradients", fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5, axis="x")

        self._save_fig(fig, filename)

    def plot_faithfulness_ablation_curve(
        self,
        faithfulness_results: Dict[str, Any],
        filename: str = "explanation_faithfulness_ablation.png",
    ) -> None:
        """Plot of model prediction degradation vs number of ablated features."""
        steps = faithfulness_results["ablation_steps_k"]
        shifts = faithfulness_results["mean_prediction_shifts"]
        rho = faithfulness_results["spearman_faithfulness_rho"]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(steps, shifts, marker="o", linewidth=2.5, color="#d62728", label=f"Ablation Drop (Spearman rho = {rho:.3f})")
        ax.set_xlabel("Number of Top Attributed Features Ablated (k)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean Absolute Prediction Shift |Delta P|", fontsize=11, fontweight="bold")
        ax.set_title("Explanation Faithfulness Test: Top-K Feature Ablation Monotonicity", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=10)

        self._save_fig(fig, filename)

    def export_spatial_modality_geotiff(
        self,
        df_spatial: pd.DataFrame,
        dominant_modalities: np.ndarray,
        filename: str = "top_explaining_modality.tif",
        grid_dim: int = 400,
    ) -> Path:
        """
        Export a 400x400 GeoTIFF raster where pixel values correspond to dominant modality:
            1: SAR_Radar
            2: DEM_Topography
            3: Hydrometeorology
            4: Landcover_Surface
        """
        modality_code_map = {
            "SAR_Radar": 1,
            "DEM_Topography": 2,
            "Hydrometeorology": 3,
            "Landcover_Surface": 4,
        }

        west, east = 85.73, 85.93
        south, north = 20.18, 20.38
        transform = from_bounds(west, south, east, north, grid_dim, grid_dim)

        grid = np.full((grid_dim, grid_dim), -1.0, dtype=np.float32)

        lats = df_spatial["latitude"].values
        lons = df_spatial["longitude"].values

        x_coords = np.clip(np.floor((lons - west) / (east - west) * grid_dim).astype(int), 0, grid_dim - 1)
        y_coords = np.clip(np.floor((north - lats) / (north - south) * grid_dim).astype(int), 0, grid_dim - 1)

        for x, y, mod_name in zip(x_coords, y_coords, dominant_modalities):
            code = modality_code_map.get(mod_name, 0)
            grid[y, x] = float(code)

        out_path = self.maps_dir / filename
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=grid_dim,
            width=grid_dim,
            count=1,
            dtype=rasterio.float32,
            crs="EPSG:4326",
            transform=transform,
            nodata=-1.0,
        ) as dst:
            dst.write(grid, 1)

        logger.info(f"Exported dominant modality GeoTIFF to: {out_path}")
        return out_path
