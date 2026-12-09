"""Uncertainty Visualizer for Multimodal Flood Assessment.

Generates 10 publication-quality visualizations and georeferenced GeoTIFF uncertainty layers:
1. Ensemble mean prediction map (PNG & GeoTIFF)
2. Epistemic uncertainty map (Mutual Information, PNG & GeoTIFF)
3. Aleatoric uncertainty map (Data/boundary entropy, PNG & GeoTIFF)
4. Total uncertainty map (Shannon entropy, PNG & GeoTIFF)
5. Conformal prediction set spatial distribution
6. Reliability diagram (Calibration curve vs perfect diagonal)
7. Cross-model calibration comparison (ECE / Brier / NLL bar chart)
8. Conformal coverage vs nominal coverage curve
9. Average prediction set size efficiency chart
10. Predictive confidence distribution histogram
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rasterio
from rasterio.transform import from_bounds

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("reports.uncertainty_visualizer")


class UncertaintyVisualizer:
    """Renders comprehensive uncertainty quantification figures and GeoTIFFs."""

    def __init__(self):
        self.root = get_project_root()
        self.out_dirs = [
            self.root / "artifacts" / "uncertainty",
            self.root / "artifacts" / "explainability" / "uncertainty",
            self.root / "research" / "experiments" / "phase7" / "plots",
        ]
        for d in self.out_dirs:
            d.mkdir(parents=True, exist_ok=True)

        self.maps_dir = self.root / "artifacts" / "maps"
        self.maps_dir.mkdir(parents=True, exist_ok=True)

    def _save_multilocation(self, fig: plt.Figure, filename: str) -> Path:
        """Save plot to artifacts/uncertainty, artifacts/explainability, and research plots."""
        primary_path = self.out_dirs[0] / filename
        fig.savefig(primary_path, dpi=150, bbox_inches="tight")
        for extra_dir in self.out_dirs[1:]:
            fig.savefig(extra_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved figure to all 3 directories: {filename}")
        return primary_path

    # ── 1. Reliability Diagram ────────────────────────────────────────────────
    def plot_reliability_diagram(self, cal_dict: Dict[str, Any], model_name: str = "DeepEnsemble") -> Path:
        fig, ax = plt.subplots(figsize=(7, 6))

        conf = cal_dict["bin_confidences"]
        acc = cal_dict["bin_accuracies"]
        counts = cal_dict["bin_counts"]

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (y = x)")

        # Empirical calibration curve
        ax.plot(conf, acc, "s-", color="#1f77b4", linewidth=2, markersize=7, label=f"{model_name} (ECE={cal_dict['ece']:.4f})")

        # Bar chart of deviations
        for c, a, cnt in zip(conf, acc, counts):
            if cnt > 0:
                ax.fill_between([c - 0.03, c + 0.03], [c, c], [a, a], color="red", alpha=0.25)

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Mean Predicted Confidence", fontsize=10)
        ax.set_ylabel("Empirical Accuracy (Fraction of Positives)", fontsize=10)
        ax.set_title(f"AquaGuard AI — Reliability Diagram\n{model_name} (Brier={cal_dict['brier_score']:.4f}, ECE={cal_dict['ece']:.4f})", fontsize=11, fontweight="bold")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        return self._save_multilocation(fig, "reliability_diagram.png")

    # ── 2. Calibration Comparison ─────────────────────────────────────────────
    def plot_calibration_comparison(self, comparison_dict: Dict[str, Dict[str, Any]]) -> Path:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        models = list(comparison_dict.keys())
        colors = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948"][:len(models)]

        metrics = [
            ("ece", "Expected Calibration Error (ECE)", axes[0], "lower is better"),
            ("brier_score", "Brier Score", axes[1], "lower is better"),
            ("nll", "Negative Log-Likelihood (NLL)", axes[2], "lower is better"),
        ]

        for m_key, m_title, ax, note in metrics:
            vals = [comparison_dict[m][m_key] for m in models]
            bars = ax.bar(range(len(models)), vals, color=colors, edgecolor="black", alpha=0.85)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=35, ha="right", fontsize=8)
            ax.set_title(f"{m_title}\n({note})", fontsize=10, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.5)

            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=8)

        fig.suptitle("AquaGuard AI — Model Calibration Benchmarking across Spatial Blocks", fontsize=12, fontweight="bold")
        plt.tight_layout()
        return self._save_multilocation(fig, "calibration_comparison.png")

    # ── 3. Conformal Coverage & Prediction Set Charts ─────────────────────────
    def plot_conformal_coverage_and_sets(self, conformal_res: Dict[str, Any]) -> Path:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        res_by_alpha = conformal_res["results_by_alpha"]
        nom_covs = [v["nominal_coverage_pct"] for v in res_by_alpha.values()]
        emp_covs = [v["empirical_coverage"] * 100 for v in res_by_alpha.values()]
        set_sizes = [v["average_set_size"] for v in res_by_alpha.values()]

        # Plot 1: Coverage comparison
        ax1.plot([85, 100], [85, 100], "k--", label="Ideal Coverage (Empirical = Nominal)")
        ax1.plot(nom_covs, emp_covs, "o-", color="#2ca02c", linewidth=2.5, markersize=8, label="Conformal Empirical Coverage")
        for x, y in zip(nom_covs, emp_covs):
            ax1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold", fontsize=9)

        ax1.set_xlim(88, 100)
        ax1.set_ylim(88, 101)
        ax1.set_xlabel("Nominal Coverage Level (%)", fontsize=10)
        ax1.set_ylabel("Empirical Coverage (%)", fontsize=10)
        ax1.set_title("Conformal Prediction Coverage Validity", fontsize=11, fontweight="bold")
        ax1.legend(loc="lower right", fontsize=9)
        ax1.grid(True, linestyle="--", alpha=0.5)

        # Plot 2: Average prediction set size
        bars = ax2.bar([str(c) + "%" for c in nom_covs], set_sizes, color="#1f77b4", edgecolor="black", alpha=0.85, width=0.4)
        ax2.set_xlabel("Nominal Coverage Level", fontsize=10)
        ax2.set_ylabel("Average Prediction Set Size", fontsize=10)
        ax2.set_ylim(0, 2.2)
        ax2.set_title("Prediction Set Efficiency (Efficiency = smaller size)", fontsize=11, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.5)

        for bar, size in zip(bars, set_sizes):
            ax2.text(bar.get_x() + bar.get_width()/2, size + 0.05, f"{size:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        fig.suptitle("AquaGuard AI — Split Conformal Prediction Performance (Cyclone Fani)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        return self._save_multilocation(fig, "conformal_coverage_comparison.png")

    # ── 4. Confidence Distribution ────────────────────────────────────────────
    def plot_confidence_distribution(self, probs: np.ndarray, y_true: np.ndarray) -> Path:
        fig, ax = plt.subplots(figsize=(8, 5))

        dry_probs = probs[y_true == 0]
        flood_probs = probs[y_true == 1]

        ax.hist(dry_probs, bins=25, alpha=0.6, color="#1f77b4", label=f"Dry Land (N={len(dry_probs)})", density=True, edgecolor="black")
        ax.hist(flood_probs, bins=25, alpha=0.6, color="#d62728", label=f"Inundated Flood (N={len(flood_probs)})", density=True, edgecolor="black")

        ax.set_xlabel("Predicted Probability of Inundation", fontsize=10)
        ax.set_ylabel("Probability Density", fontsize=10)
        ax.set_title("Predictive Confidence Distribution by True Class", fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        return self._save_multilocation(fig, "confidence_distribution.png")

    # ── 5. Spatial Uncertainty Maps (4-Panel Figure + GeoTIFFs) ───────────────
    def export_spatial_uncertainty_maps(
        self,
        df: pd.DataFrame,
        uncertainty_dict: Dict[str, np.ndarray],
        conformal_sets_95: List[List[int]],
    ) -> Dict[str, Path]:
        """
        Renders a 4-panel spatial cartographic figure and writes georeferenced GeoTIFFs:
        - Ensemble Probability Map
        - Epistemic Uncertainty Map (Mutual Information)
        - Aleatoric Uncertainty Map (Data/Boundary Noise)
        - Conformal Prediction Set Spatial Map ({0}, {1}, {0,1})
        """
        HEIGHT, WIDTH = 400, 400
        BOUNDS = (85.73, 20.18, 85.93, 20.38)  # left, bottom, right, top
        transform = from_bounds(*BOUNDS, WIDTH, HEIGHT)
        crs = "EPSG:4326"

        grid_prob = np.full((HEIGHT, WIDTH), -1.0, dtype=np.float32)
        grid_epistemic = np.full((HEIGHT, WIDTH), -1.0, dtype=np.float32)
        grid_aleatoric = np.full((HEIGHT, WIDTH), -1.0, dtype=np.float32)
        grid_conformal = np.full((HEIGHT, WIDTH), -1.0, dtype=np.float32)
        count_grid = np.zeros((HEIGHT, WIDTH), dtype=np.int32)

        lons = df["longitude"].values
        lats = df["latitude"].values
        p_mean = uncertainty_dict["mean_prob"]
        epistemic = uncertainty_dict["epistemic_uncertainty"]
        aleatoric = uncertainty_dict["aleatoric_uncertainty"]

        # Code conformal set: 0 = {0} Dry, 1 = {1} Flood, 2 = {0, 1} Uncertain, -1 = Empty
        conformal_codes = np.array([
            2.0 if len(s) == 2 else (1.0 if s == [1] else (0.0 if s == [0] else -1.0))
            for s in conformal_sets_95
        ])

        for i in range(len(df)):
            c = int((lons[i] - BOUNDS[0]) / (BOUNDS[2] - BOUNDS[0]) * WIDTH)
            r = int((BOUNDS[3] - lats[i]) / (BOUNDS[3] - BOUNDS[1]) * HEIGHT)
            c = max(0, min(WIDTH - 1, c))
            r = max(0, min(HEIGHT - 1, r))

            if count_grid[r, c] == 0:
                grid_prob[r, c] = p_mean[i]
                grid_epistemic[r, c] = epistemic[i]
                grid_aleatoric[r, c] = aleatoric[i]
                grid_conformal[r, c] = conformal_codes[i]
            else:
                grid_prob[r, c] += p_mean[i]
                grid_epistemic[r, c] += epistemic[i]
                grid_aleatoric[r, c] += aleatoric[i]
            count_grid[r, c] += 1

        mask = count_grid > 0
        grid_prob[mask] /= count_grid[mask]
        grid_epistemic[mask] /= count_grid[mask]
        grid_aleatoric[mask] /= count_grid[mask]

        # 4-Panel Cartographic Figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # Panel 1: Ensemble Probability
        im1 = axes[0, 0].imshow(np.where(mask, grid_prob, np.nan), cmap="Blues", extent=[85.73, 85.93, 20.18, 20.38])
        axes[0, 0].set_title("A. Deep Ensemble Flood Probability", fontsize=11, fontweight="bold")
        plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04, label="P(Inundated)")

        # Panel 2: Epistemic Uncertainty
        im2 = axes[0, 1].imshow(np.where(mask, grid_epistemic, np.nan), cmap="plasma", extent=[85.73, 85.93, 20.18, 20.38])
        axes[0, 1].set_title("B. Epistemic Uncertainty (Mutual Information, bits)", fontsize=11, fontweight="bold")
        plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04, label="Model Disagreement (bits)")

        # Panel 3: Aleatoric Uncertainty
        im3 = axes[1, 0].imshow(np.where(mask, grid_aleatoric, np.nan), cmap="magma", extent=[85.73, 85.93, 20.18, 20.38])
        axes[1, 0].set_title("C. Aleatoric Uncertainty (Data/Boundary Noise, bits)", fontsize=11, fontweight="bold")
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Observation Entropy (bits)")

        # Panel 4: Conformal Prediction Sets (95%)
        cmap_conf = matplotlib.colors.ListedColormap(["#2b83ba", "#d7191c", "#fdae61"])
        im4 = axes[1, 1].imshow(
            np.where(mask, grid_conformal, np.nan),
            cmap=cmap_conf,
            vmin=0,
            vmax=2,
            extent=[85.73, 85.93, 20.18, 20.38],
        )
        axes[1, 1].set_title("D. Split Conformal Sets (95% Nominal Coverage)", fontsize=11, fontweight="bold")
        cbar = plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04, ticks=[0.33, 1.0, 1.66])
        cbar.ax.set_yticklabels(["{Dry}", "{Flood}", "{Uncertain}"])

        for ax in axes.flat:
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")

        fig.suptitle("AquaGuard AI — Uncertainty Quantification Maps (Bhubaneswar Municipal Corporation)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        figure_path = self._save_multilocation(fig, "spatial_uncertainty_decomposition.png")

        # Export GeoTIFFs
        geotiff_paths = {}
        layers_to_export = [
            ("deep_ensemble_flood_prob.tif", grid_prob),
            ("epistemic_uncertainty_mi.tif", grid_epistemic),
            ("aleatoric_uncertainty_entropy.tif", grid_aleatoric),
            ("conformal_prediction_sets_95.tif", grid_conformal),
        ]

        for fname, arr in layers_to_export:
            out_tif = self.maps_dir / fname
            profile = {
                "driver": "GTiff", "dtype": "float32",
                "width": WIDTH, "height": HEIGHT, "count": 1,
                "crs": crs, "transform": transform,
                "nodata": -1.0, "compress": "lzw",
            }
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(arr, 1)
            geotiff_paths[fname] = out_tif
            logger.info(f"Exported georeferenced GeoTIFF: {out_tif}")

        return {"figure": figure_path, **geotiff_paths}
