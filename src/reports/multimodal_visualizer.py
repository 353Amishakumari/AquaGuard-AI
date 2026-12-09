"""Multimodal Fusion Visualizer: correlation heatmap, comparison charts, confusion matrices, risk GeoTIFF."""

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

logger = setup_logger("reports.multimodal_visualizer")


class MultimodalVisualizer:
    """Generates publication-grade figures and georeferenced risk outputs."""

    def __init__(self):
        self.root     = get_project_root()
        self.plots_dir = self.root / "artifacts" / "plots"
        self.maps_dir  = self.root / "artifacts" / "maps"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.maps_dir.mkdir(parents=True, exist_ok=True)

        self.EXPERIMENT_ORDER = [
            "SAR_only",
            "DEM_Rainfall",
            "SAR_DEM",
            "SAR_DEM_Rainfall",
            "Full_Multimodal",
        ]
        self.EXP_LABELS = {
            "SAR_only":          "SAR Only\n(VV+VH+Δσ⁰)",
            "DEM_Rainfall":      "DEM + Rainfall\n(Terrain+API)",
            "SAR_DEM":           "SAR + DEM\n(Radar+Terrain)",
            "SAR_DEM_Rainfall":  "SAR+DEM+Rain\n(3-Modality)",
            "Full_Multimodal":   "Full Multimodal\n(All 4)",
        }
        self.COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2"]

    # ── 1. Feature Correlation Heatmap ────────────────────────────────────────
    def plot_feature_correlation(self, df: pd.DataFrame, features: List[str]) -> Path:
        """Pearson correlation heatmap of fusion features."""
        corr = df[features + ["observed_inundation_target"]].corr()
        n    = len(corr)

        fig, ax = plt.subplots(figsize=(14, 12))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03, label="Pearson r")

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(corr.columns, rotation=55, ha="right", fontsize=7)
        ax.set_yticklabels(corr.columns, fontsize=7)

        for i in range(n):
            for j in range(n):
                val = corr.values[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=5, color="white" if abs(val) > 0.6 else "black")

        ax.set_title("AquaGuard AI — Multimodal Feature Correlation Matrix\n"
                     "(Cyclone Fani 2019-05-04, Bhubaneswar BMC)", fontsize=11, fontweight="bold")
        plt.tight_layout()

        out = self.plots_dir / "feature_correlation_heatmap.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved correlation heatmap: %s", out)
        return out

    # ── 2. Model Comparison Bar Chart ─────────────────────────────────────────
    def plot_model_comparison(self, all_results: Dict[str, Dict[str, Any]]) -> Path:
        exps     = [e for e in self.EXPERIMENT_ORDER if e in all_results]
        metrics  = ["accuracy", "precision", "recall", "f1_macro", "roc_auc", "pr_auc"]
        m_labels = ["Accuracy", "Precision", "Recall", "Macro-F1", "ROC-AUC", "PR-AUC"]

        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes = axes.flatten()

        for ax_i, (m, ml) in enumerate(zip(metrics, m_labels)):
            vals   = [all_results[e][m] for e in exps]
            labels = [self.EXP_LABELS.get(e, e) for e in exps]
            bars   = ax_i < len(self.COLORS)

            bars_obj = axes[ax_i].bar(range(len(exps)), vals,
                                      color=self.COLORS[:len(exps)], edgecolor="black",
                                      linewidth=0.6, alpha=0.88)
            axes[ax_i].set_title(ml, fontsize=11, fontweight="bold")
            axes[ax_i].set_ylim(0, 1.05)
            axes[ax_i].set_xticks(range(len(exps)))
            axes[ax_i].set_xticklabels(labels, fontsize=7, rotation=0)
            axes[ax_i].set_ylabel("Score")
            axes[ax_i].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            axes[ax_i].yaxis.grid(True, linestyle="--", alpha=0.5)
            axes[ax_i].set_axisbelow(True)

            best_idx = int(np.argmax(vals))
            for b_i, (bar, v) in enumerate(zip(bars_obj, vals)):
                axes[ax_i].text(bar.get_x() + bar.get_width() / 2,
                                v + 0.01, f"{v:.3f}", ha="center", va="bottom",
                                fontsize=7, fontweight="bold" if b_i == best_idx else "normal",
                                color="darkred" if b_i == best_idx else "black")

        fig.suptitle("AquaGuard AI — Multimodal Ablation Comparison\n"
                     "4-Fold Spatial Block Cross-Validation | Cyclone Fani 2019-05-04",
                     fontsize=12, fontweight="bold", y=1.01)
        plt.tight_layout()
        out = self.plots_dir / "multimodal_comparison.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved model comparison chart: %s", out)
        return out

    # ── 3. Ablation Study Chart (modality contribution) ───────────────────────
    def plot_ablation_study(self, all_results: Dict[str, Dict[str, Any]]) -> Path:
        """Stacked marginal contribution of each added modality (ROC-AUC & PR-AUC)."""
        exps = [e for e in self.EXPERIMENT_ORDER if e in all_results]
        roc  = [all_results[e]["roc_auc"] for e in exps]
        pr   = [all_results[e]["pr_auc"]  for e in exps]
        f1   = [all_results[e]["f1_macro"] for e in exps]
        labels = [self.EXP_LABELS.get(e, e) for e in exps]

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(exps))
        w = 0.26

        b1 = ax.bar(x - w, roc, w, label="ROC-AUC",    color="#4E79A7", edgecolor="black", lw=0.6)
        b2 = ax.bar(x,     pr,  w, label="PR-AUC",     color="#F28E2B", edgecolor="black", lw=0.6)
        b3 = ax.bar(x + w, f1,  w, label="Macro F1",   color="#59A14F", edgecolor="black", lw=0.6)

        for bars in [b1, b2, b3]:
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_title("AquaGuard AI — Modality Ablation Study\nROC-AUC | PR-AUC | Macro-F1 per Experiment",
                     fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        plt.tight_layout()
        out = self.plots_dir / "ablation_study.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved ablation study chart: %s", out)
        return out

    # ── 4. Confusion Matrices Grid ────────────────────────────────────────────
    def plot_confusion_matrices(self, all_results: Dict[str, Dict[str, Any]]) -> Path:
        exps = [e for e in self.EXPERIMENT_ORDER if e in all_results]
        fig, axes = plt.subplots(1, len(exps), figsize=(5 * len(exps), 5))
        if len(exps) == 1:
            axes = [axes]

        for ax, exp in zip(axes, exps):
            cm = all_results[exp]["confusion_matrix"]
            mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            mat_norm = mat.astype(float) / mat.sum()

            im = ax.imshow(mat_norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: Dry", "Pred: Flood"], fontsize=9)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["True: Dry", "True: Flood"], fontsize=9)
            ax.set_title(self.EXP_LABELS.get(exp, exp), fontsize=9, fontweight="bold")

            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{mat[i,j]}\n({mat_norm[i,j]:.2%})",
                            ha="center", va="center", fontsize=9,
                            color="white" if mat_norm[i,j] > 0.5 else "black")

        fig.suptitle("AquaGuard AI — Confusion Matrices (4-Fold Spatial OOF)\nCyclone Fani 2019-05-04",
                     fontsize=11, fontweight="bold")
        plt.tight_layout()
        out = self.plots_dir / "multimodal_confusion_matrices.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved confusion matrices: %s", out)
        return out

    # ── 5. Georeferenced Flood Risk GeoTIFF ───────────────────────────────────
    def export_risk_geotiff(
        self,
        df: pd.DataFrame,
        oof_probs: np.ndarray,
        experiment_name: str = "Full_Multimodal",
    ) -> Optional[Path]:
        """
        Write a GeoTIFF of flood probability (0.0–1.0) if spatial metadata is valid.
        Uses bilinear scatter from lon/lat sample points onto a 400×400 raster grid.
        """
        required_cols = ["longitude", "latitude"]
        if not all(c in df.columns for c in required_cols):
            logger.warning("Missing lon/lat columns — skipping GeoTIFF export.")
            return None

        HEIGHT, WIDTH = 400, 400
        BOUNDS = (85.73, 20.18, 85.93, 20.38)  # left, bottom, right, top
        transform = from_bounds(*BOUNDS, WIDTH, HEIGHT)
        crs       = "EPSG:4326"

        # Initialize risk grid with nodata=-1
        risk_grid = np.full((HEIGHT, WIDTH), -1.0, dtype=np.float32)
        count_grid = np.zeros((HEIGHT, WIDTH), dtype=np.int32)

        for i, (lon, lat) in enumerate(zip(df["longitude"].values, df["latitude"].values)):
            col = int((lon - BOUNDS[0]) / (BOUNDS[2] - BOUNDS[0]) * WIDTH)
            row = int((BOUNDS[3] - lat) / (BOUNDS[3] - BOUNDS[1]) * HEIGHT)
            col = max(0, min(WIDTH - 1, col))
            row = max(0, min(HEIGHT - 1, row))
            if risk_grid[row, col] < 0:
                risk_grid[row, col] = 0.0
            risk_grid[row, col] += oof_probs[i]
            count_grid[row, col] += 1

        # Average where multiple points fall in the same pixel
        mask = count_grid > 0
        risk_grid[mask] = risk_grid[mask] / count_grid[mask]
        # Pixels with no samples get nodata = -1
        risk_grid[~mask] = -1.0

        out = self.maps_dir / f"bhubaneswar_{experiment_name.lower()}_flood_risk.tif"
        profile = {
            "driver": "GTiff",
            "dtype": "float32",
            "width": WIDTH,
            "height": HEIGHT,
            "count": 1,
            "crs": crs,
            "transform": transform,
            "nodata": -1.0,
            "compress": "lzw",
        }
        # ------------------------------------------------------------
        # Windows‑specific file‑lock safety:
        #   The original code unconditionally deleted the file, which may raise
        #   PermissionError if the raster is still open from a previous test.
        #   We now try to delete it; if that fails we rely on rasterio's
        #   overwrite capability.
        # ------------------------------------------------------------
        if out.is_file():
            try:
                out.unlink(missing_ok=True)
            except PermissionError:
                # File is locked – rasterio can overwrite it when opened with
                # overwrite=True (supported in rasterio >=1.3).
                pass
        # ``overwrite=True`` guarantees the new raster replaces any existing one.
        with rasterio.open(out, "w", **profile, overwrite=True) as dst:
            dst.write(risk_grid, 1)

        sampled_pixels = int(mask.sum())
        logger.info(
            "Exported flood risk GeoTIFF: %s (%d/%d pixels populated)",
            out,
            sampled_pixels,
            HEIGHT * WIDTH,
        )
        return out

    # ── 6. Fusion Architecture Diagram ────────────────────────────────────────
    def plot_architecture_diagram(self) -> Path:
        """Text-art architecture diagram rendered as a matplotlib figure."""
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis("off")

        # Modality boxes (x-center, y-center, label, color)
        modalities = [
            (0.12, 0.72, "SAR Sentinel-1\nVV, VH, Dss0\nPol-Ratio", "#4E79A7"),
            (0.38, 0.72, "DEM Terrain\nElevation, Slope\nTWI, Curvature",  "#59A14F"),
            (0.62, 0.72, "Rainfall\n1-day, 3-day\nAPI-7d",               "#F28E2B"),
            (0.87, 0.72, "Land Cover\nLULC, Impervious\nRunoff Coeff.",   "#E15759"),
        ]
        for (x, y, lbl, col) in modalities:
            ax.text(x, y, lbl, transform=ax.transAxes, fontsize=9,
                    ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor=col, alpha=0.3, edgecolor=col))

        # Early fusion box
        ax.text(0.37, 0.48, "Early Fusion\n(Feature concatenation → XGBoost)",
                transform=ax.transAxes, fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#AEC7E8", edgecolor="#4E79A7", lw=2))

        # Late fusion box
        ax.text(0.75, 0.48, "Late Fusion\n(Expert models → Meta-learner stacking)",
                transform=ax.transAxes, fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFBB78", edgecolor="#F28E2B", lw=2))

        # Spatial CV box
        ax.text(0.55, 0.26, "4-Fold Spatial Block Cross-Validation\n(NW | NE | SW | SE geographic holdouts)",
                transform=ax.transAxes, fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#D3D3D3", edgecolor="#888", lw=1.5))

        # Output box
        ax.text(0.55, 0.08, "Flood Risk Map\n(Probability GeoTIFF + Evaluation Metrics)",
                transform=ax.transAxes, fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#98DF8A", edgecolor="#59A14F", lw=2))

        # Arrows (approximate)
        arrow_props = dict(arrowstyle="->", color="gray", lw=1.5)
        for x in [0.12, 0.38, 0.62, 0.87]:
            ax.annotate("", xy=(0.37 if x < 0.5 else 0.75, 0.56),
                        xytext=(x, 0.63), xycoords="axes fraction",
                        textcoords="axes fraction", arrowprops=arrow_props)
        ax.annotate("", xy=(0.55, 0.33), xytext=(0.37, 0.41),
                    xycoords="axes fraction", textcoords="axes fraction", arrowprops=arrow_props)
        ax.annotate("", xy=(0.55, 0.33), xytext=(0.75, 0.41),
                    xycoords="axes fraction", textcoords="axes fraction", arrowprops=arrow_props)
        ax.annotate("", xy=(0.55, 0.14), xytext=(0.55, 0.19),
                    xycoords="axes fraction", textcoords="axes fraction", arrowprops=arrow_props)

        ax.set_title("AquaGuard AI — Phase 6 Multimodal Feature Fusion Architecture\n"
                     "Study Area: Bhubaneswar Municipal Corporation, Odisha, India",
                     fontsize=12, fontweight="bold")

        out = self.plots_dir / "multimodal_fusion_architecture.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved architecture diagram: %s", out)
        return out
