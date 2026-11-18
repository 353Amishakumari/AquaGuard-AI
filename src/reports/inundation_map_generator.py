"""Inundation Map Exporter & Publication Visualizer for AquaGuard AI."""

from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("reports.inundation_maps")


class InundationMapGenerator:
    """Exports georeferenced flood GeoTIFFs and multi-panel research figures."""

    def __init__(self):
        self.root = get_project_root()
        self.maps_dir = self.root / "artifacts" / "maps"
        self.plots_dir = self.root / "artifacts" / "plots"
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def export_geotiff(
        self,
        data: np.ndarray,
        filename: str,
        transform: rasterio.Affine,
        crs: str = "EPSG:4326",
        dtype: str = "uint8",
        nodata: Optional[int] = 255,
    ) -> Path:
        """Export 2D array as georeferenced GeoTIFF with spatial header intact."""
        out_path = self.maps_dir / filename
        meta = {
            "driver": "GTiff",
            "height": data.shape[0],
            "width": data.shape[1],
            "count": 1,
            "dtype": dtype,
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
        }
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(data.astype(dtype), 1)

        logger.info(f"Exported georeferenced GeoTIFF: {out_path.name}")
        return out_path

    def generate_sar_comparison_figure(
        self,
        dry_vv: np.ndarray,
        event_vv: np.ndarray,
        delta_vv: np.ndarray,
        otsu_mask: np.ndarray,
        unet_mask: np.ndarray,
        gt_mask: np.ndarray,
        event_name: str = "Cyclone Fani (May 2019)",
    ) -> Path:
        """
        Generate 6-panel high-resolution scientific comparison figure:
        [Dry VV] -> [Event VV] -> [Delta Sigma0 Change]
        [Otsu Baseline] -> [PyTorch U-Net] -> [Ground Truth Reference]
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=200)

        # 1. Dry Reference
        im1 = axes[0, 0].imshow(dry_vv, cmap="gray", vmin=-25, vmax=-5)
        axes[0, 0].set_title("(a) Pre-event Dry Reference (VV dB)\n[2019-04-20]", fontsize=11, fontweight="bold")
        fig.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04, label="Backscatter (dB)")

        # 2. Flood Event VV
        im2 = axes[0, 1].imshow(event_vv, cmap="gray", vmin=-25, vmax=-5)
        axes[0, 1].set_title(f"(b) {event_name} (VV dB)\n[2019-05-04 Specular Drop]", fontsize=11, fontweight="bold")
        fig.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04, label="Backscatter (dB)")

        # 3. Change Detection (Delta Sigma0)
        im3 = axes[0, 2].imshow(delta_vv, cmap="coolwarm", vmin=-10, vmax=10)
        axes[0, 2].set_title("(c) Dual-Pol Change Map (Δσ⁰_VV in dB)\n[Blue = Water Inundation Drop]", fontsize=11, fontweight="bold")
        fig.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04, label="Δσ⁰ (dB)")

        # 4. Otsu Thresholding Mask
        im4 = axes[1, 0].imshow(otsu_mask, cmap="Blues", vmin=0, vmax=1)
        axes[1, 0].set_title("(d) Otsu Bimodal Thresholding\n[Baseline Water Detection]", fontsize=11, fontweight="bold")
        axes[1, 0].text(0.05, 0.05, f"Inundated: {np.sum(otsu_mask)} px", transform=axes[1, 0].transAxes, color="black", backgroundcolor="white", fontsize=9)

        # 5. U-Net Segmentation Mask
        im5 = axes[1, 1].imshow(unet_mask, cmap="Blues", vmin=0, vmax=1)
        axes[1, 1].set_title("(e) PyTorch U-Net Prediction\n[Spatial Holdout Inference]", fontsize=11, fontweight="bold")
        axes[1, 1].text(0.05, 0.05, f"Inundated: {np.sum(unet_mask)} px", transform=axes[1, 1].transAxes, color="black", backgroundcolor="white", fontsize=9)

        # 6. Ground Truth Reference Mask
        im6 = axes[1, 2].imshow(gt_mask, cmap="Blues", vmin=0, vmax=1)
        axes[1, 2].set_title("(f) Reference Observed Inundation\n[Ground-Truth Flood Extent]", fontsize=11, fontweight="bold")
        axes[1, 2].text(0.05, 0.05, f"Inundated: {np.sum(gt_mask)} px", transform=axes[1, 2].transAxes, color="black", backgroundcolor="white", fontsize=9)

        for ax_row in axes:
            for ax in ax_row:
                ax.set_xticks([])
                ax.set_yticks([])

        plt.suptitle(
            "AquaGuard AI – Sentinel-1 SAR Flood Inundation Intelligence Benchmark\nBhubaneswar Municipal Corporation, Odisha, India",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout()
        out_fig = self.plots_dir / "sar_inundation_comparison.png"
        fig.savefig(out_fig, bbox_inches="tight")
        plt.close(fig)

        logger.info(f"Generated 6-panel comparison figure: {out_fig.name}")
        return out_fig

    def plot_unet_training_curves(self, history: Dict[str, List[float]]) -> Path:
        """Plot loss, Dice score, and IoU curves across epochs."""
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)

        # Loss curve
        ax1.plot(epochs, history["train_loss"], "b-o", label="Train BCEDice Loss", linewidth=1.5)
        ax1.plot(epochs, history["val_loss"], "r--s", label="Val BCEDice Loss", linewidth=1.5)
        ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Loss", fontsize=11, fontweight="bold")
        ax1.set_title("U-Net Convergence (BCEDice Loss)", fontsize=12, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(frameon=True)

        # Metric curve
        ax2.plot(epochs, history["val_dice"], "g-^", label="Val Dice Score (F1)", linewidth=1.5)
        ax2.plot(epochs, history["val_iou"], "m--d", label="Val IoU (Jaccard)", linewidth=1.5)
        ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Score (0.0 - 1.0)", fontsize=11, fontweight="bold")
        ax2.set_title("Segmentation Performance (Validation Folds)", fontsize=12, fontweight="bold")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(frameon=True)

        plt.tight_layout()
        out_plot = self.plots_dir / "unet_training_curves.png"
        fig.savefig(out_plot)
        plt.close(fig)

        logger.info(f"Generated U-Net training curves: {out_plot.name}")
        return out_plot
