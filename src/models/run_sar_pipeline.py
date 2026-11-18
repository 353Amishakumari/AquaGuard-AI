"""Master Runner for Phase 5: Satellite Remote Sensing & SAR Inundation Intelligence."""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root
from src.data_ingestion.sentinel1_loader import Sentinel1Loader
from src.preprocessing.sar_preprocessing import SARPreprocessor
from src.models.otsu_detector import OtsuSARDetector
from src.prediction.sar_change_detection import SARChangeDetector
from src.models.unet import UNetInundationPipeline
from src.evaluation.segmentation_metrics import compute_segmentation_metrics
from src.reports.inundation_map_generator import InundationMapGenerator

logger = setup_logger("run_sar_pipeline")


def print_sar_benchmark_table(otsu_m: dict, change_m: dict, unet_m: dict):
    """Print formatted markdown comparison table to terminal."""
    print("\n" + "=" * 90)
    print("AQUAGUARD AI: SENTINEL-1 SAR FLOOD INUNDATION BENCHMARK (PHASE 5)")
    print("=" * 90)

    rows = [
        {
            "Method": "Otsu Thresholding (VV Baseline)",
            "IoU (Jaccard)": f"{otsu_m['iou']:.4f}",
            "Dice Score (F1)": f"{otsu_m['dice_score']:.4f}",
            "Precision": f"{otsu_m['precision']:.4f}",
            "Recall": f"{otsu_m['recall']:.4f}",
            "Detected Pixels": f"{otsu_m['predicted_flood_pixels']:,}",
        },
        {
            "Method": "Dual-Pol Change Detection (Δσ⁰)",
            "IoU (Jaccard)": f"{change_m['iou']:.4f}",
            "Dice Score (F1)": f"{change_m['dice_score']:.4f}",
            "Precision": f"{change_m['precision']:.4f}",
            "Recall": f"{change_m['recall']:.4f}",
            "Detected Pixels": f"{change_m['predicted_flood_pixels']:,}",
        },
        {
            "Method": "PyTorch U-Net (Deep Learning)",
            "IoU (Jaccard)": f"{unet_m['iou']:.4f}",
            "Dice Score (F1)": f"{unet_m['dice_score']:.4f}",
            "Precision": f"{unet_m['precision']:.4f}",
            "Recall": f"{unet_m['recall']:.4f}",
            "Detected Pixels": f"{unet_m['predicted_flood_pixels']:,}",
        },
    ]

    df_table = pd.DataFrame(rows)
    print(df_table.to_string(index=False))
    print("=" * 90)
    print("Target Ground-Truth Flood Pixels:", f"{otsu_m['target_flood_pixels']:,} (Cyclone Fani 2019-05-04)")
    print("=" * 90 + "\n")


def main():
    start_time = time.time()
    logger.info("=================================================================")
    logger.info("STARTING PHASE 5: SATELLITE REMOTE SENSING & SAR INUNDATION")
    logger.info("Study Area: Bhubaneswar, Odisha | Mission: Copernicus Sentinel-1 C-Band")
    logger.info("=================================================================")

    root = get_project_root()
    loader = Sentinel1Loader()
    map_gen = InundationMapGenerator()

    # Step 1: Discover and validate SAR scenes
    logger.info("Phase 5.1: Discovering and validating Sentinel-1 SAR scenes...")
    catalog = loader.discover_sar_scenes()
    if "cyclone_fani_20190504" not in catalog or "dry_reference_20190420" not in catalog:
        raise RuntimeError("Required Sentinel-1 scenes (Dry Reference & Cyclone Fani) not found.")

    dry_meta = catalog["dry_reference_20190420"]
    fani_meta = catalog["cyclone_fani_20190504"]

    # Step 2: Load and preprocess rasters
    logger.info("Phase 5.2: Loading calibrated backscatter and ground-truth inundation mask...")
    dry_vv, dry_vh, _, transform, crs = loader.load_scene_rasters(dry_meta)
    event_vv, event_vh, gt_mask, _, _ = loader.load_scene_rasters(fani_meta)

    # Step 3: Otsu Water Detection Baseline
    logger.info("Phase 5.3: Running Otsu Bimodal Thresholding Baseline on VV backscatter...")
    otsu_detector = OtsuSARDetector(polarization="VV")
    otsu_mask, otsu_thresh = otsu_detector.detect_water_mask(event_vv)
    otsu_metrics = compute_segmentation_metrics(gt_mask, otsu_mask)
    logger.info(f"Otsu Baseline: IoU={otsu_metrics['iou']:.4f}, Dice={otsu_metrics['dice_score']:.4f}, Precision={otsu_metrics['precision']:.4f}, Recall={otsu_metrics['recall']:.4f}")

    # Step 4: Dual-Polarization Change Detection (Δσ⁰ = σ⁰_event - σ⁰_dry)
    logger.info("Phase 5.4: Running Dual-Polarization Change Detection (Δσ⁰_VV)...")
    change_detector = SARChangeDetector(flood_change_threshold_db=-3.0, max_water_level_db=-14.0)
    change_mask, delta_vv, change_stats = change_detector.detect_inundation_mask(event_vv, dry_vv)
    change_metrics = compute_segmentation_metrics(gt_mask, change_mask)
    logger.info(f"Change Detection: IoU={change_metrics['iou']:.4f}, Dice={change_metrics['dice_score']:.4f}, Precision={change_metrics['precision']:.4f}, Recall={change_metrics['recall']:.4f}")

    # Step 5: PyTorch U-Net Segmentation Pipeline
    logger.info("Phase 5.5: Setting up PyTorch U-Net with Spatial Holdout Patches...")
    unet_pipeline = UNetInundationPipeline(patch_size=64)
    train_ds, val_ds, test_ds = unet_pipeline.extract_spatially_separated_tiles(event_vv, event_vh, gt_mask)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    history = unet_pipeline.train(train_loader, val_loader, epochs=12, lr=0.001)

    # Evaluate on held-out test quadrant
    logger.info("Phase 5.6: Evaluating U-Net on held-out spatial test tiles...")
    unet_test_metrics = unet_pipeline.evaluate_test_set(test_loader)
    logger.info(f"U-Net Spatial Holdout: IoU={unet_test_metrics['iou']:.4f}, Dice={unet_test_metrics['dice_score']:.4f}, Precision={unet_test_metrics['precision']:.4f}, Recall={unet_test_metrics['recall']:.4f}")

    # Predict full scene for full-resolution cartography
    unet_full_mask = unet_pipeline.predict_full_scene(event_vv, event_vh)
    unet_full_metrics = compute_segmentation_metrics(gt_mask, unet_full_mask)

    # Step 6: Export Georeferenced GeoTIFF Products
    logger.info("Phase 5.7: Exporting georeferenced GeoTIFF inundation maps...")
    map_gen.export_geotiff(otsu_mask, "bhubaneswar_fani_inundation_otsu.tif", transform, crs)
    map_gen.export_geotiff(change_mask, "bhubaneswar_fani_inundation_change.tif", transform, crs)
    map_gen.export_geotiff(unet_full_mask, "bhubaneswar_fani_inundation_unet.tif", transform, crs)
    map_gen.export_geotiff(delta_vv, "bhubaneswar_fani_delta_sigma0_vv.tif", transform, crs, dtype="float32", nodata=-9999.0)

    # Step 7: Generate Publication Figures
    logger.info("Phase 5.8: Rendering 6-panel scientific comparison figure and learning curves...")
    map_gen.generate_sar_comparison_figure(
        dry_vv=dry_vv,
        event_vv=event_vv,
        delta_vv=delta_vv,
        otsu_mask=otsu_mask,
        unet_mask=unet_full_mask,
        gt_mask=gt_mask,
        event_name="Cyclone Fani (May 2019)",
    )
    map_gen.plot_unet_training_curves(history)

    # Step 8: Log experiment results to JSON & CSV
    sar_results_json = root / "artifacts" / "models" / "sar_evaluation_results.json"
    sar_summary = {
        "event_analyzed": "Cyclone Fani (2019-05-04)",
        "study_area": "Bhubaneswar Municipal Corporation, Odisha",
        "sensor": "Sentinel-1 C-Band SAR (IW mode, GRD)",
        "otsu_baseline": otsu_metrics,
        "change_detection": change_metrics,
        "unet_spatial_holdout": unet_test_metrics,
        "unet_full_scene": unet_full_metrics,
    }
    with open(sar_results_json, "w", encoding="utf-8") as f:
        json.dump(sar_summary, f, indent=2)

    # Append to research/experiment_log.csv
    exp_log_path = root / "research" / "experiment_log.csv"
    sar_exp_rows = [
        {
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "experiment_id": "PHASE5_SAR_OTSU_VV",
            "split_strategy": "Whole_Scene_Bimodal",
            "model_name": "Otsu_Thresholding_VV",
            "features_used": "sigma0_vv_db",
            "mean_accuracy": otsu_metrics["accuracy"],
            "std_accuracy": 0.0,
            "mean_f1_macro": otsu_metrics["dice_score"],
            "std_f1_macro": 0.0,
            "oof_f1_weighted": otsu_metrics["iou"],
            "oof_roc_auc_macro": otsu_metrics["precision"],
            "random_seed": 42,
        },
        {
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "experiment_id": "PHASE5_SAR_CHANGE_DETECTION",
            "split_strategy": "Temporal_Diff_Dry_vs_Flood",
            "model_name": "Dual_Pol_Change_Detection",
            "features_used": "delta_sigma0_vv_db;sigma0_vv_db",
            "mean_accuracy": change_metrics["accuracy"],
            "std_accuracy": 0.0,
            "mean_f1_macro": change_metrics["dice_score"],
            "std_f1_macro": 0.0,
            "oof_f1_weighted": change_metrics["iou"],
            "oof_roc_auc_macro": change_metrics["precision"],
            "random_seed": 42,
        },
        {
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "experiment_id": "PHASE5_PYTORCH_UNET",
            "split_strategy": "Spatial_Quadrant_Holdout_Tiles",
            "model_name": "PyTorch_UNet_DualPol",
            "features_used": "sigma0_vv_norm;sigma0_vh_norm",
            "mean_accuracy": unet_test_metrics["accuracy"],
            "std_accuracy": 0.0,
            "mean_f1_macro": unet_test_metrics["dice_score"],
            "std_f1_macro": 0.0,
            "oof_f1_weighted": unet_test_metrics["iou"],
            "oof_roc_auc_macro": unet_test_metrics["precision"],
            "random_seed": 42,
        },
    ]
    pd.DataFrame(sar_exp_rows).to_csv(exp_log_path, mode="a", header=False, index=False)

    # Step 9: Print comparison table
    print_sar_benchmark_table(otsu_metrics, change_metrics, unet_full_metrics)

    elapsed = time.time() - start_time
    logger.info("=================================================================")
    logger.info(f"PHASE 5 SAR INTELLIGENCE COMPLETED IN {elapsed:.2f} SECONDS")
    logger.info("=================================================================")


if __name__ == "__main__":
    main()
