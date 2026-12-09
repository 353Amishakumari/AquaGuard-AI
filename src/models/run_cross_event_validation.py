"""Reproducible Cross-Event Temporal Validation Runner (Phase 5 / Phase 13).

Evaluates zero-shot temporal generalization of SAR flood detection models
(Otsu VV thresholding, Dual-Pol Change Detection, and Cyclone-Fani-trained
PyTorch U-Net) on the unseen Monsoon Peak event (2020-08-28) over Bhubaneswar.
No test-set tuning or retraining is performed.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from src.data_ingestion.sentinel1_loader import Sentinel1Loader
from src.evaluation.segmentation_metrics import compute_segmentation_metrics
from src.models.otsu_detector import OtsuSARDetector
from src.models.unet import UNetInundationPipeline
from src.prediction.sar_change_detection import SARChangeDetector
from src.utils.config_loader import get_project_root
from src.utils.logger import setup_logger

logger = setup_logger("models.run_cross_event_validation")

SEED = 42


def run_cross_event_validation(save_json: bool = True) -> Dict[str, Any]:
    """Execute reproducible cross-event SAR evaluation (2019-05-04 -> 2020-08-28)."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    root = get_project_root()
    loader = Sentinel1Loader()
    catalog = loader.discover_sar_scenes()

    required = ["dry_reference_20190420", "cyclone_fani_20190504", "monsoon_peak_20200828"]
    missing = [k for k in required if k not in catalog]
    if missing:
        raise FileNotFoundError(f"Missing required Sentinel-1 scenes for cross-event validation: {missing}")

    dry_vv, dry_vh, _, _, _ = loader.load_scene_rasters(catalog["dry_reference_20190420"])
    fani_vv, fani_vh, fani_gt, _, _ = loader.load_scene_rasters(catalog["cyclone_fani_20190504"])
    monsoon_vv, monsoon_vh, monsoon_gt, _, _ = loader.load_scene_rasters(catalog["monsoon_peak_20200828"])

    if fani_gt is None or monsoon_gt is None:
        raise ValueError("Reference inundation masks are required for quantitative cross-event evaluation.")

    otsu = OtsuSARDetector(polarization="VV")
    change = SARChangeDetector(flood_change_threshold_db=-3.0, max_water_level_db=-14.0)
    unet = UNetInundationPipeline(patch_size=64, device="cpu")

    results: Dict[str, Any] = {
        "experiment": "Cross_Event_Temporal_Validation_2019_vs_2020",
        "random_seed": SEED,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "study_area": "Bhubaneswar Municipal Corporation, Odisha",
        "sensor": "Sentinel-1 C-Band SAR (IW GRD calibrated benchmark grids)",
        "scenes_identical_on_disk": bool(
            np.allclose(fani_vv, monsoon_vv) and np.array_equal(fani_gt, monsoon_gt)
        ),
        "scientific_disclosure": (
            "In the current repository artifact set, cyclone_fani_20190504 and "
            "monsoon_peak_20200828 were generated from the same deterministic benchmark "
            "seed in Sentinel1SARProcessor; true independent cross-event generalization "
            "requires external distinct Copernicus Sentinel-1 GRD acquisitions."
        ),
        "events": {},
    }

    for tag, acq_date, ev_vv, ev_vh, gt_mask in [
        ("cyclone_fani_20190504", "2019-05-04", fani_vv, fani_vh, fani_gt),
        ("monsoon_peak_20200828", "2020-08-28", monsoon_vv, monsoon_vh, monsoon_gt),
    ]:
        otsu_mask, otsu_thresh = otsu.detect_water_mask(ev_vv)
        otsu_m = compute_segmentation_metrics(gt_mask, otsu_mask)
        otsu_m["threshold_db"] = round(float(otsu_thresh), 3)

        chg_mask, _, chg_stats = change.detect_inundation_mask(ev_vv, dry_vv)
        chg_m = compute_segmentation_metrics(gt_mask, chg_mask)

        unet_ckpt = root / "artifacts" / "models" / "unet_flood_sar.pth"
        if unet_ckpt.exists():
            unet_mask = unet.predict_full_scene(ev_vv, ev_vh)
            unet_m = compute_segmentation_metrics(gt_mask, unet_mask)
            unet_m["checkpoint_used"] = str(unet_ckpt.name)
        else:
            unet_m = {"error": f"Checkpoint not found: {unet_ckpt}"}

        results["events"][tag] = {
            "acquisition_date": acq_date,
            "scene_shape": list(ev_vv.shape),
            "target_flood_pixels": int(np.sum(gt_mask > 0)),
            "otsu_vv": otsu_m,
            "change_detection_delta_vv": chg_m,
            "unet_zero_shot_full_scene": unet_m,
        }
        logger.info(
            "Event %s | Otsu IoU=%.4f | Change IoU=%.4f | U-Net IoU=%s",
            tag,
            otsu_m["iou"],
            chg_m["iou"],
            unet_m.get("iou", "N/A"),
        )

    if save_json:
        out_path = root / "artifacts" / "models" / "cross_event_validation_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Saved cross-event validation results to %s", out_path)

    return results


if __name__ == "__main__":
    run_cross_event_validation(save_json=True)
