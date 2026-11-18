"""Master runner: Phase 6 Multimodal Feature Fusion Pipeline.

Execution order:
  1. Dataset validation gate (hard fail on any issue)
  2. Five ablation experiments under identical 4-Fold Spatial Block CV
  3. Early Fusion (joint feature vector, XGBoost)
  4. Late Fusion: soft voting, weighted voting, stacking
  5. Persist all results to artifacts/models/multimodal_evaluation_results.json
  6. Generate all visualizations
  7. Export georeferenced flood-risk GeoTIFF
  8. Append to research/experiment_log.csv
"""

import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root
from src.models.multimodal_baselines import (
    run_all_baselines, validate_dataset,
    SAR_FEATURES, DEM_FEATURES, RAINFALL_FEATURES, LULC_FEATURES,
    EXPERIMENT_CONFIGS,
)
from src.models.early_fusion import EarlyFusionPipeline
from src.models.late_fusion import LateFusionEnsemble
from src.reports.multimodal_visualizer import MultimodalVisualizer

logger = setup_logger("models.run_multimodal_pipeline")

ROOT         = get_project_root()
FUSION_CSV   = ROOT / "data" / "processed" / "bhubaneswar_multimodal_fusion_dataset.csv"
RESULTS_PATH = ROOT / "artifacts" / "models" / "multimodal_evaluation_results.json"
EXP_LOG_PATH = ROOT / "research" / "experiment_log.csv"
SEED         = 42


def _serialize_results(results: dict) -> dict:
    """Strip numpy arrays from results dict for JSON serialization."""
    out = {}
    for k, v in results.items():
        if isinstance(v, dict):
            out[k] = _serialize_results(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, list) and v and isinstance(v[0], (np.floating, np.integer)):
            out[k] = [float(x) for x in v]
        else:
            out[k] = v
    return out


def _append_experiment_log(results_summary: dict) -> None:
    """Append experiment results to the shared research/experiment_log.csv."""
    if not EXP_LOG_PATH.exists():
        return
    rows = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for exp_name, r in results_summary.items():
        acc = r.get("overall_accuracy", r.get("accuracy", ""))
        f1_m = r.get("overall_f1_macro", r.get("f1_macro", ""))
        f1_w = r.get("overall_f1_weighted", r.get("f1_weighted", ""))
        roc = r.get("overall_roc_auc", r.get("roc_auc", ""))
        rows.append({
            "date": ts,
            "experiment_id": f"PHASE6_{exp_name}",
            "question": "Multimodal_Fusion_Ablation",
            "dataset_version": "bhubaneswar_multimodal_fusion_dataset_v1",
            "split": "Spatial_Block_Holdout_4Fold",
            "method": exp_name,
            "metrics": f"acc={acc},f1={f1_m},roc={roc}",
            "result_path": str(RESULTS_PATH),
            "notes": f"n_features={r.get('n_features','')},brier={r.get('brier_score','')}",
            "timestamp": ts,
            "split_strategy": "Spatial_Block_Holdout_4Fold",
            "model_name": exp_name,
            "features_used": ";".join(r.get("features_used", [])),
            "mean_accuracy": acc,
            "std_accuracy": "",
            "mean_f1_macro": f1_m,
            "std_f1_macro": "",
            "oof_f1_weighted": f1_w,
            "oof_roc_auc_macro": roc,
            "random_seed": SEED,
        })
    new_rows_df = pd.DataFrame(rows)
    existing = pd.read_csv(EXP_LOG_PATH)
    combined = pd.concat([existing, new_rows_df], ignore_index=True)
    combined.to_csv(EXP_LOG_PATH, index=False)
    logger.info("Appended %d experiment records to %s.", len(rows), EXP_LOG_PATH)


def run_phase6() -> dict:
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("AquaGuard AI — Phase 6: Multimodal Feature Fusion Pipeline")
    logger.info("=" * 60)

    # ── Step 1: Load & Validate Dataset ───────────────────────────────────────
    logger.info("STEP 1: Loading and validating fusion dataset ...")
    if not FUSION_CSV.exists():
        logger.error("BLOCKER: Fusion dataset not found at %s. Run multimodal_alignment.py first.", FUSION_CSV)
        raise FileNotFoundError(f"Missing: {FUSION_CSV}")

    df = pd.read_csv(FUSION_CSV)
    logger.info("Loaded fusion dataset: %d rows x %d columns.", len(df), len(df.columns))

    if not validate_dataset(df):
        raise ValueError("Dataset validation failed — aborting to prevent training on invalid data.")

    # ── Step 2: Ablation Baselines ─────────────────────────────────────────────
    logger.info("STEP 2: Running 5 ablation baselines ...")
    baseline_results = run_all_baselines(df)

    # ── Step 3: Early Fusion (joint feature vector) ────────────────────────────
    logger.info("STEP 3: Running Early Fusion (XGBoost, full multimodal feature vector) ...")
    all_features = SAR_FEATURES + DEM_FEATURES + RAINFALL_FEATURES + LULC_FEATURES
    ef_pipeline = EarlyFusionPipeline(model_type="xgboost", random_seed=SEED)
    ef_result   = ef_pipeline.evaluate_spatial_cv(df, features=all_features)
    baseline_results["EarlyFusion_XGBoost"] = ef_result

    # ── Step 4: Late Fusion (3 strategies) ────────────────────────────────────
    logger.info("STEP 4a: Running Late Fusion — Soft Voting ...")
    lf_soft   = LateFusionEnsemble(fusion_strategy="soft_voting",    random_seed=SEED)
    r_soft    = lf_soft.evaluate_spatial_cv(df)
    baseline_results["LateFusion_SoftVoting"] = r_soft

    logger.info("STEP 4b: Running Late Fusion — Weighted Voting ...")
    lf_wt     = LateFusionEnsemble(fusion_strategy="weighted_voting", random_seed=SEED)
    r_wt      = lf_wt.evaluate_spatial_cv(df)
    baseline_results["LateFusion_WeightedVoting"] = r_wt

    logger.info("STEP 4c: Running Late Fusion — Stacking Meta-Learner ...")
    lf_stack  = LateFusionEnsemble(fusion_strategy="stacking",       random_seed=SEED)
    r_stack   = lf_stack.evaluate_spatial_cv(df)
    baseline_results["LateFusion_Stacking"] = r_stack

    # ── Step 5: Persist Results ────────────────────────────────────────────────
    logger.info("STEP 5: Persisting all results ...")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Build a serialisable summary (drop raw OOF probability arrays for JSON)
    results_summary = {}
    for k, v in baseline_results.items():
        entry = {kk: vv for kk, vv in v.items()
                 if kk not in ("oof_probs", "oof_probabilities", "oof_predictions", "oof_preds",
                               "expert_probabilities", "features_used")}
        entry["features_used"] = v.get("features_used", [])
        results_summary[k] = entry

    final_output = {
        "phase": "Phase 6 — Multimodal Feature Fusion",
        "event": "Cyclone Fani (2019-05-04)",
        "study_area": "Bhubaneswar Municipal Corporation, Odisha",
        "sensor": "Sentinel-1 C-Band SAR (IW GRD) + Copernicus DEM + ESA WorldCover + IMD Rainfall",
        "target_label_provenance": (
            "Sentinel-1 dual-pol change detection (Delta sigma0 <= -3 dB). "
            "NOT model-generated. Verified against 18,250 SAR flood pixels."
        ),
        "spatial_validation": "4-Fold Spatial Block CV (NW/NE/SW/SE geographic holdouts)",
        "random_seed": SEED,
        "timestamp": datetime.now().isoformat(),
        "experiments": results_summary,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(_serialize_results(final_output), f, indent=2)
    logger.info("Results saved to %s", RESULTS_PATH)

    # ── Step 6: Visualizations ─────────────────────────────────────────────────
    logger.info("STEP 6: Generating visualizations ...")
    viz = MultimodalVisualizer()
    viz.plot_architecture_diagram()
    viz.plot_feature_correlation(
        df, features=SAR_FEATURES + DEM_FEATURES + RAINFALL_FEATURES + LULC_FEATURES
    )
    viz.plot_model_comparison(baseline_results)
    viz.plot_ablation_study(baseline_results)
    viz.plot_confusion_matrices(baseline_results)

    # ── Step 7: GeoTIFF Risk Map ───────────────────────────────────────────────
    logger.info("STEP 7: Exporting georeferenced flood risk GeoTIFF ...")
    best_probs = np.array(baseline_results["Full_Multimodal"]["oof_probs"])
    viz.export_risk_geotiff(df, best_probs, experiment_name="full_multimodal")

    # Also export early fusion risk map
    ef_probs = np.array(ef_result["oof_probabilities"])
    viz.export_risk_geotiff(df, ef_probs, experiment_name="early_fusion_xgboost")

    # ── Step 8: Experiment Log ─────────────────────────────────────────────────
    logger.info("STEP 8: Appending to experiment log ...")
    _append_experiment_log(results_summary)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("Phase 6 complete in %.1f seconds.", elapsed)

    # Print summary table
    logger.info("%-30s %8s %8s %8s %8s %8s", "Experiment", "Acc", "Prec", "Rec", "F1", "ROC")
    logger.info("-" * 72)
    for exp_name, r in results_summary.items():
        acc = r.get("overall_accuracy", r.get("accuracy", 0))
        prec = r.get("overall_precision", r.get("precision", 0))
        rec = r.get("overall_recall", r.get("recall", 0))
        f1_m = r.get("overall_f1_macro", r.get("f1_macro", 0))
        roc = r.get("overall_roc_auc", r.get("roc_auc", 0))
        logger.info(
            "%-30s %8.4f %8.4f %8.4f %8.4f %8.4f",
            exp_name, acc, prec, rec, f1_m, roc,
        )

    return final_output


if __name__ == "__main__":
    run_phase6()
