"""Multimodal Ablation Baselines: 5-configuration modality comparison.

Experiments (identical spatial CV, target labels, preprocessing, seed=42):
  1. SAR-only baseline
  2. DEM + Rainfall baseline
  3. SAR + DEM
  4. SAR + DEM + Rainfall
  5. Full multimodal (SAR + DEM + Rainfall + Landcover + Flags)

Target label provenance:
  - Source: Sentinel-1 C-Band SAR dual-pol change detection (Delta sigma0 <= -3 dB)
  - Event: Cyclone Fani 2019-05-04 vs dry baseline 2019-04-20
  - NOT model-generated: derived from physical radar measurements
  - Verified ground-truth flood pixels: 18,250 (see sar_evaluation_results.json)
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix,
)
from xgboost import XGBClassifier
from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("models.multimodal_baselines")

# ── Feature column groups ──────────────────────────────────────────────────────
SAR_FEATURES = [
    "sar_event_vv_db", "sar_event_vh_db",
    "sar_delta_vv_db", "sar_pol_ratio_event_db",
    "flag_permanent_water",
]
DEM_FEATURES = [
    "elevation_m", "slope_deg", "aspect_deg",
    "topographic_wetness_index", "curvature",
    "distance_to_drainage_m",
]
RAINFALL_FEATURES = [
    "rainfall_1day_mm", "rainfall_3day_mm",
    "antecedent_precipitation_index_7d",
]
LULC_FEATURES = [
    "landcover_class", "impervious_fraction",
    "runoff_coefficient", "flag_urban_canyon", "flag_steep_slope",
]

EXPERIMENT_CONFIGS: Dict[str, List[str]] = {
    "SAR_only":           SAR_FEATURES,
    "DEM_Rainfall":       DEM_FEATURES + RAINFALL_FEATURES,
    "SAR_DEM":            SAR_FEATURES + DEM_FEATURES,
    "SAR_DEM_Rainfall":   SAR_FEATURES + DEM_FEATURES + RAINFALL_FEATURES,
    "Full_Multimodal":    SAR_FEATURES + DEM_FEATURES + RAINFALL_FEATURES + LULC_FEATURES,
}

TARGET_COL = "observed_inundation_target"
BLOCK_COL  = "spatial_block_id"
SEED       = 42


def _xgb_model() -> XGBClassifier:
    """Shared XGBoost configuration for all experiments (identical hyperparameters)."""
    return XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def _spatial_cv_one_experiment(
    df: pd.DataFrame,
    features: List[str],
    experiment_name: str,
) -> Dict[str, Any]:
    """
    Run one ablation experiment under 4-Fold Spatial Block Cross-Validation.
    Class imbalance handled inside each fold via scale_pos_weight (XGBoost).
    No test-set information is used to fit the scaler or model.
    """
    blocks = sorted(df[BLOCK_COL].unique())
    n = len(df)
    oof_probs = np.zeros(n)
    oof_preds = np.zeros(n, dtype=int)
    fold_rows = []

    for test_block in blocks:
        train_mask = df[BLOCK_COL] != test_block
        test_mask  = df[BLOCK_COL] == test_block

        X_tr = df.loc[train_mask, features].values.astype(np.float32)
        y_tr = df.loc[train_mask, TARGET_COL].values

        X_te = df.loc[test_mask, features].values.astype(np.float32)
        y_te = df.loc[test_mask, TARGET_COL].values

        # Scaler fit on TRAIN only
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s  = scaler.transform(X_te)

        # Class-imbalance weight computed from TRAIN fold only
        n_neg = int((y_tr == 0).sum())
        n_pos = int((y_tr == 1).sum())
        spw   = n_neg / max(n_pos, 1)

        clf = _xgb_model()
        clf.set_params(scale_pos_weight=spw)
        clf.fit(X_tr_s, y_tr)

        prob = clf.predict_proba(X_te_s)[:, 1]
        pred = (prob >= 0.5).astype(int)

        oof_probs[test_mask] = prob
        oof_preds[test_mask] = pred

        fold_rows.append({
            "test_block": test_block,
            "accuracy":   round(accuracy_score(y_te, pred), 4),
            "precision":  round(precision_score(y_te, pred, zero_division=0), 4),
            "recall":     round(recall_score(y_te, pred, zero_division=0), 4),
            "f1_macro":   round(f1_score(y_te, pred, average="macro"), 4),
            "roc_auc":    round(roc_auc_score(y_te, prob), 4),
            "pr_auc":     round(average_precision_score(y_te, prob), 4),
        })
        logger.info(
            "[%s] Block=%s | Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f ROC=%.4f PR=%.4f",
            experiment_name, test_block,
            fold_rows[-1]["accuracy"], fold_rows[-1]["precision"],
            fold_rows[-1]["recall"],   fold_rows[-1]["f1_macro"],
            fold_rows[-1]["roc_auc"],  fold_rows[-1]["pr_auc"],
        )

    y_true = df[TARGET_COL].values
    cm = confusion_matrix(y_true, oof_preds)

    result = {
        "experiment":         experiment_name,
        "features_used":      features,
        "n_features":         len(features),
        "n_samples":          n,
        "accuracy":           round(accuracy_score(y_true, oof_preds), 4),
        "precision":          round(precision_score(y_true, oof_preds, zero_division=0), 4),
        "recall":             round(recall_score(y_true, oof_preds, zero_division=0), 4),
        "f1_macro":           round(f1_score(y_true, oof_preds, average="macro"), 4),
        "f1_weighted":        round(f1_score(y_true, oof_preds, average="weighted"), 4),
        "roc_auc":            round(roc_auc_score(y_true, oof_probs), 4),
        "pr_auc":             round(average_precision_score(y_true, oof_probs), 4),
        "brier_score":        round(brier_score_loss(y_true, oof_probs), 4),
        "confusion_matrix":   {"tn": int(cm[0,0]), "fp": int(cm[0,1]),
                               "fn": int(cm[1,0]), "tp": int(cm[1,1])},
        "fold_breakdown":     fold_rows,
        "oof_probs":          oof_probs.tolist(),
        "oof_preds":          oof_preds.tolist(),
    }
    logger.info(
        "[%s] OVERALL: Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f ROC=%.4f PR=%.4f Brier=%.4f",
        experiment_name, result["accuracy"], result["precision"],
        result["recall"], result["f1_macro"], result["roc_auc"],
        result["pr_auc"], result["brier_score"],
    )
    return result


def run_all_baselines(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Run all five ablation experiments on the same dataframe and return results dict."""
    logger.info("Starting multimodal ablation study: %d experiments on %d samples.",
                len(EXPERIMENT_CONFIGS), len(df))
    all_results: Dict[str, Dict[str, Any]] = {}
    for exp_name, feat_list in EXPERIMENT_CONFIGS.items():
        logger.info("=== Experiment: %s | %d features ===", exp_name, len(feat_list))
        all_results[exp_name] = _spatial_cv_one_experiment(df, feat_list, exp_name)
    return all_results


def validate_dataset(df: pd.DataFrame) -> bool:
    """Hard validation gate: fail fast if any check fails. Guards column-access checks."""
    all_ok = True

    def check(condition: bool, msg: str) -> bool:
        if not condition:
            logger.error("VALIDATION FAILED: %s", msg)
            return False
        logger.info("VALIDATION OK: %s", msg)
        return True

    all_ok &= check(df.isnull().sum().sum() == 0, "Dataset contains null values")
    all_ok &= check(len(df) >= 1000, "Dataset too small (<1000 rows)")

    # Column-existence checks (must pass before accessing column values)
    target_ok = check(TARGET_COL in df.columns, f"Target column '{TARGET_COL}' missing")
    block_ok  = check(BLOCK_COL  in df.columns, f"Block column '{BLOCK_COL}' missing")
    all_ok   &= target_ok and block_ok

    # Content checks — only run when columns exist
    if target_ok:
        all_ok &= check(
            set(df[TARGET_COL].unique()).issubset({0, 1}),
            "Target column has non-binary values",
        )
        all_ok &= check(df[TARGET_COL].sum() > 0, "No positive (flood) samples found")

    if block_ok:
        all_ok &= check(
            len(df[BLOCK_COL].unique()) == 4,
            "Expected exactly 4 spatial blocks",
        )

    return all_ok
