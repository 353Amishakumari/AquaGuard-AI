"""Early Feature-Level Fusion Architecture for Multimodal Urban Flood Assessment."""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("models.early_fusion")


class EarlyFusionPipeline:
    """Concatenates all modalities into a unified feature vector and trains tree models."""

    MULTIMODAL_FEATURES = [
        # SAR Radar features
        "sar_event_vv_db",
        "sar_event_vh_db",
        "sar_delta_vv_db",
        "sar_pol_ratio_event_db",
        # Topographic Hydrology features
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "topographic_wetness_index",
        "curvature",
        # Land Cover & Infiltration features
        "landcover_class",
        "impervious_fraction",
        "runoff_coefficient",
        "distance_to_drainage_m",
        # Hydrometeorological Rainfall features
        "rainfall_1day_mm",
        "rainfall_3day_mm",
        "antecedent_precipitation_index_7d",
        # Physical limitation flags
        "flag_permanent_water",
        "flag_urban_canyon",
        "flag_steep_slope",
    ]

    TARGET_COL = "observed_inundation_target"
    BLOCK_COL = "spatial_block_id"

    def __init__(self, model_type: str = "xgboost", random_seed: int = 42):
        self.model_type = model_type
        self.random_seed = random_seed
        self.root = get_project_root()

    def _get_base_classifier(self):
        if self.model_type == "xgboost":
            return XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=self.random_seed,
                n_jobs=-1,
            )
        elif self.model_type == "lightgbm":
            return LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.random_seed,
                n_jobs=-1,
                verbose=-1,
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                random_state=self.random_seed,
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def evaluate_spatial_cv(
        self,
        df: pd.DataFrame,
        features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate under strict 4-Fold Spatial Block Cross-Validation.
        Each fold trains on 3 geographical quadrants and tests on the held-out quadrant.
        """
        features_to_use = features or self.MULTIMODAL_FEATURES
        blocks = sorted(df[self.BLOCK_COL].unique())
        logger.info(f"Running Spatial Block CV across {len(blocks)} blocks: {blocks} using {len(features_to_use)} features.")

        oof_preds = np.zeros(len(df))
        oof_probs = np.zeros(len(df))
        fold_metrics = []

        for fold_idx, test_block in enumerate(blocks):
            train_mask = df[self.BLOCK_COL] != test_block
            test_mask = df[self.BLOCK_COL] == test_block

            X_train = df.loc[train_mask, features_to_use].values
            y_train = df.loc[train_mask, self.TARGET_COL].values

            X_test = df.loc[test_mask, features_to_use].values
            y_test = df.loc[test_mask, self.TARGET_COL].values

            # Fit scaler and model
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            clf = self._get_base_classifier()
            clf.fit(X_train_scaled, y_train)

            y_pred = clf.predict(X_test_scaled)
            y_prob = clf.predict_proba(X_test_scaled)[:, 1]

            oof_preds[test_mask] = y_pred
            oof_probs[test_mask] = y_prob

            f1 = f1_score(y_test, y_pred, average="macro")
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            roc = roc_auc_score(y_test, y_prob)
            pr_auc = average_precision_score(y_test, y_prob)

            fold_metrics.append({
                "test_block": test_block,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "macro_f1": f1,
                "roc_auc": roc,
                "pr_auc": pr_auc,
            })
            logger.info(f"Fold {fold_idx+1} [Holdout {test_block}]: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, ROC={roc:.4f}")

        # Overall Out-Of-Fold (OOF) Metrics
        y_true = df[self.TARGET_COL].values
        overall_acc = accuracy_score(y_true, oof_preds)
        overall_prec = precision_score(y_true, oof_preds, zero_division=0)
        overall_rec = recall_score(y_true, oof_preds, zero_division=0)
        overall_f1_macro = f1_score(y_true, oof_preds, average="macro")
        overall_f1_weighted = f1_score(y_true, oof_preds, average="weighted")
        overall_roc_auc = roc_auc_score(y_true, oof_probs)
        overall_pr_auc = average_precision_score(y_true, oof_probs)
        overall_brier = brier_score_loss(y_true, oof_probs)
        cm = confusion_matrix(y_true, oof_preds)

        results = {
            "fusion_type": "early_fusion",
            "model_type": self.model_type,
            "features_used": features_to_use,
            "overall_accuracy": round(overall_acc, 4),
            "overall_precision": round(overall_prec, 4),
            "overall_recall": round(overall_rec, 4),
            "overall_f1_macro": round(overall_f1_macro, 4),
            "overall_f1_weighted": round(overall_f1_weighted, 4),
            "overall_roc_auc": round(overall_roc_auc, 4),
            "overall_pr_auc": round(overall_pr_auc, 4),
            "brier_score": round(overall_brier, 4),
            "confusion_matrix": {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            },
            "fold_breakdown": fold_metrics,
            "oof_probabilities": oof_probs,
            "oof_predictions": oof_preds,
        }

        logger.info(f"Early Fusion ({self.model_type}) Spatial OOF Results: Acc={overall_acc:.4f}, F1={overall_f1_macro:.4f}, ROC={overall_roc_auc:.4f}, PR-AUC={overall_pr_auc:.4f}")
        return results
