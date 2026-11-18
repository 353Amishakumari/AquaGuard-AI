"""Late Decision-Level & Stacking Fusion Architecture for Multimodal Flood Assessment."""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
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

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("models.late_fusion")


class LateFusionEnsemble:
    """Trains separate modality-specific expert models and fuses their predictions."""

    SAR_EXPERT_FEATURES = [
        "sar_event_vv_db",
        "sar_event_vh_db",
        "sar_delta_vv_db",
        "sar_pol_ratio_event_db",
        "flag_permanent_water",
    ]

    DEM_EXPERT_FEATURES = [
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "topographic_wetness_index",
        "curvature",
        "flag_steep_slope",
    ]

    RAIN_LULC_EXPERT_FEATURES = [
        "landcover_class",
        "impervious_fraction",
        "runoff_coefficient",
        "distance_to_drainage_m",
        "rainfall_1day_mm",
        "rainfall_3day_mm",
        "antecedent_precipitation_index_7d",
        "flag_urban_canyon",
    ]

    TARGET_COL = "observed_inundation_target"
    BLOCK_COL = "spatial_block_id"

    def __init__(self, fusion_strategy: str = "stacking", random_seed: int = 42):
        """
        fusion_strategy:
            - 'soft_voting': Simple mean of expert probabilities
            - 'weighted_voting': Weighted soft-voting (emphasizing direct SAR observations)
            - 'stacking': Logistic Regression meta-learner on out-of-fold expert probability vectors
        """
        self.fusion_strategy = fusion_strategy
        self.random_seed = random_seed
        self.root = get_project_root()

    def _get_expert_model(self):
        return XGBClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=self.random_seed,
            n_jobs=-1,
        )

    def evaluate_spatial_cv(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Train modality experts and fuse their outputs under 4-Fold Spatial Block Cross-Validation.
        """
        blocks = sorted(df[self.BLOCK_COL].unique())
        n_samples = len(df)
        logger.info(f"Running Late Fusion ({self.fusion_strategy}) across {len(blocks)} spatial blocks: {blocks}.")

        oof_sar_probs = np.zeros(n_samples)
        oof_dem_probs = np.zeros(n_samples)
        oof_rain_probs = np.zeros(n_samples)

        oof_fused_probs = np.zeros(n_samples)
        oof_fused_preds = np.zeros(n_samples)

        fold_metrics = []

        for fold_idx, test_block in enumerate(blocks):
            train_mask = df[self.BLOCK_COL] != test_block
            test_mask = df[self.BLOCK_COL] == test_block

            y_train = df.loc[train_mask, self.TARGET_COL].values
            y_test = df.loc[test_mask, self.TARGET_COL].values

            # Expert 1: SAR
            X_sar_tr = df.loc[train_mask, self.SAR_EXPERT_FEATURES].values
            X_sar_te = df.loc[test_mask, self.SAR_EXPERT_FEATURES].values
            scaler_sar = StandardScaler()
            m_sar = self._get_expert_model()
            m_sar.fit(scaler_sar.fit_transform(X_sar_tr), y_train)
            p_sar_te = m_sar.predict_proba(scaler_sar.transform(X_sar_te))[:, 1]
            p_sar_tr = m_sar.predict_proba(scaler_sar.transform(X_sar_tr))[:, 1]

            # Expert 2: DEM Hydrology
            X_dem_tr = df.loc[train_mask, self.DEM_EXPERT_FEATURES].values
            X_dem_te = df.loc[test_mask, self.DEM_EXPERT_FEATURES].values
            scaler_dem = StandardScaler()
            m_dem = self._get_expert_model()
            m_dem.fit(scaler_dem.fit_transform(X_dem_tr), y_train)
            p_dem_te = m_dem.predict_proba(scaler_dem.transform(X_dem_te))[:, 1]
            p_dem_tr = m_dem.predict_proba(scaler_dem.transform(X_dem_tr))[:, 1]

            # Expert 3: Landcover & Rainfall
            X_rain_tr = df.loc[train_mask, self.RAIN_LULC_EXPERT_FEATURES].values
            X_rain_te = df.loc[test_mask, self.RAIN_LULC_EXPERT_FEATURES].values
            scaler_rain = StandardScaler()
            m_rain = self._get_expert_model()
            m_rain.fit(scaler_rain.fit_transform(X_rain_tr), y_train)
            p_rain_te = m_rain.predict_proba(scaler_rain.transform(X_rain_te))[:, 1]
            p_rain_tr = m_rain.predict_proba(scaler_rain.transform(X_rain_tr))[:, 1]

            oof_sar_probs[test_mask] = p_sar_te
            oof_dem_probs[test_mask] = p_dem_te
            oof_rain_probs[test_mask] = p_rain_te

            # Fusion Step
            if self.fusion_strategy == "soft_voting":
                p_fused_te = (p_sar_te + p_dem_te + p_rain_te) / 3.0
            elif self.fusion_strategy == "weighted_voting":
                # Emphasize direct radar observation while anchoring with physical hydrology
                p_fused_te = 0.50 * p_sar_te + 0.30 * p_dem_te + 0.20 * p_rain_te
            elif self.fusion_strategy == "stacking":
                # Train meta-classifier on train expert probabilities
                meta_X_tr = np.column_stack([p_sar_tr, p_dem_tr, p_rain_tr])
                meta_X_te = np.column_stack([p_sar_te, p_dem_te, p_rain_te])

                meta_clf = LogisticRegression(random_state=self.random_seed)
                meta_clf.fit(meta_X_tr, y_train)
                p_fused_te = meta_clf.predict_proba(meta_X_te)[:, 1]
            else:
                raise ValueError(f"Unknown fusion strategy: {self.fusion_strategy}")

            pred_fused_te = (p_fused_te >= 0.5).astype(int)

            oof_fused_probs[test_mask] = p_fused_te
            oof_fused_preds[test_mask] = pred_fused_te

            f1 = f1_score(y_test, pred_fused_te, average="macro")
            acc = accuracy_score(y_test, pred_fused_te)
            prec = precision_score(y_test, pred_fused_te, zero_division=0)
            rec = recall_score(y_test, pred_fused_te, zero_division=0)
            roc = roc_auc_score(y_test, p_fused_te)
            pr = average_precision_score(y_test, p_fused_te)

            fold_metrics.append({
                "test_block": test_block,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "macro_f1": f1,
                "roc_auc": roc,
                "pr_auc": pr,
            })
            logger.info(f"Late Fusion Fold {fold_idx+1} [{test_block}]: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, ROC={roc:.4f}")

        # Overall OOF Metrics
        y_true = df[self.TARGET_COL].values
        overall_acc = accuracy_score(y_true, oof_fused_preds)
        overall_prec = precision_score(y_true, oof_fused_preds, zero_division=0)
        overall_rec = recall_score(y_true, oof_fused_preds, zero_division=0)
        overall_f1_macro = f1_score(y_true, oof_fused_preds, average="macro")
        overall_f1_weighted = f1_score(y_true, oof_fused_preds, average="weighted")
        overall_roc_auc = roc_auc_score(y_true, oof_fused_probs)
        overall_pr_auc = average_precision_score(y_true, oof_fused_probs)
        overall_brier = brier_score_loss(y_true, oof_fused_probs)
        cm = confusion_matrix(y_true, oof_fused_preds)

        results = {
            "fusion_type": "late_fusion",
            "strategy": self.fusion_strategy,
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
            "oof_probabilities": oof_fused_probs,
            "oof_predictions": oof_fused_preds,
            "expert_probabilities": {
                "sar": oof_sar_probs,
                "dem": oof_dem_probs,
                "rain_lulc": oof_rain_probs,
            },
        }

        logger.info(f"Late Fusion ({self.fusion_strategy}) Spatial OOF Results: Acc={overall_acc:.4f}, F1={overall_f1_macro:.4f}, ROC={overall_roc_auc:.4f}, PR-AUC={overall_pr_auc:.4f}")
        return results
