"""Deep Ensemble Architecture for Multimodal Urban Flood Uncertainty Quantification.

Implements Lakshminarayanan et al. (NeurIPS 2017) Deep Ensembles:
- Multiple independently initialized neural networks (M=5 members)
- Reproducible per-member random seeds
- Independent Xavier initialization and mini-batch shuffling
- Class imbalance handling within training folds via BCEWithLogitsLoss pos_weight
- Checkpointing of individual ensemble members
- Ensemble mean probability, predictive variance, and disagreement computation
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix,
)

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("uncertainty.deep_ensemble")


class FloodMLPMember(nn.Module):
    """Deep neural network member for tabular multimodal flood prediction."""

    def __init__(self, in_features: int = 19, hidden_dims: Optional[List[int]] = None, dropout: float = 0.20):
        super().__init__()
        dims = hidden_dims or [128, 64, 32]
        layers = []
        prev_dim = in_features

        for h_dim in dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.1))
            layers.append(nn.Dropout(p=dropout))
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits [Batch, 1]."""
        features = self.backbone(x)
        return self.head(features)


class DeepEnsemble:
    """Orchestrates training, inference, and uncertainty estimation for M deep neural networks."""

    DEFAULT_FEATURES = [
        # SAR Radar features
        "sar_event_vv_db", "sar_event_vh_db", "sar_delta_vv_db", "sar_pol_ratio_event_db", "flag_permanent_water",
        # Topographic Hydrology features
        "elevation_m", "slope_deg", "aspect_deg", "topographic_wetness_index", "curvature", "distance_to_drainage_m",
        # Hydrometeorological Rainfall features
        "rainfall_1day_mm", "rainfall_3day_mm", "antecedent_precipitation_index_7d",
        # Land Cover & Infiltration features
        "landcover_class", "impervious_fraction", "runoff_coefficient", "flag_urban_canyon", "flag_steep_slope",
    ]

    TARGET_COL = "observed_inundation_target"
    BLOCK_COL = "spatial_block_id"

    def __init__(
        self,
        n_members: int = 5,
        base_seed: int = 42,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 0.002,
        checkpoint_dir: Optional[Path] = None,
    ):
        self.n_members = n_members
        self.base_seed = base_seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.root = get_project_root()
        self.checkpoint_dir = checkpoint_dir or (self.root / "artifacts" / "uncertainty" / "models")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.member_seeds = [self.base_seed + i for i in range(self.n_members)]

    def _train_single_member(
        self,
        member_idx: int,
        seed: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> FloodMLPMember:
        """Train one ensemble member with independent initialization and data order."""
        torch.manual_seed(seed)
        np.random.seed(seed)

        in_dim = X_train.shape[1]
        model = FloodMLPMember(in_features=in_dim, hidden_dims=[128, 64, 32], dropout=0.20)

        # Initialize weights with Xavier normal
        for m in model.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Class imbalance handling
        n_neg = (y_train == 0).sum()
        n_pos = max((y_train == 1).sum(), 1)
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)

        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
        dataset = TensorDataset(X_t, y_t)

        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=generator)

        model.train()
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

        return model

    def evaluate_spatial_cv(
        self,
        df: pd.DataFrame,
        features: Optional[List[str]] = None,
        save_checkpoints: bool = True,
    ) -> Dict[str, Any]:
        """
        Train and evaluate the Deep Ensemble across 4-fold Spatial Block Cross-Validation.
        For each spatial holdout block:
          - Trains M independently initialized members on 3 training blocks
          - Predicts on the unseen test block
          - Collects member probabilities and computes ensemble mean, variance, and disagreement
        """
        features_to_use = features or self.DEFAULT_FEATURES
        blocks = sorted(df[self.BLOCK_COL].unique())
        n_samples = len(df)

        logger.info(
            f"Training Deep Ensemble ({self.n_members} members, {self.epochs} epochs) across {len(blocks)} spatial blocks: {blocks}."
        )

        member_oof_probs = np.zeros((self.n_members, n_samples), dtype=np.float32)
        individual_metrics = [[] for _ in range(self.n_members)]
        fold_metrics = []

        for fold_idx, test_block in enumerate(blocks):
            train_mask = df[self.BLOCK_COL] != test_block
            test_mask = df[self.BLOCK_COL] == test_block

            X_tr = df.loc[train_mask, features_to_use].values.astype(np.float32)
            y_tr = df.loc[train_mask, self.TARGET_COL].values.astype(np.int64)

            X_te = df.loc[test_mask, features_to_use].values.astype(np.float32)
            y_te = df.loc[test_mask, self.TARGET_COL].values.astype(np.int64)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            X_te_t = torch.tensor(X_te_s, dtype=torch.float32)

            for m_idx, seed in enumerate(self.member_seeds):
                member_model = self._train_single_member(
                    member_idx=m_idx,
                    seed=seed,
                    X_train=X_tr_s,
                    y_train=y_tr,
                )

                if save_checkpoints:
                    ckpt_path = self.checkpoint_dir / f"deep_ensemble_member_{m_idx}_block_{test_block}.pth"
                    torch.save(member_model.state_dict(), ckpt_path)

                member_model.eval()
                with torch.no_grad():
                    logits = member_model(X_te_t)
                    probs = torch.sigmoid(logits).squeeze(1).numpy()

                member_oof_probs[m_idx, test_mask] = probs

                # Individual member fold metrics
                pred_m = (probs >= 0.5).astype(int)
                individual_metrics[m_idx].append({
                    "test_block": test_block,
                    "accuracy": accuracy_score(y_te, pred_m),
                    "f1_macro": f1_score(y_te, pred_m, average="macro"),
                    "roc_auc": roc_auc_score(y_te, probs),
                })

            # Fold ensemble predictions
            fold_ens_probs = member_oof_probs[:, test_mask].mean(axis=0)
            fold_ens_preds = (fold_ens_probs >= 0.5).astype(int)

            f1 = f1_score(y_te, fold_ens_preds, average="macro")
            acc = accuracy_score(y_te, fold_ens_preds)
            prec = precision_score(y_te, fold_ens_preds, zero_division=0)
            rec = recall_score(y_te, fold_ens_preds, zero_division=0)
            roc = roc_auc_score(y_te, fold_ens_probs)
            pr = average_precision_score(y_te, fold_ens_probs)

            fold_metrics.append({
                "test_block": test_block,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "macro_f1": round(f1, 4),
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr, 4),
            })
            logger.info(
                f"Ensemble Fold {fold_idx+1} [Holdout {test_block}]: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, ROC={roc:.4f}"
            )

        # Overall Ensemble aggregation across all samples
        mean_probs = member_oof_probs.mean(axis=0)
        predictive_variance = member_oof_probs.var(axis=0)
        ensemble_disagreement = np.sqrt(predictive_variance)  # Standard deviation
        ensemble_preds = (mean_probs >= 0.5).astype(int)

        y_true = df[self.TARGET_COL].values
        overall_acc = accuracy_score(y_true, ensemble_preds)
        overall_prec = precision_score(y_true, ensemble_preds, zero_division=0)
        overall_rec = recall_score(y_true, ensemble_preds, zero_division=0)
        overall_f1_macro = f1_score(y_true, ensemble_preds, average="macro")
        overall_f1_weighted = f1_score(y_true, ensemble_preds, average="weighted")
        overall_roc_auc = roc_auc_score(y_true, mean_probs)
        overall_pr_auc = average_precision_score(y_true, mean_probs)
        overall_brier = brier_score_loss(y_true, mean_probs)
        cm = confusion_matrix(y_true, ensemble_preds)

        # Average member summary
        member_summaries = []
        for m_idx in range(self.n_members):
            m_probs = member_oof_probs[m_idx]
            m_preds = (m_probs >= 0.5).astype(int)
            member_summaries.append({
                "member_id": m_idx,
                "seed": self.member_seeds[m_idx],
                "accuracy": round(accuracy_score(y_true, m_preds), 4),
                "f1_macro": round(f1_score(y_true, m_preds, average="macro"), 4),
                "roc_auc": round(roc_auc_score(y_true, m_probs), 4),
                "brier_score": round(brier_score_loss(y_true, m_probs), 4),
            })

        results = {
            "model_type": "DeepEnsemble",
            "n_members": self.n_members,
            "member_seeds": self.member_seeds,
            "features_used": features_to_use,
            "n_features": len(features_to_use),
            "overall_accuracy": round(overall_acc, 4),
            "overall_precision": round(overall_prec, 4),
            "overall_recall": round(overall_rec, 4),
            "overall_f1_macro": round(overall_f1_macro, 4),
            "overall_f1_weighted": round(overall_f1_weighted, 4),
            "overall_roc_auc": round(overall_roc_auc, 4),
            "overall_pr_auc": round(overall_pr_auc, 4),
            "brier_score": round(overall_brier, 4),
            "mean_predictive_variance": round(float(predictive_variance.mean()), 6),
            "mean_disagreement": round(float(ensemble_disagreement.mean()), 6),
            "max_disagreement": round(float(ensemble_disagreement.max()), 6),
            "confusion_matrix": {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            },
            "fold_breakdown": fold_metrics,
            "member_summaries": member_summaries,
            "oof_probabilities": mean_probs,
            "oof_predictions": ensemble_preds,
            "member_probabilities": member_oof_probs,
            "predictive_variance": predictive_variance,
            "disagreement": ensemble_disagreement,
        }

        logger.info(
            f"Deep Ensemble Spatial OOF Results: Acc={overall_acc:.4f}, F1={overall_f1_macro:.4f}, ROC={overall_roc_auc:.4f}, Mean Disagreement={predictive_variance.mean():.6f}"
        )
        return results
