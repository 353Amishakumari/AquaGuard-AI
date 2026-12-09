"""Epistemic and Aleatoric Uncertainty Estimation for Multimodal Flood Predictions.

Methodological Foundation:
In deep ensemble classification, uncertainty is quantified via information-theoretic decomposition
(Gal 2016; Kendall & Gal 2017; Smith & Gal 2018):

1. Total Predictive Uncertainty (Shannon Entropy of Ensemble Mean):
   H(p_bar) = - sum_{c in {0, 1}} p_bar_c * log2(p_bar_c + eps)
   Captures both lack of knowledge and data/boundary noise.

2. Aleatoric Uncertainty (Expected Entropy across Individual Members):
   E[H(p)] = (1/M) * sum_{m=1}^M [ - sum_{c in {0, 1}} p_{m,c} * log2(p_{m,c} + eps) ]
   Measures inherent data ambiguity, radar speckle, and label noise around decision boundaries.

3. Epistemic Uncertainty (Mutual Information between Prediction and Model Parameters):
   I(y, theta | x) = H(p_bar) - E[H(p)]
   Measures model disagreement / lack of knowledge. Vanishes when all models agree.

Scientific Note:
Ordinary ensemble variance measures spread of probabilities, which is a component of epistemic
disagreement, NOT aleatoric uncertainty. This module strictly separates the two.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger("uncertainty.uncertainty_estimator")


class UncertaintyEstimator:
    """Computes total, epistemic, and aleatoric uncertainty from ensemble probability predictions."""

    EPS = 1e-7

    @staticmethod
    def _entropy_binary(p: np.ndarray) -> np.ndarray:
        """Shannon entropy (in bits) for binary probability array p in [0, 1]."""
        p = np.clip(np.asarray(p, dtype=np.float64), UncertaintyEstimator.EPS, 1.0 - UncertaintyEstimator.EPS)
        q = np.clip(1.0 - p, UncertaintyEstimator.EPS, 1.0 - UncertaintyEstimator.EPS)
        entropy = -(p * np.log2(p) + q * np.log2(q))
        return np.asarray(entropy, dtype=np.float32)

    @classmethod
    def decompose_uncertainty(
        cls,
        member_probs: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Decomposes predictive uncertainty across M ensemble members.

        Parameters:
            member_probs: shape [M, N] where M is number of ensemble members, N is number of samples.

        Returns:
            Dictionary containing:
                - mean_prob: [N] ensemble average probability of flood
                - predictive_variance: [N] variance across members
                - ensemble_std: [N] standard deviation (disagreement)
                - total_uncertainty: [N] Shannon entropy of mean probability (bits, [0, 1])
                - aleatoric_uncertainty: [N] Average entropy of individual members (bits, [0, 1])
                - epistemic_uncertainty: [N] Mutual Information (Total - Aleatoric) (bits, [0, 1])
        """
        M, N = member_probs.shape
        if M < 2:
            raise ValueError(f"At least 2 ensemble members required for uncertainty decomposition, got {M}")

        mean_p = np.mean(member_probs, axis=0)
        variance_p = np.var(member_probs, axis=0)
        std_p = np.std(member_probs, axis=0)

        # 1. Total Uncertainty: Entropy of the ensemble mean
        total_entropy = cls._entropy_binary(mean_p)

        # 2. Aleatoric Uncertainty: Mean entropy across members
        member_entropies = np.zeros((M, N), dtype=np.float32)
        for m in range(M):
            member_entropies[m] = cls._entropy_binary(member_probs[m])
        aleatoric_entropy = np.mean(member_entropies, axis=0)

        # 3. Epistemic Uncertainty: Mutual Information (Total - Aleatoric)
        # Note: By Jensen's inequality, Total >= Aleatoric; numerical clipping ensures >= 0
        epistemic_mi = np.clip(total_entropy - aleatoric_entropy, 0.0, 1.0)

        logger.info(
            f"Uncertainty decomposed for {N} samples across {M} members: "
            f"Mean Total={total_entropy.mean():.4f}, Mean Epistemic={epistemic_mi.mean():.4f}, "
            f"Mean Aleatoric={aleatoric_entropy.mean():.4f}, Mean Std={std_p.mean():.4f}."
        )

        return {
            "mean_prob": mean_p,
            "predictive_variance": variance_p,
            "ensemble_std": std_p,
            "total_uncertainty": total_entropy,
            "aleatoric_uncertainty": aleatoric_entropy,
            "epistemic_uncertainty": epistemic_mi,
        }

    @classmethod
    def summarize_uncertainty_by_class(
        cls,
        y_true: np.ndarray,
        uncertainty_dict: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        """Compute mean uncertainty metrics stratified by actual true class (Dry vs Flood)."""
        summary = {}
        classes = {0: "Dry_Land", 1: "Inundated"}

        for c_val, c_name in classes.items():
            mask = y_true == c_val
            if not mask.any():
                continue
            summary[c_name] = {
                "count": int(mask.sum()),
                "mean_total_uncertainty": round(float(uncertainty_dict["total_uncertainty"][mask].mean()), 4),
                "mean_epistemic_uncertainty": round(float(uncertainty_dict["epistemic_uncertainty"][mask].mean()), 4),
                "mean_aleatoric_uncertainty": round(float(uncertainty_dict["aleatoric_uncertainty"][mask].mean()), 4),
                "mean_ensemble_std": round(float(uncertainty_dict["ensemble_std"][mask].mean()), 4),
                "mean_predictive_variance": round(float(uncertainty_dict["predictive_variance"][mask].mean()), 6),
            }

        return summary
