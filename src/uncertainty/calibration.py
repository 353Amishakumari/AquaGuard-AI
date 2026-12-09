"""Model Calibration & Reliability Metrics for Uncertainty Quantification.

Implements standard probabilistic calibration assessment:
- Expected Calibration Error (ECE) with equal-width or quantile binning
- Maximum Calibration Error (MCE)
- Brier Score & Brier Skill Score
- Negative Log-Likelihood (NLL / Log Loss)
- Reliability curve data generation (empirical accuracy vs mean confidence)
- Cross-model calibration benchmarking
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.utils.logger import setup_logger

logger = setup_logger("uncertainty.calibration")


class ModelCalibrator:
    """Evaluates probability calibration quality and reliability across models."""

    @staticmethod
    def compute_calibration_curve(
        y_true: np.ndarray,
        probs_class1: np.ndarray,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Compute reliability diagram data: binning predicted probabilities and measuring empirical accuracy.

        Returns:
            Dictionary containing:
                - bin_confidences: mean confidence in each non-empty bin
                - bin_accuracies: empirical fraction of positive samples in each bin
                - bin_counts: number of samples in each bin
                - ece: Expected Calibration Error (sum_b (N_b / N) * |acc_b - conf_b|)
                - mce: Maximum Calibration Error (max_b |acc_b - conf_b|)
                - brier_score: mean squared difference between prob and target
                - nll: Negative Log-Likelihood
        """
        y_true = np.asarray(y_true).astype(int)
        probs = np.clip(np.asarray(probs_class1), 1e-12, 1.0 - 1e-12)

        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_indices = np.digitize(probs, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        bin_confidences = []
        bin_accuracies = []
        bin_counts = []
        total_samples = len(y_true)

        ece = 0.0
        mce = 0.0

        for b in range(n_bins):
            mask = bin_indices == b
            count = int(np.sum(mask))
            if count > 0:
                mean_conf = float(np.mean(probs[mask]))
                acc = float(np.mean(y_true[mask]))
                bin_confidences.append(round(mean_conf, 4))
                bin_accuracies.append(round(acc, 4))
                bin_counts.append(count)

                diff = abs(acc - mean_conf)
                ece += (count / total_samples) * diff
                if diff > mce:
                    mce = diff
            else:
                bin_confidences.append(round(float((bin_edges[b] + bin_edges[b+1]) / 2.0), 4))
                bin_accuracies.append(0.0)
                bin_counts.append(0)

        brier = float(brier_score_loss(y_true, probs))
        nll = float(log_loss(y_true, probs))

        return {
            "n_bins": n_bins,
            "bin_confidences": bin_confidences,
            "bin_accuracies": bin_accuracies,
            "bin_counts": bin_counts,
            "ece": round(float(ece), 4),
            "mce": round(float(mce), 4),
            "brier_score": round(brier, 4),
            "nll": round(nll, 4),
        }

    @classmethod
    def compare_models_calibration(
        cls,
        y_true: np.ndarray,
        model_predictions: Dict[str, np.ndarray],
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Compare calibration metrics across multiple models (e.g. Phase 6 baselines, Deep Ensemble).
        """
        comparison = {}
        for model_name, probs in model_predictions.items():
            cal_stats = cls.compute_calibration_curve(y_true, probs, n_bins=n_bins)
            comparison[model_name] = {
                "ece": cal_stats["ece"],
                "mce": cal_stats["mce"],
                "brier_score": cal_stats["brier_score"],
                "nll": cal_stats["nll"],
                "bin_confidences": cal_stats["bin_confidences"],
                "bin_accuracies": cal_stats["bin_accuracies"],
                "bin_counts": cal_stats["bin_counts"],
            }
            logger.info(
                f"Model [{model_name}] Calibration: ECE={cal_stats['ece']:.4f}, "
                f"Brier={cal_stats['brier_score']:.4f}, NLL={cal_stats['nll']:.4f}"
            )

        return comparison
