"""Split Conformal Prediction for Multimodal Urban Flood Assessment.

Mathematical Foundation:
Implements inductive split conformal prediction for classification (Vovk et al. 2005; Angelopoulos & Bates 2021):
Given calibration data {(x_i, y_i)}_{i=1}^n and nominal coverage level 1 - alpha:
1. Nonconformity score: s_i = 1 - p_hat(y_i | x_i)
2. Finite-sample corrected conformal quantile:
   k = ceil((n + 1) * (1 - alpha))
   q_hat = (k / n)-th empirical quantile of {s_1, ..., s_n}
3. Prediction set for test sample x:
   C(x) = { c in {0, 1} : p_hat(c | x) >= 1 - q_hat }

Possible prediction sets:
- {0}: Confidently Dry Land
- {1}: Confidently Inundated Floodwater
- {0, 1}: Uncertain / Ambiguous (both hypotheses plausible at level 1 - alpha)
- {}: Empty / Anomaly set (model rejects both hypotheses)

Spatial Exchangeability Consideration:
In urban flood modeling, spatial autocorrelation (Tobler's First Law) violates the classical
i.i.d. exchangeability assumption. We provide both global split conformal prediction and
spatial block cross-conformal prediction to quantify spatial distribution shifts.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger("uncertainty.conformal_prediction")


class SplitConformalClassifier:
    """Split Conformal Prediction for binary flood inundation classification."""

    def __init__(self, alphas: Optional[List[float]] = None):
        """
        alphas: list of significance levels, e.g. [0.10, 0.05, 0.01] corresponding
                to nominal coverage levels [90%, 95%, 99%].
        """
        self.alphas = sorted(alphas or [0.10, 0.05, 0.01])
        self.quantiles: Dict[float, float] = {}
        self.n_calibration: int = 0
        self.calibration_scores: Optional[np.ndarray] = None

    @staticmethod
    def compute_nonconformity_scores(probs_class1: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        Computes hinge nonconformity score: s_i = 1 - p(y_i | x_i).
        For binary classification:
          If y=1: s = 1 - p_1
          If y=0: s = 1 - (1 - p_1) = p_1
        """
        probs_class1 = np.clip(probs_class1, 0.0, 1.0)
        true_probs = np.where(y_true == 1, probs_class1, 1.0 - probs_class1)
        scores = 1.0 - true_probs
        return scores

    def calibrate(self, probs_class1_cal: np.ndarray, y_cal: np.ndarray) -> Dict[float, float]:
        """
        Calibrate on held-out calibration set strictly without model re-training.
        Calculates conformal quantiles using finite-sample correction.
        """
        n = len(y_cal)
        self.n_calibration = n
        if n < 10:
            raise ValueError(f"Calibration set too small: n={n}. Need at least 10 samples.")

        scores = self.compute_nonconformity_scores(probs_class1_cal, y_cal)
        self.calibration_scores = scores

        sorted_scores = np.sort(scores)
        self.quantiles = {}
        for alpha in self.alphas:
            # Finite-sample correction: k = ceil((n + 1) * (1 - alpha))
            k = int(np.ceil((n + 1) * (1.0 - alpha)))
            if k > n:
                q_val = 1.0
            else:
                q_val = float(sorted_scores[k - 1])
            self.quantiles[alpha] = q_val
            logger.info(
                f"Calibrated alpha={alpha:.2f} (Nominal {100*(1-alpha):.0f}%): "
                f"finite-sample k={k}/{n}, quantile q_hat={q_val:.4f} on n={n} samples."
            )

        return self.quantiles

    def predict_sets(
        self,
        probs_class1_test: np.ndarray,
        alpha: float = 0.05,
    ) -> List[List[int]]:
        """
        Construct prediction sets C(x) for test probabilities at significance level alpha.
        C(x) = { c in {0, 1} : p(c | x) >= 1 - q_hat }
        """
        if alpha not in self.quantiles:
            raise ValueError(f"Alpha {alpha} not calibrated. Available: {list(self.quantiles.keys())}")

        q_hat = self.quantiles[alpha]
        threshold = 1.0 - q_hat

        p1 = np.clip(probs_class1_test, 0.0, 1.0)
        p0 = 1.0 - p1

        sets = []
        for i in range(len(probs_class1_test)):
            s = []
            if p0[i] >= threshold:
                s.append(0)
            if p1[i] >= threshold:
                s.append(1)
            sets.append(s)

        return sets

    def evaluate_test(
        self,
        probs_class1_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluate empirical coverage and prediction set efficiency across all calibrated alphas.
        """
        results_by_alpha = {}
        n_test = len(y_test)

        for alpha in self.alphas:
            nom_coverage = round((1.0 - alpha) * 100, 1)
            sets = self.predict_sets(probs_class1_test, alpha=alpha)

            # Check coverage: y_test in set
            covered = np.array([y_test[i] in sets[i] for i in range(n_test)], dtype=bool)
            emp_coverage = float(np.mean(covered))

            # Set size distribution
            sizes = np.array([len(s) for s in sets])
            mean_size = float(np.mean(sizes))
            size_counts = {
                "empty_0": int((sizes == 0).sum()),
                "singleton_dry_1_0": int(sum(1 for s in sets if s == [0])),
                "singleton_flood_1_1": int(sum(1 for s in sets if s == [1])),
                "both_uncertain_2": int((sizes == 2).sum()),
            }

            results_by_alpha[f"alpha_{alpha:.2f}"] = {
                "nominal_coverage_pct": nom_coverage,
                "empirical_coverage": round(emp_coverage, 4),
                "coverage_gap": round(emp_coverage - (1.0 - alpha), 4),
                "average_set_size": round(mean_size, 4),
                "quantile_q_hat": round(self.quantiles[alpha], 4),
                "threshold_p": round(1.0 - self.quantiles[alpha], 4),
                "set_size_distribution": size_counts,
            }

            logger.info(
                f"Conformal Test Alpha={alpha:.2f} (Nominal {nom_coverage}%): "
                f"Empirical Coverage={emp_coverage*100:.2f}%, Avg Set Size={mean_size:.3f}, "
                f"Ambiguous={size_counts['both_uncertain_2']}, Empty={size_counts['empty_0']}."
            )

        return {
            "n_calibration": self.n_calibration,
            "n_test": n_test,
            "alphas_evaluated": self.alphas,
            "results_by_alpha": results_by_alpha,
        }

    @classmethod
    def evaluate_spatial_cross_conformal(
        cls,
        df: pd.DataFrame,
        probs_class1: np.ndarray,
        block_col: str = "spatial_block_id",
        target_col: str = "observed_inundation_target",
        alphas: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Spatial Cross-Conformal Evaluation:
        For each spatial block, calibrate on 1 held-out calibration block, test on another unseen block.
        Explicitly reveals spatial distribution shift and violation of exchangeability across wards.
        """
        alphas = alphas or [0.10, 0.05, 0.01]
        blocks = sorted(df[block_col].unique())
        y_all = df[target_col].values

        block_coverage_matrix = {f"alpha_{a:.2f}": {} for a in alphas}

        # Round-robin: Calibrate on Block i, test on Block (i+1)
        for i in range(len(blocks)):
            cal_block = blocks[i]
            test_block = blocks[(i + 1) % len(blocks)]

            cal_mask = df[block_col] == cal_block
            test_mask = df[block_col] == test_block

            conformal = cls(alphas=alphas)
            conformal.calibrate(probs_class1[cal_mask], y_all[cal_mask])
            res = conformal.evaluate_test(probs_class1[test_mask], y_all[test_mask])

            pair_key = f"cal_{cal_block}_test_{test_block}"
            for a in alphas:
                cov = res["results_by_alpha"][f"alpha_{a:.2f}"]["empirical_coverage"]
                block_coverage_matrix[f"alpha_{a:.2f}"][pair_key] = cov

        return {
            "method": "spatial_cross_conformal",
            "blocks_evaluated": blocks,
            "spatial_coverage_shifts": block_coverage_matrix,
        }
