"""Quantitative Evaluation Metrics for Model Explanations.

Implements rigorous diagnostic metrics for XAI (Guidotti et al., 2018; Petsiuk et al., 2018):
1. Faithfulness (Ablation Monotonicity):
   Does removing top-attributed features degrade model prediction faster than removing low-ranked features?
2. Explanation Sensitivity (Lipschitz Continuity):
   Are explanations stable under imperceptible input perturbations?
3. Cross-Method Consistency:
   Do SHAP and Integrated Gradients agree on dominant features?
"""

from typing import Dict, Any, List, Optional, Callable
import numpy as np
import scipy.stats as stats

from src.utils.logger import setup_logger

logger = setup_logger("explainability.evaluator")


class ExplanationEvaluator:
    """Diagnostic suite for evaluating faithfulness, stability, and consistency of explanations."""

    @staticmethod
    def evaluate_faithfulness_ablation(
        model_predict_fn: Callable[[np.ndarray], np.ndarray],
        X: np.ndarray,
        attributions: np.ndarray,
        baselines: Optional[np.ndarray] = None,
        top_k_steps: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate feature ablation faithfulness.
        Successively replaces the top-k most important features with baseline values (e.g. median),
        and records the mean absolute drop in predicted probability:
            Delta P_k = (1/N) * sum_i |f(x_i) - f(x_i^(masked_top_k))|

        Returns:
            Dictionary containing degradation curve and faithfulness monotonicity score.
        """
        N, M = X.shape
        steps = top_k_steps or [1, 3, 5, 10, M]
        steps = [k for k in steps if k <= M]

        # Baseline substitution values
        if baselines is None:
            baseline_vals = np.median(X, axis=0)
        else:
            baseline_vals = baselines

        base_preds = model_predict_fn(X)
        if base_preds.ndim > 1 and base_preds.shape[1] > 1:
            base_p = base_preds[:, 1]
        else:
            base_p = base_preds.flatten()

        abs_attributions = np.abs(attributions)
        # Ranks: descending order of importance for each sample
        sorted_feature_ranks = np.argsort(-abs_attributions, axis=1)

        mean_prediction_shifts = []

        for k in steps:
            X_ablated = X.copy()
            for i in range(N):
                top_k_feats = sorted_feature_ranks[i, :k]
                X_ablated[i, top_k_feats] = baseline_vals[top_k_feats]

            ablated_preds = model_predict_fn(X_ablated)
            ablated_p = ablated_preds[:, 1] if ablated_preds.ndim > 1 and ablated_preds.shape[1] > 1 else ablated_preds.flatten()

            mean_shift = float(np.mean(np.abs(base_p - ablated_p)))
            mean_prediction_shifts.append(mean_shift)

        # Monotonicity test: prediction shift should increase as more top features are ablated
        diffs = np.diff(mean_prediction_shifts)
        is_monotonic = bool(np.all(diffs >= -1e-5))
        spearman_rho, _ = stats.spearmanr(steps, mean_prediction_shifts)

        return {
            "ablation_steps_k": steps,
            "mean_prediction_shifts": mean_prediction_shifts,
            "monotonicity_fraction": float(np.mean(diffs >= -1e-5)) if len(diffs) > 0 else 1.0,
            "spearman_faithfulness_rho": float(spearman_rho),
            "is_strictly_monotonic": is_monotonic,
        }

    @staticmethod
    def evaluate_explanation_stability(
        explainer_fn: Callable[[np.ndarray], np.ndarray],
        X_sample: np.ndarray,
        noise_scales: Optional[List[float]] = None,
        n_samples_per_scale: int = 15,
    ) -> Dict[str, Any]:
        """
        Evaluate explanation stability under multiple noise scales.
        Measures Lipschitz-like continuity: ratio of attribution shift to input shift.
        """
        scales = noise_scales or [0.01, 0.05, 0.10]
        base_attr = explainer_fn(X_sample.reshape(1, -1))[0]
        base_attr_norm = np.linalg.norm(base_attr) + 1e-12

        results_by_scale = {}
        for scale in scales:
            cosines = []
            rel_diffs = []
            for _ in range(n_samples_per_scale):
                noise = np.random.normal(0, scale, size=X_sample.shape)
                perturbed_x = X_sample + noise
                pert_attr = explainer_fn(perturbed_x.reshape(1, -1))[0]

                pert_norm = np.linalg.norm(pert_attr) + 1e-12
                cos_sim = np.dot(base_attr, pert_attr) / (base_attr_norm * pert_norm)
                rel_diff = np.linalg.norm(pert_attr - base_attr) / base_attr_norm

                cosines.append(float(cos_sim))
                rel_diffs.append(float(rel_diff))

            results_by_scale[f"noise_sigma_{scale:.2f}"] = {
                "mean_cosine_similarity": float(np.mean(cosines)),
                "std_cosine_similarity": float(np.std(cosines)),
                "mean_relative_attribution_shift": float(np.mean(rel_diffs)),
            }

        return results_by_scale

    @staticmethod
    def evaluate_cross_method_consistency(
        attributions_method_a: np.ndarray,
        attributions_method_b: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """
        Compute cross-method agreement (e.g. SHAP vs Integrated Gradients).
        """
        N = attributions_method_a.shape[0]
        cos_sims = []
        rank_corrs = []

        for i in range(N):
            a_vec = attributions_method_a[i]
            b_vec = attributions_method_b[i]

            norm_a = np.linalg.norm(a_vec) + 1e-12
            norm_b = np.linalg.norm(b_vec) + 1e-12
            cos_sim = np.dot(a_vec, b_vec) / (norm_a * norm_b)
            cos_sims.append(cos_sim)

            rho, _ = stats.spearmanr(np.abs(a_vec), np.abs(b_vec))
            if not np.isnan(rho):
                rank_corrs.append(rho)

        # Global feature importance rank correlation
        mean_abs_a = np.mean(np.abs(attributions_method_a), axis=0)
        mean_abs_b = np.mean(np.abs(attributions_method_b), axis=0)
        global_rank_rho, _ = stats.spearmanr(mean_abs_a, mean_abs_b)

        return {
            "mean_sample_cosine_similarity": float(np.mean(cos_sims)),
            "std_sample_cosine_similarity": float(np.std(cos_sims)),
            "mean_sample_rank_correlation": float(np.mean(rank_corrs)) if rank_corrs else 0.0,
            "global_feature_rank_correlation": float(global_rank_rho),
        }
