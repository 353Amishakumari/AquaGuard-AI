"""Captum Gradient-Based Explainability for Deep Multimodal Flood Neural Networks.

Scientific Foundations:
Implements axiomatic attribution methods (Sundararajan et al., 2017):
1. Integrated Gradients (IG):
   Satisfies Completeness and Implementation Invariance axioms:
       IG_j(x) = (x_j - x'_j) * int_0^1 [ dF(x' + alpha(x - x')) / dx_j ] d alpha
   Approximated using Gauss-Legendre quadrature or Riemann sums.
2. Saliency Maps (Simonyan et al., 2013):
   Raw first-order gradient magnitude: |dF(x)/dx_j|.
3. Feature Ablation:
   Perturbation-based counterfactual attribution measuring output change when feature j is masked.

Scientific Caution:
Gradient attributions do not imply physical causality or guarantee that intervention
on feature x_j will yield predicted change in real-world flood propagation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
import numpy as np

from src.utils.logger import setup_logger

if TYPE_CHECKING:
    import torch.nn as nn

logger = setup_logger("explainability.captum")


class CaptumExplainer:
    """Gradient and perturbation attribution for PyTorch flood risk models."""

    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        baseline_strategy: str = "zeros",
        background_data: Optional[np.ndarray] = None,
        device: str = "cpu",
    ):
        """
        Initialize Captum Explainer.

        Args:
            model: PyTorch model instance (e.g. FloodMLPMember).
            feature_names: Names of input features.
            baseline_strategy: 'zeros' or 'mean' (using background_data).
            background_data: Reference dataset for mean/median baseline.
            device: 'cpu' or 'cuda'.
        """
        import torch
        from captum.attr import FeatureAblation, IntegratedGradients, Saliency

        self._torch = torch
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.feature_names = list(feature_names)
        self.n_features = len(self.feature_names)

        # Baseline construction
        if baseline_strategy == "mean" and background_data is not None:
            baseline_arr = np.mean(background_data, axis=0, keepdims=True)
            self.baseline_tensor = torch.tensor(baseline_arr, dtype=torch.float32, device=self.device)
        else:
            self.baseline_tensor = torch.zeros((1, self.n_features), dtype=torch.float32, device=self.device)

        # Initialize Captum attribution primitives
        self.ig = IntegratedGradients(self.model)
        self.saliency = Saliency(self.model)
        self.ablation = FeatureAblation(self.model)

    def explain_integrated_gradients(
        self,
        X: np.ndarray,
        n_steps: int = 50,
        return_convergence_delta: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Compute Integrated Gradients attributions.

        Args:
            X: Input tensor or array [N, M].
            n_steps: Number of integration steps for Riemann approximation.
            return_convergence_delta: Whether to return completeness delta.

        Returns:
            attributions: Array of shape [N, M].
            deltas (optional): Convergence deltas of shape [N].
        """
        self.model.eval()
        X_tensor = self._torch.tensor(X, dtype=self._torch.float32, device=self.device, requires_grad=True)
        baseline = self.baseline_tensor.expand(X_tensor.shape[0], -1)

        if return_convergence_delta:
            attr, delta = self.ig.attribute(
                X_tensor,
                baselines=baseline,
                n_steps=n_steps,
                return_convergence_delta=True,
            )
            return attr.detach().cpu().numpy(), delta.detach().cpu().numpy()
        else:
            attr = self.ig.attribute(X_tensor, baselines=baseline, n_steps=n_steps)
            return attr.detach().cpu().numpy()

    def explain_saliency(self, X: np.ndarray) -> np.ndarray:
        """Compute absolute first-order input gradient attributions (Saliency)."""
        self.model.eval()
        X_tensor = self._torch.tensor(X, dtype=self._torch.float32, device=self.device, requires_grad=True)
        saliency_attr = self.saliency.attribute(X_tensor, abs=True)
        return saliency_attr.detach().cpu().numpy()

    def explain_feature_ablation(self, X: np.ndarray) -> np.ndarray:
        """Compute perturbation-based Feature Ablation attributions."""
        self.model.eval()
        X_tensor = self._torch.tensor(X, dtype=self._torch.float32, device=self.device)
        baseline = self.baseline_tensor.expand(X_tensor.shape[0], -1)
        ablation_attr = self.ablation.attribute(X_tensor, baselines=baseline)
        return ablation_attr.detach().cpu().numpy()

    def evaluate_perturbation_sensitivity(
        self,
        X_sample: np.ndarray,
        noise_std: float = 0.05,
        n_perturbations: int = 20,
    ) -> Dict[str, float]:
        """
        Evaluate explanation stability under small input perturbations.
        Measures mean cosine similarity and relative L2 difference of attributions.
        """
        base_attr = self.explain_integrated_gradients(X_sample.reshape(1, -1), n_steps=30)[0]
        base_norm = np.linalg.norm(base_attr) + 1e-12

        cosine_sims = []
        l2_diffs = []

        np.random.seed(42)
        for _ in range(n_perturbations):
            noise = np.random.normal(0, noise_std, size=X_sample.shape)
            perturbed_x = X_sample + noise
            pert_attr = self.explain_integrated_gradients(perturbed_x.reshape(1, -1), n_steps=30)[0]

            # Cosine similarity
            pert_norm = np.linalg.norm(pert_attr) + 1e-12
            cos_sim = np.dot(base_attr, pert_attr) / (base_norm * pert_norm)
            cosine_sims.append(float(cos_sim))

            # Relative L2 difference
            diff = np.linalg.norm(pert_attr - base_attr) / base_norm
            l2_diffs.append(float(diff))

        return {
            "mean_attribution_stability_cosine": float(np.mean(cosine_sims)),
            "std_attribution_stability_cosine": float(np.std(cosine_sims)),
            "mean_relative_attribution_shift_l2": float(np.mean(l2_diffs)),
        }
