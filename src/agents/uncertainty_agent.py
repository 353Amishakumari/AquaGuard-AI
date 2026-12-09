"""Uncertainty Assessment Agent for AquaGuard AI (Phase 10).

Operates downstream of :class:`FloodRiskAgent` to quantify predictive
uncertainty using existing Phase 7 uncertainty quantification components:
- :class:`DeepEnsemble` & :class:`FloodMLPMember` (5-member neural ensemble)
- :class:`UncertaintyEstimator` (Shannon entropy, aleatoric entropy, epistemic MI)
- :class:`SplitConformalClassifier` (finite-sample conformal prediction sets)
- :class:`ModelCalibrator` (ECE, MCE, Brier score, NLL, reliability curve)

Scientific & Safety Principles:
- Never fabricates uncertainty scores, prediction intervals, or calibrated
  probabilities when required model/calibration inputs are unavailable.
- Never treats missing or invalid inputs as zero uncertainty; marks them as
  ``INSUFFICIENT_DATA``.
- Distinguishes raw model confidence / single-model entropy from empirically
  calibrated probabilities.
- Explicitly checks and discloses conformal exchangeability assumptions under
  spatial autocorrelation.
- Never presents historical dataset evaluations as live flood forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.uncertainty.calibration import ModelCalibrator
from src.uncertainty.conformal_prediction import SplitConformalClassifier
from src.uncertainty.uncertainty_estimator import UncertaintyEstimator
from src.utils.config_loader import get_project_root
from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("agents.uncertainty")

DEFAULT_DEEP_ENSEMBLE_FEATURES: List[str] = [
    "sar_event_vv_db",
    "sar_event_vh_db",
    "sar_delta_vv_db",
    "sar_pol_ratio_event_db",
    "flag_permanent_water",
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "topographic_wetness_index",
    "curvature",
    "distance_to_drainage_m",
    "rainfall_1day_mm",
    "rainfall_3day_mm",
    "antecedent_precipitation_index_7d",
    "landcover_class",
    "impervious_fraction",
    "runoff_coefficient",
    "flag_urban_canyon",
    "flag_steep_slope",
]


@dataclass
class UncertaintyConfig:
    """Configurable thresholds and options for Uncertainty Assessment Agent.

    Thresholds operate on normalized uncertainty scores in ``[0.0, 1.0]``
    (Shannon entropy in bits for binary flood probabilities):
    - ``[0.0, low_max)`` -> ``LOW``
    - ``[low_max, moderate_max)`` -> ``MODERATE``
    - ``[moderate_max, high_max)`` -> ``HIGH``
    - ``[high_max, 1.0]`` -> ``VERY HIGH``
    """

    low_max: float = 0.25
    moderate_max: float = 0.50
    high_max: float = 0.75
    high_uncertainty_alert_threshold: float = 0.50
    conformal_alpha: float = 0.05
    spatial_block: str = "NE_BLOCK"
    n_ensemble_members: int = 5
    calibration_bins: int = 10
    min_bin_count_for_calibration: int = 5
    enable_deep_ensemble_checkpoints: bool = True


class UncertaintyAgent:
    """Phase 10 agent for uncertainty decomposition, conformal sets, and calibration."""

    UNCERTAINTY_LEVELS = ("LOW", "MODERATE", "HIGH", "VERY HIGH")

    def __init__(self, config: Optional[UncertaintyConfig] = None) -> None:
        self.config = config or UncertaintyConfig()
        self.root = get_project_root()

    # ------------------------------------------------------------------
    # Public LangGraph entrypoint
    # ------------------------------------------------------------------
    def run(self, state: GraphState) -> GraphState:
        """Assess predictive uncertainty from ``state.flood_prediction`` and ``state.raw_inputs``.

        Preserves all pre-existing fields in ``state`` and records any unexpected
        exceptions in ``state.errors``.
        """
        try:
            # Respect upstream validation failure
            if state.validation and state.validation.get("status") == "FAILED":
                msg = "Upstream data validation failed; uncertainty assessment skipped."
                state.uncertainty = self._insufficient_data_result(
                    reason=msg,
                    warnings=list(state.validation.get("errors", [])) or [msg],
                    flood_prediction=state.flood_prediction,
                    raw_inputs=state.raw_inputs,
                )
                self._update_execution_metadata(state, state.uncertainty)
                return state

            flood_pred = state.flood_prediction
            raw = state.raw_inputs

            # If FloodRiskAgent reported INSUFFICIENT_DATA or ERROR, propagate cleanly
            if isinstance(flood_pred, dict) and (
                flood_pred.get("status") in {"INSUFFICIENT_DATA", "ERROR"}
                or flood_pred.get("risk_level") == "INSUFFICIENT_DATA"
            ):
                msg = "Upstream flood risk assessment is INSUFFICIENT_DATA/ERROR; uncertainty cannot be quantified."
                state.uncertainty = self._insufficient_data_result(
                    reason=msg,
                    warnings=list(flood_pred.get("data_limitations", [])) or [msg],
                    flood_prediction=flood_pred,
                    raw_inputs=raw,
                )
                self._update_execution_metadata(state, state.uncertainty)
                return state

            assessment = self.assess(flood_prediction=flood_pred, raw_inputs=raw)
            state.uncertainty = assessment
            self._update_execution_metadata(state, assessment)
            return state

        except Exception as exc:  # pragma: no cover - defensive guard
            err_msg = f"UncertaintyAgent unexpected error: {exc}"
            logger.exception(err_msg)
            state.errors.append(err_msg)
            state.uncertainty = {
                "status": "ERROR",
                "insufficient_data": True,
                "uncertainty_score": None,
                "uncertainty_level": "INSUFFICIENT_DATA",
                "uncertainty_type": "ERROR",
                "is_high_uncertainty": None,
                "prediction_interval": None,
                "calibrated_confidence": None,
                "uncertainty_explanation": err_msg,
                "uncertainty_warnings": [err_msg],
            }
            self._update_execution_metadata(state, state.uncertainty)
            return state

    # ------------------------------------------------------------------
    # Core assessment pipeline (usable standalone or via GraphState)
    # ------------------------------------------------------------------
    def assess(
        self,
        flood_prediction: Optional[Dict[str, Any]] = None,
        raw_inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Quantify uncertainty using Phase 7 ensemble, conformal, and calibration methods."""
        warnings: List[str] = []
        raw = raw_inputs if isinstance(raw_inputs, dict) else {}
        pred = flood_prediction if isinstance(flood_prediction, dict) else {}

        # Validate input container integrity
        if raw_inputs is not None and not isinstance(raw_inputs, dict):
            return self._insufficient_data_result(
                reason="raw_inputs must be a dictionary when provided.",
                warnings=["Invalid raw_inputs type; missing or corrupted inputs cannot be treated as zero uncertainty."],
                flood_prediction=pred,
                raw_inputs=None,
            )

        if flood_prediction is not None and not isinstance(flood_prediction, dict):
            return self._insufficient_data_result(
                reason="flood_prediction must be a dictionary when provided.",
                warnings=["Invalid flood_prediction type."],
                flood_prediction=None,
                raw_inputs=raw,
            )

        # Check provenance / historical vs live context
        observation_mode = self._detect_observation_mode(pred, raw, warnings)

        # Check satellite imagery availability note if raw inputs are present
        if raw and not raw.get("satellite_images"):
            warnings.append(
                "Satellite imagery is absent from raw_inputs; spatial radar observation noise cannot be independently verified."
            )

        # ------------------------------------------------------------------
        # 1. Obtain Ensemble Member Probabilities (direct or DeepEnsemble)
        # ------------------------------------------------------------------
        member_probs, ensemble_source = self._resolve_member_probabilities(
            pred, raw, warnings
        )

        decomposition: Optional[Dict[str, Any]] = None
        target_probs: Optional[np.ndarray] = None
        uncertainty_score: Optional[float] = None
        uncertainty_type: str = "UNAVAILABLE"

        if member_probs is not None:
            decomp_raw = UncertaintyEstimator.decompose_uncertainty(member_probs)
            target_probs = decomp_raw["mean_prob"]
            total_ent = float(np.mean(decomp_raw["total_uncertainty"]))
            aleatoric_ent = float(np.mean(decomp_raw["aleatoric_uncertainty"]))
            epistemic_mi = float(np.mean(decomp_raw["epistemic_uncertainty"]))
            pred_var = float(np.mean(decomp_raw["predictive_variance"]))
            ens_std = float(np.mean(decomp_raw["ensemble_std"]))

            uncertainty_score = round(float(np.clip(total_ent, 0.0, 1.0)), 4)
            uncertainty_type = self._classify_uncertainty_type(epistemic_mi, aleatoric_ent)
            decomposition = {
                "source": ensemble_source,
                "n_members": int(member_probs.shape[0]),
                "n_samples": int(member_probs.shape[1]),
                "mean_flood_probability": round(float(np.mean(target_probs)), 4),
                "total_uncertainty_bits": round(total_ent, 4),
                "aleatoric_uncertainty_bits": round(aleatoric_ent, 4),
                "epistemic_uncertainty_bits": round(epistemic_mi, 4),
                "predictive_variance": round(pred_var, 6),
                "ensemble_std": round(ens_std, 4),
            }

        # ------------------------------------------------------------------
        # 2. Single-model probability / FloodRiskAgent confidence fallback
        # ------------------------------------------------------------------
        raw_model_confidence: Optional[float] = None
        if target_probs is None:
            single_probs, single_conf, single_source = self._resolve_single_model_probabilities(
                pred, raw, warnings
            )
            raw_model_confidence = single_conf
            if single_probs is not None:
                target_probs = single_probs
                # Use exact Shannon entropy from UncertaintyEstimator (bits in [0, 1])
                ent = UncertaintyEstimator._entropy_binary(single_probs)
                uncertainty_score = round(float(np.clip(np.mean(ent), 0.0, 1.0)), 4)
                uncertainty_type = single_source
                warnings.append(
                    "Only single-model probability/confidence was available; epistemic model disagreement "
                    "cannot be separated from aleatoric entropy without a multi-member ensemble."
                )
        else:
            # Ensemble mean probability confidence margin (uncalibrated unless calibrated below)
            p_mean = float(np.mean(target_probs))
            raw_model_confidence = round(max(p_mean, 1.0 - p_mean), 4)

        # If we STILL have no probability or model confidence -> INSUFFICIENT_DATA
        if uncertainty_score is None:
            reason = (
                "Insufficient probabilistic model outputs or ensemble predictions to "
                "quantify uncertainty without fabrication."
            )
            warnings.append(
                "Missing model outputs or satellite/ensemble evidence must not be treated as zero uncertainty."
            )
            return self._insufficient_data_result(
                reason=reason,
                warnings=warnings,
                flood_prediction=pred,
                raw_inputs=raw,
            )

        # ------------------------------------------------------------------
        # 3. Conformal Prediction Sets (SplitConformalClassifier)
        # ------------------------------------------------------------------
        prediction_interval = self._run_conformal_prediction(
            target_probs=target_probs,
            raw_inputs=raw,
            warnings=warnings,
        )

        # ------------------------------------------------------------------
        # 4. Calibration Evaluation & Calibrated Confidence (ModelCalibrator)
        # ------------------------------------------------------------------
        calibration_metrics, calibrated_confidence = self._run_calibration(
            target_probs=target_probs,
            raw_inputs=raw,
            warnings=warnings,
        )

        # ------------------------------------------------------------------
        # 5. Categorize & Build Explanation
        # ------------------------------------------------------------------
        uncertainty_level = self._score_to_level(uncertainty_score)
        is_high_uncertainty = uncertainty_score >= self.config.high_uncertainty_alert_threshold

        # Also flag ambiguous conformal prediction sets ({0, 1} or {}) as high uncertainty
        if prediction_interval and prediction_interval.get("ambiguous_or_empty_count", 0) > 0:
            is_high_uncertainty = True
            warnings.append(
                "Conformal prediction yielded ambiguous {0, 1} or empty {} sets; treat prediction as high uncertainty."
            )

        if is_high_uncertainty:
            warnings.append(
                f"High predictive uncertainty detected (score={uncertainty_score:.4f}, level={uncertainty_level})."
            )

        explanation = self._build_explanation(
            uncertainty_score=uncertainty_score,
            uncertainty_level=uncertainty_level,
            uncertainty_type=uncertainty_type,
            decomposition=decomposition,
            prediction_interval=prediction_interval,
            calibrated_confidence=calibrated_confidence,
            raw_model_confidence=raw_model_confidence,
            observation_mode=observation_mode,
        )

        return {
            "status": "COMPLETED",
            "insufficient_data": False,
            "uncertainty_score": uncertainty_score,
            "uncertainty_level": uncertainty_level,
            "uncertainty_type": uncertainty_type,
            "is_high_uncertainty": is_high_uncertainty,
            "decomposition": decomposition,
            "prediction_interval": prediction_interval,
            "conformal_prediction_set": (
                prediction_interval["prediction_sets"] if prediction_interval else None
            ),
            "raw_model_confidence": raw_model_confidence,
            "calibrated_confidence": calibrated_confidence,
            "calibration_metrics": calibration_metrics,
            "uncertainty_explanation": explanation,
            "uncertainty_warnings": self._dedupe(warnings),
            "observation_mode": observation_mode,
            "methodology": {
                "entropy_unit": "bits (base-2 Shannon entropy in [0, 1])",
                "thresholds": {
                    "LOW": f"[0.0, {self.config.low_max})",
                    "MODERATE": f"[{self.config.low_max}, {self.config.moderate_max})",
                    "HIGH": f"[{self.config.moderate_max}, {self.config.high_max})",
                    "VERY HIGH": f"[{self.config.high_max}, 1.0]",
                },
            },
        }

    # ------------------------------------------------------------------
    # Phase 7 Component Integrations
    # ------------------------------------------------------------------
    def _resolve_member_probabilities(
        self,
        pred: Dict[str, Any],
        raw: Dict[str, Any],
        warnings: List[str],
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Extract or compute [M, N] ensemble member probabilities."""
        unc_inputs = raw.get("uncertainty_inputs") if isinstance(raw.get("uncertainty_inputs"), dict) else {}
        det = raw.get("flood_detection") if isinstance(raw.get("flood_detection"), dict) else {}

        candidates = [
            ("uncertainty_inputs.member_probabilities", unc_inputs.get("member_probabilities")),
            ("raw_inputs.member_probabilities", raw.get("member_probabilities")),
            ("flood_detection.member_probabilities", det.get("member_probabilities")),
            ("flood_prediction.member_probabilities", pred.get("member_probabilities")),
        ]

        for source_name, arr_like in candidates:
            if arr_like is None:
                continue
            arr = self._parse_member_probabilities(arr_like, warnings)
            if arr is not None:
                return arr, source_name

        # Try Deep Ensemble checkpoint inference if 19 tabular features are provided
        if self.config.enable_deep_ensemble_checkpoints and isinstance(raw.get("tabular_features"), dict):
            ens_arr = self._run_deep_ensemble_checkpoints(raw["tabular_features"], raw, warnings)
            if ens_arr is not None:
                return ens_arr, "DeepEnsemble_checkpoints"

        return None, None

    def _run_deep_ensemble_checkpoints(
        self,
        tabular_features: Dict[str, Any],
        raw: Dict[str, Any],
        warnings: List[str],
    ) -> Optional[np.ndarray]:
        """Run saved Phase 7 FloodMLPMember checkpoints when 19 multimodal features exist."""
        missing = [c for c in DEFAULT_DEEP_ENSEMBLE_FEATURES if c not in tabular_features]
        if missing:
            warnings.append(
                f"Deep Ensemble checkpoint inference skipped: missing tabular_features columns {missing[:5]}."
            )
            return None

        try:
            import torch
            from src.uncertainty.deep_ensemble import DeepEnsemble, FloodMLPMember
        except ImportError as exc:
            warnings.append(f"PyTorch / DeepEnsemble unavailable ({exc}); checkpoint inference skipped.")
            return None

        feature_names = getattr(DeepEnsemble, "DEFAULT_FEATURES", DEFAULT_DEEP_ENSEMBLE_FEATURES)
        try:
            row_vals = [float(tabular_features[c]) for c in feature_names]
            if any(not np.isfinite(v) for v in row_vals):
                warnings.append("Deep Ensemble tabular_features contains non-finite values.")
                return None
        except Exception:
            warnings.append("Deep Ensemble tabular_features contains non-numeric values.")
            return None

        ckpt_dir = self.root / "artifacts" / "uncertainty" / "models"
        ckpt_paths = [
            ckpt_dir / f"deep_ensemble_member_{m}_block_{self.config.spatial_block}.pth"
            for m in range(self.config.n_ensemble_members)
        ]
        if not all(p.exists() for p in ckpt_paths):
            warnings.append(
                f"Deep Ensemble checkpoints not found for block '{self.config.spatial_block}' in {ckpt_dir}."
            )
            return None

        # Fit scaler on reference dataset (excluding target) if provided or available on disk
        scaler = raw.get("feature_scaler")
        if scaler is None:
            fusion_csv = self.root / "data" / "processed" / "bhubaneswar_multimodal_fusion_dataset.csv"
            if not fusion_csv.exists():
                warnings.append(
                    "Deep Ensemble feature scaler not provided and reference dataset CSV not found; checkpoint inference skipped."
                )
                return None
            df_ref = pd.read_csv(fusion_csv)
            train_df = df_ref[df_ref["spatial_block_id"] != self.config.spatial_block]
            scaler = StandardScaler().fit(train_df[feature_names].values.astype(np.float32))

        X_in = scaler.transform(np.array([row_vals], dtype=np.float32))
        X_t = torch.tensor(X_in, dtype=torch.float32)

        member_probs_list: List[np.ndarray] = []
        for p in ckpt_paths:
            model = FloodMLPMember(in_features=len(feature_names))
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            model.eval()
            with torch.no_grad():
                logits = model(X_t)
                prob = torch.sigmoid(logits).squeeze(1).numpy()
            member_probs_list.append(prob)

        return np.vstack(member_probs_list).astype(np.float32)

    def _resolve_single_model_probabilities(
        self,
        pred: Dict[str, Any],
        raw: Dict[str, Any],
        warnings: List[str],
    ) -> Tuple[Optional[np.ndarray], Optional[float], str]:
        """Extract single-model probability / confidence from FloodRiskAgent or raw inputs."""
        det = raw.get("flood_detection")
        if not isinstance(det, dict):
            det = raw.get("model_outputs") if isinstance(raw.get("model_outputs"), dict) else {}

        # 1. Explicit flood probability from flood_detection
        if "flood_probability" in det and det["flood_probability"] is not None:
            prob = self._to_valid_prob(det["flood_probability"])
            if prob is None:
                warnings.append("Invalid flood_detection.flood_probability (must be finite in [0, 1]).")
                return None, None, "INVALID"
            conf = max(prob, 1.0 - prob)
            return np.array([prob], dtype=np.float32), round(conf, 4), "PREDICTIVE_ENTROPY_SINGLE_MODEL"

        # 2. Class probabilities from flood_detection (multiclass or binary)
        if "probabilities" in det and det["probabilities"] is not None:
            try:
                raw_probs = det["probabilities"]
                if isinstance(raw_probs, dict):
                    arr = np.asarray(list(raw_probs.values()), dtype=np.float64)
                else:
                    arr = np.asarray(raw_probs, dtype=np.float64).flatten()
                if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
                    raise ValueError("Invalid class probabilities")
                s = float(arr.sum())
                if s <= 0:
                    raise ValueError("Zero probability sum")
                arr = arr / s
                if arr.size == 2:
                    p1 = float(arr[1])
                    return (
                        np.array([p1], dtype=np.float32),
                        round(float(np.max(arr)), 4),
                        "PREDICTIVE_ENTROPY_SINGLE_MODEL",
                    )
                # Multi-class: treat high/very-high sum as binary proxy & note multiclass entropy
                p_high = float(np.sum(arr[len(arr) // 2 :]))
                return (
                    np.array([p_high], dtype=np.float32),
                    round(float(np.max(arr)), 4),
                    "PREDICTIVE_ENTROPY_MULTICLASS_MODEL",
                )
            except Exception:
                warnings.append("Invalid probabilities array in flood_detection.")
                return None, None, "INVALID"

        # 3. Upstream FloodRiskAgent confidence_score (when backed by model or dual-date SAR)
        if pred.get("confidence_score") is not None:
            conf = self._to_valid_prob(pred["confidence_score"])
            if conf is not None:
                return (
                    np.array([conf], dtype=np.float32),
                    round(conf, 4),
                    "SHANNON_ENTROPY_FROM_MODEL_CONFIDENCE",
                )

        # 4. Explicit confidence in flood_detection
        for key in ("confidence", "confidence_score"):
            if key in det and det[key] is not None:
                conf = self._to_valid_prob(det[key])
                if conf is not None:
                    return (
                        np.array([conf], dtype=np.float32),
                        round(conf, 4),
                        "SHANNON_ENTROPY_FROM_MODEL_CONFIDENCE",
                    )

        return None, None, "UNAVAILABLE"

    def _run_conformal_prediction(
        self,
        target_probs: np.ndarray,
        raw_inputs: Dict[str, Any],
        warnings: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Run SplitConformalClassifier when calibration data (n >= 10) is supplied."""
        unc_inputs = raw_inputs.get("uncertainty_inputs") if isinstance(raw_inputs.get("uncertainty_inputs"), dict) else {}
        cal_data = raw_inputs.get("calibration_data") or unc_inputs.get("calibration_data")
        if not isinstance(cal_data, dict):
            warnings.append(
                "Conformal prediction sets skipped: no held-out calibration dataset (calibration_data) provided."
            )
            return None

        cal_probs_raw = cal_data.get("probs")
        cal_y_raw = cal_data.get("y_true")
        if cal_probs_raw is None or cal_y_raw is None:
            warnings.append("Conformal prediction skipped: calibration_data requires both 'probs' and 'y_true'.")
            return None

        try:
            cal_probs = np.asarray(cal_probs_raw, dtype=np.float64).flatten()
            cal_y = np.asarray(cal_y_raw, dtype=int).flatten()
            if cal_probs.shape != cal_y.shape or not np.all(np.isfinite(cal_probs)):
                raise ValueError("Shape mismatch or non-finite calibration probabilities")
            if not set(np.unique(cal_y)).issubset({0, 1}):
                raise ValueError("Calibration labels must be binary {0, 1}")

            alpha = float(cal_data.get("alpha", self.config.conformal_alpha))
            alphas = sorted(list({0.10, 0.05, 0.01, alpha}))
            conformal = SplitConformalClassifier(alphas=alphas)
            conformal.calibrate(cal_probs, cal_y)
            sets = conformal.predict_sets(target_probs, alpha=alpha)
        except Exception as exc:
            warnings.append(f"Conformal prediction skipped due to calibration error: {exc}")
            return None

        label_map = {
            (): "Empty / Anomaly {}",
            (0,): "Confidently Dry {0}",
            (1,): "Confidently Flooded {1}",
            (0, 1): "Uncertain / Ambiguous {0, 1}",
        }
        interpreted = [label_map.get(tuple(s), str(s)) for s in sets]
        ambiguous_or_empty = sum(1 for s in sets if len(s) != 1)

        q_hat = conformal.quantiles[alpha]
        result: Dict[str, Any] = {
            "method": "SplitConformalClassifier",
            "alpha": alpha,
            "nominal_coverage_pct": round((1.0 - alpha) * 100.0, 1),
            "n_calibration": conformal.n_calibration,
            "quantile_q_hat": round(float(q_hat), 4),
            "probability_threshold": round(float(1.0 - q_hat), 4),
            "prediction_sets": sets,
            "interpreted_sets": interpreted,
            "ambiguous_or_empty_count": ambiguous_or_empty,
            "exchangeability_assumption_verified": bool(cal_data.get("exchangeable_iid", False)),
        }

        if not result["exchangeability_assumption_verified"]:
            warnings.append(
                "Conformal coverage guarantee (1 - alpha) requires i.i.d. exchangeability; "
                "spatial autocorrelation across urban wards can reduce empirical coverage."
            )

        # Optional empirical test evaluation if ground-truth labels for test samples are supplied
        test_y_raw = cal_data.get("test_y_true")
        if test_y_raw is not None:
            try:
                test_y = np.asarray(test_y_raw, dtype=int).flatten()
                if test_y.shape == target_probs.shape:
                    result["test_evaluation"] = conformal.evaluate_test(target_probs, test_y)
            except Exception as exc:
                warnings.append(f"Conformal test evaluation skipped: {exc}")

        return result

    def _run_calibration(
        self,
        target_probs: np.ndarray,
        raw_inputs: Dict[str, Any],
        warnings: List[str],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        """Evaluate probability calibration with ModelCalibrator if ground-truth data exists."""
        unc_inputs = raw_inputs.get("uncertainty_inputs") if isinstance(raw_inputs.get("uncertainty_inputs"), dict) else {}
        cal_data = raw_inputs.get("calibration_data") or unc_inputs.get("calibration_data")
        if not isinstance(cal_data, dict):
            warnings.append(
                "Calibration curve unavailable (no calibration_data); reported confidence is uncalibrated."
            )
            return None, None

        cal_probs_raw = cal_data.get("probs")
        cal_y_raw = cal_data.get("y_true")
        if cal_probs_raw is None or cal_y_raw is None:
            warnings.append(
                "Calibration curve unavailable (missing probs/y_true); reported confidence is uncalibrated."
            )
            return None, None

        try:
            cal_probs = np.asarray(cal_probs_raw, dtype=np.float64).flatten()
            cal_y = np.asarray(cal_y_raw, dtype=int).flatten()
            if cal_probs.shape != cal_y.shape or len(cal_y) < 2 or not np.all(np.isfinite(cal_probs)):
                raise ValueError("Invalid calibration arrays")
            if len(np.unique(cal_y)) < 2:
                raise ValueError("Calibration labels must contain both classes {0, 1}")

            cal_stats = ModelCalibrator.compute_calibration_curve(
                cal_y, cal_probs, n_bins=self.config.calibration_bins
            )
        except Exception as exc:
            warnings.append(f"Calibration evaluation skipped: {exc}")
            return None, None

        # Derive empirically calibrated probability for target_probs from populated reliability bin
        mean_target_p = float(np.clip(np.mean(target_probs), 0.0, 1.0))
        bin_idx = min(
            int(mean_target_p * self.config.calibration_bins),
            self.config.calibration_bins - 1,
        )
        bin_count = cal_stats["bin_counts"][bin_idx]
        calibrated_conf: Optional[float] = None
        if bin_count >= self.config.min_bin_count_for_calibration:
            emp_p1 = float(cal_stats["bin_accuracies"][bin_idx])
            calibrated_conf = round(max(emp_p1, 1.0 - emp_p1), 4)
        else:
            warnings.append(
                f"Reliability bin {bin_idx} has only {bin_count} calibration samples "
                f"(< {self.config.min_bin_count_for_calibration}); calibrated_confidence not assigned."
            )

        return cal_stats, calibrated_conf

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _parse_member_probabilities(
        self, arr_like: Any, warnings: List[str]
    ) -> Optional[np.ndarray]:
        """Validate and shape ensemble probabilities into [M, N] with M >= 2."""
        try:
            arr = np.asarray(arr_like, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
                warnings.append(
                    "member_probabilities requires at least 2 ensemble members (shape [M, N], M >= 2)."
                )
                return None
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
                warnings.append("member_probabilities must contain finite values in [0.0, 1.0].")
                return None
            return arr
        except Exception:
            warnings.append("Failed to parse member_probabilities as numeric 2D array.")
            return None

    def _detect_observation_mode(
        self,
        pred: Dict[str, Any],
        raw: Dict[str, Any],
        warnings: List[str],
    ) -> str:
        """Preserve historical vs scenario context; never mislabel historical data as live."""
        prov = pred.get("provenance") if isinstance(pred.get("provenance"), dict) else {}
        if isinstance(prov.get("observation_mode"), str):
            mode = prov["observation_mode"]
            if mode == "historical_analysis":
                warnings.append(
                    "Historical dataset evaluation; uncertainty reflects retrospective observations rather than a live forecast."
                )
            return mode

        ts = raw.get("timestamp")
        if isinstance(ts, str) and ts.strip():
            try:
                parsed = datetime.fromisoformat(ts)
                now = datetime.now(parsed.tzinfo or timezone.utc)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                if parsed < now:
                    warnings.append(
                        "Historical timestamp detected; uncertainty is retrospective and not a live flood prediction."
                    )
                    return "historical_analysis"
            except Exception:
                pass
        return "unspecified_non_realtime"

    def _classify_uncertainty_type(self, epistemic_mi: float, aleatoric_ent: float) -> str:
        """Identify dominant source of uncertainty from information-theoretic decomposition."""
        if epistemic_mi < 0.05 and aleatoric_ent < 0.05:
            return "LOW_DISAGREEMENT"
        if epistemic_mi > 0.05 and aleatoric_ent > 0.05:
            if epistemic_mi > aleatoric_ent * 1.5:
                return "EPISTEMIC"
            if aleatoric_ent > epistemic_mi * 1.5:
                return "ALEATORIC"
            return "MIXED"
        return "EPISTEMIC" if epistemic_mi >= aleatoric_ent else "ALEATORIC"

    def _score_to_level(self, score: float) -> str:
        """Map normalized uncertainty score in [0, 1] to discrete level."""
        if score < self.config.low_max:
            return "LOW"
        if score < self.config.moderate_max:
            return "MODERATE"
        if score < self.config.high_max:
            return "HIGH"
        return "VERY HIGH"

    def _build_explanation(
        self,
        uncertainty_score: float,
        uncertainty_level: str,
        uncertainty_type: str,
        decomposition: Optional[Dict[str, Any]],
        prediction_interval: Optional[Dict[str, Any]],
        calibrated_confidence: Optional[float],
        raw_model_confidence: Optional[float],
        observation_mode: str,
    ) -> str:
        """Create transparent scientific explanation of the uncertainty output."""
        parts = [
            f"Assigned uncertainty level {uncertainty_level} (score={uncertainty_score:.4f} bits, "
            f"type={uncertainty_type}) under {observation_mode} mode."
        ]
        if decomposition:
            parts.append(
                f"Ensemble ({decomposition['n_members']} members via {decomposition['source']}): "
                f"total={decomposition['total_uncertainty_bits']:.4f} bits, "
                f"epistemic MI={decomposition['epistemic_uncertainty_bits']:.4f} bits, "
                f"aleatoric={decomposition['aleatoric_uncertainty_bits']:.4f} bits, "
                f"std={decomposition['ensemble_std']:.4f}."
            )
        if prediction_interval:
            parts.append(
                f"Split conformal (alpha={prediction_interval['alpha']}, "
                f"q_hat={prediction_interval['quantile_q_hat']:.4f}): "
                f"sets={prediction_interval['interpreted_sets']}."
            )
        if calibrated_confidence is not None:
            parts.append(
                f"Empirically calibrated confidence={calibrated_confidence:.4f} "
                f"(distinct from raw confidence={raw_model_confidence})."
            )
        elif raw_model_confidence is not None:
            parts.append(
                f"Raw model confidence={raw_model_confidence:.4f} (uncalibrated)."
            )
        return " ".join(parts)

    def _insufficient_data_result(
        self,
        reason: str,
        warnings: List[str],
        flood_prediction: Optional[Dict[str, Any]],
        raw_inputs: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return explicit INSUFFICIENT_DATA result without inventing uncertainty."""
        obs_mode = self._detect_observation_mode(
            flood_prediction if isinstance(flood_prediction, dict) else {},
            raw_inputs if isinstance(raw_inputs, dict) else {},
            warnings,
        )
        return {
            "status": "INSUFFICIENT_DATA",
            "insufficient_data": True,
            "uncertainty_score": None,
            "uncertainty_level": "INSUFFICIENT_DATA",
            "uncertainty_type": "UNAVAILABLE_INSUFFICIENT_DATA",
            "is_high_uncertainty": None,
            "decomposition": None,
            "prediction_interval": None,
            "conformal_prediction_set": None,
            "raw_model_confidence": None,
            "calibrated_confidence": None,
            "calibration_metrics": None,
            "uncertainty_explanation": reason,
            "uncertainty_warnings": self._dedupe(warnings),
            "observation_mode": obs_mode,
        }

    @staticmethod
    def _to_valid_prob(val: Any) -> Optional[float]:
        """Convert scalar to finite probability in [0, 1] or return None."""
        try:
            f = float(val)
            return f if (np.isfinite(f) and 0.0 <= f <= 1.0) else None
        except Exception:
            return None

    @staticmethod
    def _dedupe(items: List[str]) -> List[str]:
        return list(dict.fromkeys(items))

    @staticmethod
    def _update_execution_metadata(state: GraphState, result: Dict[str, Any]) -> None:
        meta = dict(state.execution_metadata or {})
        meta["uncertainty_agent"] = {
            "status": result.get("status"),
            "uncertainty_level": result.get("uncertainty_level"),
            "uncertainty_score": result.get("uncertainty_score"),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta


UncertaintyAssessmentAgent = UncertaintyAgent

__all__ = [
    "UncertaintyAgent",
    "UncertaintyAssessmentAgent",
    "UncertaintyConfig",
    "DEFAULT_DEEP_ENSEMBLE_FEATURES",
]
