"""Flood Risk Analysis Agent for AquaGuard AI (Phase 10).

Analyzes validated multimodal flood inputs (Sentinel-1 SAR VV/VH backscatter,
dry-reference change detection, DEM/slope/TWI topography, IMD rainfall forcing,
optional pre-computed model outputs, and optional exposure/vulnerability context)
to produce a scientifically defensible, transparent flood risk assessment.

Scientific & Safety Principles:
- Reuses existing project modules (``OtsuSARDetector``, ``SARChangeDetector``,
  ``SARPreprocessor``, ``RainfallDataIngestion``, ``UNetInundationPipeline``,
  ``FloodFeaturePipeline``) without duplicating logic.
- Never fabricates satellite measurements, flood area, confidence scores, or
  ground-truth labels.
- Never treats missing information as zero risk; returns ``INSUFFICIENT_DATA``
  when required evidence is absent or invalid.
- Strictly separates physical flood **hazard** from **exposure** and
  **vulnerability**.
- Reports ``confidence_score`` only when grounded in explicit model outputs
  (class probabilities, U-Net / ML confidence, or multi-method SAR consensus).
- Distinguishes historical/scenario analysis from real-time flood forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from src.data_ingestion.rainfall import RainfallDataIngestion
from src.models.otsu_detector import OtsuSARDetector
from src.models.preprocessing_pipeline import CLASS_NAMES, FEATURE_COLUMNS
from src.prediction.sar_change_detection import SARChangeDetector
from src.preprocessing.sar_preprocessing import SARPreprocessor
from src.utils.config_loader import get_project_root
from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("agents.flood_risk")


@dataclass
class RiskScoringConfig:
    """Configurable weights and thresholds for Flood Risk Analysis Agent.

    Attributes:
        hazard_weight: Weight of physical flood hazard when all 3 pillars exist.
        exposure_weight: Weight of exposure when exposure data is provided.
        vulnerability_weight: Weight of vulnerability when vulnerability data is provided.
        inundation_weight: Weight of observed/predicted inundation inside hazard.
        rainfall_weight: Weight of meteorological rainfall forcing inside hazard.
        terrain_weight: Weight of topographic susceptibility inside hazard.
        low_max: Upper exclusive threshold for LOW risk (0 <= score < 25).
        moderate_max: Upper exclusive threshold for MODERATE risk (25 <= score < 50).
        high_max: Upper exclusive threshold for HIGH risk (50 <= score < 75).
        sar_change_threshold_db: Δσ⁰ threshold (dB) for SAR change detection.
        sar_water_max_db: Absolute VV threshold (dB) for open water.
        enable_pretrained_ml: Whether to run saved tabular ML models if full
            ``tabular_features`` are supplied in ``raw_inputs``.
        enable_unet: Whether to run saved U-Net segmentation when >=64x64 SAR
            rasters are supplied and ``use_unet`` is enabled.
    """

    hazard_weight: float = 0.65
    exposure_weight: float = 0.20
    vulnerability_weight: float = 0.15

    inundation_weight: float = 0.50
    rainfall_weight: float = 0.30
    terrain_weight: float = 0.20

    low_max: float = 25.0
    moderate_max: float = 50.0
    high_max: float = 75.0

    sar_change_threshold_db: float = -3.0
    sar_water_max_db: float = -14.0

    enable_pretrained_ml: bool = True
    enable_unet: bool = False


class FloodRiskAgent:
    """Phase 10 agent for uncertainty-aware multimodal flood risk assessment."""

    RISK_LEVELS = ("LOW", "MODERATE", "HIGH", "SEVERE")

    PREPAREDNESS_ACTIONS: Dict[str, List[str]] = {
        "LOW": [
            "Maintain routine hydrometeorological and drainage monitoring.",
            "Verify stormwater outlet readiness ahead of forecasted precipitation.",
        ],
        "MODERATE": [
            "Increase monitoring frequency for low-lying drainage corridors and culverts.",
            "Issue advisory readiness notices to municipal drainage maintenance teams (decision support only).",
            "Inspect high-TWI depression zones for localized waterlogging risk.",
        ],
        "HIGH": [
            "Pre-position dewatering pumps and emergency response teams near flood-prone wards (decision support only).",
            "Activate traffic and utility contingency plans for inundated or high-risk corridors.",
            "Cross-check satellite extent against downstream uncertainty and RAG disaster SOPs.",
        ],
        "SEVERE": [
            "Prioritize immediate life-safety, shelter readiness, and evacuation route verification in coordination with OSDMA/NDMA SOPs (decision support only).",
            "Restrict access to severely inundated road segments and critical infrastructure zones.",
            "Mobilize emergency relief, medical, and dewatering assets to impacted sectors.",
        ],
        "INSUFFICIENT_DATA": [
            "Acquire or validate missing SAR, terrain, rainfall, or flood-detection inputs before issuing operational guidance.",
            "Do not treat missing observations as absence of flood hazard.",
        ],
    }

    def __init__(self, config: Optional[RiskScoringConfig] = None) -> None:
        self.config = config or RiskScoringConfig()
        self.root = get_project_root()
        self.otsu_detector = OtsuSARDetector(polarization="VV")
        self.change_detector = SARChangeDetector(
            flood_change_threshold_db=self.config.sar_change_threshold_db,
            max_water_level_db=self.config.sar_water_max_db,
        )
        self.rainfall_service = RainfallDataIngestion()

    # ------------------------------------------------------------------
    # Public LangGraph entrypoint
    # ------------------------------------------------------------------
    def run(self, state: GraphState) -> GraphState:
        """Analyze validated state inputs and populate ``state.flood_prediction``.

        Preserves all prior fields in ``state`` and never raises unhandled
        exceptions into the workflow without recording them in ``state.errors``.
        """
        try:
            # 1. Respect upstream validation failure if invoked standalone
            if state.validation and state.validation.get("status") == "FAILED":
                msg = "Upstream data validation failed; flood risk analysis skipped."
                logger.warning(msg)
                state.flood_prediction = self._insufficient_data_result(
                    reason=msg,
                    limitations=list(state.validation.get("errors", [])) or [msg],
                    raw_inputs=state.raw_inputs,
                )
                self._update_execution_metadata(state, state.flood_prediction)
                return state

            raw = state.raw_inputs
            if raw is None or not isinstance(raw, dict) or len(raw) == 0:
                msg = "No input data provided for flood risk analysis."
                state.flood_prediction = self._insufficient_data_result(
                    reason=msg,
                    limitations=[
                        "raw_inputs is empty or missing; missing observations cannot be treated as zero risk."
                    ],
                    raw_inputs=raw,
                )
                self._update_execution_metadata(state, state.flood_prediction)
                return state

            assessment = self.analyze(raw)
            state.flood_prediction = assessment
            self._update_execution_metadata(state, assessment)
            return state

        except Exception as exc:  # pragma: no cover - defensive guard
            err_msg = f"FloodRiskAgent unexpected error: {exc}"
            logger.exception(err_msg)
            state.errors.append(err_msg)
            state.flood_prediction = {
                "status": "ERROR",
                "risk_level": "INSUFFICIENT_DATA",
                "risk_score": None,
                "flood_extent": None,
                "confidence_score": None,
                "supporting_evidence": [],
                "explanation": err_msg,
                "data_limitations": [err_msg],
                "recommended_actions": list(self.PREPAREDNESS_ACTIONS["INSUFFICIENT_DATA"]),
            }
            self._update_execution_metadata(state, state.flood_prediction)
            return state

    # ------------------------------------------------------------------
    # Core analysis pipeline (usable independently or via GraphState)
    # ------------------------------------------------------------------
    def analyze(self, raw_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute transparent multimodal flood risk analysis on ``raw_inputs``."""
        limitations: List[str] = []
        evidence: List[str] = []
        invalid_issues: List[str] = []

        # 1. Analyze existing flood detection / ML model outputs if present
        detection_info = self._analyze_flood_detection_outputs(
            raw_inputs, limitations, evidence, invalid_issues
        )

        # 2. Analyze SAR satellite imagery using repo Otsu / Change Detection / U-Net
        sar_info = self._analyze_sar_imagery(
            raw_inputs, limitations, evidence, invalid_issues
        )

        # 3. Optional saved tabular ML model inference when full feature vector supplied
        ml_info = self._run_optional_tabular_model(
            raw_inputs, limitations, evidence, invalid_issues
        )

        # 4. Analyze rainfall forcing using RainfallDataIngestion
        rain_info = self._analyze_rainfall(
            raw_inputs, limitations, evidence, invalid_issues
        )

        # 5. Analyze terrain susceptibility (DEM, slope, TWI)
        terrain_info = self._analyze_terrain(
            raw_inputs, limitations, evidence, invalid_issues
        )

        # 6. Check minimum scientific sufficiency
        # We require at least one valid inundation/model signal OR (valid rainfall + valid terrain)
        # AND no fatal input corruption leaving all hazard pillars empty.
        has_inundation_or_model = any(
            x is not None and x.get("score") is not None
            for x in (detection_info, sar_info, ml_info)
        )
        has_hydro_context = (
            rain_info is not None and rain_info.get("score") is not None
        ) and (terrain_info is not None and terrain_info.get("score") is not None)

        if not has_inundation_or_model and not has_hydro_context:
            reason = (
                "Insufficient valid flood detection, SAR imagery, or combined "
                "hydrometeorological/terrain data to compute flood risk."
            )
            if invalid_issues:
                limitations.extend(invalid_issues)
            limitations.append(
                "Flood risk was not defaulted to LOW because missing/invalid data does not imply zero hazard."
            )
            return self._insufficient_data_result(
                reason=reason,
                limitations=self._dedupe(limitations),
                raw_inputs=raw_inputs,
                evidence=evidence,
            )

        if invalid_issues:
            # If user explicitly supplied corrupted inputs alongside partial data,
            # flag insufficient data when critical inputs were invalid.
            if not has_inundation_or_model:
                return self._insufficient_data_result(
                    reason="Critical flood risk inputs failed integrity validation.",
                    limitations=self._dedupe(invalid_issues + limitations),
                    raw_inputs=raw_inputs,
                    evidence=evidence,
                )
            limitations.extend(invalid_issues)

        # 7. Separate Hazard, Exposure, and Vulnerability pillars
        hazard = self._compute_hazard_pillar(
            detection_info=detection_info,
            sar_info=sar_info,
            ml_info=ml_info,
            rain_info=rain_info,
            terrain_info=terrain_info,
            limitations=limitations,
        )
        exposure = self._compute_exposure_pillar(raw_inputs, limitations, evidence)
        vulnerability = self._compute_vulnerability_pillar(raw_inputs, limitations, evidence)

        # 8. Combine assessed pillars transparently
        pillar_pairs: List[Tuple[str, float, float]] = [
            ("hazard", hazard["score"], self.config.hazard_weight)
        ]
        if exposure["assessed"] and exposure["score"] is not None:
            pillar_pairs.append(("exposure", exposure["score"], self.config.exposure_weight))
        if vulnerability["assessed"] and vulnerability["score"] is not None:
            pillar_pairs.append(
                ("vulnerability", vulnerability["score"], self.config.vulnerability_weight)
            )

        total_weight = sum(w for _, _, w in pillar_pairs)
        raw_composite = sum(score * w for _, score, w in pillar_pairs) / total_weight
        risk_score = round(float(np.clip(raw_composite, 0.0, 100.0)), 2)
        risk_level = self._score_to_risk_level(risk_score)

        # 9. Build flood extent summary (never fabricated)
        flood_extent = self._build_flood_extent_summary(detection_info, sar_info)

        # 10. Determine confidence score ONLY if supported by model outputs
        confidence_score, confidence_basis = self._derive_confidence_score(
            detection_info, sar_info, ml_info, limitations
        )

        # 11. Temporal & provenance context (historical vs real-time boundary)
        provenance = self._extract_provenance(raw_inputs, limitations)

        # 12. Human-readable explanation
        explanation = self._build_explanation(
            risk_level=risk_level,
            risk_score=risk_score,
            hazard=hazard,
            exposure=exposure,
            vulnerability=vulnerability,
            flood_extent=flood_extent,
            confidence_score=confidence_score,
            confidence_basis=confidence_basis,
            provenance=provenance,
        )

        return {
            "status": "COMPLETED",
            "risk_level": risk_level,
            "risk_score": risk_score,
            "flood_extent": flood_extent,
            "hazard_assessment": hazard,
            "exposure_assessment": exposure,
            "vulnerability_assessment": vulnerability,
            "confidence_score": confidence_score,
            "confidence_basis": confidence_basis,
            "supporting_evidence": self._dedupe(evidence),
            "explanation": explanation,
            "data_limitations": self._dedupe(limitations),
            "recommended_actions": list(self.PREPAREDNESS_ACTIONS[risk_level]),
            "provenance": provenance,
            "scoring_methodology": {
                "pillar_weights_configured": {
                    "hazard": self.config.hazard_weight,
                    "exposure": self.config.exposure_weight,
                    "vulnerability": self.config.vulnerability_weight,
                },
                "hazard_weights_configured": {
                    "inundation": self.config.inundation_weight,
                    "rainfall": self.config.rainfall_weight,
                    "terrain": self.config.terrain_weight,
                },
                "thresholds": {
                    "LOW": f"[0, {self.config.low_max})",
                    "MODERATE": f"[{self.config.low_max}, {self.config.moderate_max})",
                    "HIGH": f"[{self.config.moderate_max}, {self.config.high_max})",
                    "SEVERE": f"[{self.config.high_max}, 100]",
                },
            },
        }

    # ------------------------------------------------------------------
    # Component Analyzers
    # ------------------------------------------------------------------
    def _analyze_flood_detection_outputs(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
        invalid_issues: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Parse pre-computed flood detection or model prediction outputs."""
        det = raw_inputs.get("flood_detection")
        if det is None:
            det = raw_inputs.get("model_outputs")

        if det is None:
            limitations.append(
                "No pre-computed flood detection output provided; relying on direct sensor/hydrological analysis where available."
            )
            return None

        if not isinstance(det, dict) or len(det) == 0:
            invalid_issues.append("Provided flood_detection/model_outputs is empty or not a dictionary.")
            return None

        scores: List[float] = []
        extent_pct: Optional[float] = None
        pixel_count: Optional[int] = None
        total_pixels: Optional[int] = None
        model_conf: Optional[float] = None
        source_model = str(det.get("model_name", det.get("source", "external_flood_detection")))

        # 1. Explicit flood probability [0, 1]
        if "flood_probability" in det and det["flood_probability"] is not None:
            prob = self._to_valid_float(det["flood_probability"])
            if prob is None or not (0.0 <= prob <= 1.0):
                invalid_issues.append("flood_detection.flood_probability must be between 0.0 and 1.0.")
                return None
            scores.append(prob * 100.0)
            evidence.append(f"Model flood probability ({source_model}): {prob:.3f}.")
            # Confidence from binary probability margin if explicit confidence absent
            model_conf = max(prob, 1.0 - prob)

        # 2. Multiclass or binary class probabilities
        if "probabilities" in det and det["probabilities"] is not None:
            probs_raw = det["probabilities"]
            try:
                if isinstance(probs_raw, dict):
                    vals = [float(v) for v in probs_raw.values()]
                    if any(not np.isfinite(v) or v < 0 for v in vals) or not vals:
                        raise ValueError("Invalid probability values")
                    # Weighted severity if 4 susceptibility classes
                    if len(vals) == 4:
                        weights = [0.0, 33.33, 66.67, 100.0]
                        total_p = sum(vals) or 1.0
                        norm_p = [v / total_p for v in vals]
                        scores.append(sum(p * w for p, w in zip(norm_p, weights)))
                        model_conf = max(norm_p)
                    else:
                        model_conf = max(vals)
                else:
                    arr = np.asarray(probs_raw, dtype=np.float64).flatten()
                    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
                        raise ValueError("Invalid probability array")
                    arr_sum = float(arr.sum())
                    if arr_sum > 0:
                        arr = arr / arr_sum if arr_sum > 1.01 else arr
                    if arr.size == 4:
                        weights = np.array([0.0, 33.33, 66.67, 100.0])
                        scores.append(float(np.sum(arr * weights)))
                        model_conf = float(np.max(arr))
                    elif arr.size == 2:
                        scores.append(float(arr[1] * 100.0))
                        model_conf = float(np.max(arr))
            except Exception:
                invalid_issues.append("flood_detection.probabilities contains invalid numeric values.")
                return None

        # 3. Inundation percentage or binary mask
        if "inundated_percentage" in det and det["inundated_percentage"] is not None:
            pct = self._to_valid_float(det["inundated_percentage"])
            if pct is None or not (0.0 <= pct <= 100.0):
                invalid_issues.append("flood_detection.inundated_percentage must be in [0, 100].")
                return None
            extent_pct = pct
            scores.append(self._inundation_pct_to_score(pct))
            evidence.append(f"Reported inundation extent ({source_model}): {pct:.2f}%.")

        if "inundation_mask" in det and det["inundation_mask"] is not None:
            mask_arr = self._to_numeric_array(det["inundation_mask"])
            if mask_arr is None or mask_arr.size == 0 or not np.all(np.isfinite(mask_arr)):
                invalid_issues.append("flood_detection.inundation_mask is empty or non-finite.")
                return None
            bin_mask = (mask_arr > 0).astype(np.uint8)
            pixel_count = int(np.sum(bin_mask))
            total_pixels = int(bin_mask.size)
            extent_pct = float((pixel_count / total_pixels) * 100.0)
            scores.append(self._inundation_pct_to_score(extent_pct))
            evidence.append(
                f"Inundation mask ({source_model}): {pixel_count}/{total_pixels} pixels ({extent_pct:.2f}%)."
            )

        # 4. Explicit confidence score from upstream model
        if "confidence" in det and det["confidence"] is not None:
            conf = self._to_valid_float(det["confidence"])
            if conf is None or not (0.0 <= conf <= 1.0):
                invalid_issues.append("flood_detection.confidence must be between 0.0 and 1.0.")
                return None
            model_conf = conf
        elif "confidence_score" in det and det["confidence_score"] is not None:
            conf = self._to_valid_float(det["confidence_score"])
            if conf is None or not (0.0 <= conf <= 1.0):
                invalid_issues.append("flood_detection.confidence_score must be between 0.0 and 1.0.")
                return None
            model_conf = conf

        # 5. Optional predicted class label fallback
        if not scores and "predicted_class" in det and det["predicted_class"] is not None:
            cls_map = {"LOW": 12.5, "MODERATE": 37.5, "HIGH": 62.5, "VERY HIGH": 87.5, "SEVERE": 90.0}
            raw_cls = det["predicted_class"]
            if isinstance(raw_cls, int) and 0 <= raw_cls <= 3:
                scores.append([12.5, 37.5, 62.5, 87.5][raw_cls])
                evidence.append(f"Model predicted susceptibility class: {CLASS_NAMES[raw_cls]}.")
            elif isinstance(raw_cls, str) and raw_cls.strip().upper() in cls_map:
                scores.append(cls_map[raw_cls.strip().upper()])
                evidence.append(f"Model predicted risk class: {raw_cls.strip().upper()}.")

        if not scores:
            invalid_issues.append("flood_detection dictionary contained no recognized valid metric.")
            return None

        return {
            "score": float(np.mean(scores)),
            "inundated_percentage": extent_pct,
            "inundated_pixel_count": pixel_count,
            "total_valid_pixels": total_pixels,
            "confidence": model_conf,
            "source_model": source_model,
            "water_change_stats": det.get("water_change_stats"),
        }

    def _analyze_sar_imagery(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
        invalid_issues: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Analyze Sentinel-1 SAR VV/VH arrays and optional dry reference baseline."""
        sat = raw_inputs.get("satellite_images")
        if sat is None:
            limitations.append(
                "Sentinel-1 SAR satellite imagery not provided; direct radar inundation mapping unavailable."
            )
            return None

        if not isinstance(sat, dict) or len(sat) == 0:
            invalid_issues.append("satellite_images is empty or not a dictionary.")
            return None

        vv_raw = sat.get("VV")
        vh_raw = sat.get("VH")
        if vv_raw is None or vh_raw is None:
            invalid_issues.append("Both Sentinel-1 'VV' and 'VH' bands are required in satellite_images.")
            return None

        vv = self._to_numeric_array(vv_raw)
        vh = self._to_numeric_array(vh_raw)
        if vv is None or vh is None or vv.size == 0 or vh.size == 0:
            invalid_issues.append("Sentinel-1 VV/VH bands must be non-empty numeric arrays.")
            return None

        if vv.shape != vh.shape:
            invalid_issues.append(
                f"Sentinel-1 polarization shape mismatch: VV {vv.shape} vs VH {vh.shape}."
            )
            return None

        if not np.any(np.isfinite(vv)) or not np.any(np.isfinite(vh)):
            invalid_issues.append("Sentinel-1 VV/VH bands contain no finite values.")
            return None

        # Check for constant zero/placeholder arrays (cannot infer reliable SAR water)
        vv_finite = vv[np.isfinite(vv)]
        vh_finite = vh[np.isfinite(vh)]
        if np.all(vv_finite == 0.0) and np.all(vh_finite == 0.0):
            limitations.append(
                "SAR VV/VH arrays are uniformly 0.0 dB; radar backscatter cannot confirm open-water specular reflection."
            )
            return {
                "score": 0.0,
                "inundated_percentage": 0.0,
                "inundated_pixel_count": 0,
                "total_valid_pixels": int(vv.size),
                "water_change_stats": None,
                "detection_method": "otsu_sar_vv_zero_variance",
                "confidence": None,
                "uniform_zero_warning": True,
            }

        # Compute dual-pol VH/VV ratio using repo SARPreprocessor
        pol_ratio = SARPreprocessor.compute_dual_pol_ratio(vv, vh, units="dB")
        mean_pol_ratio = float(np.nanmean(pol_ratio))

        # Check for dry reference VV for multi-temporal change detection
        dry_vv_raw = sat.get("dry_VV", raw_inputs.get("dry_reference_vv"))
        dry_vv = self._to_numeric_array(dry_vv_raw) if dry_vv_raw is not None else None

        if dry_vv is not None:
            if dry_vv.shape != vv.shape or not np.all(np.isfinite(dry_vv)):
                limitations.append(
                    "Dry-reference VV baseline had mismatched shape or non-finite values; falling back to single-date Otsu SAR thresholding."
                )
                dry_vv = None

        if dry_vv is not None:
            inundation_mask, delta_sigma0, change_stats = self.change_detector.detect_inundation_mask(
                vv.astype(np.float32), dry_vv.astype(np.float32)
            )
            anomaly_res = self.change_detector.classify_change_anomalies(delta_sigma0)
            inundated_pct = float(change_stats["inundation_percentage"])
            pixel_count = int(change_stats["inundated_pixel_count"])
            score = self._inundation_pct_to_score(inundated_pct)

            # Also compare with Otsu for consensus confidence
            otsu_mask, otsu_thresh = self.otsu_detector.detect_water_mask(vv.astype(np.float32))
            agreement = float(np.mean(inundation_mask == otsu_mask))

            merged_stats = {
                **change_stats,
                "mean_delta_db": anomaly_res["stats"]["mean_delta_db"],
                "min_delta_db": anomaly_res["stats"]["min_delta_db"],
                "max_delta_db": anomaly_res["stats"]["max_delta_db"],
                "mean_vh_vv_ratio_db": round(mean_pol_ratio, 3),
                "otsu_threshold_db": round(float(otsu_thresh), 3),
                "otsu_change_agreement": round(agreement, 4),
            }
            evidence.append(
                f"Dual-date SAR change detection (Δσ⁰ <= {self.config.sar_change_threshold_db} dB, "
                f"VV <= {self.config.sar_water_max_db} dB): {pixel_count}/{vv.size} pixels "
                f"({inundated_pct:.2f}% inundated, mean Δσ⁰={merged_stats['mean_delta_db']:.2f} dB)."
            )
            return {
                "score": score,
                "inundated_percentage": round(inundated_pct, 4),
                "inundated_pixel_count": pixel_count,
                "total_valid_pixels": int(vv.size),
                "water_change_stats": merged_stats,
                "detection_method": "sar_dual_date_change_detection",
                "confidence": round(agreement, 4),
            }

        # Single-date SAR fallback via OtsuSARDetector
        otsu_mask, otsu_thresh = self.otsu_detector.detect_water_mask(vv.astype(np.float32))
        pixel_count = int(np.sum(otsu_mask))
        inundated_pct = float((pixel_count / vv.size) * 100.0)
        score = self._inundation_pct_to_score(inundated_pct)

        limitations.append(
            "Single-date SAR imagery only (no pre-event dry reference); cannot separate permanent water bodies or urban radar shadow from new floodwater."
        )
        evidence.append(
            f"Otsu VV thresholding (T={otsu_thresh:.2f} dB): {pixel_count}/{vv.size} low-backscatter water-like pixels ({inundated_pct:.2f}%), mean VH-VV ratio={mean_pol_ratio:.2f} dB."
        )

        # Optional U-Net segmentation if enabled and shape >= 64x64
        if self.config.enable_unet and vv.shape[0] >= 64 and vv.shape[1] >= 64:
            unet_res = self._run_optional_unet_model(vv, vh, limitations, evidence)
            if unet_res is not None:
                return unet_res

        return {
            "score": score,
            "inundated_percentage": round(inundated_pct, 4),
            "inundated_pixel_count": pixel_count,
            "total_valid_pixels": int(vv.size),
            "water_change_stats": {
                "otsu_threshold_db": round(float(otsu_thresh), 3),
                "mean_vh_vv_ratio_db": round(mean_pol_ratio, 3),
                "mean_vv_db": round(float(np.nanmean(vv_finite)), 3),
            },
            "detection_method": "otsu_sar_vv",
            "confidence": None,
        }

    def _run_optional_unet_model(
        self,
        vv: np.ndarray,
        vh: np.ndarray,
        limitations: List[str],
        evidence: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Run saved PyTorch U-Net SAR segmentation checkpoint if available."""
        ckpt_path = self.root / "artifacts" / "models" / "unet_flood_sar.pth"
        if not ckpt_path.exists():
            limitations.append(f"U-Net checkpoint not found at {ckpt_path}.")
            return None
        try:
            from src.models.unet import UNetInundationPipeline

            pipeline = UNetInundationPipeline(patch_size=64, device="cpu")
            mask = pipeline.predict_full_scene(vv.astype(np.float32), vh.astype(np.float32))
            pixel_count = int(np.sum(mask))
            inundated_pct = float((pixel_count / mask.size) * 100.0)
            evidence.append(
                f"PyTorch U-Net SAR segmentation: {pixel_count}/{mask.size} pixels ({inundated_pct:.2f}%)."
            )
            return {
                "score": self._inundation_pct_to_score(inundated_pct),
                "inundated_percentage": round(inundated_pct, 4),
                "inundated_pixel_count": pixel_count,
                "total_valid_pixels": int(mask.size),
                "water_change_stats": None,
                "detection_method": "pytorch_unet_sar",
                "confidence": None,
            }
        except Exception as exc:
            limitations.append(f"U-Net SAR inference unavailable: {exc}")
            return None

    def _run_optional_tabular_model(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
        invalid_issues: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Run Phase 4 saved susceptibility model if complete ``tabular_features`` are given."""
        if not self.config.enable_pretrained_ml:
            return None
        tab = raw_inputs.get("tabular_features")
        if tab is None:
            return None
        if not isinstance(tab, dict):
            invalid_issues.append("tabular_features must be a dictionary of named model features.")
            return None

        missing_cols = [c for c in FEATURE_COLUMNS if c not in tab]
        if missing_cols:
            limitations.append(
                f"Saved susceptibility ML model skipped: missing feature columns {missing_cols}."
            )
            return None

        scaler_path = self.root / "artifacts" / "models" / "scaler_pipeline.joblib"
        model_path = self.root / "artifacts" / "models" / "xgboost.joblib"
        if not scaler_path.exists() or not model_path.exists():
            limitations.append("Saved Phase 4 susceptibility model artifacts not found; skipping ML inference.")
            return None

        try:
            row = {col: float(tab[col]) for col in FEATURE_COLUMNS}
            if any(not np.isfinite(v) for v in row.values()):
                invalid_issues.append("tabular_features contains non-finite values.")
                return None

            df_in = pd.DataFrame([row])
            pipe = joblib.load(scaler_path)
            clf = joblib.load(model_path)
            X_scaled = pipe.transform(df_in)
            probs = clf.predict_proba(X_scaled)[0]
            pred_idx = int(np.argmax(probs))
            severity_weights = np.array([0.0, 33.33, 66.67, 100.0])
            ml_score = float(np.sum(probs * severity_weights))
            conf = float(np.max(probs))
            evidence.append(
                f"Phase 4 XGBoost susceptibility prediction: {CLASS_NAMES[pred_idx]} "
                f"(confidence={conf:.3f}, expected severity={ml_score:.1f}/100)."
            )
            return {
                "score": ml_score,
                "confidence": conf,
                "predicted_class": CLASS_NAMES[pred_idx],
                "class_probabilities": {
                    name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)
                },
            }
        except Exception as exc:
            limitations.append(f"Saved susceptibility ML inference failed: {exc}")
            return None

    def _analyze_rainfall(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
        invalid_issues: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Analyze rainfall sequence using IMD categories and 7-day API."""
        rain_raw = raw_inputs.get("rainfall")
        if rain_raw is None:
            limitations.append("Rainfall observations not provided.")
            return None

        if isinstance(rain_raw, (str, bytes)) or not hasattr(rain_raw, "__iter__"):
            invalid_issues.append("Rainfall must be a numeric sequence.")
            return None

        try:
            vals = [float(x) for x in rain_raw]
        except Exception:
            invalid_issues.append("Rainfall sequence contains non-numeric values.")
            return None

        if not vals or any(not np.isfinite(v) or v < 0.0 for v in vals):
            invalid_issues.append("Rainfall values must be non-empty, finite, and >= 0 mm.")
            return None

        latest_1d = vals[-1]
        peak_1d = max(vals)
        cum_3d = sum(vals[-3:])
        api_7d = self.rainfall_service.compute_antecedent_precipitation_index(vals)
        imd_category = self.rainfall_service.classify_imd_intensity(peak_1d)

        # Piecewise IMD 24-hr rainfall hazard curve (0-100) + antecedent saturation boost
        base_score = self._rainfall_mm_to_score(peak_1d)
        api_bonus = min(12.0, max(0.0, (api_7d - 30.0) * 0.08)) if peak_1d > 2.4 else 0.0
        rain_score = float(np.clip(base_score + api_bonus, 0.0, 100.0))

        evidence.append(
            f"IMD Rainfall classification: '{imd_category}' "
            f"(peak={peak_1d:.1f} mm, latest={latest_1d:.1f} mm, 3-day={cum_3d:.1f} mm, 7-day API={api_7d:.1f})."
        )
        return {
            "score": rain_score,
            "peak_1d_mm": round(peak_1d, 2),
            "latest_1d_mm": round(latest_1d, 2),
            "cumulative_3d_mm": round(cum_3d, 2),
            "antecedent_api_7d": round(api_7d, 2),
            "imd_category": imd_category,
        }

    def _analyze_terrain(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
        invalid_issues: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Analyze DEM elevation, slope (deg), and Topographic Wetness Index (TWI)."""
        dem_raw = raw_inputs.get("dem")
        slope_raw = raw_inputs.get("slope")
        twi_raw = raw_inputs.get("twi")

        if dem_raw is None and slope_raw is None and twi_raw is None:
            limitations.append("Terrain layers (DEM, slope, TWI) not provided.")
            return None

        sub_scores: List[float] = []
        stats: Dict[str, Any] = {}

        if dem_raw is not None:
            dem = self._to_numeric_array(dem_raw)
            if dem is None or dem.size == 0 or not np.any(np.isfinite(dem)):
                invalid_issues.append("DEM array is empty or contains no finite values.")
                return None
            mean_elev = float(np.nanmean(dem))
            # Lower elevation in Bhubaneswar floodplain (<=18m) -> higher susceptibility; >=70m -> low
            elev_score = float(np.clip((65.0 - mean_elev) / (65.0 - 15.0) * 100.0, 0.0, 100.0))
            sub_scores.append(elev_score)
            stats["mean_elevation_m"] = round(mean_elev, 2)

        if slope_raw is not None:
            slope = self._to_numeric_array(slope_raw)
            if slope is None or slope.size == 0 or not np.any(np.isfinite(slope)):
                invalid_issues.append("Slope array is empty or contains no finite values.")
                return None
            mean_slope = float(np.nanmean(slope))
            if mean_slope < 0.0:
                invalid_issues.append("Slope values cannot be negative.")
                return None
            # Flat urban terrain (<2 deg) pools water; >=12 deg drains rapidly
            slope_score = float(np.clip((10.0 - mean_slope) / 10.0 * 100.0, 0.0, 100.0))
            sub_scores.append(slope_score)
            stats["mean_slope_deg"] = round(mean_slope, 2)

        if twi_raw is not None:
            twi = self._to_numeric_array(twi_raw)
            if twi is None or twi.size == 0 or not np.any(np.isfinite(twi)):
                invalid_issues.append("TWI array is empty or contains no finite values.")
                return None
            mean_twi = float(np.nanmean(twi))
            # TWI ~4 (ridge) to >=15 (convergent valley / drainage trench)
            twi_score = float(np.clip((mean_twi - 4.0) / (15.0 - 4.0) * 100.0, 0.0, 100.0))
            sub_scores.append(twi_score)
            stats["mean_twi"] = round(mean_twi, 2)

        if not sub_scores:
            return None

        # Only note missing individual terrain sub-layers if partial
        missing_layers = [
            name for name, val in [("dem", dem_raw), ("slope", slope_raw), ("twi", twi_raw)] if val is None
        ]
        if missing_layers:
            limitations.append(f"Partial terrain inputs missing: {missing_layers}.")

        # Check if terrain arrays are all uniform zero placeholders
        if stats.get("mean_elevation_m") == 0.0 and stats.get("mean_slope_deg") == 0.0 and stats.get("mean_twi") == 0.0:
            limitations.append(
                "Terrain layers (DEM/slope/TWI) are all 0.0; verify whether inputs represent actual topographic data."
            )

        terrain_score = float(np.mean(sub_scores))
        evidence.append(
            "Terrain hydrology summary: "
            + ", ".join(f"{k}={v}" for k, v in stats.items())
            + f" (terrain susceptibility={terrain_score:.1f}/100)."
        )
        return {"score": terrain_score, **stats}

    # ------------------------------------------------------------------
    # Hazard / Exposure / Vulnerability Separation
    # ------------------------------------------------------------------
    def _compute_hazard_pillar(
        self,
        detection_info: Optional[Dict[str, Any]],
        sar_info: Optional[Dict[str, Any]],
        ml_info: Optional[Dict[str, Any]],
        rain_info: Optional[Dict[str, Any]],
        terrain_info: Optional[Dict[str, Any]],
        limitations: List[str],
    ) -> Dict[str, Any]:
        """Aggregate physical flood hazard components without treating missing data as 0."""
        inundation_signals: List[float] = []
        if detection_info and detection_info.get("score") is not None:
            inundation_signals.append(float(detection_info["score"]))
        if sar_info and sar_info.get("score") is not None and not sar_info.get("uniform_zero_warning"):
            inundation_signals.append(float(sar_info["score"]))
        if ml_info and ml_info.get("score") is not None:
            inundation_signals.append(float(ml_info["score"]))

        # If SAR was zero-variance placeholder AND no detection/ML signal exists, still include 0 with limitation
        if not inundation_signals and sar_info and sar_info.get("score") is not None:
            inundation_signals.append(float(sar_info["score"]))

        components: List[Tuple[str, float, float]] = []
        if inundation_signals:
            components.append(
                ("inundation_or_model", float(np.mean(inundation_signals)), self.config.inundation_weight)
            )
        if rain_info and rain_info.get("score") is not None:
            components.append(("rainfall_forcing", float(rain_info["score"]), self.config.rainfall_weight))
        if terrain_info and terrain_info.get("score") is not None:
            components.append(("terrain_susceptibility", float(terrain_info["score"]), self.config.terrain_weight))

        total_w = sum(w for _, _, w in components)
        hazard_score = sum(val * w for _, val, w in components) / total_w

        # If observed flood extent is severely high (>= 75), hazard cannot be diluted below HIGH/SEVERE
        if inundation_signals and max(inundation_signals) >= 75.0:
            hazard_score = max(hazard_score, max(inundation_signals) * 0.85)

        return {
            "assessed": True,
            "score": round(float(np.clip(hazard_score, 0.0, 100.0)), 2),
            "components": {name: round(val, 2) for name, val, _ in components},
        }

    def _compute_exposure_pillar(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
    ) -> Dict[str, Any]:
        """Evaluate exposure strictly from provided built-up/population/exposure inputs."""
        exp = raw_inputs.get("exposure")
        imp = raw_inputs.get("impervious_fraction")
        if exp is None and imp is None:
            limitations.append(
                "Exposure indicators (population density, built-up/impervious fraction, critical assets) were not provided; risk score reflects hazard without exposure adjustment."
            )
            return {"assessed": False, "score": None, "status": "NOT_ASSESSED", "details": {}}

        scores: List[float] = []
        details: Dict[str, Any] = {}

        if isinstance(exp, dict):
            if "score" in exp and exp["score"] is not None:
                val = self._to_valid_float(exp["score"])
                if val is not None:
                    val = float(np.clip(val, 0.0, 100.0))
                    scores.append(val)
                    details["provided_exposure_score"] = val
            if "population_density" in exp and exp["population_density"] is not None:
                pop = self._to_valid_float(exp["population_density"])
                if pop is not None and pop >= 0:
                    # Urban Bhubaneswar ~ 2,000 - 15,000+ people/km^2
                    pop_score = float(np.clip(pop / 10000.0 * 100.0, 0.0, 100.0))
                    scores.append(pop_score)
                    details["population_density_per_sqkm"] = pop
            if "built_up_fraction" in exp and exp["built_up_fraction"] is not None:
                bf = self._to_valid_float(exp["built_up_fraction"])
                if bf is not None and 0.0 <= bf <= 1.0:
                    scores.append(bf * 100.0)
                    details["built_up_fraction"] = bf

        if imp is not None:
            imp_arr = self._to_numeric_array(imp)
            if imp_arr is not None and imp_arr.size > 0 and np.any(np.isfinite(imp_arr)):
                mean_imp = float(np.clip(np.nanmean(imp_arr), 0.0, 1.0))
                scores.append(mean_imp * 100.0)
                details["mean_impervious_fraction"] = round(mean_imp, 3)

        if not scores:
            limitations.append("Exposure input was provided but contained no valid numeric indicators.")
            return {"assessed": False, "score": None, "status": "NOT_ASSESSED", "details": {}}

        exp_score = round(float(np.clip(np.mean(scores), 0.0, 100.0)), 2)
        evidence.append(f"Exposure assessment: score={exp_score:.1f}/100 ({details}).")
        return {"assessed": True, "score": exp_score, "status": "ASSESSED", "details": details}

    def _compute_vulnerability_pillar(
        self,
        raw_inputs: Dict[str, Any],
        limitations: List[str],
        evidence: List[str],
    ) -> Dict[str, Any]:
        """Evaluate vulnerability strictly from provided drainage/social/hotspot inputs."""
        vuln = raw_inputs.get("vulnerability")
        dist_drain = raw_inputs.get("distance_to_drainage_m")
        if vuln is None and dist_drain is None:
            limitations.append(
                "Vulnerability indicators (drainage capacity, socioeconomic sensitivity, critical infrastructure fragility) were not provided."
            )
            return {"assessed": False, "score": None, "status": "NOT_ASSESSED", "details": {}}

        scores: List[float] = []
        details: Dict[str, Any] = {}

        if isinstance(vuln, dict):
            if "score" in vuln and vuln["score"] is not None:
                val = self._to_valid_float(vuln["score"])
                if val is not None:
                    val = float(np.clip(val, 0.0, 100.0))
                    scores.append(val)
                    details["provided_vulnerability_score"] = val
            if "drainage_deficit" in vuln and vuln["drainage_deficit"] is not None:
                dd = self._to_valid_float(vuln["drainage_deficit"])
                if dd is not None and 0.0 <= dd <= 1.0:
                    scores.append(dd * 100.0)
                    details["drainage_deficit"] = dd
            if "social_vulnerability_index" in vuln and vuln["social_vulnerability_index"] is not None:
                svi = self._to_valid_float(vuln["social_vulnerability_index"])
                if svi is not None and 0.0 <= svi <= 1.0:
                    scores.append(svi * 100.0)
                    details["social_vulnerability_index"] = svi

        if dist_drain is not None:
            d_val = self._to_valid_float(dist_drain)
            if d_val is not None and d_val >= 0:
                # Closer to open drainage artery (<100m) increases overflow exposure/vulnerability
                d_score = float(np.clip((1500.0 - d_val) / 1500.0 * 100.0, 0.0, 100.0))
                scores.append(d_score)
                details["distance_to_drainage_m"] = d_val

        if not scores:
            limitations.append("Vulnerability input was provided but contained no valid numeric indicators.")
            return {"assessed": False, "score": None, "status": "NOT_ASSESSED", "details": {}}

        vuln_score = round(float(np.clip(np.mean(scores), 0.0, 100.0)), 2)
        evidence.append(f"Vulnerability assessment: score={vuln_score:.1f}/100 ({details}).")
        return {"assessed": True, "score": vuln_score, "status": "ASSESSED", "details": details}

    # ------------------------------------------------------------------
    # Formatting & Utility Helpers
    # ------------------------------------------------------------------
    def _build_flood_extent_summary(
        self,
        detection_info: Optional[Dict[str, Any]],
        sar_info: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Build flood extent dictionary from verified detection/SAR outputs only."""
        source = None
        if sar_info and sar_info.get("inundated_percentage") is not None:
            source = sar_info
        if detection_info and detection_info.get("inundated_percentage") is not None:
            # Prefer explicit flood detection if SAR was uniform zero placeholder
            if source is None or source.get("uniform_zero_warning"):
                source = detection_info

        if source is None:
            return None

        return {
            "inundated_percentage": source.get("inundated_percentage"),
            "inundated_pixel_count": source.get("inundated_pixel_count"),
            "total_valid_pixels": source.get("total_valid_pixels"),
            "detection_method": source.get("detection_method") or source.get("source_model"),
            "water_change_stats": source.get("water_change_stats"),
        }

    def _derive_confidence_score(
        self,
        detection_info: Optional[Dict[str, Any]],
        sar_info: Optional[Dict[str, Any]],
        ml_info: Optional[Dict[str, Any]],
        limitations: List[str],
    ) -> Tuple[Optional[float], str]:
        """Return confidence only if backed by model probabilities or SAR consensus."""
        confs: List[Tuple[str, float]] = []
        if detection_info and detection_info.get("confidence") is not None:
            confs.append(("flood_detection_model", float(detection_info["confidence"])))
        if ml_info and ml_info.get("confidence") is not None:
            confs.append(("tabular_ml_model", float(ml_info["confidence"])))
        if sar_info and sar_info.get("confidence") is not None:
            confs.append(("sar_change_otsu_agreement", float(sar_info["confidence"])))

        if not confs:
            limitations.append(
                "Model-backed confidence score unavailable: no calibrated probability outputs or dual-date SAR consensus supplied."
            )
            return None, "UNAVAILABLE_NO_MODEL_CONFIDENCE"

        mean_conf = round(float(np.clip(np.mean([c for _, c in confs]), 0.0, 1.0)), 4)
        basis = ", ".join(f"{name}={val:.4f}" for name, val in confs)
        return mean_conf, basis

    def _extract_provenance(
        self, raw_inputs: Dict[str, Any], limitations: List[str]
    ) -> Dict[str, Any]:
        """Preserve original metadata and classify historical vs scenario context."""
        meta = raw_inputs.get("metadata") if isinstance(raw_inputs.get("metadata"), dict) else {}
        ts = raw_inputs.get("timestamp")
        coords = raw_inputs.get("coordinates")
        crs = raw_inputs.get("crs")

        observation_mode = "unspecified_non_realtime"
        if isinstance(ts, str) and ts.strip():
            try:
                parsed = datetime.fromisoformat(ts)
                now = datetime.now(parsed.tzinfo or timezone.utc)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                if parsed < now:
                    observation_mode = "historical_analysis"
            except Exception:
                pass

        if observation_mode == "historical_analysis":
            limitations.append(
                "Temporal context is historical; results represent retrospective hazard/inundation analysis rather than a real-time flood forecast."
            )

        return {
            "source": meta.get("source"),
            "acquisition_date": meta.get("acquisition_date"),
            "timestamp": ts,
            "coordinates": coords,
            "crs": crs,
            "observation_mode": observation_mode,
            "original_metadata": dict(meta),
        }

    def _build_explanation(
        self,
        risk_level: str,
        risk_score: float,
        hazard: Dict[str, Any],
        exposure: Dict[str, Any],
        vulnerability: Dict[str, Any],
        flood_extent: Optional[Dict[str, Any]],
        confidence_score: Optional[float],
        confidence_basis: str,
        provenance: Dict[str, Any],
    ) -> str:
        """Generate a concise, evidence-grounded explanation of the risk rating."""
        parts = [
            f"Assigned flood risk level {risk_level} (score: {risk_score:.2f}/100) "
            f"under {provenance.get('observation_mode', 'non-realtime')} mode.",
            f"Physical hazard score={hazard['score']:.2f}/100 ({hazard['components']}).",
        ]
        if exposure["assessed"]:
            parts.append(f"Exposure score={exposure['score']:.2f}/100.")
        else:
            parts.append("Exposure was not assessed due to missing exposure data.")

        if vulnerability["assessed"]:
            parts.append(f"Vulnerability score={vulnerability['score']:.2f}/100.")
        else:
            parts.append("Vulnerability was not assessed due to missing vulnerability data.")

        if flood_extent and flood_extent.get("inundated_percentage") is not None:
            parts.append(
                f"Observed/detected inundation extent: {flood_extent['inundated_percentage']:.2f}% "
                f"via {flood_extent.get('detection_method', 'unspecified')}."
            )

        if confidence_score is not None:
            parts.append(f"Model-supported confidence={confidence_score:.4f} ({confidence_basis}).")
        else:
            parts.append("No calibrated model confidence score was available.")

        return " ".join(parts)

    def _insufficient_data_result(
        self,
        reason: str,
        limitations: List[str],
        raw_inputs: Optional[Dict[str, Any]],
        evidence: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Build standardized INSUFFICIENT_DATA output without fabricating risk."""
        provenance = (
            self._extract_provenance(raw_inputs, limitations)
            if isinstance(raw_inputs, dict)
            else {"observation_mode": "unspecified_non_realtime"}
        )
        return {
            "status": "INSUFFICIENT_DATA",
            "risk_level": "INSUFFICIENT_DATA",
            "risk_score": None,
            "flood_extent": None,
            "hazard_assessment": {"assessed": False, "score": None, "components": {}},
            "exposure_assessment": {"assessed": False, "score": None, "status": "NOT_ASSESSED", "details": {}},
            "vulnerability_assessment": {"assessed": False, "score": None, "status": "NOT_ASSESSED", "details": {}},
            "confidence_score": None,
            "confidence_basis": "UNAVAILABLE_INSUFFICIENT_DATA",
            "supporting_evidence": list(evidence or []),
            "explanation": reason,
            "data_limitations": self._dedupe(limitations),
            "recommended_actions": list(self.PREPAREDNESS_ACTIONS["INSUFFICIENT_DATA"]),
            "provenance": provenance,
        }

    def _score_to_risk_level(self, score: float) -> str:
        """Map numeric score in [0, 100] to discrete risk tier."""
        if score < self.config.low_max:
            return "LOW"
        if score < self.config.moderate_max:
            return "MODERATE"
        if score < self.config.high_max:
            return "HIGH"
        return "SEVERE"

    @staticmethod
    def _inundation_pct_to_score(pct: float) -> float:
        """Calibrate urban areal inundation % into a [0, 100] hazard severity score.

        Urban flood benchmark calibration (Bhubaneswar 400x400 scene):
        - 0% inundated -> 0
        - 0.5% -> 20 (localized street waterlogging)
        - 3.0% -> 45 (ward-level inundation)
        - 10.0% -> 75 (city-scale severe inundation, e.g. Cyclone Fani ~11.4%)
        - >= 25.0% -> 100 (catastrophic urban submergence)
        """
        pct = float(np.clip(pct, 0.0, 100.0))
        if pct == 0.0:
            return 0.0
        if pct <= 0.5:
            return (pct / 0.5) * 20.0
        if pct <= 3.0:
            return 20.0 + ((pct - 0.5) / 2.5) * 25.0
        if pct <= 10.0:
            return 45.0 + ((pct - 3.0) / 7.0) * 30.0
        if pct <= 25.0:
            return 75.0 + ((pct - 10.0) / 15.0) * 25.0
        return 100.0

    @staticmethod
    def _rainfall_mm_to_score(mm: float) -> float:
        """Map 24-hour rainfall (mm) using IMD categories onto [0, 100]."""
        mm = max(0.0, float(mm))
        if mm == 0.0:
            return 0.0
        if mm <= 2.4:
            return (mm / 2.4) * 10.0
        if mm <= 15.5:
            return 10.0 + ((mm - 2.4) / (15.5 - 2.4)) * 15.0
        if mm <= 64.4:
            return 25.0 + ((mm - 15.5) / (64.4 - 15.5)) * 30.0
        if mm <= 115.5:
            return 55.0 + ((mm - 64.4) / (115.5 - 64.4)) * 20.0
        if mm <= 204.4:
            return 75.0 + ((mm - 115.5) / (204.4 - 115.5)) * 17.0
        return float(np.clip(92.0 + ((mm - 204.4) / 100.0) * 8.0, 92.0, 100.0))

    @staticmethod
    def _to_valid_float(val: Any) -> Optional[float]:
        """Convert scalar to finite float or return None."""
        try:
            f = float(val)
            return f if np.isfinite(f) else None
        except Exception:
            return None

    @staticmethod
    def _to_numeric_array(val: Any) -> Optional[np.ndarray]:
        """Convert array-like or tensor to numpy float32 array without mutating input."""
        try:
            if hasattr(val, "detach") and hasattr(val, "cpu"):
                arr = val.detach().cpu().numpy()
            else:
                arr = np.asarray(val)
            if arr.dtype == object or arr.dtype.kind in {"U", "S", "O", "b"}:
                # Reject strings/objects; booleans are handled carefully only if numeric intended
                if arr.dtype.kind == "b":
                    return arr.astype(np.float32)
                return None
            return arr.astype(np.float32, copy=False)
        except Exception:
            return None

    @staticmethod
    def _dedupe(items: List[str]) -> List[str]:
        """Preserve insertion order while removing duplicate messages."""
        return list(dict.fromkeys(items))

    @staticmethod
    def _update_execution_metadata(state: GraphState, result: Dict[str, Any]) -> None:
        """Record non-destructive execution metadata on GraphState."""
        meta = dict(state.execution_metadata or {})
        meta["flood_risk_agent"] = {
            "status": result.get("status"),
            "risk_level": result.get("risk_level"),
            "risk_score": result.get("risk_score"),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta


# Alias for clarity across imports while preserving FloodRiskAgent compatibility
FloodRiskAnalysisAgent = FloodRiskAgent

__all__ = ["FloodRiskAgent", "FloodRiskAnalysisAgent", "RiskScoringConfig"]
