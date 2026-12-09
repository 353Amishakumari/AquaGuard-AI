"""Explainability Agent for AquaGuard AI (Phase 10).

Integrates Phase 8 Explainable AI modules downstream of :class:`FloodRiskAgent`
and :class:`UncertaintyAgent`:
- :class:`ShapExplainer` (TreeSHAP additive feature attributions)
- :class:`CaptumExplainer` (Integrated Gradients on PyTorch neural models)
- :class:`MultimodalExplainer` (4-modality group attribution aggregation)
- :class:`ExplanationEvaluator` (cross-method consistency diagnostics)

When full 19-feature tabular vectors and model checkpoints are absent (e.g.,
raster-only or SAR+rainfall+terrain workflow inputs), the agent derives exact
component-contribution attributions directly from ``FloodRiskAgent``'s
verified hazard/exposure/vulnerability outputs without fabricating SHAP values.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.explainability.multimodal_explainer import (
    DEFAULT_MODALITY_GROUPS,
    MultimodalExplainer,
)
from src.utils.config_loader import get_project_root
from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("agents.explainability")

MULTIMODAL_19_FEATURES: List[str] = [
    "sar_event_vv_db",
    "sar_event_vh_db",
    "sar_delta_vv_db",
    "sar_pol_ratio_event_db",
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "topographic_wetness_index",
    "curvature",
    "landcover_class",
    "impervious_fraction",
    "runoff_coefficient",
    "distance_to_drainage_m",
    "rainfall_1day_mm",
    "rainfall_3day_mm",
    "antecedent_precipitation_index_7d",
    "flag_permanent_water",
    "flag_urban_canyon",
    "flag_steep_slope",
]


@dataclass
class ExplainabilityConfig:
    """Configuration for Explainability Agent."""

    top_k_features: int = 5
    spatial_block_ckpt: str = "NE_BLOCK"
    enable_shap: bool = True
    enable_captum: bool = True
    ig_steps: int = 30
    max_background_samples: int = 100


class ExplainabilityAgent:
    """Phase 10 agent for local, multimodal, and diagnostic flood explainability."""

    CAUSALITY_DISCLAIMER = (
        "Attributions reflect statistical or scoring influence within the analytical "
        "model and do NOT establish physical hydrological causality."
    )

    def __init__(self, config: Optional[ExplainabilityConfig] = None) -> None:
        self.config = config or ExplainabilityConfig()
        self.root = get_project_root()

    # ------------------------------------------------------------------
    # Public LangGraph entrypoint
    # ------------------------------------------------------------------
    def run(self, state: GraphState) -> GraphState:
        """Compute explanations from state outputs and populate ``state.explanations``."""
        try:
            if state.validation and state.validation.get("status") == "FAILED":
                msg = "Upstream data validation failed; explainability analysis skipped."
                state.explanations = self._insufficient_data_result(
                    reason=msg,
                    warnings=list(state.validation.get("errors", [])) or [msg],
                )
                self._update_execution_metadata(state, state.explanations)
                return state

            flood_pred = state.flood_prediction
            if not isinstance(flood_pred, dict) or (
                flood_pred.get("status") in {"INSUFFICIENT_DATA", "ERROR"}
                or flood_pred.get("risk_level") == "INSUFFICIENT_DATA"
            ):
                msg = "Upstream flood risk prediction is unavailable or INSUFFICIENT_DATA; explanations cannot be generated."
                warnings = (
                    list(flood_pred.get("data_limitations", []))
                    if isinstance(flood_pred, dict)
                    else [msg]
                )
                state.explanations = self._insufficient_data_result(
                    reason=msg,
                    warnings=warnings or [msg],
                )
                self._update_execution_metadata(state, state.explanations)
                return state

            result = self.explain(
                flood_prediction=flood_pred,
                uncertainty=state.uncertainty,
                raw_inputs=state.raw_inputs,
            )
            state.explanations = result
            self._update_execution_metadata(state, result)
            return state

        except Exception as exc:  # pragma: no cover - defensive guard
            err_msg = f"ExplainabilityAgent unexpected error: {exc}"
            logger.exception(err_msg)
            state.errors.append(err_msg)
            state.explanations = {
                "status": "ERROR",
                "insufficient_data": True,
                "explanation_method": "ERROR",
                "top_drivers": [],
                "modality_contributions": [],
                "local_shap": None,
                "captum_attributions": None,
                "cross_method_consistency": None,
                "plain_language_summary": err_msg,
                "scientific_disclaimer": self.CAUSALITY_DISCLAIMER,
                "warnings": [err_msg],
            }
            self._update_execution_metadata(state, state.explanations)
            return state

    # ------------------------------------------------------------------
    # Core Explainability Engine
    # ------------------------------------------------------------------
    def explain(
        self,
        flood_prediction: Optional[Dict[str, Any]] = None,
        uncertainty: Optional[Dict[str, Any]] = None,
        raw_inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate grounded local and modality-level explanations."""
        if not isinstance(flood_prediction, dict) or (
            flood_prediction.get("status") in {"INSUFFICIENT_DATA", "ERROR"}
            or flood_prediction.get("risk_level") == "INSUFFICIENT_DATA"
            or flood_prediction.get("risk_score") is None
        ):
            return self._insufficient_data_result(
                reason="Valid flood_prediction with risk_score is required for explainability.",
                warnings=["Missing or insufficient flood prediction outputs; attributions not fabricated."],
            )

        raw = raw_inputs if isinstance(raw_inputs, dict) else {}
        warnings: List[str] = []

        # 1. Try Phase 8 SHAP & Captum if full 19 multimodal tabular features exist
        shap_res: Optional[Dict[str, Any]] = None
        captum_res: Optional[Dict[str, Any]] = None
        consistency: Optional[Dict[str, Any]] = None
        modality_shares: List[Dict[str, Any]] = []

        tab = raw.get("tabular_features")
        if isinstance(tab, dict) and all(f in tab for f in MULTIMODAL_19_FEATURES):
            shap_res, captum_res, consistency, modality_shares = self._run_phase8_explainers(
                tab, raw, warnings
            )

        # 2. Always compute deterministic FloodRiskAgent pillar/component decomposition
        component_drivers = self._compute_component_attribution(flood_prediction)

        if shap_res is not None:
            top_drivers = shap_res["local_explanation"]["contributions"][: self.config.top_k_features]
            method = "shap_tree_and_captum_ig" if captum_res is not None else "shap_tree_explainer"
        else:
            top_drivers = component_drivers[: self.config.top_k_features]
            method = "risk_pillar_component_attribution"
            warnings.append(
                "Full 19-feature multimodal vector was not supplied; reporting exact scoring component "
                "contributions from FloodRiskAgent instead of TreeSHAP/Captum attributions."
            )

        if not modality_shares:
            modality_shares = self._derive_modality_shares_from_components(flood_prediction)

        summary = self._build_summary(
            flood_prediction=flood_prediction,
            uncertainty=uncertainty,
            method=method,
            top_drivers=top_drivers,
            modality_shares=modality_shares,
        )

        return {
            "status": "COMPLETED",
            "insufficient_data": False,
            "explanation_method": method,
            "top_drivers": top_drivers,
            "component_attribution": component_drivers,
            "modality_contributions": modality_shares,
            "local_shap": shap_res["local_explanation"] if shap_res else None,
            "captum_attributions": captum_res,
            "cross_method_consistency": consistency,
            "plain_language_summary": summary,
            "scientific_disclaimer": self.CAUSALITY_DISCLAIMER,
            "warnings": list(dict.fromkeys(warnings)),
        }

    # ------------------------------------------------------------------
    # Phase 8 SHAP + Captum Integration
    # ------------------------------------------------------------------
    def _run_phase8_explainers(
        self,
        tab: Dict[str, Any],
        raw: Dict[str, Any],
        warnings: List[str],
    ) -> tuple[
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """Run Phase 8 ShapExplainer, CaptumExplainer, MultimodalExplainer & Evaluator."""
        try:
            row_vals = [float(tab[f]) for f in MULTIMODAL_19_FEATURES]
            if any(not np.isfinite(v) for v in row_vals):
                warnings.append("tabular_features contains non-finite values; Phase 8 explainers skipped.")
                return None, None, None, []
        except Exception:
            warnings.append("tabular_features contains non-numeric values; Phase 8 explainers skipped.")
            return None, None, None, []

        X_sample = np.array([row_vals], dtype=np.float32)

        # Load optional background reference for baseline/scaler if present on disk
        fusion_csv = self.root / "data" / "processed" / "bhubaneswar_multimodal_fusion_dataset.csv"
        bg_df: Optional[pd.DataFrame] = None
        if fusion_csv.exists():
            try:
                bg_df = pd.read_csv(fusion_csv)
            except Exception as exc:
                warnings.append(f"Could not read fusion reference dataset for SHAP background: {exc}")

        shap_res: Optional[Dict[str, Any]] = None
        shap_matrix: Optional[np.ndarray] = None
        modality_shares: List[Dict[str, Any]] = []

        # 1. SHAP TreeExplainer on multimodal_xgboost.joblib
        if self.config.enable_shap:
            xgb_path = self.root / "artifacts" / "models" / "multimodal_xgboost.joblib"
            if xgb_path.exists():
                try:
                    from src.explainability.shap_explainer import ShapExplainer

                    xgb_model = joblib.load(xgb_path)
                    bg_X = (
                        bg_df[MULTIMODAL_19_FEATURES].values[: self.config.max_background_samples]
                        if bg_df is not None
                        else X_sample
                    )
                    shap_exp = ShapExplainer(
                        model=xgb_model,
                        feature_names=MULTIMODAL_19_FEATURES,
                        model_type="tree",
                        background_data=bg_X,
                        max_background_samples=self.config.max_background_samples,
                    )
                    shap_matrix = shap_exp.explain(X_sample)
                    pred_prob = float(xgb_model.predict_proba(X_sample)[0, 1])
                    local_exp = shap_exp.get_local_explanation(
                        X_sample[0], shap_matrix[0], predicted_prob=pred_prob
                    )
                    shap_res = {
                        "local_explanation": local_exp,
                        "shap_matrix": shap_matrix,
                    }
                    mm = MultimodalExplainer(MULTIMODAL_19_FEATURES, DEFAULT_MODALITY_GROUPS)
                    df_mod = mm.compute_modality_importance(shap_matrix)
                    modality_shares = df_mod.to_dict(orient="records")
                except Exception as exc:
                    warnings.append(f"SHAP explanation skipped: {exc}")
            else:
                warnings.append(f"Multimodal XGBoost artifact not found at {xgb_path}; SHAP skipped.")

        # 2. Captum Integrated Gradients on Phase 7 DeepEnsemble member checkpoint
        captum_res: Optional[Dict[str, Any]] = None
        ig_matrix: Optional[np.ndarray] = None
        if self.config.enable_captum:
            ckpt_path = (
                self.root
                / "artifacts"
                / "uncertainty"
                / "models"
                / f"deep_ensemble_member_0_block_{self.config.spatial_block_ckpt}.pth"
            )
            if ckpt_path.exists():
                try:
                    import torch
                    from src.explainability.captum_explainer import CaptumExplainer
                    from src.uncertainty.deep_ensemble import DeepEnsemble, FloodMLPMember

                    de_feats = list(DeepEnsemble.DEFAULT_FEATURES)
                    X_de = np.array([[float(tab[f]) for f in de_feats]], dtype=np.float32)

                    scaler = raw.get("feature_scaler")
                    if scaler is None and bg_df is not None:
                        scaler = StandardScaler().fit(bg_df[de_feats].values.astype(np.float32))
                    X_scaled = scaler.transform(X_de) if scaler is not None else X_de

                    torch_model = FloodMLPMember(in_features=len(de_feats))
                    torch_model.load_state_dict(
                        torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    )
                    torch_model.eval()

                    cap_exp = CaptumExplainer(
                        model=torch_model,
                        feature_names=de_feats,
                        baseline_strategy="zeros",
                    )
                    ig_raw = cap_exp.explain_integrated_gradients(
                        X_scaled, n_steps=self.config.ig_steps
                    )
                    # Align IG order to MULTIMODAL_19_FEATURES for consistency comparison
                    ig_map = {f: float(ig_raw[0, idx]) for idx, f in enumerate(de_feats)}
                    ig_matrix = np.array([[ig_map[f] for f in MULTIMODAL_19_FEATURES]])

                    top_ig = sorted(
                        [
                            {"feature": f, "ig_attribution": ig_map[f]}
                            for f in MULTIMODAL_19_FEATURES
                        ],
                        key=lambda x: abs(x["ig_attribution"]),
                        reverse=True,
                    )
                    captum_res = {
                        "method": "IntegratedGradients",
                        "n_steps": self.config.ig_steps,
                        "top_attributions": top_ig[: self.config.top_k_features],
                    }
                except Exception as exc:
                    warnings.append(f"Captum Integrated Gradients skipped: {exc}")
            else:
                warnings.append(f"DeepEnsemble checkpoint not found at {ckpt_path}; Captum skipped.")

        # 3. Cross-method consistency if both SHAP and Captum ran
        consistency: Optional[Dict[str, Any]] = None
        if shap_matrix is not None and ig_matrix is not None:
            try:
                from src.explainability.explanation_evaluator import ExplanationEvaluator

                consistency = ExplanationEvaluator.evaluate_cross_method_consistency(
                    shap_matrix, ig_matrix, MULTIMODAL_19_FEATURES
                )
            except Exception as exc:
                warnings.append(f"Cross-method consistency evaluation skipped: {exc}")

        return shap_res, captum_res, consistency, modality_shares

    # ------------------------------------------------------------------
    # Scoring Component Attribution Fallback
    # ------------------------------------------------------------------
    def _compute_component_attribution(
        self, flood_prediction: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Derive exact contribution shares from FloodRiskAgent pillars & hazard sub-scores."""
        contributions: List[Dict[str, Any]] = []
        hazard = flood_prediction.get("hazard_assessment") or {}
        exposure = flood_prediction.get("exposure_assessment") or {}
        vulnerability = flood_prediction.get("vulnerability_assessment") or {}
        scoring = flood_prediction.get("scoring_methodology") or {}

        pillar_w = scoring.get(
            "pillar_weights_configured",
            {"hazard": 0.65, "exposure": 0.20, "vulnerability": 0.15},
        )
        hazard_w = scoring.get(
            "hazard_weights_configured",
            {"inundation": 0.50, "rainfall": 0.30, "terrain": 0.20},
        )

        # Active pillar normalization matches FloodRiskAgent
        active_pillars = []
        if hazard.get("assessed") and hazard.get("score") is not None:
            active_pillars.append(("hazard", float(hazard["score"]), float(pillar_w.get("hazard", 0.65))))
        if exposure.get("assessed") and exposure.get("score") is not None:
            active_pillars.append(("exposure", float(exposure["score"]), float(pillar_w.get("exposure", 0.20))))
        if vulnerability.get("assessed") and vulnerability.get("score") is not None:
            active_pillars.append(
                ("vulnerability", float(vulnerability["score"]), float(pillar_w.get("vulnerability", 0.15)))
            )

        total_pw = sum(w for _, _, w in active_pillars) or 1.0

        # Break down hazard into its observed sub-components
        hazard_comps = hazard.get("components") or {}
        comp_weight_map = {
            "inundation_or_model": float(hazard_w.get("inundation", 0.50)),
            "rainfall_forcing": float(hazard_w.get("rainfall", 0.30)),
            "terrain_susceptibility": float(hazard_w.get("terrain", 0.20)),
        }
        active_hw = sum(comp_weight_map.get(k, 0.0) for k in hazard_comps) or 1.0
        hazard_norm_share = (
            next((w / total_pw for name, _, w in active_pillars if name == "hazard"), 0.0)
        )

        for comp_name, comp_score in hazard_comps.items():
            eff_weight = hazard_norm_share * (comp_weight_map.get(comp_name, 0.0) / active_hw)
            weighted_pts = float(comp_score) * eff_weight
            contributions.append({
                "feature": comp_name,
                "modality": self._component_to_modality(comp_name),
                "component_score": round(float(comp_score), 2),
                "effective_weight": round(eff_weight, 4),
                "weighted_risk_points": round(weighted_pts, 2),
                "direction": "increases_risk" if float(comp_score) >= 25.0 else "low_baseline_signal",
            })

        for name, score_val, w in active_pillars:
            if name == "hazard":
                continue
            eff_weight = w / total_pw
            contributions.append({
                "feature": f"{name}_index",
                "modality": "Exposure_Vulnerability",
                "component_score": round(score_val, 2),
                "effective_weight": round(eff_weight, 4),
                "weighted_risk_points": round(score_val * eff_weight, 2),
                "direction": "increases_risk" if score_val >= 25.0 else "low_baseline_signal",
            })

        contributions.sort(key=lambda x: x["weighted_risk_points"], reverse=True)
        return contributions

    def _derive_modality_shares_from_components(
        self, flood_prediction: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Aggregate component risk points into domain modality shares."""
        comps = self._compute_component_attribution(flood_prediction)
        if not comps:
            return []
        total_pts = sum(c["weighted_risk_points"] for c in comps)
        grouped: Dict[str, float] = {}
        for c in comps:
            mod = c["modality"]
            grouped[mod] = grouped.get(mod, 0.0) + c["weighted_risk_points"]

        rows = []
        for mod, pts in grouped.items():
            share = (pts / total_pts * 100.0) if total_pts > 0 else 0.0
            rows.append({
                "modality": mod,
                "weighted_risk_points": round(pts, 2),
                "relative_share_pct": round(share, 2),
            })
        rows.sort(key=lambda x: x["relative_share_pct"], reverse=True)
        return rows

    @staticmethod
    def _component_to_modality(comp_name: str) -> str:
        if "inundation" in comp_name:
            return "SAR_Radar_or_Model"
        if "rainfall" in comp_name:
            return "Hydrometeorology"
        if "terrain" in comp_name:
            return "DEM_Topography"
        return "Other"

    def _build_summary(
        self,
        flood_prediction: Dict[str, Any],
        uncertainty: Optional[Dict[str, Any]],
        method: str,
        top_drivers: List[Dict[str, Any]],
        modality_shares: List[Dict[str, Any]],
    ) -> str:
        risk_level = flood_prediction.get("risk_level", "UNKNOWN")
        risk_score = flood_prediction.get("risk_score")
        parts = [
            f"Flood risk classification {risk_level} (score={risk_score}/100) explained via {method}."
        ]
        if top_drivers:
            names = [str(d.get("feature")) for d in top_drivers[:3]]
            parts.append(f"Primary contributing factors: {', '.join(names)}.")
        if modality_shares:
            top_mod = modality_shares[0]
            parts.append(
                f"Dominant modality: {top_mod.get('modality')} ({top_mod.get('relative_share_pct', 0):.1f}% share)."
            )
        if isinstance(uncertainty, dict) and uncertainty.get("uncertainty_level") not in {None, "INSUFFICIENT_DATA"}:
            parts.append(
                f"Associated uncertainty is {uncertainty.get('uncertainty_level')} "
                f"(score={uncertainty.get('uncertainty_score')})."
            )
        parts.append(self.CAUSALITY_DISCLAIMER)
        return " ".join(parts)

    def _insufficient_data_result(
        self, reason: str, warnings: List[str]
    ) -> Dict[str, Any]:
        return {
            "status": "INSUFFICIENT_DATA",
            "insufficient_data": True,
            "explanation_method": "UNAVAILABLE_INSUFFICIENT_DATA",
            "top_drivers": [],
            "component_attribution": [],
            "modality_contributions": [],
            "local_shap": None,
            "captum_attributions": None,
            "cross_method_consistency": None,
            "plain_language_summary": reason,
            "scientific_disclaimer": self.CAUSALITY_DISCLAIMER,
            "warnings": list(dict.fromkeys(warnings)),
        }

    @staticmethod
    def _update_execution_metadata(state: GraphState, result: Dict[str, Any]) -> None:
        meta = dict(state.execution_metadata or {})
        meta["explainability_agent"] = {
            "status": result.get("status"),
            "explanation_method": result.get("explanation_method"),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta


__all__ = ["ExplainabilityAgent", "ExplainabilityConfig", "MULTIMODAL_19_FEATURES"]
