"""Disaster Response Agent for AquaGuard AI (Phase 10).

Synthesizes context-aware disaster preparedness recommendations from:
- Flood risk assessment (``state.flood_prediction``)
- Predictive uncertainty & conformal flags (``state.uncertainty``)
- Explainable AI feature/modality drivers (``state.explanations``)
- Retrieved official NDMA/IMD/OSDMA evidence (``state.retrieved_evidence``)

Scientific & Safety Guardrails:
- Outputs strictly safe decision-support recommendations; NEVER issues
  unsupported evacuation orders or fabricates official directives.
- Clearly flags when statutory authority (OSDMA, NDMA, IMD, District
  Collector / BMC) verification or local ground inspection is required.
- Uses ONLY verified citations present in ``state.retrieved_evidence``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("agents.disaster_response")


class DisasterResponseAgent:
    """Phase 10 agent for evidence-grounded disaster response advisory."""

    AUTHORITY_NOTICE = (
        "Decision-support guidance only — NOT a statutory government order. "
        "Official flood alerts, emergency deployments, and mandatory evacuation "
        "orders are issued exclusively by authorized agencies (OSDMA, NDMA, IMD, "
        "District Collector, and Bhubaneswar Municipal Corporation)."
    )

    def run(self, state: GraphState) -> GraphState:
        """Generate structured recommendations and populate ``state.response_recommendations``."""
        try:
            if state.validation and state.validation.get("status") == "FAILED":
                msg = "Upstream data validation failed; cannot generate risk-specific disaster response."
                state.response_recommendations = self._insufficient_data_response(
                    reason=msg,
                    warnings=list(state.validation.get("errors", [])) or [msg],
                )
                self._update_execution_metadata(state, state.response_recommendations)
                return state

            result = self.generate_recommendations(
                flood_prediction=state.flood_prediction,
                uncertainty=state.uncertainty,
                explanations=state.explanations,
                retrieved_evidence=state.retrieved_evidence,
            )
            state.response_recommendations = result
            self._update_execution_metadata(state, result)
            return state

        except Exception as exc:  # pragma: no cover - defensive guard
            err_msg = f"DisasterResponseAgent unexpected error: {exc}"
            logger.exception(err_msg)
            state.errors.append(err_msg)
            state.response_recommendations = {
                "status": "ERROR",
                "risk_level": "INSUFFICIENT_DATA",
                "uncertainty_level": "INSUFFICIENT_DATA",
                "authority_escalation_required": True,
                "authority_notice": self.AUTHORITY_NOTICE,
                "recommendations": {
                    "immediate": [],
                    "short_term": [],
                    "preparedness": [
                        {
                            "action": "Verify system inputs and consult local DEOC/OSDMA channels directly.",
                            "grounding": "Defensive Error Fallback",
                            "citation_ids": [],
                        }
                    ],
                },
                "explainability_focus_areas": [],
                "citations_used": [],
                "uncertainty_caveat": err_msg,
            }
            self._update_execution_metadata(state, state.response_recommendations)
            return state

    def generate_recommendations(
        self,
        flood_prediction: Optional[Dict[str, Any]] = None,
        uncertainty: Optional[Dict[str, Any]] = None,
        explanations: Optional[Dict[str, Any]] = None,
        retrieved_evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate safe, citation-grounded, uncertainty-aware preparedness actions."""
        pred = flood_prediction if isinstance(flood_prediction, dict) else {}
        unc = uncertainty if isinstance(uncertainty, dict) else {}
        xai = explanations if isinstance(explanations, dict) else {}
        rag = retrieved_evidence if isinstance(retrieved_evidence, dict) else {}

        risk_level = str(pred.get("risk_level") or "INSUFFICIENT_DATA")
        if pred.get("status") in {"INSUFFICIENT_DATA", "ERROR", None} or risk_level == "INSUFFICIENT_DATA":
            return self._insufficient_data_response(
                reason="Flood risk assessment is missing or INSUFFICIENT_DATA; issuing safe data-verification advisory only.",
                warnings=list(pred.get("data_limitations", [])),
                retrieved_evidence=rag,
            )

        unc_level = str(unc.get("uncertainty_level") or "INSUFFICIENT_DATA")
        is_high_unc = bool(unc.get("is_high_uncertainty")) or unc_level in {
            "HIGH",
            "VERY HIGH",
            "INSUFFICIENT_DATA",
        }

        citations = rag.get("citations") if isinstance(rag.get("citations"), list) else []
        passages = rag.get("retrieved_passages") if isinstance(rag.get("retrieved_passages"), list) else []
        citation_by_org = {
            str(c.get("organization", "")).upper(): c.get("citation_id")
            for c in citations
            if c.get("citation_id")
        }

        osdma_cit = [citation_by_org["OSDMA"]] if "OSDMA" in citation_by_org else []
        ndma_cit = [citation_by_org["NDMA"]] if "NDMA" in citation_by_org else []
        imd_cit = [citation_by_org["IMD"]] if "IMD" in citation_by_org else []

        immediate: List[Dict[str, Any]] = []
        short_term: List[Dict[str, Any]] = []
        preparedness: List[Dict[str, Any]] = []

        # Risk-level tiered safe preparedness guidance (never issuing mandatory evacuation orders)
        if risk_level == "SEVERE":
            immediate.append({
                "action": (
                    "Alert State/District Emergency Operations Centres (SEOC/DEOC) and municipal teams "
                    "for potential high-severity inundation; await authorized official directives before public orders."
                ),
                "grounding": "Severe Risk Tier + Authority Escalation Protocol",
                "citation_ids": osdma_cit or ndma_cit,
            })
            immediate.append({
                "action": (
                    "Recommend checking readiness of dewatering pumps, power-feeder isolation near submerged zones, "
                    "and traffic diversion around inundated underpasses."
                ),
                "grounding": "OSDMA Urban Flood SOP / Flood Risk Assessment",
                "citation_ids": osdma_cit,
            })
            short_term.append({
                "action": (
                    "Verify flood/cyclone shelter capacity, potable water, and medical kits for vulnerable wards "
                    "in coordination with municipal authorities."
                ),
                "grounding": "OSDMA Preparedness Checklist",
                "citation_ids": osdma_cit,
            })
        elif risk_level == "HIGH":
            immediate.append({
                "action": (
                    "Stage mobile dewatering assets and municipal inspection teams near priority low-lying corridors "
                    "pending official DEOC/BMC confirmation."
                ),
                "grounding": "High Risk Tier + OSDMA SOP",
                "citation_ids": osdma_cit,
            })
            short_term.append({
                "action": (
                    "Cross-check active IMD rainfall advisories and verify drainage outfall clearance (e.g., Gangua/Kuakhai/Daya corridors)."
                ),
                "grounding": "IMD / OSDMA Operational Advisory",
                "citation_ids": sorted(list(set(imd_cit + osdma_cit))),
            })
        elif risk_level == "MODERATE":
            short_term.append({
                "action": (
                    "Increase drainage monitoring frequency across localized waterlogging pockets and inspect culverts."
                ),
                "grounding": "Moderate Risk Tier",
                "citation_ids": osdma_cit,
            })
            preparedness.append({
                "action": (
                    "Monitor incoming IMD precipitation bulletins and maintain early-warning communication readiness."
                ),
                "grounding": "NDMA / IMD Early Warning Guidance",
                "citation_ids": sorted(list(set(ndma_cit + imd_cit))),
            })
        else:  # LOW
            preparedness.append({
                "action": (
                    "Maintain routine pre-monsoon drain desilting, solid-waste clearing, and hydrometeorological monitoring."
                ),
                "grounding": "Low Risk Tier + Routine Preparedness",
                "citation_ids": osdma_cit or ndma_cit,
            })

        # Uncertainty-aware decision-support safeguard
        if is_high_unc:
            uncertainty_caveat = (
                f"Predictive uncertainty is {unc_level}; require local field telemetry or official DEOC/IMD "
                "ground verification before committing major emergency resources."
            )
            immediate.insert(0, {
                "action": (
                    f"Conduct field sensor / ward-level ground verification due to {unc_level} model uncertainty."
                ),
                "grounding": "Uncertainty Assessment Guardrail",
                "citation_ids": [],
            })
        else:
            uncertainty_caveat = (
                f"Predictive uncertainty is {unc_level}; continue standard monitoring of official advisories."
            )

        # Explainability-informed focus areas
        focus_areas: List[str] = []
        for drv in (xai.get("top_drivers") or [])[:3]:
            fname = drv.get("feature")
            if fname:
                focus_areas.append(
                    f"Monitor factor '{fname}' (direction={drv.get('direction', 'observed')})."
                )

        if not passages:
            preparedness.append({
                "action": "Consult official NDMA, IMD, and OSDMA portals directly (no RAG passages matched current query).",
                "grounding": "Empty RAG Retrieval Safeguard",
                "citation_ids": [],
            })

        # Collect strictly verified citation IDs actually referenced
        referenced_ids = {
            cid
            for bucket in (immediate, short_term, preparedness)
            for item in bucket
            for cid in item.get("citation_ids", [])
        }
        citations_used = [c for c in citations if c.get("citation_id") in referenced_ids]

        return {
            "status": "COMPLETED",
            "risk_level": risk_level,
            "uncertainty_level": unc_level,
            "authority_escalation_required": (risk_level in {"HIGH", "SEVERE"}) or is_high_unc,
            "authority_notice": self.AUTHORITY_NOTICE,
            "recommendations": {
                "immediate": immediate,
                "short_term": short_term,
                "preparedness": preparedness,
            },
            "explainability_focus_areas": focus_areas,
            "uncertainty_caveat": uncertainty_caveat,
            "citations_used": citations_used,
        }

    def _insufficient_data_response(
        self,
        reason: str,
        warnings: List[str],
        retrieved_evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rag = retrieved_evidence if isinstance(retrieved_evidence, dict) else {}
        return {
            "status": "INSUFFICIENT_DATA",
            "risk_level": "INSUFFICIENT_DATA",
            "uncertainty_level": "INSUFFICIENT_DATA",
            "authority_escalation_required": True,
            "authority_notice": self.AUTHORITY_NOTICE,
            "recommendations": {
                "immediate": [
                    {
                        "action": (
                            "Do NOT assume zero flood risk from missing inputs; acquire validated SAR/rainfall/terrain "
                            "data and monitor official IMD/OSDMA bulletins."
                        ),
                        "grounding": "Scientific Insufficient-Data Guardrail",
                        "citation_ids": [],
                    }
                ],
                "short_term": [],
                "preparedness": [],
            },
            "explainability_focus_areas": [],
            "uncertainty_caveat": reason,
            "citations_used": rag.get("citations", []) if isinstance(rag.get("citations"), list) else [],
            "warnings": list(dict.fromkeys(warnings)),
        }

    @staticmethod
    def _update_execution_metadata(state: GraphState, result: Dict[str, Any]) -> None:
        meta = dict(state.execution_metadata or {})
        meta["disaster_response_agent"] = {
            "status": result.get("status"),
            "risk_level": result.get("risk_level"),
            "authority_escalation_required": result.get("authority_escalation_required"),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta


__all__ = ["DisasterResponseAgent"]
