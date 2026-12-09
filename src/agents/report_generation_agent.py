"""Report Generation Agent for AquaGuard AI (Phase 10).

Compiles all outputs across ``GraphState`` into a structured intelligence
report with Markdown and downloadable ReportLab PDF exports containing:
1. Executive Summary
2. Data Validation Status
3. Flood Extent Findings
4. Flood Risk Score & Classification
5. Uncertainty Assessment
6. Explainability Findings
7. Evidence Retrieval Results
8. Disaster Response Recommendations
9. Data Limitations
10. Historical / Live Data Status
11. Source Citations
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from src.utils.logger import setup_logger
from src.workflows.state import GraphState

logger = setup_logger("agents.report_generation")


class ReportGenerationAgent:
    """Phase 10 agent for compiling Markdown, JSON, and PDF intelligence reports."""

    REPORT_TITLE = "AquaGuard AI — Multimodal Flood Intelligence Report"

    def run(self, state: GraphState) -> GraphState:
        """Compile complete report from ``state`` and populate ``state.generated_report``."""
        try:
            report = self.compile_report(state)
            state.generated_report = report
            self._update_execution_metadata(state, report)
            return state
        except Exception as exc:  # pragma: no cover - defensive guard
            err_msg = f"ReportGenerationAgent unexpected error: {exc}"
            logger.exception(err_msg)
            state.errors.append(err_msg)
            state.generated_report = {
                "status": "ERROR",
                "title": self.REPORT_TITLE,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "sections": {},
                "markdown_report": f"# {self.REPORT_TITLE}\n\n**Error:** {err_msg}\n",
                "errors": [err_msg],
            }
            self._update_execution_metadata(state, state.generated_report)
            return state

    def compile_report(self, state: GraphState) -> Dict[str, Any]:
        """Build structured 11-section report dictionary and Markdown rendering."""
        val = state.validation or {}
        pred = state.flood_prediction or {}
        unc = state.uncertainty or {}
        xai = state.explanations or {}
        rag = state.retrieved_evidence or {}
        resp = state.response_recommendations or {}

        val_status = val.get("status", "UNKNOWN")
        risk_level = pred.get("risk_level", "INSUFFICIENT_DATA")
        risk_score = pred.get("risk_score")
        unc_level = unc.get("uncertainty_level", "INSUFFICIENT_DATA")
        unc_score = unc.get("uncertainty_score")

        # Historical vs live status (never misrepresent historical observations as live)
        prov = pred.get("provenance") if isinstance(pred.get("provenance"), dict) else {}
        obs_mode = prov.get("observation_mode") or unc.get("observation_mode") or "unspecified_non_realtime"
        historical_live_status = {
            "observation_mode": obs_mode,
            "is_live_operational_forecast": False,
            "timestamp": prov.get("timestamp") or (state.raw_inputs or {}).get("timestamp"),
            "acquisition_date": prov.get("acquisition_date"),
            "source": prov.get("source"),
            "disclosure": (
                "This assessment reflects historical/supplied observations or analytical simulations "
                "and is NOT a live operational flood forecast."
                if obs_mode != "live_operational"
                else "Operational telemetry mode."
            ),
        }

        # Aggregate all transparent limitations
        limitations: List[str] = []
        limitations.extend(val.get("errors", []) or [])
        limitations.extend(val.get("warnings", []) or [])
        limitations.extend(pred.get("data_limitations", []) or [])
        limitations.extend(unc.get("uncertainty_warnings", []) or [])
        limitations.extend(xai.get("warnings", []) or [])
        limitations.extend(rag.get("warnings", []) or [])
        if state.errors:
            limitations.extend([f"Workflow error: {e}" for e in state.errors])
        limitations = list(dict.fromkeys(str(x) for x in limitations if x))

        # Source citations strictly from RAG
        citations = rag.get("citations") if isinstance(rag.get("citations"), list) else []

        exec_summary = (
            f"Validation Status: {val_status}. "
            f"Flood Risk Classification: {risk_level}"
            + (f" (Score: {risk_score}/100)" if risk_score is not None else "")
            + f". Uncertainty Level: {unc_level}"
            + (f" (Score: {unc_score} bits)" if unc_score is not None else "")
            + f". Mode: {obs_mode} (Decision Support Only)."
        )

        sections: Dict[str, Any] = {
            "executive_summary": exec_summary,
            "data_validation_status": {
                "status": val_status,
                "errors": val.get("errors", []),
                "warnings": val.get("warnings", []),
            },
            "flood_extent_findings": pred.get("flood_extent") or {
                "available": False,
                "note": "No verified SAR/model flood extent map produced.",
            },
            "flood_risk_classification": {
                "status": pred.get("status", "UNAVAILABLE"),
                "risk_level": risk_level,
                "risk_score": risk_score,
                "hazard_assessment": pred.get("hazard_assessment"),
                "exposure_assessment": pred.get("exposure_assessment"),
                "vulnerability_assessment": pred.get("vulnerability_assessment"),
                "explanation": pred.get("explanation"),
            },
            "uncertainty_assessment": {
                "status": unc.get("status", "UNAVAILABLE"),
                "uncertainty_level": unc_level,
                "uncertainty_score": unc_score,
                "uncertainty_type": unc.get("uncertainty_type"),
                "calibrated_confidence": unc.get("calibrated_confidence"),
                "raw_model_confidence": unc.get("raw_model_confidence"),
                "prediction_interval": unc.get("prediction_interval"),
                "explanation": unc.get("uncertainty_explanation"),
            },
            "explainability_findings": {
                "status": xai.get("status", "UNAVAILABLE"),
                "explanation_method": xai.get("explanation_method"),
                "top_drivers": xai.get("top_drivers", []),
                "modality_contributions": xai.get("modality_contributions", []),
                "summary": xai.get("plain_language_summary"),
                "scientific_disclaimer": xai.get("scientific_disclaimer"),
            },
            "evidence_retrieval_results": {
                "status": rag.get("status", "UNAVAILABLE"),
                "query": rag.get("query"),
                "n_passages": len(rag.get("retrieved_passages", []) or []),
                "ai_summary": rag.get("ai_summary"),
                "provenance_separation_notice": rag.get("provenance_separation_notice"),
            },
            "disaster_response_recommendations": {
                "status": resp.get("status", "UNAVAILABLE"),
                "authority_escalation_required": resp.get("authority_escalation_required"),
                "authority_notice": resp.get("authority_notice"),
                "recommendations": resp.get("recommendations", {}),
                "uncertainty_caveat": resp.get("uncertainty_caveat"),
            },
            "data_limitations": limitations,
            "historical_live_data_status": historical_live_status,
            "source_citations": citations,
        }

        generated_at = datetime.now(timezone.utc).isoformat()
        md = self._render_markdown(sections, generated_at)

        return {
            "status": "COMPLETED",
            "title": self.REPORT_TITLE,
            "generated_at_utc": generated_at,
            "observation_mode": obs_mode,
            "sections": sections,
            "markdown_report": md,
        }

    def _render_markdown(self, sections: Dict[str, Any], generated_at: str) -> str:
        """Render clean, structured Markdown for display or download."""
        val = sections["data_validation_status"]
        extent = sections["flood_extent_findings"]
        risk = sections["flood_risk_classification"]
        unc = sections["uncertainty_assessment"]
        xai = sections["explainability_findings"]
        rag = sections["evidence_retrieval_results"]
        resp = sections["disaster_response_recommendations"]
        hist = sections["historical_live_data_status"]
        lims = sections["data_limitations"]
        cits = sections["source_citations"]

        lines: List[str] = [
            f"# {self.REPORT_TITLE}",
            f"**Generated (UTC):** {generated_at}  ",
            f"**Data Mode:** {hist['observation_mode']} (`is_live_operational_forecast={hist['is_live_operational_forecast']}`)",
            "",
            "## 1. Executive Summary",
            sections["executive_summary"],
            "",
            "## 2. Data Validation Status",
            f"- **Status:** {val.get('status')}",
            f"- **Errors:** {val.get('errors') or 'None'}",
            f"- **Warnings:** {val.get('warnings') or 'None'}",
            "",
            "## 3. Flood Extent Findings",
        ]
        if extent and extent.get("inundated_percentage") is not None:
            lines.extend([
                f"- **Inundated Area:** {extent.get('inundated_percentage')}% "
                f"({extent.get('inundated_pixel_count')}/{extent.get('total_valid_pixels')} pixels)",
                f"- **Detection Method:** {extent.get('detection_method')}",
            ])
        else:
            lines.append("- No observed flood inundation extent was quantified.")

        lines.extend([
            "",
            "## 4. Flood Risk Score & Classification",
            f"- **Risk Level:** {risk.get('risk_level')}",
            f"- **Risk Score:** {risk.get('risk_score')}",
            f"- **Explanation:** {risk.get('explanation') or 'N/A'}",
            "",
            "## 5. Uncertainty Assessment",
            f"- **Uncertainty Level:** {unc.get('uncertainty_level')}",
            f"- **Uncertainty Score (bits):** {unc.get('uncertainty_score')}",
            f"- **Uncertainty Type:** {unc.get('uncertainty_type')}",
            f"- **Calibrated Confidence:** {unc.get('calibrated_confidence')}",
            f"- **Explanation:** {unc.get('explanation') or 'N/A'}",
            "",
            "## 6. Explainability Findings",
            f"- **Method:** {xai.get('explanation_method')}",
            f"- **Summary:** {xai.get('summary') or 'N/A'}",
            f"- **Top Drivers:** {xai.get('top_drivers') or []}",
            "",
            "## 7. Evidence Retrieval Results",
            f"- **Status:** {rag.get('status')} | **Passages:** {rag.get('n_passages')}",
            f"- **Summary:** {rag.get('ai_summary') or 'N/A'}",
            "",
            "## 8. Disaster Response Recommendations",
            f"- **Authority Notice:** {resp.get('authority_notice') or 'Decision support only.'}",
            f"- **Escalation Required:** {resp.get('authority_escalation_required')}",
        ])
        recs = resp.get("recommendations") or {}
        for horizon in ("immediate", "short_term", "preparedness"):
            items = recs.get(horizon) or []
            if items:
                lines.append(f"- **{horizon.replace('_', ' ').title()}:**")
                for it in items:
                    c_str = f" {' '.join(it.get('citation_ids', []))}" if it.get("citation_ids") else ""
                    lines.append(f"  - {it.get('action')}{c_str}")

        lines.extend([
            "",
            "## 9. Data Limitations",
        ])
        if lims:
            for item in lims:
                lines.append(f"- {item}")
        else:
            lines.append("- None reported.")

        lines.extend([
            "",
            "## 10. Historical / Live Data Status",
            f"- **Observation Mode:** {hist.get('observation_mode')}",
            f"- **Timestamp:** {hist.get('timestamp')}",
            f"- **Disclosure:** {hist.get('disclosure')}",
            "",
            "## 11. Source Citations",
        ])
        if cits:
            for c in cits:
                lines.append(
                    f"- {c.get('citation_id')} **{c.get('organization')}** — {c.get('title')} "
                    f"({c.get('publication_date') or 'n.d.'}) [`{c.get('source_path')}`]"
                )
        else:
            lines.append("- No external documents cited.")

        return "\n".join(lines) + "\n"

    def generate_pdf_bytes(self, report: Dict[str, Any]) -> bytes:
        """Render the compiled report dictionary into PDF bytes using ReportLab."""
        buf = BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, title=report.get("title", self.REPORT_TITLE))
        styles = getSampleStyleSheet()
        h1 = styles["Title"]
        h2 = ParagraphStyle("AquaH2", parent=styles["Heading2"], textColor=colors.HexColor("#0B4F6C"))
        body = styles["BodyText"]

        story: List[Any] = [
            Paragraph(self._escape_xml(report.get("title", self.REPORT_TITLE)), h1),
            Paragraph(f"Generated (UTC): {self._escape_xml(str(report.get('generated_at_utc', '')))}", body),
            Spacer(1, 12),
        ]

        md_lines = str(report.get("markdown_report", "")).splitlines()
        for ln in md_lines:
            stripped = ln.strip()
            if not stripped or stripped.startswith("# "):
                continue
            if stripped.startswith("## "):
                story.append(Spacer(1, 8))
                story.append(Paragraph(self._escape_xml(stripped[3:]), h2))
            else:
                clean_txt = stripped.lstrip("- ").replace("**", "")
                story.append(Paragraph(self._escape_xml(clean_txt), body))
                story.append(Spacer(1, 3))

        doc.build(story)
        return buf.getvalue()

    def export_pdf(self, report: Dict[str, Any], output_path: Path | str) -> Path:
        """Write compiled report PDF to disk and return the Path."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.generate_pdf_bytes(report))
        return out

    @staticmethod
    def _escape_xml(text: str) -> str:
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    @staticmethod
    def _update_execution_metadata(state: GraphState, result: Dict[str, Any]) -> None:
        meta = dict(state.execution_metadata or {})
        meta["report_generation_agent"] = {
            "status": result.get("status"),
            "observation_mode": result.get("observation_mode"),
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state.execution_metadata = meta


__all__ = ["ReportGenerationAgent"]
