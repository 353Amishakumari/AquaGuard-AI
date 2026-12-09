"""AquaGuard AI — Uncertainty-Aware Multimodal Flood Intelligence Operations Platform."""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure project root is on sys.path for both local and Streamlit Cloud execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from app.components.workflow_helpers import (
    build_demo_scenario_inputs,
    execute_workflow_from_ui,
    load_uploaded_raster_bytes,
)

st.set_page_config(
    page_title="AquaGuard AI | Urban Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MAPS_DIR = ARTIFACTS_DIR / "maps"
MODELS_DIR = ARTIFACTS_DIR / "models"
UNCERTAINTY_DIR = ARTIFACTS_DIR / "uncertainty"
EXPLAIN_DIR = ARTIFACTS_DIR / "explainability"
DATA_DIR = PROJECT_ROOT / "data"

SECTIONS = [
    "1. Home Dashboard",
    "2. Flood Detection",
    "3. SAR Satellite Image Upload",
    "4. Flood Extent Visualization",
    "5. Flood Risk Analysis",
    "6. Uncertainty Assessment",
    "7. Explainable AI",
    "8. Evidence Retrieval / RAG Chatbot",
    "9. Disaster Response Recommendations",
    "10. AI Intelligence Report",
    "11. About AquaGuard AI",
    "12. Research Methodology",
]


def _load_json_safe(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _render_sar_scene_plots(vv: np.ndarray, vh: np.ndarray, dry_vv: np.ndarray | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = st.columns(3 if dry_vv is not None else 2)
    with cols[0]:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(vv, cmap="gray", vmin=-28, vmax=-2)
        ax.set_title("Event SAR VV (dB)")
        plt.colorbar(im, ax=ax, fraction=0.046)
        st.pyplot(fig)
        plt.close(fig)
    with cols[1]:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(vh, cmap="gray", vmin=-32, vmax=-8)
        ax.set_title("Event SAR VH (dB)")
        plt.colorbar(im, ax=ax, fraction=0.046)
        st.pyplot(fig)
        plt.close(fig)
    if dry_vv is not None:
        with cols[2]:
            delta = vv - dry_vv
            fig, ax = plt.subplots(figsize=(4.5, 4))
            im = ax.imshow(delta, cmap="coolwarm", vmin=-10, vmax=10)
            ax.set_title("Backscatter Change Δσ⁰ (dB)")
            plt.colorbar(im, ax=ax, fraction=0.046)
            st.pyplot(fig)
            plt.close(fig)


# ------------------------------------------------------------------
# Sidebar Navigation & Scientific Disclaimers
# ------------------------------------------------------------------
st.sidebar.title("AquaGuard AI")
st.sidebar.caption("Uncertainty-Aware Multimodal Flood Intelligence")
selected_section = st.sidebar.radio("Navigation", SECTIONS)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    - **Study Area:** Bhubaneswar (BMC), Odisha
    - **BBox:** `85.73°E–85.93°E`, `20.18°N–20.38°N`
    - **Orchestration:** 7-Agent LangGraph Workflow
    - **Data Mode:** Historical / Uploaded Analysis
    """
)
st.sidebar.info(
    "Scientific & Operational Disclaimer: AquaGuard AI provides retrospective SAR/ML analysis "
    "and evidence-grounded decision support. It is NOT a live flood forecast or statutory warning. "
    "Official alerts are issued solely by OSDMA & IMD."
)

if "workflow_result" not in st.session_state:
    st.session_state["workflow_result"] = None
if "uploaded_sar" not in st.session_state:
    st.session_state["uploaded_sar"] = None

st.title("AquaGuard AI: Multimodal Flood Intelligence & Disaster Management")
st.caption(
    "SAR Remote Sensing • Spatial Block ML • Deep Ensembles & Conformal UQ • SHAP/Captum XAI • NDMA/IMD/OSDMA RAG"
)
st.markdown("---")


# ------------------------------------------------------------------
# 1. Home Dashboard
# ------------------------------------------------------------------
if selected_section == "1. Home Dashboard":
    st.subheader("1. Home Dashboard")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Spatial ML Best Acc (XGB)", "86.68%", "4-Fold Spatial Holdout")
    k2.metric("SAR Δσ⁰ IoU (Fani 2019)", "0.9968", "18,220 / 18,250 px")
    k3.metric("Deep Ensemble Acc / ECE", "99.92%", "ECE = 0.0005")
    k4.metric("LangGraph Agents", "7 / 7 Active", "Validation Gated")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown(
            """
            **System Scope & Core Distinctions:**
            - **Flood Susceptibility:** Static terrain & land-cover propensity (`[0, 1]`).
            - **Observed Inundation:** Empirical Sentinel-1 C-SAR specular drop (`Δσ⁰ <= -3 dB`).
            - **Historical vs. Live Status:** Included Cyclone Fani (`2019-05-04`) and Monsoon Peak (`2020-08-28`)
              datasets are **historical benchmarks**, not real-time telemetry.
            - **Evidence-Grounded Advisory:** Disaster guidance cites indexed NDMA, IMD, and OSDMA records.
            """
        )
        cross_res = _load_json_safe(MODELS_DIR / "cross_event_validation_results.json")
        if cross_res and "events" in cross_res:
            st.success("Cross-Event Validation Results Loaded (2019-05-04 vs. 2020-08-28)")
    with col2:
        html_map = MAPS_DIR / "bhubaneswar_study_area.html"
        if html_map.exists():
            st.components.v1.html(html_map.read_text(encoding="utf-8"), height=360, scrolling=True)
            st.caption("Bhubaneswar Municipal Corporation 4-Quadrant Spatial Holdout Map")
        else:
            st.info("Interactive map HTML not bundled in this minimal deployment.")


# ------------------------------------------------------------------
# 2. Flood Detection
# ------------------------------------------------------------------
elif selected_section == "2. Flood Detection":
    st.subheader("2. Flood Detection (Otsu, Dual-Pol Δσ⁰ & U-Net)")
    sar_json = _load_json_safe(MODELS_DIR / "sar_evaluation_results.json")
    cross_json = _load_json_safe(MODELS_DIR / "cross_event_validation_results.json")

    if sar_json:
        st.markdown("##### Historical Benchmark: Cyclone Fani (`2019-05-04`, Verified Historical Data)")
        rows = []
        for label, key in [
            ("Otsu Thresholding (VV)", "otsu_baseline"),
            ("Dual-Pol Change Detection (Δσ⁰)", "change_detection"),
            ("PyTorch U-Net (NE Spatial Holdout)", "unet_spatial_holdout"),
            ("PyTorch U-Net (Full Scene)", "unet_full_scene"),
        ]:
            m = sar_json.get(key, {})
            if m:
                rows.append({
                    "Method": label,
                    "IoU": m.get("iou"),
                    "Dice (F1)": m.get("dice_score"),
                    "Precision": m.get("precision"),
                    "Recall": m.get("recall"),
                    "Predicted Flood px": m.get("predicted_flood_pixels"),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("Run `python -m src.models.run_sar_pipeline` or check `artifacts/models/sar_evaluation_results.json`.")

    if cross_json and "events" in cross_json:
        st.markdown("##### Cross-Event Temporal Validation (`2020-08-28` Monsoon Peak)")
        m_2020 = cross_json["events"].get("monsoon_peak_20200828", {})
        c_rows = []
        for label, key in [
            ("Otsu VV", "otsu_vv"),
            ("Dual-Pol Change Detection", "change_detection_delta_vv"),
            ("PyTorch U-Net (Zero-Shot from 2019)", "unet_zero_shot_full_scene"),
        ]:
            m = m_2020.get(key, {})
            if isinstance(m, dict) and "iou" in m:
                c_rows.append({
                    "Method": label,
                    "IoU": m["iou"],
                    "Dice (F1)": m["dice_score"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "Accuracy": m["accuracy"],
                })
        if c_rows:
            st.dataframe(pd.DataFrame(c_rows), use_container_width=True)
    else:
        st.info("Run `python -m src.models.run_cross_event_validation` to generate 2020 cross-event metrics.")


# ------------------------------------------------------------------
# 3. SAR Satellite Image Upload
# ------------------------------------------------------------------
elif selected_section == "3. SAR Satellite Image Upload":
    st.subheader("3. SAR Satellite Image Upload (In-Memory Processing)")
    st.caption("Accepted formats: GeoTIFF (`.tif`, `.tiff`) or NumPy (`.npy`), max 25 MB per band. Files remain strictly in memory.")

    col_u1, col_u2, col_u3 = st.columns(3)
    vv_file = col_u1.file_uploader("Event VV Band (dB)", type=["tif", "tiff", "npy"], key="up_vv")
    vh_file = col_u2.file_uploader("Event VH Band (dB)", type=["tif", "tiff", "npy"], key="up_vh")
    dry_file = col_u3.file_uploader("Optional Dry Reference VV (dB)", type=["tif", "tiff", "npy"], key="up_dry")

    if st.button("Validate & Load Uploaded SAR Imagery", type="primary"):
        if vv_file is None or vh_file is None:
            st.error("Both Event VV and Event VH bands are required.")
        else:
            with st.spinner("Validating uploaded SAR arrays..."):
                vv_arr, err_vv = load_uploaded_raster_bytes(vv_file.name, vv_file.getvalue())
                vh_arr, err_vh = load_uploaded_raster_bytes(vh_file.name, vh_file.getvalue())
                dry_arr, err_dry = (
                    load_uploaded_raster_bytes(dry_file.name, dry_file.getvalue())
                    if dry_file is not None
                    else (None, None)
                )
                errors = [e for e in (err_vv, err_vh, err_dry) if e]
                if errors:
                    for e in errors:
                        st.error(e)
                elif vv_arr is not None and vh_arr is not None and vv_arr.shape != vh_arr.shape:
                    st.error(f"Shape mismatch: VV {vv_arr.shape} vs VH {vh_arr.shape}.")
                elif dry_arr is not None and vv_arr is not None and dry_arr.shape != vv_arr.shape:
                    st.error(f"Dry reference shape {dry_arr.shape} does not match VV {vv_arr.shape}.")
                else:
                    st.session_state["uploaded_sar"] = {"VV": vv_arr, "VH": vh_arr, "dry_VV": dry_arr}
                    st.success(f"Loaded validated SAR imagery of shape {vv_arr.shape} in memory.")

    if st.session_state["uploaded_sar"] is not None:
        sat = st.session_state["uploaded_sar"]
        _render_sar_scene_plots(sat["VV"], sat["VH"], sat.get("dry_VV"))


# ------------------------------------------------------------------
# 4. Flood Extent Visualization
# ------------------------------------------------------------------
elif selected_section == "4. Flood Extent Visualization":
    st.subheader("4. Flood Extent Visualization")
    if st.session_state["uploaded_sar"] is not None:
        sat = st.session_state["uploaded_sar"]
        vv = sat["VV"]
        dry_vv = sat.get("dry_VV")
        st.info("Rendering flood extent from user-uploaded SAR imagery:")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from src.models.otsu_detector import OtsuSARDetector
        from src.prediction.sar_change_detection import SARChangeDetector
        otsu_mask, thresh = OtsuSARDetector("VV").detect_water_mask(vv)
        fig, axes = plt.subplots(1, 2 if dry_vv is not None else 1, figsize=(10, 4))
        if dry_vv is not None:
            chg_mask, _, chg_stats = SARChangeDetector().detect_inundation_mask(vv, dry_vv)
            axes[0].imshow(otsu_mask, cmap="Blues")
            axes[0].set_title(f"Otsu Water Mask (T={thresh:.2f} dB)")
            axes[1].imshow(chg_mask, cmap="Blues")
            axes[1].set_title(f"Δσ⁰ Flood Mask ({chg_stats['inundation_percentage']:.2f}%)")
        else:
            axes.imshow(otsu_mask, cmap="Blues")
            axes.set_title(f"Otsu Water Mask (T={thresh:.2f} dB)")
        st.pyplot(fig)
        plt.close(fig)
    else:
        comp_plot = PLOTS_DIR / "sar_inundation_comparison.png"
        if comp_plot.exists():
            st.image(str(comp_plot), caption="Historical Cyclone Fani (2019-05-04) SAR Flood Extent Comparison", use_container_width=True)
        else:
            st.info("Upload SAR imagery in Section 3 or provide benchmark plots under `artifacts/plots/`.")


# ------------------------------------------------------------------
# 5. Flood Risk Analysis
# ------------------------------------------------------------------
elif selected_section == "5. Flood Risk Analysis":
    st.subheader("5. Flood Risk Analysis (Multi-Agent Execution)")
    st.warning("Note: Select between user-uploaded SAR data or clearly labeled synthetic **DEMO DATA** profiles.")

    mode = st.radio(
        "Input Source",
        ["DEMO DATA: Severe Cyclone Profile", "DEMO DATA: Moderate Profile", "DEMO DATA: Low Profile", "Use Uploaded SAR + Manual Inputs"],
    )
    rain_today = st.number_input("24-hr Rainfall (mm)", min_value=0.0, max_value=500.0, value=95.0)
    elev_m = st.number_input("Mean Elevation (m)", min_value=0.0, max_value=300.0, value=20.0)
    slope_deg = st.number_input("Mean Slope (deg)", min_value=0.0, max_value=60.0, value=1.2)
    twi_val = st.number_input("Mean TWI", min_value=1.0, max_value=25.0, value=12.5)

    if st.button("Run Complete 7-Agent LangGraph Workflow", type="primary"):
        if mode == "Use Uploaded SAR + Manual Inputs":
            if st.session_state["uploaded_sar"] is None:
                st.error("Please upload SAR bands in Section 3 first.")
                raw_payload = None
            else:
                sat = st.session_state["uploaded_sar"]
                shape = sat["VV"].shape
                raw_payload = {
                    "satellite_images": {k: v for k, v in sat.items() if v is not None},
                    "dem": np.full(shape, elev_m, dtype=np.float32),
                    "slope": np.full(shape, slope_deg, dtype=np.float32),
                    "twi": np.full(shape, twi_val, dtype=np.float32),
                    "rainfall": [rain_today],
                    "coordinates": {"lat": 20.25, "lon": 85.83},
                    "crs": "EPSG:4326",
                    "timestamp": "2023-08-01T12:00:00+00:00",
                    "metadata": {"source": "User Uploaded SAR Raster", "acquisition_date": "2023-08-01"},
                }
        else:
            raw_payload = build_demo_scenario_inputs(mode)

        if raw_payload is not None:
            with st.spinner("Executing 7-Agent LangGraph Pipeline..."):
                st.session_state["workflow_result"] = execute_workflow_from_ui(raw_payload)
            st.success("Multi-agent LangGraph assessment completed.")

    wf = st.session_state.get("workflow_result")
    if wf:
        pred = wf.get("flood_prediction") or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Level", str(pred.get("risk_level")))
        c2.metric("Risk Score (0-100)", str(pred.get("risk_score")))
        c3.metric("Validation Status", str((wf.get("validation") or {}).get("status")))
        st.write("**Explanation:**", pred.get("explanation"))
        st.json({
            "hazard_assessment": pred.get("hazard_assessment"),
            "exposure_assessment": pred.get("exposure_assessment"),
            "vulnerability_assessment": pred.get("vulnerability_assessment"),
            "data_limitations": pred.get("data_limitations"),
        })


# ------------------------------------------------------------------
# 6. Uncertainty Assessment
# ------------------------------------------------------------------
elif selected_section == "6. Uncertainty Assessment":
    st.subheader("6. Uncertainty Assessment (Deep Ensembles, Entropy & Conformal Sets)")
    wf = st.session_state.get("workflow_result")
    if wf and wf.get("uncertainty"):
        unc = wf["uncertainty"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Uncertainty Level", str(unc.get("uncertainty_level")))
        c2.metric("Uncertainty Score (bits)", str(unc.get("uncertainty_score")))
        c3.metric("High Uncertainty Flag", str(unc.get("is_high_uncertainty")))
        st.write("**Explanation:**", unc.get("uncertainty_explanation"))
        if unc.get("uncertainty_warnings"):
            for w in unc["uncertainty_warnings"]:
                st.warning(w)
    else:
        st.info("Run the workflow in Section 5 to view instance-level uncertainty outputs.")

    col_p1, col_p2 = st.columns(2)
    rel_plot = UNCERTAINTY_DIR / "reliability_diagram.png"
    conf_plot = UNCERTAINTY_DIR / "conformal_coverage_comparison.png"
    if rel_plot.exists():
        col_p1.image(str(rel_plot), caption="Phase 7 Deep Ensemble Reliability Diagram (ECE=0.0005)", use_container_width=True)
    if conf_plot.exists():
        col_p2.image(str(conf_plot), caption="Phase 7 Conformal Coverage vs. Spatial Block Shift", use_container_width=True)


# ------------------------------------------------------------------
# 7. Explainable AI
# ------------------------------------------------------------------
elif selected_section == "7. Explainable AI":
    st.subheader("7. Explainable AI (SHAP, Captum & Component Attribution)")
    wf = st.session_state.get("workflow_result")
    if wf and wf.get("explanations"):
        xai = wf["explanations"]
        st.write("**Method:**", xai.get("explanation_method"))
        st.write("**Summary:**", xai.get("plain_language_summary"))
        if xai.get("top_drivers"):
            st.dataframe(pd.DataFrame(xai["top_drivers"]), use_container_width=True)
        if xai.get("modality_contributions"):
            st.dataframe(pd.DataFrame(xai["modality_contributions"]), use_container_width=True)
    else:
        st.info("Run the workflow in Section 5 to inspect instance explanations.")

    col_x1, col_x2 = st.columns(2)
    shap_p = EXPLAIN_DIR / "shap_global_feature_importance.png"
    mod_p = EXPLAIN_DIR / "multimodal_modality_contributions.png"
    if shap_p.exists():
        col_x1.image(str(shap_p), caption="Phase 8 Global SHAP Feature Importance", use_container_width=True)
    if mod_p.exists():
        col_x2.image(str(mod_p), caption="Phase 8 Multimodal Attribution Share", use_container_width=True)


# ------------------------------------------------------------------
# 8. Evidence Retrieval / RAG Chatbot
# ------------------------------------------------------------------
elif selected_section == "8. Evidence Retrieval / RAG Chatbot":
    st.subheader("8. Evidence Retrieval / RAG Chatbot (NDMA, IMD & OSDMA Corpus)")
    query = st.text_input(
        "Ask a flood preparedness or SOP question:",
        value="What are the OSDMA dewatering pump and NDMA early warning guidelines?",
    )
    top_k = st.slider("Top-K passages", min_value=1, max_value=8, value=4)
    if st.button("Retrieve Grounded Evidence", type="primary"):
        with st.spinner("Searching ChromaDB + BM25 Hybrid Index..."):
            from src.agents.evidence_retrieval_agent import EvidenceRetrievalAgent
            rag_res = EvidenceRetrievalAgent().retrieve(query=query, top_k=top_k)
        st.info(rag_res.get("provenance_separation_notice", ""))
        st.markdown("#### Grounded AI Summary")
        st.write(rag_res.get("ai_summary"))
        st.markdown("#### Verbatim Retrieved Passages")
        for p in rag_res.get("retrieved_passages", []):
            meta = p.get("metadata", {})
            st.markdown(
                f"**{p.get('citation_id')} {meta.get('organization', 'Unknown')} — {meta.get('title', '')}** "
                f"(hybrid score={p.get('score')})"
            )
            st.code(p.get("text", ""), language="text")
        if rag_res.get("citations"):
            st.markdown("#### Verified Citations")
            st.dataframe(pd.DataFrame(rag_res["citations"]), use_container_width=True)


# ------------------------------------------------------------------
# 9. Disaster Response Recommendations
# ------------------------------------------------------------------
elif selected_section == "9. Disaster Response Recommendations":
    st.subheader("9. Disaster Response Recommendations")
    wf = st.session_state.get("workflow_result")
    if wf and wf.get("response_recommendations"):
        resp = wf["response_recommendations"]
        st.warning(resp.get("authority_notice", "Decision support only."))
        st.write("**Uncertainty Caveat:**", resp.get("uncertainty_caveat"))
        recs = resp.get("recommendations", {})
        for horizon in ("immediate", "short_term", "preparedness"):
            items = recs.get(horizon, [])
            if items:
                st.markdown(f"##### {horizon.replace('_', ' ').title()}")
                for item in items:
                    st.markdown(f"- {item['action']} *(Grounding: {item['grounding']}; Citations: {item['citation_ids']})*")
    else:
        st.info("Run the workflow in Section 5 to generate evidence-grounded disaster recommendations.")


# ------------------------------------------------------------------
# 10. AI Intelligence Report
# ------------------------------------------------------------------
elif selected_section == "10. AI Intelligence Report":
    st.subheader("10. AI Intelligence Report (Markdown & PDF Export)")
    wf = st.session_state.get("workflow_result")
    if wf and wf.get("generated_report"):
        rep = wf["generated_report"]
        md_text = rep.get("markdown_report", "")
        from src.agents.report_generation_agent import ReportGenerationAgent
        pdf_bytes = ReportGenerationAgent().generate_pdf_bytes(rep)

        col_d1, col_d2 = st.columns(2)
        col_d1.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name="aquaguard_flood_intelligence_report.pdf",
            mime="application/pdf",
        )
        col_d2.download_button(
            "Download Markdown Report",
            data=md_text,
            file_name="aquaguard_flood_intelligence_report.md",
            mime="text/markdown",
        )
        st.markdown("---")
        st.markdown(md_text)
    else:
        st.info("Run the workflow in Section 5 to compile and download the 11-section AI Intelligence Report.")


# ------------------------------------------------------------------
# 11. About AquaGuard AI
# ------------------------------------------------------------------
elif selected_section == "11. About AquaGuard AI":
    st.subheader("11. About AquaGuard AI")
    st.markdown(
        """
        **AquaGuard AI** is an M.Tech CSE (Artificial Intelligence & Data Science) research framework
        focused on Bhubaneswar Municipal Corporation (BMC), Odisha, India.
        - **Core Capabilities:** Sentinel-1 SAR inundation mapping, leakage-free spatial ML,
          5-member Deep Ensembles, split conformal prediction, SHAP/Captum explainability,
          hybrid BM25+ChromaDB RAG over NDMA/IMD/OSDMA guidelines, and 7-agent LangGraph orchestration.
        - **License:** MIT License (`LICENSE`).
        - **Ethical Scope:** Strict distinction between retrospective research benchmarks, synthetic demo profiles,
          and statutory emergency warnings issued by OSDMA/IMD.
        """
    )


# ------------------------------------------------------------------
# 12. Research Methodology
# ------------------------------------------------------------------
elif selected_section == "12. Research Methodology":
    st.subheader("12. Research Methodology")
    st.markdown(
        """
        1. **Geospatial Harmonization:** Copernicus GLO-30 DEM derivatives (Slope, Aspect, TWI, Curvature),
           ESA WorldCover 10m imperviousness/runoff, and IMD rainfall partitioned into 4 non-overlapping spatial blocks (NW, NE, SW, SE).
        2. **SAR Inundation Intelligence:** Radiometric calibration to $\\sigma^0$ (dB), Lee speckle filtering,
           Otsu thresholding, dual-polarization change detection ($\\Delta \\sigma^0 \\le -3\\text{ dB}$), PyTorch U-Net,
           and zero-shot cross-event validation (`2019-05-04` Cyclone Fani $\\rightarrow$ `2020-08-28` Monsoon Peak).
        3. **Uncertainty & Conformal Shift Audit:** Epistemic mutual information vs. aleatoric entropy decomposition
           combined with spatial cross-conformal evaluation revealing exchangeability shifts across drainage zones.
        4. **Explainable & Grounded Agency:** TreeSHAP + Captum Integrated Gradients consistency/monotonicity audits
           coupled with LangGraph stateful orchestration and citation-verified RAG retrieval.
        """
    )
