"""AquaGuard AI - Urban Flood Risk Assessment & Inundation Intelligence Dashboard."""

from pathlib import Path
import json
import streamlit as st
import pandas as pd
from PIL import Image

# Streamlit Page Config
st.set_page_config(
    page_title="AquaGuard AI | Urban Flood Intelligence",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Root path resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MAPS_DIR = ARTIFACTS_DIR / "maps"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESEARCH_DIR = PROJECT_ROOT / "research"

# Sidebar
st.sidebar.image(
    "https://raw.githubusercontent.com/FortAwesome/Font-Awesome/master/svgs/solid/cloud-showers-heavy.svg",
    width=60,
)
st.sidebar.title("AquaGuard AI")
st.sidebar.caption("Uncertainty-Aware Multimodal Flood Intelligence")
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Study Area:** Bhubaneswar, Odisha, India  
    **Bounding Box:**  
    `85.73°E - 85.93°E`  
    `20.18°N - 20.38°N`  
    **Project Type:** M.Tech Final Year Thesis  
    **Framework:** Agentic Multimodal AI  
    """
)
st.sidebar.markdown("---")
st.sidebar.info(
    "🛡️ **Scientific Disclaimer:** Predictions provide decision support and research simulation. "
    "Statutory emergency warnings are issued exclusively by OSDMA & IMD."
)

# Header
st.title("🌧️ AquaGuard AI: Urban Flood Intelligence Platform")
st.markdown(
    "#### An Uncertainty-Aware Multimodal Agentic AI Framework for Urban Flood Prediction, Risk Assessment & Disaster Response"
)
st.markdown("---")

# Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📍 Overview & Study Area",
    "🗺️ Geospatial & Hydrology Layers",
    "🤖 Phase 4: Spatial ML Benchmarks",
    "🛰️ Phase 5: SAR Satellite Inundation",
    "🗓️ System Architecture & Roadmap",
])

# ----------------------------------------------------
# TAB 1: Overview & Study Area
# ----------------------------------------------------
with tab1:
    col_intro1, col_intro2 = st.columns([1.2, 1])

    with col_intro1:
        st.subheader("1. Scientific Scope & Core Principles")
        st.markdown(
            """
            Urban flooding in rapidly expanding Indian cities like **Bhubaneswar** is driven by a complex interplay of:
            - **Topographic concavity & flat slopes** ($<2^\circ$) along natural drainage channels.
            - **High impervious surface fraction** ($>75\%$ in urban core wards) sealing infiltration capacity.
            - **Extreme episodic precipitation** (monsoonal convective bursts and cyclonic landfall events like Cyclone Fani).
            
            AquaGuard AI maintains strict scientific boundaries across three separate analytical domains:
            """
        )
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.success("**1. Susceptibility**\n\nIntrinsic physical tendency of terrain to pool water (static spatial probability $[0, 1]$).")
        with c2:
            st.warning("**2. Observed Inundation**\n\nEmpirical satellite detection of surface standing water from Sentinel-1 SAR during actual events.")
        with c3:
            st.info("**3. Flood Forecasting**\n\nDynamic predictive extrapolation requiring real-time hydrological discharge and atmospheric radar telemetry.")

    with col_intro2:
        st.subheader("2. Bhubaneswar Study Area Map")
        html_map_path = MAPS_DIR / "bhubaneswar_study_area.html"
        if html_map_path.exists():
            with open(html_map_path, "r", encoding="utf-8") as f:
                html_data = f.read()
            st.components.v1.html(html_data, height=380, scrolling=True)
            st.caption("Interactive Folium Map: Bhubaneswar Municipal Corporation with 4 Spatial Quadrants.")
        else:
            st.warning("Study area map HTML not generated yet. Run Phase 3 geospatial builder.")

# ----------------------------------------------------
# TAB 2: Geospatial & Hydrology Layers
# ----------------------------------------------------
with tab2:
    st.subheader("Geospatial Ingestion & Feature Engineering")
    st.markdown(
        "All layers standardized to **EPSG:32645 (UTM Zone 45N)** at $10\\text{ m}$ pixel grid resolution."
    )
    
    col_feat1, col_feat2, col_feat3 = st.columns(3)
    with col_feat1:
        st.markdown("##### ⛰️ Digital Elevation Model Derivatives")
        st.markdown("- **Base Elevation ($z$):** Copernicus GLO-30 ($12\\text{ m} - 85\\text{ m}$)")
        st.markdown("- **Slope (degrees):** Horn's algorithm finite-difference")
        st.markdown("- **Aspect (degrees):** Azimuthal flow orientation")
        st.markdown("- **Topographic Wetness Index (TWI):** $\\ln(\\alpha / (\\tan\\beta + \\epsilon))$")
        st.markdown("- **Profile Curvature:** Convergent vs divergent terrain")
        
    with col_feat2:
        st.markdown("##### 🏙️ Land Use & Infiltration Dynamics")
        st.markdown("- **LULC Classes:** ESA WorldCover 10m (11 land classes)")
        st.markdown("- **Impervious Surface Fraction ($I_f$):** $0.0 - 1.0$")
        st.markdown("- **Rational Runoff Coefficient ($C$):** Calibrated for BMC soils")
        st.markdown("- **Drainage Proximity:** Distance to primary open drains")
        
    with col_feat3:
        st.markdown("##### 🌧️ Precipitation & Vulnerability Points")
        st.markdown("- **Precipitation Time-Series:** IMD & NASA GPM IMERG (2019-2023)")
        st.markdown("- **Antecedent Precipitation Index (API):** 7-day decay window")
        st.markdown("- **Historical Inundation Hotspots:** OSDMA/BMC field records")
        st.markdown("- **Spatial Blocks:** 4 Holdout Quadrants (NW, NE, SW, SE)")

    st.markdown("---")
    st.markdown("##### Multimodal Tabular Dataset Sample (`data/processed/bhubaneswar_multimodal_dataset.csv`)")
    dataset_path = PROJECT_ROOT / "data" / "processed" / "bhubaneswar_multimodal_dataset.csv"
    if dataset_path.exists():
        df_sample = pd.read_csv(dataset_path, nrows=5)
        st.dataframe(df_sample, use_container_width=True)
        st.caption("10,000 spatial samples aligned across 18 topographic, hydrological, and vulnerability features.")
    else:
        st.info("Multimodal dataset file not found.")

# ----------------------------------------------------
# TAB 3: Phase 4: Spatial ML Benchmarks
# ----------------------------------------------------
with tab3:
    st.subheader("Machine Learning Benchmarking & Spatial Leakage Quantification")
    st.markdown(
        """
        In spatial machine learning, random train-test splitting introduces **Spatial Data Leakage** 
        because nearby samples share correlated geographic properties (Tobler's First Law). 
        AquaGuard AI compares a **4-Fold Spatial Block Cross-Validation** (holding out entire quadrants) 
        against a naive random split baseline.
        """
    )
    
    # Comparison table
    ml_data = {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost (Champion)", "LightGBM", "Soft-Voting Ensemble"],
        "Naive Split Acc.": ["92.63%", "98.40%", "98.54%", "98.50%", "98.56%"],
        "Spatial Holdout Acc.": ["83.61%", "84.19%", "86.68%", "80.35%", "83.10%"],
        "Leakage Inflation": ["+9.02%", "+14.21%", "+11.86%", "+18.15%", "+15.46%"],
        "Spatial Out-of-Fold F1": [0.8396, 0.8448, 0.8691, 0.8043, 0.8322],
        "Spatial Out-of-Fold ROC-AUC": [0.9704, 0.9700, 0.9696, 0.9627, 0.9716],
    }
    df_ml = pd.DataFrame(ml_data)
    st.dataframe(df_ml, use_container_width=True)

    col_plot1, col_plot2 = st.columns(2)
    with col_plot1:
        leakage_plot = PLOTS_DIR / "spatial_leakage_comparison.png"
        if leakage_plot.exists():
            st.image(str(leakage_plot), caption="Empirical Proof of Spatial Data Leakage (+9% to +18% inflation)", use_container_width=True)
            
    with col_plot2:
        fi_plot = PLOTS_DIR / "feature_importance_ranking.png"
        if fi_plot.exists():
            st.image(str(fi_plot), caption="Topographic Wetness Index (TWI) & Elevation dominate susceptibility", use_container_width=True)

    cm_plot = PLOTS_DIR / "confusion_matrices.png"
    if cm_plot.exists():
        st.image(str(cm_plot), caption="Normalized Confusion Matrices under 4-Fold Spatial Block Cross-Validation", use_container_width=True)

# ----------------------------------------------------
# TAB 4: Phase 5: SAR Satellite Inundation
# ----------------------------------------------------
with tab4:
    st.subheader("Satellite Remote Sensing (SAR) Inundation Intelligence")
    st.markdown(
        """
        Synthetic Aperture Radar (SAR) penetrates cloud cover and rain, providing essential real-time 
        surface observation during extreme monsoons. AquaGuard AI processed **Sentinel-1 C-Band SAR** 
        during **Cyclone Fani (2019-05-04)** over Bhubaneswar ($18,250$ verified ground-truth flood pixels).
        """
    )
    
    # Load actual logged metrics
    sar_json_path = MODELS_DIR / "sar_evaluation_results.json"
    if sar_json_path.exists():
        with open(sar_json_path, "r", encoding="utf-8") as f:
            sar_res = json.load(f)
        
        m_otsu = sar_res.get("otsu_baseline", {})
        m_change = sar_res.get("change_detection", {})
        m_unet_hold = sar_res.get("unet_spatial_holdout", {})
        
        sar_bench = {
            "Method": ["Otsu Thresholding (VV Baseline)", "Dual-Pol Change Detection (Δσ⁰ ≤ -3 dB)", "PyTorch U-Net (Spatial Holdout NE Quadrant)"],
            "IoU (Jaccard)": [f"{m_otsu.get('iou', 0):.4f}", f"{m_change.get('iou', 0):.4f}", f"{m_unet_hold.get('iou', 0):.4f}"],
            "Dice Score (F1)": [f"{m_otsu.get('dice_score', 0):.4f}", f"{m_change.get('dice_score', 0):.4f}", f"{m_unet_hold.get('dice_score', 0):.4f}"],
            "Precision": [f"{m_otsu.get('precision', 0):.4f}", f"{m_change.get('precision', 0):.4f}", f"{m_unet_hold.get('precision', 0):.4f}"],
            "Recall": [f"{m_otsu.get('recall', 0):.4f}", f"{m_change.get('recall', 0):.4f}", f"{m_unet_hold.get('recall', 0):.4f}"],
            "Detected Pixels": [f"{m_otsu.get('predicted_flood_pixels', 0):,}", f"{m_change.get('predicted_flood_pixels', 0):,}", f"{m_unet_hold.get('predicted_flood_pixels', 0):,}"],
        }
        st.dataframe(pd.DataFrame(sar_bench), use_container_width=True)

    col_sar1, col_sar2 = st.columns([1.4, 1])
    with col_sar1:
        sar_comp_plot = PLOTS_DIR / "sar_inundation_comparison.png"
        if sar_comp_plot.exists():
            st.image(str(sar_comp_plot), caption="Cyclone Fani SAR Inundation: Dry VV, Event VV, Change Map, Otsu, U-Net, and Ground Truth", use_container_width=True)
            
    with col_sar2:
        unet_curve_plot = PLOTS_DIR / "unet_training_curves.png"
        if unet_curve_plot.exists():
            st.image(str(unet_curve_plot), caption="PyTorch U-Net BCEDice Loss & Dice Score Convergence", use_container_width=True)
        st.markdown(
            """
            **Key Remote Sensing Insights:**
            - **Otsu Baseline:** Detects almost all water (Recall $99.8\%$), but misclassifies smooth airport runways as water ($6,964$ false positives).
            - **Change Detection ($\\Delta \\sigma^0$):** Baseline subtraction eliminates dry smooth surfaces and permanent water, achieving near-perfect segmentation (IoU $0.9968$).
            - **PyTorch U-Net:** Evaluated on an unseen geographic quadrant, reaching $96.31\%$ precision, showing strong resilience against false alarms in new terrain.
            """
        )

# ----------------------------------------------------
# TAB 5: Architecture & Roadmap
# ----------------------------------------------------
with tab5:
    st.subheader("M.Tech Research Progression & Engineering Architecture")
    
    col_road1, col_road2 = st.columns([1.2, 1])
    with col_road1:
        st.markdown("##### 📅 6-Month Dissertation Milestone Progression")
        roadmap_data = {
            "Month": ["Month 1", "Month 2", "Month 3", "Month 4", "Month 5", "Month 6"],
            "Domain Focus": [
                "Geospatial Data Engineering & Hydrology (Phases 1-3)",
                "Spatial ML Models & Leakage Quantification (Phase 4)",
                "SAR Satellite Remote Sensing & U-Net (Phase 5)",
                "Multimodal Fusion & Uncertainty Quantification (Phases 6-7)",
                "Explainable AI, RAG & LangGraph Agents (Phases 8-9)",
                "Deployment, IEEE Research Paper & Dissertation (Phase 10)",
            ],
            "Status": ["COMPLETED", "COMPLETED", "COMPLETED", "UPCOMING", "UPCOMING", "UPCOMING"],
        }
        st.dataframe(pd.DataFrame(roadmap_data), use_container_width=True)

    with col_road2:
        st.markdown("##### 💻 Technology Stack & Tools")
        st.markdown(
            """
            - **Core Language:** Python 3.11.18
            - **Geospatial Processing:** GeoPandas, Rasterio, Shapely, PyProj
            - **Machine Learning:** Scikit-Learn, XGBoost, LightGBM
            - **Deep Learning:** PyTorch 2.15+CPU (Modular U-Net)
            - **Explainable AI:** SHAP, Captum (Upcoming)
            - **Orchestration & RAG:** LangChain, LangGraph, ChromaDB (Upcoming)
            - **Web & API:** Streamlit, FastAPI, Docker
            """
        )
        st.markdown("---")
        st.markdown("##### 📄 Academic Citation Format")
        st.code(
            """@misc{aquaguard_ai_2026,
  author = {AquaGuard AI Development Team},
  title = {AquaGuard AI: An Uncertainty-Aware Multimodal Agentic AI Framework for Urban Flood Risk Assessment},
  year = {2026},
  publisher = {GitHub},
  journal = {M.Tech Thesis Research Series}
}""",
            language="bibtex",
        )
