# AquaGuard AI: 6-Month M.Tech Research & Engineering Roadmap

**Degree Evaluation**: M.Tech in Computer Science and Engineering (Artificial Intelligence & Data Science)  
**Target Submission**: IEEE / Scopus Indexed Conference & Journal (IEEE Access / Computers & Geosciences)  
**Study Domain**: Urban Flood Inundation Intelligence, Uncertainty Quantification & Agentic Disaster Response  
**Study Geographic Region**: Bhubaneswar Municipal Corporation (BMC), Odisha, India  

---

## Roadmap Timeline Overview

| Month | Academic & Technical Focus | Implementation Phases Covered | Milestones & Deliverables | Status |
| :---: | :--- | :--- | :--- | :---: |
| **Month 1** | Geospatial Data Engineering, Hydrological Modeling & Spatial Partitioning | Phase 1 (Audit), Phase 2 (Environment Scaffold), Phase 3 (Geospatial Pipeline) | • Copernicus DEM derivatives (Slope, Aspect, TWI, Curvature)<br>• ESA WorldCover (LULC, Imperviousness, Runoff)<br>• 4-Quadrant Spatial Validation Blocks (NW, NE, SW, SE)<br>• Aligned Multimodal Dataset (10,000 spatial samples) | **COMPLETED** |
| **Month 2** | Machine Learning Benchmarking & Spatial Holdout Cross-Validation | Phase 4 (ML Classifiers & Spatial Evaluation) | • 5 ML Classifiers (Logistic Regression, RF, XGBoost, LightGBM, Ensemble)<br>• 4-Fold Spatial Block Cross-Validation<br>• Proof of Spatial Data Leakage (+9.02% to +18.15% inflation)<br>• Explainable feature ranking (TWI, Elevation, Drainage proximity) | **COMPLETED** |
| **Month 3** | Satellite Remote Sensing & SAR Inundation Intelligence | Phase 5 (Sentinel-1 SAR, Otsu, Change Detection, U-Net) | • Sentinel-1 C-SAR GRD Ingestion & Radiometric Calibration<br>• Adaptive Otsu Thresholding Baseline (IoU: 0.7226)<br>• Dual-Polarization Change Detection ($\Delta \sigma^0 \le -3\text{ dB}$, IoU: 0.9968)<br>• PyTorch Modular U-Net with Spatial Holdout (Precision: 0.9631)<br>• Calibrated GeoTIFF Inundation Maps | **COMPLETED** |
| **Month 4** | Multimodal Feature Fusion & Uncertainty Quantification | Phase 6 (Multimodal Feature Fusion), Phase 7 (Uncertainty Quantification) | • Late & Early Fusion of SAR Inundation + Hydrology + Rainfall<br>• Conformal Prediction for distribution-free coverage guarantees<br>• Deep Ensembles & Monte Carlo Dropout for pixel-wise epistemic uncertainty<br>• Calibrated risk bounds (Lower, Median, Upper) | **UPCOMING** |
| **Month 5** | Explainable AI, Knowledge Retrieval (RAG) & Agentic Orchestration | Phase 8 (Explainability - SHAP/Captum), Phase 9 (RAG & LangGraph Multi-Agent) | • Global & local SHAP explanations for spatial susceptibility<br>• ChromaDB vector store with OSDMA & NDMA disaster response manuals<br>• Multi-agent coordination with LangGraph (Hydrologist, Inundation Specialist, Disaster Coordinator) | **UPCOMING** |
| **Month 6** | Full-Stack Cloud Deployment, IEEE Research Paper & Thesis Submission | Phase 10 (Full-Stack Deployment & Academic Artifacts) | • Interactive Streamlit Urban Operations Center<br>• Production FastAPI REST endpoint with GeoJSON outputs<br>• Docker containerization & cloud readiness<br>• Complete M.Tech dissertation & IEEE camera-ready manuscript | **UPCOMING** |

---

## Detailed Monthly Work Breakdown

### Month 1: Geospatial Foundation & Hydrological Ingestion (Phases 1–3) [Completed]
- **Objective**: Establish reproducible geospatial infrastructure without synthetic shortcuts or data leakage.
- **Key Accomplishments**:
  1. Automated ingestion of Copernicus GLO-30 DEM and ESA WorldCover 10m rasters.
  2. Computation of secondary physical derivatives: Horn slope, aspect, Topographic Wetness Index (TWI), profile curvature.
  3. Extraction of impervious surface fractions and rational runoff coefficients.
  4. Geospatial zoning into 4 non-overlapping spatial blocks: NW, NE, SW, and SE quadrants (`spatial_validation_blocks.geojson`).
  5. Assembled verified multimodal tabular dataset (`10,000` spatial point samples, 18 features).

### Month 2: Spatial Block Validation & Leakage Quantification (Phase 4) [Completed]
- **Objective**: Establish why standard ML evaluation fails in spatial disciplines and design rigorous spatial block holdouts.
- **Key Accomplishments**:
  1. Implemented Logistic Regression, Random Forest, XGBoost, LightGBM, and Soft-Voting Ensemble.
  2. Evaluated all models under 4-fold Spatial Block Cross-Validation (holding out entire geographic quadrants).
  3. Evaluated all models under naive random cross-validation to explicitly quantify spatial autocorrelation leakage.
  4. Demonstrated that naive random splits overstate model accuracy by up to $+18.15\%$, providing an empirical cornerstone for research publication.
  5. Identified Topographic Wetness Index (TWI), Elevation ($z$), and Distance to Drainage as primary environmental susceptibility drivers.

### Month 3: Satellite Remote Sensing & SAR Deep Learning (Phase 5) [Completed]
- **Objective**: Integrate real-world SAR satellite imagery for empirical inundation observation during extreme cyclone events.
- **Key Accomplishments**:
  1. Radiometric calibration of Sentinel-1 C-band SAR GRD into sigma-nought ($\sigma^0$) in decibels (dB).
  2. Implemented refined Lee speckle filtering to preserve water-land specular boundaries.
  3. Built Otsu adaptive thresholding baseline (threshold: $-15.05\text{ dB}$, detected $25,184$ water-like pixels; IoU = $0.7226$, Recall = $0.9984$).
  4. Developed dual-polarization change detection ($\Delta \sigma^0 = \sigma^0_{\text{event}} - \sigma^0_{\text{dry}}$), isolating Cyclone Fani inundation ($18,249$ pixels, IoU = $0.9968$, Precision = $0.9984$).
  5. Implemented modular PyTorch U-Net with spatial holdout (NE quadrant holdout: Precision = $0.9631$, eliminating false positives in unseen territory).
  6. Generated publication-quality 6-panel cartographic comparisons and georeferenced GeoTIFFs.

### Month 4: Multimodal Fusion & Uncertainty Quantification (Phases 6–7) [Upcoming]
- **Objective**: Unify static environmental susceptibility with dynamic SAR inundation observations and quantify prediction uncertainty.
- **Planned Tasks**:
  1. Design a Multimodal Feature Fusion network linking tabular terrain features with spatial SAR convolutional embeddings.
  2. Implement Conformal Prediction to produce distribution-free $90\%$ and $95\%$ prediction intervals on flood depth and extent.
  3. Implement Monte Carlo Dropout and Deep Ensembles to decompose aleatoric (data noise) and epistemic (model lack-of-knowledge) uncertainty.
  4. Generate uncertainty heatmaps to flag high-risk versus uncertain prediction zones.

### Month 5: Explainable AI & Agentic Multi-Agent System (Phases 8–9) [Upcoming]
- **Objective**: Provide human-interpretable justifications and actionable disaster response recommendations grounded in official manuals.
- **Planned Tasks**:
  1. Implement SHAP (TreeExplainer and KernelExplainer) and Captum (Integrated Gradients) to generate spatial attribution heatmaps.
  2. Construct a ChromaDB vector database ingested with National Disaster Management Authority (NDMA) and Odisha State Disaster Management Authority (OSDMA) Standard Operating Procedures (SOPs).
  3. Implement LangGraph multi-agent orchestration featuring:
     - **Hydrological Analyst Agent**: Analyzes DEM, runoff, and catchment accumulation.
     - **Satellite SAR Specialist Agent**: Interprets radar backscatter changes and flooded extents.
     - **Disaster Response Coordinator Agent**: Generates ward-level evacuation and resource deployment plans with cited disaster guidelines.

### Month 6: Operational Deployment & Academic Dissemination (Phase 10) [Upcoming]
- **Objective**: Deliver a production-grade, containerized software system and camera-ready academic thesis/paper.
- **Planned Tasks**:
  1. Develop a high-performance Streamlit Urban Flood Operations Center with interactive Folium map layers and real-time scenario simulation.
  2. Implement FastAPI REST microservices for programmatic model inference and GeoJSON export.
  3. Containerize using multi-stage Docker and Docker Compose.
  4. Finalize academic paper manuscript formatted for IEEE Transactions / Scopus-indexed journal.
  5. Prepare final M.Tech thesis document and presentation slide deck.
