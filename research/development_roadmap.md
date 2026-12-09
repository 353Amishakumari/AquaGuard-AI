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
| **Month 4 (Part A)** | Multimodal Feature Fusion & Ablation Benchmarks | Phase 6 (Multimodal Feature Fusion) | • Early feature-level fusion (19 multimodal features)<br>• Late decision-level fusion (SAR, DEM, LULC experts)<br>• 5 baseline ablation study under 4-fold Spatial Block CV<br>• Georeferenced flood risk GeoTIFF maps | **COMPLETED** |
| **Month 4 (Part B)** | Uncertainty Quantification & Conformal Prediction | Phase 7 (Uncertainty Quantification) | • 5-Member Deep Ensemble (M=5) with spatial block holdout<br>• Epistemic vs Aleatoric uncertainty decomposition (Mutual Info & Entropy)<br>• Split Conformal Prediction (90%, 95%, 99% coverage guarantees)<br>• Reliability diagrams & ECE calibration benchmarking | **COMPLETED** |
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

### Month 4 (Part A): Multimodal Feature Fusion (Phase 6) [Completed]
- **Objective**: Unify static environmental susceptibility with dynamic SAR inundation observations across 4 modalities.
- **Key Accomplishments**:
  1. Built spatial alignment pipeline standardizing SAR, DEM, LULC, and Rainfall into a 12,000-sample balanced dataset (`bhubaneswar_multimodal_fusion_dataset.csv`).
  2. Implemented Early Feature Fusion evaluating 19 multimodal features under 4-fold Spatial Block Cross-Validation (Accuracy: 99.86%, Macro-F1: 0.9984, ROC-AUC: 0.9998).
  3. Implemented Late Decision-Level Fusion with 3 domain experts (SAR, DEM Hydrology, LULC & Rainfall) across 3 combination strategies: soft voting, weighted soft-voting, and meta-learner stacking.
  4. Conducted 5-experiment ablation benchmark proving that combining SAR with DEM hydrology eliminates false alarms on flat urban surfaces and radar shadow corridors.
  5. Exported publication-grade feature correlation matrices, ablation bar plots, and georeferenced flood risk GeoTIFF rasters (`bhubaneswar_full_multimodal_flood_risk.tif`).
  6. Added 18 automated unit tests bringing project test coverage to 45 passing tests.

### Month 4 (Part B): Uncertainty Quantification & Conformal Prediction (Phase 7) [Completed]
- **Objective**: Quantify predictive uncertainty, isolate epistemic lack-of-knowledge from aleatoric observation noise, and establish distribution-free coverage guarantees.
- **Key Accomplishments**:
  1. Implemented 5-Member Deep Ensemble (`DeepEnsemble`) in PyTorch trained across 4-fold Spatial Block Cross-Validation (Accuracy: 99.92%, Macro-F1: 0.9992, ROC-AUC: 0.9997, Brier: 0.0007).
  2. Formulated information-theoretic uncertainty decomposition separating total Shannon entropy ($H(\bar{p})$) into epistemic mutual information ($I(y, \mathbf{w} \mid x)$) and aleatoric expected entropy ($\mathbb{E}[H(p)]$).
  3. Built inductive Split Conformal Prediction (`SplitConformalClassifier`) with finite-sample corrections at 90%, 95%, and 99% nominal coverage levels.
  4. Conducted spatial cross-conformal block shifts analysis, quantifying empirical exchangeability degradation under spatial autocorrelation.
  5. Evaluated model calibration (ECE = 0.0005, NLL = 0.0054) and exported reliability curves and confidence histograms.
  6. Generated 4 georeferenced GeoTIFF uncertainty layers (`deep_ensemble_flood_prob.tif`, `epistemic_uncertainty_mi.tif`, `aleatoric_uncertainty_entropy.tif`, `conformal_prediction_sets_95.tif`).
  7. Added automated unit tests bringing test coverage to 62 passing tests.

### Month 5 (Part A): Explainable AI — SHAP & Captum (Phase 8) [Completed]
- **Objective**: Provide human-interpretable justifications and axiomatic feature attributions across 19 multimodal features.
- **Key Accomplishments**:
  1. Implemented Tree SHAP (`ShapExplainer`) computing cooperative game-theoretic Shapley values and local feature contributions with robust surrogate fallbacks.
  2. Implemented axiomatic gradient attribution via Captum (`CaptumExplainer`) with Integrated Gradients, Saliency maps, Feature Ablation, and perturbation stability testing on PyTorch models.
  3. Built `MultimodalExplainer` disaggregating attributions into 4 domain groups: SAR Radar (82.73%), DEM Topography (12.63%), Landcover (4.64%), and Hydrometeorology (0.00%).
  4. Built `ExplanationEvaluator` verifying 100% strictly monotonic faithfulness ($\text{Spearman }\rho = 1.0000$), high Lipschitz stability ($\text{Cosine Sim} = 0.9978$), and strong cross-method consistency ($\rho = 0.7731$).
  5. Built `ExplanationVisualizer` generating publication figures and georeferenced GeoTIFF `top_explaining_modality.tif`.
  6. Added 10 automated unit tests bringing total repository coverage to **72 passing tests (100% pass rate)**.

### Month 5 (Part B): Evidence-Grounded Disaster RAG (Phase 9) [Upcoming]
- **Objective**: Construct verified document ingestion, chunking, ChromaDB vector retrieval, citation validation, and retrieval metrics (Precision@K, Recall@K, MRR) grounded in NDMA/OSDMA manuals.

### Month 6 (Part A): LangGraph Multi-Agent Orchestration (Phase 10) [Upcoming]
- **Objective**: Build coordinated stateful multi-agent system (Data Intelligence, Flood Assessment, Uncertainty, Explainability, Evidence, Disaster Response, Report Generator).

### Month 6 (Part B): Production Application, Deployment & Final Paper (Phases 11–13) [Upcoming]
- **Phase 11**: Streamlit frontend + FastAPI backend.
- **Phase 12**: Containerization with Docker & Cloud Deployment.
- **Phase 13**: Cross-event validation (2020 Mahanadi flood spate), statistical ablations, and IEEE/Scopus research manuscript.
- **Objective**: Deliver a production-grade, containerized software system and camera-ready academic thesis/paper.
- **Planned Tasks**:
  1. Develop a high-performance Streamlit Urban Flood Operations Center with interactive Folium map layers and real-time scenario simulation.
  2. Implement FastAPI REST microservices for programmatic model inference and GeoJSON export.
  3. Containerize using multi-stage Docker and Docker Compose.
  4. Finalize academic paper manuscript formatted for IEEE Transactions / Scopus-indexed journal.
  5. Prepare final M.Tech thesis document and presentation slide deck.
