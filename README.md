# AquaGuard AI
### An AI-Powered SAR Satellite Flood Intelligence, Uncertainty-Aware Risk Assessment, Explainable AI, and Disaster Management System

[![Python Version](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/Orchestration-7--Agent%20LangGraph-blueviolet.svg)](src/workflows/aquaguard_graph.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-U--Net%20%26%20Deep%20Ensemble-orange.svg)](src/models/unet.py)

---

## 1. Project Title
**AquaGuard AI:** An Uncertainty-Aware Multimodal Agentic AI Framework for Urban Flood Risk Assessment, Explainable Intelligence, and Evidence-Grounded Disaster Response.

## 2. Research Abstract
AquaGuard AI unifies Copernicus Sentinel-1 C-band Synthetic Aperture Radar (SAR) flood mapping, spatial block machine learning, deep ensemble uncertainty quantification, split conformal prediction, dual-paradigm explainable AI (TreeSHAP and Captum Integrated Gradients), and hybrid Retrieval-Augmented Generation (BM25 + ChromaDB) inside a 7-agent LangGraph workflow for Bhubaneswar Municipal Corporation (BMC), Odisha, India ($85.73^\circ\text{E}$–$85.93^\circ\text{E}$, $20.18^\circ\text{N}$–$20.38^\circ\text{N}$). Across 4-fold spatial block cross-validation, AquaGuard AI exposes $+9.02\%$ to $+18.15\%$ spatial leakage inflation in naive random splits, achieves $\text{IoU}=0.9968$ via dual-polarization $\Delta\sigma^0$ change detection, achieves $99.92\%$ spatial out-of-fold accuracy ($\text{ECE}=0.0005$) with a 5-member Deep Ensemble, audits spatial conformal coverage shift ($78.24\%$ at $95\%$ nominal), and delivers citation-grounded NDMA/IMD/OSDMA decision support with downloadable PDF intelligence reports.

## 3. Problem Statement
Urban flood assessment during extreme cyclonic and monsoonal events suffers from optical cloud obstruction, smooth-surface false alarms in single-date SAR thresholding, spatial autocorrelation leakage under random train-test splits, uncalibrated neural confidence across geographic zones, and ungrounded AI advisories lacking statutory policy citations.

## 4. Objectives
1. Eliminate spatial proximity leakage using 4-quadrant geographic block holdout validation.
2. Combine SAR inundation detection (Otsu, $\Delta\sigma^0$ change detection, PyTorch U-Net) with hydrological terrain and rainfall features.
3. Quantify epistemic vs. aleatoric uncertainty and audit conformal prediction coverage across spatial blocks.
4. Provide faithful, consistent explanations via TreeSHAP and Captum Integrated Gradients.
5. Coordinate seven specialized LangGraph agents grounded in NDMA, IMD, and OSDMA documents with downloadable PDF reports and a cloud-ready Streamlit/FastAPI interface.

## 5. System Architecture
```text
Raw Multimodal Inputs (SAR VV/VH, DEM, Slope, TWI, Rainfall, Metadata)
   │
   ▼
[1. DataValidationAgent] ──(FAILED)──▶ [validation_failed] ──▶ [End]
   │ (PASSED)
   ▼
[2. FloodRiskAgent] ──▶ [3. UncertaintyAgent] ──▶ [4. ExplainabilityAgent]
   │                                                      │
   ▼                                                      ▼
[7. ReportGenerationAgent] ◀── [6. DisasterResponseAgent] ◀── [5. EvidenceRetrievalAgent]
   │
   ▼
Markdown + ReportLab PDF Intelligence Report / Streamlit UI / FastAPI
```

## 6. Methodology
1. **Geospatial Harmonization (`src/geospatial/`, `src/preprocessing/`):** Copernicus GLO-30 DEM derivatives (Slope, Aspect, TWI, Curvature), ESA WorldCover 10m imperviousness/runoff, IMD rainfall, and 4 spatial blocks (`EPSG:32645` / `EPSG:4326`).
2. **Spatial Leakage Audit (`src/models/`):** Strict 4-fold Spatial Block CV benchmarked against naive stratified splits.
3. **SAR & Multimodal Fusion (`src/prediction/`, `src/models/`):** Otsu VV thresholding, dual-pol $\Delta\sigma^0 \le -3\text{ dB}$ change detection, PyTorch U-Net with NE spatial holdout, and early/late fusion across 19 features.
4. **Uncertainty & Calibration (`src/uncertainty/`):** 5-member Deep Ensemble, Shannon entropy / Mutual Information decomposition, split conformal prediction, and reliability calibration.
5. **XAI & Grounded RAG (`src/explainability/`, `src/rag/`):** TreeSHAP, Captum IG, modality disaggregation, and BM25 + ChromaDB hybrid retrieval.

## 7. AI Agent Architecture (Phase 10 — `src/agents/`)
1. `DataValidationAgent` (`data_validation_agent.py`): Validates required bands, array shapes, numeric rainfall, lat/lon bounds, CRS, non-future ISO-8601 timestamps, and provenance.
2. `FloodRiskAgent` (`flood_risk_agent.py`): Separates **Hazard**, **Exposure**, and **Vulnerability** (`LOW`, `MODERATE`, `HIGH`, `SEVERE`, or `INSUFFICIENT_DATA`).
3. `UncertaintyAgent` (`uncertainty_agent.py`): Computes ensemble entropy/MI, single-model entropy fallback, conformal sets, and empirical calibration metrics.
4. `ExplainabilityAgent` (`explainability_agent.py`): Computes TreeSHAP + Captum IG attributions or exact FloodRiskAgent component contributions.
5. `EvidenceRetrievalAgent` (`evidence_retrieval_agent.py`): Queries NDMA/IMD/OSDMA corpus via BM25 + ChromaDB, separating verbatim passages from summaries.
6. `DisasterResponseAgent` (`disaster_response_agent.py`): Generates priority-tiered, citation-grounded preparedness actions with non-statutory authority notices.
7. `ReportGenerationAgent` (`report_generation_agent.py`): Compiles an 11-section intelligence report with Markdown and ReportLab PDF exports.

## 8. ML Pipeline
- **Phase 4 Spatial ML:** Logistic Regression, Random Forest, XGBoost, LightGBM, Soft-Voting Ensemble (`src/models/run_training.py`).
- **Phase 5 SAR Segmentation:** Otsu VV, Dual-Pol Change Detection, PyTorch U-Net (`src/models/run_sar_pipeline.py`, `src/models/run_cross_event_validation.py`).
- **Phase 6 Multimodal Fusion:** 5 ablation configs + Early Fusion XGBoost + 3 Late Fusion strategies (`src/models/run_multimodal_pipeline.py`).

## 9. RAG Architecture (`src/rag/`)
- Document ingestion (`.txt`, `.pdf`, `.docx`), metadata enrichment, sentence-aware chunking (`semantic_chunker.py`), 384-d embeddings (`all-MiniLM-L6-v2` with offline deterministic fallback), ChromaDB vector store, and Okapi-BM25 + dense `HybridRetriever` evaluated via `P@5`, `R@5`, and `MRR`.

## 10. Explainable AI (`src/explainability/`)
- `ShapExplainer` (TreeSHAP), `CaptumExplainer` (Integrated Gradients, Saliency, Feature Ablation), `MultimodalExplainer` (4-modality grouping), and `ExplanationEvaluator` (faithfulness monotonicity, Lipschitz stability, cross-method rank consistency).

## 11. Technologies Used
- **Core:** Python 3.11, NumPy, Pandas, SciPy, Pydantic v2, PyYAML
- **Geospatial:** Rasterio, GeoPandas, Shapely, PyProj, Folium
- **ML / DL:** Scikit-Learn, XGBoost, LightGBM, PyTorch
- **XAI & UQ:** SHAP, Captum
- **Agents & RAG:** LangGraph, LangChain, ChromaDB, Sentence-Transformers, NLTK
- **Web, API & Reporting:** Streamlit, FastAPI, Uvicorn, Matplotlib, ReportLab, Docker

## 12. Dataset Description
- `data/processed/bhubaneswar_multimodal_dataset.csv`: 10,000 samples × 8 terrain/LULC features across 4 spatial blocks.
- `data/processed/bhubaneswar_multimodal_fusion_dataset.csv`: 12,000 samples × 26 attributes (19 features across SAR, DEM, Rainfall, LULC, flags).
- `data/processed/satellite/*.tif`: 400×400 Sentinel-1 C-band SAR benchmark grids (`2019-04-20`, `2019-05-04`, `2020-08-28`).
- `data/documents/`: NDMA, IMD, and OSDMA reference documents.
- *(Note: Processed raster/tabular benchmarks are physics-calibrated regional benchmark datasets over Bhubaneswar; see `docs/EXPERIMENTAL_RESULTS.md` for full provenance notes).*

## 13. Installation Instructions
```powershell
git clone https://github.com/353Amishakumari/AquaGuard-AI.git
cd AquaGuard-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

## 14. Local Execution Instructions
```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# Launch 12-section Streamlit application
.\.venv\Scripts\python.exe -m streamlit run app/Home.py

# Launch FastAPI service
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Run cross-event SAR benchmark
.\.venv\Scripts\python.exe -m src.models.run_cross_event_validation
```

## 15. Cloud Deployment URL & Guide
- **Deployment Status:** Cloud configurations prepared (`packages.txt`, `.streamlit/config.toml`, `render.yaml`, `Dockerfile`, `docker-compose.yml`). A public URL is **not yet active** — deploy `app/Home.py` on Streamlit Community Cloud with **Python 3.11** selected in **Advanced settings** (not default Python 3.14); see [CLOUD_DEPLOYMENT_GUIDE.md](docs/CLOUD_DEPLOYMENT_GUIDE.md).

## 16. Experimental Results
- **Phase 4 Spatial ML:** XGBoost achieves **86.68%** spatial block accuracy (**0.8691** weighted F1), exposing **+9.02% to +18.15%** leakage in naive splits.
- **Phase 5 SAR Inundation:** Dual-Pol $\Delta\sigma^0$ achieves **IoU 0.9968 / Dice 0.9984** vs. Otsu **IoU 0.7226**; spatial holdout U-Net achieves **96.31% precision** (`IoU=0.2744`).
- **Phase 6 Multimodal Fusion:** `SAR_DEM` achieves **99.88%** accuracy (**0.9987** Macro-F1, **0.0010** Brier).
- **Phase 7 Deep Ensemble & Conformal UQ:** Accuracy **99.92%**, **ECE 0.0005**; conformal coverage on spatial holdout is **94.47%** ($\alpha=0.01$) and **78.24%** ($\alpha=0.05$), quantifying spatial shift.
- **Phase 8 XAI:** SAR modality share **82.73%**, ablation monotonicity $\rho=1.0000$, SHAP–Captum consistency $\rho=0.7731$.
- **Phase 9 RAG:** Hybrid BM25+ChromaDB retrieval achieves **MRR 1.0000** and **R@5 1.0000** on benchmark NDMA/IMD/OSDMA queries.

Full tables and scripts: [EXPERIMENTAL_RESULTS.md](docs/EXPERIMENTAL_RESULTS.md).

## 17. Application Screenshots & Visualizations
Interactive views in `app/Home.py` and saved publication charts under `artifacts/plots/`, `artifacts/uncertainty/`, `artifacts/explainability/`, and `artifacts/maps/bhubaneswar_study_area.html` (generated locally after running pipelines).

## 18. Limitations
- Included 2019/2020 SAR rasters are physics-calibrated benchmark grids sharing identical deterministic event parameters on disk (`scenes_identical_on_disk = True`), not raw Copernicus SAFE products.
- Standard split conformal prediction experiences coverage drops under geographic distribution shift.
- System outputs are retrospective/analytical decision support and **not** real-time flood forecasts or statutory emergency broadcasts.

## 19. Future Work
- Ingest live Copernicus CDSE Sentinel-1 and IMD AWS feeds across multi-year Odisha river-basin events.
- Implement covariate-shifted conformal calibration and multi-page NDMA/OSDMA PDF corpora.

## 20. Research Paper & Documentation
- **IEEE Research Paper:** [AquaGuard_AI_IEEE_Research_Paper.md](research_paper/AquaGuard_AI_IEEE_Research_Paper.md) | [PDF](research_paper/AquaGuard_AI_IEEE_Research_Paper.pdf) | [BibTeX](research_paper/references.bib)
- **M.Tech Final Report & Viva Material:** [FINAL_MTECH_PROJECT_REPORT.md](docs/FINAL_MTECH_PROJECT_REPORT.md)
- **Audit, Test & Security Reports:** [FINAL_PROJECT_AUDIT.md](docs/FINAL_PROJECT_AUDIT.md), [FINAL_TEST_REPORT.md](docs/FINAL_TEST_REPORT.md), [SECURITY_AND_MLOPS.md](docs/SECURITY_AND_MLOPS.md)
