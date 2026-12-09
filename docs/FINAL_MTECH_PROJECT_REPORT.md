# AquaGuard AI — Final M.Tech Project Report & Defense Package (Phase 11)

---

## Cover Page

- **Project Title:** AquaGuard AI: An AI-Powered SAR Satellite Flood Intelligence, Uncertainty-Aware Risk Assessment, Explainable AI, and Disaster Management System
- **Author:** Amisha Kumari (GitHub: `353Amishakumari`)
- **Degree Program:** Master of Technology (M.Tech) in Computer Science and Engineering (Artificial Intelligence & Data Science)
- **Study Region:** Bhubaneswar Municipal Corporation (BMC), Odisha, India (`85.73°E–85.93°E`, `20.18°N–20.38°N`)
- **Year:** 2026
- **Repository:** `https://github.com/353Amishakumari/AquaGuard-AI`

---

## Abstract

Urban flood risk intelligence requires uniting satellite remote sensing, hydrological terrain analysis, uncertainty quantification, explainable AI, and evidence-grounded disaster advisories. **AquaGuard AI** implements an end-to-end 10-phase architecture orchestrated through a 7-agent LangGraph `StateGraph`. Across 4-fold spatial block cross-validation ($N=10,000$), naive random splitting inflated accuracy by $+9.02\%$ to $+18.15\%$, while XGBoost retained $86.68\%$ spatial generalization accuracy ($0.8691$ weighted F1). On $400\times 400$ Sentinel-1 C-band SAR benchmark grids ($18,250$ inundated pixels), dual-polarization change detection ($\Delta\sigma^0 \le -3\text{ dB}$) achieved $\text{IoU}=0.9968$ versus $\text{IoU}=0.7226$ for Otsu VV thresholding, while spatially held-out PyTorch U-Net achieved $96.31\%$ precision. A 5-member Deep Ensemble on $12,000$ multimodal fusion samples achieved $99.92\%$ spatial OOF accuracy ($\text{ECE}=0.0005$, $\text{Brier}=0.0007$) and exposed spatial conformal coverage shifts ($94.47\%$ at $99\%$ nominal, $78.24\%$ at $95\%$ nominal). TreeSHAP and Captum Integrated Gradients achieved strictly monotonic top-$K$ faithfulness ($\rho=1.0000$) and cross-method global rank agreement ($\rho=0.7731$), while hybrid BM25+ChromaDB RAG achieved $\text{MRR}=1.0000$ and $\text{R@5}=1.0000$ across NDMA, IMD, and OSDMA queries.

---

## Chapters 1–12 Summary

### Chapter 1: Introduction & Problem Statement
- **Problem:** Flood monitoring during cyclonic cloud cover fails with optical imagery; single-date SAR misclassifies smooth asphalt/runways; random ML splits suffer spatial leakage; deep nets lack calibrated uncertainty; and ungrounded LLM outputs risk hallucinating disaster advisories.
- **Objectives:** (1) Build leakage-free spatial ML & multimodal fusion pipelines; (2) Implement dual-pol SAR change detection and U-Net segmentation; (3) Quantify epistemic/aleatoric uncertainty and conformal coverage under spatial shift; (4) Verify SHAP & Captum explainability; (5) Orchestrate 7 safety-gated LangGraph agents with RAG & PDF reporting; (6) Deliver Streamlit UI, FastAPI backend, Docker/cloud configs, and documentation.

### Chapter 2: Literature Review
Synthesizes foundational peer-reviewed work across SAR flood mapping (`Bonafilia et al. 2020`, `Otsu 1979`, `Ronneberger et al. 2015`), spatial cross-validation (`Tobler 1970`, `Roberts et al. 2017`), tabular boosting (`Chen & Guestrin 2016`), calibration & uncertainty (`Guo et al. 2017`, `Lakshminarayanan et al. 2017`, `Kendall & Gal 2017`, `Angelopoulos & Bates 2021`), XAI (`Lundberg & Lee 2017`, `Sundararajan et al. 2017`), and RAG (`Lewis et al. 2020`).

### Chapter 3–4: Proposed Methodology & System Architecture
Detailed in [AquaGuard_AI_IEEE_Research_Paper.md](file:///C:/Users/KIIT/Documents/AquaGuard-AI/research_paper/AquaGuard_AI_IEEE_Research_Paper.md) and [FINAL_PROJECT_AUDIT.md](file:///C:/Users/KIIT/Documents/AquaGuard-AI/docs/FINAL_PROJECT_AUDIT.md):
- Data engineering (`src/data_ingestion/`, `src/preprocessing/`, `src/geospatial/`)
- Spatial ML & SAR DL (`src/models/`, `src/prediction/`)
- Uncertainty (`src/uncertainty/`), Explainability (`src/explainability/`), RAG (`src/rag/`)
- 7-Agent LangGraph Orchestrator (`src/workflows/aquaguard_graph.py`, `src/agents/`)
- Full-stack UI & API (`app/Home.py`, `src/api/main.py`)

### Chapter 5–8: Implementation, Experimental Results, Testing & Deployment
- Verified experimental tables recorded in [EXPERIMENTAL_RESULTS.md](file:///C:/Users/KIIT/Documents/AquaGuard-AI/docs/EXPERIMENTAL_RESULTS.md).
- Automated pytest verification across all phases recorded in [FINAL_TEST_REPORT.md](file:///C:/Users/KIIT/Documents/AquaGuard-AI/docs/FINAL_TEST_REPORT.md).
- Security controls and Docker/Streamlit Cloud/Render guides recorded in [SECURITY_AND_MLOPS.md](file:///C:/Users/KIIT/Documents/AquaGuard-AI/docs/SECURITY_AND_MLOPS.md) and [CLOUD_DEPLOYMENT_GUIDE.md](file:///C:/Users/KIIT/Documents/AquaGuard-AI/docs/CLOUD_DEPLOYMENT_GUIDE.md).

### Chapter 9: Conclusion & Future Work
AquaGuard AI demonstrates how uncertainty quantification, explainability, and citation-grounded RAG can be safely unified inside a conditional LangGraph multi-agent system. Future extensions include live Copernicus CDSE/IMD API feeds, covariate-shifted conformal weighting, and multi-basin Sentinel-1 training.

---

## Appendix A: Presentation Slide Outline (12 Slides)

1. Title, Author & M.Tech Objective
2. Urban Flood Problem & Bhubaneswar Case Study
3. Limitations of Optical Sensors, Random Splits & Black-Box AI
4. Multimodal Architecture & Spatial Block Partitioning (NW/NE/SW/SE)
5. Spatial Leakage Audit Results (`+9.02%` to `+18.15%` Inflation)
6. SAR Intelligence: Otsu vs. $\Delta\sigma^0$ Change Detection vs. PyTorch U-Net
7. Multimodal Fusion Ablations (`SAR_only`, `DEM_Rainfall`, Early & Late Fusion)
8. Uncertainty Decomposition & Spatial Conformal Shift (`78.24%` vs `95%` Nominal)
9. Dual-Paradigm XAI: SHAP & Captum Faithfulness ($\rho=1.0$) & Consistency ($\rho=0.7731$)
10. 7-Agent LangGraph Orchestration & Hybrid BM25+ChromaDB RAG
11. Live Streamlit Demo, FastAPI Endpoints & PDF Intelligence Report
12. Limitations, Conclusions & Future Research Directions

---

## Appendix B: Viva Voce Questions & Answers

1. **Q: Why did you replace random K-fold CV with 4-quadrant Spatial Block CV?**  
   *A:* By Tobler's First Law, nearby pixels are spatially autocorrelated. Random splitting leaks neighborhood labels between train and test folds, inflating accuracy by $+9.02\%$ (Logistic Regression) up to $+18.15\%$ (LightGBM). Holding out entire geographic quadrants measures true spatial generalization.
2. **Q: Why did Otsu thresholding produce 6,964 false positives while $\Delta\sigma^0$ change detection produced only 29?**  
   *A:* Single-date Otsu thresholding flags any low-backscatter smooth surface—such as dry airport runways or smooth asphalt—as water. Subtracting a pre-event dry baseline ($\Delta\sigma^0 = \sigma^0_{\text{event}} - \sigma^0_{\text{dry}} \le -3\text{ dB}$) isolates only surfaces whose backscatter dropped significantly during flooding.
3. **Q: Why did Split Conformal Prediction drop from 95% nominal coverage to 78.24% when calibrated on `SE_BLOCK` and tested on `SW_BLOCK`?**  
   *A:* Classical split conformal guarantees assume calibration and test samples are exchangeable (i.i.d.). Across distinct municipal floodplains, terrain and urban density shifts violate exchangeability, demonstrating why operational systems must audit spatial shift rather than assuming uniform coverage.
4. **Q: How do you separate epistemic and aleatoric uncertainty mathematically?**  
   *A:* Across $M=5$ Deep Ensemble members, total uncertainty is the Shannon entropy of the mean prediction $H(\bar{p})$, aleatoric uncertainty is the average member entropy $\mathbb{E}[H(p_m)]$, and epistemic uncertainty (model disagreement) is their difference, the Mutual Information $I(y,\theta \mid x) = H(\bar{p}) - \mathbb{E}[H(p_m)]$.
5. **Q: How does AquaGuard AI prevent hallucinated emergency directives or fake RAG citations?**  
   *A:* `DataValidationAgent` gates invalid inputs; `FloodRiskAgent` and `UncertaintyAgent` return `INSUFFICIENT_DATA` (`None` scores) when required evidence is missing rather than defaulting to zero; `EvidenceRetrievalAgent` separates verbatim retrieved excerpts from summaries and binds citation IDs directly to files in `data/documents/`; and `DisasterResponseAgent` attaches a mandatory non-statutory authority notice.

---

## Appendix C: Live Demonstration Script

1. Activate environment: `.\.venv\Scripts\Activate.ps1`
2. Launch Streamlit dashboard: `.\.venv\Scripts\python.exe -m streamlit run app/Home.py`
3. Show Section 1 (`Home Dashboard` & Bhubaneswar 4-quadrant Folium map).
4. Show Section 2 (`Flood Detection`) comparing Otsu, $\Delta\sigma^0$, U-Net, and cross-event results.
5. Open Section 5 (`Flood Risk Analysis`), select `DEMO DATA: Severe Cyclone Profile` (or upload `.npy`/`.tif` in Section 3), and click **Run Complete 7-Agent LangGraph Workflow**.
6. Inspect Section 6 (`Uncertainty Assessment`), Section 7 (`Explainable AI`), Section 8 (`RAG Chatbot`), Section 9 (`Disaster Response Recommendations`), and download the generated PDF in Section 10 (`AI Intelligence Report`).

---

## Appendix D: Installation Guide & User Manual

### Installation
```powershell
git clone https://github.com/353Amishakumari/AquaGuard-AI.git
cd AquaGuard-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

### Running Locally
- **Streamlit UI:** `.\.venv\Scripts\python.exe -m streamlit run app/Home.py`
- **FastAPI Backend:** `.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000`
- **Full Pytest Suite:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Docker Compose:** `docker compose up --build`
