# AquaGuard AI: An Uncertainty-Aware and Explainable Multi-Agent Framework for SAR-Based Flood Intelligence and Disaster Management

**Author:** Amisha Kumari (GitHub: `353Amishakumari`)  
**Program:** M.Tech in Computer Science and Engineering (Artificial Intelligence & Data Science)  
**Study Region:** Bhubaneswar Municipal Corporation (BMC), Odisha, India  
**Affiliation / Email:** *[Confirmed institutional department and contact email to be inserted prior to camera-ready submission]*

---

## Abstract

Urban flood intelligence requires integrating cloud-penetrating satellite observations, hydrological terrain modeling, calibrated uncertainty estimation, interpretable attribution, and policy-grounded disaster advisories. Standard flood susceptibility models frequently suffer from inflated accuracy due to spatial data leakage, lack rigorous uncertainty bounds under geographic distribution shift, and omit provenance-verified decision support. We present **AquaGuard AI**, an end-to-end multimodal and multi-agent framework implemented for Bhubaneswar Municipal Corporation, Odisha, India ($85.73^\circ\text{E}$–$85.93^\circ\text{E}$, $20.18^\circ\text{N}$–$20.38^\circ\text{N}$). AquaGuard AI combines Copernicus Sentinel-1 C-band Synthetic Aperture Radar (SAR) dual-polarization ($\text{VV}+\text{VH}$) change detection, a modular PyTorch U-Net, 4-fold spatial block cross-validated tabular and fusion learners, a 5-member Deep Ensemble with information-theoretic uncertainty decomposition, inductive split conformal prediction, dual-paradigm TreeSHAP and Captum Integrated Gradients explainability, and a 7-agent LangGraph workflow backed by hybrid BM25+ChromaDB Retrieval-Augmented Generation (RAG) over NDMA, IMD, and OSDMA documents. Under 4-fold spatial holdout cross-validation ($N=10,000$), naive random splitting inflated accuracy by $+9.02\%$ to $+18.15\%$ across five classifiers, with XGBoost retaining the highest spatial generalization ($86.68\%$ accuracy, $0.8691$ weighted F1). On $400\times 400$ Cyclone Fani SAR benchmark grids ($18,250$ inundated pixels), dual-polarization change detection ($\Delta\sigma^0 \le -3\text{ dB}$) achieved $\text{IoU}=0.9968$ versus $\text{IoU}=0.7226$ for Otsu thresholding (eliminating $6,935$ smooth-surface false alarms), while spatial holdout U-Net achieved $0.9631$ precision. On the $12,000$-sample multimodal fusion dataset, the 5-member Deep Ensemble reached $99.92\%$ spatial out-of-fold accuracy ($\text{ECE}=0.0005$, $\text{Brier}=0.0007$) and quantified spatial conformal exchangeability drops ($94.47\%$ at $1-\alpha=0.99$ and $78.24\%$ at $1-\alpha=0.95$). SHAP and Integrated Gradients agreed globally ($\rho=0.7731$) with strictly monotonic ablation faithfulness ($\rho=1.0000$), while hybrid RAG achieved $\text{MRR}=1.0000$ and $\text{R@5}=1.0000$ across benchmark policy queries.

**Keywords:** SAR Remote Sensing, Flood Inundation Mapping, Spatial Cross-Validation, U-Net, Uncertainty Quantification, Conformal Prediction, Explainable AI, LangGraph, Retrieval-Augmented Generation, Disaster Management.

---

## 1. Introduction

Extreme urban flooding driven by tropical cyclones and intense monsoonal convection poses acute infrastructure and life-safety hazards in coastal Indian cities such as Bhubaneswar, Odisha. During cyclonic cloud cover, optical satellite sensors are severely obstructed, whereas C-band Synthetic Aperture Radar (SAR) penetrates clouds and precipitation day and night [1]. Standing open floodwater produces specular reflection away from the radar antenna, depressing co-polarized ($\text{VV}$) and cross-polarized ($\text{VH}$) backscatter ($\sigma^0$ in dB) relative to rough dry terrain.

Despite rapid advances in geospatial machine learning and deep segmentation, operational adoption in flood risk management faces four coupled scientific challenges:
1. **Spatial Autocorrelation Leakage:** Following Tobler's First Law of Geography [2], nearby pixels share terrain and land-cover correlations; naive random cross-validation leaks spatial proximity between training and test partitions [3].
2. **Smooth-Surface Ambiguity in Single-Date SAR:** Single-date intensity thresholding (e.g., Otsu [4]) confuses dry asphalt highways, runways, and urban radar shadows with open floodwater.
3. **Uncalibrated Confidence & Spatial Shift:** Modern neural networks exhibit overconfidence [7] and distribution shift across drainage basins, invalidating unverified conformal coverage assumptions [10].
4. **Opaque Advisories & Citation Hallucination:** Black-box predictions without feature attribution or policy grounding hinder coordination with statutory bodies such as the National Disaster Management Authority (NDMA), India Meteorological Department (IMD), and Odisha State Disaster Management Authority (OSDMA).

To address these gaps, this work makes five concrete contributions:
- **Leakage-Audited Multimodal Modeling:** Quantifies spatial leakage ($+9.02\%$ to $+18.15\%$) across five classifiers under 4-quadrant spatial block cross-validation [3] and benchmarks 9 early/late multimodal fusion strategies over $12,000$ aligned samples.
- **Physics-Aware SAR Detection:** Compares Otsu VV thresholding [4], dual-temporal $\Delta\sigma^0$ change detection, and a spatially held-out PyTorch U-Net [5], alongside an audited cross-event check (`2019-05-04` vs. `2020-08-28`).
- **Calibrated & Conformal Uncertainty Decomposition:** Integrates a 5-member Deep Ensemble [8] separating epistemic mutual information from aleatoric entropy [9], alongside spatial cross-conformal coverage audits [10].
- **Axiomatic Dual-Paradigm Explainability:** Validates TreeSHAP [11] against Captum Integrated Gradients [12] via top-$K$ ablation monotonicity and Lipschitz stability.
- **Safety-Gated 7-Agent LangGraph Orchestration:** Coordinates validation, three-pillar risk scoring (hazard, exposure, vulnerability), uncertainty, XAI, hybrid BM25+ChromaDB RAG [13], preparedness recommendations, and ReportLab PDF generation with strict `INSUFFICIENT_DATA` and non-statutory safety guardrails.

---

## 2. Related Work

**SAR Flood Segmentation:** Automated thresholding via Otsu's between-class variance [4] provides fast baseline water masks, while convolutional encoder-decoder networks such as U-Net [5] capture spatial context. Benchmark datasets like Sen1Floods11 [1] demonstrated Sentinel-1 deep segmentation generalization challenges across diverse biomes.

**Spatial Validation & Tabular Ensembles:** Roberts et al. [3] established that block cross-validation is essential whenever spatial, temporal, or hierarchical autocorrelation exists. Gradient boosted trees such as XGBoost [6] remain highly competitive on structured hydrological features when evaluated without spatial leakage.

**Uncertainty Quantification & Calibration:** Guo et al. [7] showed modern neural networks are poorly calibrated relative to empirical accuracy. Lakshminarayanan et al. [8] demonstrated Deep Ensembles as a scalable non-Bayesian uncertainty baseline, and Kendall and Gal [9] formalized separating epistemic model uncertainty from aleatoric observation noise. Inductive split conformal prediction [10] yields finite-sample distribution-free prediction sets under exchangeability, motivating our empirical spatial shift audit.

**Explainability & Evidence-Grounded RAG:** Lundberg and Lee [11] unified additive Shapley attributions (SHAP), while Sundararajan et al. [12] established axiomatic Integrated Gradients satisfying Completeness and Implementation Invariance. Lewis et al. [13] introduced Retrieval-Augmented Generation (RAG) to anchor outputs in non-parametric verifiable documents, reducing unsupported claims in high-stakes workflows.

---

## 3. System Architecture & Proposed Methodology

AquaGuard AI separates analytical inference from statutory warning authority through a 7-agent stateful `StateGraph` (`GraphState` in Pydantic v2):

```
Raw Inputs (SAR VV/VH, DEM, Slope, TWI, Rainfall, Metadata)
   │
   ▼
[1. DataValidationAgent] ──(FAILED)──▶ [validation_failed] ──▶ [End]
   │ (PASSED)
   ▼
[2. FloodRiskAgent] (Otsu / Δσ⁰ / U-Net / 3-Pillar Hazard-Exposure-Vulnerability)
   │
   ▼
[3. UncertaintyAgent] (Deep Ensemble Entropy/MI + Split Conformal + ModelCalibrator)
   │
   ▼
[4. ExplainabilityAgent] (TreeSHAP + Captum IG / Scoring Component Attribution)
   │
   ▼
[5. EvidenceRetrievalAgent] (BM25 + ChromaDB Hybrid RAG over NDMA/IMD/OSDMA)
   │
   ▼
[6. DisasterResponseAgent] (Risk & Uncertainty-Aware Advisory + Authority Guardrail)
   │
   ▼
[7. ReportGenerationAgent] (11-Section Markdown + ReportLab PDF Report) ──▶ [End]
```

### 3.1 SAR Preprocessing & Inundation Detection
Backscatter values in linear power $\sigma^0_{\text{lin}}$ are calibrated to decibels:
$$\sigma^0_{\text{dB}} = 10 \log_{10}(\sigma^0_{\text{lin}} + \epsilon)$$
and filtered via enhanced Lee / spatial speckle suppression. Dual-polarization change detection isolates standing floodwater where both backscatter drop and absolute intensity hold:
$$\Delta\sigma^0_{\text{VV}} = \sigma^0_{\text{VV,event}} - \sigma^0_{\text{VV,dry}} \le -3.0\text{ dB} \quad \land \quad \sigma^0_{\text{VV,event}} \le -14.0\text{ dB}$$
A modular 3-level PyTorch U-Net (`base_features=32`, 2 input channels for normalized $\text{VV},\text{VH}$) is trained using combined BCE-Dice loss ($\alpha=0.5$) on spatially partitioned $64\times 64$ tiles, holding out the North-East quadrant to prevent tile overlap leakage.

### 3.2 Three-Pillar Flood Risk Scoring
`FloodRiskAgent` computes hazard ($H \in [0, 100]$) from available inundation/model outputs ($w=0.50$), IMD rainfall forcing plus 7-day Antecedent Precipitation Index ($w=0.30$), and DEM/Slope/TWI topography ($w=0.20$). Exposure ($E$) and vulnerability ($V$) are evaluated **only** when supplied (`impervious_fraction`, `population_density`, `drainage_deficit`, `distance_to_drainage_m`) and never defaulted to zero. Missing or corrupted inputs return `INSUFFICIENT_DATA` (`risk_score = None`). Assessed pillars aggregate via normalized weights (`0.65`, `0.20`, `0.15`) into `LOW` $[0,25)$, `MODERATE` $[25,50)$, `HIGH` $[50,75)$, and `SEVERE` $[75,100]$.

### 3.3 Information-Theoretic Uncertainty & Conformal Sets
For an ensemble of $M=5$ networks predicting $p_m = P(y=1 \mid x)$ with mean $\bar{p} = \frac{1}{M}\sum_{m=1}^M p_m$, total uncertainty $H(\bar{p})$, expected aleatoric entropy $\mathbb{E}[H(p_m)]$, and epistemic mutual information $I(y,\theta \mid x)$ are computed in bits [9]:
$$I(y,\theta \mid x) = H(\bar{p}) - \frac{1}{M}\sum_{m=1}^{M} H(p_m)$$
Inductive split conformal prediction [10] computes nonconformity scores $s_i = 1 - \hat{p}(y_i \mid x_i)$ on $n$ calibration samples, sets finite-sample quantile $\hat{q}$ at rank $\lceil (n+1)(1-\alpha)\rceil$, and constructs $C(x) = \{c \in \{0,1\} : \hat{p}(c \mid x) \ge 1 - \hat{q}\}$.

### 3.4 Explainability & Hybrid RAG Grounding
TreeSHAP [11] and Captum Integrated Gradients [12] compute local feature attributions grouped across four modalities (`SAR_Radar`, `DEM_Topography`, `Landcover_Surface`, `Hydrometeorology`). `EvidenceRetrievalAgent` executes hybrid retrieval blending Okapi-BM25 lexical relevance with 384-dimensional dense embeddings [13] in ChromaDB (`alpha = 0.5`), strictly separating verbatim retrieved excerpts from synthesized summaries and forbidding fabricated citations.

---

## 4. Dataset & Experimental Setup

Experiments were conducted in Python 3.11.18 (`.venv`, fixed `SEED=42`) over Bhubaneswar Municipal Corporation (`EPSG:32645` / `EPSG:4326`, $30\text{ m}$ grid):
- **Susceptibility Dataset (Phase 4):** $10,000$ spatial samples across $8$ terrain/LULC features (`elevation_m`, `slope_deg`, `aspect_deg`, `topographic_wetness_index`, `landcover_class`, `impervious_fraction`, `runoff_coefficient`, `distance_to_drainage_m`) and 4 susceptibility classes partitioned into 4 geographic blocks (`NW`, `NE`, `SW`, `SE`).
- **SAR Benchmark Scenes (Phase 5):** $400 \times 400$ pixel C-band SAR backscatter grids (`dry_reference_20190420`, `cyclone_fani_20190504`, `monsoon_peak_20200828`) generated via physics-calibrated `Sentinel1SARProcessor` with $18,250$ inundated pixels.
- **Multimodal Fusion Dataset (Phases 6–8):** $12,000$ samples $\times$ $26$ attributes ($4,000$ inundated, $8,000$ dry; `NW=2,155`, `NE=4,619`, `SW=2,550`, `SE=2,676`), combining $19$ multimodal features.
- **Disaster Knowledge Corpus (Phase 9):** Indexed plain-text documents in `data/documents/` covering NDMA guidelines, IMD monsoon outlook, and OSDMA flood SOPs.

---

## 5. Results & Discussion

### 5.1 Spatial Block Cross-Validation vs. Naive Random Leakage (Phase 4)

| Model | Naive 4-Fold Acc | Spatial Block 4-Fold Acc | Accuracy Inflation | Spatial Macro-F1 | Spatial OOF ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | $92.63\%$ | $83.61\%$ | $+9.02\%$ | $0.8369$ | $0.9704$ |
| Random Forest | $98.40\%$ | $84.19\%$ | $+14.21\%$ | $0.8111$ | $0.9700$ |
| **XGBoost** | $98.54\%$ | **$86.68\%$** | $+11.86\%$ | **$0.8379$** | $0.9696$ |
| LightGBM | $98.50\%$ | $80.35\%$ | $+18.15\%$ | $0.7736$ | $0.9627$ |
| Soft-Voting Ensemble | $98.56\%$ | $83.10\%$ | $+15.46\%$ | $0.8060$ | **$0.9716$** |

Naive random splitting systematically overstates model accuracy by **$+9.02\%$ to $+18.15\%$** due to spatial autocorrelation.

### 5.2 SAR Segmentation & Cross-Event Audit (Phase 5)

| Method | Evaluation Scope | IoU | Dice (F1) | Precision | Recall | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Otsu Thresholding (VV) | Full Scene (`2019-05-04`) | $0.7226$ | $0.8390$ | $0.7235$ | **$0.9984$** | $0.9563$ |
| **Dual-Pol Change Detection ($\Delta\sigma^0$)** | Full Scene (`2019-05-04`) | **$0.9968$** | **$0.9984$** | **$0.9984$** | **$0.9984$** | **$0.9996$** |
| PyTorch U-Net | NE Spatial Holdout (`8,553` px) | $0.2744$ | $0.4306$ | $0.9631$ | $0.2773$ | $0.8086$ |
| PyTorch U-Net | Full Scene (`2019-05-04`) | $0.2619$ | $0.4151$ | $0.8041$ | $0.2797$ | $0.9101$ |

Subtracting the dry baseline reduced false positives from $6,964$ (Otsu smooth-surface confusion) to $29$. The spatially held-out U-Net achieved high precision ($96.31\%$) but low recall ($27.73\%$) when generalizing without fine-tuning to the NE floodplain quadrant. Running the cross-event script on `monsoon_peak_20200828` produced identical metrics ($\text{IoU}=0.7226/0.9968/0.2619$), because inspection confirmed both benchmark rasters on disk share identical deterministic simulation grids (`scenes_identical_on_disk = True`).

### 5.3 Multimodal Ablation Study (Phase 6)

| Experiment | Features | Accuracy | Macro-F1 | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAR_only` | 5 | $0.9985$ | $0.9983$ | $0.9999$ | $0.9999$ | $0.0011$ |
| `DEM_Rainfall` | 9 | $0.7987$ | $0.7583$ | $0.8816$ | $0.8070$ | $0.1544$ |
| `SAR_DEM` | 11 | **$0.9988$** | **$0.9987$** | **$0.9999$** | **$0.9999$** | **$0.0010$** |
| `Full_Multimodal` | 19 | **$0.9988$** | $0.9986$ | **$0.9999$** | **$0.9999$** | $0.0011$ |
| `EarlyFusion_XGBoost` | 19 | $0.9986$ | $0.9984$ | $0.9998$ | $0.9996$ | $0.0011$ |
| `LateFusion_WeightedVoting` | 19 | $0.9942$ | $0.9935$ | $0.9991$ | $0.9982$ | $0.0593$ |
| `LateFusion_Stacking` | 19 | $0.8734$ | $0.8396$ | $0.9993$ | $0.9982$ | $0.0494$ |

### 5.4 Uncertainty, Calibration & Conformal Spatial Shift (Phase 7)
The 5-member Deep Ensemble achieved $99.92\%$ OOF accuracy, $0.9992$ Macro-F1, $\text{ECE}=0.0005$, $\text{Brier}=0.0007$, and $\text{NLL}=0.0054$, with mean total entropy $0.003435\text{ bits}$ ($0.003126$ aleatoric, $0.000309$ epistemic MI). Critically, inductive split conformal prediction calibrated on `SE_BLOCK` ($n=2,676$) and tested on `SW_BLOCK` ($n=2,550$) yielded empirical coverages of $94.47\%$ ($\alpha=0.01$, gap $-4.53\%$), $78.24\%$ ($\alpha=0.05$, gap $-16.76\%$), and $70.39\%$ ($\alpha=0.10$, gap $-19.61\%$). Spatial cross-conformal evaluation at $\alpha=0.05$ spanned $98.93\%$ (`NE→NW`), $97.57\%$ (`NW→SE`), $78.24\%$ (`SE→SW`), and $96.06\%$ (`SW→NE`), proving that geographic distribution shifts violate i.i.d. exchangeability.

### 5.5 Explainability & RAG Retrieval Diagnostics (Phases 8–9)
SHAP attributions across $1,200$ samples were dominated by `SAR_Radar` ($82.73\%$: `sar_event_vh_db` $33.39\%$, `sar_delta_vv_db` $31.37\%$, `sar_event_vv_db` $15.24\%$), followed by `DEM_Topography` ($12.63\%$) and `Landcover_Surface` ($4.64\%$), while uniform single-event rainfall contributed $0.00\%$. Top-$K$ ablation achieved strictly monotonic faithfulness (Spearman $\rho=1.0000$), SHAP–Captum IG global rank correlation reached $\rho=0.7731$, and perturbation stability at $\sigma=0.05$ achieved cosine similarity $0.9978$. Hybrid BM25+ChromaDB retrieval across NDMA, IMD, and OSDMA test queries achieved $\text{MRR}=1.0000$, $\text{R@5}=1.0000$, and $\text{P@5}=0.2000$ (single relevant target out of `k=5`).

---

## 6. Limitations

1. **Benchmark Proxy Datasets:** Current raster and fusion datasets are physics-calibrated benchmark grids derived over Bhubaneswar geometry rather than raw Copernicus SAFE scenes; real operational deployment requires live CDSE/IMD API ingestion and independent multi-event SAR labeling (note identical `2019-05-04` and `2020-08-28` benchmark grids).
2. **Spatial Non-Exchangeability:** Standard split conformal prediction does not maintain nominal $1-\alpha$ coverage across unseen drainage blocks (`78.24%` vs. $95\%$).
3. **U-Net Recall Under Spatial Shift:** The lightweight U-Net trained on 3 quadrants shows conservative recall ($27.73\%$) on the unseen NE quadrant without domain adaptation or larger multi-event training sets.
4. **Offline RAG Corpus Scope:** Current `data/documents/` contains three compact reference files; full municipal deployment requires ingesting complete PDFs of NDMA Urban Flooding Guidelines and OSDMA district plans.

---

## 7. Conclusion & Future Work

AquaGuard AI delivers a unified, tested, and uncertainty-aware multi-agent framework bridging SAR flood mapping, leakage-free spatial ML, conformal diagnostics, dual-paradigm XAI, and verifiable RAG disaster advisories. Future work will ingest multi-year raw Sentinel-1 GRD scenes across Odisha river basins, apply covariate-shift weighted conformal calibration to mitigate spatial coverage gaps, and expand the RAG corpus with full multi-page NDMA/OSDMA policy manuals.

---

## References

[1] D. Bonafilia, B. Tellman, T. Anderson, and E. Issenberg, "Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," in *Proc. IEEE/CVF CVPR Workshops (CVPRW)*, 2020, doi: 10.1109/CVPRW50498.2020.00113.  
[2] W. R. Tobler, "A computer movie simulating urban growth in the Detroit region," *Economic Geography*, vol. 46, pp. 234–240, 1970, doi: 10.2307/143141.  
[3] D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, 2017, doi: 10.1111/ecog.02881.  
[4] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, Jan. 1979, doi: 10.1109/TSMC.1979.4310076.  
[5] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *MICCAI*, LNCS vol. 9351, Springer, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.  
[6] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.  
[7] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, PMLR vol. 70, 2017, pp. 1321–1330.  
[8] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.  
[9] A. Kendall and Y. Gal, "What uncertainties do we need in Bayesian deep learning for computer vision?," in *NeurIPS*, vol. 30, 2017.  
[10] A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," *arXiv:2107.07511*, 2021, doi: 10.48550/arXiv.2107.07511.  
[11] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *NeurIPS*, vol. 30, 2017.  
[12] M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in *Proc. ICML*, PMLR vol. 70, 2017, pp. 3319–3328.  
[13] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *NeurIPS*, vol. 33, 2020, pp. 9459–9474.
