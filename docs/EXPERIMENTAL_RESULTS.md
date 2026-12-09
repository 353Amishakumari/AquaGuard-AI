# AquaGuard AI — Reproducible Experimental Results (Phase 5)

**Study Area:** Bhubaneswar Municipal Corporation (BMC), Odisha, India (`85.73°E–85.93°E`, `20.18°N–20.38°N`, EPSG:32645 / EPSG:4326)  
**Random Seed:** `42` (Deep Ensemble member seeds `42..46`)  
**Python Environment:** Python 3.11.18 (`.venv`)

---

## 1. Datasets & Spatial Partitioning

1. **Tabular Susceptibility Dataset (`data/processed/bhubaneswar_multimodal_dataset.csv`):**
   - `10,000` spatial point samples, `8` physical terrain & land-cover features (`FEATURE_COLUMNS`), 4 susceptibility classes (`Low`, `Moderate`, `High`, `Very High`).
   - Partitioned into 4 non-overlapping spatial blocks (`NW_BLOCK`, `NE_BLOCK`, `SW_BLOCK`, `SE_BLOCK`) via `spatial_validation_blocks.geojson`.
2. **Sentinel-1 SAR Benchmark Grids (`data/processed/satellite/`):**
   - `400 × 400` pixel C-band SAR grids (`30 m` grid, `160,000` pixels total) with VV/VH backscatter (dB) and reference inundation masks (`18,250` flooded pixels).
   - Events on disk: `dry_reference_20190420` (`2019-04-20`), `cyclone_fani_20190504` (`2019-05-04`), and `monsoon_peak_20200828` (`2020-08-28`).
   - **Data Provenance Limitation:** `Sentinel1SARProcessor` (`src/data_ingestion/sentinel1.py`) generates physics-calibrated benchmark proxy grids; both `cyclone_fani_20190504` and `monsoon_peak_20200828` were generated with identical deterministic parameters (`scenes_identical_on_disk = True`).
3. **Multimodal Fusion Dataset (`data/processed/bhubaneswar_multimodal_fusion_dataset.csv`):**
   - `12,000` spatial samples × `26` attributes (`4,000` inundated, `8,000` dry; `NW=2,155`, `NE=4,619`, `SW=2,550`, `SE=2,676`), combining 19 features across SAR, DEM, Rainfall, LULC, and radar limitation flags.
4. **RAG Disaster Management Corpus (`data/documents/`):**
   - `ndma_guideline.txt`, `imd_report.txt`, and `osdma_flood_sop.txt`.

---

## 2. Phase 4: Spatial Block CV vs. Naive Random Split (Leakage Audit)

**Script:** `python -m src.models.run_training` | **Artifact:** `artifacts/models/evaluation_results.json`

| Model | Naive 4-Fold Acc | Spatial Block 4-Fold Acc | Leakage Inflation | Spatial Macro-F1 | Spatial Weighted-F1 | Spatial OOF ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9263 ± 0.0041 | 0.8361 ± 0.0886 | +9.02% | 0.8369 ± 0.0568 | 0.8396 | 0.9704 |
| Random Forest | 0.9840 ± 0.0025 | 0.8419 ± 0.0649 | +14.21% | 0.8111 ± 0.0525 | 0.8448 | 0.9700 |
| **XGBoost** | 0.9854 ± 0.0024 | **0.8668 ± 0.0584** | +11.86% | **0.8379 ± 0.0793** | **0.8691** | 0.9696 |
| LightGBM | 0.9850 ± 0.0018 | 0.8035 ± 0.0597 | +18.15% | 0.7736 ± 0.0787 | 0.8043 | 0.9627 |
| Soft-Voting Ensemble | 0.9856 ± 0.0019 | 0.8310 ± 0.0572 | +15.46% | 0.8060 ± 0.0727 | 0.8322 | **0.9716** |

---

## 3. Phase 5: SAR Inundation Segmentation & Cross-Event Check

**Scripts:** `python -m src.models.run_sar_pipeline`, `python -m src.models.run_cross_event_validation`  
**Artifacts:** `artifacts/models/sar_evaluation_results.json`, `artifacts/models/cross_event_validation_results.json`

| Method | Evaluation Scope | IoU | Dice (F1) | Precision | Recall | Accuracy | Predicted Flood px |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Otsu Thresholding (VV, `T=-15.05 dB`) | Full Scene (`2019-05-04`) | 0.7226 | 0.8390 | 0.7235 | **0.9984** | 0.9563 | 25,184 |
| Dual-Pol Change Detection ($\Delta\sigma^0 \le -3\text{ dB}$) | Full Scene (`2019-05-04`) | **0.9968** | **0.9984** | **0.9984** | **0.9984** | **0.9996** | 18,249 |
| PyTorch U-Net (Dual-Pol) | Unseen NE Spatial Holdout (`8,553` px) | 0.2744 | 0.4306 | 0.9631 | 0.2773 | 0.8086 | 2,463 |
| PyTorch U-Net (Dual-Pol) | Full Scene (`2019-05-04`) | 0.2619 | 0.4151 | 0.8041 | 0.2797 | 0.9101 | 6,349 |
| Cross-Event (`2020-08-28`) Otsu / Change / U-Net | Full Scene (`2020-08-28`) | 0.7226 / 0.9968 / 0.2619 | 0.8390 / 0.9984 / 0.4151 | 0.7235 / 0.9984 / 0.8041 | 0.9984 / 0.9984 / 0.2797 | 0.9563 / 0.9996 / 0.9101 | 25,184 / 18,249 / 6,349 |

*Cross-Event Audit Note:* Because `monsoon_peak_20200828` and `cyclone_fani_20190504` on disk share identical deterministic backscatter grids (`scenes_identical_on_disk: true`), the `2020-08-28` run verifies pipeline execution stability rather than an independent atmospheric/flood geometry shift.

---

## 4. Phase 6: Multimodal Feature Fusion Ablation Study

**Script:** `python -m src.models.run_multimodal_pipeline` | **Artifact:** `artifacts/models/multimodal_evaluation_results.json`

| Configuration | Features | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAR_only` | 5 | 0.9985 | 0.9968 | **0.9988** | 0.9983 | **0.9999** | **0.9999** | 0.0011 |
| `DEM_Rainfall` | 9 | 0.7987 | 0.7564 | 0.5845 | 0.7583 | 0.8816 | 0.8070 | 0.1544 |
| `SAR_DEM` | 11 | **0.9988** | 0.9978 | **0.9988** | **0.9987** | **0.9999** | **0.9999** | **0.0010** |
| `SAR_DEM_Rainfall` | 14 | **0.9988** | 0.9978 | **0.9988** | **0.9987** | **0.9999** | **0.9999** | 0.0011 |
| `Full_Multimodal` | 19 | **0.9988** | 0.9978 | 0.9985 | 0.9986 | **0.9999** | **0.9999** | 0.0011 |
| `EarlyFusion_XGBoost` | 19 | 0.9986 | 0.9978 | 0.9980 | 0.9984 | 0.9998 | 0.9996 | 0.0011 |
| `LateFusion_SoftVoting` | 19 | 0.8016 | 0.9982 | 0.4055 | 0.7236 | 0.9918 | 0.9802 | 0.1091 |
| `LateFusion_WeightedVoting` | 19 | 0.9942 | **0.9987** | 0.9840 | 0.9935 | 0.9991 | 0.9982 | 0.0593 |
| `LateFusion_Stacking` | 19 | 0.8734 | 0.9976 | 0.6218 | 0.8396 | 0.9993 | 0.9982 | 0.0494 |

---

## 5. Phase 7: Deep Ensemble Uncertainty, Calibration & Conformal Coverage

**Script:** `python -m src.uncertainty.run_uncertainty_pipeline` | **Artifact:** `artifacts/uncertainty/uncertainty_evaluation_results.json`

- **5-Member Deep Ensemble (4-Fold Spatial Block OOF):** Accuracy = `0.9992`, Macro-F1 = `0.9992`, ROC-AUC = `0.9997`, PR-AUC = `0.9996`, Brier = `0.0007`, ECE = `0.0005`, MCE = `0.2515`, NLL = `0.0054`.
- **Information-Theoretic Uncertainty Decomposition:** Mean Total Entropy = `0.003435 bits`, Mean Aleatoric Entropy = `0.003126 bits`, Mean Epistemic MI = `0.000309 bits`, Mean Std = `0.000403` (Max Disagreement = `0.309589`).
- **Split Conformal Prediction (Calibrated `SE_BLOCK` $n=2,676$, Tested `SW_BLOCK` $n=2,550$):**
  - $\alpha = 0.01$ (99% nominal): Empirical Coverage = `94.47%` (gap `-4.53%`), Avg Set Size = `0.9451`.
  - $\alpha = 0.05$ (95% nominal): Empirical Coverage = `78.24%` (gap `-16.76%`), Avg Set Size = `0.7824`.
  - $\alpha = 0.10$ (90% nominal): Empirical Coverage = `70.39%` (gap `-19.61%`), Avg Set Size = `0.7039`.
- **Spatial Cross-Conformal Shifts ($\alpha = 0.05$):** `NE→NW`: `98.93%`, `NW→SE`: `97.57%`, `SE→SW`: `78.24%`, `SW→NE`: `96.06%` — empirically demonstrating exchangeability breakdown under spatial distribution shift.

---

## 6. Phase 8: Explainable AI (SHAP & Captum Integrated Gradients)

**Script:** `python -m src.explainability.run_explainability_pipeline` | **Artifact:** `artifacts/explainability/explainability_evaluation_results.json`

- **Global Modality Contribution Shares ($N=1,200$ samples):** `SAR_Radar` = `82.73%` (`sar_event_vh_db` 33.39%, `sar_delta_vv_db` 31.37%, `sar_event_vv_db` 15.24%), `DEM_Topography` = `12.63%` (`topographic_wetness_index` 5.32%, `slope_deg` 2.69%), `Landcover_Surface` = `4.64%` (`runoff_coefficient` 2.49%), `Hydrometeorology` = `0.00%` (spatially invariant across single-event grid).
- **Explanation Faithfulness (Top-K Ablation):** Mean prediction shifts `[0.0722, 0.3397, 0.3399, 0.3399, 0.3400, 0.3400]`, Spearman $\rho = 1.0000$, `is_strictly_monotonic = True`.
- **Cross-Method Consistency (SHAP vs. Captum IG):** Sample Cosine Similarity = `0.6483 ± 0.1236`, Sample Rank Correlation = `0.7140`, Global Feature Rank Correlation = `0.7731`.
- **Lipschitz Stability:** Noise $\sigma=0.01 \rightarrow 0.9998$, $\sigma=0.05 \rightarrow 0.9978$, $\sigma=0.10 \rightarrow 0.9921$ cosine similarity.

---

## 7. Phase 9: Hybrid RAG Retrieval Evaluation

**Script:** `HybridRetriever` (`alpha=0.5`, BM25 + ChromaDB `all-MiniLM-L6-v2` / offline fallback) over `data/documents/` (`3` indexed chunks: `ndma_guideline.txt#c0`, `imd_report.txt#c0`, `osdma_flood_sop.txt#c0`).

| Query | Top-Ranked Chunk | P@5 | R@5 | MRR |
| :--- | :--- | :---: | :---: | :---: |
| `"What does NDMA say about early warning systems?"` | `ndma_guideline.txt#c0` | 0.2000 | 1.0000 | 1.0000 |
| `"Seasonal monsoon outlook heavy rainfall eastern coastal regions"` | `imd_report.txt#c0` | 0.2000 | 1.0000 | 1.0000 |
| `"OSDMA dewatering pumps Gangua Nallah evacuation shelter SOP"` | `osdma_flood_sop.txt#c0` | 0.2000 | 1.0000 | 1.0000 |
| **Mean Across Queries** | — | **0.2000** | **1.0000** | **1.0000** |

*Note:* `P@5 = 0.2000` is the exact theoretical ceiling when 1 ground-truth chunk exists per query and `k = 5` (truncated to corpus size 3 by retriever, divided by `k = 5` per standard `Precision@5` definition in `src/rag/rag_evaluator.py`).

