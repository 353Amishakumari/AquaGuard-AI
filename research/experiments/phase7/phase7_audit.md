# AquaGuard AI — Phase 7: Uncertainty Quantification Audit
**Document**: `research/experiments/phase7/phase7_audit.md`  
**Date**: November 18, 2026  
**Status**: Completed  
**Author**: AquaGuard AI Core Architecture & Research Team  

---

## 1. Executive Summary & Objective
Phase 7 introduces a scientifically grounded uncertainty quantification (UQ) framework for AquaGuard AI's urban flood risk assessment pipeline in **Bhubaneswar Municipal Corporation (BMC), Odisha, India**.
The objective is to equip the Phase 6 multimodal fusion predictions with:
1. **Epistemic Uncertainty**: Model lack-of-knowledge / parameter uncertainty captured via a 5-member Deep Ensemble.
2. **Aleatoric Uncertainty**: Inherent data noise, speckle, and observation ambiguity captured via information-theoretic entropy decomposition.
3. **Finite-Sample Distribution-Free Coverage Guarantees**: Split Conformal Prediction providing valid prediction sets at $90\%$, $95\%$, and $99\%$ nominal coverage levels.
4. **Rigorous Calibration Analysis**: Expected Calibration Error (ECE), Brier score, Negative Log-Likelihood (NLL), and reliability diagrams.

---

## 2. Inventory of Available Phase 6 Inputs & Artifacts

### 2.1 Tabular Datasets
- **Primary Fusion Dataset**: `data/processed/bhubaneswar_multimodal_fusion_dataset.csv`
  - Total Samples: $12,000$ spatial coordinate points.
  - Total Features: $26$ columns ($0$ missing values).
  - Target Variable: `observed_inundation_target` (Binary: $0 = \text{Dry}, 1 = \text{Inundated}$).
  - Class Distribution: $4,000$ Inundated ($33.33\%$), $8,000$ Dry ($66.67\%$).
  - Target Provenance: Derived from calibrated Sentinel-1 C-Band SAR dual-polarization change detection ($\Delta \sigma^0 \le -3\text{ dB}$) during Cyclone Fani ($2019\text{-}05\text{-}04$), verified against $18,250$ ground-truth radar pixels. Independent of model predictions.

### 2.2 Spatial Partitioning Geometry
- **Validation Blocks**: `data/processed/spatial_validation_blocks.geojson`
  - CRS: `EPSG:4326` (WGS 84).
  - Spatial Coverage: Bounding Box $(85.73^\circ\text{E} - 85.93^\circ\text{E},\ 20.18^\circ\text{N} - 20.38^\circ\text{N})$.
  - Block Distribution:
    - `NE_BLOCK`: $4,619$ samples
    - `SE_BLOCK`: $2,676$ samples
    - `SW_BLOCK`: $2,550$ samples
    - `NW_BLOCK`: $2,155$ samples

### 2.3 Phase 6 Benchmark Models & Verified Metrics
Verified from `artifacts/models/multimodal_evaluation_results.json`:
1. **SAR Only Baseline** (5 features): Accuracy = $0.9985$, F1 = $0.9983$, ROC-AUC = $0.9999$, Brier = $0.0011$.
2. **DEM + Rainfall Baseline** (9 features): Accuracy = $0.7987$, F1 = $0.7583$, ROC-AUC = $0.8816$, Brier = $0.1544$.
3. **SAR + DEM Fusion** (11 features): Accuracy = $0.9988$, F1 = $0.9987$, ROC-AUC = $0.9999$, Brier = $0.0010$.
4. **SAR + DEM + Rainfall** (14 features): Accuracy = $0.9988$, F1 = $0.9987$, ROC-AUC = $0.9999$, Brier = $0.0011$.
5. **Full Multimodal Early Fusion** (19 features): Accuracy = $0.9986$, F1 = $0.9984$, ROC-AUC = $0.9998$, Brier = $0.0011$.
6. **Late Fusion Stacking** (19 features): Accuracy = $0.8734$, F1 = $0.8396$, ROC-AUC = $0.9993$, Brier = $0.0494$.

### 2.4 Existing Model Checkpoints
- `artifacts/models/xgboost.joblib` ($2.5\text{ MB}$)
- `artifacts/models/random_forest.joblib` ($8.95\text{ MB}$)
- `artifacts/models/lightgbm.joblib` ($4.22\text{ MB}$)
- `artifacts/models/logistic_regression.joblib` ($1.16\text{ KB}$)
- `artifacts/models/ensemble_softvoting.joblib` ($31.35\text{ MB}$)
- `artifacts/models/unet_flood_sar.pth` ($7.75\text{ MB}$)

---

## 3. Input Feature Dimension & Modality Groups

The Phase 7 Deep Ensemble and Conformal Prediction pipeline operates on the 19 multimodal features:

| Modality Group | Feature Columns | Count | Physical Meaning |
| :--- | :--- | :---: | :--- |
| **SAR Radar** | `sar_event_vv_db`, `sar_event_vh_db`, `sar_delta_vv_db`, `sar_pol_ratio_event_db`, `flag_permanent_water` | 5 | Calibrated backscatter ($\sigma^0$), temporal drop, and cross-pol ratio |
| **DEM Topography** | `elevation_m`, `slope_deg`, `aspect_deg`, `topographic_wetness_index`, `curvature`, `distance_to_drainage_m` | 6 | Elevation gradient, catchment wetness tendency, drainage proximity |
| **Hydrometeorology** | `rainfall_1day_mm`, `rainfall_3day_mm`, `antecedent_precipitation_index_7d` | 3 | Cumulative event rainfall and 7-day soil moisture retention |
| **Land Use / Cover** | `landcover_class`, `impervious_fraction`, `runoff_coefficient`, `flag_urban_canyon`, `flag_steep_slope` | 5 | Infiltration resistance, urban sealing, and topographic edge flags |
| **Total Features** | | **19** | Standardized input vector $\mathbf{x} \in \mathbb{R}^{19}$ |

---

## 4. Methodological Architecture for Phase 7

### 4.1 Deep Ensemble Framework
- **Architecture**: Deep Neural Network (MLP) with 3 hidden layers ($128 \rightarrow 64 \rightarrow 32$), Batch Normalization, Dropout ($p=0.20$), and LeakyReLU activations.
- **Ensemble Size**: $M = 5$ independently trained members with distinct random seeds ($\{42, 43, 44, 45, 46\}$) and independent Xavier weight initializations.
- **Training Strategy**: Preserves identical 4-fold spatial block holdout partitions to prevent geographical data leakage.

### 4.2 Epistemic vs. Aleatoric Uncertainty Decomposition
Using the information-theoretic formulation of predictive uncertainty:
- **Ensemble Mean Probability**: $\bar{p}_c(x) = \frac{1}{M} \sum_{m=1}^M p_m(y=c \mid x)$
- **Total Predictive Uncertainty (Shannon Entropy)**:
  $$H(\bar{p}) = -\sum_{c \in \{0, 1\}} \bar{p}_c \log_2(\bar{p}_c + \epsilon)$$
- **Aleatoric Uncertainty (Expected Member Entropy)**:
  $$\mathbb{E}[H(p)] = \frac{1}{M} \sum_{m=1}^M \left( -\sum_{c \in \{0, 1\}} p_{m, c} \log_2(p_{m, c} + \epsilon) \right)$$
- **Epistemic Uncertainty (Mutual Information)**:
  $$I(y, \mathbf{w} \mid x) = H(\bar{p}) - \mathbb{E}[H(p)]$$
  *(Directly measures model disagreement and vanishes when all models converge to identical predictions).*

### 4.3 Split Conformal Prediction
- **Calibration Split**: Held-out spatial block or validation fold strictly withheld from model parameter updates.
- **Nonconformity Score**: Softmax hinge score:
  $$s_i = 1 - \hat{p}(y_i \mid x_i)$$
- **Conformal Quantile (with finite-sample correction)**:
  $$\hat{q} = \text{Quantile}\left(\{s_i\}_{i=1}^n, \frac{\lceil (n+1)(1-\alpha) \rceil}{n}\right)$$
- **Prediction Set**:
  $$C(x) = \{c \in \{0, 1\} : \hat{p}(c \mid x) \ge 1 - \hat{q}\}$$
- **Nominal Levels Tested**: $90\%$ ($\alpha=0.10$), $95\%$ ($\alpha=0.05$), $99\%$ ($\alpha=0.01$).
- **Exchangeability Discussion**: In urban hydrology, spatial autocorrelation violates strict exchangeability. We explicitly evaluate and report coverage across spatial blocks to quantify spatial distribution shifts.

---

## 5. Dependency & Software Verification
- Python 3.11.18 in active `.venv`
- PyTorch 2.15+cpu (`torch`, `torch.nn`, `torch.optim`) — **Verified working**
- Scikit-learn 1.8+ (`StandardScaler`, `metrics`) — **Verified working**
- Rasterio & GeoPandas — **Verified working**
- No missing dependencies identified.
