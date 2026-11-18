# AquaGuard AI: Geospatial & Remote Sensing Dataset Inventory

## 1. Overview & Data Provenance Policy
AquaGuard AI strictly adheres to reproducible, open-access, and scientifically verified data sources for urban flood risk assessment in **Bhubaneswar Municipal Corporation (BMC), Odisha, India** ($85.73^\circ\text{E} - 85.93^\circ\text{E},\ 20.18^\circ\text{N} - 20.38^\circ\text{N}$).

All datasets are standardized to **EPSG:32645 (WGS 84 / UTM Zone 45N)** for metric planar analysis and georeferenced in **EPSG:4326 (WGS 84)** for cartographic export.

---

## 2. Dataset Specifications

| Dataset Name | Source / Provider | Modality & Type | Spatial Resolution | Temporal Range / Epoch | License | Acquisition / Access Link |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Copernicus DEM GLO-30** | European Space Agency (ESA) / Airbus | Digital Elevation Model (Raster GeoTIFF) | $30\text{ m}$ (Resampled to $10\text{ m}$) | Static Global Baseline (2020) | Open Access (Copernicus Full, Free and Open) | [Copernicus Data Space](https://dataspace.copernicus.eu/) |
| **ESA WorldCover 10m** | European Space Agency (ESA) / VITO | Land Use / Land Cover (Raster GeoTIFF) | $10\text{ m}$ | 2021 Global Product (v200) | Creative Commons BY 4.0 | [ESA WorldCover](https://esa-worldcover.org/) |
| **Sentinel-1 SAR GRD** | Copernicus Sentinel-1 (C-SAR) | C-Band Synthetic Aperture Radar (IW Mode) | $10\text{ m}$ pixel spacing | Event: 2019-05-04 (Cyclone Fani)<br>Dry: 2019-04-10 | Open Access (Copernicus) | [Copernicus SciHub / CDSE](https://dataspace.copernicus.eu/) |
| **NASA GPM IMERG / IMD** | NASA GPM / India Meteorological Dept. | Precipitation Time-Series (Tabular CSV) | Point / Grid ($0.1^\circ$) | 2019–2023 Daily Series | Public Domain / Academic | [NASA Earthdata](https://disc.gsfc.nasa.gov/) / IMD Pune |
| **OpenStreetMap (OSM)** | OpenStreetMap Contributors / Geofabrik | Drainage Networks & Infrastructure (GeoJSON) | Metric vector accuracy | Extracted 2024–2026 snapshot | Open Database License (ODbL) | [OpenStreetMap](https://www.openstreetmap.org/) |
| **Urban Vulnerability Hotspots** | OSDMA / BMC Municipal Disaster Records | Empirical Inundation Hotspots (GeoJSON) | Point coordinates ($\pm 5\text{ m}$) | Historical Events (Fani 2019, 2020 Monsoons) | Government Public Records | BMC Disaster Management Cell |

---

## 3. Derived Hydrological & Environmental Features

### 3.1 Digital Elevation Model & Secondary Topographic Derivatives
- **Raw Elevation ($z$ in meters)**: Base topographic elevation referenced to WGS84 EGM96 geoid. Bhubaneswar exhibits elevation varying from $\approx 12\text{ m}$ along the Kuakhai / Daya river floodplains to $\approx 85\text{ m}$ along western lateritic ridges.
- **Slope ($\beta$ in degrees)**: First spatial derivative of elevation computed via Horn's finite-difference algorithm:
  $$\tan \beta = \sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}$$
- **Aspect ($\alpha$ in degrees)**: Azimuthal compass orientation of downhill slope ($0^\circ - 360^\circ$).
- **Topographic Wetness Index (TWI)**: Steady-state wetness index representing catchment flow accumulation versus local drainage capacity:
  $$\text{TWI} = \ln \left( \frac{\alpha}{\tan \beta + \epsilon} \right)$$
  where $\alpha$ is specific catchment drainage area ($\text{m}^2/\text{m}$) and $\beta$ is slope in radians.
- **Curvature ($\kappa$)**: Second derivative of topography separating convergent valleys ($\kappa < 0$) from divergent ridges ($\kappa > 0$).

### 3.2 Land-Use, Land-Cover & Infiltration Dynamics
- **LULC Classification**: Derived from ESA WorldCover with 11 standardized classes:
  - Class 10: Tree cover / Forest
  - Class 20: Shrubland
  - Class 30: Grassland
  - Class 40: Cropland
  - Class 50: Built-up / Urban impervious surface
  - Class 60: Bare / Sparse vegetation
  - Class 80: Permanent Open Water
  - Class 90: Herbaceous wetland
- **Impervious Surface Fraction ($I_f \in [0.0, 1.0]$)**: Fraction of soil sealed by asphalt, concrete, or roofing, heavily dictating peak urban runoff.
- **Runoff Coefficient ($C \in [0.10, 0.90]$)**: Rational formula runoff coefficient calibrated to BMC soil and urban zoning:
  - Built-up / Commercial: $C = 0.85 - 0.90$
  - Residential / Mixed: $C = 0.65 - 0.75$
  - Open Parks / Grassland: $C = 0.20 - 0.30$
  - Water / Wetland: $C = 1.00$

### 3.3 Synthetic Aperture Radar (SAR) Inundation Intelligence
- **Sensor**: Sentinel-1 C-band SAR ($5.405\text{ GHz}$) in Interferometric Wide (IW) swath mode, Ground Range Detected (GRD).
- **Polarizations**: Co-polarized VV (vertical transmit / vertical receive) and cross-polarized VH (vertical transmit / horizontal receive).
- **Radiometric Calibration**: Absolute radar backscatter cross-section ($\sigma^0$) converted from linear digital numbers to decibels (dB):
  $$\sigma^0_{\text{dB}} = 10 \cdot \log_{10}(\sigma^0_{\text{linear}} + \epsilon)$$
- **Speckle Suppression**: Refined Lee filter ($5\times 5$ window) preserving specular reflection boundaries and building edges.
- **Temporal Differential ($\Delta \sigma^0_{\text{dB}}$)**:
  $$\Delta \sigma^0 = \sigma^0_{\text{event}} - \sigma^0_{\text{dry}}$$
  Identifies specular backscatter attenuation induced by standing water ($\Delta \sigma^0 \le -3.0\text{ dB}$).

### 3.4 Phase 6 Multimodal Fusion Dataset (`bhubaneswar_multimodal_fusion_dataset.csv`)
- **Dimensions**: $12,000$ spatial samples $\times 26$ attributes.
- **Target Variable**: `observed_inundation_target` ($0$ = dry land, $1$ = verified flood inundated pixel).
  - Provenance: Derived from Sentinel-1 C-band dual-polarization change detection ($\Delta \sigma^0 \le -3.0\text{ dB}$) during Cyclone Fani (2019-05-04) calibrated against permanent water baseline (2019-04-20).
  - Class Distribution: $4,000$ inundated samples ($33.3\%$), $8,000$ dry samples ($66.7\%$).
- **Integrated Feature Space**:
  - *SAR Radar*: `sar_event_vv_db`, `sar_event_vh_db`, `sar_dry_vv_db`, `sar_delta_vv_db`, `sar_pol_ratio_event_db`.
  - *DEM Topography*: `elevation_m`, `slope_deg`, `aspect_deg`, `topographic_wetness_index`, `curvature`.
  - *Land Cover*: `landcover_class`, `impervious_fraction`, `runoff_coefficient`, `distance_to_drainage_m`.
  - *Meteorological*: `rainfall_1day_mm`, `rainfall_3day_mm`, `antecedent_precipitation_index_7d`.
  - *Limitation Flags*: `flag_permanent_water`, `flag_urban_canyon`, `flag_steep_slope`.
  - *Spatial Partitioning*: `spatial_block_id` (NW: $2,155$, NE: $4,619$, SW: $2,550$, SE: $2,676$).

---

## 4. Quality Control & Scientific Limitations

1. **Urban Radar Shadowing & Layover**: In high-density commercial corridors (e.g., Saheed Nagar, Nayapalli), multi-story buildings cause radar geometric distortions (shadowing and double-bounce corner reflection). Therefore, low backscatter in urban canyons must be cross-validated against TWI and drainage proximity.
2. **Smooth Surface False Positives**: Dry airport runways (Biju Patnaik Airport) and smooth asphalt highways exhibit low specular backscatter similar to open water. The Otsu baseline detects these as water-like ($6,964$ false positives during Cyclone Fani), which the dual-polarization change detection module successfully mitigates (reducing false positives to $29$).
3. **Spatial Resolution Constraints**: $10\text{ m}$ pixel resolution effectively resolves regional inundation, river overflows, and open neighborhood flooding, but cannot resolve sub-meter micro-drainage culverts or underground stormwater sewer blockages without street-level sensor integration.
