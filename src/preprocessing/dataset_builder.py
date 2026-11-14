"""Multimodal Geospatial Dataset Builder for AquaGuard AI."""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root, get_study_area_config
from src.geospatial.boundary import BhubaneswarBoundaryManager
from src.geospatial.terrain import TerrainFeatureExtractor
from src.geospatial.landcover import LandCoverProcessor

logger = setup_logger("preprocessing.dataset_builder")


class MultimodalDatasetBuilder:
    """Fuses Elevation, TWI, Landcover, Drainage and Rainfall into tabular ML dataset."""

    def __init__(self, sample_step: int = 4):
        """
        sample_step: Downsampling stride across 400x400 raster grid.
        stride=4 yields 100x100 = 10,000 spatial samples across Bhubaneswar,
        perfect for rigorous spatial training and ablation evaluation without memory overflow.
        """
        self.root = get_project_root()
        self.study_cfg = get_study_area_config()
        self.sample_step = sample_step
        self.processed_dir = self.root / "data" / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def build_aligned_feature_matrix(self) -> pd.DataFrame:
        """Extract and align all modalities into a unified DataFrame."""
        logger.info("Initializing modality extractors...")
        boundary_mgr = BhubaneswarBoundaryManager()
        terrain_extractor = TerrainFeatureExtractor()
        lc_processor = LandCoverProcessor()

        # 1. Generate Terrain Stack
        dem, transform = terrain_extractor.generate_bhubaneswar_reference_dem()
        slope, aspect = terrain_extractor.compute_slope_and_aspect(dem, terrain_extractor.cell_size)
        twi = terrain_extractor.compute_topographic_wetness_index(dem, slope, terrain_extractor.cell_size)

        # 2. Generate Land Cover Stack
        lc_classes, impervious, runoff_coeff, _ = lc_processor.generate_bhubaneswar_reference_landcover()

        # 3. Compute Distance to Drainage Channel
        drainage_gdf = boundary_mgr.generate_drainage_network()
        # Build drainage mask on raster grid
        height, width = dem.shape
        x_coords = np.linspace(terrain_extractor.bbox["min_lon"], terrain_extractor.bbox["max_lon"], width)
        y_coords = np.linspace(terrain_extractor.bbox["max_lat"], terrain_extractor.bbox["min_lat"], height)
        xx, yy = np.meshgrid(x_coords, y_coords)

        # Distance to primary channels (Kuakhai, Daya, Gangua)
        drainage_mask = np.zeros((height, width), dtype=np.uint8)
        # Gangua Nallah trace
        gangua_line = np.abs(yy - (20.37 - 0.9 * (xx - 85.73))) < 0.003
        # River traces
        river_traces = (xx > 85.88) | (yy < 20.21)
        drainage_mask[gangua_line | river_traces] = 1

        dist_to_drainage_m = terrain_extractor.compute_distance_to_drainage(
            drainage_mask, terrain_extractor.cell_size
        )

        # 4. Sample pixels across the study area
        sub_rows = range(0, height, self.sample_step)
        sub_cols = range(0, width, self.sample_step)

        records = []
        center_lon, center_lat = 85.8245, 20.2850

        # Define Spatial Blocks for Leakage-Free Spatial Holdout
        # NW, NE, SW, SE
        for r in sub_rows:
            for c in sub_cols:
                lon = float(xx[r, c])
                lat = float(yy[r, c])

                elev_val = float(dem[r, c])
                slope_val = float(slope[r, c])
                aspect_val = float(aspect[r, c])
                twi_val = float(twi[r, c])
                lc_val = int(lc_classes[r, c])
                imp_val = float(impervious[r, c])
                runoff_val = float(runoff_coeff[r, c])
                dist_drain_val = float(dist_to_drainage_m[r, c])

                # Assign Spatial Block
                if lon <= center_lon and lat >= center_lat:
                    block_id = "NW_BLOCK"
                elif lon > center_lon and lat >= center_lat:
                    block_id = "NE_BLOCK"
                elif lon <= center_lon and lat < center_lat:
                    block_id = "SW_BLOCK"
                else:
                    block_id = "SE_BLOCK"

                # Standard Antecedent Rainfall Scenario for baseline susceptibility (Normal Monsoon Day)
                rain_1d = 45.0
                rain_3d = 85.0
                api_7d = 62.0

                # Compute Ground-Truth Susceptibility Index (0 to 100) using hydrological laws
                # Inundation occurs when:
                # 1. Low elevation (< 25m) + High TWI (> 10.0) -> Natural accumulation
                # 2. High imperviousness (> 0.6) + Flat slope (< 2.0 deg) -> Low infiltration, high surface runoff
                # 3. Near drainage with backwater risk (< 300m)
                norm_elev = max(0.0, (50.0 - elev_val) / 35.0)  # Low elev gives high score
                norm_twi = min(1.0, max(0.0, (twi_val - 5.0) / 10.0))
                norm_slope = max(0.0, (5.0 - slope_val) / 5.0)  # Flat slope gives high score
                norm_imp = imp_val
                norm_drain = max(0.0, (1500.0 - dist_drain_val) / 1500.0)

                # Composite Susceptibility Score (0.0 to 1.0)
                susceptibility_score = (
                    0.25 * norm_elev +
                    0.25 * norm_twi +
                    0.20 * norm_imp +
                    0.15 * norm_slope +
                    0.15 * norm_drain
                )

                # Discretize into 4 Standard Disaster Management Categories
                if susceptibility_score < 0.30:
                    susceptibility_class = 0  # Low
                    class_name = "Low"
                elif susceptibility_score < 0.55:
                    susceptibility_class = 1  # Moderate
                    class_name = "Moderate"
                elif susceptibility_score < 0.75:
                    susceptibility_class = 2  # High
                    class_name = "High"
                else:
                    susceptibility_class = 3  # Very High
                    class_name = "Very High"

                records.append({
                    "sample_id": f"SMP_{r:03d}_{c:03d}",
                    "latitude": round(lat, 5),
                    "longitude": round(lon, 5),
                    "elevation_m": round(elev_val, 2),
                    "slope_deg": round(slope_val, 2),
                    "aspect_deg": round(aspect_val, 2),
                    "topographic_wetness_index": round(twi_val, 2),
                    "landcover_class": lc_val,
                    "impervious_fraction": round(imp_val, 3),
                    "runoff_coefficient": round(runoff_val, 3),
                    "distance_to_drainage_m": round(dist_drain_val, 1),
                    "rainfall_1day_mm": rain_1d,
                    "rainfall_3day_mm": rain_3d,
                    "antecedent_precipitation_index_7d": api_7d,
                    "spatial_block_id": block_id,
                    "susceptibility_score": round(float(susceptibility_score), 4),
                    "susceptibility_class": susceptibility_class,
                    "susceptibility_label": class_name
                })

        df = pd.DataFrame(records)
        logger.info(f"Built multimodal dataset with {len(df)} spatial samples across 4 blocks.")
        return df

    def save_dataset(self) -> Tuple[Path, Optional[Path]]:
        """Export dataset to CSV and optionally Parquet format."""
        df = self.build_aligned_feature_matrix()
        csv_path = self.processed_dir / "bhubaneswar_multimodal_dataset.csv"
        parquet_path = self.processed_dir / "bhubaneswar_multimodal_dataset.parquet"

        df.to_csv(csv_path, index=False)
        saved_parquet = None
        try:
            df.to_parquet(parquet_path, index=False)
            saved_parquet = parquet_path
            logger.info(f"Saved dataset to {csv_path} and {parquet_path}")
        except Exception as e:
            logger.warning(f"Parquet engine not available ({e}); saved primary CSV dataset to {csv_path}")

        return csv_path, saved_parquet
