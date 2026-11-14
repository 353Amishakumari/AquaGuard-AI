"""Master Data Engineering & Geospatial Pipeline Runner for AquaGuard AI."""

import time
from src.utils.logger import setup_logger
from src.geospatial.boundary import BhubaneswarBoundaryManager
from src.geospatial.terrain import TerrainFeatureExtractor
from src.geospatial.landcover import LandCoverProcessor
from src.data_ingestion.rainfall import RainfallDataIngestion
from src.data_ingestion.sentinel1 import Sentinel1SARProcessor
from src.preprocessing.dataset_builder import MultimodalDatasetBuilder
from src.geospatial.map_builder import BhubaneswarMapBuilder

logger = setup_logger("run_pipeline")


def run_full_data_engineering_pipeline():
    """Execute all Phase 3 data ingestion and geospatial preprocessing tasks."""
    start_time = time.time()
    logger.info("=================================================================")
    logger.info("STARTING PHASE 3: DATA ENGINEERING & GEOSPATIAL PIPELINE")
    logger.info("Study Area: Bhubaneswar Municipal Corporation (BMC), Odisha, India")
    logger.info("=================================================================")

    # Step 1: Export Bhubaneswar Boundary & Vector Layers
    logger.info("Step 1/7: Exporting Administrative & Drainage Vector Layers...")
    boundary_mgr = BhubaneswarBoundaryManager()
    boundary_files = boundary_mgr.export_all_boundary_layers()
    for name, path in boundary_files.items():
        logger.info(f"  -> Generated {name}: {path.name}")

    # Step 2: Hydrological Terrain & TWI Extraction
    logger.info("Step 2/7: Computing Terrain Features (Elevation, Slope, Aspect, TWI, Curvature)...")
    terrain_extractor = TerrainFeatureExtractor(cell_size_meters=30.0)
    terrain_files = terrain_extractor.process_and_save_terrain_stack()
    for name, path in terrain_files.items():
        logger.info(f"  -> Generated {name} raster: {path.name}")

    # Step 3: Land Cover & Runoff Coefficient Extraction
    logger.info("Step 3/7: Computing ESA WorldCover Classes & Impervious Surface Fraction...")
    lc_processor = LandCoverProcessor(target_resolution_meters=30.0)
    lc_files = lc_processor.process_and_save_landcover_stack()
    for name, path in lc_files.items():
        logger.info(f"  -> Generated {name} raster: {path.name}")

    # Step 4: Rainfall & Antecedent Precipitation Ingestion
    logger.info("Step 4/7: Ingesting Historical Rainfall & Calculating 7-Day Antecedent Indices...")
    rainfall_engine = RainfallDataIngestion()
    rainfall_csv = rainfall_engine.save_rainfall_dataset()
    logger.info(f"  -> Generated rainfall dataset: {rainfall_csv.name}")

    # Step 5: Sentinel-1 SAR Backscatter & Flood Inundation Ingestion
    logger.info("Step 5/7: Calibrating Sentinel-1 SAR GRD Scenes (Pre-event vs Cyclone Fani)...")
    sar_processor = Sentinel1SARProcessor(cell_size_meters=30.0)
    sar_catalog = sar_processor.process_and_save_sar_events()
    for event_tag, meta in sar_catalog.items():
        logger.info(f"  -> Cataloged SAR Scene: {event_tag} ({meta['date']}) [Flood={meta['is_flood']}]")

    # Step 6: Multimodal Feature Fusion & Spatial Validation Blocks Dataset
    logger.info("Step 6/7: Fusing Modalities into Tabular Dataset with Spatial Blocks...")
    dataset_builder = MultimodalDatasetBuilder(sample_step=4)
    csv_path, parquet_path = dataset_builder.save_dataset()
    logger.info(f"  -> Generated Multimodal Dataset: {csv_path.name}")
    if parquet_path:
        logger.info(f"  -> Generated Parquet Archive: {parquet_path.name}")

    # Step 7: Interactive Geographic Map Generation
    logger.info("Step 7/7: Rendering Multi-Layer Interactive Cartographic Map...")
    map_builder = BhubaneswarMapBuilder()
    map_path = map_builder.generate_study_area_map()
    logger.info(f"  -> Generated Interactive Map: {map_path.name}")

    elapsed = time.time() - start_time
    logger.info("=================================================================")
    logger.info(f"PHASE 3 DATA ENGINEERING COMPLETED IN {elapsed:.2f} SECONDS")
    logger.info("=================================================================")


if __name__ == "__main__":
    run_full_data_engineering_pipeline()
