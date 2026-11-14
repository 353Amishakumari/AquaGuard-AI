"""Test suite for data ingestion, rainfall, SAR, and multimodal dataset builder."""

import pytest
import numpy as np
import pandas as pd

from src.data_ingestion.rainfall import RainfallDataIngestion
from src.data_ingestion.sentinel1 import Sentinel1SARProcessor
from src.preprocessing.dataset_builder import MultimodalDatasetBuilder


def test_rainfall_ingestion_and_api():
    ingestion = RainfallDataIngestion()

    # Test IMD classification
    assert ingestion.classify_imd_intensity(1.5) == "Very Light Rain"
    assert ingestion.classify_imd_intensity(25.0) == "Moderate Rain"
    assert ingestion.classify_imd_intensity(75.0) == "Heavy Rain"
    assert ingestion.classify_imd_intensity(150.0) == "Very Heavy Rain"
    assert ingestion.classify_imd_intensity(220.0) == "Extremely Heavy Rain"

    # Test API decay calculation
    rain_series = [10.0, 20.0, 0.0, 50.0, 15.0, 30.0, 70.0]
    api = ingestion.compute_antecedent_precipitation_index(rain_series, decay_factor=0.85)
    assert api > 50.0

    # Test historical series generation
    df = ingestion.generate_bhubaneswar_historical_rainfall_series(
        start_date="2019-05-01", end_date="2019-05-10"
    )
    assert len(df) == 10
    assert "rainfall_1day_mm" in df.columns
    assert "rainfall_3day_cumulative_mm" in df.columns
    assert "antecedent_precipitation_index_7d" in df.columns

    # Verify Cyclone Fani peak on May 3, 2019
    fani_record = df[df["date"] == "2019-05-03"].iloc[0]
    assert fani_record["rainfall_1day_mm"] > 200.0


def test_sentinel1_sar_processor():
    sar = Sentinel1SARProcessor()
    vv, vh, inun_mask, transform = sar.generate_calibrated_sar_scene(
        event_name="test_flood", acquisition_date="2019-05-04", is_flood_event=True, width=100, height=100
    )

    assert vv.shape == (100, 100)
    assert vh.shape == (100, 100)
    assert inun_mask.shape == (100, 100)

    # In C-Band SAR, VH is always lower (more negative in dB) than VV
    assert np.mean(vh) < np.mean(vv)
    # Flood pixels must exist
    assert np.sum(inun_mask == 1) > 0


def test_multimodal_dataset_builder():
    builder = MultimodalDatasetBuilder(sample_step=8)  # stride 8 for fast unit test
    df = builder.build_aligned_feature_matrix()

    required_cols = [
        "latitude", "longitude", "elevation_m", "slope_deg",
        "topographic_wetness_index", "landcover_class", "impervious_fraction",
        "distance_to_drainage_m", "spatial_block_id", "susceptibility_class"
    ]
    for col in required_cols:
        assert col in df.columns

    assert len(df) > 500
    assert set(df["susceptibility_class"].unique()).issubset({0, 1, 2, 3})
    assert len(df["spatial_block_id"].unique()) == 4
