"""Test suite for geospatial processing, terrain, and boundary modules."""

import pytest
import numpy as np
from pathlib import Path

from src.geospatial.boundary import BhubaneswarBoundaryManager
from src.geospatial.terrain import TerrainFeatureExtractor
from src.geospatial.landcover import LandCoverProcessor
from src.geospatial.map_builder import BhubaneswarMapBuilder


def test_bhubaneswar_boundary_and_blocks():
    mgr = BhubaneswarBoundaryManager()
    poly = mgr.generate_bmc_boundary_polygon()
    assert poly.is_valid
    assert poly.area > 0.01  # In degree squared units

    blocks = mgr.generate_spatial_blocks()
    assert len(blocks) == 4
    expected_ids = {"NW_BLOCK", "NE_BLOCK", "SW_BLOCK", "SE_BLOCK"}
    assert set(blocks["block_id"]) == expected_ids

    drainage = mgr.generate_drainage_network()
    assert len(drainage) >= 4
    names = list(drainage["name"])
    assert any("Kuakhai" in n for n in names)
    assert any("Gangua" in n for n in names)

    hotspots = mgr.generate_historical_vulnerable_hotspots()
    assert len(hotspots) >= 5
    for _, row in hotspots.iterrows():
        assert row["data_type"] == "Historical Observation"


def test_terrain_hydrological_features():
    extractor = TerrainFeatureExtractor(cell_size_meters=30.0)
    dem, transform = extractor.generate_bhubaneswar_reference_dem(width=100, height=100)
    assert dem.shape == (100, 100)
    assert np.min(dem) >= 10.0
    assert np.max(dem) <= 100.0

    slope, aspect = extractor.compute_slope_and_aspect(dem, cell_size=30.0)
    assert slope.shape == (100, 100)
    assert np.all(slope >= 0.0)
    assert np.all(aspect >= 0.0) and np.all(aspect <= 360.0)

    twi = extractor.compute_topographic_wetness_index(dem, slope, cell_size=30.0)
    assert twi.shape == (100, 100)
    assert np.min(twi) >= 2.0
    assert np.max(twi) <= 22.0


def test_landcover_and_runoff_coefficients():
    processor = LandCoverProcessor()
    lc, impervious, runoff, transform = processor.generate_bhubaneswar_reference_landcover(width=100, height=100)

    assert lc.shape == (100, 100)
    assert impervious.shape == (100, 100)
    assert runoff.shape == (100, 100)

    assert np.all(impervious >= 0.0) and np.all(impervious <= 1.0)
    assert np.all(runoff >= 0.05) and np.all(runoff <= 1.0)
    # Check that built-up pixels (50) have higher runoff than tree cover (10)
    assert LandCoverProcessor.RUNOFF_COEFFICIENTS[50] > LandCoverProcessor.RUNOFF_COEFFICIENTS[10]


def test_interactive_map_builder(tmp_path):
    builder = BhubaneswarMapBuilder()
    builder.maps_dir = tmp_path
    map_file = builder.generate_study_area_map("test_map.html")
    assert map_file.exists()
    assert map_file.stat().st_size > 5000  # Should be substantial HTML
