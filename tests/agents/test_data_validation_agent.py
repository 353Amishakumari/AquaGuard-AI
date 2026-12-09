import pytest
from src.workflows.state import GraphState
from src.agents.data_validation_agent import DataValidationAgent


def run_validation(raw_inputs):
    state = GraphState(raw_inputs=raw_inputs)
    agent = DataValidationAgent()
    return agent.run(state)


def test_valid_input():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((10, 10)), "VH": np.zeros((10, 10))},
        "dem": np.zeros((10, 10)),
        "slope": np.zeros((10, 10)),
        "twi": np.zeros((10, 10)),
        "rainfall": [0.0, 1.2, 3.4],
        "coordinates": {"lat": 20.0, "lon": 85.0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T12:00:00+00:00",
        "metadata": {"source": "satellite", "acquisition_date": "2023-01-01"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "PASSED"
    assert not state.errors


def test_missing_vv_vh():
    import numpy as np
    raw = {
        "satellite_images": {},
        "dem": np.zeros((10, 10)),
        "slope": np.zeros((10, 10)),
        "twi": np.zeros((10, 10)),
        "rainfall": [0.0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "sat", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("Missing required key 'satellite_images'" in e for e in state.errors)


def test_invalid_image_shape():
    class Dummy:
        shape = (0, 10)
    raw = {
        "satellite_images": {"VV": Dummy(), "VH": Dummy()},
        "dem": Dummy(),
        "slope": Dummy(),
        "twi": Dummy(),
        "rainfall": [1],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    # Expect error about empty dimension
    assert any("empty dimension" in e for e in state.errors)


def test_missing_dem_slope_twi():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        # dem missing
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("Missing required key 'dem'" in e for e in state.errors)


def test_invalid_rainfall():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": ["not_a_number"],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("Rainfall values must be numeric" in e for e in state.errors)


def test_invalid_coordinates():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 100, "lon": -200},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("Latitude must be between" in e for e in state.errors)
    assert any("Longitude must be between" in e for e in state.errors)


def test_invalid_crs():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "",  # empty string
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("CRS must be a non‑empty string" in e for e in state.errors)


def test_invalid_timestamp():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "not-a-date",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("Timestamp must be ISO‑8601" in e for e in state.errors)


def test_future_timestamp():
    import numpy as np, datetime
    future = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)).isoformat()
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": future,
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("future" in e.lower() for e in state.errors)


def test_missing_metadata_fields():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s"},
    }
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    assert any("Metadata missing required field 'acquisition_date'" in e for e in state.errors)


def test_multiple_errors():
    raw = {}
    state = run_validation(raw)
    assert state.validation["status"] == "FAILED"
    # Should contain many error messages
    assert len(state.errors) >= 5


def test_graphstate_preservation():
    import numpy as np
    raw = {
        "satellite_images": {"VV": np.zeros((1,1)), "VH": np.zeros((1,1))},
        "dem": np.zeros((1,1)),
        "slope": np.zeros((1,1)),
        "twi": np.zeros((1,1)),
        "rainfall": [0],
        "coordinates": {"lat": 0, "lon": 0},
        "crs": "EPSG:4326",
        "timestamp": "2023-01-01T00:00:00+00:00",
        "metadata": {"source": "s", "acquisition_date": "2023"},
    }
    state = run_validation(raw)
    # Ensure other fields remain None
    assert state.flood_prediction is None
    assert state.uncertainty is None
    assert state.errors == []

