"""Smoke and functional tests for Streamlit UI helpers, Home.py, and FastAPI backend."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.components.workflow_helpers import (
    MAX_UPLOAD_BYTES,
    build_demo_scenario_inputs,
    execute_workflow_from_ui,
    load_uploaded_raster_bytes,
)
from src.api.main import app


def test_streamlit_home_syntax():
    """Verify that app/Home.py compiles without syntax errors."""
    app_path = Path(__file__).resolve().parent.parent / "app" / "Home.py"
    assert app_path.exists(), "app/Home.py does not exist"
    compiled = py_compile.compile(str(app_path), doraise=True)
    assert compiled is not None


def test_uploaded_raster_validation_and_size_limit(tmp_path):
    """In-memory upload helper validates .npy arrays and enforces 25 MB limit."""
    arr = np.full((10, 10), -15.0, dtype=np.float32)
    npy_path = tmp_path / "band.npy"
    np.save(npy_path, arr)

    loaded, err = load_uploaded_raster_bytes("band.npy", npy_path.read_bytes())
    assert err is None
    assert loaded is not None and loaded.shape == (10, 10)

    oversized = b"x" * (MAX_UPLOAD_BYTES + 1)
    loaded_big, err_big = load_uploaded_raster_bytes("big.npy", oversized)
    assert loaded_big is None
    assert "exceeds 25 mb limit" in err_big.lower()

    bad_ext, err_ext = load_uploaded_raster_bytes("notes.txt", b"hello")
    assert bad_ext is None
    assert "unsupported file extension" in err_ext.lower()


def test_demo_data_builder_and_ui_workflow():
    """Demo inputs are clearly labeled DEMO DATA and run through the 7-agent workflow."""
    demo = build_demo_scenario_inputs("DEMO DATA: Severe Cyclone Profile")
    assert demo["metadata"]["is_demo_data"] is True
    assert "DEMO DATA" in demo["metadata"]["source"]

    res = execute_workflow_from_ui(demo)
    assert res["validation"]["status"] == "PASSED"
    assert res["generated_report"]["status"] == "COMPLETED"


def test_fastapi_health_and_rag_endpoints():
    """FastAPI /health, /rag/query, and /assess endpoints respond safely."""
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    r_rag = client.post("/rag/query", json={"query": "NDMA early warning", "top_k": 3})
    assert r_rag.status_code == 200
    assert r_rag.json()["status"] == "COMPLETED"

    r_bad = client.post("/assess", json={"raw_inputs": None})
    assert r_bad.status_code == 400
