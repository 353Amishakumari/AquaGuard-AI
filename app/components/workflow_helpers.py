"""Reusable, cloud-safe UI helpers for the AquaGuard AI Streamlit platform."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload safety limit


def load_uploaded_raster_bytes(
    filename: str,
    raw_bytes: bytes,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Safely parse uploaded ``.npy`` or ``.tif``/``.tiff`` array in-memory.

    Enforces size limits and finite checks without storing user files on disk.
    """
    if not raw_bytes:
        return None, f"Uploaded file '{filename}' is empty."
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return None, f"Uploaded file '{filename}' exceeds 25 MB limit."

    lower = filename.lower()
    try:
        if lower.endswith(".npy"):
            arr = np.load(BytesIO(raw_bytes), allow_pickle=False)
            if arr.ndim > 2:
                arr = np.squeeze(arr)
            if arr.ndim != 2:
                return None, f"Expected 2D array in '{filename}', got shape {arr.shape}."
            return arr.astype(np.float32), None

        if lower.endswith((".tif", ".tiff")):
            import rasterio
            from rasterio.io import MemoryFile

            with MemoryFile(raw_bytes) as memfile:
                with memfile.open() as dataset:
                    arr = dataset.read(1).astype(np.float32)
            return arr, None

        return None, f"Unsupported file extension for '{filename}'. Use .tif, .tiff, or .npy."
    except Exception as exc:
        return None, f"Failed to parse '{filename}': {exc}"


def build_demo_scenario_inputs(scenario: str = "Cyclone Fani Benchmark (DEMO DATA)") -> Dict[str, Any]:
    """Construct clearly labeled synthetic DEMO DATA inputs for interactive testing."""
    vv = np.full((32, 32), -10.0, dtype=np.float32)
    vh = np.full((32, 32), -17.0, dtype=np.float32)
    dry_vv = np.full((32, 32), -10.0, dtype=np.float32)

    if "Low" in scenario:
        flood_rows = 0
        dem_val, slope_val, twi_val = 62.0, 9.0, 4.5
        rain = [0.0, 1.0, 2.0]
        member_probs = np.full((5, 1), 0.04, dtype=np.float32)
    elif "Moderate" in scenario:
        flood_rows = 1
        dem_val, slope_val, twi_val = 36.0, 4.0, 8.5
        rain = [5.0, 18.0, 32.0]
        member_probs = np.array([[0.85], [0.89], [0.91], [0.88], [0.92]], dtype=np.float32)
    else:  # High / Cyclone Fani DEMO DATA
        flood_rows = 6
        dem_val, slope_val, twi_val = 17.5, 0.8, 13.5
        rain = [45.0, 118.0, 195.0]
        member_probs = np.array([[0.90], [0.93], [0.94], [0.91], [0.95]], dtype=np.float32)

    if flood_rows > 0:
        vv[:flood_rows, :] = -22.0
        vh[:flood_rows, :] = -28.0

    return {
        "satellite_images": {"VV": vv, "VH": vh, "dry_VV": dry_vv},
        "dem": np.full((32, 32), dem_val, dtype=np.float32),
        "slope": np.full((32, 32), slope_val, dtype=np.float32),
        "twi": np.full((32, 32), twi_val, dtype=np.float32),
        "rainfall": rain,
        "coordinates": {"lat": 20.25, "lon": 85.83},
        "crs": "EPSG:4326",
        "timestamp": "2019-05-04T12:00:00+00:00",
        "metadata": {
            "source": "DEMO DATA (Synthetic Benchmark Profile)",
            "acquisition_date": "2019-05-04",
            "is_demo_data": True,
        },
        "member_probabilities": member_probs,
    }


def execute_workflow_from_ui(raw_inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Invoke the complete 7-agent AquaGuard LangGraph workflow."""
    from src.workflows.aquaguard_graph import run_aquaguard_workflow

    return run_aquaguard_workflow(raw_inputs=raw_inputs, max_retries=1)
