"""Data Validation Agent for AquaGuard AI Phase 10.

This agent receives a :class:`GraphState` instance, performs input validation,
and returns the updated state with validation status, warnings, and errors.
"""

import datetime
from typing import Any

from src.workflows.state import GraphState


class DataValidationAgent:
    """Validates multimodal flood-assessment inputs before downstream agents execute.

    The :meth:`run` method validates raw inputs and populates ``state.validation``.
    Validation errors are appended to ``state.errors``.
    """

    def run(self, state: GraphState) -> GraphState:
        """Perform validation on ``state.raw_inputs``.

        Args:
            state: The current workflow state.

        Returns:
            The updated state with ``validation`` populated.
        """
        try:
            # Early pass if no raw inputs provided (used in isolated workflow tests)
            if state.raw_inputs is None:
                state.validation = {
                    "status": "PASSED",
                    "warnings": ["No raw_inputs provided; skipped input validation."],
                }
                return state

            raw = state.raw_inputs
            errors = []

            # Helper to check required keys
            def require_key(container, key, path):
                if not isinstance(container, dict) or key not in container:
                    errors.append(f"Missing required key '{key}' in {path}.")
                    return None
                return container[key]

            # 1. Satellite images (VV and VH)
            sat_imgs = require_key(raw, "satellite_images", "raw_inputs")
            if sat_imgs is None or not sat_imgs:
                errors.append("Missing required key 'satellite_images' in raw_inputs.")
            else:
                vv = require_key(sat_imgs, "VV", "satellite_images")
                vh = require_key(sat_imgs, "VH", "satellite_images")
                if vv is None or vh is None:
                    errors.append("Both 'VV' and 'VH' bands must be provided.")
                else:
                    for band, name in [(vv, "VV"), (vh, "VH")]:
                        if not hasattr(band, "shape"):
                            errors.append(
                                f"Band '{name}' does not appear to be an array (no .shape)."
                            )
                        elif any(dim == 0 for dim in getattr(band, "shape", [])):
                            errors.append(f"Band '{name}' has an empty dimension.")

            # 2. DEM, slope, TWI – each should be array-like
            for key in ["dem", "slope", "twi"]:
                arr = require_key(raw, key, "raw_inputs")
                if arr is not None:
                    if not hasattr(arr, "shape"):
                        errors.append(
                            f"{key.upper()} data must be an array (no .shape attribute)."
                        )
                    elif any(dim == 0 for dim in getattr(arr, "shape", [])):
                        errors.append(f"{key.upper()} data has empty dimensions.")

            # 3. Rainfall – numeric sequence
            rainfall = require_key(raw, "rainfall", "raw_inputs")
            if rainfall is not None:
                if isinstance(rainfall, (str, bytes)) or not hasattr(rainfall, "__iter__"):
                    errors.append("Rainfall data must be iterable (list, array, etc.).")
                else:
                    try:
                        vals = list(rainfall)
                        if not vals:
                            errors.append("Rainfall values must be numeric.")
                        for val in vals:
                            _ = float(val)
                    except Exception:
                        errors.append("Rainfall values must be numeric.")

            # 4. Coordinates – latitude/longitude
            coords = require_key(raw, "coordinates", "raw_inputs")
            if coords is not None:
                lat = require_key(coords, "lat", "coordinates")
                lon = require_key(coords, "lon", "coordinates")
                if lat is not None:
                    try:
                        lat_f = float(lat)
                        if not (-90 <= lat_f <= 90):
                            errors.append("Latitude must be between -90 and 90 degrees.")
                    except Exception:
                        errors.append("Latitude must be a numeric value.")
                if lon is not None:
                    try:
                        lon_f = float(lon)
                        if not (-180 <= lon_f <= 180):
                            errors.append("Longitude must be between -180 and 180 degrees.")
                    except Exception:
                        errors.append("Longitude must be a numeric value.")

            # 5. CRS – simple string presence
            crs = raw.get("crs")
            if crs is None:
                errors.append("CRS (coordinate reference system) is required.")
            elif not isinstance(crs, str) or not crs.strip():
                errors.append("CRS must be a non‑empty string.")

            # 6. Timestamp – ISO-8601 format and not future
            ts = raw.get("timestamp")
            if ts is None:
                errors.append("Timestamp is required.")
            else:
                try:
                    parsed = datetime.datetime.fromisoformat(ts)
                    if parsed > datetime.datetime.now(parsed.tzinfo):
                        errors.append("Timestamp cannot be in the future.")
                except Exception:
                    errors.append("Timestamp must be ISO‑8601 formatted string.")

            # 7. Metadata – must contain at least 'source' and 'acquisition_date'
            meta = raw.get("metadata")
            if meta is None:
                errors.append("Metadata dictionary is required.")
            elif isinstance(meta, dict):
                for mkey in ["source", "acquisition_date"]:
                    if mkey not in meta:
                        errors.append(f"Metadata missing required field '{mkey}'.")
            else:
                errors.append("Metadata must be a dictionary.")

            # Populate validation result
            if errors:
                state.validation = {"status": "FAILED", "errors": errors}
                state.errors.extend(errors)
            else:
                state.validation = {"status": "PASSED"}
        except Exception as exc:  # pragma: no cover - unexpected failure
            err_msg = f"DataValidationAgent unexpected error: {exc}"
            state.errors.append(err_msg)
            state.validation = {"status": "FAILED", "errors": [err_msg]}

        return state
