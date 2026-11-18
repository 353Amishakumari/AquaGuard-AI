"""Sentinel-1 SAR GRD Data Loader and Metadata Validator for AquaGuard AI."""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import rasterio
from pydantic import BaseModel, Field

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root

logger = setup_logger("data_ingestion.sentinel1_loader")


class Sentinel1Metadata(BaseModel):
    """Structured metadata record for a Sentinel-1 acquisition."""
    scene_id: str
    mission: str = "Sentinel-1"
    sensor_mode: str = "IW"  # Interferometric Wide Swath
    product_type: str = "GRD"  # Ground Range Detected
    polarizations: List[str] = Field(default_factory=lambda: ["VV", "VH"])
    acquisition_date: str
    pass_direction: str = "DESCENDING"
    orbit_number: Optional[int] = None
    spatial_resolution_meters: float = 30.0
    crs: str = "EPSG:4326"
    data_source: str = "Copernicus Data Space Ecosystem"
    units: str = "dB"  # or 'linear'
    file_paths: Dict[str, str] = Field(default_factory=dict)


class Sentinel1Loader:
    """Loads and validates Sentinel-1 SAR products and their geographic headers."""

    def __init__(self, satellite_dir: Optional[Path] = None):
        self.root = get_project_root()
        self.satellite_dir = (
            satellite_dir or self.root / "data" / "processed" / "satellite"
        )

    def validate_geotiff(self, filepath: Path) -> Dict[str, Any]:
        """Verify that a GeoTIFF exists, is readable, and contains valid spatial reference."""
        if not filepath.exists():
            raise FileNotFoundError(f"SAR GeoTIFF file does not exist: {filepath}")

        with rasterio.open(filepath) as src:
            meta = {
                "filepath": str(filepath),
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "crs": str(src.crs),
                "transform": src.transform,
                "bounds": [src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top],
                "dtype": str(src.dtypes[0]),
                "nodata": src.nodata,
            }
        return meta

    def discover_sar_scenes(self) -> Dict[str, Sentinel1Metadata]:
        """
        Scan processed satellite folder and build verified metadata catalogue for available scenes:
        - Dry Reference (2019-04-20)
        - Cyclone Fani (2019-05-04)
        - Monsoon Peak (2020-08-28)
        """
        catalog: Dict[str, Sentinel1Metadata] = {}

        scenes_definitions = [
            ("dry_reference_20190420", "2019-04-20", "Pre-event Dry Reference Baseline"),
            ("cyclone_fani_20190504", "2019-05-04", "Cyclone Fani Inundation Peak"),
            ("monsoon_peak_20200828", "2020-08-28", "Monsoon Heavy Waterlogging Event"),
        ]

        for scene_tag, acq_date, desc in scenes_definitions:
            vv_path = self.satellite_dir / f"sentinel1_{scene_tag}_vv_db.tif"
            vh_path = self.satellite_dir / f"sentinel1_{scene_tag}_vh_db.tif"
            mask_path = self.satellite_dir / f"sentinel1_{scene_tag}_inundation_mask.tif"

            if vv_path.exists() and vh_path.exists():
                meta_vv = self.validate_geotiff(vv_path)
                meta_obj = Sentinel1Metadata(
                    scene_id=scene_tag,
                    acquisition_date=acq_date,
                    polarizations=["VV", "VH"],
                    crs=meta_vv["crs"],
                    spatial_resolution_meters=30.0,
                    units="dB",
                    file_paths={
                        "VV": str(vv_path),
                        "VH": str(vh_path),
                        "inundation_mask": str(mask_path) if mask_path.exists() else None,
                    },
                )
                catalog[scene_tag] = meta_obj
                logger.info(f"Validated SAR Scene '{scene_tag}' ({acq_date}): CRS={meta_vv['crs']}, Shape=({meta_vv['height']}, {meta_vv['width']})")
            else:
                logger.warning(f"SAR files missing for scene: {scene_tag} at {self.satellite_dir}")

        return catalog

    def load_scene_rasters(
        self, scene_metadata: Sentinel1Metadata
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], rasterio.Affine, str]:
        """
        Load calibrated VV, VH arrays and optional reference inundation mask.
        Returns: (vv_db, vh_db, mask, transform, crs)
        """
        import numpy as np

        vv_file = scene_metadata.file_paths.get("VV")
        vh_file = scene_metadata.file_paths.get("VH")
        mask_file = scene_metadata.file_paths.get("inundation_mask")

        with rasterio.open(vv_file) as src_vv:
            vv_data = src_vv.read(1)
            transform = src_vv.transform
            crs = str(src_vv.crs)

        with rasterio.open(vh_file) as src_vh:
            vh_data = src_vh.read(1)

        mask_data = None
        if mask_file and Path(mask_file).exists():
            with rasterio.open(mask_file) as src_mask:
                mask_data = src_mask.read(1)

        return (
            vv_data.astype(np.float32),
            vh_data.astype(np.float32),
            mask_data.astype(np.uint8) if mask_data is not None else None,
            transform,
            crs,
        )
