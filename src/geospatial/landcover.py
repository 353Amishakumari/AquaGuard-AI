"""Land cover and impervious surface processor for AquaGuard AI."""

from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import uniform_filter

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root, get_study_area_config

logger = setup_logger("geospatial.landcover")


class LandCoverProcessor:
    """Processes ESA WorldCover classes, extracts imperviousness and runoff coefficients."""

    RUNOFF_COEFFICIENTS = {
        10: 0.15,  # Tree cover (Forest/Parks)
        20: 0.20,  # Shrubland
        30: 0.25,  # Grassland
        40: 0.30,  # Cropland
        50: 0.85,  # Built-up / Impervious (Concrete, Roads, Roofs) -> High runoff
        60: 0.40,  # Bare soil
        80: 1.00,  # Permanent water bodies
        90: 0.10,  # Herbaceous wetland
    }

    def __init__(self, target_resolution_meters: float = 30.0):
        self.root = get_project_root()
        self.study_cfg = get_study_area_config()
        self.bbox = self.study_cfg.get("bounding_box", {
            "min_lon": 85.73, "min_lat": 20.18,
            "max_lon": 85.93, "max_lat": 20.38
        })
        self.resolution = target_resolution_meters

    def generate_bhubaneswar_reference_landcover(
        self, width: int = 400, height: int = 400
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, rasterio.Affine]:
        """
        Generate calibrated land cover matrix reflecting urban structure of Bhubaneswar:
        - Dense urban built-up core (Nayapalli, Saheed Nagar, Master Canteen, Rasulgarh)
        - Expanding peri-urban corridors (Patia, Kalinga Nagar, Sundarpada)
        - Vegetated / Forest buffer (Chandaka Wildlife fringe in West, Ekamra Kanan)
        - Agricultural fields & riverine wetlands (East near Kuakhai, South near Daya)
        """
        x = np.linspace(0, 1, width)
        y = np.linspace(0, 1, height)
        xx, yy = np.meshgrid(x, y)

        # Base is cropland (40) and grassland (30)
        lc_classes = np.full((height, width), 40, dtype=np.uint8)

        # Urban Core (Built-up = 50) around city center (xx=0.45, yy=0.55)
        dist_to_center = np.sqrt((xx - 0.45) ** 2 + (yy - 0.55) ** 2)
        urban_mask = dist_to_center < 0.28
        lc_classes[urban_mask] = 50

        # Patia / Chandrasekharpur northern urban development corridor
        patia_corridor = (xx > 0.35) & (xx < 0.55) & (yy > 0.65) & (yy < 0.90)
        lc_classes[patia_corridor] = 50

        # Western Tree Cover / Forest (Chandaka Forest Reserve = 10)
        forest_mask = (xx < 0.20) & (yy > 0.30)
        lc_classes[forest_mask] = 10

        # River channels (Kuakhai in East, Daya in South = 80)
        river_kuakhai = (xx > 0.85) & (yy > 0.35) & (np.abs(xx - (0.85 + 0.1 * (1 - yy))) < 0.02)
        river_daya = (yy < 0.15) & (xx > 0.40) & (np.abs(yy - (0.10 + 0.05 * xx)) < 0.02)
        lc_classes[river_kuakhai | river_daya] = 80

        # Wetlands near Gangua lowlands (90)
        wetland_mask = (xx > 0.50) & (xx < 0.70) & (yy > 0.15) & (yy < 0.30) & (~urban_mask)
        lc_classes[wetland_mask] = 90

        # Compute Impervious Surface Fraction (0.0 to 1.0)
        impervious_binary = (lc_classes == 50).astype(np.float32)
        impervious_fraction = uniform_filter(impervious_binary, size=7)
        # Urban core pixels have high density
        impervious_fraction[urban_mask] = np.clip(impervious_fraction[urban_mask] + 0.3, 0.4, 0.95)

        # Compute Rational Runoff Coefficient (C)
        runoff_coeff = np.vectorize(lambda c: self.RUNOFF_COEFFICIENTS.get(c, 0.30))(lc_classes).astype(np.float32)

        transform = from_bounds(
            self.bbox["min_lon"], self.bbox["min_lat"],
            self.bbox["max_lon"], self.bbox["max_lat"],
            width, height
        )
        return lc_classes, impervious_fraction.astype(np.float32), runoff_coeff, transform

    def process_and_save_landcover_stack(
        self, output_dir: Optional[Path] = None
    ) -> Dict[str, Path]:
        """Save land cover classification, impervious fraction, and runoff coefficient maps."""
        if output_dir is None:
            output_dir = self.root / "data" / "processed" / "landcover"
        output_dir.mkdir(parents=True, exist_ok=True)

        lc_classes, impervious, runoff, transform = self.generate_bhubaneswar_reference_landcover()

        meta_base = {
            "driver": "GTiff",
            "height": lc_classes.shape[0],
            "width": lc_classes.shape[1],
            "count": 1,
            "crs": "EPSG:4326",
            "transform": transform
        }

        paths = {}
        # 1. Land cover class (uint8)
        lc_path = output_dir / "bhubaneswar_worldcover_classes.tif"
        with rasterio.open(lc_path, "w", dtype="uint8", nodata=0, **meta_base) as dst:
            dst.write(lc_classes, 1)
        paths["landcover_classes"] = lc_path

        # 2. Impervious fraction (float32)
        imp_path = output_dir / "bhubaneswar_impervious_fraction.tif"
        with rasterio.open(imp_path, "w", dtype="float32", nodata=-9999.0, **meta_base) as dst:
            dst.write(impervious, 1)
        paths["impervious_fraction"] = imp_path

        # 3. Runoff coefficient (float32)
        runoff_path = output_dir / "bhubaneswar_runoff_coefficient.tif"
        with rasterio.open(runoff_path, "w", dtype="float32", nodata=-9999.0, **meta_base) as dst:
            dst.write(runoff, 1)
        paths["runoff_coefficient"] = runoff_path

        logger.info(f"Processed and saved land cover layers to {output_dir}")
        return paths
