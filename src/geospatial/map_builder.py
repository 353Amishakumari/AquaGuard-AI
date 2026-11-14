"""Interactive Geographic Map Generator for AquaGuard AI using Folium."""

from pathlib import Path
from typing import Optional
import folium
from folium import plugins
import geopandas as gpd

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root
from src.geospatial.boundary import BhubaneswarBoundaryManager

logger = setup_logger("geospatial.map_builder")


class BhubaneswarMapBuilder:
    """Builds interactive multi-layer Folium maps for Bhubaneswar study area."""

    def __init__(self):
        self.root = get_project_root()
        self.boundary_mgr = BhubaneswarBoundaryManager()
        self.center_lat = 20.2961
        self.center_lon = 85.8245
        self.maps_dir = self.root / "artifacts" / "maps"
        self.maps_dir.mkdir(parents=True, exist_ok=True)

    def generate_study_area_map(self, output_filename: str = "bhubaneswar_study_area.html") -> Path:
        """
        Build and save the comprehensive interactive study area map:
        - BMC Administrative Boundary
        - 4 Spatial Cross-Validation Blocks
        - Principal Drainage Channels (Kuakhai, Daya, Gangua Nallah)
        - Historical Flood/Waterlogging Hotspots with Popups & Metadata
        """
        # Create Folium base map with CartoDB Positron tiles for clean cartography
        m = folium.Map(
            location=[self.center_lat, self.center_lon],
            zoom_start=12,
            tiles="CartoDB positron",
            control_scale=True,
            prefer_canvas=True
        )

        # Add OpenStreetMap & Satellite ESRI as alternative tile layers
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Satellite Imagery",
            overlay=False
        ).add_to(m)

        folium.TileLayer(
            tiles="OpenStreetMap",
            name="Standard OpenStreetMap",
            overlay=False
        ).add_to(m)

        # 1. Add BMC Municipal Boundary Layer
        bmc_poly = self.boundary_mgr.generate_bmc_boundary_polygon()
        bmc_geojson = gpd.GeoDataFrame(
            [{"name": "Bhubaneswar Municipal Corporation (BMC)", "area_sqkm": 161.0, "geometry": bmc_poly}],
            crs="EPSG:4326"
        )
        folium.GeoJson(
            bmc_geojson,
            name="BMC Administrative Boundary",
            style_function=lambda x: {
                "fillColor": "#3182bd",
                "color": "#08519c",
                "weight": 2.5,
                "fillOpacity": 0.08,
                "dashArray": "5, 5"
            },
            tooltip="Bhubaneswar Municipal Corporation (~161 km²)"
        ).add_to(m)

        # 2. Add Spatial Validation Blocks (for Leakage Prevention)
        blocks_gdf = self.boundary_mgr.generate_spatial_blocks()
        block_colors = {
            "NW_BLOCK": "#7fc97f",
            "NE_BLOCK": "#beaed4",
            "SW_BLOCK": "#fdc086",
            "SE_BLOCK": "#ffff99"
        }

        fg_blocks = folium.FeatureGroup(name="Spatial Validation Blocks (Holdout CV)", show=True)
        for _, row in blocks_gdf.iterrows():
            block_id = row["block_id"]
            color = block_colors.get(block_id, "#386cb0")
            folium.GeoJson(
                row["geometry"],
                style_function=lambda x, c=color: {
                    "fillColor": c,
                    "color": "#636363",
                    "weight": 1.5,
                    "fillOpacity": 0.15
                },
                tooltip=f"Validation Block: {row['name']} ({block_id})"
            ).add_to(fg_blocks)
        fg_blocks.add_to(m)

        # 3. Add Major Drainage Network
        drainage_gdf = self.boundary_mgr.generate_drainage_network()
        fg_drainage = folium.FeatureGroup(name="Hydrological Drainage & Rivers", show=True)

        for _, row in drainage_gdf.iterrows():
            name = row["name"]
            d_type = row["type"]
            direction = row["flow_direction"]

            color = "#08519c" if d_type == "River" else "#006d2c" if "Primary" in d_type else "#02818a"
            weight = 4.5 if d_type == "River" else 3.5 if "Primary" in d_type else 2.5

            folium.GeoJson(
                row["geometry"],
                style_function=lambda x, c=color, w=weight: {
                    "color": c,
                    "weight": w,
                    "opacity": 0.85
                },
                tooltip=f"{name} ({d_type}) - Flow: {direction}"
            ).add_to(fg_drainage)
        fg_drainage.add_to(m)

        # 4. Add Historical Vulnerable Hotspots
        hotspots_gdf = self.boundary_mgr.generate_historical_vulnerable_hotspots()
        fg_hotspots = folium.FeatureGroup(name="Historical Waterlogging Hotspots", show=True)

        for _, row in hotspots_gdf.iterrows():
            pt = row["geometry"]
            popup_html = f"""
            <div style="font-family: Arial, sans-serif; min-width: 220px; font-size: 13px;">
                <h4 style="margin: 0 0 5px 0; color: #b30000;">⚠️ {row['spot_name']}</h4>
                <p style="margin: 2px 0;"><b>Ward No:</b> {row['ward_no']}</p>
                <p style="margin: 2px 0;"><b>Elevation:</b> {row['elevation_m']} m</p>
                <p style="margin: 2px 0;"><b>Historical Peak Depth:</b> ~{row['historical_peak_depth_m']} m</p>
                <p style="margin: 2px 0;"><b>Cause:</b> {row['chronic_cause']}</p>
                <hr style="margin: 6px 0; border: 0; border-top: 1px solid #ccc;">
                <span style="font-size: 10px; color: #555; background: #fee8c8; padding: 2px 4px; border-radius: 3px;">
                    📌 Note: Historical Observation (Not Live Alert)
                </span>
            </div>
            """
            folium.CircleMarker(
                location=[pt.y, pt.x],
                radius=7,
                color="#990000",
                fill=True,
                fill_color="#e31a1c",
                fill_opacity=0.9,
                weight=2,
                popup=folium.Popup(popup_html, max_width=320),
                tooltip=f"Historical Hotspot: {row['spot_name']} (Ward {row['ward_no']})"
            ).add_to(fg_hotspots)
        fg_hotspots.add_to(m)

        # Add Layer Control & MiniMap plugin
        folium.LayerControl(collapsed=False).add_to(m)
        plugins.MiniMap(toggle_display=True, position="bottomright").add_to(m)

        # Add Title and Scientific Header Banner
        title_html = """
        <div style="position: fixed; top: 10px; left: 60px; z-index: 1000; background-color: rgba(255, 255, 255, 0.92);
                    padding: 8px 16px; border-radius: 6px; box-shadow: 0 2px 6px rgba(0,0,0,0.25); font-family: Arial, sans-serif;">
            <h4 style="margin: 0; color: #08519c;">🌧️ AquaGuard AI – Bhubaneswar Study Area</h4>
            <span style="font-size: 11px; color: #444;">Study Area: BMC (161 km²) | EPSG:32645 UTM 45N | Drainage & Validation Blocks</span>
        </div>
        """
        m.get_root().html.add_child(folium.Element(title_html))

        out_path = self.maps_dir / output_filename
        m.save(str(out_path))
        logger.info(f"Generated interactive study area map at {out_path}")
        return out_path
