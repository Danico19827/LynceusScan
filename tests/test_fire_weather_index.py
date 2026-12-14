# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Unit and E2E interoperability tests for Fire Weather Index (FWI) node."""

from __future__ import annotations

import csv
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pyogrio
import rasterio
from affine import Affine
from shapely.geometry import Polygon


def _mock_fetcher(lat: float, lon: float, *, start_date: str, end_date: str) -> list[dict]:
    sd = dt.date.fromisoformat(start_date)
    ed = dt.date.fromisoformat(end_date)
    rows = []
    cur = sd
    idx = 0
    while cur <= ed:
        rows.append(
            {
                "date": cur.isoformat(),
                "temp_c": 31.0 + (idx % 3),
                "rh_pct": 22.0,
                "wind_kmh": 24.0,
                "rain_mm": 0.0 if idx % 10 != 0 else 1.0,
            }
        )
        cur += dt.timedelta(days=1)
        idx += 1
    return rows


class FireWeatherIndexTests(unittest.TestCase):
    def test_discovery_and_polymorphic_port_compatibility(self) -> None:
        from lynceus.nodes.ports import PortType, can_connect
        from lynceus.plugins.registry import manager

        ids = {info.node_id for info in manager.list_nodes()}
        self.assertIn("lynceus.nodes.raster.ops.fire_weather_index", ids)
        for src_port in (
            PortType.POINT_CLOUD.value,
            PortType.VECTOR.value,
            PortType.RASTER.value,
            PortType.TABLE.value,
            PortType.IMAGERY.value,
        ):
            self.assertTrue(can_connect(src_port, PortType.DATA.value), src_port)

    def test_van_wagner_cffwis_progression_and_hemisphere(self) -> None:
        from lynceus.nodes.raster.ops.fire_weather_index import (
            compute_fwi_series,
            fwi_danger_class,
        )

        rows = [
            {"date": "2024-10-01", "temp_c": 28.0, "rh_pct": 30.0, "wind_kmh": 20.0, "rain_mm": 0.0},
            {"date": "2024-10-02", "temp_c": 32.0, "rh_pct": 20.0, "wind_kmh": 25.0, "rain_mm": 0.0},
            {"date": "2024-10-03", "temp_c": 34.0, "rh_pct": 18.0, "wind_kmh": 30.0, "rain_mm": 0.0},
        ]
        south = compute_fwi_series(rows, lat=-30.85)
        north = compute_fwi_series(rows, lat=45.0)
        self.assertEqual(len(south), 3)
        self.assertGreater(south[-1]["fwi"], south[0]["fwi"])
        self.assertGreater(south[-1]["ffmc"], 90.0)
        # Southern Hemisphere October (spring) dries DMC/DC faster than Northern October (autumn).
        self.assertGreater(south[-1]["dmc"], north[-1]["dmc"])
        self.assertEqual(fwi_danger_class(3.0), "Very Low")
        self.assertEqual(fwi_danger_class(55.0), "Extreme")

    def test_interoperates_with_lidar_vector_raster_and_table(self) -> None:
        from lynceus.nodes.raster.ops.fire_weather_index import (
            NODE_ID,
            barrier_fire_weather_index,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. LiDAR LAS input (only point cloud, no vector!)
            las_path = root / "cloud.las"
            hdr = laspy.LasHeader(point_format=3, version="1.2")
            hdr.scales = np.array([0.01, 0.01, 0.01])
            hdr.offsets = np.array([350000.0, 6580000.0, 500.0])
            from pyproj import CRS

            hdr.add_crs(CRS.from_epsg(32720))
            las = laspy.LasData(hdr)
            las.x = np.array([350000.0, 351000.0, 351000.0, 350000.0])
            las.y = np.array([6580000.0, 6580000.0, 6581000.0, 6581000.0])
            las.z = np.array([500.0, 510.0, 505.0, 502.0])
            las.write(str(las_path))

            sess_lidar = root / "s_lidar"
            out_lidar = barrier_fire_weather_index(
                {
                    "session_dir": str(sess_lidar),
                    "instance_id": "fwi_lidar",
                    "in0_path": str(las_path),
                    "in0_type": "point_cloud",
                    "target_date": "2024-10-03",
                    "spinup_days": 15,
                    "_weather_fetcher": _mock_fetcher,
                }
            )
            self.assertEqual(out_lidar["node"], NODE_ID)
            self.assertTrue(Path(out_lidar["table"]).is_file())
            self.assertTrue(Path(out_lidar["raster"]).is_file())
            self.assertTrue(Path(out_lidar["vector"]).is_file())
            self.assertTrue(Path(out_lidar["raster"]).with_suffix(".qml").is_file())

            # 2. Vector GPKG input
            vec_path = root / "aoi.gpkg"
            gdf = gpd.GeoDataFrame(
                [{"label": "AOI", "geometry": Polygon([(-64.6, -30.9), (-64.4, -30.9), (-64.4, -30.8), (-64.6, -30.8)])}],
                crs="EPSG:4326",
            )
            pyogrio.write_dataframe(gdf, str(vec_path), driver="GPKG", layer="aoi")
            out_vec = barrier_fire_weather_index(
                {
                    "session_dir": str(root / "s_vec"),
                    "instance_id": "fwi_vec",
                    "in0_path": str(vec_path),
                    "in0_type": "vector",
                    "target_date": "2024-10-03",
                    "spinup_days": 10,
                    "summary_stat": "peak",
                    "_weather_fetcher": _mock_fetcher,
                }
            )
            res_gdf = pyogrio.read_dataframe(out_vec["vector"])
            self.assertEqual(res_gdf.iloc[0]["source_kind"], "vector")
            self.assertGreater(float(res_gdf.iloc[0]["fwi"]), 10.0)

            # 3. Raster GeoTIFF input
            ras_path = root / "dem.tif"
            with rasterio.open(
                ras_path,
                "w",
                driver="GTiff",
                height=16,
                width=16,
                count=1,
                dtype="float32",
                crs="EPSG:32720",
                transform=Affine.translation(350000.0, 6581000.0) * Affine.scale(50.0, -50.0),
            ) as ds:
                ds.write(np.ones((1, 16, 16), dtype=np.float32) * 800.0)
            out_ras = barrier_fire_weather_index(
                {
                    "session_dir": str(root / "s_ras"),
                    "instance_id": "fwi_ras",
                    "in0_path": str(ras_path),
                    "in0_type": "raster",
                    "target_date": "2024-10-03",
                    "spinup_days": 10,
                    "_weather_fetcher": _mock_fetcher,
                }
            )
            with rasterio.open(out_ras["raster"]) as ds:
                arr = ds.read(1)
                self.assertTrue(np.isfinite(arr).any())

            # 4. Table CSV input (hourly Open-Meteo style + location_info.json)
            tbl_dir = root / "weather_src"
            tbl_dir.mkdir()
            tbl_path = tbl_dir / "weather_data.csv"
            (tbl_dir / "location_info.json").write_text(
                json.dumps({"latitude": -30.85, "longitude": -64.51}),
                encoding="utf-8",
            )
            with tbl_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "temperature_2m", "relative_humidity_2m", "windspeed_10m", "precipitation"])
                for d in ("2024-10-01", "2024-10-02", "2024-10-03"):
                    w.writerow([f"{d}T06:00", 16.0, 65.0, 8.0, 0.0])
                    w.writerow([f"{d}T12:00", 33.0, 18.0, 28.0, 0.0])
                    w.writerow([f"{d}T18:00", 27.0, 32.0, 15.0, 0.0])
            out_tbl = barrier_fire_weather_index(
                {
                    "session_dir": str(root / "s_tbl"),
                    "instance_id": "fwi_tbl",
                    "in0_path": str(tbl_path),
                    "in0_type": "table",
                }
            )
            with Path(out_tbl["table"]).open(encoding="utf-8") as fh:
                parsed = list(csv.DictReader(fh))
            self.assertEqual(len(parsed), 3)
            self.assertEqual(float(parsed[-1]["temp_c"]), 33.0)

    def test_requires_network_badge_in_registry_library_and_canvas(self) -> None:
        from PySide6.QtWidgets import QApplication
        from lynceus.plugins.registry import manager
        from lynceus.ui.node_library import _node_item, node_matches
        from lynceus.ui.nodes.node_item import NodeItem

        app = QApplication.instance() or QApplication([])
        _ = app

        expected_online = {
            "lynceus.nodes.imagery.fetch_satellite",
            "lynceus.nodes.imagery.fetch_basemap_ortho",
            "lynceus.nodes.imagery.time_series",
            "lynceus.nodes.raster.ops.fetch_ogc_wcs",
            "lynceus.nodes.raster.ops.fire_weather_index",
            "lynceus.nodes.vector.fetch_ogc_features",
            "lynceus.nodes.vector.fetch_osm",
            "openmeteo.query",
        }
        for nid in expected_online:
            info = manager.node_info(nid)
            self.assertIsNotNone(info, nid)
            self.assertTrue(info.requires_network, nid)

        offline_info = manager.node_info("lynceus.nodes.lidar.terrain.generate_dtm")
        self.assertIsNotNone(offline_info)
        self.assertFalse(offline_info.requires_network)

        online_item = _node_item("Fetch Satellite Imagery", "lynceus.nodes.imagery.fetch_satellite", "Fetch Satellite Imagery")
        offline_item = _node_item("Generate DTM", "lynceus.nodes.lidar.terrain.generate_dtm", "Generate DTM")
        self.assertFalse(online_item.icon(0).isNull())
        self.assertTrue(offline_item.icon(0).isNull())
        self.assertTrue(node_matches("online", "X", "X", "x", requires_network=True))
        self.assertFalse(node_matches("online", "X", "X", "x", requires_network=False))

        canvas_online = NodeItem("lynceus.nodes.imagery.fetch_satellite", "Fetch Satellite Imagery", "Geospatial/Imagery", [], [])
        canvas_offline = NodeItem("lynceus.nodes.lidar.terrain.generate_dtm", "Generate DTM", "Geospatial/LiDAR", [], [])
        self.assertIn("ONLINE", [b[0] for b in canvas_online._header_badges()])
        self.assertNotIn("ONLINE", [b[0] for b in canvas_offline._header_badges()])

    def test_wide_aoi_auto_spatial_grid_produces_gradient(self) -> None:
        from lynceus.nodes.raster.ops.fire_weather_index import barrier_fire_weather_index

        def _lat_gradient_fetcher(lat: float, lon: float, *, start_date: str, end_date: str) -> list[dict]:
            sd = dt.date.fromisoformat(start_date)
            ed = dt.date.fromisoformat(end_date)
            # Warmer/drier in the north (-25), cooler/wetter in the south (-50)
            t_base = 36.0 if lat > -35.0 else 16.0
            rh_base = 18.0 if lat > -35.0 else 78.0
            rows = []
            cur = sd
            while cur <= ed:
                rows.append(
                    {
                        "date": cur.isoformat(),
                        "temp_c": t_base,
                        "rh_pct": rh_base,
                        "wind_kmh": 22.0,
                        "rain_mm": 0.0 if lat > -35.0 else 4.0,
                    }
                )
                cur += dt.timedelta(days=1)
            return rows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vec_path = root / "country.gpkg"
            gdf = gpd.GeoDataFrame(
                [{"label": "Wide", "geometry": Polygon([(-70.0, -50.0), (-58.0, -50.0), (-58.0, -24.0), (-70.0, -24.0)])}],
                crs="EPSG:4326",
            )
            pyogrio.write_dataframe(gdf, str(vec_path), driver="GPKG", layer="country")
            out = barrier_fire_weather_index(
                {
                    "session_dir": str(root / "s_wide"),
                    "instance_id": "fwi_wide",
                    "in0_path": str(vec_path),
                    "in0_type": "vector",
                    "target_date": "2024-10-03",
                    "spinup_days": 10,
                    "_weather_fetcher": _lat_gradient_fetcher,
                }
            )
            with rasterio.open(out["raster"]) as ds:
                arr = ds.read(1)
                valid = arr[arr != ds.nodata]
                self.assertGreater(valid.size, 10)
                self.assertGreater(float(valid.max() - valid.min()), 10.0)


if __name__ == "__main__":
    unittest.main()
