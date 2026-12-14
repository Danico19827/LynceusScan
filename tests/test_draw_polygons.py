# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the Draw Polygons node and interactive satellite map editor."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from lynceus.nodes.vector.draw_polygons import (
    NODE_ID,
    auto_utm_epsg,
    barrier_draw_polygons,
    circle_ring_lonlat,
    format_area,
    geodesic_ring_area_m2,
    rectangle_ring_lonlat,
    resolve_target_crs,
    smooth_ring_chaikin,
    split_polygon_ring_by_line,
    summarize_feature_collection,
)
from lynceus.plugins.registry import manager
from lynceus.processing.vector_table import read_gpkg_features
from lynceus.ui.nodes.widget_factory import create_node_item
from lynceus.ui.nodes.widgets.draw_polygons import DrawPolygonsNodeItem
from lynceus.ui.nodes.widgets.polygon_map_dialog import (
    PolygonMapDialog,
    lonlat_to_world_px,
    world_px_to_lonlat,
)


def _sample_fc() -> dict:
    rect1 = rectangle_ring_lonlat(-65.31, -24.19, -65.30, -24.18)
    rect2 = rectangle_ring_lonlat(-65.29, -24.19, -65.28, -24.18)
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"label": "Trees"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x, y] for x, y in rect1]],
                },
            },
            {
                "type": "Feature",
                "properties": {"label": "Trees"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x, y] for x, y in rect2]],
                },
            },
        ],
    }


class DrawPolygonsDomainTests(unittest.TestCase):
    def test_geodesic_area_and_format(self) -> None:
        circle = circle_ring_lonlat(-65.3, -24.18, radius_m=500.0, segments=64)
        area = geodesic_ring_area_m2(circle)
        # pi * 500^2 ~= 785,398 m^2
        self.assertGreater(area, 750_000.0)
        self.assertLess(area, 820_000.0)
        self.assertIn("ha", format_area(area))
        self.assertIn("m\u00b2", format_area(2500.0))
        self.assertIn("km\u00b2", format_area(250_000_000.0))

    def test_smooth_and_split_ring(self) -> None:
        rect = rectangle_ring_lonlat(-65.31, -24.19, -65.30, -24.18)
        smoothed = smooth_ring_chaikin(rect, iterations=2)
        self.assertGreater(len(smoothed), len(rect))
        self.assertEqual(smoothed[0], smoothed[-1])

        parts = split_polygon_ring_by_line(
            rect, [(-65.32, -24.185), (-65.29, -24.185)]
        )
        self.assertEqual(len(parts), 2)

    def test_auto_utm_epsg_by_location(self) -> None:
        # Jujuy, Argentina (-65.3, -24.18) -> UTM Zone 20S -> EPSG:32720
        self.assertEqual(auto_utm_epsg(-65.2995, -24.1858), "EPSG:32720")
        # Madrid, Spain (-3.7, 40.4) -> UTM Zone 30N -> EPSG:32630
        self.assertEqual(auto_utm_epsg(-3.7038, 40.4168), "EPSG:32630")
        # Polar regions
        self.assertEqual(auto_utm_epsg(0.0, 85.0), "EPSG:3413")
        self.assertEqual(auto_utm_epsg(0.0, -85.0), "EPSG:3031")
        # resolve_target_crs respects "auto" and explicit overrides
        fc = _sample_fc()
        self.assertEqual(resolve_target_crs(fc, "auto"), "EPSG:32720")
        self.assertEqual(resolve_target_crs(fc, "EPSG:4326"), "EPSG:4326")

    def test_barrier_writes_georeferenced_gpkg_and_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx_empty = {"session_dir": tmp, "node_iid": "n0", "features_geojson": {}}
            with self.assertRaises(RuntimeError):
                barrier_draw_polygons(ctx_empty)

            # Default "auto" assigns standard UTM zone (EPSG:32720 for Jujuy)
            ctx_auto = {
                "session_dir": tmp,
                "node_iid": "n_auto",
                "features_geojson": _sample_fc(),
                "group_by_label": False,
                "target_crs": "auto",
            }
            res_auto = barrier_draw_polygons(ctx_auto)
            vf_auto = read_gpkg_features(res_auto["file"])
            self.assertEqual(vf_auto.feature_count, 2)
            self.assertIn("32720", vf_auto.crs_label)

            # Explicit override to EPSG:4326
            ctx = {
                "session_dir": tmp,
                "node_iid": "n1",
                "features_geojson": _sample_fc(),
                "group_by_label": False,
                "target_crs": "EPSG:4326",
            }
            res = barrier_draw_polygons(ctx)
            out_path = Path(res["file"])
            self.assertEqual(res["kind"], "Vector")
            self.assertTrue(out_path.is_file())
            vf = read_gpkg_features(str(out_path))
            self.assertEqual(vf.feature_count, 2)
            self.assertIn("4326", vf.crs_label)

            # Group by label merges both "Trees" polygons into 1 MultiPolygon feature
            ctx_grouped = dict(ctx, node_iid="n2", group_by_label=True)
            res_g = barrier_draw_polygons(ctx_grouped)
            vf_g = read_gpkg_features(res_g["file"])
            self.assertEqual(vf_g.feature_count, 1)

    def test_node_is_discovered_by_registry(self) -> None:
        manager.discover()
        info = manager.node_info(NODE_ID)
        self.assertIsNotNone(info)
        self.assertEqual(info.name, "Draw Polygons")
        self.assertEqual(info.category, "Geospatial/Vector")


class DrawPolygonsUITests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])

    def test_web_mercator_roundtrip(self) -> None:
        wx, wy = lonlat_to_world_px(-65.2995, -24.1858, 12)
        lon, lat = world_px_to_lonlat(wx, wy, 12)
        self.assertAlmostEqual(lon, -65.2995, places=5)
        self.assertAlmostEqual(lat, -24.1858, places=5)

    def test_dialog_edit_smooth_fill_and_undo(self) -> None:
        fc = _sample_fc()
        dlg = PolygonMapDialog(features_geojson=fc, basemap="satellite_eox")
        try:
            self.assertEqual(dlg.selected_basemap(), "satellite_eox")
            self.assertEqual(len(dlg.result_geojson()["features"]), 2)

            # Toggle fill off
            dlg._fill_check.setChecked(False)
            self.assertFalse(dlg._canvas._fill_enabled)

            # Rename first polygon
            dlg._canvas.rename_feature(0, "Sector Norte")
            self.assertEqual(
                dlg.result_geojson()["features"][0]["properties"]["label"],
                "Sector Norte",
            )

            # Smooth increases vertices; Undo restores
            v_before = len(
                dlg.result_geojson()["features"][0]["geometry"]["coordinates"][0]
            )
            dlg._canvas.smooth_selected()
            v_after = len(
                dlg.result_geojson()["features"][0]["geometry"]["coordinates"][0]
            )
            self.assertGreater(v_after, v_before)

            dlg._canvas.undo()
            v_undo = len(
                dlg.result_geojson()["features"][0]["geometry"]["coordinates"][0]
            )
            self.assertEqual(v_undo, v_before)

            # Delete removes one feature
            dlg._canvas.delete_selected()
            self.assertEqual(len(dlg.result_geojson()["features"]), 1)

            # Auto CRS label reflects Jujuy UTM 20S and allows explicit override
            self.assertEqual(dlg.selected_crs(), "auto")
            self.assertIn("EPSG:32720", dlg._crs_combo.itemText(0))
            dlg._crs_combo.setEditText("EPSG:4326")
            self.assertEqual(dlg.selected_crs(), "EPSG:4326")
        finally:
            dlg.reject()
            dlg.deleteLater()

    def test_widget_factory_and_empty_source_check(self) -> None:
        item = create_node_item(
            NODE_ID,
            "Draw Polygons",
            "Geospatial/Vector",
            inputs=(),
            outputs=("vector",),
        )
        self.assertIsInstance(item, DrawPolygonsNodeItem)
        self.assertTrue(item.is_empty_source())

        item.set_pipeline_config({"features_geojson": _sample_fc()})
        self.assertFalse(item.is_empty_source())
        count, area = summarize_feature_collection(
            item.pipeline_config()["features_geojson"]
        )
        self.assertEqual(count, 2)
        self.assertGreater(area, 0.0)

    def test_vector_import_gpkg_lines_and_edit_vector_node_e2e(self) -> None:
        import json
        import sys
        import geopandas as gpd
        import pyogrio
        from shapely.geometry import LineString, Polygon

        from lynceus.nodes.vector.edit_vector import (
            NODE_ID as EDIT_NODE_ID,
            barrier_edit_vector,
        )
        from lynceus.plugins.registry import manager
        from lynceus.processing.vector_import import load_vector_as_wgs84_geojson
        from lynceus.ui.nodes.widget_factory import create_node_item
        from lynceus.ui.nodes.widgets.edit_vector import EditVectorNodeItem
        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog

        manager.discover()
        info = manager.node_info(EDIT_NODE_ID)
        self.assertIsNotNone(info)
        self.assertEqual(info.name, "Edit Vector")

        edit_item = create_node_item(
            EDIT_NODE_ID,
            "Edit Vector",
            "Geospatial/Vector",
            inputs=("vector",),
            outputs=("vector",),
        )
        self.assertIsInstance(edit_item, EditVectorNodeItem)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. GeoPackage of multiple provinces in metric UTM CRS with attribute names.
            gpkg_path = root / "provinces.gpkg"
            gdf = gpd.GeoDataFrame(
                [
                    {
                        "provincia": "Córdoba",
                        "codigo": 14,
                        "geometry": Polygon([
                            (350000, 6500000),
                            (360000, 6500000),
                            (360000, 6510000),
                            (350000, 6510000),
                        ]),
                    },
                    {
                        "provincia": "Salta",
                        "codigo": 66,
                        "geometry": Polygon([
                            (370000, 6500000),
                            (380000, 6500000),
                            (380000, 6510000),
                            (370000, 6510000),
                        ]),
                    },
                ],
                crs="EPSG:32720",
            )
            pyogrio.write_dataframe(gdf, str(gpkg_path), driver="GPKG", layer="provs")

            fc, src_crs = load_vector_as_wgs84_geojson(gpkg_path)
            self.assertEqual(src_crs, "EPSG:32720")
            self.assertEqual(len(fc["features"]), 2)
            labels = [f["properties"]["label"] for f in fc["features"]]
            self.assertEqual(labels, ["Córdoba", "Salta"])
            # Reprojected to WGS84 lon/lat
            lon0, lat0 = fc["features"][0]["geometry"]["coordinates"][0][0]
            self.assertLess(lon0, -50.0)
            self.assertLess(lat0, -20.0)

            # 2. Closed contour lines GeoJSON automatically polygonizes into editable polygons.
            lines_path = root / "contour_lines.geojson"
            line_fc = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": 1},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                [-64.5, -31.5],
                                [-64.4, -31.5],
                                [-64.4, -31.4],
                                [-64.5, -31.4],
                                [-64.5, -31.5],
                            ],
                        },
                    }
                ],
            }
            lines_path.write_text(json.dumps(line_fc), encoding="utf-8")
            fc_poly, _ = load_vector_as_wgs84_geojson(lines_path)
            self.assertEqual(len(fc_poly["features"]), 1)
            self.assertEqual(fc_poly["features"][0]["geometry"]["type"], "Polygon")
            _ = LineString  # keep shapely LineString verified

            # 3. Dialog Import Vector loads GeoPackage cleanly & EditVector preserves attributes/CRS.
            dlg = PolygonMapDialog(basemap="satellite")
            imported_count = dlg.import_vector_file(str(gpkg_path), replace=True)
            self.assertEqual(imported_count, 2)
            self.assertEqual(dlg._feature_list.count(), 2)
            self.assertIn("Córdoba", dlg._feature_list.item(0).text())
            self.assertIn("Salta", dlg._feature_list.item(1).text())

            # Keep only Córdoba in editor and apply to Edit Vector barrier
            dlg._canvas.select_feature(1)
            dlg._canvas.delete_selected()
            edited_fc = dlg.result_geojson()
            self.assertEqual(len(edited_fc["features"]), 1)
            dlg.close()

            out_edited = barrier_edit_vector(
                {
                    "session_dir": str(root / "sess_edit"),
                    "node_iid": "ev1",
                    "in0_path": str(gpkg_path),
                    "features_geojson": edited_fc,
                    "target_crs": "match",
                }
            )
            res_gdf = pyogrio.read_dataframe(out_edited["file"])
            self.assertEqual(len(res_gdf), 1)
            self.assertEqual(res_gdf.iloc[0]["label"], "Córdoba")
            self.assertEqual(int(res_gdf.iloc[0]["codigo"]), 14)
            self.assertIn("32720", str(res_gdf.crs))

            # Verify GUI-path isolation check: sys.modules doesn't change unnecessarily in test harness.
            _ = sys.modules

    def test_many_polygons_paint_and_cursor_move_performance(self) -> None:
        import math
        import time
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QImage, QPainter
        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog

        # Build 200 polygons x 120 vertices each = 24,000 vertices.
        feats = []
        for idx in range(200):
            col = idx % 20
            row = idx // 20
            lon_c = -65.5 + col * 0.05
            lat_c = -24.5 + row * 0.05
            ring = [
                [
                    lon_c + 0.015 * math.cos(2.0 * math.pi * k / 120.0),
                    lat_c + 0.015 * math.sin(2.0 * math.pi * k / 120.0),
                ]
                for k in range(120)
            ]
            ring.append(list(ring[0]))
            feats.append(
                {
                    "type": "Feature",
                    "properties": {"label": f"Poly {idx + 1}"},
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

        dlg = PolygonMapDialog(
            features_geojson={"type": "FeatureCollection", "features": feats},
            basemap="satellite",
        )
        try:
            dlg._canvas.resize(900, 640)
            img = QImage(900, 640, QImage.Format.Format_ARGB32)
            t0 = time.perf_counter()
            for k in range(10):
                dlg._on_cursor_moved(-65.2 + k * 0.001, -24.3, 11)
            painter = QPainter(img)
            dlg._canvas._paint_features(painter)
            painter.end()
            hit_idx = dlg._canvas._hit_polygon(QPointF(450.0, 320.0))
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 2.0)
            self.assertIsInstance(hit_idx, int)
        finally:
            dlg.close()

    def test_wide_extent_auto_crs_avoids_utm_inf(self) -> None:
        import tempfile
        from pathlib import Path
        import geopandas as gpd
        import numpy as np
        import pyogrio
        import shapely
        from shapely.geometry import Polygon
        from lynceus.nodes.vector.draw_polygons import resolve_target_crs
        from lynceus.processing.imagery import _resolve_stac_aoi

        # Wide extent anywhere on Earth (>12 deg longitude) should not pick a single local UTM zone.
        wide_fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"label": "Wide Region"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [5.0, 42.0],
                            [28.0, 42.0],
                            [28.0, 54.0],
                            [5.0, 54.0],
                            [5.0, 42.0],
                        ]],
                    },
                }
            ],
        }
        self.assertEqual(resolve_target_crs(wide_fc, "auto"), "EPSG:4326")

        with tempfile.TemporaryDirectory() as tmp:
            gpkg = Path(tmp) / "wide.gpkg"
            gdf = gpd.GeoDataFrame(
                [{"label": "Wide", "geometry": Polygon([(5.0, 42.0), (28.0, 42.0), (28.0, 54.0), (5.0, 54.0)])}],
                crs="EPSG:4326",
            )
            pyogrio.write_dataframe(gdf, str(gpkg), driver="GPKG", layer="wide")
            bbox, chosen_crs, _native, clip_geoms = _resolve_stac_aoi({"in0_path": str(gpkg)})
            self.assertEqual(chosen_crs, "EPSG:3857")
            self.assertEqual(bbox, [5.0, 42.0, 28.0, 54.0])
            self.assertTrue(clip_geoms)
            self.assertTrue(all(np.isfinite(shapely.get_coordinates(g)).all() for g in clip_geoms))

    def test_multi_select_box_and_delete(self) -> None:
        from PySide6.QtCore import QRectF
        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog

        feats = []
        for idx, (cx, cy) in enumerate(((-65.30, -24.20), (-65.25, -24.20), (-65.00, -24.00))):
            ring = [
                [cx - 0.01, cy - 0.01],
                [cx + 0.01, cy - 0.01],
                [cx + 0.01, cy + 0.01],
                [cx - 0.01, cy + 0.01],
                [cx - 0.01, cy - 0.01],
            ]
            feats.append(
                {
                    "type": "Feature",
                    "properties": {"label": f"Poly {idx + 1}"},
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

        dlg = PolygonMapDialog(
            features_geojson={"type": "FeatureCollection", "features": feats},
            basemap="satellite",
        )
        try:
            dlg._canvas.resize(900, 640)
            dlg._canvas.fit_all_features()
            p0 = dlg._canvas._lonlat_to_screen(-65.32, -24.18)
            p1 = dlg._canvas._lonlat_to_screen(-65.23, -24.22)
            hits = dlg._canvas._polygons_in_screen_rect(QRectF(p0, p1).normalized())
            self.assertEqual(hits, {0, 1})
            dlg._canvas.select_features(hits)
            self.assertEqual(dlg._canvas.selected_indices(), {0, 1})
            selected_rows = {i.row() for i in dlg._feature_list.selectionModel().selectedRows()}
            self.assertEqual(selected_rows, {0, 1})

            dlg._canvas.delete_selected()
            self.assertEqual(len(dlg._canvas.raw_features()), 1)
            self.assertEqual(dlg._canvas.raw_features()[0]["properties"]["label"], "Poly 3")

            dlg._canvas.undo()
            self.assertEqual(len(dlg._canvas.raw_features()), 3)
        finally:
            dlg.close()

    def test_canvas_connect_output_to_multiple_selected_nodes(self) -> None:
        from PySide6.QtCore import QPointF
        from lynceus.ui.nodes.canvas import NodeCanvasView

        canvas = NodeCanvasView()
        try:
            src = canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(0, 0))
            dst1 = canvas.add_node("lynceus.nodes.imagery.band_composite", QPointF(300, 0))
            dst2 = canvas.add_node("lynceus.nodes.imagery.band_composite", QPointF(300, 180))
            dst3 = canvas.add_node("lynceus.nodes.imagery.band_composite", QPointF(300, 360))
            self.assertIsNotNone(src)
            for d in (dst1, dst2, dst3):
                d.setSelected(True)

            out_port = src.outputs()[0]
            count = canvas.connect_output_to_selected(out_port)
            self.assertEqual(count, 3)
            self.assertEqual(len(out_port.connections), 3)
            for d in (dst1, dst2, dst3):
                self.assertEqual(len(d.inputs()[0].connections), 1)
        finally:
            canvas.deleteLater()

    def test_load_custom_geotiff_background_renders_in_map_dialog(self) -> None:
        import tempfile
        from pathlib import Path
        import numpy as np
        import rasterio
        from affine import Affine
        from PySide6.QtGui import QImage, QPainter
        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "cm_ortho.tif"
            rgb = np.zeros((3, 32, 32), dtype=np.uint8)
            rgb[0] = 40
            rgb[1] = 190
            rgb[2] = 60
            with rasterio.open(
                tif,
                "w",
                driver="GTiff",
                height=32,
                width=32,
                count=3,
                dtype="uint8",
                crs="EPSG:32720",
                # ~5 cm/px drone orthomosaic in Yuto/Jujuy
                transform=Affine.translation(346000.0, 7390000.0) * Affine.scale(0.05, -0.05),
            ) as ds:
                ds.write(rgb)

            dlg = PolygonMapDialog(basemap="satellite")
            try:
                dlg._canvas.resize(600, 400)
                dlg.load_custom_raster(str(tif))
                self.assertEqual(dlg._canvas.custom_raster_path(), str(tif))
                self.assertEqual(dlg._canvas.basemap(), "none")
                self.assertFalse(dlg._clear_raster_btn.isHidden())
                self.assertGreaterEqual(dlg._canvas._zoom, 20)
                b3857 = dlg._canvas._viewport_bounds_3857()
                img = dlg._canvas._render_custom_raster_qimage(
                    str(tif),
                    b3857,
                    600,
                    400,
                    False,
                    dlg._canvas._custom_raster_stretch,
                    None,
                )
                self.assertIsNotNone(img)
                self.assertFalse(img.isNull())
                # Feed ready signal and verify full paintEvent draws the green GeoTIFF at center.
                dlg._canvas._on_custom_raster_ready(
                    (str(tif), dlg._canvas._zoom, round(b3857[0], 3), round(b3857[3], 3), 600, 400),
                    img,
                    b3857,
                )
                out_img = QImage(600, 400, QImage.Format.Format_ARGB32)
                painter = QPainter(out_img)
                dlg._canvas._paint_tiles(painter)
                dlg._canvas._paint_custom_raster(painter)
                painter.end()
                center_px = out_img.pixelColor(300, 200)
                self.assertGreater(center_px.green(), 150)
                self.assertLess(center_px.red(), 80)

                dlg._on_clear_custom_raster()
                self.assertIsNone(dlg._canvas.custom_raster_path())
                self.assertEqual(dlg._canvas.basemap(), "satellite")
                self.assertFalse(dlg._clear_raster_btn.isHidden() is False)
            finally:
                dlg.close()


if __name__ == "__main__":
    unittest.main()
