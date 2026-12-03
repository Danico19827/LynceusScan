# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for optional AI secret storage/tool-loop and new core nodes."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lynceus.ai.providers import ProviderResponse, ToolCall, run_agent_turn
from lynceus.ai.secrets import (
    delete_api_key,
    get_ai_settings,
    get_api_key,
    has_api_key,
    mask_key,
    set_ai_settings,
    set_api_key,
)
from lynceus.nodes.lidar.analysis.scan_boundary import (
    _occupancy_polygons,
    _strip_small_holes,
)
from lynceus.nodes.raster.ops.contour_lines import _extract_contours


class AISecretsTests(unittest.TestCase):
    def test_secrets_stay_outside_project_and_never_in_settings(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sec_file = Path(tmp) / "secrets.json"
            with patch.dict(os.environ, {"LYNCEUS_SECRETS_PATH": str(sec_file)}):
                set_ai_settings("gemini", "gemini-2.5-flash")
                set_api_key("gemini", "sk-secret-value-1234")
                self.assertTrue(has_api_key("gemini"))
                self.assertEqual(get_api_key("gemini"), "sk-secret-value-1234")
                self.assertEqual(mask_key(get_api_key("gemini")), "••••••••1234")

                settings = get_ai_settings()
                self.assertNotIn("sk-secret-value-1234", str(settings))

                delete_api_key("gemini")
                self.assertFalse(has_api_key("gemini"))

    def test_ollama_needs_no_api_key(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sec_file = Path(tmp) / "secrets.json"
            with patch.dict(os.environ, {"LYNCEUS_SECRETS_PATH": str(sec_file)}):
                set_ai_settings("ollama", "qwen2.5:7b")
                self.assertTrue(has_api_key("ollama"))

    def test_deepseek_provider_defaults(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sec_file = Path(tmp) / "secrets.json"
            with patch.dict(os.environ, {"LYNCEUS_SECRETS_PATH": str(sec_file)}):
                set_ai_settings("deepseek")
                cfg = get_ai_settings()
                self.assertEqual(cfg["provider"], "deepseek")
                self.assertEqual(cfg["model"], "deepseek-chat")
                self.assertEqual(cfg["base_url"], "https://api.deepseek.com/v1")
                self.assertFalse(has_api_key("deepseek"))

    def test_agent_loop_executes_tool_calls_then_replies(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sec_file = Path(tmp) / "secrets.json"
            with patch.dict(os.environ, {"LYNCEUS_SECRETS_PATH": str(sec_file)}):
                set_ai_settings("openai", "gpt-4o-mini")
                set_api_key("openai", "sk-test-9999")
                calls_seen: list[str] = []

                responses = iter(
                    [
                        ProviderResponse(
                            text="",
                            tool_calls=[
                                ToolCall(
                                    id="c1",
                                    name="align_graph",
                                    arguments={},
                                )
                            ],
                            raw_message={"role": "assistant", "tool_calls": []},
                        ),
                        ProviderResponse(
                            text="Aligned the graph.",
                            tool_calls=[],
                            raw_message={"role": "assistant", "content": "Aligned the graph."},
                        ),
                    ]
                )

                def fake_exec(name: str, _args: dict):
                    calls_seen.append(name)
                    return {"ok": True}

                with patch(
                    "lynceus.ai.providers._call_openai_compat",
                    side_effect=lambda **_kw: next(responses),
                ):
                    reply, _hist = run_agent_turn(
                        user_prompt="Align nodes",
                        history=[],
                        system_prompt="sys",
                        tools=[],
                        tool_executor=fake_exec,
                    )
                self.assertEqual(calls_seen, ["align_graph"])
                self.assertEqual(reply, "Aligned the graph.")


class NewCoreNodesTests(unittest.TestCase):
    def test_contour_lines_extracts_elevations_and_majors(self) -> None:
        from affine import Affine

        # Smooth 10x10 ramp from 0m to 9m
        dem = np.tile(np.linspace(0.0, 9.0, 10), (10, 1))
        tr = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0)
        records = _extract_contours(
            dem,
            tr,
            interval_m=2.0,
            major_every=2,
            simplify_tol_m=0.0,
            min_length_m=1.0,
        )
        elevs = sorted({r["elevation"] for r in records})
        self.assertEqual(elevs, [2.0, 4.0, 6.0, 8.0])
        majors = {r["elevation"] for r in records if r["is_major"] == 1}
        self.assertEqual(majors, {4.0, 8.0})

        # Multi-peak surface produces >1 polylines of different vertex counts
        # per level (guards against inhomogeneous-shape ValueError in Shapely).
        yy, xx = np.mgrid[0:64, 0:64]
        multi_dem = 10.0 * np.sin(xx / 5.0) * np.cos(yy / 5.0) + 0.05 * xx
        multi_records = _extract_contours(
            multi_dem,
            tr,
            interval_m=2.0,
            major_every=5,
            simplify_tol_m=0.25,
            min_length_m=2.0,
        )
        self.assertGreater(len(multi_records), 5)

    def test_scan_boundary_occupancy_and_hole_cleaning(self) -> None:
        # Ring of points enclosing an empty 2x2m interior hole
        pts_x = np.array([0.5, 2.5, 4.5, 0.5, 4.5, 0.5, 2.5, 4.5], dtype=np.float64)
        pts_y = np.array([0.5, 0.5, 0.5, 2.5, 2.5, 4.5, 4.5, 4.5], dtype=np.float64)
        polys = _occupancy_polygons(pts_x, pts_y, cell_size_m=2.0)
        self.assertEqual(len(polys), 1)
        cleaned = _strip_small_holes(polys[0], min_hole_area_m2=10.0)
        self.assertGreater(cleaned.area, polys[0].area)


class UIBridgeIntegrationTests(unittest.TestCase):
    def test_bridge_build_pipeline_connects_configures_and_aligns(self) -> None:
        from types import SimpleNamespace
        from PySide6.QtWidgets import QApplication
        from lynceus.ui.ai_assistant import UIActionBridge
        from lynceus.ui.nodes.canvas import NodeCanvasView

        app = QApplication.instance() or QApplication([])
        _ = app
        canvas = NodeCanvasView()
        try:
            bridge = UIActionBridge(SimpleNamespace(canvasView=canvas))
            res = bridge.execute(
                "build_pipeline",
                {
                    "nodes": [
                        {"ref": "load", "node_id": "lynceus.nodes.lidar.source.load_las_laz"},
                        {
                            "ref": "cls",
                            "node_id": "lynceus.nodes.lidar.terrain.classify_ground",
                            "strategy": "csf",
                        },
                        {"ref": "dtm", "node_id": "lynceus.nodes.lidar.terrain.generate_dtm"},
                    ],
                    "connections": [
                        {"from_ref": "load", "to_ref": "cls"},
                        {"from_ref": "cls", "to_ref": "dtm"},
                    ],
                    "align": True,
                },
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["connected"], 2)
            self.assertEqual(res["errors"], [])

            state = bridge.execute("get_canvas_state", {})
            self.assertEqual(len(state["nodes"]), 3)
            self.assertEqual(len(state["edges"]), 2)
            # Wire endpoints must match aligned node port positions.
            for conn in canvas._connections:
                end_pt = conn.path_item.path().pointAtPercent(1.0)
                target_pt = canvas._port_scene_pos(conn.target)
                self.assertAlmostEqual(end_pt.x(), target_pt.x(), places=1)
                self.assertAlmostEqual(end_pt.y(), target_pt.y(), places=1)

            dtm_iid = res["created"]["dtm"]
            cfg_res = bridge.execute(
                "set_node_config", {"iid": dtm_iid, "key": "resolution_m", "value": 0.5}
            )
            self.assertTrue(cfg_res["ok"])

            # Configuring a connected StrategyNodeItem must keep ports valid for serialize_graph.
            cls_iid = res["created"]["cls"]
            cls_cfg = bridge.execute(
                "set_node_config", {"iid": cls_iid, "key": "csf_resolution", "value": 0.4}
            )
            self.assertTrue(cls_cfg["ok"])
            serialized = canvas.serialize_graph()
            self.assertEqual(len(serialized["edges"]), 2)
        finally:
            canvas.close()

    def test_vector_viewer_renders_contour_linestrings(self) -> None:
        import numpy as np
        from PySide6.QtWidgets import QApplication
        from shapely.geometry import LineString, MultiLineString

        from lynceus.processing.vector_table import VectorFeatures
        from lynceus.ui.viewers.vector_2d import Vector2DViewer

        app = QApplication.instance() or QApplication([])
        _ = app
        geoms = [
            LineString([(0.0, 0.0), (10.0, 5.0), (20.0, 10.0)]),
            MultiLineString([[(0.0, 10.0), (10.0, 15.0)], [(10.0, 15.0), (20.0, 20.0)]]),
        ]
        feats = VectorFeatures(
            geometries=geoms,
            columns={
                "elevation": np.array([100.0, 105.0], dtype=np.float64),
                "is_major": np.array([0, 1], dtype=np.int64),
            },
            fields=("elevation", "is_major"),
            numeric=("elevation", "is_major"),
            feature_count=2,
            bounds=(0.0, 0.0, 20.0, 20.0),
            crs_label="EPSG:4326",
        )
        rendered = Vector2DViewer._render_field(feats, "elevation")
        self.assertIsNotNone(rendered)
        img, stats = rendered
        self.assertGreater(img.width(), 0)
        self.assertEqual(stats[2], 2)

    def test_ai_chat_fits_horizontally(self) -> None:
        from types import SimpleNamespace

        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.ai_assistant import AIAssistantPanel
        from lynceus.ui.nodes.canvas import NodeCanvasView

        app = QApplication.instance() or QApplication([])
        canvas = NodeCanvasView()
        try:
            mw = SimpleNamespace(canvasView=canvas)
            panel = AIAssistantPanel(mw)
            panel.resize(240, 480)
            panel.show()
            panel._on_tool_logged("list_nodes")
            panel._on_tool_logged("build_pipeline")
            panel._append_bubble(
                "assistant",
                "**Flujo listo**: este texto largo debe ajustarse sin desbordar "
                "el ancho del panel de chat de la IA en ningun caso.",
            )
            app.processEvents()
            self.assertEqual(
                panel._scroll.horizontalScrollBarPolicy(),
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            )
            self.assertLessEqual(
                panel._msg_host.width(), panel._scroll.viewport().width()
            )
            panel.close()
        finally:
            canvas.close()

    def test_scan_boundary_barrier_and_products_dedup(self) -> None:
        import tempfile
        from pathlib import Path

        from lynceus.processing.products import flatten_outputs
        from lynceus.processing.steps import effective_node_caps

        caps = effective_node_caps("lynceus.nodes.lidar.analysis.scan_boundary", {})
        barrier_fn = caps.get("barrier_task")
        self.assertIsNotNone(barrier_fn)
        self.assertEqual(getattr(barrier_fn, "__name__", None), "consolidate_scan_boundary")
        self.assertFalse(caps.get("consolidator"))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            gpkg = Path(tmp) / "contours.gpkg"
            gpkg.write_bytes(b"gpkg")
            prods = flatten_outputs(
                {"n1": {"file": str(gpkg), "vector": str(gpkg)}},
                {"n1": "Contour Lines"},
            )
            self.assertEqual(len(prods), 1)
            self.assertEqual(prods[0].payload_key, "file")

            import geopandas as gpd
            import laspy
            import numpy as np
            from lynceus.nodes.lidar.analysis.scan_boundary import (
                consolidate_scan_boundary,
                tile_scan_boundary,
            )

            las_path = Path(tmp) / "tile_0.las"
            hdr = laspy.LasHeader(point_format=0, version="1.2")
            las = laspy.LasData(hdr)
            las.x = np.array([1.0, 3.0, 5.0, 3.0], dtype=np.float64)
            las.y = np.array([1.0, 1.0, 5.0, 5.0], dtype=np.float64)
            las.z = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
            las.write(str(las_path))

            tile = {
                "tile_id": "t0",
                "file": str(las_path),
                "core_x_min": 0.0,
                "core_x_max": 10.0,
                "core_y_min": 0.0,
                "core_y_max": 10.0,
            }
            ctx = {"session_dir": tmp, "artifacts_dir": tmp, "cell_size_m": 2.0}
            tile_res = tile_scan_boundary(tile, ctx)
            self.assertEqual(tile_res["point_count"], 4)
            bar_res = consolidate_scan_boundary(ctx)
            self.assertTrue(Path(bar_res["file"]).is_file())
            gdf = gpd.read_file(bar_res["file"])
            self.assertEqual(len(gdf), 1)
            self.assertEqual(int(gdf["point_count"].iloc[0]), 4)

    def test_map_2d_layered_viewer_stack_controls_and_cleanup(self) -> None:
        import tempfile
        from pathlib import Path

        import geopandas as gpd
        import numpy as np
        import rasterio
        from PySide6.QtWidgets import QApplication
        from rasterio.transform import from_origin
        from shapely.geometry import LineString

        from lynceus.processing.products import OutputProduct
        from lynceus.ui.viewers.map_2d import Map2DViewer
        from lynceus.ui.viewers.raster_2d import Raster2DViewer
        from lynceus.ui.viewers.vector_2d import Vector2DViewer

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tif_path = Path(tmp) / "dtm.tif"
            arr = np.linspace(10.0, 20.0, 16, dtype=np.float32).reshape((4, 4))
            with rasterio.open(
                tif_path,
                "w",
                driver="GTiff",
                height=4,
                width=4,
                count=1,
                dtype="float32",
                transform=from_origin(0.0, 10.0, 2.5, 2.5),
            ) as dst:
                dst.write(arr, 1)

            gpkg_path = Path(tmp) / "contours.gpkg"
            gdf = gpd.GeoDataFrame(
                {"elevation": [15.0], "is_major": [1]},
                geometry=[LineString([(0.0, 2.0), (10.0, 8.0)])],
            )
            gdf.to_file(str(gpkg_path), driver="GPKG")

            p_ras = OutputProduct(
                iid="r1",
                node_name="Generate DTM",
                name="dtm.tif",
                viewer="raster",
                path=str(tif_path),
            )
            p_vec = OutputProduct(
                iid="v1",
                node_name="Contour Lines",
                name="contours.gpkg",
                viewer="vector",
                path=str(gpkg_path),
            )

            viewer = Map2DViewer()
            try:
                self.assertTrue(viewer.add_product(p_ras))
                self.assertTrue(viewer.add_product(p_vec))
                # Vector should be auto-placed above raster (index 0)
                self.assertEqual(len(viewer._layers), 2)
                self.assertEqual(viewer._layers[0].kind, "vector")
                self.assertEqual(viewer._layers[1].kind, "raster")
                self.assertIsInstance(
                    viewer._inspector_stack.currentWidget(), Vector2DViewer
                )

                # Selecting raster switches contextual menu to Raster2DViewer
                ras_key = viewer._layers[1].key
                viewer._select_layer(ras_key)
                self.assertIsInstance(
                    viewer._inspector_stack.currentWidget(), Raster2DViewer
                )

                # Visibility & opacity update QGraphicsPixmapItem directly
                viewer._on_layer_toggled(ras_key, False)
                self.assertFalse(viewer._layers[1].pixmap_item.isVisible())
                viewer._on_opacity_changed(45)
                self.assertAlmostEqual(viewer._layers[1].pixmap_item.opacity(), 0.45, places=2)

                # Reordering updates z-order
                viewer._move_layer(ras_key, -1)
                self.assertEqual(viewer._layers[0].key, ras_key)
                self.assertGreater(
                    viewer._layers[0].pixmap_item.zValue(),
                    viewer._layers[1].pixmap_item.zValue(),
                )

                # Removing layer detaches scene item and contextual widget (1 layer + 1 basemap item)
                viewer.remove_layer(ras_key)
                app.processEvents()
                self.assertEqual(len(viewer._layers), 1)
                self.assertEqual(len(viewer._view._scene.items()), 2)
                self.assertTrue(viewer._layers[0].viewer._snapshot_button.isHidden())

                # available_products_fn is wired and Add layer button is present
                viewer.set_available_products_fn(lambda: [p_ras, p_vec])
                self.assertTrue(hasattr(viewer, "_add_layer_btn"))
                self.assertEqual(len(viewer._available_products_fn()), 2)
            finally:
                viewer.close()

    def test_scan_boundary_perimeter_mode_and_area_metrics(self) -> None:
        import json
        import geopandas as gpd
        import laspy
        from lynceus.nodes.lidar.analysis.scan_boundary import (
            NODE_NAME,
            consolidate_scan_boundary,
            tile_scan_boundary,
        )

        self.assertEqual(NODE_NAME, "Scan Area & Perimeter")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            artifacts = tmp_path / "artifacts"
            artifacts.mkdir()
            las_path = tmp_path / "tile_0.las"
            hdr = laspy.LasHeader(point_format=0, version="1.2")
            las = laspy.LasData(hdr)
            xs = np.repeat(np.arange(0.0, 20.0, 1.0), 20)
            ys = np.tile(np.arange(0.0, 20.0, 1.0), 20)
            las.x = xs
            las.y = ys
            las.z = np.zeros_like(xs)
            las.write(str(las_path))

            tile = {
                "tile_id": "t1",
                "file": str(las_path),
                "core_bbox": (0.0, 0.0, 20.0, 20.0),
            }
            tile_res = tile_scan_boundary(
                tile,
                {
                    "session_dir": str(tmp_path),
                    "artifacts_dir": str(artifacts),
                    "cell_size_m": 2.0,
                    "min_hole_area_m2": 0.0,
                    "simplify_tol_m": 0.0,
                },
            )
            self.assertIsNotNone(tile_res)
            out_gpkg = tmp_path / "scan_boundary.gpkg"
            res = consolidate_scan_boundary(
                {
                    "session_dir": str(tmp_path),
                    "tile_results": [tile_res],
                    "artifacts_dir": str(artifacts),
                    "output_mode": "perimeter",
                    "min_hole_area_m2": 0.0,
                    "simplify_tol_m": 0.0,
                }
            )
            self.assertEqual(res["file"], str(out_gpkg))
            gdf = gpd.read_file(str(out_gpkg))
            self.assertEqual(len(gdf), 1)
            self.assertIn(gdf.geometry.iloc[0].geom_type, ("LineString", "MultiLineString"))
            self.assertGreater(float(gdf["perimeter_m"].iloc[0]), 0.0)
            self.assertGreater(float(gdf["area_ha"].iloc[0]), 0.0)
            meta = json.loads((tmp_path / "scan_boundary.gpkg.meta.json").read_text("utf-8"))
            self.assertEqual(meta["default_metric"], "perimeter_m")

    def test_basemap_reprojects_xyz_tiles_to_project_crs(self) -> None:
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtGui import QColor, QImage
        from lynceus.ui.viewers.basemap import BASEMAP_PRESETS, render_basemap

        self.assertGreaterEqual(len(BASEMAP_PRESETS), 5)
        tile_img = QImage(256, 256, QImage.Format.Format_RGBA8888)
        tile_img.fill(QColor(40, 120, 200, 255))
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        tile_img.save(buf, "PNG")
        png_bytes = bytes(buf.data())

        res = render_basemap(
            "osm",
            "EPSG:2154",
            (644500.0, 6850800.0, 645000.0, 6851300.0),
            target_px=(256, 256),
            tile_fetcher=lambda _url, _cancel=None: png_bytes,
        )
        self.assertIsNotNone(res)
        warped_rgba, out_bounds = res
        self.assertEqual(warped_rgba.ndim, 3)
        self.assertEqual(warped_rgba.shape[2], 4)
        self.assertEqual(out_bounds, (644500.0, 6850800.0, 645000.0, 6851300.0))

    def test_non_georeferenced_data_and_gdal_99999_handled_cleanly(self) -> None:
        from lynceus.ui.viewers.basemap import normalize_valid_crs
        from lynceus.ui.viewers.map_2d import Map2DViewer
        from lynceus.ui.viewers.vector_2d import short_crs_label
        from lynceus.ui.outputs_model import OutputProduct
        import geopandas as gpd
        from shapely.geometry import Polygon

        self.assertIsNone(normalize_valid_crs(None))
        self.assertIsNone(normalize_valid_crs("GDAL:99999"))
        self.assertIsNone(normalize_valid_crs("Undefined"))
        self.assertEqual(normalize_valid_crs("EPSG:2154"), "EPSG:2154")
        self.assertEqual(short_crs_label("GDAL:99999"), "—")

        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            gpkg = Path(tmp) / "local_area.gpkg"
            gpd.GeoDataFrame(
                {"area_ha": [1.0]},
                geometry=[Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])],
            ).to_file(str(gpkg), driver="GPKG")

            viewer = Map2DViewer()
            try:
                viewer.add_product(
                    OutputProduct(
                        iid="v1",
                        node_name="Scan Area",
                        name="local_area.gpkg",
                        viewer="vector",
                        path=str(gpkg),
                    )
                )
                for _ in range(15):
                    app.processEvents()
                self.assertIsNone(viewer._project_crs())
                viewer.set_basemap("osm")
                self.assertTrue(viewer._basemap_item.pixmap().isNull())
                self.assertTrue(bool(viewer._basemap_status.text()))
            finally:
                viewer.close()

    def test_streaming_scan_boundary_matches_occupancy_polygons(self) -> None:
        import geopandas as gpd
        import laspy

        from lynceus.nodes.lidar.analysis.scan_boundary import (
            PROCESSING_SPECS,
            _occupancy_polygons,
            tile_scan_boundary,
        )

        self.assertEqual(PROCESSING_SPECS.get("tile_weight_factor"), 0.25)
        rng = np.random.default_rng(12)
        xs = rng.uniform(500000.0, 500040.0, 4000)
        ys = rng.uniform(6000000.0, 6000040.0, 4000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hdr = laspy.LasHeader(point_format=0, version="1.2")
            hdr.scales = np.array([0.01, 0.01, 0.01])
            hdr.offsets = np.array([500000.0, 6000000.0, 0.0])
            rec = laspy.ScaleAwarePointRecord.zeros(
                len(xs), point_format=hdr.point_format,
                scales=hdr.scales, offsets=hdr.offsets,
            )
            rec.x = xs
            rec.y = ys
            rec.z = np.full(len(xs), 100.0)
            src = root / "tile.laz"
            with laspy.open(str(src), mode="w", header=hdr) as writer:
                writer.write_points(rec)

            # Use quantized LAS coordinates on disk as reference truth (1 cm LAS scale).
            disk_las = laspy.read(str(src))
            qxs = np.asarray(disk_las.x, dtype=np.float64)
            qys = np.asarray(disk_las.y, dtype=np.float64)

            tile = {
                "tile_id": "t_sb",
                "file": str(src),
                "core_x_min": 500005.0,
                "core_x_max": 500035.0,
                "core_y_min": 6000005.0,
                "core_y_max": 6000035.0,
            }
            in_core = (
                (qxs >= 500005.0)
                & (qxs <= 500035.0)
                & (qys >= 6000005.0)
                & (qys <= 6000035.0)
            )
            expected_polys = _occupancy_polygons(qxs[in_core], qys[in_core], cell_size_m=2.0)

            res_core = tile_scan_boundary(
                tile, {"session_dir": str(root / "s1"), "cell_size_m": 2.0}
            )
            gdf_core = gpd.read_file(res_core["output"])
            self.assertEqual(res_core["point_count"], int(in_core.sum()))
            self.assertAlmostEqual(
                float(gdf_core.geometry.area.sum()),
                sum(float(g.area) for g in expected_polys),
                places=4,
            )

            # Without core bounds
            res_nocore = tile_scan_boundary(
                {"tile_id": "t_nc", "file": str(src)},
                {"session_dir": str(root / "s2"), "cell_size_m": 2.0},
            )
            expected_all = _occupancy_polygons(qxs, qys, cell_size_m=2.0)
            gdf_nc = gpd.read_file(res_nocore["output"])
            self.assertEqual(res_nocore["point_count"], len(qxs))
            self.assertAlmostEqual(
                float(gdf_nc.geometry.area.sum()),
                sum(float(g.area) for g in expected_all),
                places=4,
            )


class AIAssistantUIPolishTests(unittest.TestCase):
    def test_ai_panel_no_hardcoded_rgba_and_empty_state_lifecycle(self) -> None:
        from types import SimpleNamespace

        from PySide6.QtWidgets import QApplication, QFrame

        from lynceus.ui.ai_assistant import AIAssistantPanel
        from lynceus.ui.nodes.canvas import NodeCanvasView

        src = (
            Path(__file__).resolve().parent.parent
            / "lynceus"
            / "ui"
            / "ai_assistant.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("rgba(", src)

        app = QApplication.instance() or QApplication([])
        canvas = NodeCanvasView()
        try:
            panel = AIAssistantPanel(SimpleNamespace(canvasView=canvas))
            panel.resize(240, 480)
            panel.show()
            app.processEvents()

            self.assertFalse(panel._empty_state.isHidden())
            panel._append_bubble("user", "Build a DTM pipeline")
            panel._append_bubble("assistant", "**Done.** Pipeline created.")
            panel._append_bubble("error", "Test error banner")
            app.processEvents()

            self.assertTrue(panel._empty_state.isHidden())
            self.assertEqual(
                len(panel._msg_host.findChildren(QFrame, "aiBubbleUser")), 1
            )
            self.assertEqual(
                len(panel._msg_host.findChildren(QFrame, "aiBubbleAssistant")), 1
            )
            self.assertEqual(
                len(panel._msg_host.findChildren(QFrame, "aiBubbleError")), 1
            )

            panel._clear_chat()
            app.processEvents()
            self.assertFalse(panel._empty_state.isHidden())
            self.assertEqual(
                len(panel._msg_host.findChildren(QFrame, "aiBubbleUser")), 0
            )
            panel.close()
        finally:
            canvas.close()

    def test_ai_composer_enter_submits_and_shift_enter_inserts_newline(self) -> None:
        from types import SimpleNamespace

        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.ai_assistant import AIAssistantPanel
        from lynceus.ui.nodes.canvas import NodeCanvasView

        app = QApplication.instance() or QApplication([])
        canvas = NodeCanvasView()
        try:
            panel = AIAssistantPanel(SimpleNamespace(canvasView=canvas))
            panel.show()
            app.processEvents()
            submits: list[str] = []
            panel._input.submit_requested.connect(
                lambda: submits.append(panel._input.toPlainText())
            )
            panel._input.setPlainText("line1")
            QTest.keyClick(
                panel._input, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier
            )
            app.processEvents()
            self.assertEqual(submits, [])
            self.assertIn("\n", panel._input.toPlainText())

            QTest.keyClick(panel._input, Qt.Key.Key_Return)
            app.processEvents()
            self.assertEqual(len(submits), 1)
            panel.close()
        finally:
            canvas.close()


if __name__ == "__main__":
    unittest.main()
