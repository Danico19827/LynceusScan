# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for Terrain Mesh 3D, Stream Network, Flood & Flow Simulation 3D, and Mesh3DViewer."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np


def _write_synthetic_dtm(path: Path, rows: int = 40, cols: int = 40) -> Path:
    """Create a georeferenced DTM with a valley draining east + a downstream basin."""
    from rasterio.transform import from_origin
    from lynceus.processing.raster_io import write_geotiff

    y_idx, x_idx = np.mgrid[0:rows, 0:cols]
    # Sloping valley toward x=cols-1, centered around y=rows/2, plus a bowl near (20, 30)
    valley_wall = 0.08 * ((y_idx - rows * 0.5) ** 2)
    east_slope = 0.35 * (cols - 1 - x_idx)
    bowl = -3.0 * np.exp(-(((y_idx - 20.0) ** 2 + (x_idx - 30.0) ** 2) / 18.0))
    dtm = (100.0 + valley_wall + east_slope + bowl).astype(np.float32)

    transform = from_origin(500000.0, 6200000.0, 2.0, 2.0)
    write_geotiff(path, dtm, transform, crs="EPSG:32720", nodata=-9999.0)
    return path


class Mesh3DAndFloodTests(unittest.TestCase):
    def test_terrain_mesh_glb_ply_obj_roundtrip(self) -> None:
        from lynceus.nodes.raster.ops.terrain_mesh import barrier_terrain_mesh
        from lynceus.processing.products import viewer_for_path
        from lynceus.processing.raster.mesh_3d import read_glb

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dtm = _write_synthetic_dtm(tmp_dir / "dtm.tif")
            res = barrier_terrain_mesh(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "max_grid_dim": 64,
                    "color_mode": "elevation",
                    "extra_export": "ply",
                }
            )
            glb = Path(res["file"])
            ply = Path(res["ply_file"])
            self.assertTrue(glb.is_file())
            self.assertTrue(ply.is_file())
            self.assertEqual(viewer_for_path(str(glb)), "mesh_3d")

            scene = read_glb(glb)
            self.assertEqual(scene.crs, "EPSG:32720")
            self.assertEqual(scene.grid_shape, (40, 40))
            self.assertGreater(scene.terrain_positions.shape[0], 100)
            self.assertGreater(scene.terrain_indices.size, 100)
            self.assertFalse(scene.has_water)
            self.assertIsNotNone(scene.terrain_grid_z)

    def test_stream_network_and_flood_simulation_e2e(self) -> None:
        from lynceus.nodes.raster.ops.flood_simulation import barrier_flood_simulation
        from lynceus.nodes.raster.ops.stream_network import barrier_stream_network
        from lynceus.processing.raster.mesh_3d import read_glb

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dtm = _write_synthetic_dtm(tmp_dir / "dtm.tif")

            # 1. Extract 3D stream network
            stream_res = barrier_stream_network(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "min_catchment_m2": 100.0,
                    "min_length_m": 4.0,
                }
            )
            streams_gpkg = Path(stream_res["file"])
            self.assertTrue(streams_gpkg.is_file())
            self.assertGreater(stream_res["count"], 0)

            # 2. Run flood & flow simulation (overflow mode)
            flood_res = barrier_flood_simulation(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "in1_path": str(streams_gpkg),
                    "simulation_mode": "overflow",
                    "water_depth_m": 1.2,
                    "max_grid_dim": 64,
                }
            )
            glb = Path(flood_res["mesh_3d"])
            depth_tif = Path(flood_res["raster"])
            extent_gpkg = Path(flood_res["vector"])
            flow_gpkg = Path(flood_res["flow_vectors"])
            self.assertTrue(glb.is_file())
            self.assertTrue(depth_tif.is_file())
            self.assertTrue(extent_gpkg.is_file())
            self.assertTrue(flow_gpkg.is_file())
            self.assertGreater(flood_res["flooded_area_m2"], 0.0)
            self.assertGreater(flood_res["total_volume_m3"], 0.0)

            scene = read_glb(glb)
            self.assertTrue(scene.has_water)
            self.assertIsNotNone(scene.water_positions)
            self.assertIsNotNone(scene.water_flow_uv)
            self.assertIsNotNone(scene.water_grid_wse)
            self.assertIsNotNone(scene.flow_grid_vx)
            self.assertIsNotNone(scene.flow_grid_vy)
            # Dominant flow should be eastward (positive vx) down the valley
            mean_vx = float(np.mean(scene.flow_grid_vx[np.isfinite(scene.water_grid_wse)]))
            self.assertGreater(mean_vx, 0.0)

    def test_volume_mode_conservation_and_bowl_accumulation(self) -> None:
        from lynceus.processing.raster.mesh_3d import simulate_flood_from_vectors

        rows, cols = 30, 30
        y_idx, x_idx = np.mgrid[0:rows, 0:cols]
        dtm = (50.0 + 0.2 * ((y_idx - 15) ** 2 + (x_idx - 15) ** 2)).astype(np.float32)
        valid = np.ones((rows, cols), dtype=bool)
        src = np.zeros((rows, cols), dtype=bool)
        src[5, 15] = True  # source upslope on rim

        target_vol = 2000.0
        depth, wse, vx, vy, stats = simulate_flood_from_vectors(
            dtm, valid, src, dx=2.0, dy=2.0, mode="volume", volume_m3=target_vol
        )
        self.assertAlmostEqual(stats["total_volume_m3"], target_vol, delta=50.0)
        # Deepest water must pool at the center of the bowl (15, 15)
        self.assertGreater(float(depth[15, 15]), float(depth[5, 15]))
        self.assertTrue(np.isfinite(wse[15, 15]))
        self.assertEqual(vx.shape, (rows, cols))
        self.assertEqual(vy.shape, (rows, cols))

    def test_viewer_registration_and_discovery(self) -> None:
        from lynceus.plugins.registry import PluginManager
        from lynceus.ui.viewers.registry import discover, viewers_for

        discover()
        viewers = viewers_for("mesh_3d")
        self.assertTrue(len(viewers) >= 1)

        mgr = PluginManager()
        mgr.discover()
        ids = {n.node_id for n in mgr.list_nodes()}
        self.assertIn("lynceus.nodes.raster.ops.terrain_mesh", ids)
        self.assertIn("lynceus.nodes.raster.ops.stream_network", ids)
        self.assertIn("lynceus.nodes.raster.ops.flood_simulation", ids)

    def test_vector_2d_renders_3d_linestring_z_streams(self) -> None:
        from PySide6.QtWidgets import QApplication
        from lynceus.nodes.raster.ops.stream_network import barrier_stream_network
        from lynceus.processing.vector_table import read_vector_features
        from lynceus.ui.viewers.vector_2d import Vector2DViewer

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dtm = _write_synthetic_dtm(tmp_dir / "dtm.tif")
            res = barrier_stream_network(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "min_catchment_m2": 100.0,
                    "min_length_m": 4.0,
                }
            )
            feats = read_vector_features(res["file"], with_geometry=True)
            rendered = Vector2DViewer._render_field(feats, "stream_order")
            self.assertIsNotNone(rendered)

    def test_steep_valley_overflow_hugs_terrain_without_ocean(self) -> None:
        from lynceus.processing.raster.mesh_3d import simulate_flood_from_vectors

        rows, cols = 40, 40
        y_idx, x_idx = np.mgrid[0:rows, 0:cols]
        # Steep mountain valley: drops 1200 m from west (2400) to east (1200)
        dtm = (2400.0 - 30.0 * x_idx + 2.0 * ((y_idx - 20.0) ** 2)).astype(np.float32)
        valid = np.ones((rows, cols), dtype=bool)
        src = np.zeros((rows, cols), dtype=bool)
        src[20, :] = True  # stream down the valley floor

        depth, _wse, _vx, _vy, stats = simulate_flood_from_vectors(
            dtm, valid, src, dx=5.0, dy=5.0, mode="overflow", water_depth_m=1.5
        )
        # Water must hug the valley floor (~1.5 m), NOT flood lowlands 1200 m deep!
        self.assertLessEqual(stats["max_depth_m"], 2.0)
        self.assertEqual(float(depth[0, 20]), 0.0)  # high valley ridge stays dry

    def test_rainfall_ponding_and_ground_up_volume_without_vector(self) -> None:
        from lynceus.nodes.raster.ops.flood_simulation import barrier_flood_simulation
        from lynceus.processing.raster.mesh_3d import simulate_flood_from_vectors

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dtm = _write_synthetic_dtm(tmp_dir / "dtm.tif")

            # 1. Direct Rainfall mode without any Water Source vector
            rain_res = barrier_flood_simulation(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "simulation_mode": "rainfall",
                    "rainfall_mm": 120.0,
                    "runoff_coeff": 0.8,
                    "max_grid_dim": 64,
                }
            )
            self.assertTrue(Path(rain_res["mesh_3d"]).is_file())
            self.assertGreater(rain_res["flooded_area_m2"], 0.0)
            self.assertGreater(rain_res["max_depth_m"], 0.05)

        # 1b. Pure draining slope must stay completely dry under rainfall
        slope_dtm = np.tile(np.linspace(100.0, 50.0, 30, dtype=np.float32), (30, 1))
        slope_valid = np.ones((30, 30), dtype=bool)
        s_depth, _swse, _svx, _svy, s_stats = simulate_flood_from_vectors(
            slope_dtm, slope_valid, None, dx=2.0, dy=2.0, mode="rainfall", rainfall_mm=120.0
        )
        self.assertEqual(s_stats["flooded_area_m2"], 0.0)
        self.assertEqual(float(np.max(s_depth)), 0.0)

        # 2. Ground-up volume filling without vector (starts from lowest cell)
        rows, cols = 24, 24
        y_idx, x_idx = np.mgrid[0:rows, 0:cols]
        bowl = (10.0 + 0.15 * ((y_idx - 12) ** 2 + (x_idx - 12) ** 2)).astype(np.float32)
        valid = np.ones((rows, cols), dtype=bool)
        depth, _wse, _vx, _vy, stats = simulate_flood_from_vectors(
            bowl, valid, None, dx=2.0, dy=2.0, mode="volume", volume_m3=800.0
        )
        self.assertAlmostEqual(stats["total_volume_m3"], 800.0, delta=30.0)
        self.assertGreater(float(depth[12, 12]), 0.5)
        self.assertEqual(float(depth[0, 0]), 0.0)

    def test_infiltration_and_per_pond_engineering_attributes(self) -> None:
        import pyogrio
        from lynceus.nodes.raster.ops.flood_simulation import barrier_flood_simulation
        from lynceus.processing.raster.mesh_3d import simulate_flood_from_vectors

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dtm = _write_synthetic_dtm(tmp_dir / "dtm.tif")

            # 1. Light rain completely absorbed by dry soil (15 mm < 20 mm infiltration)
            dry_res = barrier_flood_simulation(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "simulation_mode": "rainfall",
                    "rainfall_mm": 15.0,
                    "infiltration_mm": 20.0,
                    "max_grid_dim": 64,
                }
            )
            self.assertEqual(dry_res["flooded_area_m2"], 0.0)

            # 2. Heavy storm produces per-pond metrics in flood_extent.gpkg
            wet_res = barrier_flood_simulation(
                {
                    "session_dir": str(tmp_dir),
                    "in0_path": str(dtm),
                    "simulation_mode": "rainfall",
                    "rainfall_mm": 180.0,
                    "infiltration_mm": 10.0,
                    "min_pond_depth_m": 0.02,
                    "min_pond_area_m2": 4.0,
                    "max_grid_dim": 64,
                }
            )
            gdf = pyogrio.read_dataframe(wet_res["vector"])
            self.assertFalse(gdf.empty)
            for col in ("pond_id", "area_m2", "area_ha", "max_depth_m", "mean_depth_m", "volume_m3", "wse_m", "hazard_class"):
                self.assertIn(col, gdf.columns)

        # 3. Multi-basin spillover: upper shallow bowl spills into lower bowl
        rows, cols = 30, 30
        y_idx, x_idx = np.mgrid[0:rows, 0:cols]
        base = (50.0 - 0.5 * x_idx + 0.1 * ((y_idx - 15) ** 2)).astype(np.float32)
        upper_pit = -1.5 * np.exp(-(((y_idx - 15) ** 2 + (x_idx - 8) ** 2) / 4.0))
        lower_pit = -4.0 * np.exp(-(((y_idx - 15) ** 2 + (x_idx - 22) ** 2) / 9.0))
        terr = (base + upper_pit + lower_pit).astype(np.float32)
        valid = np.ones((rows, cols), dtype=bool)
        d_spill, _w, _vx, _vy, _st = simulate_flood_from_vectors(
            terr, valid, None, dx=2.0, dy=2.0, mode="rainfall", rainfall_mm=300.0, infiltration_mm=0.0, runoff_coeff=1.0
        )
        self.assertGreater(float(d_spill[15, 22]), 0.5)

    def test_group_aoi_polymorphic_port_exposure_and_connection(self) -> None:
        from PySide6.QtWidgets import QApplication
        from lynceus.nodes.ports import PortDef, PortType
        from lynceus.ui.nodes.ports import Port
        from lynceus.ui.nodes.widgets.group import GroupInputNodeItem, GroupNodeItem

        _app = QApplication.instance() or QApplication([])
        # Simulate exposing Fetch Satellite Imagery's polymorphic AOI port onto GroupInput & GroupNode
        aoi_def = PortDef(PortType.DATA, name="AOI", required=False, accepts=(PortType.VECTOR, PortType.RASTER))
        in_boundary = GroupInputNodeItem([
            {"port_type": "data", "name": "AOI", "required": False, "accepts": ["vector", "raster"]}
        ])
        out_p = in_boundary.outputs()[0]
        dummy_node = GroupNodeItem("grp", "Group", "Flow")
        dummy_target = Port(dummy_node, "input", "AOI", aoi_def.port_type, required=False, accepts=aoi_def.accepts)
        self.assertTrue(out_p.can_connect_to(dummy_target))

        dummy_node.set_subgraph({
            "nodes": [],
            "edges": [],
            "inputs": [{"port_type": "data", "name": "AOI", "required": False, "accepts": ["vector", "raster"]}],
            "outputs": [],
        })
        grp_in = dummy_node.inputs()[0]
        self.assertEqual(grp_in.accepts, ("vector", "raster"))

    def test_smart_wire_routing_avoids_nodes_and_draws_midpoint_arrow(self) -> None:
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QPainterPathStroker
        from lynceus.ui.nodes.wire_routing import (
            closest_segment_index,
            rounded_polyline_path,
            route_wire_path,
            wire_midpoint_arrow,
        )

        start = QPointF(0.0, 0.0)
        end = QPointF(400.0, 0.0)
        blocking = QRectF(150.0, -40.0, 100.0, 80.0)

        detour = route_wire_path(start, end, obstacles=[blocking])
        stroker = QPainterPathStroker()
        stroker.setWidth(2.0)
        self.assertFalse(stroker.createStroke(detour).intersects(blocking))
        arrow = wire_midpoint_arrow(detour)
        self.assertIsNotNone(arrow)
        self.assertEqual(len(arrow), 3)

        # Straight segments with rounded fillet only at the bend vertex
        poly = rounded_polyline_path([QPointF(0, 0), QPointF(200, 0), QPointF(200, 120)], radius=16.0)
        # Straight segment far from bend stays exactly on y=0
        self.assertAlmostEqual(poly.pointAtPercent(0.15).y(), 0.0, delta=0.5)
        self.assertEqual(
            closest_segment_index([QPointF(0, 0), QPointF(200, 0), QPointF(200, 120)], QPointF(200, 60)),
            1,
        )

        manual = route_wire_path(start, end, obstacles=[blocking], waypoints=[QPointF(200.0, 120.0)])
        self.assertGreater(manual.boundingRect().bottom(), 80.0)

    def test_group_wire_waypoints_persist_and_wires_box_selectable_deletable(self) -> None:
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainterPath
        from PySide6.QtWidgets import QApplication
        from lynceus.nodes._subgraph import GROUP_NODE_ID
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes import canvas_groups

        _app = QApplication.instance() or QApplication([])
        canvas = NodeCanvasView()
        sub = {
            "inputs": [],
            "outputs": [],
            "nodes": [
                {"iid": "n1", "id": "lynceus.nodes.raster.input_raster", "x": 0.0, "y": 0.0, "config": {"pipeline": {"strategy": "dtm"}}},
                {"iid": "n2", "id": "lynceus.nodes.raster.ops.terrain_mesh", "x": 360.0, "y": 0.0, "config": {}},
            ],
            "edges": [
                {
                    "src": "n1",
                    "src_out": 0,
                    "dst": "n2",
                    "dst_in": 0,
                    "out_type": "raster",
                    "in_type": "raster",
                    "waypoints": [[180.0, 60.0]],
                }
            ],
        }
        canvas.restore_graph({
            "nodes": [{"iid": "g1", "id": GROUP_NODE_ID, "x": 0.0, "y": 0.0, "config": {"subgraph": sub}}],
            "edges": [],
        })
        grp = canvas._node_items[0]
        canvas_groups.enter_group(canvas, grp)
        self.assertEqual(len(canvas._connections), 1)
        self.assertEqual(len(canvas._connections[0].waypoints), 1)
        self.assertAlmostEqual(canvas._connections[0].waypoints[0].y(), 60.0)

        # Box-selecting the cable via scene selection area selects it and Delete removes it
        conn = canvas._connections[0]
        self.assertTrue(conn.path_item.flags() & conn.path_item.GraphicsItemFlag.ItemIsSelectable)
        wr = conn.path_item.boundingRect()
        sel_path = QPainterPath()
        sel_path.addRect(QRectF(wr.left() - 5, wr.top() - 5, wr.width() + 10, wr.height() + 10))
        canvas._scene.setSelectionArea(sel_path)
        self.assertTrue(conn.path_item.isSelected())
        self.assertTrue(conn.path_item._is_focused())
        canvas.delete_selected()
        self.assertEqual(len(canvas._connections), 0)

    def test_executor_budget_refusal_retries_solo_with_full_budget(self) -> None:
        from lynceus.processing.executor import Task, run_dag
        from tests.test_executor import _SyncPool

        gib = 1024 ** 3
        per_worker = 512 * 1024 * 1024
        seen_budgets: list[int] = []

        def _heavy_barrier(ctx: dict) -> dict:
            b = int(ctx["_raster_grid_memory_budget_bytes"])
            seen_budgets.append(b)
            if b < 2 * gib:
                raise ValueError(
                    f"Treetops would need ~4,052 MiB, above the ~{b // (1024 ** 2):,} MiB budget."
                )
            return {"ok": True}

        tasks = [
            Task(
                "heavy|merge",
                "heavy",
                "dummy.heavy",
                "barrier",
                _heavy_barrier,
                ({"_raster_grid_memory_budget_bytes": per_worker},),
                (),
            )
        ]
        outputs, _tiles, failed, _stats = run_dag(
            _SyncPool(), tasks, memory_budget_bytes=None
        )
        self.assertEqual(failed, 0)
        self.assertEqual(outputs["heavy"], {"ok": True})
        self.assertEqual(seen_budgets[0], per_worker)
        self.assertGreaterEqual(seen_budgets[1], 2 * gib)

    def test_executor_solo_retry_not_clamped_by_transient_avail_dip(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from lynceus.processing.executor import Task, run_dag
        from tests.test_executor import _SyncPool

        gib = 1024 ** 3
        mib = 1024 ** 2
        per_worker = 407 * mib
        explicit_cap = 4 * gib
        seen_budgets: list[int] = []

        def _heavy_barrier(ctx: dict) -> dict:
            b = int(ctx["_raster_grid_memory_budget_bytes"])
            seen_budgets.append(b)
            if b < 3038 * mib:
                raise ValueError(
                    f"Treetops would need ~3,038 MiB, above the ~{b // mib:,} MiB budget."
                )
            return {"ok": True}

        tasks = [
            Task(
                "heavy|merge",
                "heavy",
                "dummy.heavy",
                "barrier",
                _heavy_barrier,
                ({"_raster_grid_memory_budget_bytes": per_worker},),
                (),
            )
        ]
        # Simulate 92% RAM pressure at dispatch time on a 16 GiB host:
        # solo retry must still receive the full 4 GiB ceiling, not 407 MiB.
        low_avail_vm = SimpleNamespace(total=16 * gib, available=512 * mib, percent=96.8)
        with mock.patch("lynceus.processing.executor.psutil.virtual_memory", return_value=low_avail_vm):
            outputs, _tiles, failed, _stats = run_dag(
                _SyncPool(), tasks, memory_budget_bytes=explicit_cap
            )
        self.assertEqual(failed, 0)
        self.assertEqual(outputs["heavy"], {"ok": True})
        self.assertEqual(seen_budgets, [per_worker, explicit_cap])

    def test_executor_solo_retry_patches_nested_extension_args(self) -> None:
        from lynceus.processing.executor import Task, run_dag
        from tests.test_executor import _SyncPool

        gib = 1024 ** 3
        mib = 1024 ** 2
        per_worker = 442 * mib
        seen_budgets: list[int] = []

        def _ext_wrapper(_mod_id: str, _fn_name: str, nested_args: tuple) -> dict:
            ctx = nested_args[0]
            b = int(ctx["_raster_grid_memory_budget_bytes"])
            seen_budgets.append(b)
            if b < 3038 * mib:
                raise ValueError(
                    f"Treetops would need ~3,038 MiB, above the ~{b // mib:,} MiB budget."
                )
            return {"ok": True}

        tasks = [
            Task(
                "ext|merge",
                "ext",
                "forestry.treetops",
                "barrier",
                _ext_wrapper,
                ("forestry.treetops", "run_treetops", ({"_raster_grid_memory_budget_bytes": per_worker},)),
                (),
            )
        ]
        outputs, _tiles, failed, _stats = run_dag(
            _SyncPool(), tasks, memory_budget_bytes=4 * gib
        )
        self.assertEqual(failed, 0)
        self.assertEqual(outputs["ext"], {"ok": True})
        self.assertEqual(seen_budgets, [per_worker, 4 * gib])

    def test_mesh_overlay_honors_qml_style_and_nodata_background(self) -> None:
        import rasterio
        from rasterio.transform import from_origin
        from lynceus.processing.raster.mesh_3d import (
            build_terrain_mesh_scene,
            read_glb,
            write_glb,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dem_path = root / "dtm.tif"
            ov_path = root / "contours_raster.tif"
            glb_path = root / "mesh.glb"

            dem = np.linspace(100.0, 130.0, 16 * 16, dtype=np.float32).reshape(16, 16)
            with rasterio.open(
                dem_path, "w", driver="GTiff", height=16, width=16, count=1,
                dtype="float32", nodata=-9999.0, crs="EPSG:32720",
                transform=from_origin(500000.0, 7500000.0, 4.0, 4.0),
            ) as dst:
                dst.write(dem, 1)

            # High-res (64x64) sparse contour-like overlay over a 16x16 terrain grid
            ov = np.full((64, 64), -9999.0, dtype=np.float32)
            ov[32, :] = 1.0
            with rasterio.open(
                ov_path, "w", driver="GTiff", height=64, width=64, count=1,
                dtype="float32", nodata=-9999.0, crs="EPSG:32720",
                transform=from_origin(500000.0, 7500000.0, 1.0, 1.0),
            ) as dst:
                dst.write(ov, 1)

            ov_path.with_suffix(".qml").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<qgis version="3.34.0">
  <pipe>
    <rasterrenderer type="paletted" band="1">
      <colorPalette>
        <paletteEntry value="1" color="#ff0000" label="Major contour"/>
      </colorPalette>
    </rasterrenderer>
  </pipe>
</qgis>""",
                encoding="utf-8",
            )

            scene_base = build_terrain_mesh_scene(dem_path, max_grid_dim=16, color_mode="hillshade")
            scene_ov = build_terrain_mesh_scene(
                dem_path, overlay_path=ov_path, max_grid_dim=16, color_mode="hillshade"
            )

            self.assertIsNotNone(scene_ov.overlay_rgba)
            self.assertIsNotNone(scene_ov.terrain_uv)
            assert scene_ov.overlay_rgba is not None
            self.assertEqual(scene_ov.overlay_rgba.shape, (64, 64, 4))

            # Contour row (row 32) must be pure QML red (#ff0000) with alpha=255
            row32 = scene_ov.overlay_rgba[32]
            self.assertTrue(np.all(row32[:, 0] == 255))
            self.assertTrue(np.all(row32[:, 1] == 0))
            self.assertTrue(np.all(row32[:, 2] == 0))
            self.assertTrue(np.all(row32[:, 3] == 255))

            # NODATA background (row 0) must be transparent (alpha=0) and base vertex colors preserved
            self.assertTrue(np.all(scene_ov.overlay_rgba[0, :, 3] == 0))
            self.assertTrue(np.allclose(scene_ov.terrain_colors, scene_base.terrain_colors, atol=1e-4))

            # GLB roundtrip preserves high-res overlay texture & UVs
            write_glb(scene_ov, glb_path)
            loaded = read_glb(glb_path)
            self.assertIsNotNone(loaded.overlay_rgba)
            self.assertIsNotNone(loaded.terrain_uv)
            assert loaded.overlay_rgba is not None and loaded.terrain_uv is not None
            self.assertEqual(loaded.overlay_rgba.shape, (64, 64, 4))
            self.assertTrue(np.array_equal(loaded.overlay_rgba, scene_ov.overlay_rgba))
            self.assertTrue(np.allclose(loaded.terrain_uv, scene_ov.terrain_uv, atol=1e-5))

    def test_coarse_dem_with_highres_orthomosaic_upsamples_smoothly_and_preserves_edges(self) -> None:
        import rasterio
        from rasterio.transform import from_origin
        from lynceus.processing.raster.mesh_3d import build_terrain_mesh_scene

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dem_path = root / "coarse_dem_30m.tif"
            ortho_path = root / "ortho_1m.tif"

            # 20x20 coarse 30m DEM (600x600 m extent) clipped to a slanted diamond AOI
            # so corners are NoData (-9999.0), mimicking Copernicus DEM GLO-30 clipped to AOI.
            yy, xx = np.mgrid[0:20, 0:20]
            cx_c, cy_c = (xx + 0.5) * 30.0, (yy + 0.5) * 30.0
            inside_dem = (np.abs(cx_c - 300.0) + np.abs(cy_c - 300.0)) <= 270.0
            dem = np.where(
                inside_dem,
                500.0 + 0.08 * cx_c + 0.05 * cy_c,
                -9999.0,
            ).astype(np.float32)
            with rasterio.open(
                dem_path, "w", driver="GTiff", height=20, width=20, count=1,
                dtype="float32", nodata=-9999.0, crs="EPSG:32720",
                transform=from_origin(500000.0, 7500600.0, 30.0, 30.0),
            ) as dst:
                dst.write(dem, 1)

            # 600x600 1m RGB uint8 orthomosaic covering exact AOI (nodata=0)
            oy, ox = np.mgrid[0:600, 0:600]
            inside_ov = (np.abs((ox + 0.5) - 300.0) + np.abs((oy + 0.5) - 300.0)) <= 270.0
            ortho = np.zeros((3, 600, 600), dtype=np.uint8)
            ortho[0, inside_ov] = 60
            ortho[1, inside_ov] = 170
            ortho[2, inside_ov] = 85
            with rasterio.open(
                ortho_path, "w", driver="GTiff", height=600, width=600, count=3,
                dtype="uint8", nodata=0, crs="EPSG:32720",
                transform=from_origin(500000.0, 7500600.0, 1.0, 1.0),
            ) as dst:
                dst.write(ortho)

            scene = build_terrain_mesh_scene(
                dem_path,
                overlay_path=ortho_path,
                max_grid_dim=256,
                color_mode="elevation",
            )
            # Coarse 20x20 elevation mesh must upsample smoothly to 256x256
            self.assertEqual(scene.grid_shape, (256, 256))
            self.assertIsNotNone(scene.overlay_rgba)
            assert scene.overlay_rgba is not None
            self.assertEqual(scene.overlay_rgba.shape, (600, 600, 4))
            # Inside diamond must have crisp RGB overlay with alpha=255; far corner alpha=0
            self.assertEqual(int(scene.overlay_rgba[300, 300, 1]), 170)
            self.assertEqual(int(scene.overlay_rgba[300, 300, 3]), 255)
            self.assertEqual(int(scene.overlay_rgba[5, 5, 3]), 0)
            # Upsampled elevations stay bounded without bicubic overshoot spikes
            self.assertGreaterEqual(scene.z_min, 510.0)
            self.assertLessEqual(scene.z_max, 580.0)


if __name__ == "__main__":
    unittest.main()
