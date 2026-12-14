# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for Beta 7 features: min AOI coverage, QGIS layer order, and LiDAR interop nodes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np
import rasterio
from rasterio.transform import Affine


class Beta7InteropTests(unittest.TestCase):
    def test_raster_to_point_cloud_with_rgb_and_merge(self) -> None:
        from lynceus.nodes.lidar.clean.merge_point_clouds import barrier_merge_point_clouds
        from lynceus.nodes.lidar.source.raster_to_point_cloud import (
            barrier_raster_to_point_cloud,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dem = root / "dem.tif"
            rgb = root / "rgb.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(1.0, -1.0)
            elev = np.full((6, 6), 120.0, dtype=np.float32)
            elev[0, 0] = -9999.0
            with rasterio.open(
                dem, "w", driver="GTiff", height=6, width=6, count=1,
                dtype="float32", crs="EPSG:32720", transform=tr, nodata=-9999.0,
            ) as ds:
                ds.write(elev, 1)

            rgb_arr = np.full((3, 6, 6), 128, dtype=np.uint8)
            with rasterio.open(
                rgb, "w", driver="GTiff", height=6, width=6, count=3,
                dtype="uint8", crs="EPSG:32720", transform=tr,
            ) as ds:
                ds.write(rgb_arr)

            out1 = barrier_raster_to_point_cloud({
                "session_dir": str(root / "s1"),
                "in0_path": str(dem),
                "in1_path": str(rgb),
            })
            self.assertEqual(out1["point_count"], 35)
            with laspy.open(out1["file"]) as reader:
                pts = reader.read()
                self.assertEqual(len(pts), 35)
                self.assertTrue("red" in pts.point_format.dimension_names)

            out2 = barrier_raster_to_point_cloud({
                "session_dir": str(root / "s2"),
                "in0_path": str(dem),
            })

            merged = barrier_merge_point_clouds({
                "session_dir": str(root / "s_merge"),
                "in0_path": out1["file"],
                "in1_path": out2["file"],
            })
            self.assertEqual(merged["point_count"], 70)

    def test_sample_multiple_rasters_to_point_cloud(self) -> None:
        from lynceus.nodes.lidar.clean.sample_raster_to_cloud import (
            tile_sample_raster_to_cloud,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            laz_in = root / "tile.laz"
            hdr = laspy.LasHeader(version="1.4", point_format=0)
            hdr.scales = np.array([0.001, 0.001, 0.001])
            hdr.offsets = np.array([350000.0, 7389990.0, 0.0])
            hdr.add_extra_dim(laspy.ExtraBytesParams(name="prior_attr", type=np.float32))
            rec = laspy.ScaleAwarePointRecord.zeros(4, point_format=hdr.point_format, scales=hdr.scales, offsets=hdr.offsets)
            rec.x = np.array([350005.0, 350015.0, 350025.0, 350035.0])
            rec.y = np.array([7389995.0, 7389995.0, 7389995.0, 7389995.0])
            rec.z = np.array([10.0, 12.0, 14.0, 16.0])
            rec["prior_attr"] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            with laspy.open(str(laz_in), mode="w", header=hdr) as w:
                w.write_points(rec)

            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0)
            r1 = root / "ndvi.tif"
            r2 = root / "fwi.tif"
            with rasterio.open(r1, "w", driver="GTiff", height=2, width=4, count=1, dtype="float32", transform=tr) as ds:
                ds.write(np.full((2, 4), 0.75, dtype=np.float32), 1)
            with rasterio.open(r2, "w", driver="GTiff", height=2, width=4, count=1, dtype="float32", transform=tr) as ds:
                ds.write(np.full((2, 4), 22.5, dtype=np.float32), 1)

            out = tile_sample_raster_to_cloud(
                {"tile_id": "tile_0001", "file": str(laz_in)},
                {
                    "session_dir": str(root / "sess"),
                    "in1_path": str(r1),
                    "in2_path": str(r2),
                    "custom_names": "ndvi, fwi",
                },
            )
            self.assertEqual(out["sampled_dimensions"], ["ndvi", "fwi"])
            with laspy.open(out["file"]) as reader:
                pts = reader.read()
                self.assertAlmostEqual(float(pts["ndvi"][0]), 0.75, places=3)
                self.assertAlmostEqual(float(pts["fwi"][0]), 22.5, places=3)

            # Unlimited inputs (> 8): inject 12 rasters in a single node call
            many_ctx: dict = {
                "session_dir": str(root / "sess_many"),
                "custom_names": ", ".join(f"idx_{i}" for i in range(1, 13)),
            }
            for i in range(1, 13):
                many_ctx[f"in{i}_path"] = str(r1 if i % 2 else r2)
            out_many = tile_sample_raster_to_cloud(
                {"tile_id": "tile_0001", "file": str(laz_in)},
                many_ctx,
            )
            self.assertEqual(len(out_many["sampled_dimensions"]), 12)

    def test_raster_aoi_coverage_mask_filters_sparse_edge_cells(self) -> None:
        from lynceus.processing.imagery import _raster_aoi_coverage_mask

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "chm.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(1.0, -1.0)
            arr = np.full((10, 20), -9999.0, dtype=np.float32)
            # Left 10x10 block: 20% valid; right 10x10 block: 80% valid
            arr[0:2, 0:10] = 5.0
            arr[0:8, 10:20] = 5.0
            with rasterio.open(
                tif, "w", driver="GTiff", height=10, width=20, count=1,
                dtype="float32", crs="EPSG:32720", transform=tr, nodata=-9999.0,
            ) as ds:
                ds.write(arr, 1)

            dst_tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0)
            mask = _raster_aoi_coverage_mask(str(tif), dst_tr, (1, 2), "EPSG:32720", 50.0)
            self.assertIsNotNone(mask)
            self.assertEqual(int(mask[0, 0]), 0)
            self.assertEqual(int(mask[0, 1]), 1)

    def test_qgis_carto_sort_orders_vectors_above_thematic_above_backdrops(self) -> None:
        from lynceus.processing.products import OutputProduct
        from lynceus.processing.qgis_project import _Layer, _carto_sort_key

        dummy = OutputProduct(name="x", path="x", viewer="raster", payload_key="x", iid="x", node_name="x")
        ortho = _Layer(dummy, "ortho.tif", "ortho.tif", "1", "Basemap Orthomosaic", (), "gdal", "Imagery")
        chm = _Layer(dummy, "chm.tif", "chm.tif", "2", "CHM", (), "gdal", "CHM")
        vec = _Layer(dummy, "vec.gpkg", "vec.gpkg", "3", "Polygons", (), "ogr", "Vector", geometry="Polygon")
        ordered = sorted([ortho, chm, vec], key=_carto_sort_key)
        self.assertEqual([l.name for l in ordered], ["Polygons", "CHM", "Basemap Orthomosaic"])

    def test_canvas_connect_23_selected_nodes_to_sample_raster_input(self) -> None:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF
        from PySide6.QtWidgets import QApplication
        from lynceus.plugins.registry import manager
        from lynceus.ui.nodes.canvas import NodeCanvasView

        manager.discover()
        app = QApplication.instance() or QApplication([])
        _ = app
        canvas = NodeCanvasView()
        try:
            target = canvas.add_node("lynceus.nodes.lidar.clean.sample_raster_to_cloud", QPointF(400.0, 200.0))
            src_nodes = [
                canvas.add_node("lynceus.nodes.raster.ops.vegetation_index", QPointF(0.0, float(i * 40)))
                for i in range(23)
            ]
            target.setSelected(False)
            for n in src_nodes:
                n.setSelected(True)
            raster_in = target.inputs()[1]
            count = canvas.connect_selected_to_input(raster_in)
            self.assertEqual(count, 23)
            # 1 Point Cloud + 23 connected rasters + 1 trailing empty dynamic slot = 25 inputs
            self.assertEqual(len(target.inputs()), 25)
        finally:
            canvas.deleteLater()

    def test_group_expose_23_selected_nodes_as_outputs(self) -> None:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF
        from PySide6.QtWidgets import QApplication
        from lynceus.plugins.registry import manager
        from lynceus.ui.nodes import canvas_groups
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        manager.discover()
        app = QApplication.instance() or QApplication([])
        _ = app
        canvas = NodeCanvasView()
        try:
            anchor = canvas.add_node("lynceus.nodes.raster.ops.vegetation_index", QPointF(0.0, 0.0))
            anchor.setSelected(True)
            canvas.group_selected()
            grp = next(n for n in canvas._node_items if isinstance(n, GroupNodeItem))
            canvas_groups.enter_group(canvas, grp)
            try:
                new_nodes = [
                    canvas.add_node("lynceus.nodes.raster.ops.vegetation_index", QPointF(0.0, float((i + 1) * 40)))
                    for i in range(22)
                ]
                for n in new_nodes:
                    n.setSelected(True)
                exposed = canvas_groups.expose_selected_as_group_outputs(canvas)
                self.assertEqual(exposed, 22)
                # Calling again on already-exposed nodes should not duplicate ports
                self.assertEqual(canvas_groups.expose_selected_as_group_outputs(canvas), 0)
            finally:
                canvas_groups.exit_to_level(canvas, 0)
            grp_after = next(n for n in canvas._node_items if isinstance(n, GroupNodeItem))
            self.assertEqual(len(grp_after.outputs()), 23)
        finally:
            canvas.deleteLater()

    def test_viewer_loader_reads_extra_scalars_and_colors_them(self) -> None:
        from lynceus.nodes.lidar.clean.sample_raster_to_cloud import (
            tile_sample_raster_to_cloud,
        )
        from lynceus.ui.viewers.point_cloud_loader import (
            _PointCloudLoader,
            _interleaved_points,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            laz_in = root / "in.laz"
            hdr = laspy.LasHeader(version="1.4", point_format=0)
            hdr.scales = np.array([0.001, 0.001, 0.001])
            hdr.offsets = np.array([350000.0, 7389990.0, 0.0])
            rec = laspy.ScaleAwarePointRecord.zeros(4, point_format=hdr.point_format, scales=hdr.scales, offsets=hdr.offsets)
            rec.x = np.array([350005.0, 350015.0, 350025.0, 350035.0])
            rec.y = np.array([7389995.0, 7389995.0, 7389995.0, 7389995.0])
            rec.z = np.array([10.0, 12.0, 14.0, 16.0])
            with laspy.open(str(laz_in), mode="w", header=hdr) as w:
                w.write_points(rec)

            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0)
            r1 = root / "ndvi.tif"
            arr = np.array([[0.1, 0.5, 0.9, -9999.0]], dtype=np.float32)
            with rasterio.open(r1, "w", driver="GTiff", height=1, width=4, count=1, dtype="float32", nodata=-9999.0, transform=tr) as ds:
                ds.write(arr, 1)

            sampled = tile_sample_raster_to_cloud(
                {"tile_id": "t1", "file": str(laz_in)},
                {"session_dir": str(root / "sess"), "in1_path": str(r1)},
            )
            import threading
            loader = _PointCloudLoader([{"file": sampled["file"]}])
            pos, _rgb, _cls, _ord = loader.run(threading.Event())
            self.assertIn("ndvi", loader.extra_scalars)
            ndvi_vals = loader.extra_scalars["ndvi"]
            self.assertEqual(ndvi_vals.shape[0], pos.shape[0])
            vbo = _interleaved_points(pos, None, None, "scalar:ndvi", scalar_values=ndvi_vals)
            self.assertEqual(vbo.shape, (4, 6))
            # NoData point (-9999.0) gets neutral grey (0.28, 0.30, 0.34)
            nd_idx = int(np.argmin(ndvi_vals))
            self.assertAlmostEqual(float(vbo[nd_idx, 3]), 0.28, places=2)
            # High NDVI (0.9 -> top QML NDVI stop #00441b: G=0x44/255=0.267 > R=0.0)
            hi_idx = int(np.argmax(ndvi_vals))
            self.assertGreater(float(vbo[hi_idx, 4]), float(vbo[hi_idx, 3]))


if __name__ == "__main__":
    unittest.main()
