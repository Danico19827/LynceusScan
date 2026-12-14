# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for Colorize Point Cloud: reflectance auto-stretch & 1-band QML coloring."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine


class ColorizeCloudTests(unittest.TestCase):
    def test_uint16_reflectance_sentinel_auto_stretches_and_resolves_rgb(self) -> None:
        from lynceus.nodes.lidar.clean.colorize_cloud import _sample_rgb_orthomosaic

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "s2.tif"
            # Band 1=blue, 2=green, 3=red (uint16 scaled reflectance ~200..1200)
            b = np.full((8, 8), 250, dtype=np.uint16)
            g = np.full((8, 8), 600, dtype=np.uint16)
            r = np.full((8, 8), 1100, dtype=np.uint16)
            r[0, 0] = 200
            with rasterio.open(
                tif,
                "w",
                driver="GTiff",
                height=8,
                width=8,
                count=3,
                dtype="uint16",
                crs="EPSG:32720",
                transform=Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0),
            ) as ds:
                ds.write(b, 1)
                ds.write(g, 2)
                ds.write(r, 3)
                ds.set_band_description(1, "blue")
                ds.set_band_description(2, "green")
                ds.set_band_description(3, "red")
                ds.update_tags(scale_factor="0.0001")

            xs = np.array([350045.0, 350055.0])
            ys = np.array([7389955.0, 7389955.0])
            rgb_u16, hit = _sample_rgb_orthomosaic(
                xs, ys, str(tif), "EPSG:32720", (1, 2, 3), "nearest", "auto"
            )
            self.assertTrue(hit.all())
            # Red (band 3, val 1100) should be stretched bright (> 30000), not raw 1100!
            self.assertGreater(int(rgb_u16[0, 0]), 30000)

    def test_single_band_raster_uses_qml_colormap(self) -> None:
        from lynceus.nodes.lidar.clean.colorize_cloud import _sample_rgb_orthomosaic
        from lynceus.processing.qml_style import generate_qml

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "ndvi.tif"
            arr = np.linspace(-0.2, 0.9, 64, dtype=np.float32).reshape((8, 8))
            with rasterio.open(
                tif,
                "w",
                driver="GTiff",
                height=8,
                width=8,
                count=1,
                dtype="float32",
                crs="EPSG:32720",
                transform=Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0),
            ) as ds:
                ds.write(arr, 1)
            generate_qml(str(tif), ramp_key="ndvi")

            xs = np.array([350015.0, 350065.0])
            ys = np.array([7389985.0, 7389935.0])
            rgb_u16, hit = _sample_rgb_orthomosaic(
                xs, ys, str(tif), "EPSG:32720", (1, 2, 3), "nearest", "auto"
            )
            self.assertTrue(hit.all())
            # High NDVI point should be strongly greenish (G > R and G > B).
            self.assertGreater(int(rgb_u16[1, 1]), int(rgb_u16[0, 1]))

    def test_cross_crs_affine_fast_path_and_1m_points_speed(self) -> None:
        import time
        from lynceus.nodes.lidar.clean.colorize_cloud import _sample_rgb_orthomosaic

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "ortho_3857.tif"
            # EPSG:3857 uint8 RGB orthomosaic around Yuto (-23.588, -64.508)
            # In EPSG:3857: ~(-7181000, -2703000)
            arr = np.full((3, 64, 64), 120, dtype=np.uint8)
            arr[1] = 200
            with rasterio.open(
                tif,
                "w",
                driver="GTiff",
                height=64,
                width=64,
                count=3,
                dtype="uint8",
                crs="EPSG:3857",
                transform=Affine.translation(-7182000.0, -2702000.0) * Affine.scale(30.0, -30.0),
            ) as ds:
                ds.write(arr)

            rng = np.random.default_rng(42)
            xs = 346000.0 + rng.uniform(0.0, 400.0, size=1_000_000)
            ys = 7390000.0 + rng.uniform(0.0, 400.0, size=1_000_000)
            t0 = time.perf_counter()
            rgb_u16, hit = _sample_rgb_orthomosaic(
                xs, ys, str(tif), "EPSG:32720", (1, 2, 3), "nearest", "auto"
            )
            elapsed = time.perf_counter() - t0
            self.assertTrue(hit.all())
            self.assertEqual(int(rgb_u16[1, 0]), 200 * 257)
            self.assertLess(elapsed, 2.0)

    def test_notice_tray_groups_per_tile_orthomosaic_warnings(self) -> None:
        from PySide6.QtWidgets import QApplication, QGraphicsView
        from lynceus.ui.nodes.notice_tray import _NoticeTray

        _ = QApplication.instance() or QApplication([])
        host = QGraphicsView()
        host._position_notice_tray = lambda: None
        tray = _NoticeTray(host)
        try:
            for r in range(1, 11):
                tray.add_notice(
                    f"3541b1d4_c0009_r{r:04d}: {1000 * r} point(s) fell outside orthomosaic coverage or on NoData.",
                    "warning",
                )
            self.assertEqual(len(tray._rows), 1)
            row_text = tray._rows[0].text()
            self.assertIn("10 occurrence(s)", row_text)
            self.assertNotIn("3541b1d4_c0009_r0001", row_text)
        finally:
            tray.close()

    def test_gallery_deduplicates_live_sources_and_uses_clean_names(self) -> None:
        from PySide6.QtWidgets import QApplication
        from lynceus.processing.products import OutputProduct, display_labels, flatten_outputs
        from lynceus.ui.nodes.canvas import NodeCanvasView

        _ = QApplication.instance() or QApplication([])

        # 1. display_labels must never return "." on identical colliding paths
        labels = display_labels(
            ["cloud.laz", "cloud.laz"],
            [r"C:\tmp\cloud.laz", r"C:\tmp\cloud.laz"],
            ["a1", "a2"],
        )
        self.assertNotIn(".", labels)

        # 2. _emit_gallery deduplicates identical live source entries
        canvas = NodeCanvasView()
        emitted: list[list[OutputProduct]] = []
        canvas.outputs_updated.connect(emitted.append)
        try:
            src_prod = OutputProduct(
                iid="src1",
                node_name="Load LAS/LAZ",
                name="cloud.laz",
                viewer="point_cloud",
                path=r"C:\tmp\cloud.laz",
                payload_key="source",
            )
            canvas._live_products["b1"] = [src_prod]
            canvas._live_products["b2"] = [src_prod]
            canvas._live_products["b3"] = [src_prod]
            canvas._emit_gallery()
            self.assertEqual(len(emitted[-1]), 1)
        finally:
            canvas.deleteLater()

        # 3. Spectral Index and RGB Composite clean display names + custom node label
        with tempfile.TemporaryDirectory() as tmp:
            vi_tif = Path(tmp) / "vegetation_index.tif"
            vi_tif.write_bytes(b"fake")
            prods = flatten_outputs(
                {
                    "n1": {
                        "file": str(vi_tif),
                        "kind": "Spectral Index",
                        "index": "ndvi",
                        "display_name": "NDVI (Spectral Index)",
                    }
                },
                {"n1": "Spectral Index"},
                custom_labels={"n1": "Post-Fire"},
            )
            self.assertEqual(prods[0].name, "Post-Fire · NDVI (Spectral Index)")

    def test_tile_task_waits_for_input_raster_barrier_merge(self) -> None:
        from lynceus.processing.steps import _tile_task_deps, effective_node_caps

        def _caps_of(iid: str):
            if iid == "in_ras":
                mod = "lynceus.nodes.raster.input_raster"
            else:
                mod = "lynceus.nodes.lidar.clean.denormalize_heights"
            return mod, effective_node_caps(mod, {})

        deps = _tile_task_deps(
            [("in_ras", "denorm", "raster", "raster")],
            "tile_0001",
            _caps_of,
        )
        self.assertIn("in_ras|merge", deps)

    def test_generate_chm_below_min_nodata_discard(self) -> None:
        from lynceus.nodes.lidar.terrain.generate_chm import barrier_generate_chm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dtm = root / "dtm_mosaic.tif"
            dsm = root / "dsm_mosaic.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(1.0, -1.0)
            dtm_arr = np.full((8, 8), 100.0, dtype=np.float32)
            dsm_arr = np.full((8, 8), 100.5, dtype=np.float32)  # 0.5 m low grass
            dsm_arr[0:4, 0:4] = 105.0  # 5.0 m tree canopy
            for p, a in ((dtm, dtm_arr), (dsm, dsm_arr)):
                with rasterio.open(
                    p, "w", driver="GTiff", height=8, width=8, count=1,
                    dtype="float32", crs="EPSG:32720", transform=tr, nodata=-9999.0,
                ) as ds:
                    ds.write(a, 1)

            out = barrier_generate_chm({
                "session_dir": str(root / "sess"),
                "dtm_mosaic_path": str(dtm),
                "dsm_mosaic_path": str(dsm),
                "smooth_enabled": False,
                "min_height_m": 2.0,
                "below_min_policy": "nodata",
            })
            with rasterio.open(out["file"]) as ds:
                res = ds.read(1)
                self.assertAlmostEqual(float(res[0, 0]), 5.0, places=3)
                self.assertEqual(float(res[7, 7]), -9999.0)

    def test_resolve_stac_aoi_extracts_valid_clip_geoms_from_masked_raster(self) -> None:
        from lynceus.processing.imagery import _resolve_stac_aoi

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "masked_chm.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0)
            arr = np.full((10, 10), -9999.0, dtype=np.float32)
            # Valid canopy patch only in rows 2..6, cols 3..7 (40x40 m inside 100x100 m grid)
            arr[2:6, 3:7] = 8.5
            with rasterio.open(
                tif, "w", driver="GTiff", height=10, width=10, count=1,
                dtype="float32", crs="EPSG:32720", transform=tr, nodata=-9999.0,
            ) as ds:
                ds.write(arr, 1)

            _bbox, chosen_crs, native_bounds, clip_geoms = _resolve_stac_aoi(
                {"in0_path": str(tif), "in0_type": "raster"}
            )
            self.assertEqual(chosen_crs, "EPSG:32720")
            self.assertIsNotNone(clip_geoms)
            self.assertTrue(len(clip_geoms) >= 1)
            # Native bounds should tighten to the 40x40 m valid patch, not the 100x100 m NoData frame
            self.assertAlmostEqual(native_bounds[0], 350030.0, places=2)
            self.assertAlmostEqual(native_bounds[2], 350070.0, places=2)

    def test_resolve_stac_aoi_ignores_dilated_overviews_on_narrow_road(self) -> None:
        from rasterio.enums import Resampling as RioResampling
        import shapely
        from lynceus.processing.imagery import _resolve_stac_aoi

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "chm_with_road.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(1.0, -1.0)
            arr = np.full((2200, 2200), 6.0, dtype=np.float32)
            # 6 m wide NoData road down the middle (cols 1097..1103)
            arr[:, 1097:1103] = -9999.0
            with rasterio.open(
                tif, "w", driver="GTiff", height=2200, width=2200, count=1,
                dtype="float32", crs="EPSG:32720", transform=tr, nodata=-9999.0,
                tiled=True, blockxsize=256, blockysize=256,
            ) as ds:
                ds.write(arr, 1)
                ds.build_overviews([2, 4, 8], RioResampling.average)

            _bbox, _crs, _nb, clip_geoms = _resolve_stac_aoi(
                {"in0_path": str(tif), "in0_type": "raster"}
            )
            self.assertIsNotNone(clip_geoms)
            union = shapely.unary_union(clip_geoms)
            # Road centerline x = 351100.0 must remain outside the clipped polygons
            road_pt = shapely.Point(351100.0, 7388900.0)
            self.assertFalse(union.contains(road_pt))


if __name__ == "__main__":
    unittest.main()
