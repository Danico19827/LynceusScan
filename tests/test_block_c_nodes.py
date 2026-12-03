# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Offline unit & end-to-end tests for Bloque C nodes and operators.

Covers:
1. Five new Terrain Derivative operators & variants (multidirectional_hillshade,
   tri, tpi, roughness, curvature)
2. Reproject / Resample Raster strategy family (CRS warp, resample, ref grid)
3. Reclassify Raster (range table, open bounds, unmatched policies, discrete QML)
4. Raster Difference (streaming A - B, WarpedVRT alignment, cut/fill volume CSV)
5. Point Density Raster (LAS all/first/ground returns, withheld exclusion, pts/m2)
6. Export Vector (GPKG/GeoJSON/SHP/FGB/DXF 3D lift + Single-PROJ lazy import)
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from affine import Affine

from lynceus.nodes.ports import PortType
from lynceus.plugins.registry import manager
from lynceus.processing.raster import (
    curvature_from_dem,
    multidirectional_hillshade_from_dem,
    read_geotiff,
    roughness_from_dem,
    tpi_from_dem,
    tri_from_dem,
)


def _north_up_plane(gx: float, gy: float, n: int = 10, cell: float = 1.0):
    xs = np.arange(n) * cell + cell / 2.0
    ys = (n - 1 - np.arange(n)) * cell + cell / 2.0
    xx, yy = np.meshgrid(xs, ys)
    return (gx * xx + gy * yy).astype(np.float64), cell, cell


def _write_float_raster(
    path: Path,
    arr: np.ndarray,
    *,
    transform: Affine = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 6000010.0),
    crs: str | None = "EPSG:32719",
    nodata: float = -9999.0,
    descriptions: tuple[str, ...] = (),
) -> Path:
    import rasterio

    data = np.asarray(arr)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    count, h, w = data.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=count,
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)
        for i, desc in enumerate(descriptions, start=1):
            if i <= count and desc:
                dst.set_band_description(i, desc)
    return path


class TerrainDerivativeCExtensionTests(unittest.TestCase):
    def test_multidirectional_hillshade_flat_and_range(self) -> None:
        flat = np.full((10, 10), 100.0)
        got = multidirectional_hillshade_from_dem(flat, 1.0, 1.0, altitude_deg=30.0)
        want = 255.0 * math.cos(math.radians(60.0))
        self.assertTrue(bool(np.allclose(got[1:-1, 1:-1], want, atol=1e-6)))

        dem, dx, dy = _north_up_plane(1.5, -2.0, n=12)
        shaded = multidirectional_hillshade_from_dem(dem, dx, dy, altitude_deg=30.0)
        core = shaded[1:-1, 1:-1]
        self.assertTrue(bool((core >= 0.0).all() and (core <= 255.0).all()))

    def test_tri_exact_on_tilted_plane(self) -> None:
        flat = np.full((8, 8), 50.0)
        self.assertTrue(bool((tri_from_dem(flat, 1.0, 1.0)[1:-1, 1:-1] == 0.0).all()))

        gx, gy, c = 2.0, 3.0, 1.0
        dem, dx, dy = _north_up_plane(gx, gy, n=10, cell=c)
        got = tri_from_dem(dem, dx, dy)
        # Sum of 8 neighbor squared diffs on planar z = gx*x + gy*y:
        # 2*(gx*c)^2 + 2*(gy*c)^2 + 2*((gx+gy)*c)^2 + 2*((gx-gy)*c)^2 = 6*(gx^2 + gy^2)*c^2
        want = math.sqrt(6.0 * (gx * gx + gy * gy) * c * c)
        self.assertTrue(bool(np.allclose(got[1:-1, 1:-1], want, atol=1e-6)))

    def test_tpi_plane_peak_and_pit(self) -> None:
        dem, dx, dy = _north_up_plane(1.5, -2.5, n=10)
        plane_tpi = tpi_from_dem(dem, dx, dy)
        self.assertTrue(bool(np.allclose(plane_tpi[1:-1, 1:-1], 0.0, atol=1e-9)))

        spike = np.full((9, 9), 10.0)
        spike[4, 4] = 18.0
        got_peak = tpi_from_dem(spike, 1.0, 1.0)
        self.assertAlmostEqual(float(got_peak[4, 4]), 8.0, places=9)
        self.assertAlmostEqual(float(got_peak[4, 3]), -1.0, places=9)

        spike[4, 4] = 2.0
        got_pit = tpi_from_dem(spike, 1.0, 1.0)
        self.assertAlmostEqual(float(got_pit[4, 4]), -8.0, places=9)
        self.assertAlmostEqual(float(got_pit[4, 3]), 1.0, places=9)

    def test_roughness_flat_and_plane(self) -> None:
        gx, gy, c = 2.0, -3.0, 1.0
        dem, dx, dy = _north_up_plane(gx, gy, n=10, cell=c)
        got = roughness_from_dem(dem, dx, dy)
        want = 2.0 * (abs(gx) * c + abs(gy) * c)
        self.assertTrue(bool(np.allclose(got[1:-1, 1:-1], want, atol=1e-6)))

    def test_curvature_total_profile_plan_and_validation(self) -> None:
        plane, dx, dy = _north_up_plane(2.0, -1.0, n=10)
        for kind in ("total", "profile", "plan"):
            got = curvature_from_dem(plane, dx, dy, curvature_type=kind)
            self.assertTrue(bool(np.allclose(got[1:-1, 1:-1], 0.0, atol=1e-9)))

        xs = np.arange(-5, 6, dtype=np.float64)
        xx, yy = np.meshgrid(xs, xs)
        dome = -(xx * xx + yy * yy)  # convex dome: D=-1, E=-1, F=0 -> total=+4
        # Point along positive x-axis (row 5 -> y=0, col 8 -> x=3): G=-6, H=0
        c_total = curvature_from_dem(dome, 1.0, 1.0, curvature_type="total")
        c_prof = curvature_from_dem(dome, 1.0, 1.0, curvature_type="profile")
        c_plan = curvature_from_dem(dome, 1.0, 1.0, curvature_type="plan")
        self.assertAlmostEqual(float(c_total[5, 8]), 4.0, places=6)
        self.assertAlmostEqual(float(c_prof[5, 8]), 2.0, places=6)
        self.assertAlmostEqual(float(c_plan[5, 8]), 2.0, places=6)
        self.assertAlmostEqual(
            float(c_prof[4, 7] + c_plan[4, 7]), float(c_total[4, 7]), places=6
        )

        bowl = xx * xx + yy * yy
        self.assertAlmostEqual(
            float(curvature_from_dem(bowl, 1.0, 1.0, curvature_type="total")[5, 8]),
            -4.0,
            places=6,
        )

        with self.assertRaises(ValueError):
            curvature_from_dem(dome, 1.0, 1.0, curvature_type="bad_type")

    def test_new_terrain_barriers_end_to_end(self) -> None:
        from lynceus.nodes.raster.ops.terrain_derivative_curvature import (
            barrier_terrain_curvature,
        )
        from lynceus.nodes.raster.ops.terrain_derivative_multidirectional_hillshade import (
            barrier_terrain_multidirectional_hillshade,
        )
        from lynceus.nodes.raster.ops.terrain_derivative_roughness import (
            barrier_terrain_roughness,
        )
        from lynceus.nodes.raster.ops.terrain_derivative_tpi import (
            barrier_terrain_tpi,
        )
        from lynceus.nodes.raster.ops.terrain_derivative_tri import (
            barrier_terrain_tri,
        )

        xs = np.arange(-5, 6, dtype=np.float32)
        xx, yy = np.meshgrid(xs, xs)
        dome = (100.0 - 0.1 * (xx * xx + yy * yy)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dtm = _write_float_raster(root / "dtm.tif", dome, crs="EPSG:32719")
            jobs = (
                (barrier_terrain_multidirectional_hillshade, "multidirectional_hillshade.tif", {}),
                (barrier_terrain_tri, "tri.tif", {}),
                (barrier_terrain_tpi, "tpi.tif", {}),
                (barrier_terrain_roughness, "roughness.tif", {}),
                (barrier_terrain_curvature, "curvature.tif", {"curvature_type": "profile"}),
            )
            for idx, (fn, name, extra) in enumerate(jobs):
                with self.subTest(product=name):
                    session = root / f"s{idx}"
                    session.mkdir()
                    out = fn(
                        {"session_dir": str(session), "dtm_mosaic_path": str(dtm), **extra}
                    )
                    self.assertEqual(Path(out["file"]).name, name)
                    self.assertTrue(Path(out["file"]).is_file())
                    arr, _, _ = read_geotiff(out["file"])
                    core = arr[1:-1, 1:-1]
                    self.assertTrue(bool((core != -9999.0).any()))


class ReprojectResampleRasterTests(unittest.TestCase):
    def test_generic_node_discovery_and_ports(self) -> None:
        from lynceus.nodes.ports import port_metadata
        from lynceus.ui.nodes.node_item import NodeItem
        from lynceus.ui.nodes.widget_factory import _ITEM_FACTORIES

        mod_id = "lynceus.nodes.raster.ops.reproject_raster"
        manager.discover()
        self.assertEqual(manager.list_variants(mod_id), [])
        inputs, outputs = manager.load_ports(mod_id)
        self.assertEqual(len(inputs), 2)
        self.assertEqual(port_metadata(inputs[0]).type_var, "T")
        self.assertEqual(port_metadata(outputs[0]).type_var, "T")
        self.assertIs(_ITEM_FACTORIES.get(mod_id, NodeItem), NodeItem)

    def test_reproject_multiband_preserves_bands_and_sidecar(self) -> None:
        import rasterio
        from lynceus.nodes.raster.ops.reproject_raster import (
            barrier_reproject_raster,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_arr = np.stack(
                [
                    np.full((20, 20), 100.0, dtype=np.float32),
                    np.full((20, 20), 400.0, dtype=np.float32),
                    np.full((20, 20), 0.0, dtype=np.float32),
                ],
                axis=0,
            )
            src = _write_float_raster(
                root / "img.tif",
                src_arr,
                transform=Affine(10.0, 0.0, 340000.0, 0.0, -10.0, 6300000.0),
                crs="EPSG:32719",
                nodata=-9999.0,
                descriptions=("red", "nir", "qa"),
            )
            src.with_suffix(".bands.json").write_text(
                json.dumps({"sensor": "sentinel-2", "bands": {"red": 1, "nir": 2}}),
                encoding="utf-8",
            )
            session = root / "s"
            session.mkdir()

            out = barrier_reproject_raster(
                {
                    "session_dir": str(session),
                    "in0_type": "imagery",
                    "in0_path": str(src),
                    "target_crs": "EPSG:4326",
                    "resampling": "nearest",
                }
            )
            out_path = Path(out["file"])
            self.assertTrue(out_path.is_file())
            self.assertTrue(out_path.with_suffix(".bands.json").is_file())
            with rasterio.open(str(out_path)) as ds:
                self.assertEqual(ds.crs.to_epsg(), 4326)
                self.assertEqual(ds.count, 3)
                self.assertEqual(tuple(ds.descriptions), ("red", "nir", "qa"))
                b2 = ds.read(2)
                self.assertTrue(bool((b2 == 400.0).any()))

    def test_snap_to_reference_grid_matches_exact_grid(self) -> None:
        import rasterio
        from lynceus.nodes.raster.ops.reproject_raster import (
            barrier_reproject_raster,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_float_raster(
                root / "src.tif",
                np.full((20, 20), 42.0, dtype=np.float32),
                transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 6000020.0),
                crs="EPSG:32719",
            )
            ref_transform = Affine(2.0, 0.0, 500002.0, 0.0, -2.0, 6000018.0)
            ref = _write_float_raster(
                root / "ref.tif",
                np.zeros((6, 7), dtype=np.float32),
                transform=ref_transform,
                crs="EPSG:32719",
            )
            session = root / "s"
            session.mkdir()
            out = barrier_reproject_raster(
                {
                    "session_dir": str(session),
                    "in0_type": "raster",
                    "in0_path": str(src),
                    "in1_path": str(ref),
                    "snap_to_reference": True,
                }
            )
            self.assertTrue(Path(out["file"]).with_suffix(".qml").is_file())
            with rasterio.open(out["file"]) as ds:
                self.assertEqual((ds.height, ds.width), (6, 7))
                self.assertTrue(ds.transform.almost_equals(ref_transform, precision=1e-6))
                self.assertTrue(bool(np.allclose(ds.read(1), 42.0)))

    def test_reproject_fail_loud_validation(self) -> None:
        from lynceus.nodes.raster.ops.reproject_raster import (
            barrier_reproject_raster,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nocrs = _write_float_raster(
                root / "nocrs.tif",
                np.ones((4, 4), dtype=np.float32),
                crs=None,
            )
            with self.assertRaisesRegex(RuntimeError, "requires a target_crs"):
                barrier_reproject_raster(
                    {"session_dir": str(root), "in0_path": str(nocrs)}
                )
            with self.assertRaisesRegex(RuntimeError, "has no CRS"):
                barrier_reproject_raster(
                    {
                        "session_dir": str(root),
                        "in0_path": str(nocrs),
                        "target_crs": "EPSG:32719",
                    }
                )


class ReclassifyRasterTests(unittest.TestCase):
    def test_reclassify_ranges_open_bounds_unmatched_and_qml(self) -> None:
        from lynceus.nodes.raster.ops.reclassify_raster import (
            barrier_reclassify_raster,
        )
        from lynceus.processing.qml_style import read_palette_entries

        vals = np.array(
            [
                [-5.0, 0.0, 9.9, 10.0],
                [15.0, 20.0, 50.0, -9999.0],
            ],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_float_raster(root / "slope.tif", vals)
            s1 = root / "s1"
            s1.mkdir()
            out1 = barrier_reclassify_raster(
                {
                    "session_dir": str(s1),
                    "in0_path": str(src),
                    "rules": ",0,1,Negative;0,10,2,Gentle;10,20,3,Moderate;20,,4,Steep",
                    "unmatched_policy": "nodata",
                }
            )
            arr, _, _ = read_geotiff(out1["file"])
            expected = np.array(
                [[1, 2, 2, 3], [3, 4, 4, -9999]],
                dtype=np.float32,
            )
            self.assertTrue(bool(np.array_equal(arr, expected)))

            qml_path = Path(out1["file"]).with_suffix(".qml")
            self.assertTrue(qml_path.is_file())
            palette = read_palette_entries(str(qml_path))
            self.assertEqual([v for v, _, _ in palette], [1, 2, 3, 4])
            self.assertEqual([lbl for _, _, lbl in palette], ["Negative", "Gentle", "Moderate", "Steep"])

            # Bounded rules with unmatched_policy="zero"
            s2 = root / "s2"
            s2.mkdir()
            out2 = barrier_reclassify_raster(
                {
                    "session_dir": str(s2),
                    "in0_path": str(src),
                    "rules": "0,15,1,Low;15,30,2,Med",
                    "unmatched_policy": "zero",
                }
            )
            arr2, _, _ = read_geotiff(out2["file"])
            # -5 and 50 unmatched -> 0; -9999 stays -9999; 15 matches rule 2 ([15, 30])
            expected2 = np.array(
                [[0, 1, 1, 1], [2, 2, 0, -9999]],
                dtype=np.float32,
            )
            self.assertTrue(bool(np.array_equal(arr2, expected2)))
            pal2 = read_palette_entries(str(Path(out2["file"]).with_suffix(".qml")))
            self.assertIn((0, "#999999", "Unclassified"), pal2)

    def test_reclassify_fail_loud_bad_rules(self) -> None:
        from lynceus.nodes.raster.ops.reclassify_raster import (
            barrier_reclassify_raster,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_float_raster(root / "r.tif", np.ones((2, 2), dtype=np.float32))
            with self.assertRaisesRegex(RuntimeError, "min .* > max"):
                barrier_reclassify_raster(
                    {"session_dir": str(root), "in0_path": str(src), "rules": "10,5,1,Bad"}
                )
            with self.assertRaisesRegex(RuntimeError, "collides with nodata_value"):
                barrier_reclassify_raster(
                    {
                        "session_dir": str(root),
                        "in0_path": str(src),
                        "rules": "0,10,-9999,Bad",
                        "nodata_value": -9999,
                    }
                )


class RasterDifferenceTests(unittest.TestCase):
    def test_same_grid_cut_fill_volumes_and_threshold(self) -> None:
        from lynceus.nodes.raster.ops.raster_difference import (
            INPUTS,
            OUTPUTS,
            barrier_raster_difference,
        )

        self.assertEqual(len(INPUTS), 2)
        self.assertEqual(OUTPUTS, (PortType.RASTER, PortType.TABLE))

        # 2m x 2m cells -> pixel_area = 4.0 m2
        # Diffs = [[+2.0, -3.0], [+0.2, NODATA]]
        a = np.array([[12.0, 7.0], [10.2, 10.0]], dtype=np.float32)
        b = np.array([[10.0, 10.0], [10.0, -9999.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tf = Affine(2.0, 0.0, 500000.0, 0.0, -2.0, 6000004.0)
            pa = _write_float_raster(root / "a.tif", a, transform=tf)
            pb = _write_float_raster(root / "b.tif", b, transform=tf)
            session = root / "s"
            session.mkdir()

            out = barrier_raster_difference(
                {
                    "session_dir": str(session),
                    "in0_path": str(pa),
                    "in1_path": str(pb),
                    "threshold": 0.5,
                }
            )
            arr, _, _ = read_geotiff(out["file"])
            self.assertAlmostEqual(float(arr[0, 0]), 2.0, places=5)
            self.assertAlmostEqual(float(arr[0, 1]), -3.0, places=5)
            self.assertAlmostEqual(float(arr[1, 0]), 0.2, places=5)
            self.assertEqual(float(arr[1, 1]), -9999.0)

            with Path(out["csv"]).open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(int(row["valid_cells"]), 3)
            self.assertAlmostEqual(float(row["pixel_area"]), 4.0, places=5)
            self.assertEqual(row["area_units"], "m2")
            self.assertEqual(int(row["cut_cells"]), 1)
            self.assertEqual(int(row["fill_cells"]), 1)
            self.assertEqual(int(row["unchanged_cells"]), 1)
            self.assertAlmostEqual(float(row["cut_area"]), 4.0, places=5)
            self.assertAlmostEqual(float(row["fill_area"]), 4.0, places=5)
            # cut_volume = 3.0 * 4.0 = 12.0, fill_volume = 2.0 * 4.0 = 8.0, net = -4.0
            self.assertAlmostEqual(float(row["cut_volume"]), 12.0, places=5)
            self.assertAlmostEqual(float(row["fill_volume"]), 8.0, places=5)
            self.assertAlmostEqual(float(row["net_volume"]), -4.0, places=5)

    def test_cross_grid_alignment_via_vrt(self) -> None:
        from lynceus.nodes.raster.ops.raster_difference import (
            barrier_raster_difference,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pa = _write_float_raster(
                root / "a.tif",
                np.full((6, 6), 15.0, dtype=np.float32),
                transform=Affine(2.0, 0.0, 500000.0, 0.0, -2.0, 6000012.0),
            )
            # B at 1 m covering broader extent with constant 10.0 -> diff = +5.0
            pb = _write_float_raster(
                root / "b.tif",
                np.full((16, 16), 10.0, dtype=np.float32),
                transform=Affine(1.0, 0.0, 499998.0, 0.0, -1.0, 6000014.0),
            )
            session = root / "s"
            session.mkdir()
            out = barrier_raster_difference(
                {
                    "session_dir": str(session),
                    "in0_path": str(pa),
                    "in1_path": str(pb),
                    "resampling": "nearest",
                }
            )
            arr, _, _ = read_geotiff(out["file"])
            self.assertEqual(arr.shape, (6, 6))
            self.assertTrue(bool(np.allclose(arr, 5.0)))


class PointDensityRasterTests(unittest.TestCase):
    def _write_synthetic_las(self, path: Path) -> Path:
        import laspy

        hdr = laspy.LasHeader(point_format=6, version="1.4")
        hdr.offsets = np.array([500000.0, 6000000.0, 0.0])
        hdr.scales = np.array([0.001, 0.001, 0.001])
        las = laspy.LasData(hdr)
        # Tile core: [500000..500004] x [6000000..600004].
        # Cell (col=0, row=1 -> x in [500000,500002), y in [6000000,600002)):
        #   4 valid points (2 first/ground, 2 second/veg) + 1 withheld point!
        # Cell (col=1, row=0 -> x in [500002,500004), y in [6000002,600004)):
        #   2 valid points (2 first, 0 ground)
        xs = np.array([500000.5, 500000.6, 500001.2, 500001.3, 500000.9, 500002.5, 500003.1])
        ys = np.array([6000000.5, 6000000.7, 6000001.2, 6000001.4, 6000001.0, 6000002.5, 6000003.2])
        zs = np.array([10.0, 10.2, 18.0, 19.0, 99.0, 15.0, 16.0])
        ret = np.array([1, 1, 2, 2, 1, 1, 1], dtype=np.uint8)
        cls = np.array([2, 2, 5, 5, 2, 5, 5], dtype=np.uint8)
        withheld = np.array([0, 0, 0, 0, 1, 0, 0], dtype=bool)
        las.x = xs
        las.y = ys
        las.z = zs
        las.return_number = ret
        las.classification = cls
        las.withheld = withheld
        path.parent.mkdir(parents=True, exist_ok=True)
        las.write(str(path))
        return path

    def test_point_density_modes_units_and_mosaic(self) -> None:
        from lynceus.nodes.lidar.analysis.point_density import (
            barrier_point_density,
            tile_point_density,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            las_path = self._write_synthetic_las(root / "tile_0_0.laz")
            tile = {
                "tile_id": "0_0",
                "core_x_min": 500000.0,
                "core_x_max": 500004.0,
                "core_y_min": 6000000.0,
                "core_y_max": 6000004.0,
                "grid_ox": 500000.0,
                "grid_oy": 6000000.0,
                "file": str(las_path),
            }

            # All returns, 2 m resolution, pts/m2 -> SW=4/4=1.0, NE=2/4=0.5, NW/SE=NODATA
            s_all = root / "s_all"
            s_all.mkdir()
            ctx_all = {
                "session_dir": str(s_all),
                "crs": "EPSG:32719",
                "resolution": 2.0,
                "return_mode": "all",
                "units": "per_m2",
                "empty_as_zero": False,
            }
            tile_point_density(tile, ctx_all)
            mosaic = barrier_point_density(ctx_all)
            arr, _, _ = read_geotiff(mosaic["file"])
            self.assertEqual(arr.shape, (2, 2))
            self.assertAlmostEqual(float(arr[1, 0]), 1.0, places=5)
            self.assertAlmostEqual(float(arr[0, 1]), 0.5, places=5)
            self.assertEqual(float(arr[0, 0]), -9999.0)

            # Ground returns, pts/cell, empty_as_zero=True -> SW=2.0, rest=0.0
            s_gnd = root / "s_gnd"
            s_gnd.mkdir()
            ctx_gnd = {
                "session_dir": str(s_gnd),
                "crs": "EPSG:32719",
                "resolution": 2.0,
                "return_mode": "ground",
                "units": "per_cell",
                "empty_as_zero": True,
            }
            tile_point_density(tile, ctx_gnd)
            mosaic_g = barrier_point_density(ctx_gnd)
            arr_g, _, _ = read_geotiff(mosaic_g["file"])
            self.assertAlmostEqual(float(arr_g[1, 0]), 2.0, places=5)
            self.assertAlmostEqual(float(arr_g[0, 1]), 0.0, places=5)
            self.assertAlmostEqual(float(arr_g[0, 0]), 0.0, places=5)

            # First returns, pts/cell -> SW=2.0 (withheld excluded!), NE=2.0
            s_ret = root / "s_ret"
            s_ret.mkdir()
            ctx_ret = {
                "session_dir": str(s_ret),
                "crs": "EPSG:32719",
                "resolution": 2.0,
                "return_mode": "first_returns",
                "units": "per_cell",
            }
            tile_point_density(tile, ctx_ret)
            mosaic_r = barrier_point_density(ctx_ret)
            arr_r, _, _ = read_geotiff(mosaic_r["file"])
            self.assertAlmostEqual(float(arr_r[1, 0]), 2.0, places=5)
            self.assertAlmostEqual(float(arr_r[0, 1]), 2.0, places=5)


class ExportVectorTests(unittest.TestCase):
    def test_single_proj_lazy_import(self) -> None:
        code = (
            "import sys; import lynceus.nodes.vector.export_vector; "
            "assert not ({'pyogrio', 'geopandas', 'pyproj'} & set(sys.modules))"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_export_all_five_formats_reproject_and_dxf_3d_lift(self) -> None:
        import geopandas as gpd
        import pyogrio
        import shapely
        from shapely.geometry import LineString
        from lynceus.nodes.vector.export_vector import barrier_export_vector

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_path = root / "contours.gpkg"
            gdf = gpd.GeoDataFrame(
                {
                    "elevation": [100.0, 125.5],
                    "very_long_attribute_name": ["MAJOR", "MINOR"],
                },
                geometry=[
                    LineString([(340000.0, 6300000.0), (340100.0, 6300000.0)]),
                    LineString([(340000.0, 6300050.0), (340100.0, 6300050.0)]),
                ],
                crs="EPSG:32719",
            )
            pyogrio.write_dataframe(gdf, str(src_path), driver="GPKG")

            for fmt, ext in (
                ("gpkg", ".gpkg"),
                ("geojson", ".geojson"),
                ("shp", ".shp"),
                ("fgb", ".fgb"),
                ("dxf", ".dxf"),
            ):
                with self.subTest(fmt=fmt):
                    session = root / f"s_{fmt}"
                    session.mkdir()
                    extra = {}
                    if fmt in {"gpkg", "geojson"}:
                        extra["target_crs"] = "EPSG:4326"
                    if fmt == "dxf":
                        extra["dxf_layer_field"] = "very_long_attribute_name"
                        extra["dxf_elevation_field"] = "elevation"

                    res = barrier_export_vector(
                        {
                            "session_dir": str(session),
                            "in0_path": str(src_path),
                            "format": fmt,
                            "output_name": f"out_{fmt}",
                            "layer_name": "contours",
                            **extra,
                        }
                    )
                    out_file = Path(res["file"])
                    self.assertTrue(out_file.is_file())
                    self.assertEqual(out_file.suffix, ext)
                    self.assertEqual(res["count"], 2)

                    if fmt == "shp":
                        self.assertTrue(any("10 characters" in w for w in res.get("warnings", [])))

                    back = pyogrio.read_dataframe(str(out_file))
                    self.assertEqual(len(back), 2)
                    if fmt in {"gpkg", "geojson"}:
                        self.assertEqual(back.crs.to_epsg(), 4326)
                    if fmt == "dxf":
                        self.assertEqual(list(back["Layer"]), ["MAJOR", "MINOR"])
                        self.assertTrue(all(shapely.has_z(g) for g in back.geometry))
                        zs = [float(shapely.get_z(shapely.get_point(g, 0))) for g in back.geometry]
                        self.assertEqual(zs, [100.0, 125.5])


class BoundaryRenderingAndPortStandardizationTests(unittest.TestCase):
    def test_scan_boundary_perimeter_and_polygon_render_solid_borders(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import geopandas as gpd
        from PySide6.QtWidgets import QApplication
        from shapely.geometry import Polygon

        from lynceus.processing.vector_table import read_gpkg_features
        from lynceus.ui.viewers.vector_2d import Vector2DViewer

        _app = QApplication.instance() or QApplication([])
        poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_perim = root / "perim.gpkg"
            gpd.GeoDataFrame(
                [{"perimeter_m": 400.0, "geometry": poly.boundary}], crs="EPSG:32719"
            ).to_file(str(p_perim), driver="GPKG")
            feats_perim = read_gpkg_features(str(p_perim))

            res_t = Vector2DViewer._render_field(
                feats_perim, "perimeter_m", borders=False, transparent_bg=True
            )
            self.assertIsNotNone(res_t)
            img_t = res_t[0]
            arr_t = np.frombuffer(img_t.constBits(), dtype=np.uint8).reshape(
                img_t.height(), img_t.width(), 4
            )
            self.assertEqual(int(arr_t[:, :, 3].max()), 255)
            # Bold 5px border yields >= 15,000 visible edge pixels around the 2000x2000 box.
            self.assertGreater(int((arr_t[:, :, 3] >= 200).sum()), 12000)

            p_poly = root / "area.gpkg"
            gpd.GeoDataFrame(
                [{"area_ha": 1.0, "geometry": poly}], crs="EPSG:32719"
            ).to_file(str(p_poly), driver="GPKG")
            feats_poly = read_gpkg_features(str(p_poly))
            res_p = Vector2DViewer._render_field(
                feats_poly, "area_ha", borders=False, transparent_bg=False
            )
            self.assertIsNotNone(res_p)
            img_p = res_p[0]
            arr_p = np.frombuffer(img_p.constBits(), dtype=np.uint8).reshape(
                img_p.height(), img_p.width(), 4
            )
            center = arr_p[1000, 1000, :3]
            edge = arr_p[0, 1000, :3]
            self.assertFalse(bool(np.array_equal(center, edge)))

            # Overlay mode on rectangular polygon must have translucent center + solid outline
            res_po = Vector2DViewer._render_field(
                feats_poly, "area_ha", borders=False, transparent_bg=True
            )
            self.assertIsNotNone(res_po)
            img_po = res_po[0]
            arr_po = np.frombuffer(img_po.constBits(), dtype=np.uint8).reshape(
                img_po.height(), img_po.width(), 4
            )
            self.assertLess(int(arr_po[1000, 1000, 3]), 100)
            self.assertEqual(int(arr_po[0, 1000, 3]), 255)

    def test_port_standardization_and_accepted_subtypes(self) -> None:
        from lynceus.nodes.ports import accepted_input_specs, get_display_name, port_metadata

        raster_subtypes = [s.display_name for s in accepted_input_specs(PortType.RASTER)]
        self.assertEqual(raster_subtypes, ["Raster", "Imagery"])
        table_subtypes = [s.display_name for s in accepted_input_specs(PortType.TABLE)]
        self.assertEqual(table_subtypes, ["Table", "Vector"])
        vector_subtypes = [s.display_name for s in accepted_input_specs(PortType.VECTOR)]
        self.assertEqual(vector_subtypes, ["Vector"])

        manager.discover()
        single_or_canonical = (
            "lynceus.nodes.imagery.cloud_mask",
            "lynceus.nodes.lidar.clean.clip_polygon",
            "lynceus.nodes.raster.ops.reclassify_raster",
            "lynceus.nodes.raster.ops.zonal_statistics",
            "lynceus.nodes.table.filter_table",
            "lynceus.nodes.table.export_table",
            "lynceus.nodes.vector.export_vector",
        )
        for mod_id in single_or_canonical:
            inputs, _ = manager.load_ports(mod_id)
            for item in inputs:
                meta = port_metadata(item)
                self.assertIsNone(meta.name, f"{mod_id} should use canonical port name")

        fetch_inputs, _ = manager.load_ports("lynceus.nodes.imagery.fetch_satellite")
        self.assertEqual(len(fetch_inputs), 1)
        fetch_meta = port_metadata(fetch_inputs[0])
        self.assertEqual(fetch_meta.name, "AOI")
        self.assertEqual(fetch_meta.port_type, PortType.DATA)
        self.assertFalse(fetch_meta.required)
        self.assertEqual(fetch_meta.accepts, (PortType.VECTOR, PortType.RASTER))

        cmod = __import__("lynceus.nodes.raster.ops.clip_raster", fromlist=["INPUTS"])
        for item in cmod.INPUTS:
            self.assertIsNone(port_metadata(item).name, "clip_raster")

        rmod = __import__("lynceus.nodes.raster.ops.reproject_raster", fromlist=["INPUTS"])
        self.assertEqual(len(rmod.INPUTS), 2)
        self.assertIsNone(port_metadata(rmod.INPUTS[0]).name)
        ref_meta = port_metadata(rmod.INPUTS[1])
        self.assertEqual(ref_meta.name, "Reference Raster")
        self.assertIn(get_display_name(ref_meta.port_type), ref_meta.name)


class HeavyTailedPercentileStretchTests(unittest.TestCase):
    def test_diverging_and_tri_percentile_stretch_ignores_extreme_outliers(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication

        from lynceus.processing.qml_style import generate_qml, read_ramp_stops
        from lynceus.ui.viewers.raster_2d import _continuous_ramp, _raster_to_image

        _app = QApplication.instance() or QApplication([])
        rng = np.random.default_rng(7)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            curv = rng.uniform(-1.5, 1.5, size=(100, 100)).astype(np.float32)
            curv[0, 0] = -30000.0
            curv[0, 1] = 30000.0
            curv_path = _write_float_raster(root / "curvature.tif", curv)
            self.assertTrue(generate_qml(str(curv_path)))
            qml_curv = curv_path.with_suffix(".qml")
            lo, hi, _stops = read_ramp_stops(str(qml_curv))
            self.assertGreater(hi, 1.0)
            self.assertLess(hi, 5.0)
            self.assertAlmostEqual(lo, -hi, places=4)
            self.assertIn("CumulativeCut", qml_curv.read_text(encoding="utf-8"))

            ramp = _continuous_ramp(str(qml_curv))
            img, _ = _raster_to_image(curv, -9999.0, ramp=ramp)
            self.assertIsNotNone(img)
            rgba = img.convertToFormat(QImage.Format.Format_RGBA8888)
            arr = np.frombuffer(rgba.constBits(), dtype=np.uint8).reshape(
                rgba.height(), rgba.width(), 4
            )
            # Strong red and blue channels present across terrain (not crushed to near-white)
            self.assertGreater(int((arr[:, :, 0] > 200).sum()), 1000)
            self.assertGreater(int((arr[:, :, 2] > 200).sum()), 1000)
            self.assertLess(int((arr[:, :, 1] < 120).sum()), 8000)

            tri = rng.uniform(0.0, 1.0, size=(100, 100)).astype(np.float32)
            tri[0, 0] = 5000.0
            tri_path = _write_float_raster(root / "tri.tif", tri)
            self.assertTrue(generate_qml(str(tri_path)))
            t_lo, t_hi, _ = read_ramp_stops(str(tri_path.with_suffix(".qml")))
            self.assertAlmostEqual(t_lo, 0.0, places=5)
            self.assertGreater(t_hi, 0.8)
            self.assertLess(t_hi, 2.0)

    def test_mostly_flat_raster_falls_back_to_visible_range(self) -> None:
        from lynceus.processing.qml_style import generate_qml, read_ramp_stops

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = np.zeros((100, 100), dtype=np.float32)
            # 1% localized ridges (>98% are zero)
            grid[0, :] = 2.0
            tpi_path = _write_float_raster(root / "tpi.tif", grid)
            self.assertTrue(generate_qml(str(tpi_path)))
            lo, hi, _ = read_ramp_stops(str(tpi_path.with_suffix(".qml")))
            self.assertAlmostEqual(hi, 2.0, places=3)
            self.assertAlmostEqual(lo, -2.0, places=3)


if __name__ == "__main__":
    unittest.main()
