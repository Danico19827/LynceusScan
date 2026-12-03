# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Unit tests for Wave 1 & Wave 2 Raster, Terrain, Hydrology, Agronomy & Imagery nodes."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile
import unittest

from affine import Affine
import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
from shapely.geometry import LineString, Polygon

from lynceus.nodes.imagery.time_series import (
    barrier_satellite_time_series,
    build_date_windows,
    compute_phenology_metrics,
)
from lynceus.nodes.raster.ops.cross_section import barrier_cross_section
from lynceus.nodes.raster.ops.hydrology import barrier_hydrology
from lynceus.nodes.raster.ops.management_zones import barrier_management_zones
from lynceus.nodes.raster.ops.polygonize_raster import barrier_polygonize_raster
from lynceus.nodes.raster.ops.raster_calculator import (
    barrier_raster_calculator,
    parse_calculator_expression,
)
from lynceus.nodes.raster.ops.transition_matrix import barrier_transition_matrix
from lynceus.nodes.raster.ops.zonal_volume import barrier_zonal_volume
from lynceus.processing.imagery import write_bands_sidecar


def _write_raster(
    path: Path,
    arr: np.ndarray,
    *,
    transform: Affine,
    crs: str = "EPSG:32719",
    nodata: float | int | None = -9999.0,
    descriptions: tuple[str, ...] = (),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        data = arr[np.newaxis, :, :]
    else:
        data = arr
    count, height, width = data.shape
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)
        for i, desc in enumerate(descriptions, start=1):
            dst.set_band_description(i, desc)
    return path


def _write_vector(path: Path, gdf: gpd.GeoDataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(gdf, str(path), driver="GPKG", layer=path.stem)
    return path


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestNodeDiscovery(unittest.TestCase):
    """Verify all 8 new nodes are cleanly discovered without Qt."""

    def test_all_eight_nodes_discovered(self) -> None:
        from lynceus.plugins.registry import PluginManager

        mgr = PluginManager()
        mgr.discover()
        discovered = {info.node_id for info in mgr.list_nodes()}
        expected = {
            "lynceus.nodes.raster.ops.raster_calculator",
            "lynceus.nodes.raster.ops.polygonize_raster",
            "lynceus.nodes.raster.ops.management_zones",
            "lynceus.nodes.raster.ops.transition_matrix",
            "lynceus.nodes.raster.ops.zonal_volume",
            "lynceus.nodes.raster.ops.cross_section",
            "lynceus.nodes.raster.ops.hydrology",
            "lynceus.nodes.imagery.time_series",
        }
        missing = expected - discovered
        self.assertEqual(missing, set(), f"Missing discovered nodes: {missing}")
        for nid in expected:
            inputs, outputs = mgr.load_ports(nid)
            self.assertTrue(inputs, f"{nid} has empty INPUTS")
            self.assertTrue(outputs, f"{nid} has empty OUTPUTS")
            specs = mgr.node_specs(nid)
            self.assertIn("barrier_task", specs, f"{nid} missing barrier_task")


class TestRasterCalculator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_algebra_functions_and_nodata_propagation(self) -> None:
        tr = Affine(2.0, 0.0, 500000.0, 0.0, -2.0, 6200000.0)
        a = np.array([[4.0, 9.0], [16.0, -9999.0]], dtype=np.float32)
        b = np.array([[1.0, 3.0], [4.0, 5.0]], dtype=np.float32)
        p_a = _write_raster(self.root / "a.tif", a, transform=tr)
        p_b = _write_raster(self.root / "b.tif", b, transform=tr)

        res = barrier_raster_calculator(
            {
                "session_dir": str(self.root / "out1"),
                "in0_path": str(p_a),
                "in1_path": str(p_b),
                "expression": "where((A > 5) & ~(B == 4), sqrt(A) + clip(B, 0, 2), minimum(A, B) + abs(-1))",
            }
        )
        with rasterio.open(res["file"]) as src:
            out = src.read(1)
        # (0,0): A=4 <=5 -> min(4,1)+1 = 2
        # (0,1): A=9 >5 and B!=4 -> sqrt(9) + clip(3,0,2) = 3+2 = 5
        # (1,0): A=16 >5 but B==4 -> min(16,4)+1 = 5
        # (1,1): A=nodata -> nodata
        self.assertAlmostEqual(float(out[0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(out[0, 1]), 5.0, places=5)
        self.assertAlmostEqual(float(out[1, 0]), 5.0, places=5)
        self.assertEqual(float(out[1, 1]), -9999.0)

    def test_warped_vrt_alignment_and_nan_gap_fill(self) -> None:
        tr_a = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 4.0)
        tr_b = Affine(2.0, 0.0, 0.0, 0.0, -2.0, 4.0)
        a = np.full((4, 4), 10.0, dtype=np.float32)
        a[0, 0] = -9999.0
        b = np.full((2, 2), 25.0, dtype=np.float32)
        p_a = _write_raster(self.root / "a.tif", a, transform=tr_a)
        p_b = _write_raster(self.root / "b.tif", b, transform=tr_b)

        res = barrier_raster_calculator(
            {
                "session_dir": str(self.root / "out2"),
                "in0_path": str(p_a),
                "in1_path": str(p_b),
                "expression": "where(A == A, A, B)",
                "nodata_policy": "nan",
                "resampling": "nearest",
            }
        )
        with rasterio.open(res["file"]) as src:
            out = src.read(1)
        self.assertEqual(out.shape, (4, 4))
        self.assertAlmostEqual(float(out[0, 0]), 25.0, places=4)
        self.assertAlmostEqual(float(out[2, 2]), 10.0, places=4)

    def test_math_trig_log_exp_and_security_rejections(self) -> None:
        tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 2.0)
        a = np.array([[1.0, 10.0], [100.0, 0.0]], dtype=np.float32)
        p_a = _write_raster(self.root / "a.tif", a, transform=tr)

        res = barrier_raster_calculator(
            {
                "session_dir": str(self.root / "out3"),
                "in0_path": str(p_a),
                "expression": "log10(maximum(A, 1)) + exp(0) + sin(0) + cos(0) + log(1)",
            }
        )
        with rasterio.open(res["file"]) as src:
            out = src.read(1)
        # log10(max(A,1)) + 1 + 0 + 1 + 0 = log10(max(A,1)) + 2
        self.assertAlmostEqual(float(out[0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(out[0, 1]), 3.0, places=5)
        self.assertAlmostEqual(float(out[1, 0]), 4.0, places=5)

        for bad in (
            "__import__('os').system('echo hi')",
            "A.__class__",
            "eval('1+1')",
            "Z + 1",
            "clip(A, 0)",
            "",
        ):
            with self.assertRaises(RuntimeError):
                parse_calculator_expression(bad)


class TestPolygonizeRaster(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_polygonize_sieve_and_simplify(self) -> None:
        tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
        arr = np.ones((10, 10), dtype=np.int16)
        arr[:, 5:] = 2
        # Add an isolated 1-pixel speck of class 3 inside class 1
        arr[2, 2] = 3
        p_in = _write_raster(self.root / "cls.tif", arr, transform=tr, nodata=-9999)

        # Without sieve -> 3 features (class 1, class 2, speck class 3)
        res_raw = barrier_polygonize_raster(
            {
                "session_dir": str(self.root / "raw"),
                "raster_path": str(p_in),
                "value_field": "land_class",
            }
        )
        gdf_raw = pyogrio.read_dataframe(res_raw["file"])
        self.assertEqual(set(gdf_raw["land_class"].tolist()), {1, 2, 3})

        # With sieve_min_pixels=4 and simplify -> speck removed, only classes 1 & 2 remain
        res_sieved = barrier_polygonize_raster(
            {
                "session_dir": str(self.root / "sieved"),
                "raster_path": str(p_in),
                "value_field": "land_class",
                "sieve_min_pixels": 4,
                "min_area_m2": 4.0,
                "simplify_tol_m": 0.25,
                "dissolve_by_value": True,
            }
        )
        gdf_sieved = pyogrio.read_dataframe(res_sieved["file"])
        self.assertEqual(set(gdf_sieved["land_class"].tolist()), {1, 2})
        self.assertAlmostEqual(float(gdf_sieved["area_m2"].sum()), 100.0, places=3)


class TestManagementZones(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_multivariate_kmeans_aoi_and_machinery_filter(self) -> None:
        tr = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 6200000.0)
        # 12x12 grid with 3 clear vertical vigor bands (low, mid, high)
        layer1 = np.zeros((12, 12), dtype=np.float32)
        layer1[:, 0:4] = 0.25
        layer1[:, 4:8] = 0.55
        layer1[:, 8:12] = 0.85
        # Single-pixel noise anomaly in low band
        layer1[2, 1] = 0.90

        layer2 = layer1 * 10.0 + 2.0
        p1 = _write_raster(self.root / "ndvi.tif", layer1, transform=tr)
        p2 = _write_raster(self.root / "yield.tif", layer2, transform=tr)

        aoi = gpd.GeoDataFrame(
            {"field": ["F1"]},
            geometry=[Polygon([(500000, 6199880), (500120, 6199880), (500120, 6200000), (500000, 6200000)])],
            crs="EPSG:32719",
        )
        p_aoi = _write_vector(self.root / "aoi.gpkg", aoi)

        res = barrier_management_zones(
            {
                "session_dir": str(self.root / "mz_km"),
                "vector_path": str(p_aoi),
                "in0_path": str(p_aoi),
                "in0_type": "vector",
                "in1_path": str(p1),
                "in1_type": "raster",
                "in2_path": str(p2),
                "in2_type": "raster",
                "num_zones": 3,
                "method": "kmeans",
                "seed": 42,
                "min_zone_area_m2": 300.0,  # 3 pixels @ 100 m2 -> eliminates 1-pixel anomaly
            }
        )
        self.assertTrue(Path(res["file"]).is_file())
        self.assertTrue(Path(res["file"]).with_suffix(".qml").is_file())
        self.assertTrue(Path(res["vector"]).is_file())
        self.assertTrue(Path(res["csv"]).is_file())

        with rasterio.open(res["file"]) as src:
            zgrid = src.read(1)
        # Zones ordered from low (1) to high (3); anomaly at [2,1] sieved back to Zone 1
        self.assertEqual(int(zgrid[2, 1]), 1)
        self.assertEqual(int(zgrid[6, 1]), 1)
        self.assertEqual(int(zgrid[6, 6]), 2)
        self.assertEqual(int(zgrid[6, 10]), 3)

        rows = _read_csv_rows(Path(res["csv"]))
        self.assertEqual(len(rows), 3)
        means = [float(r["layer1_mean"]) for r in rows]
        self.assertEqual(means, sorted(means))
        self.assertAlmostEqual(sum(float(r["pct_area"]) for r in rows), 100.0, places=2)

    def test_quantiles_and_equal_interval(self) -> None:
        tr = Affine(5.0, 0.0, 0.0, 0.0, -5.0, 50.0)
        grad = np.linspace(0.0, 100.0, 100, dtype=np.float32).reshape(10, 10)
        p1 = _write_raster(self.root / "grad.tif", grad, transform=tr)

        for method in ("quantiles", "equal_interval"):
            res = barrier_management_zones(
                {
                    "session_dir": str(self.root / f"mz_{method}"),
                    "in0_path": str(p1),
                    "num_zones": 4,
                    "method": method,
                }
            )
            rows = _read_csv_rows(Path(res["csv"]))
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(sum(float(r["pct_area"]) for r in rows), 100.0, places=2)


class TestTransitionMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_transition_map_and_matrix_csv(self) -> None:
        tr1 = Affine(10.0, 0.0, 0.0, 0.0, -10.0, 40.0)
        # 4x4 = 16 pixels, each 100 m2 = 0.01 ha -> total 0.16 ha
        t1 = np.array(
            [
                [1, 1, 2, 2],
                [1, 1, 2, 2],
                [1, 1, 3, 3],
                [1, 1, 3, -9999],
            ],
            dtype=np.int16,
        )
        t2 = np.array(
            [
                [1, 1, 2, 3],
                [1, 2, 2, 3],
                [1, 2, 3, 3],
                [1, 1, 3, 3],
            ],
            dtype=np.int16,
        )
        p1 = _write_raster(self.root / "t1.tif", t1, transform=tr1, nodata=-9999)
        p2 = _write_raster(self.root / "t2.tif", t2, transform=tr1, nodata=-9999)

        res = barrier_transition_matrix(
            {
                "session_dir": str(self.root / "tm"),
                "in0_path": str(p1),
                "in1_path": str(p2),
                "multiplier": 100,
            }
        )
        with rasterio.open(res["file"]) as src:
            codes = src.read(1)
        self.assertEqual(int(codes[0, 0]), 101)
        self.assertEqual(int(codes[1, 1]), 102)
        self.assertEqual(int(codes[0, 3]), 203)
        self.assertEqual(int(codes[3, 3]), -9999)

        rows = _read_csv_rows(Path(res["csv"]))
        by_pair = {(int(r["from_class"]), int(r["to_class"])): r for r in rows}
        # Class 1 had 8 pixels: 6 stayed 1 (75%), 2 became 2 (25%)
        self.assertEqual(int(by_pair[(1, 1)]["pixels"]), 6)
        self.assertEqual(int(by_pair[(1, 2)]["pixels"]), 2)
        self.assertAlmostEqual(float(by_pair[(1, 1)]["pct_of_from"]), 75.0, places=3)
        self.assertAlmostEqual(float(by_pair[(1, 2)]["pct_of_from"]), 25.0, places=3)
        self.assertAlmostEqual(float(by_pair[(1, 2)]["area_ha"]), 0.02, places=5)
        self.assertAlmostEqual(
            sum(float(r["pct_of_total"]) for r in rows), 100.0, places=2
        )


class TestZonalVolume(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_two_surface_cut_and_fill(self) -> None:
        tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
        ref = np.full((10, 10), 10.0, dtype=np.float32)
        cur = ref.copy()
        # Polygon 1 (x in [0,4], y in [6,10] -> rows 0..3, cols 0..3 = 16 m2): +3 m fill -> 48 m3
        cur[0:4, 0:4] = 13.0
        # Polygon 2 (x in [6,10], y in [0,4] -> rows 6..9, cols 6..9 = 16 m2): -2 m cut -> 32 m3
        cur[6:10, 6:10] = 8.0

        p_a = _write_raster(self.root / "cur.tif", cur, transform=tr)
        p_b = _write_raster(self.root / "ref.tif", ref, transform=tr)
        polys = gpd.GeoDataFrame(
            {"zone": ["stockpile", "pit"]},
            geometry=[
                Polygon([(0, 6), (4, 6), (4, 10), (0, 10)]),
                Polygon([(6, 0), (10, 0), (10, 4), (6, 4)]),
            ],
            crs="EPSG:32719",
        )
        p_vec = _write_vector(self.root / "polys.gpkg", polys)

        res = barrier_zonal_volume(
            {
                "session_dir": str(self.root / "zv2"),
                "in0_path": str(p_a),
                "in1_path": str(p_b),
                "vector_path": str(p_vec),
            }
        )
        rows = _read_csv_rows(Path(res["csv"]))
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(float(rows[0]["fill_m3"]), 48.0, places=3)
        self.assertAlmostEqual(float(rows[0]["cut_m3"]), 0.0, places=3)
        self.assertAlmostEqual(float(rows[0]["net_m3"]), 48.0, places=3)
        self.assertAlmostEqual(float(rows[0]["area_m2"]), 16.0, places=3)

        self.assertAlmostEqual(float(rows[1]["cut_m3"]), 32.0, places=3)
        self.assertAlmostEqual(float(rows[1]["fill_m3"]), 0.0, places=3)
        self.assertAlmostEqual(float(rows[1]["net_m3"]), -32.0, places=3)

    def test_single_surface_boundary_plane_on_sloped_pad(self) -> None:
        tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
        # Sloped base plane z = 10 + 0.5*x + 0.2*y
        rows_i, cols_i = np.indices((10, 10), dtype=np.float64)
        xs = cols_i + 0.5
        ys = 10.0 - (rows_i + 0.5)
        surf = (10.0 + 0.5 * xs + 0.2 * ys).astype(np.float32)
        # Add +4 m stockpile strictly inside interior (rows 3..6, cols 3..6 = 16 m2 -> 64 m3)
        surf[3:7, 3:7] += 4.0

        p_a = _write_raster(self.root / "sloped.tif", surf, transform=tr)
        # Polygon enclosing rows 1..8, cols 1..8 so perimeter lies strictly on untouched sloped plane
        polys = gpd.GeoDataFrame(
            {"pile": ["P1"]},
            geometry=[Polygon([(1.1, 1.1), (8.9, 1.1), (8.9, 8.9), (1.1, 8.9)])],
            crs="EPSG:32719",
        )
        p_vec = _write_vector(self.root / "pile.gpkg", polys)

        res = barrier_zonal_volume(
            {
                "session_dir": str(self.root / "zv1"),
                "raster_path": str(p_a),
                "vector_path": str(p_vec),
                "reference_mode": "boundary_plane",
            }
        )
        rows = _read_csv_rows(Path(res["csv"]))
        self.assertAlmostEqual(float(rows[0]["fill_m3"]), 64.0, places=2)
        self.assertAlmostEqual(float(rows[0]["cut_m3"]), 0.0, places=2)


class TestCrossSection(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_profile_sampling_and_slope_pct(self) -> None:
        tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 20.0)
        _, cols_i = np.indices((20, 20), dtype=np.float64)
        # Exact 10% east-west grade: z = 100 + 0.1 * x_center
        dtm = (100.0 + 0.1 * (cols_i + 0.5)).astype(np.float32)
        p_r = _write_raster(self.root / "dtm.tif", dtm, transform=tr)

        lines = gpd.GeoDataFrame(
            {"axis_name": ["Road_A"]},
            geometry=[LineString([(2.0, 10.0), (12.0, 10.0)])],
            crs="EPSG:32719",
        )
        p_v = _write_vector(self.root / "lines.gpkg", lines)

        res = barrier_cross_section(
            {
                "session_dir": str(self.root / "cs"),
                "raster_path": str(p_r),
                "vector_path": str(p_v),
                "step_m": 2.0,
                "line_id_field": "axis_name",
                "interpolation": "bilinear",
            }
        )
        rows = _read_csv_rows(Path(res["file"]))
        self.assertEqual(len(rows), 6)  # stations 0, 2, 4, 6, 8, 10
        self.assertEqual(rows[0]["line_id"], "Road_A")
        self.assertAlmostEqual(float(rows[0]["z"]), 100.2, places=3)
        self.assertAlmostEqual(float(rows[-1]["z"]), 101.2, places=3)
        for r in rows:
            self.assertAlmostEqual(float(r["slope_pct"]), 10.0, places=2)

        pts = pyogrio.read_dataframe(res["vector"])
        self.assertEqual(len(pts), 6)
        self.assertIn("slope_pct", pts.columns)


class TestHydrology(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_fill_sinks_depressions_flow_acc_and_twi(self) -> None:
        tr = Affine(2.0, 0.0, 0.0, 0.0, -2.0, 30.0)
        # V-shaped valley sloping north->south (row 0 high -> row 14 low) with central channel at col 7
        rr, cc = np.indices((15, 15), dtype=np.float64)
        dtm = 50.0 - 0.5 * rr + 0.8 * np.abs(cc - 7.0)
        # Carve an artificial closed sink at (5, 7) of depth 3.0 m below neighbors
        rim_min = min(dtm[4, 7], dtm[6, 7], dtm[5, 6], dtm[5, 8])
        dtm[5, 7] = rim_min - 3.0
        p_dtm = _write_raster(self.root / "valley.tif", dtm.astype(np.float32), transform=tr)

        res_fill = barrier_hydrology(
            {
                "session_dir": str(self.root / "h_fill"),
                "raster_path": str(p_dtm),
                "output_product": "fill_sinks",
            }
        )
        with rasterio.open(res_fill["file"]) as src:
            filled = src.read(1)
        self.assertAlmostEqual(float(filled[5, 7]), float(rim_min), places=4)

        res_dep = barrier_hydrology(
            {
                "session_dir": str(self.root / "h_dep"),
                "raster_path": str(p_dtm),
                "output_product": "depressions_depth",
            }
        )
        with rasterio.open(res_dep["file"]) as src:
            dep = src.read(1)
        self.assertAlmostEqual(float(dep[5, 7]), 3.0, places=4)
        self.assertAlmostEqual(float(dep[2, 2]), 0.0, places=4)

        res_acc = barrier_hydrology(
            {
                "session_dir": str(self.root / "h_acc"),
                "raster_path": str(p_dtm),
                "output_product": "flow_accumulation",
                "flow_units": "cells",
            }
        )
        with rasterio.open(res_acc["file"]) as src:
            acc = src.read(1)
        # Outlet at bottom of valley channel (row 14, col 7) accumulates way more cells than ridge (row 0, col 0)
        self.assertGreater(float(acc[14, 7]), float(acc[5, 7]))
        self.assertGreater(float(acc[14, 7]), 50.0)
        self.assertAlmostEqual(float(acc[0, 0]), 1.0, places=3)

        res_twi = barrier_hydrology(
            {
                "session_dir": str(self.root / "h_twi"),
                "raster_path": str(p_dtm),
                "output_product": "twi",
            }
        )
        with rasterio.open(res_twi["file"]) as src:
            twi = src.read(1)
        # Valley bottom must be substantially wetter (higher TWI) than upper ridge
        self.assertGreater(float(twi[13, 7]), float(twi[1, 1]) + 2.0)
        qml_path = Path(res_twi["file"]).with_suffix(".qml")
        self.assertTrue(qml_path.is_file())
        qml_txt = qml_path.read_text(encoding="utf-8")
        self.assertIn("RdBu", qml_txt)


class TestSatelliteTimeSeries(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_date_windows_and_phenology_math(self) -> None:
        wins = build_date_windows("2025-01-01", "2025-02-28", 15)
        self.assertEqual(len(wins), 4)
        self.assertEqual(wins[0][0], "2025-01-01")
        self.assertEqual(wins[-1][1], "2025-02-28")

        ph = compute_phenology_metrics(
            ["2025-01-01", "2025-01-11", "2025-01-21"],
            [0.2, 0.8, 0.4],
        )
        self.assertAlmostEqual(float(ph["peak_value"]), 0.8, places=6)
        self.assertEqual(ph["peak_date"], "2025-01-11")
        # Trapezoids: 0.5*(0.2+0.8)*10 + 0.5*(0.8+0.4)*10 = 5 + 6 = 11.0
        self.assertAlmostEqual(float(ph["auc_integral"]), 11.0, places=6)
        self.assertGreater(float(ph["trend_slope"]), 0.0)

    def test_offline_mock_stac_time_series_ndvi_and_ndre(self) -> None:
        tr = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 6200000.0)
        plots = gpd.GeoDataFrame(
            {"lot_name": ["North_Soy", "South_Corn"]},
            geometry=[
                Polygon([(500000, 6199950), (500050, 6199950), (500050, 6200000), (500000, 6200000)]),
                Polygon([(500050, 6199950), (500100, 6199950), (500100, 6200000), (500050, 6200000)]),
            ],
            crs="EPSG:32719",
        )
        p_vec = _write_vector(self.root / "plots.gpkg", plots)

        # 4 windows: window 2 is cloudy/missing (returns None) to verify graceful skipping!
        # North_Soy: NDVI rises 0.30 -> (skip) -> 0.80 -> 0.60 (peak on window 3, positive trend)
        # South_Corn: NDVI falls 0.70 -> (skip) -> 0.50 -> 0.20 (peak on window 1, negative trend)
        window_schedule = {
            "2025-01-01": (0.30, 0.70),
            "2025-01-16": None,
            "2025-01-31": (0.80, 0.50),
            "2025-02-15": (0.60, 0.20),
        }

        def mock_fetcher(win_ctx: dict, out_tif: Path) -> dict | None:
            d0 = win_ctx["date_start"]
            spec = window_schedule.get(d0)
            if spec is None:
                return None
            ndvi_north, ndvi_south = spec
            # Construct calibrated red, rededge, nir, swir16 bands yielding target NDVI
            # For fixed red=0.2, nir = red*(1+ndvi)/(1-ndvi)
            red = np.full((5, 10), 0.2, dtype=np.float32)
            nir = np.empty((5, 10), dtype=np.float32)
            nir[:, 0:5] = 0.2 * (1.0 + ndvi_north) / (1.0 - ndvi_north)
            nir[:, 5:10] = 0.2 * (1.0 + ndvi_south) / (1.0 - ndvi_south)
            rededge = red * 1.2
            swir16 = red * 1.1
            cube = np.stack([red, rededge, nir, swir16], axis=0)
            _write_raster(
                out_tif,
                cube,
                transform=tr,
                crs="EPSG:32719",
                nodata=-9999.0,
                descriptions=("red", "rededge", "nir", "swir16"),
            )
            write_bands_sidecar(
                out_tif,
                {
                    "sensor": "sentinel-2-l2a",
                    "bands": [
                        {"index": 1, "name": "red", "scale": 1.0, "offset": 0.0},
                        {"index": 2, "name": "rededge", "scale": 1.0, "offset": 0.0},
                        {"index": 3, "name": "nir", "scale": 1.0, "offset": 0.0},
                        {"index": 4, "name": "swir16", "scale": 1.0, "offset": 0.0},
                    ],
                },
            )
            return {"file": str(out_tif)}

        res = barrier_satellite_time_series(
            {
                "session_dir": str(self.root / "ts_ndvi"),
                "vector_path": str(p_vec),
                "start_date": "2025-01-01",
                "end_date": "2025-02-28",
                "step_days": 15,
                "index": "ndvi",
                "composite_stat": "peak",
                "id_field": "lot_name",
                "_window_fetcher": mock_fetcher,
            }
        )
        self.assertEqual(res["windows"], 3)
        self.assertEqual(res["plots"], 2)
        self.assertTrue(res.get("warnings"))

        ts_rows = _read_csv_rows(Path(res["file"]))
        self.assertEqual(len(ts_rows), 6)  # 3 valid windows x 2 plots

        pheno_rows = {
            r["plot_id"]: r for r in _read_csv_rows(Path(res["phenology_csv"]))
        }
        north = pheno_rows["North_Soy"]
        south = pheno_rows["South_Corn"]
        self.assertAlmostEqual(float(north["peak_value"]), 0.80, places=3)
        self.assertEqual(north["peak_date"], "2025-02-07")
        self.assertGreater(float(north["trend_slope"]), 0.0)
        self.assertTrue(math.isfinite(float(north["auc_integral"])))
        self.assertGreater(float(north["auc_integral"]), 0.0)

        self.assertAlmostEqual(float(south["peak_value"]), 0.70, places=3)
        self.assertEqual(south["peak_date"], "2025-01-08")
        self.assertLess(float(south["trend_slope"]), 0.0)

        with rasterio.open(res["raster"]) as src:
            comp = src.read(1)
        self.assertAlmostEqual(float(comp[2, 2]), 0.80, places=3)
        self.assertAlmostEqual(float(comp[2, 7]), 0.70, places=3)
        self.assertTrue(Path(res["raster"]).with_suffix(".qml").is_file())

        # Verify mean composite & NDRE/NDMI execution too
        for idx_kind in ("ndre", "ndmi"):
            res_alt = barrier_satellite_time_series(
                {
                    "session_dir": str(self.root / f"ts_{idx_kind}"),
                    "vector_path": str(p_vec),
                    "start_date": "2025-01-01",
                    "end_date": "2025-02-28",
                    "step_days": 15,
                    "index": idx_kind,
                    "composite_stat": "mean",
                    "_window_fetcher": mock_fetcher,
                }
            )
            self.assertTrue(Path(res_alt["raster"]).is_file())


if __name__ == "__main__":
    unittest.main()
