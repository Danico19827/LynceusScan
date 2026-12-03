# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Comprehensive tests for Ola 2 + Ola 3 LiDAR / Topografía Pro nodes:
- Vertical Datum & GCP Check (constant shift, geoid GeoTIFF w/ CRS reproject, ASPRS RMSEz)
- Classify Above-Ground (ASPRS classes 3/4/5/6 via DTM or IDW, ground/noise protection)
- Generate DTM evolution (Delaunay TIN + 3D Breaklines + flat Water polygons)
- Colorize Point Cloud (RGB sampling, uint8->uint16 scaling, CRS reproject, PDRF upgrade)
- Export Point Cloud evolution (laz default, uncompressed las, ASCII xyz)
"""

from __future__ import annotations

import csv
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pyogrio
import rasterio
from affine import Affine
from pyproj import CRS
from shapely.geometry import LineString, Point, box

from lynceus.processing.tiler import _laz_backend

OX, OY = 500000.0, 4900000.0
UTM_CRS = "EPSG:32619"


def _write_las(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    classification: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
    number_of_returns: np.ndarray | None = None,
    gps_time: np.ndarray | None = None,
    rgb: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    point_format: int = 6,
    version: str = "1.4",
    crs: str | None = UTM_CRS,
) -> Path:
    header = laspy.LasHeader(point_format=point_format, version=version)
    header.scales = np.array([0.001, 0.001, 0.001])
    if len(x):
        header.offsets = np.array([float(np.min(x)), float(np.min(y)), 0.0])
    else:
        header.offsets = np.array([OX, OY, 0.0])
    if crs:
        header.add_crs(CRS.from_user_input(crs))

    rec = laspy.ScaleAwarePointRecord.zeros(
        len(x),
        point_format=header.point_format,
        scales=header.scales,
        offsets=header.offsets,
    )
    if len(x):
        rec.x = np.asarray(x, dtype=np.float64)
        rec.y = np.asarray(y, dtype=np.float64)
        rec.z = np.asarray(z, dtype=np.float64)
        if classification is not None:
            rec.classification = np.asarray(classification, dtype=np.uint8)
        if intensity is not None:
            rec.intensity = np.asarray(intensity, dtype=np.uint16)
        if number_of_returns is not None:
            rec.number_of_returns = np.asarray(number_of_returns, dtype=np.uint8)
        if gps_time is not None and "gps_time" in header.point_format.dimension_names:
            rec.gps_time = np.asarray(gps_time, dtype=np.float64)
        if rgb is not None and {"red", "green", "blue"} <= set(header.point_format.dimension_names):
            rec.red = np.asarray(rgb[0], dtype=np.uint16)
            rec.green = np.asarray(rgb[1], dtype=np.uint16)
            rec.blue = np.asarray(rgb[2], dtype=np.uint16)

    kwargs: dict = {"mode": "w", "header": header}
    if str(path).lower().endswith(".laz"):
        kwargs["laz_backend"] = _laz_backend()
    with laspy.open(str(path), **kwargs) as writer:
        writer.write_points(rec)
    return path


def _make_tile(
    tile_id: str,
    path: Path,
    *,
    x0: float = OX,
    y0: float = OY,
    size_m: float = 40.0,
    point_count: int = 0,
) -> dict:
    return {
        "tile_id": tile_id,
        "file": str(path),
        "core_x_min": x0,
        "core_x_max": x0 + size_m,
        "core_y_min": y0,
        "core_y_max": y0 + size_m,
        "grid_ox": OX,
        "grid_oy": OY,
        "point_count": point_count,
    }


def _write_geotiff(
    path: Path,
    bands: list[np.ndarray],
    *,
    west: float,
    north: float,
    res_x: float,
    res_y: float | None = None,
    crs: str = UTM_CRS,
    dtype: str = "float32",
    nodata: float | int | None = -9999.0,
) -> Path:
    ry = res_x if res_y is None else res_y
    h, w = bands[0].shape
    transform = Affine(res_x, 0.0, west, 0.0, -ry, north)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=len(bands),
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        for idx, arr in enumerate(bands, start=1):
            dst.write(arr.astype(dtype), idx)
    return path


class DiscoveryAndDagContractTests(unittest.TestCase):
    def test_all_lidar_pro_nodes_discovered_and_dag_wired(self) -> None:
        from lynceus.nodes.ports import PortType, can_connect_port
        from lynceus.plugins.registry import manager
        from lynceus.processing.steps import build_dag, discover_node_capabilities

        manager.discover()
        ids = (
            "lynceus.nodes.lidar.terrain.vertical_datum",
            "lynceus.nodes.lidar.terrain.classify_above_ground",
            "lynceus.nodes.lidar.terrain.generate_dtm",
            "lynceus.nodes.lidar.clean.colorize_cloud",
            "lynceus.nodes.lidar.output.export_point_cloud",
        )
        for nid in ids:
            with self.subTest(node_id=nid):
                info = manager.node_info(nid)
                self.assertIsNotNone(info)
                caps = discover_node_capabilities(nid, strict=True)
                self.assertTrue(caps["tile_task"] or caps["barrier_task"])

        # Colorize accepts both IMAGERY and RASTER on Orthomosaic port.
        in_ports, _ = manager.load_ports("lynceus.nodes.lidar.clean.colorize_cloud")
        self.assertEqual(len(in_ports), 2)
        self.assertTrue(can_connect_port(PortType.IMAGERY, in_ports[1]))
        self.assertTrue(can_connect_port(PortType.RASTER, in_ports[1]))
        self.assertFalse(can_connect_port(PortType.VECTOR, in_ports[1]))

        # Vertical Datum streams POINT_CLOUD per tile and TABLE from its merge barrier.
        tiles = [{"tile_id": "t0", "file": "t0.laz"}]
        tasks = build_dag(
            ["vd", "cag", "dtm", "exp"],
            [
                ("vd", "cag", PortType.POINT_CLOUD, PortType.POINT_CLOUD),
                ("cag", "dtm", PortType.POINT_CLOUD, PortType.POINT_CLOUD),
                ("cag", "exp", PortType.POINT_CLOUD, PortType.POINT_CLOUD),
            ],
            tiles,
            {"session_dir": "unused"},
            modules={
                "vd": "lynceus.nodes.lidar.terrain.vertical_datum",
                "cag": "lynceus.nodes.lidar.terrain.classify_above_ground",
                "dtm": "lynceus.nodes.lidar.terrain.generate_dtm",
                "exp": "lynceus.nodes.lidar.output.export_point_cloud",
            },
        )
        by_id = {t.task_id: t for t in tasks}
        self.assertIn("vd|t0", by_id)
        self.assertIn("vd|merge", by_id)
        self.assertIn("vd|t0", by_id["cag|t0"].deps)
        self.assertNotIn("vd|merge", by_id["cag|t0"].deps)
        self.assertIn("cag|t0", by_id["exp|merge"].deps)


class VerticalDatumAndGcpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vdatum_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_constant_shift_and_geoid_with_crs_reprojection(self) -> None:
        from lynceus.nodes.lidar.terrain.vertical_datum import (
            barrier_vertical_datum,
            tile_vertical_datum,
        )

        # Synthetic ground points on a flat 100 m plane in UTM 19N.
        xs = OX + np.array([5.0, 15.0, 25.0, 35.0, 20.0])
        ys = OY + np.array([5.0, 15.0, 25.0, 35.0, 10.0])
        zs = np.full(5, 100.0)
        cls = np.full(5, 2, dtype=np.uint8)
        laz = _write_las(self.tmp / "t0.laz", xs, ys, zs, classification=cls)
        tile = _make_tile("t0", laz, size_m=40.0, point_count=5)

        # Build a geoid undulation GeoTIFF in WGS84 (EPSG:4326) covering the tile
        # with constant N = 14.5 m so H = h - N + z_shift = 100 - 14.5 + 2.0 = 87.5 m.
        utm_box = gpd.GeoDataFrame(
            [{"geometry": box(OX - 500, OY - 500, OX + 500, OY + 500)}],
            crs=UTM_CRS,
        ).to_crs("EPSG:4326")
        w, s, e, n = utm_box.total_bounds
        geoid_arr = np.full((10, 10), 14.5, dtype=np.float32)
        geoid_tif = _write_geotiff(
            self.tmp / "geoid_4326.tif",
            [geoid_arr],
            west=float(w),
            north=float(n),
            res_x=float((e - w) / 10.0),
            res_y=float((n - s) / 10.0),
            crs="EPSG:4326",
        )

        sess = self.tmp / "sess_geoid"
        sess.mkdir()
        ctx = {
            "session_dir": str(sess),
            "crs": UTM_CRS,
            "z_shift_m": 2.0,
            "geoid_grid_path": str(geoid_tif),
            "geoid_operation": "subtract",
        }
        res_t = tile_vertical_datum(tile, ctx)
        with laspy.open(res_t["output"], laz_backend=_laz_backend()) as r:
            pts = r.read()
        np.testing.assert_allclose(np.asarray(pts.z), 87.5, atol=1e-3)

        # Barrier without GCPs writes empty-count gcp_accuracy.csv cleanly.
        res_no_gcp = barrier_vertical_datum(ctx)
        self.assertEqual(res_no_gcp["count"], 0)
        self.assertTrue(Path(res_no_gcp["file"]).is_file())

    def test_asprs_gcp_accuracy_metrics_exact(self) -> None:
        from lynceus.nodes.lidar.terrain.vertical_datum import (
            barrier_vertical_datum,
            tile_vertical_datum,
        )

        # Dense ground grid at z = 50.0 m; shift by +10.0 m -> shifted z = 60.0 m.
        gx, gy = np.meshgrid(OX + np.arange(0.0, 20.5, 1.0), OY + np.arange(0.0, 20.5, 1.0))
        x = gx.ravel()
        y = gy.ravel()
        z = np.full_like(x, 50.0)
        cls = np.full(x.size, 2, dtype=np.uint8)
        laz = _write_las(self.tmp / "g0.laz", x, y, z, classification=cls)
        tile = _make_tile("g0", laz, size_m=20.0, point_count=int(x.size))

        # Surveyed GCPs with known residuals dz = z_cloud(60) - z_gcp:
        # Errors: +0.10, -0.10, +0.30, +0.10 -> bias=+0.10, mae=0.15, rmse=sqrt(0.03)
        known_z_gcp = [59.90, 60.10, 59.70, 59.90]
        gcp_gdf = gpd.GeoDataFrame(
            [
                {"gcp_id": "P1", "elev_m": known_z_gcp[0], "geometry": Point(OX + 5.0, OY + 5.0)},
                {"gcp_id": "P2", "elev_m": known_z_gcp[1], "geometry": Point(OX + 10.0, OY + 5.0)},
                {"gcp_id": "P3", "elev_m": known_z_gcp[2], "geometry": Point(OX + 5.0, OY + 10.0)},
                {"gcp_id": "P4", "elev_m": known_z_gcp[3], "geometry": Point(OX + 15.0, OY + 15.0)},
            ],
            crs=UTM_CRS,
        )
        gcp_path = self.tmp / "gcps.gpkg"
        pyogrio.write_dataframe(gcp_gdf, str(gcp_path), driver="GPKG")

        sess = self.tmp / "sess_gcp"
        sess.mkdir()
        ctx = {
            "session_dir": str(sess),
            "crs": UTM_CRS,
            "z_shift_m": 10.0,
            "vector_path": str(gcp_path),
            "z_field": "elev_m",
            "gcp_search_radius_m": 2.0,
        }
        tile_vertical_datum(tile, ctx)
        res = barrier_vertical_datum(ctx)

        expected_dz = np.array([0.10, -0.10, 0.30, 0.10])
        expected_bias = float(np.mean(expected_dz))
        expected_mae = float(np.mean(np.abs(expected_dz)))
        expected_rmse = float(np.sqrt(np.mean(expected_dz ** 2)))
        expected_acc95 = 1.96 * expected_rmse

        self.assertEqual(res["count"], 4)
        self.assertAlmostEqual(res["bias_m"], expected_bias, places=4)
        self.assertAlmostEqual(res["mae_m"], expected_mae, places=4)
        self.assertAlmostEqual(res["rmse_z_m"], expected_rmse, places=4)
        self.assertAlmostEqual(res["accuracy_95_m"], expected_acc95, places=4)

        with Path(res["file"]).open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0]["count"]), 4)
        self.assertAlmostEqual(float(rows[0]["rmse_z_m"]), expected_rmse, places=4)
        self.assertAlmostEqual(float(rows[0]["accuracy_95_m"]), expected_acc95, places=4)

        with Path(res["residuals_csv"]).open("r", encoding="utf-8") as fh:
            res_rows = list(csv.DictReader(fh))
        self.assertEqual(len(res_rows), 4)


class ClassifyAboveGroundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cag_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _build_scene(self):
        rng = np.random.default_rng(123)
        # Bare-earth ground plane z = 100.0 + 0.05*(x - OX) across 40x40 m.
        gx, gy = np.meshgrid(OX + np.arange(0.5, 40.0, 1.0), OY + np.arange(0.5, 40.0, 1.0))
        x_g, y_g = gx.ravel(), gy.ravel()
        z_g = 100.0 + 0.05 * (x_g - OX)
        c_g = np.full(x_g.size, 2, dtype=np.uint8)

        # Noise points (class 7 low, class 18 high) must remain protected.
        x_n = OX + np.array([2.0, 3.0, 4.0, 5.0])
        y_n = OY + np.array([2.0, 3.0, 4.0, 5.0])
        z_n = np.array([95.0, 96.0, 140.0, 145.0])
        c_n = np.array([7, 7, 18, 18], dtype=np.uint8)

        # Low vegetation (HAG = 0.30 m -> class 3).
        x_lv = OX + np.linspace(2.0, 8.0, 20)
        y_lv = OY + np.full(20, 10.0)
        z_lv = 100.0 + 0.05 * (x_lv - OX) + 0.30
        c_lv = np.ones(20, dtype=np.uint8)

        # Medium vegetation (HAG = 1.20 m -> class 4).
        x_mv = OX + np.linspace(2.0, 8.0, 20)
        y_mv = OY + np.full(20, 14.0)
        z_mv = 100.0 + 0.05 * (x_mv - OX) + 1.20
        c_mv = np.ones(20, dtype=np.uint8)

        # High vegetation: 3D volumetric tree canopy (scattered in 3D sphere, low planarity -> class 5).
        n_tree = 250
        tx = OX + 10.0 + rng.uniform(-3.0, 3.0, n_tree)
        ty = OY + 28.0 + rng.uniform(-3.0, 3.0, n_tree)
        tz = 100.0 + 0.05 * (tx - OX) + rng.uniform(4.0, 10.0, n_tree)
        c_hv = np.ones(n_tree, dtype=np.uint8)

        # Building roof: dense flat planar grid 8x8 m at HAG = 6.0 m (high planarity -> class 6).
        rx, ry = np.meshgrid(OX + np.arange(24.0, 32.0, 0.5), OY + np.arange(20.0, 28.0, 0.5))
        x_b, y_b = rx.ravel(), ry.ravel()
        z_b = 100.0 + 0.05 * (x_b - OX) + 6.0
        c_b = np.ones(x_b.size, dtype=np.uint8)

        x = np.concatenate([x_g, x_n, x_lv, x_mv, tx, x_b])
        y = np.concatenate([y_g, y_n, y_lv, y_mv, ty, y_b])
        z = np.concatenate([z_g, z_n, z_lv, z_mv, tz, z_b])
        cls = np.concatenate([c_g, c_n, c_lv, c_mv, c_hv, c_b])

        slices = {
            "ground": slice(0, x_g.size),
            "noise": slice(x_g.size, x_g.size + x_n.size),
            "low_veg": slice(x_g.size + x_n.size, x_g.size + x_n.size + x_lv.size),
            "med_veg": slice(
                x_g.size + x_n.size + x_lv.size,
                x_g.size + x_n.size + x_lv.size + x_mv.size,
            ),
            "high_veg": slice(
                x_g.size + x_n.size + x_lv.size + x_mv.size,
                x_g.size + x_n.size + x_lv.size + x_mv.size + tx.size,
            ),
            "building": slice(x.size - x_b.size, x.size),
        }
        return x, y, z, cls, slices

    def test_classify_above_ground_idw_and_dtm_paths(self) -> None:
        from lynceus.nodes.lidar.terrain.classify_above_ground import (
            tile_classify_above_ground,
        )

        x, y, z, cls, slices = self._build_scene()
        laz = _write_las(self.tmp / "scene.laz", x, y, z, classification=cls)
        tile = _make_tile("scene", laz, size_m=40.0, point_count=int(x.size))

        # 1) Without DTM (local IDW from class 2 ground points).
        sess_idw = self.tmp / "sess_idw"
        sess_idw.mkdir()
        res_idw = tile_classify_above_ground(
            tile,
            {
                "session_dir": str(sess_idw),
                "low_veg_max_m": 0.5,
                "med_veg_max_m": 2.0,
                "min_building_height_m": 2.5,
                "planarity_threshold": 0.65,
            },
        )
        with laspy.open(res_idw["output"], laz_backend=_laz_backend()) as r:
            out_cls = np.asarray(r.read().classification)

        # Ground (2) and Noise (7/18) 100% protected.
        self.assertTrue(np.all(out_cls[slices["ground"]] == 2))
        np.testing.assert_array_equal(out_cls[slices["noise"]], np.array([7, 7, 18, 18]))
        # Vegetation classes 3, 4, 5.
        self.assertTrue(np.all(out_cls[slices["low_veg"]] == 3))
        self.assertTrue(np.all(out_cls[slices["med_veg"]] == 4))
        hv_cls = out_cls[slices["high_veg"]]
        self.assertGreater(float(np.mean(hv_cls == 5)), 0.85)
        # Building roof detected as class 6.
        bldg_cls = out_cls[slices["building"]]
        self.assertGreater(float(np.mean(bldg_cls == 6)), 0.90)

        # 2) With wired DTM GeoTIFF matching the exact ground plane.
        xs_grid = OX + np.arange(40) + 0.5
        dtm_arr = np.tile((100.0 + 0.05 * (xs_grid - OX)).astype(np.float32), (40, 1))
        dtm_tif = _write_geotiff(
            self.tmp / "dtm.tif", [dtm_arr], west=OX, north=OY + 40.0, res_x=1.0
        )
        sess_dtm = self.tmp / "sess_dtm"
        sess_dtm.mkdir()
        res_dtm = tile_classify_above_ground(
            tile,
            {
                "session_dir": str(sess_dtm),
                "raster_path": str(dtm_tif),
                "low_veg_max_m": 0.5,
                "med_veg_max_m": 2.0,
                "min_building_height_m": 2.5,
            },
        )
        with laspy.open(res_dtm["output"], laz_backend=_laz_backend()) as r:
            out_cls_dtm = np.asarray(r.read().classification)
        self.assertTrue(np.all(out_cls_dtm[slices["ground"]] == 2))
        self.assertTrue(np.all(out_cls_dtm[slices["low_veg"]] == 3))
        self.assertTrue(np.all(out_cls_dtm[slices["med_veg"]] == 4))
        self.assertGreater(float(np.mean(out_cls_dtm[slices["building"]] == 6)), 0.90)

    def test_classify_above_ground_rejects_multireturn_canopy_and_closes_gable_ridge(self) -> None:
        from lynceus.nodes.lidar.terrain.classify_above_ground import (
            tile_classify_above_ground,
        )

        rng = np.random.default_rng(77)
        # Bare-earth ground plane across 50x50 m at z = 100.0 m.
        gx, gy = np.meshgrid(OX + np.arange(0.5, 50.0, 1.0), OY + np.arange(0.5, 50.0, 1.0))
        x_g, y_g = gx.ravel(), gy.ravel()
        z_g = np.full(x_g.size, 100.0)
        c_g = np.full(x_g.size, 2, dtype=np.uint8)
        r_g = np.ones(x_g.size, dtype=np.uint8)

        # 1) Pitched gable roof: 10x8 m = 80 m², ridge at x = OX + 30.0, slope ~25°,
        # single returns (number_of_returns = 1).
        rx, ry = np.meshgrid(OX + np.arange(25.0, 35.1, 0.5), OY + np.arange(20.0, 28.1, 0.5))
        x_roof, y_roof = rx.ravel(), ry.ravel()
        slope = math.tan(math.radians(25.0))
        z_roof = 104.0 + slope * (5.0 - np.abs(x_roof - (OX + 30.0)))
        c_roof = np.ones(x_roof.size, dtype=np.uint8)
        r_roof = np.ones(x_roof.size, dtype=np.uint8)

        # 2) Multi-return planar canopy patch: 6x6 m = 36 m² flat layer, returns = 2..3.
        mx, my = np.meshgrid(OX + np.arange(4.0, 10.1, 0.5), OY + np.arange(4.0, 10.1, 0.5))
        x_mret, y_mret = mx.ravel(), my.ravel()
        z_mret = np.full(x_mret.size, 108.0)
        c_mret = np.ones(x_mret.size, dtype=np.uint8)
        r_mret = rng.choice(np.array([2, 3], dtype=np.uint8), size=x_mret.size)

        # 3) Small isolated single-return planar patch: 2.5x2.5 m (< min_building_area_m2 = 12 m²).
        sx, sy = np.meshgrid(OX + np.arange(4.0, 6.6, 0.5), OY + np.arange(35.0, 37.6, 0.5))
        x_small, y_small = sx.ravel(), sy.ravel()
        z_small = np.full(x_small.size, 107.0)
        c_small = np.ones(x_small.size, dtype=np.uint8)
        r_small = np.ones(x_small.size, dtype=np.uint8)

        # 4) Rough single-return tree crown: 5x5 m with +-0.35 m Z noise (> max_plane_roughness_m = 0.15 m).
        nx, ny = np.meshgrid(OX + np.arange(14.0, 19.1, 0.5), OY + np.arange(35.0, 40.1, 0.5))
        x_rough, y_rough = nx.ravel(), ny.ravel()
        z_rough = 109.0 + rng.uniform(-0.35, 0.35, size=x_rough.size)
        c_rough = np.ones(x_rough.size, dtype=np.uint8)
        r_rough = np.ones(x_rough.size, dtype=np.uint8)

        x = np.concatenate([x_g, x_roof, x_mret, x_small, x_rough])
        y = np.concatenate([y_g, y_roof, y_mret, y_small, y_rough])
        z = np.concatenate([z_g, z_roof, z_mret, z_small, z_rough])
        cls = np.concatenate([c_g, c_roof, c_mret, c_small, c_rough])
        nret = np.concatenate([r_g, r_roof, r_mret, r_small, r_rough])

        i0 = x_g.size
        s_roof = slice(i0, i0 + x_roof.size)
        i1 = i0 + x_roof.size
        s_mret = slice(i1, i1 + x_mret.size)
        i2 = i1 + x_mret.size
        s_small = slice(i2, i2 + x_small.size)
        i3 = i2 + x_small.size
        s_rough = slice(i3, i3 + x_rough.size)

        laz = _write_las(
            self.tmp / "forest_roof.laz",
            x,
            y,
            z,
            classification=cls,
            number_of_returns=nret,
        )
        tile = _make_tile("t_roof", laz, size_m=50.0, point_count=int(x.size))
        sess = self.tmp / "sess_roof"
        sess.mkdir()
        res = tile_classify_above_ground(tile, {"session_dir": str(sess)})
        with laspy.open(res["output"], laz_backend=_laz_backend()) as r:
            out_cls = np.asarray(r.read().classification)

        # Real gable roof (including ridge points closed over the seam) -> >90% class 6.
        self.assertGreater(float(np.mean(out_cls[s_roof] == 6)), 0.90)
        # Multi-return canopy rejected to high vegetation (class 5), zero buildings.
        self.assertEqual(int(np.sum(out_cls[s_mret] == 6)), 0)
        self.assertTrue(np.all(out_cls[s_mret] == 5))
        # Small <12 m² cluster rejected by min_building_area_m2.
        self.assertEqual(int(np.sum(out_cls[s_small] == 6)), 0)
        # Rough tree crown rejected by max_plane_roughness_m.
        self.assertLess(float(np.mean(out_cls[s_rough] == 6)), 0.05)


class GenerateDtmTinAndBreaklinesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="dtmtin_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_tin_exact_linear_plane_across_sparse_ground_points(self) -> None:
        from lynceus.nodes.lidar.terrain.generate_dtm import (
            barrier_generate_dtm,
            tile_generate_dtm,
        )

        # Sparse ground points every 10 m on a sloped plane z = 100 + 0.2*(x-OX) + 0.1*(y-OY).
        gx, gy = np.meshgrid(OX + np.arange(0.0, 41.0, 10.0), OY + np.arange(0.0, 41.0, 10.0))
        x = gx.ravel()
        y = gy.ravel()
        z = 100.0 + 0.2 * (x - OX) + 0.1 * (y - OY)
        cls = np.full(x.size, 2, dtype=np.uint8)

        laz = _write_las(self.tmp / "sparse_gnd.laz", x, y, z, classification=cls)
        tile = _make_tile("t_tin", laz, size_m=40.0, point_count=int(x.size))

        sess = self.tmp / "sess_tin"
        sess.mkdir()
        ctx = {
            "session_dir": str(sess),
            "crs": UTM_CRS,
            "resolution": 1.0,
            "interpolation_method": "tin",
            "hole_fill_enabled": False,
            "smooth_enabled": False,
        }
        res_tile = tile_generate_dtm(tile, ctx)
        with rasterio.open(res_tile["output"]) as ds:
            arr = ds.read(1)
            tr = ds.transform

        self.assertEqual(arr.shape, (40, 40))
        # Every interior pixel must match the analytical plane within 1e-3 m (no empty gaps).
        self.assertTrue(np.all(arr != -9999.0))
        cx = tr.c + (np.arange(40) + 0.5) * tr.a
        cy = tr.f + (np.arange(40) + 0.5) * tr.e
        xx, yy = np.meshgrid(cx, cy)
        expected = 100.0 + 0.2 * (xx - OX) + 0.1 * (yy - OY)
        np.testing.assert_allclose(arr, expected, atol=1e-3)

        # Full barrier mosaic runs cleanly.
        res_bar = barrier_generate_dtm(ctx)
        self.assertTrue(Path(res_bar["file"]).is_file())

    def test_tin_with_3d_breakline_and_water_polygon_flattening(self) -> None:
        from lynceus.nodes.lidar.terrain.generate_dtm import (
            barrier_generate_dtm,
            tile_generate_dtm,
        )

        # Ground at z = 100.0 across 40x40 m, with a hole (no returns) inside lake [24..34, 24..34].
        gx, gy = np.meshgrid(OX + np.arange(0.5, 40.0, 2.0), OY + np.arange(0.5, 40.0, 2.0))
        x = gx.ravel()
        y = gy.ravel()
        in_lake = (x >= OX + 24.0) & (x <= OX + 34.0) & (y >= OY + 24.0) & (y <= OY + 34.0)
        x = x[~in_lake]
        y = y[~in_lake]
        z = np.full_like(x, 100.0)
        cls = np.full(x.size, 2, dtype=np.uint8)
        laz = _write_las(self.tmp / "lake_ridge.laz", x, y, z, classification=cls)
        tile = _make_tile("t_bw", laz, size_m=40.0, point_count=int(x.size))

        # Vector layer with BOTH a 3D breakline ridge (z=105.0 along y = OY+10.5, pixel centers)
        # AND a water polygon (explicit elevation 98.5 m covering [24..34, 24..34]).
        ridge = LineString([(OX + 2.5, OY + 10.5, 105.0), (OX + 18.5, OY + 10.5, 105.0)])
        water = box(OX + 24.0, OY + 24.0, OX + 34.0, OY + 34.0)
        vec_gdf = gpd.GeoDataFrame(
            [
                {"kind": "ridge", "elevation": np.nan, "geometry": ridge},
                {"kind": "water", "elevation": 98.5, "geometry": water},
            ],
            crs=UTM_CRS,
        )
        vec_path = self.tmp / "breaklines_water.gpkg"
        pyogrio.write_dataframe(vec_gdf, str(vec_path), driver="GPKG")

        sess = self.tmp / "sess_bw"
        sess.mkdir()
        ctx = {
            "session_dir": str(sess),
            "crs": UTM_CRS,
            "resolution": 1.0,
            "interpolation_method": "tin",
            "vector_path": str(vec_path),
            "hole_fill_enabled": False,
            "smooth_enabled": False,
        }
        tile_generate_dtm(tile, ctx)
        res = barrier_generate_dtm(ctx)

        with rasterio.open(res["file"]) as ds:
            arr = ds.read(1)
            tr = ds.transform

        # Sample along the 3D breakline ridge (x=OX+10.5, y=OY+10.5) -> 105.0 m.
        col_r, row_r = ~tr * (OX + 10.5, OY + 10.5)
        self.assertAlmostEqual(float(arr[int(row_r), int(col_r)]), 105.0, delta=0.5)

        # All interior lake pixels (e.g. [26..32, 26..32]) must be flattened to 98.5 m.
        c0, r1 = ~tr * (OX + 26.0, OY + 26.0)
        c1, r0 = ~tr * (OX + 32.0, OY + 32.0)
        lake_patch = arr[int(r0) : int(r1), int(c0) : int(c1)]
        self.assertTrue(lake_patch.size > 0)
        np.testing.assert_allclose(lake_patch, 98.5, atol=1e-4)


class ColorizePointCloudTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="color_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_colorize_upgrades_pdrf_scales_uint8_and_reprojects_crs(self) -> None:
        from lynceus.nodes.lidar.clean.colorize_cloud import tile_colorize_cloud

        # Point cloud in UTM 19N, PDRF 6 (LAS 1.4, NO RGB!).
        x = OX + np.array([5.5, 15.5, 25.5])
        y = OY + np.array([5.5, 15.5, 25.5])
        z = np.array([10.0, 12.0, 14.0])
        cls = np.array([2, 5, 6], dtype=np.uint8)
        gps = np.array([100.1, 100.2, 100.3], dtype=np.float64)
        laz = _write_las(
            self.tmp / "pdrf6.laz",
            x,
            y,
            z,
            classification=cls,
            gps_time=gps,
            point_format=6,
            version="1.4",
            crs=UTM_CRS,
        )
        tile = _make_tile("c0", laz, size_m=40.0, point_count=3)

        # uint8 RGB orthomosaic in EPSG:4326 (different CRS!) with uniform R=255, G=128, B=0.
        utm_box = gpd.GeoDataFrame(
            [{"geometry": box(OX - 200, OY - 200, OX + 200, OY + 200)}],
            crs=UTM_CRS,
        ).to_crs("EPSG:4326")
        w, s, e, n = utm_box.total_bounds
        r_b = np.full((16, 16), 255, dtype=np.uint8)
        g_b = np.full((16, 16), 128, dtype=np.uint8)
        b_b = np.full((16, 16), 0, dtype=np.uint8)
        ortho = _write_geotiff(
            self.tmp / "ortho_4326.tif",
            [r_b, g_b, b_b],
            west=float(w),
            north=float(n),
            res_x=float((e - w) / 16.0),
            res_y=float((n - s) / 16.0),
            crs="EPSG:4326",
            dtype="uint8",
            nodata=None,
        )

        sess = self.tmp / "sess_col"
        sess.mkdir()
        res = tile_colorize_cloud(
            tile,
            {
                "session_dir": str(sess),
                "crs": UTM_CRS,
                "imagery_path": str(ortho),
                "sampling": "bilinear",
            },
        )
        self.assertEqual(res["point_format"], 7)  # PDRF 6 -> 7
        self.assertEqual(res["colorized"], 3)

        with laspy.open(res["output"], laz_backend=_laz_backend()) as reader:
            self.assertEqual(int(reader.header.point_format.id), 7)
            pts = reader.read()
        np.testing.assert_array_equal(np.asarray(pts.red), np.full(3, 65535, dtype=np.uint16))
        np.testing.assert_array_equal(np.asarray(pts.green), np.full(3, 128 * 257, dtype=np.uint16))
        np.testing.assert_array_equal(np.asarray(pts.blue), np.zeros(3, dtype=np.uint16))
        np.testing.assert_array_equal(np.asarray(pts.classification), cls)
        np.testing.assert_allclose(np.asarray(pts.gps_time), gps, atol=1e-6)

        # Also test PDRF 0 -> PDRF 2 and empty tile format parity.
        laz0 = _write_las(
            self.tmp / "pdrf0.laz",
            x[:1],
            y[:1],
            z[:1],
            point_format=0,
            version="1.2",
            crs=UTM_CRS,
        )
        t0 = _make_tile("c_p0", laz0, size_m=40.0, point_count=1)
        res0 = tile_colorize_cloud(
            t0,
            {"session_dir": str(self.tmp / "sess_p0"), "crs": UTM_CRS, "raster_path": str(ortho)},
        )
        self.assertEqual(res0["point_format"], 2)

        empty_laz = _write_las(
            self.tmp / "empty6.laz",
            np.empty(0),
            np.empty(0),
            np.empty(0),
            point_format=6,
            version="1.4",
            crs=UTM_CRS,
        )
        te = _make_tile("c_empty", empty_laz, size_m=40.0, point_count=0)
        rese = tile_colorize_cloud(
            te,
            {"session_dir": str(self.tmp / "sess_e"), "crs": UTM_CRS, "raster_path": str(ortho)},
        )
        with laspy.open(rese["output"], laz_backend=_laz_backend()) as reader:
            self.assertEqual(int(reader.header.point_format.id), 7)


class ExportPointCloudFormatsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="expfmt_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_export_laz_las_and_xyz_formats(self) -> None:
        from lynceus.nodes.lidar.output.export_point_cloud import (
            barrier_export_point_cloud,
        )

        # Two tiles with overlapping buffer points (x=9 and x=10).
        t1_path = _write_las(
            self.tmp / "t1.laz",
            np.array([1.25, 9.5, 10.5]),
            np.array([2.0, 2.0, 2.0]),
            np.array([10.1, 11.2, 12.3]),
            classification=np.array([2, 5, 5], dtype=np.uint8),
            intensity=np.array([100, 200, 300], dtype=np.uint16),
            rgb=(
                np.array([1000, 2000, 3000], dtype=np.uint16),
                np.array([4000, 5000, 6000], dtype=np.uint16),
                np.array([7000, 8000, 9000], dtype=np.uint16),
            ),
            point_format=7,
            version="1.4",
        )
        t2_path = _write_las(
            self.tmp / "t2.laz",
            np.array([9.5, 10.5, 15.75]),
            np.array([2.0, 2.0, 2.0]),
            np.array([11.2, 12.3, 13.4]),
            classification=np.array([5, 2, 6], dtype=np.uint8),
            intensity=np.array([200, 300, 400], dtype=np.uint16),
            rgb=(
                np.array([2000, 3000, 4000], dtype=np.uint16),
                np.array([5000, 6000, 7000], dtype=np.uint16),
                np.array([8000, 9000, 10000], dtype=np.uint16),
            ),
            point_format=7,
            version="1.4",
        )
        sources = [
            {
                "point_cloud_dir": "",
                "tiles": [
                    {
                        "tile_id": "t1",
                        "file": str(t1_path),
                        "core_x_min": 0.0,
                        "core_x_max": 10.0,
                        "core_y_min": 0.0,
                        "core_y_max": 10.0,
                    },
                    {
                        "tile_id": "t2",
                        "file": str(t2_path),
                        "core_x_min": 10.0,
                        "core_x_max": 20.0,
                        "core_y_min": 0.0,
                        "core_y_max": 10.0,
                    },
                ],
            }
        ]

        # 1) Default LAZ.
        res_laz = barrier_export_point_cloud(
            {
                "session_dir": str(self.tmp / "s_laz"),
                "node_iid": "e_laz",
                "_point_cloud_sources": sources,
            }
        )
        self.assertTrue(res_laz["file"].endswith(".laz"))
        self.assertEqual(res_laz["count"], 4)

        # 2) Uncompressed LAS.
        res_las = barrier_export_point_cloud(
            {
                "session_dir": str(self.tmp / "s_las"),
                "node_iid": "e_las",
                "export_format": "las",
                "_point_cloud_sources": sources,
            }
        )
        self.assertTrue(res_las["file"].endswith(".las"))
        self.assertEqual(res_las["count"], 4)
        with laspy.open(res_las["file"]) as reader:
            self.assertEqual(int(reader.header.point_count), 4)
            self.assertFalse(reader.header.are_points_compressed)

        # 3) ASCII XYZ with comma delimiter, header, and attributes.
        res_xyz = barrier_export_point_cloud(
            {
                "session_dir": str(self.tmp / "s_xyz"),
                "node_iid": "e_xyz",
                "export_format": "xyz",
                "xyz_delimiter": ",",
                "xyz_include_header": True,
                "xyz_include_attributes": True,
                "xyz_precision": 2,
                "_point_cloud_sources": sources,
            }
        )
        xyz_path = Path(res_xyz["file"])
        self.assertTrue(xyz_path.name.endswith(".xyz"))
        self.assertEqual(res_xyz["count"], 4)
        lines = [ln for ln in xyz_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)  # 1 header + 4 points
        self.assertEqual(lines[0], "X,Y,Z,classification,intensity,red,green,blue")
        self.assertEqual(lines[1], "1.25,2.00,10.10,2,100,1000,4000,7000")

        # Reuse check on existing XYZ file.
        res_xyz_reuse = barrier_export_point_cloud(
            {
                "session_dir": str(self.tmp / "s_xyz"),
                "node_iid": "e_xyz",
                "export_format": "xyz",
                "xyz_include_header": True,
                "_point_cloud_sources": sources,
            }
        )
        self.assertEqual(res_xyz_reuse["count"], 4)

        # 4) Pure 3-column XYZ without header/attributes.
        res_xyz3 = barrier_export_point_cloud(
            {
                "session_dir": str(self.tmp / "s_xyz3"),
                "node_iid": "e_xyz3",
                "export_format": "xyz",
                "xyz_delimiter": " ",
                "xyz_include_header": False,
                "xyz_include_attributes": False,
                "xyz_precision": 3,
                "_point_cloud_sources": sources,
            }
        )
        lines3 = [
            ln for ln in Path(res_xyz3["file"]).read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        self.assertEqual(len(lines3), 4)
        self.assertEqual(len(lines3[0].split(" ")), 3)


if __name__ == "__main__":
    unittest.main()
