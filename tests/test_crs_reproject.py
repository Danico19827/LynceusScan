# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for automatic/custom metric CRS reprojection during LiDAR tiling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np
import pyproj

from lynceus.processing.controller_reuse import _node_fingerprints
from lynceus.processing.controller_tiling import (
    _enrich_tiling_plan_crs,
    _tiling_param_tag,
)
from lynceus.processing.crs_metric import (
    CRS_MODE_AUTO_UTM,
    CRS_MODE_CUSTOM,
    CRS_MODE_SOURCE,
    is_distorted_mercator,
    plan_metric_crs,
    utm_epsg_for_lonlat,
)
from lynceus.processing.tiler import LiDARTiler, _crs_from_rasterio

LOAD = "lynceus.nodes.lidar.source.load_las_laz"
DTM = "lynceus.nodes.lidar.terrain.generate_dtm"


def _write_synthetic_cloud(
    path: Path,
    *,
    version: str = "1.4",
    point_format: int = 6,
    crs_epsg: int | None = 3857,
    lon_bounds: tuple[float, float] = (-147.62, -147.59),
    lat_bounds: tuple[float, float] = (64.82, 64.84),
    n: int = 600,
    use_geokeys: bool = False,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Write a synthetic LAS/LAZ cloud from WGS84 coords and return source XYZ + ref UTM6."""
    rng = np.random.default_rng(42)
    lons = rng.uniform(lon_bounds[0], lon_bounds[1], n)
    lats = rng.uniform(lat_bounds[0], lat_bounds[1], n)
    z = rng.uniform(120.0, 220.0, n).round(3)

    if crs_epsg == 4326:
        xs, ys = lons, lats
    elif crs_epsg is not None:
        tr = pyproj.Transformer.from_crs(4326, crs_epsg, always_xy=True)
        xs, ys = tr.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
    else:
        xs = np.linspace(500000.0, 501500.0, n)
        ys = np.linspace(7190000.0, 7191500.0, n)

    header = laspy.LasHeader(point_format=point_format, version=version)
    if crs_epsg == 4326:
        header.scales = np.array([1e-7, 1e-7, 0.001])
        header.offsets = np.array([float(np.floor(xs.min())), float(np.floor(ys.min())), 0.0])
    else:
        header.scales = np.array([0.01, 0.01, 0.001])
        header.offsets = np.array([float(np.floor(xs.min())), float(np.floor(ys.min())), 0.0])

    if crs_epsg is not None:
        if use_geokeys:
            from laspy.vlrs.known import GeoKeyDirectoryVlr, GeoKeyEntryStruct

            vlr = GeoKeyDirectoryVlr()
            key = GeoKeyEntryStruct()
            key.id = 2048 if crs_epsg == 4326 else 3072
            key.tiff_tag_location = 0
            key.count = 1
            key.value_offset = crs_epsg
            vlr.geo_keys = [key]
            vlr.geo_keys_header.number_of_keys = 1
            header.vlrs.append(vlr)
        else:
            header.add_crs(pyproj.CRS.from_epsg(crs_epsg))

    rec = laspy.ScaleAwarePointRecord.zeros(
        n,
        point_format=header.point_format,
        scales=header.scales,
        offsets=header.offsets,
    )
    rec.x = xs
    rec.y = ys
    rec.z = z
    rec.intensity = (np.arange(n) * 7 % 65000).astype(np.uint16)
    rec.classification = np.where(np.arange(n) % 3 == 0, 2, 5).astype(np.uint8)
    rec.return_number = ((np.arange(n) % 2) + 1).astype(np.uint8)
    rec.number_of_returns = np.full(n, 2, dtype=np.uint8)

    with laspy.open(str(path), mode="w", header=header) as writer:
        writer.write_points(rec)

    return path, np.asarray(rec.x), np.asarray(rec.y), np.asarray(rec.z), np.asarray(rec.classification)


class UtmZoneAndPlanTests(unittest.TestCase):
    def test_utm_zones_and_exceptions(self) -> None:
        self.assertEqual(utm_epsg_for_lonlat(-147.56, 64.83), 32606)
        self.assertEqual(utm_epsg_for_lonlat(-58.38, -34.60), 32721)
        self.assertEqual(utm_epsg_for_lonlat(5.0, 60.0), 32632)
        self.assertEqual(utm_epsg_for_lonlat(15.0, 78.0), 32633)

    def test_is_distorted_mercator_vs_tmerc(self) -> None:
        self.assertTrue(is_distorted_mercator(pyproj.CRS.from_epsg(3857)))
        self.assertTrue(is_distorted_mercator(pyproj.CRS.from_epsg(3395)))
        self.assertFalse(is_distorted_mercator(pyproj.CRS.from_epsg(32606)))
        self.assertFalse(is_distorted_mercator(pyproj.CRS.from_epsg(26910)))

    def test_plan_web_mercator_fairbanks(self) -> None:
        plan = plan_metric_crs(
            "EPSG:3857",
            (-16446153.0, 9560132.0, -16395089.0, 9623326.0),
        )
        self.assertTrue(plan.active)
        self.assertEqual(plan.source_crs, "EPSG:3857")
        self.assertEqual(plan.target_crs, "EPSG:32606")
        self.assertEqual(plan.reason, "web_mercator")
        self.assertAlmostEqual(plan.linear_scale, 2.35, delta=0.05)
        self.assertAlmostEqual(plan.area_scale, 5.53, delta=0.20)
        self.assertIsNotNone(plan.target_bounds)
        assert plan.target_bounds is not None
        tx0, ty0, tx1, ty1 = plan.target_bounds
        self.assertGreater(tx1 - tx0, 20_000.0)
        self.assertGreater(ty1 - ty0, 20_000.0)

    def test_plan_geographic_degrees(self) -> None:
        plan = plan_metric_crs("EPSG:4326", (-58.42, -34.64, -58.38, -34.60))
        self.assertTrue(plan.active)
        self.assertEqual(plan.reason, "geographic")
        self.assertEqual(plan.target_crs, "EPSG:32721")
        self.assertTrue(plan.source_is_geographic)
        self.assertFalse(plan.target_is_geographic)

    def test_plan_noop_and_boundary_guards(self) -> None:
        utm = plan_metric_crs("EPSG:32606", (450000.0, 7180000.0, 460000.0, 7190000.0))
        self.assertFalse(utm.active)
        self.assertEqual(utm.reason, "already_metric")

        no_crs = plan_metric_crs("", (0.0, 0.0, 100.0, 100.0))
        self.assertFalse(no_crs.active)
        self.assertEqual(no_crs.reason, "no_crs")

        opt_out = plan_metric_crs(
            "EPSG:3857",
            (-16446153.0, 9560132.0, -16395089.0, 9623326.0),
            mode=CRS_MODE_SOURCE,
        )
        self.assertFalse(opt_out.active)
        self.assertEqual(opt_out.reason, "source_mode")

        tr = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
        wx0, wy0 = tr.transform(-155.0, 64.0)
        wx1, wy1 = tr.transform(-140.0, 65.0)
        wide = plan_metric_crs("EPSG:3857", (wx0, wy0, wx1, wy1))
        self.assertFalse(wide.active)
        self.assertEqual(wide.reason, "multi_zone")

        polar = plan_metric_crs("EPSG:4326", (-10.0, 86.0, -9.0, 87.0))
        self.assertFalse(polar.active)
        self.assertEqual(polar.reason, "polar")

    def test_plan_custom_crs_and_strict_errors(self) -> None:
        plan = plan_metric_crs(
            "EPSG:3857",
            (-16446153.0, 9560132.0, -16395089.0, 9623326.0),
            mode=CRS_MODE_CUSTOM,
            custom_crs="EPSG:32607",
            strict=True,
        )
        self.assertTrue(plan.active)
        self.assertEqual(plan.target_crs, "EPSG:32607")
        self.assertEqual(plan.reason, "custom")

        with self.assertRaises(ValueError):
            plan_metric_crs("EPSG:3857", (0, 0, 10, 10), mode=CRS_MODE_CUSTOM, custom_crs="", strict=True)
        with self.assertRaises(ValueError):
            plan_metric_crs("EPSG:3857", (0, 0, 10, 10), mode=CRS_MODE_CUSTOM, custom_crs="NOT_A_CRS", strict=True)
        with self.assertRaises(ValueError):
            plan_metric_crs("", (0, 0, 10, 10), mode=CRS_MODE_CUSTOM, custom_crs="EPSG:32606", strict=True)


class TilerReprojectionTests(unittest.TestCase):
    def test_auto_utm_reprojects_epsg3857_las14_wkt_and_preserves_attrs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, sx, sy, sz, scls = _write_synthetic_cloud(
                root / "src.las", version="1.4", point_format=6, crs_epsg=3857
            )
            tr = pyproj.Transformer.from_crs(3857, 32606, always_xy=True)
            ref_x, ref_y = tr.transform(sx, sy)

            result = LiDARTiler(
                src,
                root / "tiles_utm",
                tile_size=100.0,
                buffer_m=0.0,
                output_format="las",
            ).run()
            self.assertEqual(result.crs, "EPSG:32606")
            self.assertEqual(result.reproject_crs, "EPSG:32606")
            self.assertTrue(result.source_meta.get("reprojected_on_the_fly"))
            self.assertEqual(result.source_meta.get("crs_original"), "EPSG:3857")
            self.assertEqual(result.source_meta.get("crs_resolved"), "EPSG:32606")
            self.assertGreater(len(result.tiles_generated), 0)

            all_tx, all_ty, all_tz, all_tcls = [], [], [], []
            for tile in result.tiles_generated:
                with laspy.open(tile["file"]) as reader:
                    parsed = reader.header.parse_crs()
                    self.assertIsNotNone(parsed)
                    self.assertEqual(parsed.to_epsg(), 32606)
                    rast_crs = _crs_from_rasterio(reader.header)
                    self.assertIsNotNone(rast_crs)
                    self.assertEqual(
                        pyproj.CRS.from_user_input(rast_crs).to_epsg(), 32606
                    )
                    pts = reader.read()
                    all_tx.append(np.asarray(pts.x))
                    all_ty.append(np.asarray(pts.y))
                    all_tz.append(np.asarray(pts.z))
                    all_tcls.append(np.asarray(pts.classification))

            tx = np.concatenate(all_tx)
            ty = np.concatenate(all_ty)
            tz = np.concatenate(all_tz)
            tcls = np.concatenate(all_tcls)
            self.assertEqual(len(tx), len(sx))

            # Compare sorted coordinates & Z/class bit-exactness across tile splits.
            order_ref = np.lexsort((sz, ref_y, ref_x))
            order_got = np.lexsort((tz, ty, tx))
            self.assertLess(float(np.abs(tx[order_got] - ref_x[order_ref]).max()), 0.005)
            self.assertLess(float(np.abs(ty[order_got] - ref_y[order_ref]).max()), 0.005)
            np.testing.assert_allclose(tz[order_got], sz[order_ref], atol=1e-6)
            np.testing.assert_array_equal(tcls[order_got], scls[order_ref])

            # Opting out via source mode yields more Mercator tiles due to stretch.
            src_res = LiDARTiler(
                src,
                root / "tiles_src",
                tile_size=100.0,
                buffer_m=0.0,
                output_format="las",
                reproject_mode=CRS_MODE_SOURCE,
            ).run()
            self.assertEqual(pyproj.CRS.from_user_input(src_res.crs).to_epsg(), 3857)
            self.assertEqual(src_res.reproject_crs, "")
            self.assertGreater(len(src_res.tiles_generated), len(result.tiles_generated))

    def test_auto_utm_reprojects_epsg3857_las12_geokeys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, sx, sy, _, _ = _write_synthetic_cloud(
                root / "legacy12.las",
                version="1.2",
                point_format=3,
                crs_epsg=3857,
                use_geokeys=True,
                n=300,
            )
            result = LiDARTiler(
                src,
                root / "tiles",
                tile_size=100.0,
                buffer_m=0.0,
                output_format="las",
            ).run()
            self.assertEqual(result.crs, "EPSG:32606")
            self.assertGreater(len(result.tiles_generated), 0)
            with laspy.open(result.tiles_generated[0]["file"]) as reader:
                parsed = reader.header.parse_crs()
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed.to_epsg(), 32606)

    def test_auto_utm_reprojects_geographic_epsg4326(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, sx, sy, sz, _ = _write_synthetic_cloud(
                root / "geo.las",
                version="1.4",
                point_format=6,
                crs_epsg=4326,
                lon_bounds=(-58.405, -58.395),
                lat_bounds=(-34.615, -34.605),
                n=400,
            )
            tr = pyproj.Transformer.from_crs(4326, 32721, always_xy=True)
            ref_x, ref_y = tr.transform(sx, sy)

            result = LiDARTiler(
                src,
                root / "tiles",
                tile_size=100.0,
                buffer_m=0.0,
                output_format="las",
            ).run()
            self.assertEqual(result.crs, "EPSG:32721")
            self.assertTrue(result.source_meta.get("reprojected_on_the_fly"))
            mins = result.source_meta["mins"]
            self.assertGreater(mins[0], 300_000.0)
            self.assertGreater(mins[1], 6_000_000.0)

            got_x, got_y, got_z = [], [], []
            for tile in result.tiles_generated:
                with laspy.open(tile["file"]) as reader:
                    pts = reader.read()
                    got_x.append(np.asarray(pts.x))
                    got_y.append(np.asarray(pts.y))
                    got_z.append(np.asarray(pts.z))
            order_ref = np.lexsort((sz, ref_y, ref_x))
            tx = np.concatenate(got_x)
            ty = np.concatenate(got_y)
            tz = np.concatenate(got_z)
            order_got = np.lexsort((tz, ty, tx))
            self.assertLess(float(np.abs(tx[order_got] - ref_x[order_ref]).max()), 0.005)
            self.assertLess(float(np.abs(ty[order_got] - ref_y[order_ref]).max()), 0.005)

    def test_cache_hit_and_mode_switch_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, *_ = _write_synthetic_cloud(root / "src.las", n=250)
            out_dir = root / "tiles"
            first = LiDARTiler(
                src, out_dir, tile_size=100.0, buffer_m=0.0, output_format="las"
            ).run()
            manifest = out_dir / "tiling_manifest.json"
            mtime1 = manifest.stat().st_mtime

            second = LiDARTiler(
                src, out_dir, tile_size=100.0, buffer_m=0.0, output_format="las"
            ).run()
            self.assertEqual(manifest.stat().st_mtime, mtime1)
            self.assertEqual(second.reproject_crs, "EPSG:32606")
            self.assertEqual(len(second.tiles_generated), len(first.tiles_generated))

            # Switching mode on the same dir invalidates cleanly.
            third = LiDARTiler(
                src,
                out_dir,
                tile_size=100.0,
                buffer_m=0.0,
                output_format="las",
                reproject_mode=CRS_MODE_SOURCE,
            ).run()
            self.assertEqual(pyproj.CRS.from_user_input(third.crs).to_epsg(), 3857)
            self.assertEqual(third.reproject_crs, "")

    def test_custom_mode_reprojects_and_validates_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, *_ = _write_synthetic_cloud(root / "src.las", n=200)
            out = LiDARTiler(
                src,
                root / "custom",
                tile_size=100.0,
                buffer_m=0.0,
                output_format="las",
                reproject_mode=CRS_MODE_CUSTOM,
                target_crs="EPSG:32607",
            ).run()
            self.assertEqual(out.crs, "EPSG:32607")
            self.assertEqual(out.reproject_crs, "EPSG:32607")

            with self.assertRaises(ValueError):
                LiDARTiler(
                    src,
                    root / "bad",
                    output_format="las",
                    reproject_mode=CRS_MODE_CUSTOM,
                    target_crs="NOT_A_VALID_CRS",
                ).run()

            no_crs, *_ = _write_synthetic_cloud(root / "nocrs.las", crs_epsg=None, n=100)
            with self.assertRaises(ValueError):
                LiDARTiler(
                    no_crs,
                    root / "bad2",
                    output_format="las",
                    reproject_mode=CRS_MODE_CUSTOM,
                    target_crs="EPSG:32606",
                ).run()

    def test_subdivision_and_sparse_merge_work_with_reprojection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, *_ = _write_synthetic_cloud(root / "src.las", n=800)
            out = LiDARTiler(
                src,
                root / "sub_merge",
                tile_size=150.0,
                buffer_m=5.0,
                max_points_per_tile=150,
                merge_sparse_below=120,
                output_format="las",
            ).run()
            self.assertEqual(out.crs, "EPSG:32606")
            self.assertGreater(len(out.tiles_generated), 0)
            self.assertEqual(out.total_points, 800)
            for tile in out.tiles_generated:
                self.assertGreater(tile["x_min"], 300_000.0)


class FingerprintAndControllerTests(unittest.TestCase):
    def test_param_tag_and_enrich_isolate_reprojection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, *_ = _write_synthetic_cloud(Path(tmp) / "merc.las", n=120)
            plan = _enrich_tiling_plan_crs(
                ["L"], {"L": str(src)}, {"L": {"reproject_mode": CRS_MODE_AUTO_UTM}}
            )
            self.assertEqual(plan["L"]["_effective_reproject_crs"], "EPSG:32606")
            tag_utm = _tiling_param_tag(plan["L"])
            tag_src = _tiling_param_tag({"_effective_reproject_crs": ""})
            self.assertTrue(tag_utm.startswith("p"))
            self.assertEqual(tag_src, "")
            self.assertNotEqual(tag_utm, tag_src)

            opt_out = _enrich_tiling_plan_crs(
                ["L"], {"L": str(src)}, {"L": {"reproject_mode": CRS_MODE_SOURCE}}
            )
            self.assertEqual(opt_out["L"]["_effective_reproject_crs"], "")

    def test_node_fingerprints_separate_reprojected_vs_raw(self) -> None:
        nodes = ["L", "D"]
        edges = [("L", "D", "point_cloud", "point_cloud")]
        modules = {"L": LOAD, "D": DTM}
        fp_raw = _node_fingerprints(
            nodes, edges, {}, {"L": "fp123"},
            modules=modules, registry=None, operator=None, source_crss={},
        )
        fp_utm = _node_fingerprints(
            nodes, edges, {}, {"L": "fp123"},
            modules=modules, registry=None, operator=None, source_crss={"L": "EPSG:32606"},
        )
        self.assertNotEqual(fp_raw["D"], fp_utm["D"])


if __name__ == "__main__":
    unittest.main()
