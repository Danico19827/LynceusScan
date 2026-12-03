# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Comprehensive verification suite for Bloque A (ETL taxonomy, ports,
scalable tabular ops, Input Vector, Clip/Mask Raster, Clip by Polygon AOI,
and Zonal Statistics)."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np


def _write_test_geotiff(
    path: Path,
    arrays: list[np.ndarray],
    *,
    west: float = 0.0,
    north: float = 10.0,
    res: float = 1.0,
    crs: str = "EPSG:32619",
    nodata: float | int | None = -9999.0,
    dtype: str = "float32",
    descriptions: tuple[str, ...] = (),
) -> None:
    import rasterio
    from affine import Affine

    h, w = arrays[0].shape
    transform = Affine.translation(west, north) * Affine.scale(res, -res)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=len(arrays),
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        for idx, arr in enumerate(arrays, start=1):
            dst.write(arr.astype(dtype), idx)
            if idx <= len(descriptions) and descriptions[idx - 1]:
                dst.set_band_description(idx, descriptions[idx - 1])


def _write_gpkg_polygons(
    path: Path,
    records: list[dict],
    *,
    crs: str = "EPSG:32619",
    layer: str = "zones",
) -> None:
    import geopandas as gpd
    import pyogrio

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    pyogrio.write_dataframe(gdf, str(path), driver="GPKG", layer=layer)


class PortAndStepContractTests(unittest.TestCase):
    def test_imagery_and_subtype_compatibility(self) -> None:
        from lynceus.nodes.ports import PortType, can_connect, get_spec

        spec = get_spec(PortType.IMAGERY.value)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.viewer_kind, "raster")
        self.assertTrue(can_connect(PortType.IMAGERY, PortType.IMAGERY))
        self.assertTrue(can_connect(PortType.IMAGERY, PortType.RASTER))

        for sub in (PortType.IMAGERY,):
            with self.subTest(subtype=sub.value):
                self.assertTrue(can_connect(sub, PortType.RASTER))
                self.assertFalse(can_connect(PortType.RASTER, sub))

        self.assertTrue(can_connect(PortType.VECTOR, PortType.TABLE))
        self.assertTrue(can_connect(PortType.RASTER, PortType.DATA))
        self.assertTrue(can_connect(PortType.TABLE, PortType.DATA))

        self.assertFalse(can_connect(PortType.POINT_CLOUD, PortType.RASTER))
        self.assertFalse(can_connect(PortType.TABLE, PortType.VECTOR))
        self.assertFalse(can_connect(PortType.VECTOR, PortType.IMAGERY))

    def test_inject_input_paths_sets_target_port_key(self) -> None:
        from lynceus.nodes.ports import PortType
        from lynceus.processing.steps import _inject_input_paths

        def caps_of(_iid: str):
            return (
                "lynceus.nodes.lidar.terrain.generate_dtm",
                {"output_files": {"raster": "dtm_mosaic.tif"}},
            )

        ctx = {"session_dir": "/tmp/sess"}
        _inject_input_paths(
            ctx,
            "lynceus.nodes.raster.ops.zonal_statistics",
            [("dtm1", "zs1", PortType.RASTER, PortType.RASTER)],
            caps_of,
        )
        expected = str(Path("/tmp/sess") / "dtm_mosaic.tif")
        self.assertEqual(ctx["raster_path"], expected)
        self.assertEqual(ctx["in0_path"], expected)


class NodeLibraryTaxonomyTests(unittest.TestCase):
    def test_top_category_order_and_leaf_badge(self) -> None:
        from PySide6.QtWidgets import QApplication, QTreeWidget

        from lynceus.ui.node_library import populate_library
        from lynceus.ui.nodes.node_item import _category_badge

        _app = QApplication.instance() or QApplication([])
        tree = QTreeWidget()
        try:
            populate_library(tree)
            roots = [
                tree.topLevelItem(i).text(0)
                for i in range(tree.topLevelItemCount())
            ]
            # Built-in core roots follow Flow, Table, Geospatial before third-party/alpha roots.
            idx_flow = roots.index("Flow")
            idx_table = roots.index("Table")
            idx_geo = roots.index("Geospatial")
            self.assertLess(idx_flow, idx_table)
            self.assertLess(idx_table, idx_geo)

            geo_item = tree.topLevelItem(idx_geo)
            geo_children = {geo_item.child(i).text(0) for i in range(geo_item.childCount())}
            self.assertTrue({"LiDAR", "Raster", "Vector"}.issubset(geo_children))

            table_item = tree.topLevelItem(idx_table)
            table_children = {table_item.child(i).text(0) for i in range(table_item.childCount())}
            self.assertEqual(table_children, {"Input", "Transform", "Export"})
        finally:
            tree.deleteLater()

        self.assertEqual(_category_badge("Geospatial/LiDAR"), "LIDAR")
        self.assertEqual(_category_badge("Geospatial/Vector"), "VECTOR")
        self.assertEqual(_category_badge("Table"), "TABLE")
        self.assertEqual(_category_badge(""), "")


class TableNodesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_filter_table_operators_and_column_projection(self) -> None:
        from lynceus.nodes.table.filter_table import barrier_filter_table

        src = self.root / "in.csv"
        with src.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "label", "score", "extra"])
            w.writerow(["1", "Alpha", "10.0", "x"])
            w.writerow(["2", "alpha_2", "5", "y"])
            w.writerow(["3", "Beta", "", "z"])
            w.writerow(["4", "Gamma", "NA", "w"])
            w.writerow(["5", "Delta", "25.5", "k"])

        sess = self.root / "sess"
        sess.mkdir()

        # Numeric range excludes empty and 'NA' cleanly.
        res = barrier_filter_table({
            "session_dir": str(sess),
            "table_path": str(src),
            "column": "score",
            "operator": "gt",
            "value": "9.5",
            "select_columns": "score, id",
        })
        self.assertEqual(res["count"], 2)
        with Path(res["file"]).open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows, [["score", "id"], ["10.0", "1"], ["25.5", "5"]])

        # Case-sensitive contains.
        res_cs = barrier_filter_table({
            "session_dir": str(sess),
            "table_path": str(src),
            "column": "label",
            "operator": "contains",
            "value": "Alpha",
            "case_sensitive": True,
        })
        self.assertEqual(res_cs["count"], 1)

        # is_empty check.
        res_empty = barrier_filter_table({
            "session_dir": str(sess),
            "table_path": str(src),
            "column": "score",
            "operator": "is_empty",
        })
        self.assertEqual(res_empty["count"], 1)

        # Invalid column fails loud.
        with self.assertRaises(RuntimeError):
            barrier_filter_table({
                "session_dir": str(sess),
                "table_path": str(src),
                "column": "missing_col",
                "operator": "not_empty",
            })

    def test_filter_table_50k_rows_streaming(self) -> None:
        from lynceus.processing.tabular_io import stream_filter_table

        src = self.root / "big.csv"
        dst = self.root / "big_filtered.csv"
        with src.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "val"])
            for i in range(1, 50_001):
                w.writerow([i, i])

        t0 = time.perf_counter()
        stats = stream_filter_table(src, dst, column="val", operator="gt", value="25000")
        elapsed = time.perf_counter() - t0
        self.assertEqual(stats["rows_in"], 50_000)
        self.assertEqual(stats["rows_out"], 25_000)
        self.assertLess(elapsed, 5.0)

    def test_join_tables_modes_collisions_and_gpkg(self) -> None:
        from shapely.geometry import Point

        from lynceus.nodes.table.join_tables import barrier_join_tables

        left = self.root / "left.csv"
        with left.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pid", "name", "val"])
            w.writerow(["A", "one", "1"])
            w.writerow(["B", "two", "2"])
            w.writerow(["", "blank_left", "99"])

        right = self.root / "right.gpkg"
        _write_gpkg_polygons(
            right,
            [
                {"pid": "A", "val": "10", "tag": "t1", "geometry": Point(0, 0).buffer(1)},
                {"pid": "A", "val": "11", "tag": "t2", "geometry": Point(1, 1).buffer(1)},
                {"pid": "C", "val": "30", "tag": "t3", "geometry": Point(2, 2).buffer(1)},
            ],
            layer="plots",
        )

        sess = self.root / "sess_join"
        sess.mkdir()

        # Inner join: 1:N on 'A' -> 2 rows; colliding 'val' gets suffix.
        res_inner = barrier_join_tables({
            "session_dir": str(sess),
            "in0_path": str(left),
            "in1_path": str(right),
            "left_key": "pid",
            "right_key": "",
            "join_type": "inner",
            "right_suffix": "_r",
        })
        self.assertEqual(res_inner["count"], 2)
        with Path(res_inner["file"]).open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0].keys()), ["pid", "name", "val", "fid", "val_r", "tag"])
        self.assertEqual({r["tag"] for r in rows}, {"t1", "t2"})

        # Full outer join preserves B, blank_left, and populates unified pid='C' for right-only.
        res_outer = barrier_join_tables({
            "session_dir": str(sess),
            "in0_path": str(left),
            "in1_path": str(right),
            "left_key": "pid",
            "join_type": "outer",
        })
        self.assertEqual(res_outer["count"], 5)
        with Path(res_outer["file"]).open("r", encoding="utf-8") as f:
            out_rows = list(csv.DictReader(f))
        c_rows = [r for r in out_rows if r["pid"] == "C"]
        self.assertEqual(len(c_rows), 1)
        self.assertEqual(c_rows[0]["tag"], "t3")

        # Missing key fails loud.
        with self.assertRaises(RuntimeError):
            barrier_join_tables({
                "session_dir": str(sess),
                "in0_path": str(left),
                "in1_path": str(right),
                "left_key": "nope",
            })

    def test_join_tables_50k_rows_indexed_sqlite(self) -> None:
        from lynceus.processing.tabular_io import sqlite_join_tables

        left = self.root / "l50.csv"
        right = self.root / "r50.csv"
        dst = self.root / "j50.csv"

        with left.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["k", "lv"])
            for i in range(50_000):
                w.writerow([i, f"L{i}"])

        with right.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["k", "rv"])
            for i in range(49_999, -1, -1):
                w.writerow([i, f"R{i}"])

        t0 = time.perf_counter()
        stats = sqlite_join_tables(left, right, dst, left_key="k", join_type="inner")
        elapsed = time.perf_counter() - t0
        self.assertEqual(stats["rows_out"], 50_000)
        self.assertLess(elapsed, 10.0)

        with dst.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            first = next(reader)
            self.assertEqual(first, {"k": "0", "lv": "L0", "rv": "R0"})

    def test_export_table_bom_delimiter_and_projection(self) -> None:
        from lynceus.nodes.table.export_table import barrier_export_table

        src = self.root / "src.csv"
        with src.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["nombre", "edad", "nota"])
            w.writerow(["Ñandú", "12", "Árbol 90°"])

        sess = self.root / "sess_exp"
        sess.mkdir()
        res = barrier_export_table({
            "session_dir": str(sess),
            "table_path": str(src),
            "delimiter": ";",
            "encoding": "utf-8-sig",
            "select_columns": "nota, nombre",
            "include_header": False,
        })
        raw = Path(res["file"]).read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        decoded = raw.decode("utf-8-sig").strip()
        self.assertEqual(decoded, "Árbol 90°;Ñandú")


class VectorAndClipNodesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_input_vector_geojson_multilayer_and_errors(self) -> None:
        from shapely.geometry import box

        from lynceus.nodes.vector.input_vector import barrier_input_vector

        sess = self.root / "sess"
        sess.mkdir()

        gj = self.root / "aoi.geojson"
        gj.write_text(
            json.dumps({
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "properties": {"id": 1},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [-65.0, -41.0], [-64.99, -41.0],
                            [-64.99, -40.99], [-65.0, -40.99], [-65.0, -41.0],
                        ]],
                    },
                }],
            }),
            encoding="utf-8",
        )
        res = barrier_input_vector({
            "session_dir": str(sess),
            "node_iid": "v1",
            "file_path": str(gj),
        })
        out_gpkg = Path(res["file"])
        self.assertTrue(out_gpkg.is_file())
        self.assertTrue(out_gpkg.name.endswith(".gpkg"))

        # Multi-layer GeoPackage + missing layer fail-loud + no-CRS warning.
        multi = self.root / "multi.gpkg"
        _write_gpkg_polygons(multi, [{"name": "a", "geometry": box(0, 0, 5, 5)}], crs="EPSG:32619", layer="l1")
        import geopandas as gpd
        import pyogrio
        g2 = gpd.GeoDataFrame([{"name": "b", "geometry": box(1, 1, 4, 4)}], geometry="geometry", crs=None)
        pyogrio.write_dataframe(g2, str(multi), driver="GPKG", layer="l2", append=True)

        res2 = barrier_input_vector({
            "session_dir": str(sess),
            "node_iid": "v2",
            "file_path": str(multi),
            "layer_name": "l2",
        })
        self.assertTrue(any("no coordinate reference system" in w for w in res2.get("warnings", [])))

        with self.assertRaises(RuntimeError):
            barrier_input_vector({
                "session_dir": str(sess),
                "node_iid": "v3",
                "file_path": str(multi),
                "layer_name": "nonexistent",
            })

        # Unreadable non-vector file raises RuntimeError.
        bad = self.root / "bad.txt"
        bad.write_text("not a vector", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            barrier_input_vector({
                "session_dir": str(sess),
                "node_iid": "v4",
                "file_path": str(bad),
            })

    def test_clip_by_polygon_vector_aoi_with_reprojection_and_wkt(self) -> None:
        import geopandas as gpd
        import laspy
        from shapely.geometry import box

        from lynceus.nodes.lidar.clean.clip_polygon import tile_clip_polygon

        sess = self.root / "sess_lidar"
        sess.mkdir()
        raw_tile = self.root / "t0.laz"

        header = laspy.LasHeader(point_format=6, version="1.4")
        header.offsets = np.array([500000.0, 4900000.0, 0.0])
        header.scales = np.array([0.001, 0.001, 0.001])
        from pyproj import CRS
        header.add_crs(CRS.from_epsg(32619))

        pts = laspy.ScaleAwarePointRecord.zeros(4, point_format=header.point_format, scales=header.scales, offsets=header.offsets)
        pts.x = np.array([500010.0, 500050.0, 500500.0, 500600.0])
        pts.y = np.array([4900010.0, 4900050.0, 4900500.0, 4900600.0])
        pts.z = np.array([10.0, 20.0, 30.0, 40.0])
        with laspy.open(str(raw_tile), mode="w", header=header) as w:
            w.write_points(pts)

        # Build EPSG:4326 polygon covering only (500000..500100, 4900000..4900100) in EPSG:32619.
        utm_poly = box(500000.0, 4900000.0, 500100.0, 4900100.0)
        aoi_4326 = gpd.GeoDataFrame([{"geometry": utm_poly}], geometry="geometry", crs="EPSG:32619").to_crs("EPSG:4326")
        vec_path = self.root / "aoi_4326.gpkg"
        import pyogrio
        pyogrio.write_dataframe(aoi_4326, str(vec_path), driver="GPKG")

        tile_desc = {"tile_id": "t0", "file": str(raw_tile)}
        res_vec = tile_clip_polygon(
            tile_desc,
            {
                "session_dir": str(sess),
                "crs": "EPSG:32619",
                "vector_path": str(vec_path),
                "buffer_m": 0.0,
            },
        )
        out_laz = Path(res_vec["output"])
        with laspy.open(str(out_laz)) as fh:
            kept = fh.read()
        self.assertEqual(len(kept), 2)

        # Backwards-compatible WKT path.
        res_wkt = tile_clip_polygon(
            tile_desc,
            {
                "session_dir": str(self.root / "sess_wkt"),
                "polygon_wkt": "POLYGON ((500450 4900450, 500650 4900450, 500650 4900650, 500450 4900650, 500450 4900450))",
                "buffer_m": 0.0,
            },
        )
        with laspy.open(str(res_wkt["output"])) as fh:
            kept_wkt = fh.read()
        self.assertEqual(len(kept_wkt), 2)

    def test_clip_mask_raster_generic_and_modes(self) -> None:
        import geopandas as gpd
        import rasterio
        from shapely.geometry import box

        from lynceus.nodes.raster.ops.clip_raster import (
            NODE_ID,
            barrier_clip_raster,
        )
        from lynceus.plugins.registry import manager

        manager.discover()
        self.assertEqual(manager.list_variants(NODE_ID), [])

        dtm = self.root / "dtm.tif"
        grid = np.arange(100, dtype=np.float32).reshape(10, 10)
        _write_test_geotiff(dtm, [grid], west=0.0, north=10.0, res=1.0, crs="EPSG:32619")

        # Mask covering x in [2, 6], y in [3, 8] -> cols [2..6), rows [2..7) -> shape (5, 4).
        mask_gpkg = self.root / "mask.gpkg"
        _write_gpkg_polygons(mask_gpkg, [{"id": 1, "geometry": box(2.0, 3.0, 6.0, 8.0)}], crs="EPSG:32619")

        sess = self.root / "sess_clip"
        sess.mkdir()
        res_crop = barrier_clip_raster({
            "session_dir": str(sess),
            "in0_type": "raster",
            "raster_path": str(dtm),
            "vector_path": str(mask_gpkg),
            "crop": True,
            "invert": False,
        })
        self.assertEqual(res_crop["kind"], "Clipped Raster")
        self.assertTrue(Path(res_crop["file"]).with_suffix(".qml").is_file())
        with rasterio.open(res_crop["file"]) as ds:
            self.assertEqual((ds.height, ds.width), (5, 4))
            arr = ds.read(1)
            np.testing.assert_allclose(arr, grid[2:7, 2:6])

        # crop=False keeps 10x10 and masks outside to NODATA.
        res_nocrop = barrier_clip_raster({
            "session_dir": str(self.root / "sess_nocrop"),
            "in0_type": "raster",
            "raster_path": str(dtm),
            "vector_path": str(mask_gpkg),
            "crop": False,
            "invert": False,
        })
        with rasterio.open(res_nocrop["file"]) as ds:
            self.assertEqual((ds.height, ds.width), (10, 10))
            arr = ds.read(1)
            self.assertEqual(float(arr[0, 0]), -9999.0)
            np.testing.assert_allclose(arr[2:7, 2:6], grid[2:7, 2:6])

        # invert=True masks INSIDE box and preserves surrounding area.
        res_inv = barrier_clip_raster({
            "session_dir": str(self.root / "sess_inv"),
            "in0_type": "raster",
            "raster_path": str(dtm),
            "vector_path": str(mask_gpkg),
            "crop": True,
            "invert": True,
        })
        with rasterio.open(res_inv["file"]) as ds:
            arr = ds.read(1)
            self.assertEqual((ds.height, ds.width), (10, 10))
            self.assertTrue(np.all(arr[2:7, 2:6] == -9999.0))
            self.assertEqual(float(arr[0, 0]), float(grid[0, 0]))

        # Multi-band imagery + descriptions + .bands.json preservation + CRS mismatch.
        img = self.root / "img.tif"
        b1 = np.full((6, 6), 100, dtype=np.uint16)
        b2 = np.full((6, 6), 200, dtype=np.uint16)
        b3 = np.full((6, 6), 300, dtype=np.uint16)
        _write_test_geotiff(
            img,
            [b1, b2, b3],
            west=500000.0,
            north=4900006.0,
            res=1.0,
            crs="EPSG:32619",
            nodata=None,
            dtype="uint16",
            descriptions=("Red", "Green", "NIR"),
        )
        img.with_suffix(".bands.json").write_text('{"bands": ["red", "green", "nir"]}', encoding="utf-8")

        utm_box = box(500001.0, 4900001.0, 500005.0, 4900005.0)
        g4326 = gpd.GeoDataFrame([{"geometry": utm_box}], geometry="geometry", crs="EPSG:32619").to_crs("EPSG:4326")
        mask_4326 = self.root / "m4326.gpkg"
        import pyogrio
        pyogrio.write_dataframe(g4326, str(mask_4326), driver="GPKG")

        res_img = barrier_clip_raster({
            "session_dir": str(self.root / "sess_img"),
            "in0_type": "imagery",
            "imagery_path": str(img),
            "vector_path": str(mask_4326),
            "crop": True,
        })
        self.assertEqual(res_img["kind"], "Clipped Imagery")
        clipped_img = Path(res_img["file"])
        self.assertTrue(clipped_img.with_suffix(".bands.json").is_file())
        with rasterio.open(clipped_img) as ds:
            self.assertEqual(ds.count, 3)
            self.assertEqual(ds.descriptions, ("Red", "Green", "NIR"))
            self.assertEqual(ds.nodata, 0)

        # Non-overlapping fails loud.
        far_gpkg = self.root / "far.gpkg"
        _write_gpkg_polygons(far_gpkg, [{"id": 1, "geometry": box(9000, 9000, 9010, 9010)}], crs="EPSG:32619")
        with self.assertRaises(RuntimeError):
            barrier_clip_raster({
                "session_dir": str(self.root / "sess_far"),
                "in0_type": "raster",
                "raster_path": str(dtm),
                "vector_path": str(far_gpkg),
            })


class ZonalStatisticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_analytical_zones_multiband_reproject_and_stream_parity(self) -> None:
        import pyogrio
        from shapely.geometry import box

        from lynceus.nodes.raster.ops import zonal_statistics as zs

        # 4x4 grid covering x=[0..4], y=[0..4] (north=4, res=1).
        b1 = np.array([
            [1.0, 2.0, 10.0, 20.0],
            [3.0, -9999.0, 30.0, 40.0],
            [5.0, 6.0, 50.0, 60.0],
            [7.0, 8.0, 70.0, 80.0],
        ], dtype=np.float32)
        b2 = b1 * 2.0
        b2[1, 1] = -9999.0

        rpath = self.root / "vals.tif"
        _write_test_geotiff(
            rpath, [b1, b2], west=500000.0, north=4900004.0, res=1.0, crs="EPSG:32619"
        )

        zones_gpkg = self.root / "zones.gpkg"
        _write_gpkg_polygons(
            zones_gpkg,
            [
                {"zone": "A", "geometry": box(500000.0, 4900002.0, 500002.0, 4900004.0)},
                {"zone": "B", "geometry": box(500002.0, 4900002.0, 500004.0, 4900004.0)},
                {"zone": "C_out", "geometry": box(500010.0, 4900010.0, 500012.0, 4900012.0)},
            ],
            crs="EPSG:32619",
        )

        sess = self.root / "sess_zs"
        sess.mkdir()
        res = zs.barrier_zonal_statistics({
            "session_dir": str(sess),
            "raster_path": str(rpath),
            "vector_path": str(zones_gpkg),
            "band": 1,
            "prefix": "z_",
            "percentiles": "10,50,90",
            "include_empty_zones": True,
        })

        gpkg_out = pyogrio.read_dataframe(res["file"])
        self.assertEqual(len(gpkg_out), 3)
        row_a = gpkg_out.loc[gpkg_out["zone"] == "A"].iloc[0]
        row_b = gpkg_out.loc[gpkg_out["zone"] == "B"].iloc[0]
        row_c = gpkg_out.loc[gpkg_out["zone"] == "C_out"].iloc[0]

        self.assertEqual(int(row_a["z_count"]), 3)
        self.assertAlmostEqual(float(row_a["z_valid_pct"]), 75.0)
        self.assertAlmostEqual(float(row_a["z_min"]), 1.0)
        self.assertAlmostEqual(float(row_a["z_max"]), 3.0)
        self.assertAlmostEqual(float(row_a["z_mean"]), 2.0)
        self.assertAlmostEqual(float(row_a["z_sum"]), 6.0)
        self.assertAlmostEqual(float(row_a["z_median"]), 2.0)
        self.assertAlmostEqual(float(row_a["z_std"]), math.sqrt(2.0 / 3.0), places=6)

        self.assertEqual(int(row_b["z_count"]), 4)
        self.assertAlmostEqual(float(row_b["z_valid_pct"]), 100.0)
        self.assertAlmostEqual(float(row_b["z_mean"]), 25.0)
        self.assertAlmostEqual(float(row_b["z_sum"]), 100.0)
        self.assertAlmostEqual(float(row_b["z_median"]), 25.0)
        self.assertAlmostEqual(float(row_b["z_p50"]), 25.0)

        self.assertEqual(int(row_c["z_count"]), 0)
        self.assertTrue(math.isnan(float(row_c["z_mean"])))

        # Verify companion CSV output.
        with Path(res["csv"]).open("r", encoding="utf-8") as f:
            csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(csv_rows), 3)
        self.assertEqual(csv_rows[2]["z_mean"], "")

        # Verify include_empty_zones=False filters Zone C out, band=2, and CRS reprojection.
        zones_4326 = pyogrio.read_dataframe(str(zones_gpkg)).to_crs("EPSG:4326")
        z4326_path = self.root / "zones_4326.gpkg"
        pyogrio.write_dataframe(zones_4326, str(z4326_path), driver="GPKG")

        res_b2 = zs.barrier_zonal_statistics({
            "session_dir": str(self.root / "sess_b2"),
            "raster_path": str(rpath),
            "vector_path": str(z4326_path),
            "band": 2,
            "prefix": "b2_",
            "percentiles": "",
            "include_empty_zones": False,
        })
        out_b2 = pyogrio.read_dataframe(res_b2["file"])
        self.assertEqual(len(out_b2), 2)
        self.assertAlmostEqual(
            float(out_b2.loc[out_b2["zone"] == "A", "b2_mean"].iloc[0]), 4.0
        )

        # Force streamed path on an 8x8 raster and verify exact parity with direct path.
        big_arr = np.arange(64, dtype=np.float32).reshape(8, 8)
        big_path = self.root / "big8.tif"
        _write_test_geotiff(big_path, [big_arr], west=0.0, north=8.0, res=1.0, crs="EPSG:32619")
        big_zone = self.root / "big_zone.gpkg"
        _write_gpkg_polygons(big_zone, [{"id": 1, "geometry": box(0.0, 0.0, 8.0, 8.0)}], crs="EPSG:32619")

        res_direct = zs.barrier_zonal_statistics({
            "session_dir": str(self.root / "sess_direct"),
            "raster_path": str(big_path),
            "vector_path": str(big_zone),
            "percentiles": "25,50,75",
        })
        old_limit, old_block = zs._DIRECT_CELL_LIMIT, zs._STREAM_BLOCK
        try:
            zs._DIRECT_CELL_LIMIT = 4
            zs._STREAM_BLOCK = 3
            res_stream = zs.barrier_zonal_statistics({
                "session_dir": str(self.root / "sess_stream"),
                "raster_path": str(big_path),
                "vector_path": str(big_zone),
                "percentiles": "25,50,75",
            })
        finally:
            zs._DIRECT_CELL_LIMIT = old_limit
            zs._STREAM_BLOCK = old_block

        df_d = pyogrio.read_dataframe(res_direct["file"]).iloc[0]
        df_s = pyogrio.read_dataframe(res_stream["file"]).iloc[0]
        for col in ("z_count", "z_valid_pct", "z_min", "z_max", "z_mean", "z_std", "z_sum", "z_median", "z_p25", "z_p50", "z_p75"):
            self.assertAlmostEqual(float(df_d[col]), float(df_s[col]), places=6, msg=col)


if __name__ == "__main__":
    unittest.main()
