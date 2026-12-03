# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Comprehensive tests for Ola 1, Ola 2, and Ola 3 vector and prescription nodes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

from affine import Affine
import geopandas as gpd
import numpy as np
import pyogrio
import pyproj
import rasterio
from shapely.geometry import Point, Polygon, box

from lynceus.nodes.ports import PortType, port_metadata
from lynceus.plugins.registry import manager
from lynceus.processing.raster_io import write_geotiff
from lynceus.processing.steps import discover_node_capabilities, get_node_metadata

_EXPECTED_NODES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "lynceus.nodes.vector.transform.buffer_vector": (
        "Transform",
        ("vector",),
        ("vector",),
    ),
    "lynceus.nodes.vector.transform.clip_vector": (
        "Transform",
        ("vector", "vector"),
        ("vector",),
    ),
    "lynceus.nodes.vector.transform.overlay_vector": (
        "Transform",
        ("vector", "vector"),
        ("vector",),
    ),
    "lynceus.nodes.vector.transform.dissolve_vector": (
        "Transform",
        ("vector",),
        ("vector",),
    ),
    "lynceus.nodes.vector.transform.reproject_vector": (
        "Transform",
        ("vector",),
        ("vector",),
    ),
    "lynceus.nodes.vector.transform.rasterize_vector": (
        "Transform",
        ("vector", "raster"),
        ("raster",),
    ),
    "lynceus.nodes.vector.analysis.spatial_join": (
        "Analysis",
        ("vector", "vector"),
        ("vector",),
    ),
    "lynceus.nodes.vector.analysis.point_interpolation": (
        "Analysis",
        ("vector", "vector"),
        ("raster", "table"),
    ),
    "lynceus.nodes.vector.csv_to_vector": (
        "Input",
        ("table",),
        ("vector",),
    ),
    "lynceus.nodes.vector.export_prescription": (
        "Export",
        ("vector",),
        ("table",),
    ),
}


def _port_id(item) -> str:
    pt = port_metadata(item).port_type
    return pt.value if isinstance(pt, PortType) else str(pt)


def _write_gpkg(path: Path, gdf: gpd.GeoDataFrame, layer: str = "layer") -> Path:
    pyogrio.write_dataframe(gdf, str(path), driver="GPKG", layer=layer)
    return path


class TestVectorNodesDiscovery(unittest.TestCase):
    """Verify plugin discovery, port contracts, and capabilities for all 10 nodes."""

    def test_all_vector_nodes_discovered_with_valid_contracts(self):
        manager.discover()
        for node_id, (expected_sub, exp_in, exp_out) in _EXPECTED_NODES.items():
            with self.subTest(node_id=node_id):
                info = manager.node_info(node_id)
                self.assertIsNotNone(info, f"Node {node_id} was not discovered")
                assert info is not None
                self.assertEqual(info.category, "Geospatial/Vector")
                self.assertEqual(info.subcategory, expected_sub)
                self.assertEqual(info.source, "builtin")

                meta = get_node_metadata(node_id)
                in_ids = tuple(_port_id(p) for p in meta["inputs"])
                out_ids = tuple(_port_id(p) for p in meta["outputs"])
                self.assertEqual(in_ids, exp_in)
                self.assertEqual(out_ids, exp_out)
                self.assertTrue(meta["description"])
                self.assertIsInstance(meta["config_schema"], dict)
                self.assertGreater(len(meta["config_schema"]), 0)

                caps = discover_node_capabilities(node_id, strict=True)
                self.assertTrue(callable(caps["barrier_task"]))

    def test_optional_input_ports_declared_correctly(self):
        rasterize_meta = get_node_metadata(
            "lynceus.nodes.vector.transform.rasterize_vector"
        )
        self.assertTrue(port_metadata(rasterize_meta["inputs"][0]).required)
        self.assertFalse(port_metadata(rasterize_meta["inputs"][1]).required)

        interp_meta = get_node_metadata(
            "lynceus.nodes.vector.analysis.point_interpolation"
        )
        self.assertTrue(port_metadata(interp_meta["inputs"][0]).required)
        self.assertFalse(port_metadata(interp_meta["inputs"][1]).required)


class TestVectorTransformNodes(unittest.TestCase):
    """Functional tests for Buffer, Clip, Overlay, Dissolve, Reproject, and Rasterize."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lynceus_vec_t_")
        self.root = Path(self._tmp.name)
        self.crs = "EPSG:32719"

    def tearDown(self):
        self._tmp.cleanup()

    def _ctx(self, module_id: str, **extra) -> dict:
        sess = self.root / module_id.rsplit(".", 1)[-1]
        sess.mkdir(parents=True, exist_ok=True)
        base = {
            "session_dir": str(sess),
            "module_id": module_id,
            "node_iid": "n1",
            "crs": self.crs,
        }
        base.update(extra)
        return base

    def test_buffer_vector_positive_negative_and_dissolve(self):
        from lynceus.nodes.vector.transform.buffer_vector import (
            NODE_ID,
            barrier_buffer_vector,
        )

        gdf = gpd.GeoDataFrame(
            {"name": ["small", "large"]},
            geometry=[
                box(500_000, 6_200_000, 500_004, 6_200_004),
                box(500_006, 6_200_000, 500_030, 6_200_024),
            ],
            crs=self.crs,
        )
        src = _write_gpkg(self.root / "boxes.gpkg", gdf)

        # Positive buffer with dissolve merges the two nearby boxes into 1 polygon.
        res = barrier_buffer_vector(
            self._ctx(
                NODE_ID,
                vector_path=str(src),
                distance=5.0,
                dissolve=True,
                quad_segs=8,
                cap_style="square",
            )
        )
        self.assertEqual(res["count"], 1)
        out = pyogrio.read_dataframe(res["file"])
        self.assertEqual(len(out), 1)
        self.assertGreater(float(out.geometry.area.iloc[0]), 500.0)

        # Negative buffer shrinks the large box and collapses the 4x4 small box.
        res_neg = barrier_buffer_vector(
            self._ctx(
                NODE_ID,
                tile_scope="neg",
                vector_path=str(src),
                distance=-3.0,
                dissolve=False,
            )
        )
        self.assertEqual(res_neg["count"], 1)
        self.assertIn("warnings", res_neg)
        out_neg = pyogrio.read_dataframe(res_neg["file"])
        self.assertEqual(out_neg["name"].tolist(), ["large"])
        # 24x24 eroded by 3 m -> 18x18 = 324 m^2
        self.assertAlmostEqual(float(out_neg.geometry.area.iloc[0]), 324.0, places=2)

    def test_clip_vector_auto_reprojects_mask(self):
        from lynceus.nodes.vector.transform.clip_vector import (
            NODE_ID,
            barrier_clip_vector,
        )

        target = gpd.GeoDataFrame(
            {"plot_id": ["P1", "P2"]},
            geometry=[
                box(500_000, 6_200_000, 500_100, 6_200_100),
                box(500_200, 6_200_000, 500_300, 6_200_100),
            ],
            crs=self.crs,
        )
        # Mask covers half of P1 (50x100 = 5000 m^2) and none of P2; saved in WGS84.
        mask_utm = gpd.GeoDataFrame(
            {"mask_id": [1]},
            geometry=[box(500_050, 6_200_000, 500_150, 6_200_100)],
            crs=self.crs,
        ).to_crs("EPSG:4326")

        src_t = _write_gpkg(self.root / "clip_target.gpkg", target)
        src_m = _write_gpkg(self.root / "clip_mask_wgs84.gpkg", mask_utm)

        res = barrier_clip_vector(
            self._ctx(
                NODE_ID,
                in0_path=str(src_t),
                in1_path=str(src_m),
                keep_geom_type=True,
            )
        )
        self.assertEqual(res["count"], 1)
        out = pyogrio.read_dataframe(res["file"])
        self.assertEqual(out["plot_id"].tolist(), ["P1"])
        self.assertEqual(pyproj.CRS.from_user_input(out.crs), pyproj.CRS.from_epsg(32719))
        self.assertAlmostEqual(float(out.geometry.area.iloc[0]), 5000.0, delta=5.0)

    def test_overlay_vector_all_four_operations(self):
        from lynceus.nodes.vector.transform.overlay_vector import (
            NODE_ID,
            barrier_overlay_vector,
        )

        # A: [0, 100] x [0, 100] = 10,000 m^2
        # B: [50, 150] x [0, 100] = 10,000 m^2 (overlap = 5,000 m^2), stored in WGS84
        gdf_a = gpd.GeoDataFrame(
            {"tag_a": ["A1"]},
            geometry=[box(500_000, 6_200_000, 500_100, 6_200_100)],
            crs=self.crs,
        )
        gdf_b = gpd.GeoDataFrame(
            {"tag_b": ["B1"]},
            geometry=[box(500_050, 6_200_000, 500_150, 6_200_100)],
            crs=self.crs,
        ).to_crs("EPSG:4326")

        pa = _write_gpkg(self.root / "ov_a.gpkg", gdf_a)
        pb = _write_gpkg(self.root / "ov_b.gpkg", gdf_b)

        expected_areas = {
            "intersection": 5_000.0,
            "difference": 5_000.0,
            "union": 15_000.0,
            "symmetric_difference": 10_000.0,
        }
        for op, exp_area in expected_areas.items():
            with self.subTest(operation=op):
                res = barrier_overlay_vector(
                    self._ctx(
                        NODE_ID,
                        tile_scope=op,
                        in0_path=str(pa),
                        in1_path=str(pb),
                        operation=op,
                    )
                )
                out = pyogrio.read_dataframe(res["file"])
                self.assertAlmostEqual(
                    float(out.geometry.area.sum()), exp_area, delta=15.0
                )

    def test_dissolve_vector_grouped_and_global_aggregations(self):
        from lynceus.nodes.vector.transform.dissolve_vector import (
            NODE_ID,
            barrier_dissolve_vector,
        )

        gdf = gpd.GeoDataFrame(
            {
                "zone": ["North", "North", "South"],
                "label": ["a", "b", "c"],
                "yield_t": [4.0, 6.0, 10.0],
            },
            geometry=[
                box(500_000, 6_200_000, 500_010, 6_200_010),
                box(500_010, 6_200_000, 500_020, 6_200_010),
                box(500_000, 6_200_020, 500_010, 6_200_030),
            ],
            crs=self.crs,
        )
        src = _write_gpkg(self.root / "dissolve_in.gpkg", gdf)

        # Grouped sum + feature_count
        res_sum = barrier_dissolve_vector(
            self._ctx(
                NODE_ID,
                tile_scope="sum",
                vector_path=str(src),
                by_columns="zone",
                aggfunc="sum",
                add_count_column=True,
            )
        )
        self.assertEqual(res_sum["count"], 2)
        out_sum = pyogrio.read_dataframe(res_sum["file"]).set_index("zone")
        self.assertAlmostEqual(float(out_sum.loc["North", "yield_t"]), 10.0)
        self.assertEqual(int(out_sum.loc["North", "feature_count"]), 2)
        self.assertAlmostEqual(float(out_sum.loc["South", "yield_t"]), 10.0)
        self.assertEqual(int(out_sum.loc["South", "feature_count"]), 1)

        # Grouped mean
        res_mean = barrier_dissolve_vector(
            self._ctx(
                NODE_ID,
                tile_scope="mean",
                vector_path=str(src),
                by_columns="zone",
                aggfunc="mean",
                add_count_column=False,
            )
        )
        out_mean = pyogrio.read_dataframe(res_mean["file"]).set_index("zone")
        self.assertAlmostEqual(float(out_mean.loc["North", "yield_t"]), 5.0)

        # Global dissolve (by_columns blank)
        res_all = barrier_dissolve_vector(
            self._ctx(
                NODE_ID,
                tile_scope="all",
                vector_path=str(src),
                by_columns="",
                aggfunc="count",
                add_count_column=True,
            )
        )
        self.assertEqual(res_all["count"], 1)
        out_all = pyogrio.read_dataframe(res_all["file"])
        self.assertEqual(int(out_all["feature_count"].iloc[0]), 3)

    def test_reproject_vector_and_crs_override(self):
        from lynceus.nodes.vector.transform.reproject_vector import (
            NODE_ID,
            barrier_reproject_vector,
        )

        gdf = gpd.GeoDataFrame(
            {"id": [1]},
            geometry=[Point(500_000.0, 6_200_000.0)],
            crs=self.crs,
        )
        src = _write_gpkg(self.root / "reproj_in.gpkg", gdf)
        res = barrier_reproject_vector(
            self._ctx(NODE_ID, vector_path=str(src), target_crs="EPSG:4326")
        )
        out = pyogrio.read_dataframe(res["file"])
        self.assertEqual(pyproj.CRS.from_user_input(out.crs), pyproj.CRS.from_epsg(4326))
        pt = out.geometry.iloc[0]
        self.assertTrue(-75.0 < pt.x < -65.0)
        self.assertTrue(-40.0 < pt.y < -30.0)

        # CRS-less layer with source_crs_override
        gdf_nocrs = gpd.GeoDataFrame(
            {"id": [1]},
            geometry=[Point(500_000.0, 6_200_000.0)],
            crs=None,
        )
        src_nocrs = _write_gpkg(self.root / "reproj_nocrs.gpkg", gdf_nocrs)
        res2 = barrier_reproject_vector(
            self._ctx(
                NODE_ID,
                tile_scope="override",
                vector_path=str(src_nocrs),
                source_crs_override="EPSG:32719",
                target_crs="EPSG:4326",
            )
        )
        out2 = pyogrio.read_dataframe(res2["file"])
        self.assertEqual(pyproj.CRS.from_user_input(out2.crs), pyproj.CRS.from_epsg(4326))

    def test_rasterize_vector_standalone_and_with_reference_raster(self):
        from lynceus.nodes.vector.transform.rasterize_vector import (
            NODE_ID,
            barrier_rasterize_vector,
        )

        gdf = gpd.GeoDataFrame(
            {"zone_val": [10.0, 25.0]},
            geometry=[
                box(500_000, 6_200_000, 500_020, 6_200_020),
                box(500_020, 6_200_000, 500_040, 6_200_020),
            ],
            crs=self.crs,
        )
        src_vec = _write_gpkg(self.root / "rast_vec.gpkg", gdf)

        # 1) Standalone binary mask at 2m resolution -> 20x10 pixels
        res_bin = barrier_rasterize_vector(
            self._ctx(
                NODE_ID,
                tile_scope="bin",
                in0_path=str(src_vec),
                attribute_field="",
                burn_value=1.0,
                fill_value=0.0,
                resolution=2.0,
            )
        )
        with rasterio.open(res_bin["file"]) as ds:
            self.assertEqual((ds.height, ds.width), (10, 20))
            arr = ds.read(1)
            self.assertTrue(np.allclose(arr, 1.0))

        # 2) Attribute burn aligned to a larger Reference Raster (vector saved in WGS84)
        ref_path = self.root / "ref_grid.tif"
        ref_arr = np.zeros((15, 25), dtype=np.float32)
        ref_tr = Affine.translation(499_990.0, 6_200_025.0) * Affine.scale(2.0, -2.0)
        write_geotiff(ref_path, ref_arr, ref_tr, crs=self.crs, nodata=-9999.0)

        src_vec_wgs = _write_gpkg(
            self.root / "rast_vec_wgs84.gpkg", gdf.to_crs("EPSG:4326")
        )
        res_ref = barrier_rasterize_vector(
            self._ctx(
                NODE_ID,
                tile_scope="ref",
                in0_path=str(src_vec_wgs),
                in1_path=str(ref_path),
                attribute_field="zone_val",
                fill_value=-9999.0,
                nodata_value=-9999.0,
            )
        )
        with rasterio.open(res_ref["file"]) as ds:
            self.assertEqual((ds.height, ds.width), (15, 25))
            self.assertEqual(ds.transform, ref_tr)
            arr = ds.read(1)
            self.assertIn(10.0, np.unique(arr))
            self.assertIn(25.0, np.unique(arr))
            self.assertIn(-9999.0, np.unique(arr))


class TestVectorAnalysisAndIONodes(unittest.TestCase):
    """Functional tests for Spatial Join, Point Interpolation, CSV to Vector, and Export Prescription."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lynceus_vec_a_")
        self.root = Path(self._tmp.name)
        self.crs = "EPSG:32719"

    def tearDown(self):
        self._tmp.cleanup()

    def _ctx(self, module_id: str, **extra) -> dict:
        sess = self.root / module_id.rsplit(".", 1)[-1]
        sess.mkdir(parents=True, exist_ok=True)
        base = {
            "session_dir": str(sess),
            "module_id": module_id,
            "node_iid": "n1",
            "crs": self.crs,
        }
        base.update(extra)
        return base

    def test_spatial_join_intersects_and_nearest_with_max_distance(self):
        from lynceus.nodes.vector.analysis.spatial_join import (
            NODE_ID,
            barrier_spatial_join,
        )

        pts = gpd.GeoDataFrame(
            {"name": ["P_in", "P_near", "P_far"]},
            geometry=[
                Point(500_010, 6_200_010),
                Point(500_025, 6_200_010),  # 5 m outside box [0..20]
                Point(500_200, 6_200_010),  # 180 m outside box
            ],
            crs=self.crs,
        )
        polys = gpd.GeoDataFrame(
            {"name": ["ZoneA"], "soil": ["Loam"]},
            geometry=[box(500_000, 6_200_000, 500_020, 6_200_020)],
            crs=self.crs,
        ).to_crs("EPSG:4326")

        p_pts = _write_gpkg(self.root / "sj_pts.gpkg", pts)
        p_polys = _write_gpkg(self.root / "sj_polys.gpkg", polys)

        # Intersects (inner) keeps only P_in and suffixes colliding 'name'
        res_int = barrier_spatial_join(
            self._ctx(
                NODE_ID,
                tile_scope="int",
                in0_path=str(p_pts),
                in1_path=str(p_polys),
                predicate="intersects",
                how="inner",
                join_suffix="_zone",
            )
        )
        self.assertEqual(res_int["count"], 1)
        out_int = pyogrio.read_dataframe(res_int["file"])
        self.assertEqual(out_int["name"].tolist(), ["P_in"])
        self.assertEqual(out_int["name_zone"].tolist(), ["ZoneA"])
        self.assertEqual(out_int["soil"].tolist(), ["Loam"])

        # Nearest with max_distance=15m matches P_in (0m) and P_near (~5m), drops P_far
        res_near = barrier_spatial_join(
            self._ctx(
                NODE_ID,
                tile_scope="near",
                in0_path=str(p_pts),
                in1_path=str(p_polys),
                predicate="nearest",
                how="inner",
                max_distance=15.0,
                distance_col="dist_m",
            )
        )
        self.assertEqual(res_near["count"], 2)
        out_near = pyogrio.read_dataframe(res_near["file"]).set_index("name")
        self.assertAlmostEqual(float(out_near.loc["P_in", "dist_m"]), 0.0, delta=0.1)
        self.assertAlmostEqual(float(out_near.loc["P_near", "dist_m"]), 5.0, delta=0.5)

    def test_point_interpolation_idw_linear_rbf_aoi_and_cv(self):
        from lynceus.nodes.vector.analysis.point_interpolation import (
            NODE_ID,
            barrier_point_interpolation,
        )

        # Deterministic linear plane z = 10 + 0.2*(x - x0) + 0.1*(y - y0)
        x0, y0 = 500_000.0, 6_200_000.0
        rows = []
        for dx in (0.0, 20.0, 40.0, 60.0):
            for dy in (0.0, 20.0, 40.0, 60.0):
                z = 10.0 + 0.2 * dx + 0.1 * dy
                rows.append({"val": z, "geometry": Point(x0 + dx, y0 + dy)})
        pts = gpd.GeoDataFrame(rows, crs=self.crs)
        aoi = gpd.GeoDataFrame(
            {"id": [1]},
            geometry=[box(x0 + 10.0, y0 + 10.0, x0 + 50.0, y0 + 50.0)],
            crs=self.crs,
        )
        p_pts = _write_gpkg(self.root / "interp_pts.gpkg", pts)
        p_aoi = _write_gpkg(self.root / "interp_aoi.gpkg", aoi)

        for method, cv_mode in (("idw", "loo"), ("linear", "kfold"), ("rbf", "loo")):
            with self.subTest(method=method, cv_mode=cv_mode):
                res = barrier_point_interpolation(
                    self._ctx(
                        NODE_ID,
                        tile_scope=method,
                        in0_path=str(p_pts),
                        in1_path=str(p_aoi),
                        value_field="val",
                        method=method,
                        resolution=5.0,
                        cv_mode=cv_mode,
                        cv_folds=4,
                    )
                )
                self.assertTrue(Path(res["file"]).is_file())
                self.assertTrue(Path(res["csv"]).is_file())
                self.assertIsNotNone(res["rmse"])
                self.assertIsNotNone(res["mae"])

                with rasterio.open(res["file"]) as ds:
                    arr = ds.read(1)
                    valid = arr != ds.nodata
                    self.assertGreater(int(valid.sum()), 0)
                    # Center of AOI is (dx=30, dy=30) -> exact z = 10 + 6 + 3 = 19.0
                    center_val = float(arr[ds.height // 2, ds.width // 2])
                    self.assertAlmostEqual(center_val, 19.0, delta=2.0)

                if method in ("linear", "rbf"):
                    # Planar surface should interpolate with near-zero CV error
                    self.assertLess(float(res["rmse"]), 1e-3)

                with Path(res["csv"]).open("r", encoding="utf-8") as f:
                    csv_rows = list(csv.DictReader(f))
                self.assertEqual(len(csv_rows), 1)
                self.assertEqual(csv_rows[0]["method"], method)
                self.assertEqual(csv_rows[0]["value_field"], "val")
                self.assertTrue(csv_rows[0]["rmse"])
                self.assertTrue(csv_rows[0]["mae"])

    def test_csv_to_vector_autodetect_3d_reproject_and_skip_invalid(self):
        from lynceus.nodes.vector.csv_to_vector import (
            NODE_ID,
            barrier_csv_to_vector,
        )

        csv_file = self.root / "samples.csv"
        csv_file.write_text(
            "plot;lon;lat;elev_m;ph\n"
            "S1;-70,6500;-33,4500;540,5;6,4\n"
            "S2;-70,6510;-33,4510;542,0;6,8\n"
            "S_bad;;-33,4520;541,0;6,5\n",
            encoding="utf-8",
        )

        res = barrier_csv_to_vector(
            self._ctx(
                NODE_ID,
                table_path=str(csv_file),
                x_column="",
                y_column="",
                z_column="elev_m",
                source_crs="EPSG:4326",
                target_crs="EPSG:32719",
                delimiter="auto",
                skip_invalid_coords=True,
            )
        )
        self.assertEqual(res["count"], 2)
        self.assertIn("warnings", res)
        out = pyogrio.read_dataframe(res["file"])
        self.assertEqual(pyproj.CRS.from_user_input(out.crs), pyproj.CRS.from_epsg(32719))
        self.assertEqual(out["plot"].tolist(), ["S1", "S2"])
        self.assertTrue(bool(out.geometry.has_z.all()))
        self.assertAlmostEqual(float(out.geometry.iloc[0].z), 540.5, places=3)

    def test_export_prescription_vra_shp_and_isoxml_zip(self):
        from lynceus.nodes.vector.export_prescription import (
            NODE_ID,
            barrier_export_prescription,
        )

        # Zone 1: valid 100x100m = 1.0 ha at 150 kg/ha -> 150 kg
        # Zone 2: self-intersecting bowtie polygon (repaired automatically) at 200 kg/ha
        poly_valid = box(500_000, 6_200_000, 500_100, 6_200_100)
        poly_bowtie = Polygon([
            (500_100, 6_200_000),
            (500_200, 6_200_100),
            (500_200, 6_200_000),
            (500_100, 6_200_100),
            (500_100, 6_200_000),
        ])
        gdf = gpd.GeoDataFrame(
            {
                "zone_name": ["Z_High", "Z_Low"],
                "dose_kg_ha": [150.0, 200.0],
                "very_long_agronomy_column_name": ["urea_a", "urea_b"],
            },
            geometry=[poly_valid, poly_bowtie],
            crs=self.crs,
        )
        src = _write_gpkg(self.root / "rx_zones.gpkg", gdf)

        res = barrier_export_prescription(
            self._ctx(
                NODE_ID,
                vector_path=str(src),
                export_format="both",
                output_name="lot_north_rx",
                rate_field="dose_kg_ha",
                zone_field="zone_name",
                product_name="Urea 46%",
                unit="kg/ha",
                task_name="North Field Urea",
                grid_resolution_m=10.0,
            )
        )
        self.assertIn("warnings", res)  # bowtie repaired
        self.assertEqual(res["count"], 2)
        self.assertGreater(res["total_area_ha"], 1.4)
        self.assertGreater(res["total_quantity"], 200.0)

        csv_path = Path(res["file"])
        zip_path = Path(res["zip"])
        self.assertTrue(csv_path.is_file())
        self.assertTrue(zip_path.is_file())

        with csv_path.open("r", encoding="utf-8") as f:
            summary_rows = list(csv.DictReader(f))
        self.assertEqual(len(summary_rows), 2)
        self.assertEqual(summary_rows[0]["product"], "Urea 46%")
        self.assertEqual(summary_rows[0]["unit"], "kg/ha")

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("Rx/lot_north_rx.shp", names)
            self.assertIn("Rx/lot_north_rx.dbf", names)
            self.assertIn("Rx/lot_north_rx.prj", names)
            self.assertIn("TASKDATA/TASKDATA.XML", names)
            self.assertIn("TASKDATA/GRD00001.bin", names)
            self.assertIn("prescription_summary.csv", names)

            # Verify VRA Shapefile CRS is WGS84 and all DBF columns <= 10 chars
            extract_dir = self.root / "unzipped"
            zf.extractall(extract_dir)
            shp_gdf = pyogrio.read_dataframe(str(extract_dir / "Rx" / "lot_north_rx.shp"))
            self.assertEqual(
                pyproj.CRS.from_user_input(shp_gdf.crs),
                pyproj.CRS.from_epsg(4326),
            )
            dbf_cols = [c for c in shp_gdf.columns if c != shp_gdf.geometry.name]
            for col in dbf_cols:
                self.assertLessEqual(len(col), 10, f"DBF column exceeds 10 chars: {col}")
            for req in ("ZONE_ID", "RATE", "PRODUCT", "UNIT", "AREA_HA", "TOTAL_QTY"):
                self.assertIn(req, dbf_cols)

            # Verify ISOXML XML schema elements and binary grid size/values
            root_el = ET.fromstring(zf.read("TASKDATA/TASKDATA.XML"))
            self.assertEqual(root_el.tag, "ISO11783_TaskFile")
            pdt = root_el.find("PDT")
            self.assertIsNotNone(pdt)
            assert pdt is not None
            self.assertEqual(pdt.attrib["B"], "Urea 46%")
            grd = root_el.find("TSK/GRD")
            self.assertIsNotNone(grd)
            assert grd is not None
            n_cols = int(grd.attrib["E"])
            n_rows = int(grd.attrib["F"])
            raw_bin = zf.read("TASKDATA/GRD00001.bin")
            self.assertEqual(len(raw_bin), n_cols * n_rows * 4)
            grid_vals = struct.unpack(f"<{n_cols * n_rows}i", raw_bin)
            # 150 kg/ha * 100 = 15000 mg/m^2 in DDI 0006
            self.assertIn(15000, grid_vals)

        # Verify sidecar metadata was written alongside summary CSV
        sidecar = csv_path.with_suffix(".meta.json")
        self.assertTrue(sidecar.is_file())
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(meta["crs"], "EPSG:4326")
        self.assertEqual(meta["product"], "Urea 46%")


if __name__ == "__main__":
    unittest.main()
