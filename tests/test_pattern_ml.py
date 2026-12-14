# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for few-shot Train Pattern Model & Detect Patterns nodes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pyogrio
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box


class PatternMLTests(unittest.TestCase):
    def test_point_cloud_positive_only_trains_and_detects_remaining_objects(self) -> None:
        from lynceus.nodes.ml.detect_patterns import barrier_detect_patterns
        from lynceus.nodes.ml.train_pattern_model import barrier_train_pattern_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)

            # 12 crop patches on a 3x4 grid (centers spaced 12 m apart) over ground
            centers = [(350020.0 + c * 12.0, 7390020.0 + r * 12.0) for r in range(3) for c in range(4)]
            xs_list, ys_list, zs_list, int_list, ndvi_list = [], [], [], [], []
            # Ground background (4000 pts)
            gx = rng.uniform(350000.0, 350080.0, 4000)
            gy = rng.uniform(7390000.0, 7390060.0, 4000)
            gz = rng.normal(0.0, 0.05, 4000)
            xs_list.append(gx)
            ys_list.append(gy)
            zs_list.append(gz)
            int_list.append(rng.normal(50.0, 5.0, 4000))
            ndvi_list.append(rng.normal(0.10, 0.03, 4000))

            # 12 elevated green crops (~3 m high, radius 2 m, ndvi ~ 0.80)
            for cx, cy in centers:
                ang = rng.uniform(0.0, 2 * np.pi, 180)
                rad = np.sqrt(rng.uniform(0.0, 1.0, 180)) * 2.0
                xs_list.append(cx + rad * np.cos(ang))
                ys_list.append(cy + rad * np.sin(ang))
                zs_list.append(rng.normal(3.2, 0.25, 180))
                int_list.append(rng.normal(210.0, 10.0, 180))
                ndvi_list.append(rng.normal(0.82, 0.04, 180))

            xs = np.concatenate(xs_list)
            ys = np.concatenate(ys_list)
            zs = np.concatenate(zs_list)
            ints = np.clip(np.concatenate(int_list), 1, 65000).astype(np.uint16)
            ndvi = np.concatenate(ndvi_list).astype(np.float32)

            laz_path = root / "field.laz"
            hdr = laspy.LasHeader(version="1.4", point_format=0)
            hdr.scales = np.array([0.001, 0.001, 0.001])
            hdr.offsets = np.array([350000.0, 7390000.0, -5.0])
            hdr.add_extra_dim(laspy.ExtraBytesParams(name="ndvi", type=np.float32))
            import pyproj
            hdr.add_crs(pyproj.CRS.from_epsg(32720))

            rec = laspy.ScaleAwarePointRecord.zeros(
                xs.shape[0], point_format=hdr.point_format, scales=hdr.scales, offsets=hdr.offsets
            )
            rec.x = xs
            rec.y = ys
            rec.z = zs
            rec.intensity = ints
            rec["ndvi"] = ndvi
            with laspy.open(str(laz_path), mode="w", header=hdr) as w:
                w.write_points(rec)

            # User draws 2 positive polygons + 1 extra positive polygon in a second vector layer
            pos_polys = [box(cx - 2.1, cy - 2.1, cx + 2.1, cy + 2.1) for cx, cy in centers[:2]]
            pos_gpkg = root / "pos.gpkg"
            gpd.GeoDataFrame({"id": [1, 2]}, geometry=pos_polys, crs="EPSG:32720").to_file(
                str(pos_gpkg), driver="GPKG"
            )
            extra_gpkg = root / "extra_pos.gpkg"
            cx2, cy2 = centers[2]
            gpd.GeoDataFrame({"id": [3]}, geometry=[box(cx2 - 2.1, cy2 - 2.1, cx2 + 2.1, cy2 + 2.1)], crs="EPSG:32720").to_file(
                str(extra_gpkg), driver="GPKG"
            )

            train_out = barrier_train_pattern_model({
                "session_dir": str(root / "sess_train"),
                "in0_path": str(pos_gpkg),
                "in2_path": str(extra_gpkg),
                "point_cloud_path": str(laz_path),
            })
            self.assertGreaterEqual(train_out["accuracy"], 0.70)
            self.assertTrue(Path(train_out["ml_model"]).is_file())

            det_out = barrier_detect_patterns({
                "session_dir": str(root / "sess_det"),
                "in0_path": train_out["ml_model"],
                "point_cloud_path": str(laz_path),
                "target_class_code": 42,
                "min_confidence": 0.55,
            })
            self.assertGreaterEqual(det_out["detected_count"], 10)
            det_gdf = pyogrio.read_dataframe(det_out["vector"])
            self.assertEqual(len(det_gdf), det_out["detected_count"])
            self.assertIn("confidence", det_gdf.columns)

            with laspy.open(det_out["point_cloud"]) as reader:
                pts = reader.read()
                self.assertIn("pattern_prob", pts.point_format.dimension_names)
                cls = np.asarray(pts.classification)
                self.assertGreater(int((cls == 42).sum()), 1500)

    def test_raster_positive_vs_negative_training_and_detection(self) -> None:
        from lynceus.nodes.ml.detect_patterns import barrier_detect_patterns
        from lynceus.nodes.ml.train_pattern_model import barrier_train_pattern_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = root / "ndvi.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(1.0, -1.0)
            arr = np.full((30, 30), 0.15, dtype=np.float32)
            # Two target crop patches (high NDVI 0.85) + one weed patch (moderate 0.45)
            arr[3:8, 3:8] = 0.85
            arr[18:23, 18:23] = 0.85
            arr[3:8, 18:23] = 0.45
            with rasterio.open(
                tif, "w", driver="GTiff", height=30, width=30, count=1,
                dtype="float32", crs="EPSG:32720", transform=tr,
            ) as ds:
                ds.write(arr, 1)

            pos_gpkg = root / "pos.gpkg"
            neg_gpkg = root / "neg.gpkg"
            gpd.GeoDataFrame({"id": [1]}, geometry=[box(350003.0, 7389992.0, 350008.0, 7389997.0)], crs="EPSG:32720").to_file(str(pos_gpkg), driver="GPKG")
            gpd.GeoDataFrame({"id": [1]}, geometry=[box(350018.0, 7389992.0, 350023.0, 7389997.0)], crs="EPSG:32720").to_file(str(neg_gpkg), driver="GPKG")

            train_out = barrier_train_pattern_model({
                "session_dir": str(root / "sess_tr"),
                "tile_scope": "grp1::train",
                "in0_path": str(pos_gpkg),
                "in1_path": str(neg_gpkg),
                "in3_path": str(tif),
            })
            self.assertIn("grp1__train", train_out["ml_model"])
            self.assertGreaterEqual(train_out["f1"], 0.90)

            det_out = barrier_detect_patterns({
                "session_dir": str(root / "sess_tr"),
                "tile_scope": "grp1::detect",
                "in0_path": train_out["ml_model"],
                "in2_path": str(tif),
                "min_confidence": 0.55,
            })
            # Should detect the 2 high-NDVI crop patches, excluding the moderate-NDVI weed patch
            self.assertEqual(det_out["detected_count"], 2)

            # Reused group-renamed fallback: expected f7e75bf8__551681a1 resolves to old_grp__551681a1
            from lynceus.processing.pattern_ml import _resolve_existing_path
            old_dir = root / "sess_reuse" / "old_grp__551681a1"
            old_dir.mkdir(parents=True)
            reused_vec = old_dir / "vector.gpkg"
            reused_vec.write_bytes(b"gpkg")
            resolved = _resolve_existing_path(
                {"session_dir": str(root / "sess_reuse")},
                str(root / "sess_reuse" / "f7e75bf8__551681a1" / "vector.gpkg"),
            )
            self.assertEqual(Path(resolved), reused_vec)

    def test_polygon_holdout_80_20_runs_when_five_or_more_polygons(self) -> None:
        from lynceus.nodes.ml.train_pattern_model import barrier_train_pattern_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = root / "ndvi.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(1.0, -1.0)
            arr = np.full((40, 40), 0.15, dtype=np.float32)
            pos_polys = []
            for i in range(6):
                r0 = 2 + i * 6
                arr[r0 : r0 + 3, 2:6] = 0.85
                pos_polys.append(box(350002.0, 7390000.0 - (r0 + 3), 350006.0, 7390000.0 - r0))
            with rasterio.open(
                tif, "w", driver="GTiff", height=40, width=40, count=1,
                dtype="float32", crs="EPSG:32720", transform=tr,
            ) as ds:
                ds.write(arr, 1)

            pos_gpkg = root / "pos6.gpkg"
            gpd.GeoDataFrame({"id": list(range(6))}, geometry=pos_polys, crs="EPSG:32720").to_file(
                str(pos_gpkg), driver="GPKG"
            )
            out = barrier_train_pattern_model({
                "session_dir": str(root / "sess"),
                "in0_path": str(pos_gpkg),
                "in3_path": str(tif),
            })
            csv_txt = Path(out["table"]).read_text(encoding="utf-8")
            self.assertIn("evaluation_mode,polygon_holdout_80_20", csv_txt)


if __name__ == "__main__":
    unittest.main()
