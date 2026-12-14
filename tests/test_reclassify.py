# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the Reclassify Points node."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np


def _write_las(path: Path, xs, ys, zs, classes, *, point_format: int = 6, withheld=None) -> None:
    version = "1.4" if point_format >= 6 else "1.2"
    hdr = laspy.LasHeader(point_format=point_format, version=version)
    hdr.scales = [0.001, 0.001, 0.001]
    hdr.offsets = [0.0, 0.0, 0.0]
    las = laspy.LasData(hdr)
    las.x = xs
    las.y = ys
    las.z = zs
    las.classification = classes
    if withheld is not None:
        las.withheld = withheld
    las.write(str(path))


class ReclassifyNodeTests(unittest.TestCase):
    def test_map_classes_and_reset_unmapped(self) -> None:
        from lynceus.nodes.lidar.clean.reclassify import tile_reclassify

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "in.laz"
            _write_las(
                src,
                np.array([0.0, 1.0, 2.0, 3.0]),
                np.array([0.0, 1.0, 2.0, 3.0]),
                np.array([0.0, 1.0, 2.0, 3.0]),
                np.array([2, 20, 21, 5], dtype=np.uint8),
                point_format=3,
            )
            ctx = {
                "session_dir": str(tmp_path),
                "mode": "map",
                "mapping": "20 -> 6, 21 -> 6",
                "reset_unmapped": False,
            }
            res = tile_reclassify({"tile_id": "t1", "file": str(src)}, ctx)
            with laspy.open(res["output"]) as r:
                pts = r.read()
                np.testing.assert_array_equal(np.asarray(pts.classification), [2, 6, 6, 5])

    def test_unclassify_all_and_clear_flags(self) -> None:
        from lynceus.nodes.lidar.clean.reclassify import tile_reclassify

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "in.laz"
            _write_las(
                src,
                np.array([0.0, 1.0, 2.0]),
                np.array([0.0, 1.0, 2.0]),
                np.array([0.0, 1.0, 2.0]),
                np.array([2, 6, 5], dtype=np.uint8),
                point_format=6,
                withheld=np.array([1, 0, 1], dtype=np.uint8),
            )
            ctx = {
                "session_dir": str(tmp_path),
                "mode": "unclassify_all",
                "target_class": 1,
                "clear_flags": True,
            }
            res = tile_reclassify({"tile_id": "t1", "file": str(src)}, ctx)
            with laspy.open(res["output"]) as r:
                pts = r.read()
                np.testing.assert_array_equal(np.asarray(pts.classification), [1, 1, 1])
                np.testing.assert_array_equal(np.asarray(pts.withheld), [0, 0, 0])

    def test_unclassify_specific_with_roi_polygon(self) -> None:
        import geopandas as gpd
        from shapely.geometry import Polygon

        from lynceus.nodes.lidar.clean.reclassify import tile_reclassify

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "in.laz"
            # Point 0 inside polygon [0..5, 0..5], Point 1 outside [10, 10]
            _write_las(
                src,
                np.array([2.0, 10.0, 3.0]),
                np.array([2.0, 10.0, 3.0]),
                np.array([0.0, 0.0, 0.0]),
                np.array([20, 20, 2], dtype=np.uint8),
                point_format=6,
            )
            gpkg = tmp_path / "roi.gpkg"
            gpd.GeoDataFrame(
                {"id": [1]},
                geometry=[Polygon([(0, 0), (5, 0), (5, 5), (0, 5)])],
            ).to_file(gpkg, driver="GPKG")

            ctx = {
                "session_dir": str(tmp_path),
                "mode": "map",
                "mapping": "20 -> 6",
                "in1_path": str(gpkg),
            }
            res = tile_reclassify({"tile_id": "t1", "file": str(src)}, ctx)
            with laspy.open(res["output"]) as r:
                pts = r.read()
                np.testing.assert_array_equal(np.asarray(pts.classification), [6, 20, 2])

    def test_legacy_format_rejects_class_over_31(self) -> None:
        from lynceus.nodes.lidar.clean.reclassify import tile_reclassify

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "in.laz"
            _write_las(
                src,
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                np.array([2, 6], dtype=np.uint8),
                point_format=3,
            )
            ctx = {
                "session_dir": str(tmp_path),
                "mode": "map",
                "mapping": "6 -> 40",
            }
            with self.assertRaises(RuntimeError):
                tile_reclassify({"tile_id": "t1", "file": str(src)}, ctx)

    def test_protect_classes_keeps_ground_and_water_untouched_inside_roi(self) -> None:
        import geopandas as gpd
        from shapely.geometry import Polygon

        from lynceus.nodes.lidar.clean.reclassify import tile_reclassify

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "in.laz"
            # All 4 points inside polygon [0..5, 0..5]: classes 2 (ground), 9 (water), 5 (veg), 1 (unclass)
            _write_las(
                src,
                np.array([1.0, 2.0, 3.0, 4.0]),
                np.array([1.0, 2.0, 3.0, 4.0]),
                np.array([0.0, 0.0, 3.0, 4.0]),
                np.array([2, 9, 5, 1], dtype=np.uint8),
                point_format=6,
            )
            gpkg = tmp_path / "roi.gpkg"
            gpd.GeoDataFrame(
                {"id": [1]},
                geometry=[Polygon([(0, 0), (5, 0), (5, 5), (0, 5)])],
            ).to_file(gpkg, driver="GPKG")

            ctx = {
                "session_dir": str(tmp_path),
                "mode": "unclassify_all",
                "target_class": 6,
                "protect_classes": "2, 9",
                "in1_path": str(gpkg),
            }
            res = tile_reclassify({"tile_id": "t1", "file": str(src)}, ctx)
            with laspy.open(res["output"]) as r:
                pts = r.read()
                np.testing.assert_array_equal(np.asarray(pts.classification), [2, 9, 6, 6])


if __name__ == "__main__":
    unittest.main()
