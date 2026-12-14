# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for Cluster Objects (DBSCAN) node."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np


def _write_laz(path: Path, xyz: np.ndarray, cls: np.ndarray) -> None:
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.scales = [0.001, 0.001, 0.001]
    hdr.offsets = [float(xyz[:, 0].min()), float(xyz[:, 1].min()), float(xyz[:, 2].min())]
    las = laspy.LasData(hdr)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.classification = cls
    las.write(str(path))


class ClusterObjectsTests(unittest.TestCase):
    def test_clusters_two_buildings_and_ignores_ground_and_noise(self) -> None:
        from lynceus.nodes.ml.cluster_objects import barrier_cluster_objects

        rng = np.random.default_rng(7)
        b1 = rng.uniform([0, 0, 5], [4, 4, 8], (80, 3))
        b2 = rng.uniform([20, 20, 4], [25, 25, 9], (90, 3))
        noise = np.array([[50.0, 50.0, 10.0], [50.2, 50.1, 10.1]])
        ground = rng.uniform([-5, -5, 0], [30, 30, 0.2], (150, 3))
        xyz = np.vstack([b1, b2, noise, ground])
        cls = np.concatenate([
            np.full(80, 6, dtype=np.uint8),
            np.full(90, 6, dtype=np.uint8),
            np.full(2, 6, dtype=np.uint8),
            np.full(150, 2, dtype=np.uint8),
        ])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            laz = root / "scene.laz"
            _write_laz(laz, xyz, cls)
            out = barrier_cluster_objects({
                "session_dir": str(root / "sess"),
                "point_cloud_path": str(laz),
                "source_classes": "6",
                "mode": "2d",
                "eps_m": 2.0,
                "min_points": 10,
                "voxel_m": 0.0,
            })
            self.assertEqual(out["objects"], 2)
            gdf = gpd.read_file(out["vector"])
            self.assertEqual(len(gdf), 2)
            self.assertTrue((gdf["class_code"] == 6).all())
            self.assertTrue(Path(out["table"]).is_file())

    def test_3d_mode_separates_vertically_stacked_objects(self) -> None:
        from lynceus.nodes.ml.cluster_objects import barrier_cluster_objects

        rng = np.random.default_rng(11)
        low = rng.uniform([0, 0, 1], [3, 3, 2], (50, 3))
        high = rng.uniform([0, 0, 10], [3, 3, 12], (50, 3))
        xyz = np.vstack([low, high])
        cls = np.full(100, 14, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            laz = root / "stacked.laz"
            _write_laz(laz, xyz, cls)
            out_3d = barrier_cluster_objects({
                "session_dir": str(root / "sess_3d"),
                "point_cloud_path": str(laz),
                "source_classes": "14",
                "mode": "3d",
                "eps_m": 1.5,
                "min_points": 10,
                "voxel_m": 0.0,
            })
            self.assertEqual(out_3d["objects"], 2)


if __name__ == "__main__":
    unittest.main()
