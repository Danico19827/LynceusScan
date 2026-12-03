# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Pure statistics helpers feeding the 2D/3D viewer info bars.

The chips must describe exactly what is on screen; keeping them Qt-free lets
the math be verified without a GL context or a raster file.
"""

import unittest

import numpy as np

from lynceus.ui.viewers.point_cloud_3d import (
    class_display_name,
    scene_stats,
    stats_chip_lines,
)
from lynceus.ui.viewers.raster_2d import raster_stats


class RasterStatsTests(unittest.TestCase):
    def test_counts_and_nodata_share(self) -> None:
        array = np.array([[1.0, 2.0], [3.0, -9999.0]], dtype=np.float32)
        stats = raster_stats(array, nodata=-9999.0)
        self.assertEqual(stats["total"], 4)
        self.assertEqual(stats["valid"], 3)
        self.assertAlmostEqual(stats["nodata_pct"], 25.0)
        self.assertAlmostEqual(stats["mean"], 2.0)
        self.assertAlmostEqual(stats["median"], 2.0)

    def test_nan_is_invalid_even_without_tag(self) -> None:
        array = np.array([[1.0, np.nan], [3.0, 5.0]], dtype=np.float32)
        stats = raster_stats(array, nodata=-9999.0)
        self.assertEqual(stats["valid"], 3)
        self.assertAlmostEqual(stats["mean"], 3.0)

    def test_all_nodata_has_no_central_tendency(self) -> None:
        array = np.full((3, 3), -9999.0, dtype=np.float32)
        stats = raster_stats(array, nodata=-9999.0)
        self.assertEqual(stats["valid"], 0)
        self.assertIsNone(stats["mean"])
        self.assertIsNone(stats["median"])
        self.assertEqual(stats["nodata_pct"], 0.0)

    def test_sampling_keeps_counts_exact(self) -> None:
        array = np.zeros((40, 40), dtype=np.float32)
        array[:10, :] = 4.0
        stats = raster_stats(array, nodata=-9999.0, sample_max=16)
        self.assertEqual(stats["total"], 1600)
        self.assertEqual(stats["valid"], 1600)
        self.assertAlmostEqual(stats["mean"], 1.0, places=1)


class SceneStatsTests(unittest.TestCase):
    def test_count_and_z_range(self) -> None:
        positions = np.array(
            [[0.0, 0.0, 10.0], [1.0, 1.0, 20.0], [2.0, 2.0, 30.0]],
            dtype=np.float32,
        )
        stats = scene_stats(positions)
        self.assertEqual(stats["count"], 3)
        self.assertAlmostEqual(stats["z_min"], 10.0)
        self.assertAlmostEqual(stats["z_max"], 30.0)
        self.assertAlmostEqual(stats["z_mean"], 20.0)
        self.assertNotIn("dominant_class", stats)

    def test_dominant_class_share(self) -> None:
        positions = np.zeros((4, 3), dtype=np.float32)
        classes = np.array([2, 2, 2, 5], dtype=np.uint8)
        stats = scene_stats(positions, classes)
        self.assertEqual(stats["dominant_class"], 2)
        self.assertAlmostEqual(stats["dominant_share"], 0.75)

    def test_empty_cloud(self) -> None:
        stats = scene_stats(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(stats["count"], 0)
        self.assertNotIn("z_min", stats)

    def test_chip_lines_include_units_and_class_name(self) -> None:
        positions = np.array([[0, 0, 10.0], [0, 0, 12.0]], dtype=np.float32)
        classes = np.array([5, 5], dtype=np.uint8)
        lines = stats_chip_lines(scene_stats(positions, classes))
        self.assertEqual(len(lines), 3)
        self.assertIn("2 pts", lines[0])
        self.assertIn("10.00", lines[1])
        self.assertIn("High vegetation", lines[2])
        self.assertIn("100.0%", lines[2])

    def test_unknown_class_label_stays_generic(self) -> None:
        self.assertEqual(class_display_name(5), "High vegetation")
        self.assertEqual(class_display_name(200), "Class 200")

    def test_footprint_density_and_class_counts(self) -> None:
        positions = np.array(
            [
                [0.0, 0.0, 10.0],
                [100.0, 0.0, 15.0],
                [0.0, 100.0, 20.0],
                [100.0, 100.0, 25.0],
            ],
            dtype=np.float32,
        )
        classes = np.array([2, 2, 5, 5], dtype=np.uint8)
        stats = scene_stats(positions, classes)
        self.assertAlmostEqual(stats["x_span"], 100.0)
        self.assertAlmostEqual(stats["y_span"], 100.0)
        self.assertAlmostEqual(stats["z_span"], 15.0)
        self.assertAlmostEqual(stats["area_ha"], 1.0)
        self.assertAlmostEqual(stats["density_pts_m2"], 0.0004)
        self.assertEqual(stats["class_counts"], {2: 2, 5: 2})
        lines = stats_chip_lines(stats)
        self.assertEqual(len(lines), 4)
        self.assertIn("100 × 100 m", lines[3])
        self.assertIn("1.00 ha", lines[3])


if __name__ == "__main__":
    unittest.main()
