# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""3D cross-section helpers (pure math) and the section chart cap."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np


def _cloud() -> np.ndarray:
    """5x5 grid at z = index, so every expected value is known."""
    xs, ys = np.meshgrid(np.arange(5.0), np.arange(5.0))
    zs = (xs + ys).ravel()
    return np.column_stack((xs.ravel(), ys.ravel(), zs))


class CrossSectionTests(unittest.TestCase):
    def test_x_plane_keeps_one_column(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import cross_section

        along, z, classes = cross_section(_cloud(), None, "x", 2.0, 0.4)
        self.assertEqual(along.size, 5)
        np.testing.assert_allclose(np.sort(along), np.arange(5.0))
        self.assertTrue(np.all(np.isfinite(z)))
        self.assertIsNone(classes)

    def test_y_plane_keeps_one_row(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import cross_section

        along, _z, _classes = cross_section(_cloud(), None, "y", 3.0, 0.0)
        self.assertEqual(along.size, 5)
        np.testing.assert_allclose(np.sort(along), np.arange(5.0))

    def test_thickness_widens_the_band(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import cross_section

        thin, _z, _c = cross_section(_cloud(), None, "x", 2.0, 0.4)
        thick, _z, _c = cross_section(_cloud(), None, "x", 2.0, 1.6)
        self.assertEqual(thin.size, 5)  # only the x = 2 column
        self.assertEqual(thick.size, 15)  # x = 1, 2 and 3

    def test_classes_are_sliced_with_the_points(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import cross_section

        cloud = _cloud()
        classes = np.arange(cloud.shape[0]) % 3
        along, _z, sliced = cross_section(cloud, classes, "x", 0.0, 0.0)
        self.assertIsNotNone(sliced)
        self.assertEqual(sliced.size, along.size)
        # The first column is y = 0..4 -> rows 0, 5, 10, 15, 20.
        np.testing.assert_array_equal(sliced, np.array([0, 5, 10, 15, 20]) % 3)

    def test_empty_band_returns_nothing(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import cross_section

        along, z, sliced = cross_section(_cloud(), None, "x", 99.0, 0.5)
        self.assertEqual(along.size, 0)
        self.assertEqual(z.size, 0)
        self.assertIsNone(sliced)

    def test_empty_cloud_returns_nothing(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import cross_section

        for positions in (None, np.empty((0, 3))):
            along, z, sliced = cross_section(positions, None, "x", 0.0, 1.0)
            self.assertEqual(along.size, 0)
            self.assertEqual(z.size, 0)
            self.assertIsNone(sliced)

    def test_extent_and_stats(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import (
            cross_section_stats,
            section_extent,
        )

        self.assertEqual(section_extent(_cloud()), (0.0, 4.0, 0.0, 4.0))
        self.assertEqual(section_extent(None), (0.0, 0.0, 0.0, 0.0))
        empty = cross_section_stats(np.array([]), np.array([]))
        self.assertEqual(empty, {"count": 0})
        stats = cross_section_stats(
            np.array([0.0, 2.0, 5.0]), np.array([10.0, 14.0, 12.0])
        )
        self.assertEqual(stats["count"], 3)
        self.assertAlmostEqual(stats["span"], 5.0)
        self.assertAlmostEqual(stats["z_min"], 10.0)
        self.assertAlmostEqual(stats["z_max"], 14.0)
        self.assertAlmostEqual(stats["z_mean"], 12.0)


class SectionChartTests(unittest.TestCase):
    def setUp(self) -> None:
        from PySide6.QtWidgets import QApplication

        self._app = QApplication.instance() or QApplication([])

    def test_oversized_section_is_decimated(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import (
            CROSS_SECTION_DOTS_MAX,
            _SectionChart,
        )

        chart = _SectionChart()
        along = np.linspace(0.0, 100.0, 50_000)
        z = np.linspace(0.0, 10.0, 50_000)
        classes = np.zeros(50_000, dtype=np.uint8)
        chart.set_section(along, z, classes)
        drawn = sum(group[1].size for group in chart._groups)
        self.assertLessEqual(drawn, CROSS_SECTION_DOTS_MAX)
        self.assertGreater(drawn, 0)
        chart.deleteLater()

    def test_colors_follow_the_classes(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import _SectionChart

        chart = _SectionChart()
        chart.set_section(
            np.array([0.0, 1.0, 2.0]),
            np.array([5.0, 5.0, 5.0]),
            np.array([2, 6, 6], dtype=np.uint8),
        )
        self.assertEqual(len(chart._groups), 2)  # ground + building
        self.assertEqual(
            sorted(group[1].size for group in chart._groups), [1, 2]
        )
        chart.deleteLater()

    def test_empty_section_has_no_groups(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import _SectionChart

        chart = _SectionChart()
        chart.set_section(np.array([]), np.array([]), None)
        self.assertEqual(chart._groups, [])
        self.assertFalse(chart._has_points)
        chart.deleteLater()


if __name__ == "__main__":
    unittest.main()
