# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Cross-section profile helpers of the raster viewer (pure math).

Sampling, statistics and CSV serialization are Qt-free on purpose: the
chart is just a painter over these numbers.
"""

import os
import unittest

import numpy as np

from lynceus.ui.viewers.raster_2d import (
    profile_csv_rows,
    profile_samples,
    profile_summary,
)


class ProfileSamplingTests(unittest.TestCase):
    def test_horizontal_line_matches_cells(self) -> None:
        array = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
        distances, values = profile_samples(
            array, (0, 0), (1.0, 1.0), (0.5, 0.5), (3.5, 0.5), -9999.0
        )
        np.testing.assert_allclose(values, [10.0, 20.0, 30.0, 40.0])
        # No affine given: distance is counted in array cells.
        np.testing.assert_allclose(distances, [0.0, 1.0, 2.0, 3.0])

    def test_void_cells_become_nan(self) -> None:
        array = np.array([[1.0, -9999.0, 3.0]], dtype=np.float32)
        _distances, values = profile_samples(
            array, (0, 0), (1.0, 1.0), (0.5, 0.5), (2.5, 0.5), -9999.0
        )
        self.assertTrue(np.isfinite(values[0]))
        self.assertTrue(np.isnan(values[1]))
        self.assertTrue(np.isfinite(values[2]))

    def test_outside_cells_stay_nan(self) -> None:
        array = np.ones((1, 2), dtype=np.float32)
        _distances, values = profile_samples(
            array, (0, 0), (1.0, 1.0), (-3.5, 0.5), (0.5, 0.5), -9999.0
        )
        self.assertTrue(np.isnan(values).any())

    def test_affine_gives_world_distances(self) -> None:
        array = np.array([[5.0, 5.0, 5.0]], dtype=np.float32)
        # 2 m per pixel, no rotation: three samples span 4 m.
        coeffs = (2.0, 0.0, 100.0, 0.0, -2.0, 200.0)
        distances, _values = profile_samples(
            array, (0, 0), (1.0, 1.0), (0.5, 0.5), (2.5, 0.5),
            -9999.0, coeffs=coeffs,
        )
        np.testing.assert_allclose(distances, [0.0, 2.0, 4.0])

    def test_degenerate_line_returns_empty(self) -> None:
        array = np.ones((3, 3), dtype=np.float32)
        distances, values = profile_samples(
            array, (0, 0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0), -9999.0
        )
        self.assertEqual(distances.size, 0)
        self.assertEqual(values.size, 0)

    def test_sample_cap_is_respected(self) -> None:
        array = np.ones((1, 5000), dtype=np.float32)
        distances, values = profile_samples(
            array, (0, 0), (1.0, 1.0), (0.5, 0.5), (4999.5, 0.5),
            -9999.0, max_samples=64,
        )
        self.assertEqual(values.size, 64)
        self.assertEqual(distances.size, 64)

    def test_decimated_window_maps_through_origin_and_step(self) -> None:
        array = np.array([[7.0]], dtype=np.float32)
        # One cell covering 4x4 full pixels: origin (8, 4), step (4, 4).
        distances, values = profile_samples(
            array, (8.0, 4.0), (4.0, 4.0), (9.0, 5.0), (11.0, 5.0), -9999.0
        )
        self.assertTrue(np.all(values == 7.0))
        self.assertEqual(distances.size, 2)


class ProfileSummaryTests(unittest.TestCase):
    def test_stats_ignore_voids(self) -> None:
        distances = np.array([0.0, 1.0, 2.0, 3.0])
        values = np.array([10.0, np.nan, 14.0, 16.0])
        summary = profile_summary(distances, values)
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["valid"], 3)
        self.assertAlmostEqual(summary["length"], 3.0)
        self.assertAlmostEqual(summary["z_min"], 10.0)
        self.assertAlmostEqual(summary["z_max"], 16.0)
        self.assertAlmostEqual(summary["z_mean"], 40.0 / 3.0)

    def test_all_void_has_no_statistics(self) -> None:
        summary = profile_summary(
            np.array([0.0, 1.0]), np.array([np.nan, np.nan])
        )
        self.assertEqual(summary["valid"], 0)
        self.assertIsNone(summary["z_min"])

    def test_empty_profile(self) -> None:
        summary = profile_summary(np.array([]), np.array([]))
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["length"], 0.0)


class ProfileCsvTests(unittest.TestCase):
    def test_rows_keep_voids_empty(self) -> None:
        rows = profile_csv_rows(
            np.array([0.0, 1.5, 3.0]),
            np.array([12.345678, np.nan, 14.0]),
        )
        self.assertEqual(rows[0], "distance,value")
        self.assertEqual(rows[1], "0.000,12.3457")
        self.assertEqual(rows[2], "1.500,")
        self.assertEqual(rows[3], "3.000,14.0000")


class RasterProfileUiTests(unittest.TestCase):
    """The toolbar toggle and the drawn section wire up (offscreen)."""

    def setUp(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        self._app = QApplication.instance() or QApplication([])

    def _viewer(self):
        from lynceus.ui.viewers.raster_2d import Raster2DViewer, _raster_to_image

        viewer = Raster2DViewer("raster")
        array = np.tile(np.array([[1.0, 2.0, 3.0]], dtype=np.float32), (3, 1))
        image, _vrange = _raster_to_image(array, -9999.0)
        viewer._image_view.set_image(
            image, (0, 0), (1.0, 1.0), array, -9999.0, fit=False
        )
        viewer._render_source = (array, -9999.0, None, None)
        return viewer

    def test_button_switches_drag_mode(self) -> None:
        viewer = self._viewer()
        viewer._profile_button.setChecked(True)
        self.assertTrue(viewer._image_view._profile_mode)
        viewer._profile_button.setChecked(False)
        self.assertFalse(viewer._image_view._profile_mode)

    def test_drawn_line_charts_and_enables_export(self) -> None:
        viewer = self._viewer()
        self.assertFalse(viewer._profile_export.isEnabled())
        viewer._on_profile_drawn(0.5, 1.5, 2.5, 1.5)
        self.assertTrue(viewer._profile_chart.isVisibleTo(viewer))
        self.assertTrue(viewer._profile_export.isEnabled())
        self.assertEqual(viewer._profile_values[1].size, 3)

    def test_void_line_disables_export(self) -> None:
        viewer = self._viewer()
        viewer._render_source = (
            np.full((3, 3), -9999.0, dtype=np.float32), -9999.0, None, None
        )
        viewer._on_profile_drawn(0.5, 0.5, 2.5, 2.5)
        self.assertFalse(viewer._profile_export.isEnabled())


class Map2DProfileTests(unittest.TestCase):
    """Profile button and scene drag work when Raster2DViewer is hosted in Map2DViewer."""

    def setUp(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        self._app = QApplication.instance() or QApplication([])

    def test_embedded_profile_toggles_map_view_and_samples_raster(self) -> None:
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QGraphicsPixmapItem
        from lynceus.ui.viewers.map_2d import Map2DViewer, _MapLayer
        from lynceus.ui.viewers.raster_2d import Raster2DViewer, _raster_to_image

        map_viewer = Map2DViewer()
        child = Raster2DViewer("raster", map_viewer._inspector_stack)
        child.set_embedded(True)
        array = np.tile(np.array([[10.0, 20.0, 30.0]], dtype=np.float32), (3, 1))
        image, _vrange = _raster_to_image(array, -9999.0)
        child._image_view.set_image(
            image, (0, 0), (1.0, 1.0), array, -9999.0, fit=False
        )
        child._render_source = (array, -9999.0, None, None)

        item = QGraphicsPixmapItem(QPixmap.fromImage(image))
        map_viewer._view._scene.addItem(item)
        key = "synthetic_raster"
        layer = _MapLayer(
            key=key,
            title="Synthetic",
            kind="raster",
            kind_label="Raster",
            viewer=child,
            pixmap_item=item,
        )
        map_viewer._layers.append(layer)
        map_viewer._inspector_stack.addWidget(child)
        child.profile_mode_changed.connect(
            lambda enabled, k=key: map_viewer._on_layer_profile_toggled(k, enabled)
        )
        map_viewer._select_layer(key)
        try:
            child._profile_button.setChecked(True)
            self.assertTrue(map_viewer._view._profile_mode)
            map_viewer._view.profile_requested.emit(0.5, 1.5, 2.5, 1.5)
            self.assertTrue(child._profile_chart.isVisibleTo(child))
            self.assertTrue(child._profile_export.isEnabled())
            self.assertEqual(child._profile_values[1].size, 3)

            child._profile_button.setChecked(False)
            self.assertFalse(map_viewer._view._profile_mode)
        finally:
            map_viewer.close()
            map_viewer.deleteLater()


if __name__ == "__main__":
    unittest.main()
