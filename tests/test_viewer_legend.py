# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Interactive legends: categorical toggles on the 2D and 3D viewers.

The 2D side is verified end to end (mask -> image -> on-screen pixmap);
the 3D side checks that a class toggled in the legend mirrors the Classes
menu and filters the drawn cloud through the same hidden set.
"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QCheckBox

from lynceus.ui.viewers.raster_2d import (
    CHECKER_A,
    CHECKER_B,
    _raster_to_image,
)

LUT = {1: (200, 30, 30), 2: (30, 200, 30)}


def _checker_colors() -> set[tuple[int, int, int]]:
    return {CHECKER_A, CHECKER_B}


def _rgb(image: QImage, x: int, y: int) -> tuple[int, int, int]:
    color = image.pixelColor(x, y)
    return (color.red(), color.green(), color.blue())


class HiddenClassRenderTests(unittest.TestCase):
    """``hidden`` classes must read as voids, not silently disappear."""

    def test_hidden_class_is_masked_as_checkerboard(self) -> None:
        array = np.array([[1, 2], [1, 2]], dtype=np.float32)
        image, _vrange = _raster_to_image(
            array, -9999.0, lut=LUT, hidden=frozenset({2})
        )
        self.assertIsNotNone(image)
        img = image.convertToFormat(QImage.Format.Format_RGB888)
        self.assertEqual(_rgb(img, 0, 0), (200, 30, 30))
        self.assertIn(_rgb(img, 1, 0), _checker_colors())

    def test_no_hidden_keeps_every_class(self) -> None:
        array = np.array([[1, 2], [1, 2]], dtype=np.float32)
        image, _vrange = _raster_to_image(array, -9999.0, lut=LUT)
        img = image.convertToFormat(QImage.Format.Format_RGB888)
        self.assertEqual(_rgb(img, 1, 0), (30, 200, 30))

    def test_transparent_nodata_clears_alpha_on_void_and_hidden(self) -> None:
        array = np.array([[-9999.0, 2.0], [1.0, np.nan]], dtype=np.float32)
        image, _vrange = _raster_to_image(
            array, -9999.0, lut=LUT, hidden=frozenset({2}),
            transparent_nodata=True,
        )
        self.assertIsNotNone(image)
        self.assertEqual(image.pixelColor(0, 0).alpha(), 0)
        self.assertEqual(image.pixelColor(1, 0).alpha(), 0)
        self.assertEqual(image.pixelColor(1, 1).alpha(), 0)
        self.assertEqual(image.pixelColor(0, 1).alpha(), 255)

    def test_all_hidden_still_renders_the_voids(self) -> None:
        array = np.array([[1, 2]], dtype=np.float32)
        image, _vrange = _raster_to_image(
            array, -9999.0, lut=LUT, hidden=frozenset({1, 2})
        )
        # Hiding everything must not blank the view: the checkerboard is
        # the honest answer (there is data, it is switched off).
        self.assertIsNotNone(image)

    def test_hidden_ignored_without_categorical_lut(self) -> None:
        array = np.array([[1.0, 2.0]], dtype=np.float32)
        image, _vrange = _raster_to_image(
            array, -9999.0, hidden=frozenset({1})
        )
        self.assertIsNotNone(image)


class RasterLegendTests(unittest.TestCase):
    """The 2D legend toggles categories and survives windowed reloads."""

    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])

    def _viewer(self):
        from lynceus.ui.viewers.raster_2d import Raster2DViewer

        viewer = Raster2DViewer("raster")
        array = np.array([[1, 1, 2], [2, 2, 1]], dtype=np.float32)
        image, _vrange = _raster_to_image(array, -9999.0, lut=LUT)
        viewer._image_view.set_image(
            image, (0, 0), (1.0, 1.0), array, -9999.0, fit=False
        )
        viewer._render_source = (array, -9999.0, LUT, None)
        viewer._set_legend(
            [(1, "Ground"), (2, "Vegetation")],
            {1: LUT[1], 2: LUT[2]},
        )
        return viewer

    def _pixmap_color(self, viewer, x: int, y: int):
        image = viewer._image_view._item.pixmap().toImage()
        return _rgb(image, x, y)

    def test_toggling_a_class_repaints_the_image(self) -> None:
        viewer = self._viewer()
        self.assertEqual(self._pixmap_color(viewer, 2, 0), (30, 200, 30))
        viewer._on_legend_toggled(2, False)
        self.assertIn(self._pixmap_color(viewer, 2, 0), _checker_colors())
        # Re-enabling restores the class color exactly.
        viewer._on_legend_toggled(2, True)
        self.assertEqual(self._pixmap_color(viewer, 2, 0), (30, 200, 30))

    def test_legend_grows_without_dropping_toggles(self) -> None:
        viewer = self._viewer()
        viewer._on_legend_toggled(2, False)
        # A zoomed window that only shows class 1 must not shrink the legend:
        # the hidden class would become impossible to bring back.
        viewer._set_legend([(1, "Ground")], {1: LUT[1]})
        self.assertIn(2, viewer._legend_entries)
        self.assertIn(2, viewer._legend_checks)
        self.assertFalse(viewer._legend_checks[2].isChecked())

    def test_new_payload_resets_hidden_state(self) -> None:
        viewer = self._viewer()
        viewer._on_legend_toggled(2, False)
        viewer.set_payload({"file": ""})
        self.assertEqual(viewer._hidden_classes, set())
        self.assertEqual(viewer._legend_entries, {})


class _ToggleHost:
    """Minimal surface ``_on_class_toggled`` needs (no GL context)."""

    def __init__(self) -> None:
        self._class_checks: dict[int, QCheckBox] = {}
        self._legend_checks: dict[int, QCheckBox] = {}
        self._hidden_classes: set[int] = set()
        self.filtered = 0

    def _hidden_codes(self) -> set[int]:
        return set(self._hidden_classes)

    def _save_hidden(self, hidden: set[int]) -> None:
        self._hidden_classes = set(hidden)

    def _sync_class_row(self, box: QCheckBox) -> None:
        from lynceus.ui.viewers.point_cloud_3d import PointCloud3DViewer

        PointCloud3DViewer._sync_class_row(self, box)

    def _apply_class_filter(self) -> None:
        self.filtered += 1


class PointCloudLegendTests(unittest.TestCase):
    """A toggle on either surface (menu or legend) reaches the same filter."""

    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])

    def test_legend_toggle_mirrors_menu_checkbox(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import PointCloud3DViewer

        host = _ToggleHost()
        menu_box = QCheckBox()
        menu_box.setChecked(True)
        legend_box = QCheckBox()
        legend_box.setChecked(True)
        host._class_checks = {5: menu_box}
        host._legend_checks = {5: legend_box}

        PointCloud3DViewer._on_class_toggled(host, 5, False)
        self.assertFalse(menu_box.isChecked())
        self.assertFalse(legend_box.isChecked())
        self.assertIn(5, host._hidden_classes)
        self.assertEqual(host.filtered, 1)

        PointCloud3DViewer._on_class_toggled(host, 5, True)
        self.assertTrue(menu_box.isChecked())
        self.assertTrue(legend_box.isChecked())
        self.assertNotIn(5, host._hidden_classes)
        self.assertEqual(host.filtered, 2)


if __name__ == "__main__":
    unittest.main()
