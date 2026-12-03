# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Viewer captures and the 3D elevation legend.

Captures are high-quality images of what the viewer shows: the shared
widget renderer keeps chrome crisp, the raster viewer re-reads the visible
window at capture resolution, and the 3D viewer supersamples its GL scene.
These tests stay offscreen (no GL): the raster path and the pure helpers
are covered here, the GL frame path lives in ``test_cloud_load``.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

# Offscreen is fine for everything here: no GL context is created.
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _write_raster(path: Path, width: int = 400, height: int = 300) -> None:
    import rasterio
    from affine import Affine

    values = np.linspace(100.0, 200.0, width * height, dtype=np.float32)
    values = values.reshape(height, width)
    with rasterio.open(
        str(path), "w", driver="GTiff", width=width, height=height,
        count=1, dtype="float32", crs="EPSG:32633", nodata=-9999.0,
        transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000300.0),
    ) as dataset:
        dataset.write(values, 1)


def _pump(app, predicate, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


class WidgetImageTests(unittest.TestCase):
    def test_scale_multiplies_the_logical_size(self) -> None:
        from PySide6.QtWidgets import QWidget

        from lynceus.ui.viewers.base import widget_image

        app = _app()
        widget = QWidget()
        widget.resize(120, 80)
        widget.show()
        app.processEvents()
        try:
            image = widget_image(widget, 2.0)
            self.assertEqual(image.width(), 240)
            self.assertEqual(image.height(), 160)
            single = widget_image(widget, 1.0)
            self.assertEqual(single.width(), 120)
            self.assertEqual(single.height(), 80)
        finally:
            widget.close()


class ElevationLegendTests(unittest.TestCase):
    def test_ramp_top_is_high_and_bottom_is_low(self) -> None:
        from lynceus.ui.viewers.palette import elevation_colors

        from lynceus.ui.viewers.point_cloud_3d import elevation_ramp_image

        image = elevation_ramp_image(6, 64)
        self.assertEqual((image.width(), image.height()), (6, 64))
        expected = (elevation_colors(np.array([1.0, 0.0], np.float32))
                    * 255.0).astype(np.uint8)
        top = image.pixelColor(3, 0)
        bottom = image.pixelColor(3, 63)
        self.assertEqual(
            (top.red(), top.green(), top.blue()),
            tuple(int(v) for v in expected[0]),
        )
        self.assertEqual(
            (bottom.red(), bottom.green(), bottom.blue()),
            tuple(int(v) for v in expected[1]),
        )

    def test_labels_report_max_mid_min_and_range(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import elevation_labels

        top, mid, bottom, span = elevation_labels(100.0, 140.0)
        self.assertEqual(top, "140.00 m")
        self.assertEqual(mid, "120.00 m")
        self.assertEqual(bottom, "100.00 m")
        self.assertIn("40.00 m", span)

    def test_legend_is_elevation_only_and_shows_the_range(self) -> None:
        from lynceus.ui.viewers.point_cloud_3d import PointCloud3DViewer

        app = _app()
        viewer = PointCloud3DViewer("point_cloud")
        try:
            viewer._update_elevation_legend(12.5, 44.0)
            self.assertTrue(viewer._elev_legend.isHidden())
            viewer._color_combo.setCurrentIndex(
                viewer._color_combo.findData("elevation")
            )
            app.processEvents()
            self.assertFalse(viewer._elev_legend.isHidden())
            self.assertEqual(viewer._elev_max.text(), "44.00 m")
            self.assertEqual(viewer._elev_min.text(), "12.50 m")
            self.assertIn("31.50 m", viewer._elev_range.text())
            viewer._color_combo.setCurrentIndex(
                viewer._color_combo.findData("single")
            )
            app.processEvents()
            self.assertTrue(viewer._elev_legend.isHidden())
        finally:
            viewer.close()
            viewer.deleteLater()


class RasterCaptureTests(unittest.TestCase):
    def test_capture_keeps_chrome_and_reads_the_window_at_scale(self) -> None:
        from lynceus.ui.viewers.raster_2d import Raster2DViewer

        app = _app()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dtm.tif"
            _write_raster(path)
            viewer = Raster2DViewer("raster")
            viewer.resize(640, 480)
            try:
                viewer.show()
                viewer.set_payload({"file": str(path)})
                loaded = _pump(
                    app, lambda: viewer._raster_meta is not None
                    and viewer._image_view._item is not None,
                )
                self.assertTrue(loaded, "raster overview never loaded")
                app.processEvents()
                detail = viewer._snapshot_window(2.0)
                self.assertIsNotNone(detail)
                target, rendered = detail
                self.assertGreater(rendered.width(), 0)
                self.assertGreater(rendered.height(), 0)
                # The window maps onto the on-screen viewport, never a
                # different area of the raster.
                viewport = viewer._image_view.viewport()
                self.assertGreater(target.width(), viewport.width() * 0.5)
                self.assertLessEqual(target.width(), viewport.width() + 2)
                image = viewer.capture_image(2.0)
                self.assertIsNotNone(image)
                self.assertEqual(image.width(), viewer.width() * 2)
                self.assertEqual(image.height(), viewer.height() * 2)
            finally:
                viewer.close()
                viewer.deleteLater()

    def test_capture_without_data_is_none(self) -> None:
        from lynceus.ui.viewers.raster_2d import Raster2DViewer

        _app()
        viewer = Raster2DViewer("raster")
        try:
            self.assertIsNone(viewer.capture_image(2.0))
        finally:
            viewer.close()
            viewer.deleteLater()


class Map2DCaptureTests(unittest.TestCase):
    """Map2DViewer capture_image returns None when empty and captures _view when populated."""

    def test_capture_empty_is_none_and_with_layer_renders(self) -> None:
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QGraphicsPixmapItem
        from lynceus.ui.viewers.base import BaseViewer
        from lynceus.ui.viewers.map_2d import Map2DViewer, _MapLayer

        _app()
        map_viewer = Map2DViewer()
        map_viewer.resize(640, 480)
        map_viewer.show()
        try:
            self.assertIsNone(map_viewer.capture_image(2.0))
            item = QGraphicsPixmapItem()
            map_viewer._view._scene.addItem(item)
            layer = _MapLayer(
                key="dummy",
                title="Dummy",
                kind="raster",
                kind_label="Raster",
                viewer=BaseViewer("raster", map_viewer._inspector_stack),
                pixmap_item=item,
            )
            map_viewer._layers.append(layer)
            map_viewer._has_content = True
            captured = map_viewer.capture_image(2.0)
            self.assertIsInstance(captured, QImage)
            self.assertFalse(captured.isNull())
            self.assertEqual(captured.width(), map_viewer._view.width() * 2)
            self.assertEqual(captured.height(), map_viewer._view.height() * 2)
        finally:
            map_viewer.close()
            map_viewer.deleteLater()


if __name__ == "__main__":
    unittest.main()
