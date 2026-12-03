# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Plain image viewer for non-georeferenced pictures (PNG/JPG/...).

Unlike the raster viewer (GeoTIFFs with CRS/transform via rasterio), this
reads through Pillow and shows pixels as-is: no georeferencing, no QML,
no NODATA semantics. Registered for ``image``; custom ports opt in with
``viewer_kind: "image"``.
"""

from pathlib import Path

from PySide6.QtGui import QImage, QPixmap

from lynceus.plugins.locale import t
from lynceus.ui.viewers._pan_zoom_view import PanZoomGraphicsView
from lynceus.ui.viewers.base import BaseViewer
from lynceus.ui.viewers.registry import register

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")

MAX_PREVIEW_PX = 4096


class ImageViewer(BaseViewer):
    """Zoomable plain-image view with fit on load."""

    def __init__(self, kind: str, parent=None):
        super().__init__(kind, parent)
        self._view = PanZoomGraphicsView(self)
        self._scene = self._view._scene
        self._layout.addWidget(self._view)
        self._view.hide()

    def set_payload(self, payload) -> None:
        path = None
        if isinstance(payload, dict):
            candidate = payload.get("file")
            path = str(candidate) if candidate else ""
        if not path or Path(path).suffix.lower() not in IMAGE_EXTENSIONS:
            self.show_placeholder(t("No image data available"))
            return

        def load(cancelled):
            from PIL import Image

            if cancelled.is_set():
                return None
            with Image.open(path) as opened:
                opened.load()
                frame = opened.convert("RGB")
                frame.thumbnail((MAX_PREVIEW_PX, MAX_PREVIEW_PX))
                return frame.tobytes(), frame.size, frame.mode

        def loaded(result) -> None:
            if result is None:
                return
            data, (width, height), mode = result
            image = QImage(data, width, height, 3 * width, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(image.copy())
            if pixmap.isNull():
                self.show_placeholder(t("Cannot read image"))
                return
            self._view._scene.clear()
            self._view._item = self._view._scene.addPixmap(pixmap)
            self._view._pending_fit = True
            self._view.show()
            self._placeholder.hide()
            self._view.fit_to_view()
            self.setWindowTitle(self._compose_title())

        def failed(exc: str) -> None:
            self.show_placeholder(
                t("Cannot read image: {exc}").format(exc=exc)
                + (f"\n{path}" if path else "")
            )

        self._view.hide()
        self.start_async_load(load, loaded, failed)


register("image", ImageViewer)
