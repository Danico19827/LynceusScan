# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared pan/zoom QGraphicsView base for 2D viewers."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class PanZoomGraphicsView(QGraphicsView):
    """Base graphics view with ScrollHandDrag, deferred fit-to-view, and wheel zoom."""

    _zoom_step: float = 1.25

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._item: QGraphicsPixmapItem | None = None
        self._pending_fit = False

    def fit_to_view(self) -> None:
        if self._item is not None:
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._maybe_fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._maybe_fit()

    def _maybe_fit(self) -> None:
        """Reframe the payload once the viewport has a real size."""
        if self._pending_fit and self.isVisible():
            self._pending_fit = False
            self.fit_to_view()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if not delta:
            delta = event.pixelDelta().y()
        if delta:
            factor = self._zoom_step if delta > 0 else 1.0 / self._zoom_step
            self.scale(factor, factor)
        event.accept()
