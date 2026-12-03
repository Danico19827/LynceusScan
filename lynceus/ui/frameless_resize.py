# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared frameless-window edge hit-testing, cursor mapping, and resize geometry."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QWidget

RESIZE_MARGIN = 8
MIN_WINDOW_SIZE = (400, 300)

EDGE_CURSORS: dict[str, Qt.CursorShape] = {
    "left": Qt.CursorShape.SizeHorCursor,
    "right": Qt.CursorShape.SizeHorCursor,
    "top": Qt.CursorShape.SizeVerCursor,
    "bottom": Qt.CursorShape.SizeVerCursor,
    "topleft": Qt.CursorShape.SizeFDiagCursor,
    "bottomright": Qt.CursorShape.SizeFDiagCursor,
    "topright": Qt.CursorShape.SizeBDiagCursor,
    "bottomleft": Qt.CursorShape.SizeBDiagCursor,
}
_EDGE_CURSORS = EDGE_CURSORS


def edge_at_local(
    x: int,
    y: int,
    width: int,
    height: int,
    margin: int = RESIZE_MARGIN,
) -> str | None:
    """Return the resize edge/corner name for local coordinates ``(x, y)``."""
    left = x <= margin
    right = x >= width - margin
    top = y <= margin
    bottom = y >= height - margin
    if top and left:
        return "topleft"
    if top and right:
        return "topright"
    if bottom and left:
        return "bottomleft"
    if bottom and right:
        return "bottomright"
    if left:
        return "left"
    if right:
        return "right"
    if top:
        return "top"
    if bottom:
        return "bottom"
    return None


def edge_at_point(
    rect: QRect,
    pos: QPoint,
    margin: int = RESIZE_MARGIN,
    *,
    global_coords: bool = False,
) -> str | None:
    """Hit-test ``pos`` against ``rect`` edges (local or global coordinates)."""
    x = pos.x() - rect.x() if global_coords else pos.x()
    y = pos.y() - rect.y() if global_coords else pos.y()
    return edge_at_local(x, y, rect.width(), rect.height(), margin=margin)


def update_edge_cursor(widget: QWidget, edge: str | None) -> None:
    """Set the resize cursor on ``widget`` for ``edge``, or unset when None."""
    cursor = EDGE_CURSORS.get(edge or "")
    if cursor is not None:
        widget.setCursor(cursor)
    else:
        widget.unsetCursor()


def compute_resized_geometry(
    rect: QRect,
    edge: str | None,
    origin: QPoint,
    global_pos: QPoint,
    min_size: tuple[int, int] = MIN_WINDOW_SIZE,
) -> QRect | None:
    """Compute the new window geometry for an active edge drag, or None if below ``min_size``."""
    edge_name = edge or ""
    dx = global_pos.x() - origin.x()
    dy = global_pos.y() - origin.y()
    new = QRect(rect)
    if "left" in edge_name:
        new.setLeft(rect.left() + dx)
    if "right" in edge_name:
        new.setRight(rect.right() + dx)
    if "top" in edge_name:
        new.setTop(rect.top() + dy)
    if "bottom" in edge_name:
        new.setBottom(rect.bottom() + dy)
    if new.width() >= min_size[0] and new.height() >= min_size[1]:
        return new
    return None


def apply_edge_resize(
    widget: QWidget,
    rect: QRect,
    edge: str | None,
    origin: QPoint,
    global_pos: QPoint,
    min_size: tuple[int, int] = MIN_WINDOW_SIZE,
) -> None:
    """Apply resized geometry to ``widget`` when above ``min_size``."""
    new = compute_resized_geometry(
        rect, edge, origin, global_pos, min_size=min_size
    )
    if new is not None:
        widget.setGeometry(new)
