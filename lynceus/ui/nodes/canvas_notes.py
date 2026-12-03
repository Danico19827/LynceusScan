# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Sticky note graphics item and inline editor for the node canvas."""

from __future__ import annotations

import uuid

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsObject, QMenu, QPlainTextEdit

from lynceus.plugins.locale import t
from lynceus.ui.fonts import font_scale, scaled_px
from lynceus.ui.nodes.node_item import (
    BORDER_SELECTED,
    CLOSE_COLOR,
    CLOSE_HOVER,
    CORNER_RADIUS,
    FILL,
    TITLE_COLOR,
)

DEFAULT_NOTE_WIDTH = 220.0
DEFAULT_NOTE_HEIGHT = 120.0
MIN_NOTE_WIDTH = 140.0
MIN_NOTE_HEIGHT = 72.0
NOTE_HEADER_HEIGHT = 24
RESIZE_GRIP_SIZE = 14.0

_DARK_NOTE_BG = QColor("#2a261a")
_DARK_NOTE_BORDER = QColor("#6a5b2e")
_LIGHT_NOTE_BG = QColor("#fff8d6")
_LIGHT_NOTE_BORDER = QColor("#c8b263")


def _note_palette(custom_color: str = "") -> tuple[QColor, QColor, QColor]:
    """Return (fill, border, text) colors for a sticky note."""
    dark = (
        0.299 * FILL.redF() + 0.587 * FILL.greenF() + 0.114 * FILL.blueF()
    ) < 0.5
    if custom_color:
        bg = QColor(custom_color)
        if bg.isValid():
            border = bg.lighter(135) if bg.lightnessF() < 0.5 else bg.darker(125)
            fg = QColor("#f2f2f2") if bg.lightnessF() < 0.5 else QColor("#1c2333")
            return bg, border, fg
    if dark:
        return QColor(_DARK_NOTE_BG), QColor(_DARK_NOTE_BORDER), QColor(TITLE_COLOR)
    return QColor(_LIGHT_NOTE_BG), QColor(_LIGHT_NOTE_BORDER), QColor(TITLE_COLOR)


class NoteEditor(QPlainTextEdit):
    """Inline multi-line sticky-note editor overlay."""

    committed = Signal()
    cancelled = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
            return
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            self.committed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class NoteItem(QGraphicsObject):
    """Draggable, resizable, editable sticky note placed on the canvas."""

    moved = Signal(object)
    changed = Signal(object)
    delete_requested = Signal(object)
    edit_requested = Signal(object)

    def __init__(
        self,
        text: str = "",
        *,
        title: str = "",
        width: float = DEFAULT_NOTE_WIDTH,
        height: float = DEFAULT_NOTE_HEIGHT,
        color: str = "",
        note_id: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.note_id: str = note_id or uuid.uuid4().hex[:8]
        self._title: str = (title or "").strip()
        self._text: str = text or ""
        self._color: str = (color or "").strip()
        self._width: float = max(MIN_NOTE_WIDTH, float(width))
        self._height: float = max(MIN_NOTE_HEIGHT, float(height))
        self._selected = False
        self._dragging = False
        self._resizing = False
        self._drag_offset = QPointF()
        self._resize_origin = QPointF()
        self._resize_start_size = (self._width, self._height)
        self._hover_region: str | None = None
        self.snap_provider = None

        self.setAcceptHoverEvents(True)
        self.setFlags(
            self.flags()
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable
        )
        self.setZValue(0.5)

    # ---------- properties ----------

    def text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        text = text or ""
        if text == self._text:
            return
        self._text = text
        self.update()
        self.changed.emit(self)

    def title(self) -> str:
        return self._title

    def set_title(self, title: str) -> None:
        title = (title or "").strip()
        if title == self._title:
            return
        self._title = title
        self.update()
        self.changed.emit(self)

    def color(self) -> str:
        return self._color

    def set_color(self, color: str) -> None:
        color = (color or "").strip()
        if color == self._color:
            return
        self._color = color
        self.update()
        self.changed.emit(self)

    def note_size(self) -> tuple[float, float]:
        return self._width, self._height

    def set_note_size(self, width: float, height: float) -> None:
        w = max(MIN_NOTE_WIDTH, float(width))
        h = max(MIN_NOTE_HEIGHT, float(height))
        if w == self._width and h == self._height:
            return
        self.prepareGeometryChange()
        self._width = w
        self._height = h
        self.update()

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        if self.isSelected() != self._selected:
            self.setSelected(self._selected)
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedChange:
            self._selected = bool(value)
            self.update()
        return super().itemChange(change, value)

    # ---------- serialization ----------

    def to_dict(self) -> dict:
        data: dict = {
            "id": self.note_id,
            "x": float(self.pos().x()),
            "y": float(self.pos().y()),
            "width": float(self._width),
            "height": float(self._height),
            "text": self._text,
        }
        if self._title:
            data["title"] = self._title
        if self._color:
            data["color"] = self._color
        return data

    @classmethod
    def from_dict(cls, entry: dict) -> NoteItem:
        note_id = entry.get("id")
        if not isinstance(note_id, str) or not note_id:
            note_id = None
        try:
            width = float(entry.get("width", DEFAULT_NOTE_WIDTH))
        except (TypeError, ValueError):
            width = DEFAULT_NOTE_WIDTH
        try:
            height = float(entry.get("height", DEFAULT_NOTE_HEIGHT))
        except (TypeError, ValueError):
            height = DEFAULT_NOTE_HEIGHT
        item = cls(
            text=str(entry.get("text", "") or ""),
            title=str(entry.get("title", "") or ""),
            width=width,
            height=height,
            color=str(entry.get("color", "") or ""),
            note_id=note_id,
        )
        try:
            item.setPos(float(entry.get("x", 0.0)), float(entry.get("y", 0.0)))
        except (TypeError, ValueError):
            pass
        return item

    # ---------- geometry & painting ----------

    @staticmethod
    def _header_height() -> float:
        return float(scaled_px(NOTE_HEADER_HEIGHT))

    def _close_rect(self) -> QRectF:
        size = float(scaled_px(16))
        y = max(2.0, (self._header_height() - size) / 2.0)
        return QRectF(self._width - size - 6.0, y, size, size)

    def _resize_rect(self) -> QRectF:
        return QRectF(
            self._width - RESIZE_GRIP_SIZE,
            self._height - RESIZE_GRIP_SIZE,
            RESIZE_GRIP_SIZE,
            RESIZE_GRIP_SIZE,
        )

    def body_rect(self) -> QRectF:
        hdr = self._header_height()
        return QRectF(8.0, hdr + 6.0, max(20.0, self._width - 16.0), max(20.0, self._height - hdr - 14.0))

    def boundingRect(self) -> QRectF:
        return QRectF(0.0, 0.0, self._width, self._height).adjusted(-4.0, -4.0, 4.0, 4.0)

    @staticmethod
    def _font(size: float, bold: bool = False) -> QFont:
        font = QFont()
        font.setBold(bold)
        font.setPointSizeF(max(1.0, size * font_scale()))
        return font

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg, border, fg = _note_palette(self._color)
        hdr_h = self._header_height()
        frame = QRectF(0.0, 0.0, self._width, self._height)

        painter.setBrush(bg)
        pen_color = BORDER_SELECTED if self._selected else border
        painter.setPen(QPen(pen_color, 1.8 if self._selected else 1.2))
        painter.drawRoundedRect(frame, CORNER_RADIUS, CORNER_RADIUS)

        # Header band
        band = bg.darker(110) if bg.lightnessF() > 0.5 else bg.lighter(118)
        painter.setBrush(band)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(
            QRectF(1.5, 1.5, self._width - 3.0, hdr_h - 1.5),
            CORNER_RADIUS - 1.5,
            CORNER_RADIUS - 1.5,
        )

        # Header title
        title_font = self._font(8.5, bold=True)
        painter.setFont(title_font)
        painter.setPen(fg)
        title_text = self._title or t("Note")
        fm = QFontMetrics(title_font)
        close_rect = self._close_rect()
        max_w = max(20, int(close_rect.left() - 12.0))
        elided = fm.elidedText(title_text, Qt.TextElideMode.ElideRight, max_w)
        baseline = (hdr_h + fm.ascent() - fm.descent()) / 2.0
        painter.drawText(QPointF(8.0, baseline), elided)

        # Close button
        painter.setFont(self._font(9.0))
        painter.setPen(CLOSE_HOVER if self._hover_region == "close" else CLOSE_COLOR)
        painter.drawText(close_rect, Qt.AlignmentFlag.AlignCenter, "\u2715")

        # Body text or placeholder
        body_font = self._font(9.0)
        painter.setFont(body_font)
        if self._text:
            painter.setPen(fg)
            display = self._text
        else:
            dim = QColor(fg)
            dim.setAlpha(135)
            painter.setPen(dim)
            display = t("Double-click to edit note...")
        painter.drawText(
            self.body_rect(),
            Qt.AlignmentFlag.AlignLeft
            | Qt.AlignmentFlag.AlignTop
            | Qt.TextFlag.TextWordWrap,
            display,
        )

        # Subtle resize grip lines in bottom-right corner
        grip_pen = QPen(border, 1.1)
        painter.setPen(grip_pen)
        r, b = self._width - 4.0, self._height - 4.0
        painter.drawLine(QPointF(r - 7.0, b), QPointF(r, b - 7.0))
        painter.drawLine(QPointF(r - 3.5, b), QPointF(r, b - 3.5))

    # ---------- interaction ----------

    def _hit_region(self, pos: QPointF) -> str:
        if self._close_rect().contains(pos):
            return "close"
        if self._resize_rect().contains(pos):
            return "resize"
        if pos.y() <= self._header_height():
            return "header"
        return "body"

    def hoverMoveEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        self._hover_region = region
        if region == "resize":
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        else:
            self.unsetCursor()
        self.update()
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hover_region = None
        self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        if event.button() == Qt.MouseButton.LeftButton:
            if region == "close":
                self.delete_requested.emit(self)
                event.accept()
                return
            if region == "resize":
                self._resizing = True
                self._resize_origin = event.scenePos()
                self._resize_start_size = (self._width, self._height)
                event.accept()
                return
            self._dragging = True
            self._drag_offset = event.scenePos() - self.pos()
            if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                scene = self.scene()
                if scene is not None and not self.isSelected():
                    scene.clearSelection()
                self.set_selected(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._resizing:
            delta = event.scenePos() - self._resize_origin
            self.set_note_size(
                self._resize_start_size[0] + delta.x(),
                self._resize_start_size[1] + delta.y(),
            )
            event.accept()
            return
        if self._dragging:
            new_pos = event.scenePos() - self._drag_offset
            if callable(self.snap_provider):
                new_pos = self.snap_provider(new_pos)
            self.setPos(new_pos)
            self.moved.emit(self)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._resizing:
            self._resizing = False
            self.changed.emit(self)
            event.accept()
            return
        if self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.edit_requested.emit(self)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu()
        edit_act = menu.addAction(t("Edit Note..."))
        edit_act.triggered.connect(lambda: self.edit_requested.emit(self))
        menu.addSeparator()
        del_act = menu.addAction(t("Delete Note"))
        del_act.triggered.connect(lambda: self.delete_requested.emit(self))
        menu.exec(event.screenPos())
        event.accept()
