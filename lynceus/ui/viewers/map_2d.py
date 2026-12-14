# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Unified 2D layered map viewer for georeferenced rasters and vectors.

Hosts loaded raster and vector layers in a single georeferenced
``QGraphicsScene`` (map X -> scene X, map Y -> -scene Y so North is up)
with optional QGIS-style XYZ basemaps (Satellite, OpenStreetMap Streets,
Topographic, Dark, Light) reprojected on the fly into the project CRS.
"""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QObject,
    QPointF,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut, QTransform
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lynceus.plugins.locale import t
from lynceus.processing.products import OutputProduct, viewer_kind_label
from lynceus.ui.branding import THEME_COLORS
from lynceus.ui.icons import _disconnect_quiet, bind_themed_icon, bind_themed_pixmap
from lynceus.ui.outputs_model import product_for_path
from lynceus.ui.theming import theme_changed
from lynceus.ui.viewers.base import SNAPSHOT_SCALE, BaseViewer
from lynceus.ui.viewers.basemap import (
    BASEMAP_PRESETS,
    basemap_supports_date,
    get_basemap_preset,
    normalize_valid_crs,
    read_layer_crs,
    render_basemap,
    resolve_basemap_template,
)
from lynceus.ui.viewers.raster_2d import Raster2DViewer
from lynceus.ui.viewers.vector_2d import Vector2DViewer

ZOOM_STEP = 1.18
MIN_ZOOM = 1e-6
MAX_ZOOM = 1e6
_BASEMAP_DEBOUNCE_MS = 280

# Consistent 1.75px stroke SVG icon paths (viewBox 0 0 16 16)
_SVG_PLUS = '<path d="M8 3v10M3 8h10"/>'
_SVG_FIT = '<path d="M2.5 5.5V3a.5.5 0 0 1 .5-.5h2.5M10.5 2.5H13a.5.5 0 0 1 .5.5v2.5M13.5 10.5V13a.5.5 0 0 1-.5.5h-2.5M5.5 13.5H3a.5.5 0 0 1-.5-.5v-2.5"/>'
_SVG_GLOBE = '<circle cx="8" cy="8" r="5.5"/><path d="M2.5 8h11M8 2.5c1.8 1.6 1.8 9.4 0 11M8 2.5c-1.8 1.6-1.8 9.4 0 11"/>'
_SVG_EYE = '<path d="M1.5 8s2.4-4 6.5-4 6.5 4 6.5 4-2.4 4-6.5 4-6.5-4-6.5-4Z"/><circle cx="8" cy="8" r="1.8"/>'
_SVG_EYE_OFF = '<path d="M2 2l12 12M6.2 4.3A6.6 6.6 0 0 1 8 4c4.1 0 6.5 4 6.5 4a11 11 0 0 1-2.1 2.6M4.2 5.7A11 11 0 0 0 1.5 8s2.4 4 6.5 4c.9 0 1.7-.2 2.4-.5"/>'
_SVG_UP = '<path d="M3.5 10 8 5.5 12.5 10"/>'
_SVG_DOWN = '<path d="M3.5 6 8 10.5 12.5 6"/>'
_SVG_CLOSE = '<path d="M4 4 12 12M12 4 4 12"/>'
_SVG_RASTER = '<rect x="2.5" y="2.5" width="11" height="11" rx="1.5"/><path d="M2.5 8h11M8 2.5v11"/>'
_SVG_VECTOR = '<polygon points="8,2.5 13.5,6 11.5,13 4.5,13 2.5,6"/>'


def _rgba(hex_color: str, alpha: float) -> str:
    c = QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha:.3f})"


def _norm_key(path: str) -> str:
    try:
        return str(Path(path).resolve()).lower()
    except OSError:
        return str(path).lower()


def _raster_transform(origin, scale, full_tr) -> QTransform:
    """Map raster image pixel (ix, iy) -> scene (map_x, -map_y)."""
    ox, oy = float(origin[0]), float(origin[1])
    sx, sy = float(scale[0]), float(scale[1])
    t_img = QTransform(sx, 0.0, 0.0, sy, ox, oy)
    if full_tr is not None:
        t_map = QTransform(
            float(full_tr.a),
            -float(full_tr.d),
            float(full_tr.b),
            -float(full_tr.e),
            float(full_tr.c),
            -float(full_tr.f),
        )
        return t_img * t_map
    return t_img


def _vector_transform(image: QImage, bounds: tuple[float, float, float, float]) -> QTransform:
    """Map vector QImage (0..w, 0..h) -> scene (minx..-maxy .. maxx..-miny)."""
    minx, miny, maxx, maxy = (float(v) for v in bounds)
    w_geo = max(maxx - minx, 1e-9)
    h_geo = max(maxy - miny, 1e-9)
    sx = w_geo / max(1, image.width())
    sy = h_geo / max(1, image.height())
    return QTransform(sx, 0.0, 0.0, sy, minx, -maxy)


class _BasemapSignals(QObject):
    ready = Signal(int, object, object, str)  # generation, RGBA ndarray, bounds, attribution
    failed = Signal(int, str)


class _BasemapTask(QRunnable):
    def __init__(
        self,
        generation,
        preset_id,
        crs_str,
        bounds,
        target_px,
        cancelled,
        signals,
        date_str: str = "",
    ):
        super().__init__()
        self.generation = generation
        self.preset_id = preset_id
        self.crs_str = crs_str
        self.bounds = bounds
        self.target_px = target_px
        self.cancelled = cancelled
        self.signals = signals
        self.date_str = str(date_str or "").strip()

    def run(self) -> None:
        if self.cancelled.is_set():
            return
        try:
            _url, attr = resolve_basemap_template(self.preset_id, self.date_str)
            res = render_basemap(
                self.preset_id,
                self.crs_str,
                self.bounds,
                target_px=self.target_px,
                cancelled=self.cancelled,
                date_str=self.date_str,
            )
        except Exception as exc:
            if not self.cancelled.is_set():
                try:
                    self.signals.failed.emit(self.generation, str(exc))
                except RuntimeError:
                    pass
            return
        if self.cancelled.is_set():
            return
        try:
            if res is None:
                self.signals.failed.emit(self.generation, t("Basemap unavailable"))
            else:
                rgba, bounds = res
                self.signals.ready.emit(self.generation, rgba, bounds, attr)
        except RuntimeError:
            pass


from lynceus.ui.viewers._pan_zoom_view import PanZoomGraphicsView


class _MapGraphicsView(PanZoomGraphicsView):
    """Smooth pan/zoom georeferenced viewport with live coordinate readout."""

    cursor_moved = Signal(float, float)
    cursor_left = Signal()
    view_changed = Signal()
    profile_requested = Signal(float, float, float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMouseTracking(True)
        self._bg_modes = ("theme", "dark", "light")
        self._bg_index = 0
        self._profile_mode = False
        self._profile_start: QPointF | None = None
        self._profile_press_pos: QPointF | None = None
        self._profile_coords: tuple[float, float, float, float] | None = None
        self._profile_line: QGraphicsLineItem | None = None
        self._apply_bg()

    def set_profile_mode(self, enabled: bool) -> None:
        """Trade panning for cross-section line drawing over the active raster."""
        self._profile_mode = bool(enabled)
        self._profile_start = None
        self._profile_press_pos = None
        self.setDragMode(
            QGraphicsView.DragMode.NoDrag
            if enabled
            else QGraphicsView.DragMode.ScrollHandDrag
        )
        self.viewport().setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def clear_profile(self) -> None:
        """Remove any drawn cross-section line."""
        self._profile_coords = None
        self._profile_start = None
        self._profile_press_pos = None
        self._redraw_profile_line()

    def _redraw_profile_line(self) -> None:
        if self._profile_line is not None:
            self._scene.removeItem(self._profile_line)
            self._profile_line = None
        if self._profile_coords is None:
            return
        x0, y0, x1, y1 = self._profile_coords
        pen = QPen(QColor(THEME_COLORS["accent"]), 2.0)
        pen.setCosmetic(True)
        self._profile_line = self._scene.addLine(x0, y0, x1, y1, pen)
        self._profile_line.setZValue(1000.0)

    def cycle_background(self) -> str:
        self._bg_index = (self._bg_index + 1) % len(self._bg_modes)
        self._apply_bg()
        return self._bg_modes[self._bg_index]

    def _apply_bg(self) -> None:
        mode = self._bg_modes[self._bg_index]
        if mode == "dark":
            color = QColor("#0f141f")
        elif mode == "light":
            color = QColor("#f5f3ed")
        else:
            color = QColor(THEME_COLORS["canvas_bg"])
        self._scene.setBackgroundBrush(color)

    def fit_bounds(self, rect: QRectF) -> None:
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return
        pad_x = rect.width() * 0.05
        pad_y = rect.height() * 0.05
        padded = rect.adjusted(-pad_x, -pad_y, pad_x, pad_y)
        self.setSceneRect(
            padded.adjusted(-rect.width() * 4, -rect.height() * 4, rect.width() * 4, rect.height() * 4)
        )
        self.fitInView(padded, Qt.AspectRatioMode.KeepAspectRatio)
        self.view_changed.emit()

    def visible_map_bounds(self) -> tuple[float, float, float, float] | None:
        if self.viewport().width() <= 1 or self.viewport().height() <= 1:
            return None
        poly = self.mapToScene(self.viewport().rect())
        r = poly.boundingRect()
        if r.isNull() or r.width() <= 0 or r.height() <= 0:
            return None
        # Scene Y = -map Y
        return (r.left(), -r.bottom(), r.right(), -r.top())

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if not delta:
            return
        factor = ZOOM_STEP if delta > 0 else 1.0 / ZOOM_STEP
        cur = self.transform().m11()
        if MIN_ZOOM <= cur * factor <= MAX_ZOOM:
            self.scale(factor, factor)
            self.view_changed.emit()

    def mousePressEvent(self, event) -> None:
        if self._profile_mode and event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            self._profile_start = point
            self._profile_press_pos = event.position()
            self._profile_coords = (point.x(), point.y(), point.x(), point.y())
            self._redraw_profile_line()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._profile_start is not None and event.button() == Qt.MouseButton.LeftButton:
            start = self._profile_start
            press_pos = self._profile_press_pos
            self._profile_start = None
            self._profile_press_pos = None
            end = self.mapToScene(event.position().toPoint())
            self._profile_coords = (start.x(), start.y(), end.x(), end.y())
            self._redraw_profile_line()
            event.accept()
            if (
                press_pos is not None
                and (event.position() - press_pos).manhattanLength() > 3.0
            ):
                self.profile_requested.emit(start.x(), start.y(), end.x(), end.y())
            return
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.view_changed.emit()

    def mouseMoveEvent(self, event) -> None:
        if self._profile_start is not None:
            start = self._profile_start
            end = self.mapToScene(event.position().toPoint())
            self._profile_coords = (start.x(), start.y(), end.x(), end.y())
            self._redraw_profile_line()
            self.cursor_moved.emit(end.x(), -end.y())
            event.accept()
            return
        super().mouseMoveEvent(event)
        pt: QPointF = self.mapToScene(event.pos())
        self.cursor_moved.emit(pt.x(), -pt.y())

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self.cursor_left.emit()


@dataclass
class _MapLayer:
    key: str
    title: str
    kind: str  # "raster" | "vector"
    kind_label: str
    viewer: BaseViewer
    pixmap_item: QGraphicsPixmapItem
    crs: str | None = None
    visible: bool = True
    opacity: float = 1.0
    bounds: QRectF | None = None
    path: str = ""
    crs_checked: bool = False


class _LayerCard(QFrame):
    """Refined, compact layer card for the 2D stack sidebar."""

    selected = Signal(str)
    toggled = Signal(str, bool)
    move_up = Signal(str)
    move_down = Signal(str)
    removed = Signal(str)

    def __init__(self, key: str, title: str, kind: str, kind_label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._key = key
        self._visible = True
        self._active = False
        self.setObjectName("mapLayerCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        row = QHBoxLayout(self)
        row.setContentsMargins(6, 7, 6, 7)
        row.setSpacing(6)

        self._vis_btn = QToolButton(self)
        self._vis_btn.setObjectName("mapLayerVisBtn")
        self._vis_btn.setCheckable(True)
        self._vis_btn.setChecked(True)
        self._vis_btn.setAutoRaise(True)
        self._vis_btn.setFixedSize(24, 24)
        self._vis_btn.setIconSize(QSize(14, 14))
        self._vis_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._vis_btn.setToolTip(t("Show or hide layer"))
        self._refresh_eye_icon = bind_themed_icon(
            self._vis_btn,
            lambda: _SVG_EYE if self._visible else _SVG_EYE_OFF,
            lambda: "accent" if self._visible else "muted",
            14,
        )
        self._vis_btn.toggled.connect(self._on_vis_toggled)
        row.addWidget(self._vis_btn)

        self._type_lbl = QLabel(self)
        self._type_lbl.setFixedSize(16, 16)
        type_svg = _SVG_VECTOR if kind == "vector" else _SVG_RASTER
        bind_themed_pixmap(self._type_lbl, type_svg, "muted", 13)
        row.addWidget(self._type_lbl)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self._title_lbl = QLabel(title, self)
        self._title_lbl.setMinimumWidth(0)
        self._title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._title_lbl.setToolTip(title)
        self._kind_lbl = QLabel(kind_label, self)
        self._kind_lbl.setObjectName("panelHint")
        self._kind_lbl.setStyleSheet("font-size: 10px; background: transparent;")
        text_col.addWidget(self._title_lbl)
        text_col.addWidget(self._kind_lbl)
        row.addLayout(text_col, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(2)

        btn_up = QToolButton(self)
        btn_up.setObjectName("mapLayerActionBtn")
        bind_themed_icon(btn_up, _SVG_UP, "muted", 13)
        btn_up.setAutoRaise(True)
        btn_up.setFixedSize(22, 22)
        btn_up.setIconSize(QSize(13, 13))
        btn_up.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_up.setToolTip(t("Move layer up"))
        btn_up.clicked.connect(lambda: self.move_up.emit(self._key))
        actions.addWidget(btn_up)

        btn_dn = QToolButton(self)
        btn_dn.setObjectName("mapLayerActionBtn")
        bind_themed_icon(btn_dn, _SVG_DOWN, "muted", 13)
        btn_dn.setAutoRaise(True)
        btn_dn.setFixedSize(22, 22)
        btn_dn.setIconSize(QSize(13, 13))
        btn_dn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_dn.setToolTip(t("Move layer down"))
        btn_dn.clicked.connect(lambda: self.move_down.emit(self._key))
        actions.addWidget(btn_dn)

        btn_rm = QToolButton(self)
        btn_rm.setObjectName("mapLayerRemoveBtn")
        bind_themed_icon(btn_rm, _SVG_CLOSE, "muted", 12)
        btn_rm.setAutoRaise(True)
        btn_rm.setFixedSize(22, 22)
        btn_rm.setIconSize(QSize(12, 12))
        btn_rm.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rm.setToolTip(t("Remove layer"))
        btn_rm.clicked.connect(lambda: self.removed.emit(self._key))
        actions.addWidget(btn_rm)

        row.addLayout(actions)

        self._sync_eye_icon()
        self.set_active(False)

        card_ref = weakref.ref(self)

        def _on_card_theme(_tid: str = "") -> None:
            card = card_ref()
            if card is None:
                _disconnect_quiet(theme_changed, _on_card_theme)
                return
            try:
                card.set_active(card._active)
            except RuntimeError:
                _disconnect_quiet(theme_changed, _on_card_theme)

        theme_changed.connect(_on_card_theme)
        self.destroyed.connect(
            lambda _obj=None: _disconnect_quiet(theme_changed, _on_card_theme)
        )

    def _on_vis_toggled(self, checked: bool) -> None:
        self._visible = checked
        self._sync_eye_icon()
        self.toggled.emit(self._key, checked)

    def _sync_eye_icon(self) -> None:
        self._refresh_eye_icon()
        self._title_lbl.setEnabled(self._visible)

    def set_visible_state(self, visible: bool) -> None:
        self._visible = bool(visible)
        self._vis_btn.blockSignals(True)
        self._vis_btn.setChecked(self._visible)
        self._vis_btn.blockSignals(False)
        self._sync_eye_icon()

    def matches_filter(self, needle: str) -> bool:
        if not needle:
            return True
        return needle in self._title_lbl.text().lower() or needle in self._kind_lbl.text().lower()

    def set_active(self, active: bool) -> None:
        self._active = active
        accent = THEME_COLORS["accent"]
        border = THEME_COLORS["border"]
        if active:
            self.setStyleSheet(
                f"QFrame#mapLayerCard {{"
                f"  background-color: {_rgba(accent, 0.14)};"
                f"  border: 1px solid {_rgba(accent, 0.55)};"
                f"  border-radius: 8px;"
                f"}}"
            )
            self._title_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        else:
            self.setStyleSheet(
                f"QFrame#mapLayerCard {{"
                f"  background-color: transparent;"
                f"  border: 1px solid {_rgba(border, 0.45)};"
                f"  border-radius: 8px;"
                f"}}"
                f"QFrame#mapLayerCard:hover {{"
                f"  background-color: {_rgba(accent, 0.06)};"
                f"  border: 1px solid {_rgba(border, 0.85)};"
                f"}}"
            )
            self._title_lbl.setStyleSheet("font-weight: 400; background: transparent;")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self._key)
        super().mousePressEvent(event)


class Map2DViewer(BaseViewer):
    """Unified 2D layered map viewer stacking georeferenced rasters, vectors, and XYZ basemaps."""

    def help_text(self) -> str | None:
        return (
            "<b>Layers</b><br>Click the eye icon to toggle visibility · ↑ / ↓ to reorder · "
            "Click a layer to inspect its controls and opacity"
            "<br><b>Basemap</b><br>Choose Satellite, Streets (OSM), Topographic, Dark, or Light "
            "tiles aligned automatically to your layers' CRS"
            "<br><b>Navigate</b><br>Wheel: zoom · Drag: pan · Fit All: frame visible layers"
        )

    def __init__(
        self,
        kind: str = "map_2d",
        parent: QWidget | None = None,
        available_products_fn=None,
    ):
        super().__init__(kind, parent)
        self._placeholder.hide()
        self._layers: list[_MapLayer] = []  # ordered top-to-bottom in UI
        self._cards: dict[str, _LayerCard] = {}
        self._selected_key: str | None = None
        self._fitted_once = False
        self._available_products_fn = available_products_fn

        # Basemap state
        self._basemap_id = "none"
        self._basemap_date = ""
        self._basemap_item = QGraphicsPixmapItem()
        self._basemap_item.setZValue(-1000.0)
        self._basemap_gen = 0
        self._basemap_cancel: threading.Event | None = None
        self._basemap_signals = _BasemapSignals(self)
        self._basemap_signals.ready.connect(
            self._on_basemap_ready, Qt.ConnectionType.QueuedConnection
        )
        self._basemap_signals.failed.connect(
            self._on_basemap_failed, Qt.ConnectionType.QueuedConnection
        )
        self._basemap_timer = QTimer(self)
        self._basemap_timer.setSingleShot(True)
        self._basemap_timer.setInterval(_BASEMAP_DEBOUNCE_MS)
        self._basemap_timer.timeout.connect(self._refresh_basemap)

        self.setWindowTitle(t("2D Layered Viewer"))

        # Top toolbar
        top_bar = QWidget(self)
        top_bar.setObjectName("pointCloudControls")
        top_bar.setMinimumHeight(38)
        top_bar.setMaximumHeight(40)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 4, 10, 4)
        top_layout.setSpacing(8)

        self._layers_toggle_btn = QToolButton(top_bar)
        self._layers_toggle_btn.setText(t("Layers"))
        self._layers_toggle_btn.setCheckable(True)
        self._layers_toggle_btn.setChecked(True)
        self._layers_toggle_btn.setFixedHeight(26)
        self._layers_toggle_btn.setToolTip(t("Show or hide the layers panel"))
        top_layout.addWidget(self._layers_toggle_btn)

        self._swipe_btn = QToolButton(top_bar)
        self._swipe_btn.setText(t("Swipe"))
        self._swipe_btn.setCheckable(True)
        self._swipe_btn.setFixedHeight(26)
        self._swipe_btn.setToolTip(t("Compare the top visible layer against the layer underneath"))
        self._swipe_btn.toggled.connect(self._on_swipe_toggled)
        top_layout.addWidget(self._swipe_btn)

        self._swipe_slider = QSlider(Qt.Orientation.Horizontal, top_bar)
        self._swipe_slider.setRange(0, 100)
        self._swipe_slider.setValue(50)
        self._swipe_slider.setFixedWidth(96)
        self._swipe_slider.setVisible(False)
        self._swipe_slider.valueChanged.connect(lambda _v: self._update_swipe_clip())
        top_layout.addWidget(self._swipe_slider)

        self._fit_all_btn = QPushButton(t("Fit All"), top_bar)
        bind_themed_icon(self._fit_all_btn, _SVG_FIT, "text", 13)
        self._fit_all_btn.setObjectName("viewerSnapshotButton")
        self._fit_all_btn.setFixedHeight(26)
        self._fit_all_btn.clicked.connect(self.fit_all)
        top_layout.addWidget(self._fit_all_btn)

        self._basemap_btn = QToolButton(top_bar)
        bind_themed_icon(self._basemap_btn, _SVG_GLOBE, "text", 14)
        self._basemap_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._basemap_btn.setFixedHeight(26)
        self._basemap_btn.setText(f"{t('Basemap')}: {t('None (Solid)')}")
        self._basemap_btn.setToolTip(t("Select georeferenced XYZ basemap (Satellite, Streets, Topo...)"))
        self._basemap_btn.clicked.connect(self._open_basemap_menu)
        top_layout.addWidget(self._basemap_btn)

        self._basemap_date_edit = QLineEdit(top_bar)
        self._basemap_date_edit.setPlaceholderText(t("YYYY-MM-DD (Latest)"))
        self._basemap_date_edit.setFixedWidth(145)
        self._basemap_date_edit.setFixedHeight(26)
        self._basemap_date_edit.setClearButtonEnabled(True)
        self._basemap_date_edit.setToolTip(
            t(
                "Historical satellite date (YYYY-MM-DD or YYYY). "
                "Blank = latest. Uses Esri Wayback / EOX Sentinel-2 annual."
            )
        )
        self._basemap_date_edit.editingFinished.connect(self._on_basemap_date_changed)
        self._basemap_date_edit.returnPressed.connect(self._on_basemap_date_changed)
        self._basemap_date_edit.textChanged.connect(
            lambda txt: self._on_basemap_date_changed()
            if not txt.strip() and self._basemap_date
            else None
        )
        self._basemap_date_edit.setVisible(False)
        top_layout.addWidget(self._basemap_date_edit)

        self._basemap_status = QLabel("", top_bar)
        self._basemap_status.setObjectName("panelHint")
        self._basemap_status.setStyleSheet("font-size: 11px;")
        top_layout.addWidget(self._basemap_status)

        top_layout.addStretch(1)

        self._coords_lbl = QLabel("", top_bar)
        self._coords_lbl.setObjectName("viewerInfo")
        coord_font = QFont("Consolas")
        coord_font.setStyleHint(QFont.StyleHint.Monospace)
        coord_font.setPointSize(9)
        self._coords_lbl.setFont(coord_font)
        top_layout.addWidget(self._coords_lbl)

        self.install_snapshot_button(top_layout)
        self.install_help_button(top_layout)
        self._layout.addWidget(top_bar)

        # Main splitter: Layer sidebar (left) | Map + Contextual Inspector (right)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(4)

        self._sidebar = QWidget(splitter)
        sidebar = self._sidebar
        sidebar.setMinimumWidth(236)
        sidebar.setMaximumWidth(360)
        self._layers_toggle_btn.toggled.connect(sidebar.setVisible)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(10, 10, 8, 10)
        sb_layout.setSpacing(8)

        sb_header = QHBoxLayout()
        sb_header.setSpacing(6)
        sb_title = QLabel(t("Layers"), sidebar)
        sb_title.setStyleSheet("font-weight: 600; font-size: 12px;")
        sb_header.addWidget(sb_title)
        self._count_lbl = QLabel("0", sidebar)
        self._count_lbl.setObjectName("panelHint")
        sb_header.addWidget(self._count_lbl)
        sb_header.addStretch(1)

        self._add_layer_btn = QToolButton(sidebar)
        bind_themed_icon(self._add_layer_btn, _SVG_PLUS, "accent", 13)
        self._add_layer_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._add_layer_btn.setText(t("Add"))
        self._add_layer_btn.setFixedHeight(24)
        self._add_layer_btn.setToolTip(t("Add layer..."))
        self._add_layer_btn.clicked.connect(self._open_add_layer_menu)
        sb_header.addWidget(self._add_layer_btn)
        sb_layout.addLayout(sb_header)

        sb_quick = QHBoxLayout()
        sb_quick.setContentsMargins(0, 0, 0, 0)
        sb_quick.setSpacing(4)

        self._show_all_btn = QToolButton(sidebar)
        bind_themed_icon(self._show_all_btn, _SVG_EYE, "text", 12)
        self._show_all_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._show_all_btn.setText(t("Show all"))
        self._show_all_btn.setToolTip(t("Show all layers"))
        self._show_all_btn.setFixedHeight(22)
        self._show_all_btn.clicked.connect(lambda: self.set_all_layers_visible(True))
        sb_quick.addWidget(self._show_all_btn)

        self._hide_all_btn = QToolButton(sidebar)
        bind_themed_icon(self._hide_all_btn, _SVG_EYE_OFF, "muted", 12)
        self._hide_all_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._hide_all_btn.setText(t("Hide all"))
        self._hide_all_btn.setToolTip(t("Hide all layers"))
        self._hide_all_btn.setFixedHeight(22)
        self._hide_all_btn.clicked.connect(lambda: self.set_all_layers_visible(False))
        sb_quick.addWidget(self._hide_all_btn)

        self._solo_btn = QToolButton(sidebar)
        self._solo_btn.setText(t("Solo"))
        self._solo_btn.setToolTip(t("Show only the selected layer"))
        self._solo_btn.setFixedHeight(22)
        self._solo_btn.clicked.connect(self.solo_selected_layer)
        sb_quick.addWidget(self._solo_btn)

        sb_quick.addStretch(1)

        self._clear_layers_btn = QToolButton(sidebar)
        bind_themed_icon(self._clear_layers_btn, _SVG_CLOSE, "muted", 11)
        self._clear_layers_btn.setAutoRaise(True)
        self._clear_layers_btn.setFixedSize(22, 22)
        self._clear_layers_btn.setToolTip(t("Remove all layers"))
        self._clear_layers_btn.clicked.connect(self.clear_layers)
        sb_quick.addWidget(self._clear_layers_btn)
        sb_layout.addLayout(sb_quick)

        self._layer_filter = QLineEdit(sidebar)
        self._layer_filter.setPlaceholderText(t("Filter layers..."))
        self._layer_filter.setClearButtonEnabled(True)
        self._layer_filter.setFixedHeight(24)
        self._layer_filter.textChanged.connect(self._apply_layer_filter)
        sb_layout.addWidget(self._layer_filter)

        self._stack_scroll = QScrollArea(sidebar)
        self._stack_scroll.setWidgetResizable(True)
        self._stack_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._stack_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._stack_host = QWidget()
        self._stack_host.setMinimumWidth(0)
        self._stack_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._stack_layout = QVBoxLayout(self._stack_host)
        self._stack_layout.setContentsMargins(0, 0, 2, 0)
        self._stack_layout.setSpacing(6)
        self._stack_layout.addStretch(1)
        self._stack_scroll.setWidget(self._stack_host)
        sb_layout.addWidget(self._stack_scroll, 1)

        # Right area: Map canvas + Contextual Inspector
        right = QWidget(splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self._view = _MapGraphicsView(right)
        self._view._scene.addItem(self._basemap_item)
        self._view.cursor_moved.connect(self._on_cursor_moved)
        self._view.cursor_left.connect(lambda: self._coords_lbl.setText(""))
        self._view.view_changed.connect(self._schedule_basemap_refresh)
        self._view.profile_requested.connect(self._on_profile_drawn)
        right_layout.addWidget(self._view, 1)

        self._context_frame = QFrame(right)
        self._context_frame.setObjectName("mapContextualBar")
        ctx_layout = QVBoxLayout(self._context_frame)
        ctx_layout.setContentsMargins(10, 6, 10, 6)
        ctx_layout.setSpacing(4)

        # Active layer header + inline opacity slider
        ctx_header = QHBoxLayout()
        ctx_header.setSpacing(8)
        self._active_layer_lbl = QLabel(t("No layer selected"), self._context_frame)
        self._active_layer_lbl.setStyleSheet("font-weight: 600; font-size: 11px;")
        ctx_header.addWidget(self._active_layer_lbl)
        self._active_kind_pill = QLabel("", self._context_frame)
        self._active_kind_pill.hide()
        ctx_header.addWidget(self._active_kind_pill)
        ctx_header.addStretch(1)

        op_lbl = QLabel(t("Opacity"), self._context_frame)
        op_lbl.setObjectName("panelHint")
        op_lbl.setStyleSheet("font-size: 11px;")
        ctx_header.addWidget(op_lbl)
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal, self._context_frame)
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setValue(100)
        self._opacity_slider.setFixedWidth(120)
        self._opacity_slider.setEnabled(False)
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        ctx_header.addWidget(self._opacity_slider)
        self._opacity_val = QLabel("100%", self._context_frame)
        self._opacity_val.setStyleSheet("font-size: 11px; min-width: 34px;")
        ctx_header.addWidget(self._opacity_val)

        self._fit_layer_btn = QToolButton(self._context_frame)
        bind_themed_icon(self._fit_layer_btn, _SVG_FIT, "muted", 12)
        self._fit_layer_btn.setAutoRaise(True)
        self._fit_layer_btn.setFixedSize(22, 22)
        self._fit_layer_btn.setToolTip(t("Zoom to selected layer"))
        self._fit_layer_btn.setEnabled(False)
        self._fit_layer_btn.clicked.connect(lambda: self.fit_layer(self._selected_key))
        ctx_header.addWidget(self._fit_layer_btn)

        self._ctx_toggle_btn = QToolButton(self._context_frame)
        self._ctx_toggle_btn.setCheckable(True)
        self._ctx_toggle_btn.setChecked(True)
        self._ctx_toggle_btn.setFixedSize(22, 22)
        self._ctx_toggle_btn.setAutoRaise(True)
        self._ctx_toggle_btn.setToolTip(t("Show or hide layer controls"))
        self._refresh_ctx_toggle_icon = bind_themed_icon(
            self._ctx_toggle_btn,
            lambda: _SVG_DOWN if self._ctx_toggle_btn.isChecked() else _SVG_UP,
            "muted",
            12,
        )
        ctx_header.addWidget(self._ctx_toggle_btn)
        ctx_layout.addLayout(ctx_header)

        self._inspector_stack = QStackedWidget(self._context_frame)
        self._ctx_toggle_btn.toggled.connect(self._on_ctx_toggled)
        self._empty_ctx = QLabel(t("Select a layer to inspect its controls"), self._inspector_stack)
        self._empty_ctx.setObjectName("panelHint")
        self._empty_ctx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._inspector_stack.addWidget(self._empty_ctx)
        ctx_layout.addWidget(self._inspector_stack)
        right_layout.addWidget(self._context_frame)

        splitter.addWidget(sidebar)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([268, 792])
        self._layout.addWidget(splitter, 1)
        self.resize(1060, 700)
        self.setAcceptDrops(True)
        self._swipe_orig_pixmaps: dict[str, QPixmap] = {}
        self._install_shortcuts()

        self._refresh_theme_styles()
        viewer_ref = weakref.ref(self)

        def _on_viewer_theme(_tid: str = "") -> None:
            v = viewer_ref()
            if v is None:
                _disconnect_quiet(theme_changed, _on_viewer_theme)
                return
            try:
                v._refresh_theme_styles()
            except RuntimeError:
                _disconnect_quiet(theme_changed, _on_viewer_theme)

        theme_changed.connect(_on_viewer_theme)
        self.destroyed.connect(
            lambda _obj=None: _disconnect_quiet(theme_changed, _on_viewer_theme)
        )

    def _refresh_theme_styles(self) -> None:
        self._count_lbl.setStyleSheet(
            f"font-size: 10px; font-weight: 600; padding: 1px 6px; "
            f"border-radius: 9px; background-color: {_rgba(THEME_COLORS['border'], 0.45)};"
        )
        self._context_frame.setStyleSheet(
            f"QFrame#mapContextualBar {{"
            f"  border-top: 1px solid {_rgba(THEME_COLORS['border'], 0.7)};"
            f"  background-color: {THEME_COLORS['surface']};"
            f"}}"
        )
        self._active_kind_pill.setStyleSheet(
            f"font-size: 10px; padding: 1px 7px; border-radius: 8px; "
            f"color: {THEME_COLORS['muted']}; "
            f"background-color: {_rgba(THEME_COLORS['border'], 0.35)};"
        )
        self._view.viewport().update()

    def capture_image(self, scale: float = SNAPSHOT_SCALE) -> QImage | None:
        """High-resolution capture of the layered 2D map viewport."""
        if not self._layers or self._view.width() <= 1 or self._view.height() <= 1:
            return None
        w = max(1, int(round(self._view.width() * scale)))
        h = max(1, int(round(self._view.height() * scale)))
        image = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(self._view._scene.backgroundBrush().color())
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._view.render(painter, QRectF(0, 0, w, h))
        painter.end()
        return image

    def set_available_products_fn(self, fn) -> None:
        self._available_products_fn = fn

    # --- Basemap (QGIS-style XYZ tiles) ---

    def _project_crs(self) -> str | None:
        for lyr in self._layers:
            if not lyr.crs and not lyr.crs_checked and lyr.path:
                lyr.crs = normalize_valid_crs(read_layer_crs(lyr.path))
                lyr.crs_checked = True
            if lyr.crs:
                return lyr.crs
        return None

    def _open_basemap_menu(self) -> None:
        menu = QMenu(self)
        for preset in BASEMAP_PRESETS:
            act = menu.addAction(t(preset.label))
            act.setCheckable(True)
            act.setChecked(self._basemap_id == preset.id)
            act.triggered.connect(lambda _c=False, pid=preset.id: self.set_basemap(pid))
        menu.addSeparator()
        cycle_act = menu.addAction(t("Cycle solid canvas color"))
        cycle_act.triggered.connect(self._cycle_solid_bg)
        menu.exec(self._basemap_btn.mapToGlobal(self._basemap_btn.rect().bottomLeft()))

    def _cycle_solid_bg(self) -> None:
        if self._basemap_id != "none":
            self.set_basemap("none")
        self._view.cycle_background()

    def set_basemap(self, preset_id: str) -> None:
        preset = get_basemap_preset(preset_id)
        self._basemap_id = preset.id
        self._basemap_btn.setText(f"{t('Basemap')}: {t(preset.label)}")
        self._basemap_date_edit.setVisible(basemap_supports_date(preset.id))
        if preset.id == "none":
            self._cancel_basemap()
            self._basemap_item.setPixmap(QPixmap())
            self._basemap_status.setText("")
            return
        if not self._project_crs():
            self._basemap_status.setText(t("No CRS on loaded layers"))
            return
        self._refresh_basemap()

    def set_basemap_date(self, date_str: str) -> None:
        cleaned = str(date_str or "").strip()
        self._basemap_date = cleaned
        if self._basemap_date_edit.text().strip() != cleaned:
            self._basemap_date_edit.blockSignals(True)
            self._basemap_date_edit.setText(cleaned)
            self._basemap_date_edit.blockSignals(False)
        if basemap_supports_date(self._basemap_id) and self._project_crs():
            self._refresh_basemap()

    def _on_basemap_date_changed(self) -> None:
        cleaned = self._basemap_date_edit.text().strip()
        if cleaned == self._basemap_date:
            return
        self._basemap_date = cleaned
        if basemap_supports_date(self._basemap_id) and self._project_crs():
            self._refresh_basemap()

    def _schedule_basemap_refresh(self) -> None:
        if self._basemap_id != "none" and self._project_crs():
            self._basemap_timer.start()

    def _cancel_basemap(self) -> None:
        self._basemap_gen += 1
        if self._basemap_cancel is not None:
            self._basemap_cancel.set()
            self._basemap_cancel = None

    def _refresh_basemap(self) -> None:
        if self._basemap_id == "none":
            return
        crs = self._project_crs()
        bounds = self._view.visible_map_bounds()
        if not crs or bounds is None:
            return
        self._cancel_basemap()
        gen = self._basemap_gen
        cancel = threading.Event()
        self._basemap_cancel = cancel
        vp = self._view.viewport()
        target_px = (max(256, vp.width()), max(256, vp.height()))
        self._basemap_status.setText(t("Loading basemap..."))
        task = _BasemapTask(
            gen,
            self._basemap_id,
            crs,
            bounds,
            target_px,
            cancel,
            self._basemap_signals,
            date_str=self._basemap_date,
        )
        QThreadPool.globalInstance().start(task)

    @Slot(int, object, object, str)
    def _on_basemap_ready(
        self, generation: int, rgba, bounds, attribution: str = ""
    ) -> None:
        if generation != self._basemap_gen or self._basemap_id == "none":
            return
        h, w = int(rgba.shape[0]), int(rgba.shape[1])
        img = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        tr = _vector_transform(img, bounds)
        self._basemap_item.setPixmap(QPixmap.fromImage(img))
        self._basemap_item.setTransform(tr)
        preset = get_basemap_preset(self._basemap_id)
        self._basemap_status.setText(attribution or preset.attribution)

    @Slot(int, str)
    def _on_basemap_failed(self, generation: int, message: str) -> None:
        if generation != self._basemap_gen or self._basemap_id == "none":
            return
        self._basemap_status.setText(message or t("Basemap unavailable"))

    # --- Layer add / remove / stack ---

    def _open_add_layer_menu(self) -> None:
        menu = QMenu(self)
        loaded_keys = {layer.key for layer in self._layers}
        products: list[OutputProduct] = []
        if self._available_products_fn is not None:
            try:
                products = list(self._available_products_fn() or [])
            except Exception:
                products = []
        # Disambiguate products that share the same node_name + filename.
        base_labels: dict[str, int] = {}
        for prod in products:
            if prod.viewer not in ("raster", "vector", "grid_metrics") or not prod.path:
                continue
            lbl = f"{prod.node_name} — {prod.name}" if prod.node_name else prod.name
            if prod.segment:
                lbl = f"[{prod.segment}] {lbl}"
            base_labels[lbl] = base_labels.get(lbl, 0) + 1

        added_any = False
        for prod in products:
            if prod.viewer not in ("raster", "vector", "grid_metrics") or not prod.path:
                continue
            added_any = True
            label = f"{prod.node_name} — {prod.name}" if prod.node_name else prod.name
            if prod.segment:
                label = f"[{prod.segment}] {label}"
            if base_labels.get(label, 0) > 1:
                scope = prod.iid or Path(prod.path).parent.name
                if scope:
                    label = f"{label} [{scope}]"
            act = menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(_norm_key(prod.path) in loaded_keys)
            act.triggered.connect(lambda _checked=False, p=prod: self.add_product(p))
        if added_any:
            menu.addSeparator()
        file_act = menu.addAction(t("From file..."))
        file_act.triggered.connect(self._add_layer_from_file)
        menu.exec(self._add_layer_btn.mapToGlobal(self._add_layer_btn.rect().bottomLeft()))

    def _add_layer_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            t("Add layer..."),
            "",
            "2D Layers (*.tif *.tiff *.vrt *.gpkg);;GeoTIFF / VRT (*.tif *.tiff *.vrt);;GeoPackage (*.gpkg)",
        )
        if not path:
            return
        prod = product_for_path(path, Path(path).name)
        if prod is not None and prod.viewer in ("raster", "vector", "grid_metrics"):
            self.add_product(prod)

    def add_product(self, product: OutputProduct) -> bool:
        """Load and stack a raster or vector OutputProduct as a layer."""
        if product.viewer not in ("raster", "vector", "grid_metrics"):
            return False
        key = _norm_key(product.path)
        for existing in self._layers:
            if existing.key == key:
                self._select_layer(key)
                return True

        is_vector = product.viewer in ("vector", "grid_metrics")
        if is_vector:
            child: BaseViewer = Vector2DViewer(product.viewer, self._inspector_stack)
            child.set_embedded(True)
            child.layer_image_ready.connect(
                lambda img, bounds, crs, k=key: self._on_vector_ready(k, img, bounds, crs)
            )
        else:
            child = Raster2DViewer(product.viewer, self._inspector_stack)
            child.set_embedded(True)
            child.layer_image_ready.connect(
                lambda img, orig, scale, tr, k=key: self._on_raster_ready(
                    k, img, orig, scale, tr
                )
            )
            child.profile_mode_changed.connect(
                lambda enabled, k=key: self._on_layer_profile_toggled(k, enabled)
            )
        kind_tag = t(viewer_kind_label(product.viewer))

        item = QGraphicsPixmapItem()
        self._view._scene.addItem(item)
        title = product.name or Path(product.path).name
        if product.segment:
            title = f"{title} · {product.segment}"
        if any(lyr.title == title for lyr in self._layers):
            scope = product.iid or Path(product.path).parent.name
            if scope:
                title = f"{title} [{scope}]"
        kind = "vector" if is_vector else "raster"
        layer = _MapLayer(
            key=key,
            title=title,
            kind=kind,
            kind_label=kind_tag,
            viewer=child,
            pixmap_item=item,
            crs=None,
            path=product.path or "",
        )

        # Smart default order: vectors on top, rasters below existing vectors.
        if is_vector:
            self._layers.insert(0, layer)
        else:
            insert_at = 0
            while insert_at < len(self._layers) and self._layers[insert_at].kind == "vector":
                insert_at += 1
            self._layers.insert(insert_at, layer)

        card = _LayerCard(key, title, kind, kind_tag, self._stack_host)
        card.selected.connect(self._select_layer)
        card.toggled.connect(self._on_layer_toggled)
        card.move_up.connect(lambda k=key: self._move_layer(k, -1))
        card.move_down.connect(lambda k=key: self._move_layer(k, +1))
        card.removed.connect(self.remove_layer)
        card.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        card.customContextMenuRequested.connect(
            lambda pos, k=key, c=card: self._show_layer_context_menu(k, c.mapToGlobal(pos))
        )
        self._cards[key] = card

        self._inspector_stack.addWidget(child)
        self._has_content = True
        self._rebuild_sidebar_order()
        self._sync_z_values()
        self._select_layer(key)

        child.set_payload(
            {
                "file": product.path,
                "name": product.node_name,
                "kind": product.viewer,
            }
        )
        return True

    def remove_layer(self, key: str) -> None:
        idx = next((i for i, lyr in enumerate(self._layers) if lyr.key == key), None)
        if idx is None:
            return
        layer = self._layers.pop(idx)
        layer.viewer.cancel_async_loads()
        self._view._scene.removeItem(layer.pixmap_item)
        self._inspector_stack.removeWidget(layer.viewer)
        layer.viewer.close()
        layer.viewer.deleteLater()

        card = self._cards.pop(key, None)
        if card is not None:
            self._stack_layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()

        self._sync_z_values()
        self._has_content = bool(self._layers)
        if not self._layers:
            self._view.clear_profile()
            self._view.set_profile_mode(False)
        self._count_lbl.setText(str(len(self._layers)))
        if self._selected_key == key:
            next_key = self._layers[0].key if self._layers else None
            self._select_layer(next_key)

    def _on_raster_ready(self, key: str, img: QImage, origin, scale, full_tr) -> None:
        layer = self._layer(key)
        if layer is None:
            return
        if not layer.crs_checked:
            viewer_crs = getattr(layer.viewer, "layer_crs", None)
            if viewer_crs is None and layer.path:
                viewer_crs = read_layer_crs(layer.path)
            layer.crs = normalize_valid_crs(viewer_crs)
            layer.crs_checked = True
        tr = _raster_transform(origin, scale, full_tr)
        layer.pixmap_item.setPixmap(QPixmap.fromImage(img))
        layer.pixmap_item.setTransform(tr)
        layer.bounds = tr.mapRect(QRectF(0, 0, img.width(), img.height()))
        if not self._fitted_once:
            self._fitted_once = True
            self.fit_all()
        self._schedule_basemap_refresh()

    def _on_vector_ready(self, key: str, img: QImage, bounds, crs: str = "") -> None:
        layer = self._layer(key)
        if layer is None or bounds is None:
            return
        if crs and not layer.crs:
            layer.crs = normalize_valid_crs(crs)
        layer.crs_checked = True
        tr = _vector_transform(img, bounds)
        layer.pixmap_item.setPixmap(QPixmap.fromImage(img))
        layer.pixmap_item.setTransform(tr)
        layer.bounds = tr.mapRect(QRectF(0, 0, img.width(), img.height()))
        if not self._fitted_once:
            self._fitted_once = True
            self.fit_all()
        self._schedule_basemap_refresh()

    def fit_all(self) -> None:
        union = QRectF()
        for lyr in self._layers:
            if lyr.visible and lyr.bounds is not None and not lyr.bounds.isNull():
                union = lyr.bounds if union.isNull() else union.united(lyr.bounds)
        if not union.isNull():
            self._view.fit_bounds(union)

    def fit_layer(self, key: str | None = None) -> None:
        layer = self._layer(key or self._selected_key)
        if layer is not None and layer.bounds is not None and not layer.bounds.isNull():
            self._view.fit_bounds(layer.bounds)

    def set_all_layers_visible(self, visible: bool) -> None:
        vis = bool(visible)
        for layer in self._layers:
            layer.visible = vis
            layer.pixmap_item.setVisible(vis)
            card = self._cards.get(layer.key)
            if card is not None:
                card.set_visible_state(vis)

    def solo_selected_layer(self) -> None:
        if self._selected_key is None:
            return
        for layer in self._layers:
            vis = layer.key == self._selected_key
            layer.visible = vis
            layer.pixmap_item.setVisible(vis)
            card = self._cards.get(layer.key)
            if card is not None:
                card.set_visible_state(vis)

    def clear_layers(self) -> None:
        for key in [lyr.key for lyr in self._layers]:
            self.remove_layer(key)

    def _apply_layer_filter(self, text: str) -> None:
        needle = (text or "").strip().lower()
        for card in self._cards.values():
            card.setVisible(card.matches_filter(needle))

    def _on_ctx_toggled(self, expanded: bool) -> None:
        self._inspector_stack.setVisible(expanded)
        self._refresh_ctx_toggle_icon()

    def _layer(self, key: str | None) -> _MapLayer | None:
        if key is None:
            return None
        return next((lyr for lyr in self._layers if lyr.key == key), None)

    def _select_layer(self, key: str | None) -> None:
        self._selected_key = key
        for k, card in self._cards.items():
            card.set_active(k == key)
        layer = self._layer(key)
        if layer is None:
            self._view.set_profile_mode(False)
            self._inspector_stack.setCurrentWidget(self._empty_ctx)
            self._active_layer_lbl.setText(t("No layer selected"))
            self._active_kind_pill.hide()
            self._opacity_slider.setEnabled(False)
            self._opacity_val.setText("100%")
            self._fit_layer_btn.setEnabled(False)
            return
        self._fit_layer_btn.setEnabled(True)
        self._view.set_profile_mode(
            isinstance(layer.viewer, Raster2DViewer)
            and layer.viewer._profile_button.isChecked()
        )
        self._inspector_stack.setCurrentWidget(layer.viewer)
        self._active_layer_lbl.setText(layer.title)
        self._active_kind_pill.setText(layer.kind_label)
        self._active_kind_pill.show()
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setEnabled(True)
        pct = int(round(layer.opacity * 100))
        self._opacity_slider.setValue(pct)
        self._opacity_val.setText(f"{pct}%")
        self._opacity_slider.blockSignals(False)

    def _on_layer_profile_toggled(self, key: str, enabled: bool) -> None:
        if key == self._selected_key:
            self._view.set_profile_mode(enabled)

    def _on_profile_drawn(self, sx0: float, sy0: float, sx1: float, sy1: float) -> None:
        layer = self._layer(self._selected_key)
        if layer is None or not isinstance(layer.viewer, Raster2DViewer):
            return
        p0 = layer.pixmap_item.mapFromScene(QPointF(sx0, sy0))
        p1 = layer.pixmap_item.mapFromScene(QPointF(sx1, sy1))
        layer.viewer.sample_profile_from_image(p0.x(), p0.y(), p1.x(), p1.y())

    def _on_layer_toggled(self, key: str, visible: bool) -> None:
        layer = self._layer(key)
        if layer is not None:
            layer.visible = visible
            layer.pixmap_item.setVisible(visible)

    def _on_opacity_changed(self, value: int) -> None:
        self._opacity_val.setText(f"{value}%")
        layer = self._layer(self._selected_key)
        if layer is not None:
            layer.opacity = value / 100.0
            layer.pixmap_item.setOpacity(layer.opacity)

    def _move_layer(self, key: str, delta: int) -> None:
        idx = next((i for i, lyr in enumerate(self._layers) if lyr.key == key), None)
        if idx is None:
            return
        new_idx = idx + delta
        if not (0 <= new_idx < len(self._layers)):
            return
        self._layers[idx], self._layers[new_idx] = self._layers[new_idx], self._layers[idx]
        self._rebuild_sidebar_order()
        self._sync_z_values()

    def _rebuild_sidebar_order(self) -> None:
        for card in self._cards.values():
            self._stack_layout.removeWidget(card)
        for i, lyr in enumerate(self._layers):
            card = self._cards.get(lyr.key)
            if card is not None:
                self._stack_layout.insertWidget(i, card)
        self._count_lbl.setText(str(len(self._layers)))

    def _sync_z_values(self) -> None:
        total = len(self._layers)
        for i, lyr in enumerate(self._layers):
            lyr.pixmap_item.setZValue(float(total - i))

    def _on_cursor_moved(self, x: float, y: float) -> None:
        crs = self._project_crs()
        parts = [f"X: {x:,.2f}", f"Y: {y:,.2f}"]
        layer = self._layer(self._selected_key)
        if layer is not None and isinstance(layer.viewer, Raster2DViewer) and layer.visible:
            pt = layer.pixmap_item.mapFromScene(QPointF(x, -y))
            val = layer.viewer.sample_value_at_image(pt.x(), pt.y())
            if val is not None:
                parts.append(f"val: {val:.3f}")
        if crs and crs.startswith("EPSG:"):
            parts.append(crs)
        self._coords_lbl.setText("  ·  ".join(parts))

    def _install_shortcuts(self) -> None:
        bindings = (
            ("F", self.fit_all),
            ("L", lambda: self._layers_toggle_btn.toggle()),
            ("H", self._toggle_selected_visibility),
            ("S", self.solo_selected_layer),
            ("Escape", lambda: self._swipe_btn.setChecked(False)),
        )
        self._shortcuts: list[QShortcut] = []
        for seq, fn in bindings:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
            self._shortcuts.append(sc)

    def _toggle_selected_visibility(self) -> None:
        layer = self._layer(self._selected_key)
        if layer is None:
            return
        vis = not layer.visible
        layer.visible = vis
        layer.pixmap_item.setVisible(vis)
        card = self._cards.get(layer.key)
        if card is not None:
            card.set_visible_state(vis)

    def _show_layer_context_menu(self, key: str, global_pos) -> None:
        layer = self._layer(key)
        if layer is None:
            return
        menu = QMenu(self)
        act_solo = menu.addAction(t("Solo"))
        act_all = menu.addAction(t("Show all"))
        act_zoom = menu.addAction(t("Zoom to selected layer"))
        menu.addSeparator()
        act_copy = menu.addAction(t("Copy path"))
        act_open = menu.addAction(t("Open in File Explorer"))
        menu.addSeparator()
        act_rm = menu.addAction(t("Remove layer"))
        chosen = menu.exec(global_pos)
        if chosen == act_solo:
            self._select_layer(key)
            self.solo_selected_layer()
        elif chosen == act_all:
            self.set_all_layers_visible(True)
        elif chosen == act_zoom:
            self.fit_layer(key)
        elif chosen == act_copy and layer.path:
            from PySide6.QtWidgets import QApplication

            QApplication.clipboard().setText(str(layer.path))
        elif chosen == act_open and layer.path:
            from lynceus.ui.runs_panel import open_in_file_explorer

            open_in_file_explorer(Path(layer.path).parent)
        elif chosen == act_rm:
            self.remove_layer(key)

    def _on_swipe_toggled(self, enabled: bool) -> None:
        self._swipe_slider.setVisible(bool(enabled))
        if enabled:
            self._update_swipe_clip()
        else:
            for k, orig in list(self._swipe_orig_pixmaps.items()):
                lyr = self._layer(k)
                if lyr is not None:
                    lyr.pixmap_item.setPixmap(orig)
            self._swipe_orig_pixmaps.clear()

    def _update_swipe_clip(self) -> None:
        if not self._swipe_btn.isChecked():
            return
        for k, orig in list(self._swipe_orig_pixmaps.items()):
            lyr = self._layer(k)
            if lyr is not None:
                lyr.pixmap_item.setPixmap(orig)
        self._swipe_orig_pixmaps.clear()
        top_layer = next(
            (lyr for lyr in self._layers if lyr.visible and not lyr.pixmap_item.pixmap().isNull()),
            None,
        )
        if top_layer is None:
            return
        orig = top_layer.pixmap_item.pixmap()
        self._swipe_orig_pixmaps[top_layer.key] = orig
        frac = self._swipe_slider.value() / 100.0
        cut_x = max(0, min(orig.width(), int(round(orig.width() * frac))))
        clipped = QPixmap(orig.size())
        clipped.fill(Qt.GlobalColor.transparent)
        if cut_x > 0:
            p = QPainter(clipped)
            p.drawPixmap(0, 0, orig, 0, 0, cut_x, orig.height())
            p.end()
        top_layer.pixmap_item.setPixmap(clipped)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith((".tif", ".tiff", ".vrt", ".gpkg")):
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        added = False
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith((".tif", ".tiff", ".vrt", ".gpkg")):
                prod = product_for_path(path, Path(path).name)
                if prod is not None and prod.viewer in ("raster", "vector", "grid_metrics"):
                    self.add_product(prod)
                    added = True
        if added:
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    def closeEvent(self, event) -> None:
        self._basemap_timer.stop()
        self._cancel_basemap()
        for lyr in self._layers:
            lyr.viewer.cancel_async_loads()
        super().closeEvent(event)
