# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""2D viewer for raster products read with rasterio.

The GeoTIFF is cropped to valid data and decimated for display. Elevation
colors, subtle NODATA checkerboard shading, hillshade for DTM/DSM, zoom, pan,
fit-to-view, and world-coordinate value inspection are supported.
"""

import numpy as np
import rasterio as rasterio
from affine import Affine as Affine
from pathlib import Path
from PySide6.QtCore import (
    QPoint,
    QPointF,
    QRectF,
    QSize,
    QStandardPaths,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QIcon,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGraphicsLineItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from lynceus.plugins.locale import t
from lynceus.processing.qml_style import (
    RAMPS as RAMPS,
    read_palette_entries as read_palette_entries,
    read_ramp_stops as read_ramp_stops,
)
from lynceus.ui.viewers.base import SNAPSHOT_SCALE, BaseViewer
from lynceus.ui.viewers.palette import elevation_colors as elevation_colors
from lynceus.ui.viewers.raster_loader import (
    CHECKER_A as CHECKER_A,
    CHECKER_B as CHECKER_B,
    DISPLAY_MAX_CELLS as DISPLAY_MAX_CELLS,
    NODATA_FALLBACK as NODATA_FALLBACK,
    PROFILE_CHART_HEIGHT as PROFILE_CHART_HEIGHT,
    PROFILE_MAX_SAMPLES as PROFILE_MAX_SAMPLES,
    RASTER_STATS_SAMPLE_MAX as RASTER_STATS_SAMPLE_MAX,
    SNAPSHOT_MAX_CELLS as SNAPSHOT_MAX_CELLS,
    _REFINE_DEBOUNCE_MS as _REFINE_DEBOUNCE_MS,
    _REFINE_MARGIN as _REFINE_MARGIN,
    _REFINE_RATIO as _REFINE_RATIO,
    _ZOOM_EASE as _ZOOM_EASE,
    _ZOOM_MAX_ABS as _ZOOM_MAX_ABS,
    _ZOOM_MIN_REL as _ZOOM_MIN_REL,
    _ZOOM_TICK_MS as _ZOOM_TICK_MS,
    _affine_coeffs as _affine_coeffs,
    _checker_image as _checker_image,
    _continuous_ramp as _continuous_ramp,
    _crop_valid as _crop_valid,
    _decimate_average as _decimate_average,
    _discrete_style as _discrete_style,
    _hex_rgb as _hex_rgb,
    _invalid_mask as _invalid_mask,
    _load_window as _load_window,
    _ramp_colors as _ramp_colors,
    _raster_to_image as _raster_to_image,
    _render_products as _render_products,
    _sig_moved as _sig_moved,
    _valid_bounds as _valid_bounds,
    _window_for_pixels as _window_for_pixels,
    _zoom_factor as _zoom_factor,
    display_max_cells as display_max_cells,
    load_overview as load_overview,
    profile_csv_rows as profile_csv_rows,
    profile_samples as profile_samples,
    profile_summary as profile_summary,
    raster_stats as raster_stats,
)
from lynceus.ui.viewers.registry import register


class _ProfileChart(QWidget):
    """Cross-section chart painted under the image (theme-aware).

    Pure presentation: the elevation polyline plus the z extremes and the
    line length as numbers (no units: the CRS decides, and the viewer never
    guesses). Voids break the line instead of being bridged.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("profileChart")
        self.setFixedHeight(PROFILE_CHART_HEIGHT)
        self._distances = np.array([])
        self._values = np.array([])
        self.hide()

    def set_profile(self, distances: np.ndarray, values: np.ndarray) -> None:
        self._distances = np.asarray(distances, dtype=np.float64)
        self._values = np.asarray(values, dtype=np.float64)
        self.update()

    def clear(self) -> None:
        self._distances = np.array([])
        self._values = np.array([])
        self.hide()

    def sizeHint(self) -> QSize:
        return QSize(240, PROFILE_CHART_HEIGHT)

    def paintEvent(self, event) -> None:
        from lynceus.ui.branding import THEME_COLORS

        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(THEME_COLORS["surface"]))
        painter.setPen(QPen(QColor(THEME_COLORS["border"]), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self._distances.size < 2:
            painter.end()
            return
        finite = np.isfinite(self._values)
        if not finite.any():
            painter.end()
            return
        left, right, top, bottom = 46, 12, 8, 16
        width = max(1, self.width() - left - right)
        height = max(1, self.height() - top - bottom)
        d_max = float(self._distances[-1]) or 1.0
        z_min = float(np.nanmin(self._values))
        z_max = float(np.nanmax(self._values))
        span = z_max - z_min or 1.0
        xs = left + self._distances / d_max * width
        ys = top + (z_max - self._values) / span * height
        pen = QPen(QColor(THEME_COLORS["accent"]), 1.6)
        pen.setCosmetic(True)
        painter.setPen(pen)
        run_x: list[float] = []
        run_y: list[float] = []
        for index in range(self._distances.size):
            if finite[index]:
                run_x.append(float(xs[index]))
                run_y.append(float(ys[index]))
            elif run_x:
                self._draw_run(painter, run_x, run_y)
                run_x, run_y = [], []
        if run_x:
            self._draw_run(painter, run_x, run_y)
        metrics = QFontMetrics(self.font())
        painter.setPen(QColor(THEME_COLORS["muted"]))
        painter.drawText(left - 4 - metrics.horizontalAdvance(f"{z_max:.2f}"),
                         top + metrics.ascent(), f"{z_max:.2f}")
        painter.drawText(left - 4 - metrics.horizontalAdvance(f"{z_min:.2f}"),
                         top + height, f"{z_min:.2f}")
        end_text = f"{d_max:.1f}"
        painter.drawText(
            left + width - metrics.horizontalAdvance(end_text),
            self.height() - 3, end_text,
        )
        painter.end()

    @staticmethod
    def _draw_run(painter, xs: list[float], ys: list[float]) -> None:
        if len(xs) < 2:
            return
        from PySide6.QtGui import QPolygonF

        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys, strict=False)]))


from lynceus.ui.viewers._pan_zoom_view import PanZoomGraphicsView


class _ImageView(PanZoomGraphicsView):
    """Zoom/pan view over the raster image."""

    mouse_moved = Signal(float, float, float)
    refine_requested = Signal()  # viewport settled after zoom/pan
    reset_requested = Signal()  # double-click: back to the full overview
    profile_requested = Signal(float, float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._array: np.ndarray | None = None
        self._transform = None
        self._nodata = NODATA_FALLBACK
        # Single image on screen (origin in full pixels, uniform scale to
        # scene units); swaps are atomic, so nothing can ever misalign.
        self._origin: tuple[float, float] = (0.0, 0.0)
        self._image_scale: tuple[float, float] = (1.0, 1.0)
        # Fixed full-resolution transform (scene→world); set by the viewer.
        self._full_transform = None
        # Cross-section tool: a left-drag draws the line instead of panning.
        # The drawn segment survives image swaps (window reloads) so the
        # chart and the line stay in sync.
        self._profile_mode = False
        self._profile_start: QPointF | None = None
        self._profile_coords: tuple[float, float, float, float] | None = None
        self._profile_line: QGraphicsLineItem | None = None
        # Smooth zoom: the wheel sets a target, a ticker eases toward it.
        self._zoom_target: float | None = None
        self._fit_scale = 0.0
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setInterval(_ZOOM_TICK_MS)
        self._zoom_timer.timeout.connect(self._ease_zoom)
        # Native-resolution reload once magnified: debounced so a zoom
        # gesture fires one request, superseding any in flight.
        self._refine_timer = QTimer(self)
        self._refine_timer.setSingleShot(True)
        self._refine_timer.setInterval(_REFINE_DEBOUNCE_MS)
        self._refine_timer.timeout.connect(self.refine_requested.emit)
        self.horizontalScrollBar().valueChanged.connect(
            lambda _v: self._refine_timer.start())
        self.verticalScrollBar().valueChanged.connect(
            lambda _v: self._refine_timer.start())

    def set_image(self, image: QImage, origin, scale: float,
                  array: np.ndarray, nodata: float, fit: bool = True):
        """Show exactly one image: scene units are full-resolution pixels.

        ``origin`` is the image origin in full pixels, ``scale`` maps image
        pixels to scene units, so placement is origin-times-scale — exact
        for any affine, with no inverse composition anywhere. Replaces any
        previous image atomically (no overlay can ever misalign); the view
        transform is never touched here.
        """
        from PySide6.QtGui import QTransform

        self._scene.clear()
        self._item = self._scene.addPixmap(QPixmap.fromImage(image))
        ox, oy = origin
        sx, sy = scale
        self._item.setTransform(QTransform(sx, 0.0, 0.0, sy, ox, oy))
        self._array = array
        self._origin = (float(ox), float(oy))
        self._image_scale = (float(sx), float(sy))
        self._nodata = nodata
        self._zoom_target = None
        # scene.clear() dropped the overlay: put the profile line back over
        # the new pixmap (same full-pixel coords, so it never drifts).
        self._profile_line = None
        self._redraw_profile_line()
        if fit:
            self.fit_to_view()
        self._pending_fit = fit

    def restyle(self, image: QImage) -> None:
        """Swap the pixmap of the current image, keeping its placement.

        Only the colors change (interactive legend toggles a class off): the
        item transform, the view and the fit are untouched, so no reflow,
        no re-fit and no scrollbar churn.
        """
        if self._item is None:
            return
        self._item.setPixmap(QPixmap.fromImage(image))

    def fit_to_view(self) -> None:
        if self._item is not None:
            self._zoom_target = None
            super().fit_to_view()
            self._fit_scale = self.transform().m11()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if not delta:
            delta = event.pixelDelta().y()
        if delta:
            current = self.transform().m11()
            target = self._zoom_target or current
            lo = (self._fit_scale or current) * _ZOOM_MIN_REL
            target = min(max(target * _zoom_factor(delta), lo),
                         _ZOOM_MAX_ABS)
            self._zoom_target = target
            if not self._zoom_timer.isActive():
                self._zoom_timer.start()
        self._refine_timer.start()
        event.accept()

    def _ease_zoom(self) -> None:
        """Glide the scale toward the wheel target (fluid, no jumps)."""
        if self._zoom_target is None:
            self._zoom_timer.stop()
            return
        current = self.transform().m11()
        if current <= 0:
            self._zoom_timer.stop()
            self._zoom_target = None
            return
        step = (self._zoom_target / current) ** _ZOOM_EASE
        if abs(step - 1.0) < 0.002:
            step = self._zoom_target / current
            self._zoom_target = None
            self._zoom_timer.stop()
            # Settled below scrollbar granularity: no valueChanged fires,
            # so schedule the coverage check explicitly.
            self._refine_timer.start()
        self.scale(step, step)

    def set_profile_mode(self, enabled: bool) -> None:
        """Trade panning for line drawing (cross-section tool)."""
        self._profile_mode = bool(enabled)
        self._profile_start = None
        self.setDragMode(
            QGraphicsView.DragMode.NoDrag
            if enabled
            else QGraphicsView.DragMode.ScrollHandDrag
        )
        self.viewport().setCursor(
            Qt.CursorShape.CrossCursor if enabled
            else Qt.CursorShape.ArrowCursor
        )

    def clear_profile(self) -> None:
        """Remove the drawn line (new product loaded)."""
        self._profile_coords = None
        self._profile_start = None
        self._redraw_profile_line()

    def _redraw_profile_line(self) -> None:
        """Keep the drawn segment painted over the current pixmap."""
        from lynceus.ui.branding import THEME_COLORS

        if self._profile_line is not None:
            self._scene.removeItem(self._profile_line)
            self._profile_line = None
        if self._profile_coords is None or self._item is None:
            return
        x0, y0, x1, y1 = self._profile_coords
        pen = QPen(QColor(THEME_COLORS["accent"]), 2.0)
        # Cosmetic: 2 px on screen at any zoom, so the trace never swells.
        pen.setCosmetic(True)
        self._profile_line = self._scene.addLine(x0, y0, x1, y1, pen)
        self._profile_line.setZValue(10)

    def mousePressEvent(self, event) -> None:
        if self._profile_mode and event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            self._profile_start = point
            self._profile_coords = (point.x(), point.y(), point.x(), point.y())
            self._redraw_profile_line()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._profile_start is not None and (
            event.button() == Qt.MouseButton.LeftButton
        ):
            start = self._profile_start
            self._profile_start = None
            end = self.mapToScene(event.position().toPoint())
            self._profile_coords = (start.x(), start.y(), end.x(), end.y())
            self._redraw_profile_line()
            event.accept()
            # A click without drag is not a section: keep the last one.
            if (abs(end.x() - start.x()) > 0.5
                    or abs(end.y() - start.y()) > 0.5):
                self.profile_requested.emit(
                    start.x(), start.y(), end.x(), end.y()
                )
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.reset_requested.emit()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._profile_start is not None:
            start = self._profile_start
            end = self.mapToScene(event.position().toPoint())
            self._profile_coords = (start.x(), start.y(), end.x(), end.y())
            self._redraw_profile_line()
            event.accept()
            return
        super().mouseMoveEvent(event)
        item, array = self._item, self._array
        full = self._full_transform
        if item is None or array is None or full is None:
            return
        scene_pos = self.mapToScene(event.position().toPoint())
        img_pos = item.mapFromScene(scene_pos)
        col = int(round(img_pos.x()))
        row = int(round(img_pos.y()))
        h, w = array.shape
        if 0 <= row < h and 0 <= col < w:
            coeffs = _affine_coeffs(full)
            if coeffs is None:
                return
            ta, tb, tc, td, te, tf = coeffs
            # Scene units are full pixels: offset by the image origin.
            ox, oy = self._origin
            sx, sy = self._image_scale
            fcol = ox + (col + 0.5) * sx
            frow = oy + (row + 0.5) * sy
            x = tc + ta * fcol + tb * frow
            y = tf + td * fcol + te * frow
            self.mouse_moved.emit(x, y, float(array[row, col]))
            return


class Raster2DViewer(BaseViewer):
    """2D view of a GeoTIFF with elevation colormap."""

    layer_image_ready = Signal(object, object, object, object)
    profile_mode_changed = Signal(bool)

    def help_text(self) -> str | None:
        return (
            "<b>Navigate</b><br>Wheel: smooth zoom (native detail loads "
            "past 1.5x) · Drag: pan · Double-click: back to overview"
            "<br><b>Inspect</b><br>Hover the image: world coordinates "
            "and cell value"
            "<br><b>Cross-section</b><br>Profile, then drag a line over the "
            "image: the elevation along that line is charted below and can "
            "be saved as CSV"
        )

    def set_embedded(self, enabled: bool) -> None:
        """Hide internal viewport when hosted inside the unified 2D map."""
        self._embedded = bool(enabled)
        if self._embedded:
            self._image_view.hide()
            if hasattr(self, "_fit_button"):
                self._fit_button.hide()
            if hasattr(self, "_snapshot_button"):
                self._snapshot_button.hide()
            if hasattr(self, "_help_button"):
                self._help_button.hide()

    def __init__(self, kind: str, parent=None):
        super().__init__(kind, parent)
        self._embedded = False
        self._image_view = _ImageView(self)
        self._image_view.hide()
        self._legend = QWidget(self)
        self._legend.setObjectName("rasterLegend")
        self._legend_layout = QHBoxLayout(self._legend)
        self._legend_layout.setContentsMargins(0, 0, 0, 0)
        self._legend_layout.setSpacing(6)
        self._legend.hide()
        # Rebuilding the legend reflows the layout (viewport resize =
        # visible tremor), so identical legends are kept as-is.
        self._legend_key = None
        # Categorical legend state: classes seen for this payload (grown
        # monotonically, so zooming never drops a toggle) and the classes
        # switched off right from the legend. Both reset per payload.
        self._legend_entries: dict[int, tuple[str, tuple[int, int, int]]] = {}
        self._legend_checks: dict[int, QCheckBox] = {}
        self._hidden_classes: set[int] = set()
        # Source of the image on screen: restyling (legend toggles) re-renders
        # from it instead of re-reading the file.
        self._render_source: tuple | None = None
        self._info = QLabel("")
        self._info.setObjectName("viewerInfo")
        info_bar = QWidget(self)
        info_layout = QHBoxLayout(info_bar)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(4)
        info_layout.addWidget(self._info, 1)
        self._composite_options: list[tuple[str, str, tuple[int, int, int] | None]] = []
        self._rgb_bands: tuple[int, int, int] | None = None
        self._band_combo = QComboBox(self)
        self._band_combo.setObjectName("viewerCompositeCombo")
        self._band_combo.setFixedHeight(24)
        self._band_combo.setToolTip(t("Select band combination for multiband imagery"))
        self._band_combo.setProperty(
            "origTip_en", "Select band combination for multiband imagery"
        )
        self._band_combo.currentIndexChanged.connect(self._on_composite_changed)
        self._band_combo.hide()
        info_layout.addWidget(self._band_combo)
        self._profile_button = QPushButton(t("Profile"), self)
        self._profile_button.setObjectName("viewerProfileButton")
        self._profile_button.setProperty("origText_en", "Profile")
        self._profile_button.setCheckable(True)
        self._profile_button.setFixedHeight(24)
        self._profile_button.setToolTip(
            t("Draw a line on the image to read its elevation profile"))
        self._profile_button.setProperty(
            "origTip_en", "Draw a line on the image to read its elevation profile")
        self._profile_button.toggled.connect(self._on_profile_mode)
        info_layout.addWidget(self._profile_button)
        self._profile_export = QPushButton(t("Save profile CSV..."), self)
        self._profile_export.setObjectName("viewerSnapshotButton")
        self._profile_export.setProperty("origText_en", "Save profile CSV...")
        self._profile_export.setFixedHeight(24)
        self._profile_export.setEnabled(False)
        self._profile_export.clicked.connect(self._save_profile_csv)
        info_layout.addWidget(self._profile_export)
        self._fit_button = QPushButton(t("Fit"), self)
        self._fit_button.setObjectName("viewerSnapshotButton")
        self._fit_button.setProperty("origText_en", "Fit")
        self._fit_button.setFixedHeight(24)
        self._fit_button.setToolTip(t("Reset zoom to fit the full raster"))
        self._fit_button.setProperty("origTip_en", "Reset zoom to fit the full raster")
        self._fit_button.clicked.connect(self._on_reset_request)
        info_layout.addWidget(self._fit_button)
        self._profile_chart = _ProfileChart(self)
        self._profile_values: tuple[np.ndarray, np.ndarray] | None = None
        self._layout.addWidget(self._image_view)
        self._layout.addWidget(self._legend)
        self._layout.addWidget(self._profile_chart)
        self._layout.addWidget(info_bar)
        self.install_snapshot_button(info_layout)
        self.install_help_button(info_layout)
        self._image_view.mouse_moved.connect(self._on_mouse_moved)
        self._image_view.refine_requested.connect(self._on_refine_request)
        self._image_view.reset_requested.connect(self._on_reset_request)
        self._image_view.profile_requested.connect(self._on_profile_drawn)
        # Single on-screen image: full-pixel extent + cells per world unit
        # (None until the first load lands).
        self._image = None
        # Full-resolution raster bounds for viewport windows: (w, h, transform).
        self._raster_meta: tuple | None = None
        self.layer_crs: str | None = None
        # First overview load shows the placeholder; reloads over a visible
        # image stay silent (placeholder + old image split the view).
        self._expecting_first_load = False

    def _set_legend(self, labels: list[tuple[int, str]], colors: dict[int, tuple[int, int, int]]) -> None:
        """Checkable legend for categorical rasters (classes toggle on/off).

        The entry set only grows within a payload: a zoomed window may show a
        subset of the classes, and dropping toggles there would strand a
        hidden class with no way to bring it back.
        """
        added = False
        for value, name in labels:
            if value not in self._legend_entries:
                self._legend_entries[value] = (name, colors[value])
                added = True
        if not added and self._legend_key == "discrete":
            self._sync_legend_checks()
            self._legend.show()
            return
        self._legend_key = "discrete"
        self._clear_legend()
        self._legend_checks = {}
        for value, (name, (r, g, b)) in self._legend_entries.items():
            pm = QPixmap(12, 12)
            pm.fill(QColor(r, g, b))
            box = QCheckBox(name)
            box.setObjectName("viewerLegendText")
            box.setIcon(QIcon(pm))
            box.setChecked(value not in self._hidden_classes)
            box.toggled.connect(
                lambda state, v=value: self._on_legend_toggled(v, state)
            )
            self._sync_legend_row(value, box)
            self._legend_checks[value] = box
            box.show()
            self._legend_layout.addWidget(box)
            self._legend_layout.addSpacing(8)
        self._legend.show()

    def _sync_legend_checks(self) -> None:
        """Reflect the hidden-class set on the legend checkboxes."""
        for value, box in self._legend_checks.items():
            state = value not in self._hidden_classes
            if box.isChecked() != state:
                box.blockSignals(True)
                box.setChecked(state)
                box.blockSignals(False)
            self._sync_legend_row(value, box)

    def _sync_legend_row(self, value: int, box: QCheckBox) -> None:
        """Dim the label of a category switched off in the legend."""
        off = value in self._hidden_classes
        if off != bool(box.property("classOff")):
            box.setProperty("classOff", off)
            box.style().unpolish(box)
            box.style().polish(box)

    def _on_legend_toggled(self, value: int, state: bool) -> None:
        """Hide/show one class and re-render the current image in place."""
        if state:
            self._hidden_classes.discard(value)
        else:
            self._hidden_classes.add(value)
        box = self._legend_checks.get(value)
        if box is not None:
            self._sync_legend_row(value, box)
        self._restyle()

    def _restyle(self) -> None:
        """Re-color the on-screen image from the stored array (no re-read)."""
        source = self._render_source
        if not source:
            return
        array, nodata, lut, ramp = source
        if lut is None:
            return  # the continuous ramp has no categories to toggle
        image, _vrange = _raster_to_image(
            array, nodata, ramp=ramp, lut=lut,
            hidden=frozenset(self._hidden_classes),
            transparent_nodata=self._embedded,
        )
        if image is not None:
            self._image_view.restyle(image)
            if self._embedded and self._raster_meta is not None:
                self.layer_image_ready.emit(
                    image,
                    self._image_view._origin,
                    self._image_view._image_scale,
                    self._raster_meta[2],
                )

    def _clear_legend(self) -> None:
        while self._legend_layout.count():
            item = self._legend_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _hide_legend(self) -> None:
        self._legend_key = None
        self._legend_entries = {}
        self._legend_checks = {}
        self._clear_legend()
        self._legend.hide()

    def _set_gradient_legend(
        self, ramp: tuple[float, float, list]
    ) -> None:
        """QGIS-style gradient bar with min/max labels (numeric, no i18n)."""
        minimum, maximum, stops = ramp
        key = ("gradient", minimum, maximum,
               tuple((value, color) for value, color in stops))
        if key == self._legend_key:
            return
        self._legend_key = key
        self._legend_entries = {}
        self._legend_checks = {}
        self._clear_legend()
        minimum, maximum, stops = ramp
        width = 160
        strip = np.empty((14, width, 3), dtype=np.uint8)
        positions = np.array([pos for pos, _ in stops], dtype=np.float64)
        grid = np.linspace(minimum, maximum, width)
        for channel in range(3):
            channel_vals = np.array(
                [color[channel] for _, color in stops], dtype=np.float64)
            strip[:, :, channel] = np.interp(grid, positions, channel_vals)
        pixmap = QPixmap(width, 14)
        image = QImage(
            strip.data, width, 14, strip.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap.convertFromImage(image)
        bar = QLabel()
        bar.setPixmap(pixmap)
        bar.setFixedSize(width + 2, 16)
        self._legend_layout.addWidget(QLabel(f"{minimum:.2f}"))
        self._legend_layout.addWidget(bar)
        self._legend_layout.addWidget(QLabel(f"{maximum:.2f}"))
        self._legend.show()

    def set_payload(self, payload) -> None:
        path = payload.get("file") if isinstance(payload, dict) else None
        self._source_path = str(path) if path else ""
        self.layer_crs = None
        # A new product starts with a clean legend: no toggles carried over
        # from the previous file (class codes mean different things).
        self._hidden_classes = set()
        self._legend_checks = {}
        self._legend_entries = {}
        self._render_source = None
        self._composite_options = []
        self._rgb_bands = None
        self._band_combo.blockSignals(True)
        self._band_combo.clear()
        self._band_combo.hide()
        self._band_combo.blockSignals(False)
        self._image_view.clear_profile()
        self._profile_values = None
        self._profile_chart.clear()
        self._profile_export.setEnabled(False)
        if not path:
            self.show_placeholder(t("No data available"))
            self._image_view.hide()
            self._legend.hide()
            self._info.clear()
            return

        path = str(path)
        self._configure_composites(path)
        self._image = None
        self._raster_meta = None
        self._expecting_first_load = True
        self._image_view.hide()
        self._start_overview()

    def _configure_composites(self, path: str) -> None:
        from lynceus.processing.imagery import detect_rgb_composites
        from lynceus.ui.translate import set_combo_items

        options = detect_rgb_composites(path)
        if not options:
            return
        self._composite_options = options
        set_combo_items(
            self._band_combo,
            [(label, key) for key, label, _bands in options],
        )
        self._rgb_bands = options[0][2]
        self._band_combo.show()

    def _on_composite_changed(self, index: int) -> None:
        if 0 <= index < len(self._composite_options):
            self._rgb_bands = self._composite_options[index][2]
            self._expecting_first_load = False
            self._start_overview()

    def _track_image(self, origin, scale, array, full) -> None:
        """Coverage snapshot of the image currently on screen."""
        h, w = array.shape
        ox, oy = origin
        sx, sy = scale
        coeffs = _affine_coeffs(full)
        if coeffs is None:
            return
        a, b, c, d, e, f = coeffs
        corners = [(ox, oy), (ox + w * sx, oy),
                   (ox, oy + h * sy), (ox + w * sx, oy + h * sy)]
        worlds = [(c + a * px + b * py, f + d * px + e * py)
                  for px, py in corners]
        xs = [p[0] for p in worlds]
        ys = [p[1] for p in worlds]
        world_w = max(xs) - min(xs)
        world_h = max(ys) - min(ys)
        if world_w <= 0 or world_h <= 0:
            return
        self._image = {
            "extent": (ox, oy, ox + w * sx, oy + h * sy),
            "have": min(w / world_w, h / world_h),
        }

    def _start_overview(self) -> None:
        """Load the full-extent decimated overview (initial view)."""
        path = self._source_path
        max_cells = display_max_cells()
        first = self._expecting_first_load
        self._expecting_first_load = False

        transparent = self._embedded
        rgb_bands = self._rgb_bands

        def load(cancelled):
            from lynceus.ui.viewers.basemap import read_layer_crs

            self.layer_crs = read_layer_crs(path) if path else None
            if rgb_bands is not None:
                return load_overview(
                    path,
                    max_cells,
                    cancelled,
                    transparent_nodata=transparent,
                    rgb_bands=rgb_bands,
                )
            return load_overview(
                path, max_cells, cancelled, transparent_nodata=transparent
            )

        def loaded(result) -> None:
            if result is None:
                self.show_placeholder(t("Raster has no valid data"))
                self._image_view.hide()
                self._hide_legend()
                self._info.clear()
                return
            (image, origin, scale, array, nodata, vrange, discrete, ramp,
             full) = result
            # Hide first and force the reflow: fitting against the
            # placeholder-shrunk viewport chronically under-fits, leaving
            # the view zoomed out (viewport outside the image) which the
            # refine slot then "fixes" with another overview, forever.
            self._placeholder.hide()
            self._layout.activate()
            self._image_view.set_image(image, origin, scale, array, nodata)
            self._image_view._full_transform = full[2]
            if self._embedded:
                self._image_view.hide()
                self.layer_image_ready.emit(image, origin, scale, full[2])
            else:
                self._image_view.show()
            self.mark_content()
            self.setWindowTitle(self._compose_title())
            self._raster_meta = full
            self._track_image(origin, scale, array, full[2])
            self._render_source = (
                array, nodata,
                discrete[0] if discrete is not None else None,
                ramp,
            )
            stats = raster_stats(array, nodata)
            full_w, full_h, full_tr = full
            px_size = abs(float(full_tr.a)) if full_tr is not None else 0.0
            info = t("min {a}  max {b}  cells {c}").format(
                a=f"{vrange[0]:.2f}",
                b=f"{vrange[1]:.2f}",
                c=f"{stats['valid']:,}",
            )
            if stats["mean"] is not None:
                info += "   " + t("mean {m}  med {med}  no data {p}%").format(
                    m=f"{stats['mean']:.2f}",
                    med=f"{stats['median']:.2f}",
                    p=f"{stats['nodata_pct']:.1f}",
                )
            if full_w and full_h:
                size_part = f"{full_w:,}×{full_h:,} px"
                if px_size > 0.0:
                    size_part += f" · px {px_size:.2f}"
                info += f"   [{size_part}]"
            self._info.setText(info)
            if discrete is not None:
                self._set_legend(discrete[1], discrete[0])
            elif ramp is not None:
                self._set_gradient_legend(ramp)
            else:
                self._hide_legend()

        def failed(exc: str) -> None:
            self.show_placeholder(
                t("Error reading raster: {exc}").format(exc=exc)
                + (f"\n{self._source_path}" if self._source_path else "")
            )
            self._image_view.hide()
            self._hide_legend()
            self._info.clear()

        self.start_async_load(load, loaded, failed,
                             show_loading=first)

    def _on_reset_request(self) -> None:
        """Double-click: back to the full overview, never a framed tile."""
        self._image_view.fit_to_view()
        self._start_overview()

    def capture_image(self, scale: float = SNAPSHOT_SCALE) -> QImage | None:
        """Chrome at high resolution plus the visible window re-read.

        The widget render keeps the legend and info bar crisp; the map area
        is replaced by the same window read at ``scale`` x the viewport, so
        a saved image is genuinely sharper than the screen instead of a
        magnified screenshot.
        """
        image = super().capture_image(scale)
        if image is None:
            return None
        try:
            detail = self._snapshot_window(scale)
        except Exception:
            detail = None
        if detail is not None:
            target, rendered = detail
            painter = QPainter(image)
            painter.scale(scale, scale)
            painter.drawImage(target, rendered)
            painter.end()
        return image

    def _snapshot_window(self, scale: float):
        """``(target rect in viewer coords, rendered QImage)`` for a capture."""
        view = self._image_view
        meta = self._raster_meta
        if meta is None or view._item is None or not self._source_path:
            return None
        viewport = view.viewport()
        width, height = viewport.width(), viewport.height()
        if width <= 0 or height <= 0:
            return None
        raster_w, raster_h, _transform = meta
        scene_rect = view.mapToScene(viewport.rect()).boundingRect()
        budget = min(
            SNAPSHOT_MAX_CELLS,
            max(1, int(width * scale)) * max(1, int(height * scale)),
        )
        windowed = self._window_for_pixels(
            scene_rect.left(), scene_rect.top(),
            scene_rect.right(), scene_rect.bottom(),
            raster_w, raster_h, budget,
        )
        if windowed is None:
            return None
        rgb_bands = self._rgb_bands
        if rgb_bands is not None:
            result = self._load_window(
                self._source_path, windowed, budget=budget, rgb_bands=rgb_bands
            )
        else:
            result = self._load_window(self._source_path, windowed, budget=budget)
        if result is None:
            return None
        rendered, origin, step = result[0], result[1], result[2]
        if self._hidden_classes and result[6] is not None:
            # Legend toggles must show up in captures too: re-render the
            # windowed array with the hidden classes masked out.
            re_image, _vrange = _raster_to_image(
                result[3], result[4], ramp=result[7], lut=result[6][0],
                hidden=frozenset(self._hidden_classes),
            )
            if re_image is not None:
                rendered = re_image
        scene_window = QRectF(
            origin[0], origin[1],
            rendered.width() * step[0], rendered.height() * step[1],
        )
        target = QRectF(view.mapFromScene(scene_window).boundingRect())
        target.translate(QPointF(viewport.mapTo(self, QPoint(0, 0))))
        return target, rendered

    _window_for_pixels = staticmethod(_window_for_pixels)
    _load_window = staticmethod(_load_window)

    def _viewport_covered(self, req) -> bool:
        """Whether the current image covers a full-pixel rect (exact)."""
        image = self._image
        if not image:
            return False
        x0, y0, x1, y1 = image["extent"]
        slack = 1.0
        return (req[0] >= x0 - slack and req[1] >= y0 - slack
                and req[2] <= x1 + slack and req[3] <= y1 + slack)

    def _on_refine_request(self) -> None:
        """Reload the viewport at the right resolution once settled.

        Single image, single transform: the window always covers the
        viewport by construction and atomically replaces the previous
        image, so no overlay can ever misalign or teleport the view.
        """
        view = self._image_view
        meta = self._raster_meta
        if meta is None or view._item is None:
            return
        viewport = view.viewport().rect()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return
        # Scene units are full-resolution pixels (invariant): the viewport
        # rect already is the request in file pixels — no mapping, no
        # inverse, nothing to drift.
        scene_rect = view.mapToScene(viewport).boundingRect()
        req = (scene_rect.left(), scene_rect.top(),
               scene_rect.right(), scene_rect.bottom())
        raster_w, raster_h, full_transform = meta
        coeffs = _affine_coeffs(full_transform)
        if coeffs is None:
            return
        fa, fb, fc, fd, fe, ff = coeffs
        corners = [(req[0], req[1]), (req[2], req[1]),
                   (req[0], req[3]), (req[2], req[3])]
        worlds = [(fc + fa * px + fb * py, ff + fd * px + fe * py)
                  for px, py in corners]
        world_w = max(p[0] for p in worlds) - min(p[0] for p in worlds)
        world_h = max(p[1] for p in worlds) - min(p[1] for p in worlds)
        if world_w <= 0 or world_h <= 0:
            return
        # Physical pixels: on hidpi the backing store holds dpr screen
        # pixels per scene unit, so the refine owes that much data.
        try:
            dpr = float(view.devicePixelRatioF() or 1.0)
        except Exception:
            dpr = 1.0
        need = max(viewport.width() * dpr / world_w,
                   viewport.height() * dpr / world_h)
        image = self._image or {}
        covered = self._viewport_covered(req)
        if covered and need <= image.get("have", 0) * _REFINE_RATIO:
            return
        raster_w, raster_h, full_transform = meta
        try:
            native_have = min(1.0 / abs(fa), 1.0 / abs(fe))
        except ArithmeticError:
            return
        if covered and image.get("have", 0) >= native_have:
            # Native pixels on screen: magnifying only interpolates.
            return
        margin = _REFINE_MARGIN
        windowed = self._window_for_pixels(
            req[0] - (req[2] - req[0]) * margin,
            req[1] - (req[3] - req[1]) * margin,
            req[2] + (req[2] - req[0]) * margin,
            req[3] + (req[3] - req[1]) * margin,
            raster_w, raster_h, display_max_cells())
        if windowed is None:
            return
        # Revision-tag the request with the viewport it was built for: a
        # GB-scale window takes seconds to read, and applying it after the
        # user moved on paints a sharp patch of somewhere-else (teleport
        # feeling with exact math). Stale arrivals are dropped instead.
        self._start_windowed(windowed, (scene_rect.left(), scene_rect.top(),
                                       scene_rect.right(),
                                       scene_rect.bottom()))

    @staticmethod
    def _viewport_moved(requested, view, tol: float = 1e-6) -> bool:
        """Whether the viewport left the scene rect a refine was built for."""
        rect = view.mapToScene(view.viewport().rect()).boundingRect()
        current = (rect.left(), rect.top(), rect.right(), rect.bottom())
        return _sig_moved(requested, current, tol)

    def _start_windowed(self, windowed, viewport_sig=None) -> None:
        """Load one viewport window and atomically swap it in.

        ``windowed`` is ``(Window, out_shape)`` from ``_window_for_pixels``:
        native when it fits the budget, decimated straight to it otherwise.
        The swap replaces the single image (never an overlay), so nothing
        can misalign; the view transform is never touched.
        """
        path = self._source_path
        rgb_bands = self._rgb_bands

        def load(cancelled):
            if cancelled.is_set():
                return None
            if rgb_bands is not None:
                return self._load_window(path, windowed, rgb_bands=rgb_bands)
            return self._load_window(path, windowed)

        def loaded(result) -> None:
            if result is None:
                return
            if (viewport_sig is not None and self._viewport_moved(
                    viewport_sig, self._image_view)):
                # The user moved on while this window was reading: applying
                # it would paint somewhere-else sharp over the new view.
                # Drop it; the movement already scheduled a fresh request.
                self._image_view._refine_timer.start()
                return
            (image, origin, scale, array, nodata, vrange, discrete, ramp,
             is_void) = result
            self._image_view.set_image(image, origin, scale, array, nodata,
                                       fit=False)
            self._image_view._full_transform = self._raster_meta[2]
            self.mark_content()
            self._track_image(origin, scale, array, self._raster_meta[2])
            if is_void:
                return
            self._render_source = (
                array, nodata,
                discrete[0] if discrete is not None else None,
                ramp,
            )
            if discrete is not None:
                self._set_legend(discrete[1], discrete[0])
                if self._hidden_classes:
                    self._restyle()
            elif ramp is not None:
                self._set_gradient_legend(ramp)
            else:
                self._hide_legend()

        def failed(_exc: str) -> None:
            # A failed reload keeps the current image: zoom stays soft
            # rather than blanking the view.
            return

        self.start_async_load(load, loaded, failed, show_loading=False)

    _crop_valid = staticmethod(_crop_valid)
    _decimate_average = staticmethod(_decimate_average)

    def _on_profile_mode(self, enabled: bool) -> None:
        """Toggle the cross-section tool on the image view (or host map)."""
        if self._embedded:
            self.profile_mode_changed.emit(bool(enabled))
            return
        self._image_view.set_profile_mode(enabled)

    def sample_profile_from_image(
        self, ix0: float, iy0: float, ix1: float, iy1: float
    ) -> None:
        """Compute a cross-section from overview image pixel coords (embedded host)."""
        ox, oy = self._image_view._origin
        sx, sy = self._image_view._image_scale
        self._on_profile_drawn(
            ox + ix0 * sx, oy + iy0 * sy,
            ox + ix1 * sx, oy + iy1 * sy,
        )

    def sample_value_at_image(self, ix: float, iy: float) -> float | None:
        """Return the raster value at overview image pixel ``(ix, iy)``, or None."""
        import numpy as np

        source = self._render_source
        if not source:
            return None
        array, nodata, _lut, _ramp = source
        if array is None or array.ndim < 2:
            return None
        col = int(ix)
        row = int(iy)
        h, w = int(array.shape[-2]), int(array.shape[-1])
        if not (0 <= row < h and 0 <= col < w):
            return None
        raw = array[0, row, col] if array.ndim == 3 else array[row, col]
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(val):
            return None
        if nodata is not None:
            try:
                if val == float(nodata):
                    return None
            except (TypeError, ValueError):
                pass
        return val

    def _on_profile_drawn(self, x0, y0, x1, y1) -> None:
        """Sample the loaded raster along the drawn line and chart it."""
        source = self._render_source
        if not source:
            return
        array, nodata, _lut, _ramp = source
        origin = self._image_view._origin
        scale = self._image_view._image_scale
        coeffs = _affine_coeffs(self._image_view._full_transform)
        distances, values = profile_samples(
            array, origin, scale, (x0, y0), (x1, y1), nodata, coeffs=coeffs
        )
        if distances.size == 0:
            return
        self._profile_values = (distances, values)
        self._profile_chart.set_profile(distances, values)
        self._profile_chart.show()
        summary = profile_summary(distances, values)
        if summary["z_min"] is None:
            self._info.setText(t("No valid data along the line"))
            self._profile_export.setEnabled(False)
            return
        self._profile_export.setEnabled(True)
        self._info.setText(
            t("{n} samples · distance {d} · z {a} – {b}").format(
                n=f"{summary['valid']:,}",
                d=f"{summary['length']:.1f}",
                a=f"{summary['z_min']:.2f}",
                b=f"{summary['z_max']:.2f}",
            )
        )

    def _save_profile_csv(self) -> None:
        """Write the current profile as a CSV the operator owns."""
        from lynceus.ui.dialogs import show_info, show_warning

        if not self._profile_values:
            return
        distances, values = self._profile_values
        folder = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        ) or str(Path.home())
        stem = Path(self._source_path).stem if self._source_path else "profile"
        suggestion = str(Path(folder) / f"{stem}_profile.csv")
        path, _selected = QFileDialog.getSaveFileName(
            self, t("Save profile CSV..."), suggestion, "*.csv"
        )
        if not path:
            return
        if Path(path).suffix.lower() != ".csv":
            path += ".csv"
        try:
            text = "\n".join(profile_csv_rows(distances, values)) + "\n"
            with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        except OSError as exc:
            show_warning(
                self,
                t("Save profile CSV..."),
                t("Could not save the profile to {path}: {exc}").format(
                    path=path, exc=exc),
            )
            return
        show_info(
            self, t("Save profile CSV..."),
            t("Profile saved to {path}").format(path=path),
        )

    def _on_mouse_moved(self, x: float, y: float, value: float) -> None:
        import math

        if value == self._image_view._nodata or (
            isinstance(value, float) and math.isnan(value)
        ):
            self._info.setText(t("x {x}  y {y}").format(x=f"{x:.2f}", y=f"{y:.2f}"))
        else:
            self._info.setText(
                t("x {x}  y {y}  value {v}").format(
                    x=f"{x:.2f}", y=f"{y:.2f}", v=f"{value:.2f}"
                )
            )


# The registry uses the PortType VALUES of the domain (single contract)
_RASTER_KINDS = (
    "raster",
    "imagery",
)
for _kind in _RASTER_KINDS:
    register(_kind, Raster2DViewer)