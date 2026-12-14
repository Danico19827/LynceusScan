# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Native Qt/OpenGL 3D viewer for point-cloud products.

Loads data in a worker thread, applies a bounded spatial budget, and renders
with a single OpenGL draw call. It provides an orbital camera, axes, grid, and
RGB/classification/elevation color modes.

Tiles are shown with their buffers to avoid visual gaps; the export node is
responsible for removing overlap from final products.
"""

import logging
import math

import numpy as np
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_LEQUAL,
    GL_LINES,
    GL_POINTS,
    GL_RENDERER,
    GL_UNSIGNED_BYTE,
    GL_VENDOR,
    glClear,
    glClearColor,
    glDepthFunc,
    glDrawArrays,
    glEnable,
    glGetError,
    glGetString,
    glPointSize,
    glUniform1f,
    glUniform1fv,
    glUniform1i,
    glViewport,
)

from PySide6.QtCore import QPoint, QPointF, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFontMetrics,
    QIcon,
    QImage,
    QMatrix4x4,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QSurfaceFormat,
    QVector3D,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from lynceus.plugins.locale import t
from lynceus.ui.translate import language_changed
from lynceus.ui.viewers.base import (
    SNAPSHOT_SCALE,
    BaseViewer,
    viewer_title,
    widget_image,
)
from lynceus.ui.viewers.palette import elevation_colors
from lynceus.ui.viewers.registry import register

from lynceus.ui.viewers.point_cloud_loader import (
    BACKGROUND,
    CLASS_COLORS as CLASS_COLORS,
    CLASS_NAMES as CLASS_NAMES,
    CROSS_SECTION_DOTS_MAX,
    GRID_COLOR,
    INTEGRATED_AUTO_POINT_CAP as INTEGRATED_AUTO_POINT_CAP,
    MAX_DISPLAY_POINT_BUDGET as MAX_DISPLAY_POINT_BUDGET,
    MIN_DISPLAY_POINT_BUDGET as MIN_DISPLAY_POINT_BUDGET,
    _auto_point_budget as _auto_point_budget,
    _bounded_sample_merge as _bounded_sample_merge,
    _CLASS_COLOR_LUT as _CLASS_COLOR_LUT,
    _interleaved_points as _interleaved_points,
    _localize_coordinates as _localize_coordinates,
    _PointCloudLoader,
    _shuffled_order,
    class_display_name as class_display_name,
    classification_colors,
    classify_gpu as classify_gpu,
    cross_section,
    cross_section_stats,
    elevation_labels,
    filter_points_by_class as filter_points_by_class,
    find_cached_preview as find_cached_preview,
    legend_entries,
    load_preview_cache as load_preview_cache,
    note_gpu_renderer,
    preview_cache_dir as preview_cache_dir,
    preview_cache_name as preview_cache_name,
    reservoir_downsample as reservoir_downsample,
    save_preview_cache as save_preview_cache,
    scene_stats,
    section_extent,
    stats_chip_lines,
)

logger = logging.getLogger(__name__)


def _legend_position(view_w: int, legend_w: int, margin: int = 8):
    """Top-right corner for the floating legend (pure helper, tested)."""
    return QPoint(max(0, view_w - legend_w - margin), margin)


def elevation_ramp_image(width: int = 12, height: int = 120) -> QImage:
    """Vertical elevation ramp matching the point colors (top = highest)."""
    steps = np.linspace(1.0, 0.0, height, dtype=np.float32)
    colors = (elevation_colors(steps) * 255.0).astype(np.uint8)
    rgb = np.ascontiguousarray(np.repeat(colors[:, None, :], width, axis=1))
    return QImage(
        rgb.data, width, height, rgb.strides[0],
        QImage.Format.Format_RGB888,
    ).copy()


def class_swatch_icon(rgb, size: int = 12, dim: bool = False) -> QIcon:
    """Solid-color swatch for a class row; dimmed when the class is off."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    color = QColor(int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))
    if dim:
        color.setAlpha(90)
    painter = QPainter(pixmap)
    painter.fillRect(pixmap.rect(), color)
    painter.end()
    return QIcon(pixmap)


class _SectionChart(QWidget):
    """Vertical cross-section scatter (distance vs height), class-colored.

    Presentation only: the panel feeds it points already sliced by
    ``cross_section``; painting groups them by class so a whole section
    costs one draw call per class instead of one per point.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pointCloudSectionChart")
        self.setFixedHeight(150)
        self._groups: list[tuple[tuple[int, int, int], np.ndarray, np.ndarray]] = []
        self._has_points = False
        self._span = 0.0

    def set_section(
        self,
        along: np.ndarray,
        z: np.ndarray,
        classes: np.ndarray | None,
    ) -> None:
        self._groups = []
        self._has_points = bool(along.size)
        if not self._has_points:
            self._span = 0.0
            self.update()
            return
        count = int(along.size)
        if count > CROSS_SECTION_DOTS_MAX:
            stride = int(np.ceil(count / CROSS_SECTION_DOTS_MAX))
            along = along[::stride]
            z = z[::stride]
            classes = classes[::stride] if classes is not None else None
        self._span = float(along.max() - along.min()) if along.size else 0.0
        if classes is None:
            self._groups.append(((176, 183, 198), along, z))
        else:
            codes = np.asarray(classes).astype(np.int64)
            colors = classification_colors(codes)
            for code in np.unique(codes):
                picked = codes == code
                rgb = colors[picked][0]
                self._groups.append((
                    (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)),
                    along[picked], z[picked],
                ))
        self.update()

    def paintEvent(self, event) -> None:
        from lynceus.ui.branding import THEME_COLORS

        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(THEME_COLORS["surface"]))
        painter.setPen(QPen(QColor(THEME_COLORS["border"]), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if not self._has_points:
            painter.setPen(QColor(THEME_COLORS["muted"]))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter,
                t("No points in the section"),
            )
            painter.end()
            return
        left, right, top, bottom = 46, 10, 8, 16
        width = max(1, self.width() - left - right)
        height = max(1, self.height() - top - bottom)
        z_min = min(float(group[2].min()) for group in self._groups)
        z_max = max(float(group[2].max()) for group in self._groups)
        z_span = (z_max - z_min) or 1.0
        x_span = self._span or 1.0
        x_origin = min(float(group[1].min()) for group in self._groups)
        for color, along, z in self._groups:
            xs = left + (along - x_origin) / x_span * width
            ys = top + (z_max - z) / z_span * height
            points = QPolygonF([QPointF(float(x), float(y))
                                for x, y in zip(xs, ys, strict=False)])
            pen = QPen(QColor(*color), 2.0)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPoints(points)
        metrics = QFontMetrics(self.font())
        painter.setPen(QColor(THEME_COLORS["muted"]))
        painter.drawText(left - 4 - metrics.horizontalAdvance(f"{z_max:.2f}"),
                         top + metrics.ascent(), f"{z_max:.2f}")
        painter.drawText(left - 4 - metrics.horizontalAdvance(f"{z_min:.2f}"),
                         top + height, f"{z_min:.2f}")
        end_text = f"{self._span:.1f}"
        painter.drawText(
            left + width - metrics.horizontalAdvance(end_text),
            self.height() - 3, end_text,
        )
        painter.end()


POINT_VERTEX = """
#version 330 core
in vec3 aPos;
in vec4 aColor;
uniform mat4 uMVP;
uniform float uPointSize;
uniform int uColorIsByte;
uniform int uClassFilterOn;
uniform float uClassVisible[256];
out vec3 vColor;
void main() {
    if (uClassFilterOn != 0 && uColorIsByte != 0 && uClassVisible[int(aColor.a * 255.0 + 0.5)] < 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        vColor = vec3(0.0);
        return;
    }
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = uPointSize;
    vColor = aColor.rgb;
}
"""

LINE_VERTEX = """
#version 330 core
in vec3 aPos;
in vec3 aColor;
uniform mat4 uMVP;
out vec3 vColor;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    vColor = aColor;
}
"""

COLOR_FRAGMENT = """
#version 330 core
in vec3 vColor;
out vec4 fragColor;
void main() {
    fragColor = vec4(vColor, 1.0);
}
"""


class _LassoOverlay(QWidget):
    """Mouse-passthrough overlay painting the live screen-space lasso & measure."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self._pts: list[QPointF] = []
        self._shape_kind: str = "lasso"
        self._measure_pts: list[QPointF] = []
        self._measure_label: str = ""
        self._saved_polys: list[tuple[QPolygonF, QColor, Qt.PenStyle, str]] = []
        self._saved_lines: list[tuple[QPointF, QPointF, QColor, Qt.PenStyle]] = []
        self._saved_tags: list[tuple[QPointF, QColor, str]] = []

    def set_points(self, pts: list[QPointF], shape: str = "lasso") -> None:
        self._pts = list(pts)
        self._shape_kind = shape or "lasso"
        self.update()

    def set_measure(self, pts: list[QPointF], label: str = "") -> None:
        self._measure_pts = list(pts)
        self._measure_label = str(label or "")
        self.update()

    def set_saved_overlays(
        self,
        polys: list[tuple[QPolygonF, QColor, Qt.PenStyle, str]],
        lines: list[tuple[QPointF, QPointF, QColor, Qt.PenStyle]],
        tags: list[tuple[QPointF, QColor, str]],
    ) -> None:
        self._saved_polys = polys
        self._saved_lines = lines
        self._saved_tags = tags
        self.update()

    def has_content(self) -> bool:
        return bool(
            len(self._pts) >= 2
            or self._measure_pts
            or self._saved_polys
            or self._saved_lines
            or self._saved_tags
        )

    def paintEvent(self, _event) -> None:
        if not self.has_content():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for poly, color, style, _label in self._saved_polys:
            fill = QColor(color)
            fill.setAlpha(28)
            pen = QPen(color, 1.6, style)
            painter.setBrush(fill)
            painter.setPen(pen)
            painter.drawPolygon(poly)
        for p0, p1, color, style in self._saved_lines:
            painter.setPen(QPen(color, 1.8, style))
            painter.drawLine(p0, p1)
        for anchor, color, text in self._saved_tags:
            if not text:
                continue
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text) + 10
            th = fm.height() + 4
            rect = QRectF(anchor.x() - tw * 0.5, anchor.y() - th * 0.5, tw, th)
            painter.setPen(QPen(color, 1.0))
            painter.setBrush(QColor(18, 20, 24, 210))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        if len(self._pts) >= 2:
            painter.setBrush(QColor(56, 189, 248, 45))
            painter.setPen(QPen(QColor(56, 189, 248, 230), 2.0))
            if self._shape_kind == "rect":
                painter.drawRect(QRectF(self._pts[0], self._pts[-1]).normalized())
            elif self._shape_kind == "circle":
                c = self._pts[0]
                d = self._pts[-1] - c
                r = math.hypot(d.x(), d.y())
                painter.drawEllipse(c, r, r)
            else:
                painter.drawPolygon(QPolygonF(self._pts))
        if self._measure_pts:
            pen = QPen(QColor(251, 191, 36, 240), 2.2)
            painter.setPen(pen)
            painter.setBrush(QColor(251, 191, 36, 240))
            if len(self._measure_pts) >= 2:
                painter.drawLine(self._measure_pts[0], self._measure_pts[1])
            for pt in self._measure_pts[:2]:
                painter.drawEllipse(pt, 4.5, 4.5)
            if self._measure_label:
                anchor = self._measure_pts[-1]
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(self._measure_label) + 14
                th = fm.height() + 8
                bx = min(max(8.0, anchor.x() + 10.0), max(8.0, self.width() - tw - 8.0))
                by = min(max(8.0, anchor.y() - th - 6.0), max(8.0, self.height() - th - 8.0))
                rect = QRectF(bx, by, tw, th)
                painter.setPen(QPen(QColor(251, 191, 36, 190), 1.0))
                painter.setBrush(QColor(18, 20, 24, 225))
                painter.drawRoundedRect(rect, 5.0, 5.0)
                painter.setPen(QColor(254, 243, 199))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._measure_label)
        painter.end()


class _GLView(QOpenGLWidget):
    upload_requested = Signal()
    points_uploaded = Signal(int)
    upload_failed = Signal(str)
    # Floats, not ints: byte counts past 2 GiB overflow shiboken's C int
    # conversion at emit time (exact up to 2**53, plenty for buffers).
    upload_progress = Signal(float, float)
    render_failed = Signal(str)
    lasso_completed = Signal(object)
    measure_picked = Signal(object)
    camera_changed = Signal()
    upload_chunk_bytes = 8 * 1024 * 1024
    lod_target_points = 500_000
    # One QOpenGLBuffer.allocate() takes a C int: anything past 2 GiB
    # raises OverflowError in the binding, and several integrated drivers
    # further cap single allocations around 256-512 MB. Point data is
    # striped over several buffers of at most this many points
    # (10M x 16 B = 160 MB), so dense clouds upload anywhere.
    vbo_split_points = 10_000_000

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        fmt = QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        self.setFormat(fmt)

        # Orbital camera state.
        self._yaw = -45.0
        self._pitch = 30.0
        self._distance = 10.0
        self._target = QVector3D(0.0, 0.0, 0.0)
        self._fov = 45.0
        self._bg_rgb = BACKGROUND
        self._show_axes = True

        # data
        self._source_positions: np.ndarray | None = None
        self._source_rgb: np.ndarray | None = None
        self._source_classes: np.ndarray | None = None
        self._positions: np.ndarray | None = None
        self._rgb: np.ndarray | None = None
        self._classes: np.ndarray | None = None
        self._color_mode = "elevation"  # rgb | classification | elevation | single
        self._density = 100
        self._point_size = 3.0
        self._display_order: np.ndarray | None = None
        self._display_count = 0
        self._upload_timer = QTimer(self)
        self._upload_timer.setInterval(1)
        self._upload_timer.timeout.connect(self._upload_next_points_chunk)
        # Active class codes for classification-mode filtering.
        self._class_lut = np.ones(256, dtype=np.float32)
        self._class_filter_on = 0
        self._gl_checked_once = False
        self._loc_pos_p = -1
        self._loc_color_p = -1
        self._loc_pos_l = -1
        self._loc_color_l = -1
        self._loc_class_filter_on = -1
        self._loc_class_visible = -1
        self._loc_color_is_byte = -1
        self._points_is_rgba8 = True
        self._lasso_mode = False
        self._draw_tool = "orbit"
        self._measure_mode = False
        self._lasso_pts: list[QPointF] = []
        self._lasso_overlay = _LassoOverlay(self)
        self._lasso_overlay.hide()
        self._active_class_codes: frozenset[int] | None = None
        self._upload_total_bytes = 0
        self._upload_done_bytes = 0

        # GL resources
        self._points_program: QOpenGLShaderProgram | None = None
        self._lines_program: QOpenGLShaderProgram | None = None
        self._loc_mvp_p = -1
        self._loc_size_p = -1
        self._loc_mvp_l = -1
        self._lines_vbo: QOpenGLBuffer | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        # Displayed point stripes: [(buffer, row count)], each buffer
        # under 2 GiB (see vbo_split_points). In-flight upload pieces live
        # in _upload_*; retired buffers wait here for a current context.
        self._points_vbos: list = []
        self._upload_pieces: list[np.ndarray] = []
        self._upload_piece = 0
        self._upload_written = 0
        self._upload_vbo: QOpenGLBuffer | None = None
        self._staged_vbos: list = []
        self._retired_vbos: list[QOpenGLBuffer] = []
        self._upload_count = 0
        # First render/upload failure latches here: paintGL returns early
        # afterwards instead of raising once per frame (PySide aborts on
        # repeated exceptions inside paint/event overrides).
        self._render_broken: str | None = None
        self._points_count = 0
        self._lines_count = 0

        # Interaction state.
        self._last_mouse = QPoint()
        self._drag_mode = None  # None | "orbit" | "pan"

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def set_points(
        self,
        positions: np.ndarray,
        rgb: np.ndarray | None,
        classes: np.ndarray | None = None,
        display_order: np.ndarray | None = None,
        color_mode: str | None = None,
    ) -> None:
        self._source_positions = positions
        self._source_rgb = rgb
        self._source_classes = classes
        self._density = 100
        self._display_order = display_order
        if color_mode is not None:
            self._color_mode = color_mode
        self._refresh_display(reset_view=True)
        self.upload_requested.emit()

    def set_extra_scalars(self, scalars: dict[str, np.ndarray] | None) -> None:
        self._source_scalars = dict(scalars or {})

    def set_color_mode(self, mode: str) -> None:
        if mode == "rgb" and self._source_rgb is None:
            mode = "elevation"
        if mode == "classification" and self._source_classes is None:
            mode = "elevation"
        self._color_mode = mode
        self.upload_requested.emit()

    def set_active_classes(self, codes: frozenset[int] | None) -> None:
        """Show only the given LAS class codes via shader LUT (0 ms, no re-upload)."""
        if codes == self._active_class_codes:
            return
        self._active_class_codes = codes
        if codes is None:
            self._class_filter_on = 0
            self._class_lut.fill(1.0)
        else:
            self._class_filter_on = 1
            self._class_lut.fill(0.0)
            for code in codes:
                ic = int(code)
                if 0 <= ic <= 255:
                    self._class_lut[ic] = 1.0
        self.update()

    def active_class_codes(self) -> frozenset[int] | None:
        return self._active_class_codes

    def set_density(self, percent: int) -> None:
        self._density = max(10, min(100, int(percent)))
        self._refresh_display(reset_view=False)

    def set_point_size(self, size: int) -> None:
        self._point_size = max(1.0, min(12.0, float(size)))
        self.update()

    def _refresh_display(self, reset_view: bool) -> None:
        if self._source_positions is None:
            return
        source_count = self._source_positions.shape[0]
        self._display_count = max(1, int(source_count * self._density / 100))
        self._positions = self._source_positions
        self._rgb = self._source_rgb
        self._classes = self._source_classes
        if reset_view:
            self._fit_to_data()
        if self._points_program is not None:
            self.upload_requested.emit()
            if reset_view:
                self._upload_axes()
        self.update()

    def point_count(self) -> int:
        return self._display_count

    def source_point_count(self) -> int:
        """Points in the loaded cloud, before any class filter or density."""
        if self._source_positions is None:
            return 0
        return int(self._source_positions.shape[0])

    def color_mode(self) -> str:
        return self._color_mode

    def density(self) -> int:
        return self._density

    # ------------------------------------------------------------------
    # OpenGL
    # ------------------------------------------------------------------

    def initializeGL(self) -> None:
        self._vao = QOpenGLVertexArrayObject(self)
        self._vao.create()
        self._vao.bind()

        # Nearest-point-wins: without the depth test the paint order decides
        # (the reference grid landed on top of the cloud and read as seams,
        # and far points overwrote near ones).
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)

        self._points_program = self._make_program(POINT_VERTEX)
        self._lines_program = self._make_program(LINE_VERTEX)

        # uniform & attribute locations cached once (no per-frame driver lookups)
        self._loc_mvp_p = self._points_program.uniformLocation("uMVP")
        self._loc_size_p = self._points_program.uniformLocation("uPointSize")
        self._loc_color_is_byte = self._points_program.uniformLocation("uColorIsByte")
        self._loc_class_filter_on = self._points_program.uniformLocation("uClassFilterOn")
        self._loc_class_visible = self._points_program.uniformLocation("uClassVisible")
        self._loc_pos_p = self._points_program.attributeLocation("aPos")
        self._loc_color_p = self._points_program.attributeLocation("aColor")
        self._loc_mvp_l = self._lines_program.uniformLocation("uMVP")
        self._loc_pos_l = self._lines_program.attributeLocation("aPos")
        self._loc_color_l = self._lines_program.attributeLocation("aColor")
        self._gl_checked_once = False
        self._check_programs()
        try:
            note_gpu_renderer(glGetString(GL_VENDOR),
                              glGetString(GL_RENDERER))
        except Exception:
            pass

        self._lines_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._lines_vbo.create()

        # A recreated context invalidates every buffer handle: drop them
        # (numpy pieces survive, so a pending upload simply restarts).
        self._points_vbos = []
        self._upload_vbo = None
        self._staged_vbos = []
        self._retired_vbos = []
        self._points_count = 0
        if self._upload_pieces:
            self._upload_piece = 0
            self._upload_written = 0

        self._upload_axes()
        if self._upload_pieces:
            self._upload_timer.start()

    def _check_programs(self) -> None:
        """Fail loud once when the driver rejects our shaders.

        A dead program yields attribute location -1, and every later
        setAttributeBuffer then poisons the GL error flag — surfacing as
        an inscrutable error at the next checked call, once per frame.
        """
        problems = []
        for program in (self._points_program, self._lines_program):
            if program is None or not program.isLinked():
                problems.append(
                    str(program.log()) if program is not None else "null"
                )
                continue
            for name in ("aPos", "aColor"):
                if program.attributeLocation(name) < 0:
                    problems.append(f"missing attribute {name}")
        if problems:
            self._fail_render_once(
                "GPU shaders rejected by the driver: "
                + " / ".join(problems)
            )

    def _make_program(self, vertex: str) -> QOpenGLShaderProgram:
        program = QOpenGLShaderProgram(self)
        if not program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Vertex, vertex
        ):
            logger.error("GL VERTEX ERROR: %s", program.log())
        if not program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, COLOR_FRAGMENT
        ):
            logger.error("GL FRAGMENT ERROR: %s", program.log())
        if not program.link():
            logger.error("GL LINK ERROR: %s", program.log())
        return program

    @staticmethod
    def _split_pieces(data: np.ndarray, max_points: int) -> list[np.ndarray]:
        """Row views over point data, each under the VBO byte ceiling."""
        total = data.shape[0]
        step = max(1, int(max_points))
        return [data[start:start + step] for start in range(0, total, step)]

    def queue_points_upload(self, data: np.ndarray, point_count: int) -> None:
        self._retire_point_buffers()
        self._points_is_rgba8 = int(data.strides[0]) == 16
        self._upload_pieces = self._split_pieces(data, self.vbo_split_points)
        self._upload_piece = 0
        self._upload_written = 0
        self._upload_vbo = None
        self._staged_vbos = []
        self._upload_count = point_count
        self._upload_total_bytes = int(data.nbytes)
        self._upload_done_bytes = 0
        self._points_count = 0
        if self.isValid():
            self._upload_timer.start()
        self.update()

    def cancel_pending_points_upload(self) -> None:
        self._upload_pieces = []
        self._upload_piece = 0
        self._upload_written = 0
        self._upload_done_bytes = 0
        self._upload_vbo = None
        self._staged_vbos = []
        self._points_count = 0

    def _retire_point_buffers(self) -> None:
        """Park displayed/in-flight buffers for destruction on a live context.

        queue() runs on the GUI thread without a current context, so GL
        handles are only destroyed inside the upload tick (or initializeGL).
        """
        self._retired_vbos.extend(
            vbo for vbo, _count in self._points_vbos)
        self._points_vbos = []
        if self._upload_vbo is not None:
            self._retired_vbos.append(self._upload_vbo)
            self._upload_vbo = None
        for vbo, _count in self._staged_vbos:
            self._retired_vbos.append(vbo)
        self._staged_vbos = []

    def _destroy_retired(self) -> None:
        while self._retired_vbos:
            vbo = self._retired_vbos.pop()
            try:
                vbo.destroy()
            except Exception:
                pass

    def _upload_pending_points(self) -> bool:
        if self._upload_piece >= len(self._upload_pieces):
            return False
        data = self._upload_pieces[self._upload_piece]
        if self._upload_vbo is None:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            # Piece bytes stay under 2 GiB by construction: allocate() and
            # write() take C ints and overflow past INT_MAX.
            vbo.allocate(int(data.nbytes))
            vbo.release()
            self._upload_vbo = vbo
            self._upload_written = 0

        bytes_per_point = int(data.strides[0])
        points_per_chunk = max(1, self.upload_chunk_bytes // bytes_per_point)
        start = self._upload_written // bytes_per_point
        end = min(data.shape[0], start + points_per_chunk)
        chunk_arr = np.ascontiguousarray(data[start:end])
        chunk_bytes = chunk_arr.nbytes

        vbo = self._upload_vbo
        assert vbo is not None
        vbo.bind()
        vbo.write(int(start * bytes_per_point), memoryview(chunk_arr), int(chunk_bytes))
        vbo.release()
        self._upload_written = end * bytes_per_point

        if end >= data.shape[0]:
            self._staged_vbos.append((vbo, int(data.shape[0])))
            self._upload_done_bytes += int(data.nbytes)
            self._upload_vbo = None
            self._upload_piece += 1

        if self._upload_piece >= len(self._upload_pieces):
            self._points_vbos = self._staged_vbos
            self._staged_vbos = []
            self._upload_pieces = []
            self._points_count = self._upload_count
            self.points_uploaded.emit(self._points_count)
            return False

        return True

    def _upload_next_points_chunk(self) -> None:
        if not self._upload_pieces:
            self._upload_timer.stop()
            return
        if not self.isValid():
            return
        self.makeCurrent()
        try:
            self._destroy_retired()
            try:
                self._upload_pending_points()
            except Exception as exc:
                # Fail loud once (stale timer retries spammed the console
                # with one traceback per tick).
                self._upload_timer.stop()
                self._upload_pieces = []
                self._upload_piece = 0
                self._upload_written = 0
                self._upload_vbo = None
                self._staged_vbos = []
                self.upload_failed.emit(str(exc))
            else:
                if not self._upload_pieces:
                    # Just finished: points_uploaded is already queued with
                    # the final count, so no trailing progress emission.
                    pass
                else:
                    done = self._upload_done_bytes + self._upload_written
                    try:
                        self.upload_progress.emit(done, self._upload_total_bytes)
                    except Exception:
                        pass
        finally:
            self.doneCurrent()
        self.update()
        if not self._upload_pieces:
            self._upload_timer.stop()

    def _upload_axes(self) -> None:
        if self._lines_vbo is None or self._positions is None:
            return
        positions = self._positions
        min_pt = positions.min(axis=0)
        max_pt = positions.max(axis=0)
        radius = float(np.max(max_pt - min_pt)) or 1.0
        length = radius * 0.8
        origin = min_pt
        axis_colors = {
            "x": (0.80, 0.25, 0.25),
            "y": (0.25, 0.75, 0.30),
            "z": (0.25, 0.45, 0.90),
        }
        lines: list[np.ndarray] = []
        for axis in ("x", "y", "z"):
            end = origin.copy()
            end[{"x": 0, "y": 1, "z": 2}[axis]] += length
            lines.append(
                np.array(
                    [origin, end], dtype=np.float32
                )
            )
            # Vertex colors are assigned when the line buffer is interleaved.
        grid_min = min_pt + (max_pt - min_pt) * 0.15
        grid_max = max_pt - (max_pt - min_pt) * 0.15
        # Half a metre under the lowest point: with the depth test the grid is
        # occluded by the cloud anyway, and the drop keeps coplanar points
        # from z-fighting the floor lines.
        z_floor = float(min_pt[2]) - max(
            0.5, 0.02 * float(max_pt[2] - min_pt[2])
        )
        steps = 6
        for i in range(steps + 1):
            t = i / steps
            x = grid_min[0] + (grid_max[0] - grid_min[0]) * t
            y = grid_min[1] + (grid_max[1] - grid_min[1]) * t
            lines.append(
                np.array(
                    [[x, grid_min[1], z_floor], [x, grid_max[1], z_floor]],
                    dtype=np.float32,
                )
            )
            lines.append(
                np.array(
                    [[grid_min[0], y, z_floor], [grid_max[0], y, z_floor]],
                    dtype=np.float32,
                )
            )

        positions_all = np.concatenate(lines)
        colors_all = np.full((positions_all.shape[0], 3), GRID_COLOR, dtype=np.float32)
        # Axis colors occupy the first three lines (two vertices each).
        for i, axis in enumerate(("x", "y", "z")):
            colors_all[i * 2] = axis_colors[axis]
            colors_all[i * 2 + 1] = axis_colors[axis]
        interleaved = np.hstack([positions_all, colors_all]).astype(np.float32)
        self._lines_count = interleaved.shape[0]
        self._lines_vbo.bind()
        self._lines_vbo.allocate(interleaved.tobytes(), interleaved.nbytes)
        self._lines_vbo.release()

    def _bind_attributes(self, program: QOpenGLShaderProgram, vbo: QOpenGLBuffer) -> None:
        stride = 6 * 4
        pos_loc = self._loc_pos_l
        color_loc = self._loc_color_l
        vbo.bind()
        program.enableAttributeArray(pos_loc)
        program.setAttributeBuffer(pos_loc, GL_FLOAT, 0, 3, stride)
        program.enableAttributeArray(color_loc)
        program.setAttributeBuffer(color_loc, GL_FLOAT, 12, 3, stride)
        vbo.release()

    def _bind_point_attributes(self, program: QOpenGLShaderProgram, vbo: QOpenGLBuffer) -> None:
        vbo.bind()
        if self._points_is_rgba8:
            # 16 B/pt: float32[3] pos (offset 0) + uint8[4] rgb+class (offset 12).
            program.enableAttributeArray(self._loc_pos_p)
            program.setAttributeBuffer(self._loc_pos_p, GL_FLOAT, 0, 3, 16)
            program.enableAttributeArray(self._loc_color_p)
            program.setAttributeBuffer(self._loc_color_p, GL_UNSIGNED_BYTE, 12, 4, 16)
        else:
            # Legacy 24 B/pt: float32[3] pos + float32[3] rgb.
            program.enableAttributeArray(self._loc_pos_p)
            program.setAttributeBuffer(self._loc_pos_p, GL_FLOAT, 0, 3, 24)
            program.enableAttributeArray(self._loc_color_p)
            program.setAttributeBuffer(self._loc_color_p, GL_FLOAT, 12, 3, 24)
        vbo.release()

    def _fail_render_once(self, message: str) -> None:
        """Latch the first render pathology: one signal, then silence."""
        if self._render_broken is None:
            self._render_broken = str(message)
            try:
                self.render_failed.emit(self._render_broken)
            except Exception:
                pass

    def paintGL(self) -> None:
        if self._render_broken is not None:
            return
        try:
            self._paintGL_guarded()
        except Exception as exc:
            self._fail_render_once(f"{exc}")

    def _paintGL_guarded(self) -> None:
        import time

        started = time.perf_counter()
        # Drain pre-existing flags once on the first frame only; calling
        # glGetError() every frame forces a CPU-GPU stall on Windows drivers.
        if not self._gl_checked_once:
            for _ in range(8):
                try:
                    if not glGetError():
                        break
                except Exception:
                    break
        if self._vao is not None:
            self._vao.bind()
        try:
            self._render_scene()
        finally:
            if self._vao is not None:
                self._vao.release()
            host = self.parent()
            sample = getattr(host, "_on_frame_sample", None)
            if callable(sample):
                try:
                    sample((time.perf_counter() - started) * 1000.0)
                except Exception:
                    pass

    def _render_scene(self) -> None:
        """Draw one frame into the current framebuffer (paint or capture)."""
        glClearColor(*self._bg_rgb, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        mvp = self._mvp()

        if (
            self._points_vbos
            and self._points_program is not None
        ):
            self._points_program.bind()
            self._points_program.setUniformValue(self._loc_mvp_p, mvp)
            glUniform1f(self._loc_size_p, float(self._point_size))
            if self._loc_color_is_byte >= 0:
                glUniform1i(self._loc_color_is_byte, 1 if self._points_is_rgba8 else 0)
            if self._loc_class_filter_on >= 0:
                glUniform1i(self._loc_class_filter_on, int(self._class_filter_on))
            if self._class_filter_on and self._loc_class_visible >= 0:
                glUniform1fv(self._loc_class_visible, 256, self._class_lut)
            glPointSize(float(self._point_size))
            # Dynamic orbit/pan LOD: draw a proportional subset while dragging
            # (points are shuffled), then snap to 100% on mouse release.
            lod_frac = 1.0
            if (
                self._drag_mode in ("orbit", "pan")
                and self._points_count > self.lod_target_points
            ):
                lod_frac = max(
                    0.25,
                    min(1.0, self.lod_target_points / float(self._points_count)),
                )
            for vbo, count in self._points_vbos:
                if vbo is None or not vbo.isCreated() or count <= 0:
                    continue
                draw_count = int(count) if lod_frac >= 0.999 else max(1, int(count * lod_frac))
                self._bind_point_attributes(self._points_program, vbo)
                glDrawArrays(GL_POINTS, 0, draw_count)

        if self._show_axes and self._lines_count and self._lines_program is not None:
            self._lines_program.bind()
            self._lines_program.setUniformValue(self._loc_mvp_l, mvp)
            self._bind_attributes(self._lines_program, self._lines_vbo)
            glDrawArrays(GL_LINES, 0, self._lines_count)
        if not self._gl_checked_once:
            self._gl_checked_once = True
            pending = glGetError()
            if pending:
                raise RuntimeError(f"GL error {pending:#x} after frame")

    def render_image(self, scale: float = SNAPSHOT_SCALE) -> QImage | None:
        """Re-render the current camera into an offscreen buffer.

        The scene is resolution independent, so asking for ``scale`` x is a
        real supersample of what the screen shows (one extra frame), never
        a magnified grab of the widget's framebuffer.
        """
        if not self.isValid() or self._render_broken is not None:
            return None
        if not self._points_vbos and not self._lines_count:
            return None
        width = max(1, int(round(self.width() * scale)))
        height = max(1, int(round(self.height() * scale)))
        self.makeCurrent()
        try:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(
                QOpenGLFramebufferObject.Attachment.Depth
            )
            fbo = QOpenGLFramebufferObject(width, height, fmt)
            if not fbo.bind():
                return None
            try:
                glViewport(0, 0, width, height)
                if self._vao is not None:
                    self._vao.bind()
                try:
                    self._render_scene()
                finally:
                    if self._vao is not None:
                        self._vao.release()
                image = fbo.toImage()
            finally:
                fbo.release()
                dpr = float(self.devicePixelRatioF() or 1.0)
                glViewport(
                    0, 0,
                    int(self.width() * dpr), int(self.height() * dpr),
                )
        finally:
            self.doneCurrent()
            self.update()
        return image

    # ------------------------------------------------------------------
    # Camera.
    # ------------------------------------------------------------------

    def _mvp(self) -> QMatrix4x4:
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        eye = self._target + QVector3D(
            math.cos(yaw) * math.cos(pitch) * self._distance,
            math.sin(yaw) * math.cos(pitch) * self._distance,
            math.sin(pitch) * self._distance,
        )
        view = QMatrix4x4()
        view.lookAt(eye, self._target, QVector3D(0.0, 0.0, 1.0))

        proj = QMatrix4x4()
        aspect = max(0.1, self.width() / max(1, self.height()))
        near = max(0.01, self._distance * 0.001)
        far = max(near * 2, self._distance * 100.0)
        proj.perspective(self._fov, aspect, near, far)
        return proj * view

    def _fit_to_data(self) -> None:
        if self._positions is None:
            return
        min_pt = self._positions.min(axis=0)
        max_pt = self._positions.max(axis=0)
        center = (min_pt + max_pt) / 2.0
        radius = float(np.max(max_pt - min_pt)) or 1.0
        self._target = QVector3D(float(center[0]), float(center[1]), float(center[2]))
        self._distance = radius / math.tan(math.radians(self._fov) / 2.0) * 1.3
        self._yaw = -45.0
        self._pitch = 30.0
        if self._lines_vbo is not None:
            self._upload_axes()
        self.update()

    def reset_view(self) -> None:
        self._fit_to_data()
        self.camera_changed.emit()

    def set_view_preset(self, preset: str) -> None:
        presets = {
            "iso": (-45.0, 30.0),
            "top": (-90.0, 89.0),
            "front": (-90.0, 0.0),
            "side": (0.0, 0.0),
        }
        if preset not in presets:
            return
        self._yaw, self._pitch = presets[preset]
        self.camera_changed.emit()
        self.update()

    def set_background_mode(self, mode: str) -> None:
        bg_modes = {
            "dark": BACKGROUND,
            "slate": (0.125, 0.157, 0.216),
            "light": (0.941, 0.929, 0.902),
        }
        if mode not in bg_modes:
            return
        self._bg_rgb = bg_modes[mode]
        self.update()

    def set_axes_visible(self, visible: bool) -> None:
        self._show_axes = bool(visible)
        self.update()

    # ------------------------------------------------------------------
    # Interaction.
    # ------------------------------------------------------------------

    def set_measure_mode(self, enabled: bool) -> None:
        self._measure_mode = bool(enabled)
        if self._measure_mode:
            self._lasso_mode = False
            self._lasso_pts.clear()
            self._lasso_overlay.set_points([])
            self._lasso_overlay.setGeometry(self.rect())
            self._lasso_overlay.show()
            self._lasso_overlay.raise_()
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self._lasso_overlay.set_measure([], "")
            if not self._lasso_mode:
                self._lasso_overlay.hide()
                self.unsetCursor()

    def project_point_to_screen(self, xyz_view: np.ndarray) -> QPointF | None:
        mvp = np.array(self._mvp().data(), dtype=np.float64).reshape(4, 4).T
        hom = np.array([xyz_view[0], xyz_view[1], xyz_view[2], 1.0], dtype=np.float64)
        clip = mvp @ hom
        if clip[3] <= 1e-6:
            return None
        ndc_x = clip[0] / clip[3]
        ndc_y = clip[1] / clip[3]
        sx = (ndc_x + 1.0) * 0.5 * max(1, self.width())
        sy = (1.0 - ndc_y) * 0.5 * max(1, self.height())
        return QPointF(sx, sy)

    def pick_nearest_point(self, screen_pos: QPointF, radius_px: float = 24.0) -> np.ndarray | None:
        pts = self._source_positions
        if pts is None or pts.shape[0] == 0:
            return None
        step = max(1, pts.shape[0] // 150_000)
        sample = pts[::step]
        mvp = np.array(self._mvp().data(), dtype=np.float64).reshape(4, 4).T
        hom = np.empty((sample.shape[0], 4), dtype=np.float64)
        hom[:, :3] = sample
        hom[:, 3] = 1.0
        clip = hom @ mvp.T
        w = clip[:, 3]
        valid = w > 1e-6
        if not np.any(valid):
            return None
        ndc_x = clip[valid, 0] / w[valid]
        ndc_y = clip[valid, 1] / w[valid]
        ndc_z = clip[valid, 2] / w[valid]
        in_view = (ndc_z >= -1.0) & (ndc_z <= 1.0)
        if not np.any(in_view):
            return None
        vw = max(1, self.width())
        vh = max(1, self.height())
        sx = (ndc_x[in_view] + 1.0) * 0.5 * vw
        sy = (1.0 - ndc_y[in_view]) * 0.5 * vh
        dist2 = (sx - screen_pos.x()) ** 2 + (sy - screen_pos.y()) ** 2
        best = int(np.argmin(dist2))
        if dist2[best] > radius_px * radius_px:
            return None
        cand = sample[valid][in_view][best]
        return np.asarray(cand, dtype=np.float64)

    def set_draw_tool(self, tool: str) -> None:
        kind = str(tool or "orbit").lower()
        if kind not in ("orbit", "lasso", "rect", "circle"):
            kind = "orbit"
        self._draw_tool = kind
        self._lasso_mode = kind != "orbit"
        if self._lasso_mode:
            self._measure_mode = False
        self._lasso_pts.clear()
        self._lasso_overlay.set_points([], kind)
        if self._lasso_mode:
            self._lasso_overlay.setGeometry(self.rect())
            self._lasso_overlay.show()
            self._lasso_overlay.raise_()
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            if not self._measure_mode:
                self._lasso_overlay.hide()
                self.unsetCursor()

    def set_lasso_mode(self, enabled: bool) -> None:
        self.set_draw_tool("lasso" if enabled else "orbit")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._lasso_overlay.setGeometry(self.rect())
        self.camera_changed.emit()

    def mousePressEvent(self, event) -> None:
        self._last_mouse = event.position().toPoint()
        if self._measure_mode and event.button() == Qt.MouseButton.LeftButton:
            picked = self.pick_nearest_point(event.position())
            if picked is not None:
                self.measure_picked.emit(picked)
            event.accept()
            return
        if self._lasso_mode and event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "lasso"
            self._lasso_pts = [event.position()]
            self._lasso_overlay.set_points(self._lasso_pts, self._draw_tool)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._drag_mode = "pan"
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_mode == "lasso":
            pt = event.position()
            if self._draw_tool in ("rect", "circle") and self._lasso_pts:
                self._lasso_pts = [self._lasso_pts[0], pt]
                self._lasso_overlay.set_points(self._lasso_pts, self._draw_tool)
            elif not self._lasso_pts or (pt - self._lasso_pts[-1]).manhattanLength() >= 4:
                self._lasso_pts.append(pt)
                self._lasso_overlay.set_points(self._lasso_pts, self._draw_tool)
            event.accept()
            return
        pos = event.position().toPoint()
        delta = pos - self._last_mouse
        self._last_mouse = pos
        if self._drag_mode == "orbit":
            self._yaw -= delta.x() * 0.3
            self._pitch = max(-89.0, min(89.0, self._pitch - delta.y() * 0.3))
            self.camera_changed.emit()
            self.update()
        elif self._drag_mode == "pan":
            yaw = math.radians(self._yaw)
            pitch = math.radians(self._pitch)
            forward = QVector3D(
                math.cos(yaw) * math.cos(pitch),
                math.sin(yaw) * math.cos(pitch),
                math.sin(pitch),
            )
            right = QVector3D.crossProduct(forward, QVector3D(0, 0, 1)).normalized()
            up = QVector3D.crossProduct(right, forward).normalized()
            factor = self._distance * 0.002
            self._target += right * (-delta.x() * factor) + up * (delta.y() * factor)
            self.camera_changed.emit()
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode == "lasso":
            pts = list(self._lasso_pts)
            shape = self._draw_tool
            self._lasso_pts.clear()
            self._lasso_overlay.set_points([], shape)
            self._drag_mode = None
            w = max(1, self.width())
            h = max(1, self.height())
            screen_poly: list[QPointF] = []
            if shape == "rect" and len(pts) >= 2:
                r = QRectF(pts[0], pts[-1]).normalized()
                if r.width() >= 2.0 and r.height() >= 2.0:
                    screen_poly = [r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()]
            elif shape == "circle" and len(pts) >= 2:
                c = pts[0]
                d = pts[-1] - c
                rad = math.hypot(d.x(), d.y())
                if rad >= 2.0:
                    screen_poly = [
                        QPointF(
                            c.x() + rad * math.cos(2.0 * math.pi * i / 36.0),
                            c.y() + rad * math.sin(2.0 * math.pi * i / 36.0),
                        )
                        for i in range(36)
                    ]
            elif len(pts) >= 3:
                screen_poly = pts
            if len(screen_poly) >= 3:
                poly_ndc = [
                    [2.0 * p.x() / w - 1.0, 1.0 - 2.0 * p.y() / h] for p in screen_poly
                ]
                mvp = np.array(self._mvp().data(), dtype=np.float64).reshape(4, 4).T
                self.lasso_completed.emit((poly_ndc, mvp))
            event.accept()
            return
        was_dragging = self._drag_mode in ("orbit", "pan")
        self._drag_mode = None
        if was_dragging and self._points_count > self.lod_target_points:
            self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self._fit_to_data()
        event.accept()

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        self._distance = max(0.01, self._distance * (0.85 ** steps))
        self.camera_changed.emit()
        self.update()
        event.accept()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_C:
            order = ["rgb", "classification", "elevation", "single"]
            if self._rgb is None and self._color_mode == "rgb":
                self._color_mode = "elevation"
            elif self._classes is None and self._color_mode == "classification":
                self._color_mode = "elevation"
            else:
                index = order.index(self._color_mode)
                self._color_mode = order[(index + 1) % len(order)]
            self.upload_requested.emit()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._point_size = min(30.0, self._point_size + 1.0)
            self.update()
        elif key == Qt.Key.Key_Minus:
            self._point_size = max(1.0, self._point_size - 1.0)
            self.update()
        elif key == Qt.Key.Key_F:
            self._fit_to_data()
        elif key == Qt.Key.Key_R:
            self.reset_view()
        else:
            super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------
class PointCloud3DViewer(BaseViewer):
    """3D point-cloud preview with background loading and orbital navigation."""

    load_progress = Signal(float, float)

    def __init__(self, kind: str, parent: QWidget | None = None, *, edit_mode: bool = False):
        super().__init__(kind, parent)
        self._edit_mode = bool(edit_mode)
        self._source_origin = np.zeros(3, dtype=np.float64)
        self._original_positions: np.ndarray | None = None
        self._original_rgb: np.ndarray | None = None
        self._original_classes: np.ndarray | None = None
        self._source_file: str | None = None
        self._edit_panel = None
        self._classify_button = None
        self.load_progress.connect(self._on_load_progress)
        control_bar = QWidget(self)
        control_bar.setObjectName("pointCloudControls")
        control_bar.setMinimumHeight(36)
        control_bar.setMaximumHeight(38)
        self._control_bar = control_bar
        controls = QHBoxLayout(control_bar)
        controls.setContentsMargins(10, 4, 10, 4)
        controls.setSpacing(8)

        def _add_sep() -> None:
            sep = QFrame(control_bar)
            sep.setObjectName("pointCloudSep")
            sep.setFrameShape(QFrame.Shape.VLine)
            sep.setFixedWidth(1)
            sep.setFixedHeight(18)
            controls.addWidget(sep)
        color_label = QLabel(t("Color"))
        color_label.setProperty("origText_en", "Color")
        controls.addWidget(color_label)
        self._color_combo = QComboBox(self)
        for index, (label, mode) in enumerate(
            (
                ("RGB", "rgb"),
                ("Classification", "classification"),
                ("Elevation", "elevation"),
                ("Single color", "single"),
            )
        ):
            self._color_combo.addItem(t(label), mode)
            self._color_combo.setProperty(f"origItem{index}_en", label)
        self._color_combo.setFixedWidth(112)
        self._color_combo.setMaximumHeight(24)
        self._color_combo.setProperty(
            "origTip_en",
            "Color points by RGB, LAS class, elevation, or one color",
        )
        self._color_combo.setToolTip(
            t("Color points by RGB, LAS class, elevation, or one color")
        )
        self._color_combo.currentIndexChanged.connect(self._on_color_changed)
        controls.addWidget(self._color_combo)

        # Classification filter: one compact popup button listing the LAS
        # classes present in the loaded cloud as checkbox rows (color swatch
        # + name), visible only in classification mode.
        self._class_button = QToolButton(self)
        self._class_button.setText(t("Classes"))
        self._class_button.setProperty("origText_en", "Classes")
        self._class_button.setToolTip(
            t("Show or hide LAS classes in the classification view")
        )
        self._class_button.setProperty(
            "origTip_en",
            "Show or hide LAS classes in the classification view",
        )
        self._class_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self._class_button.setMaximumHeight(24)
        self._class_menu = QMenu(self._class_button)
        self._class_menu.setObjectName("classMenu")
        self._class_button.setMenu(self._class_menu)
        self._class_button.setVisible(False)
        controls.addWidget(self._class_button)
        self._class_checks: dict[int, QCheckBox] = {}
        self._class_menu_codes: tuple[int, ...] = ()
        self._hidden_classes: set[int] = set()
        language_changed.connect(self._on_language_changed)
        self.setAcceptDrops(True)
        from PySide6.QtGui import QKeySequence, QShortcut

        self._shortcuts: list[QShortcut] = []
        for _seq, _fn in (
            ("R", lambda: self._gl.reset_view()),
            ("A", lambda: self._set_all_classes(True)),
            ("7", lambda: self._set_preset_view(0.0, -89.5)),
            ("1", lambda: self._set_preset_view(0.0, 0.0)),
            ("3", lambda: self._set_preset_view(90.0, 0.0)),
        ):
            _sc = QShortcut(QKeySequence(_seq), self)
            _sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            _sc.activated.connect(_fn)
            self._shortcuts.append(_sc)

        _add_sep()
        density_label = QLabel(t("Density"))
        density_label.setProperty("origText_en", "Density")
        controls.addWidget(density_label)
        self._density_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._density_slider.setRange(10, 100)
        self._density_slider.setValue(100)
        # Re-uploading a multi-million-point VBO is expensive. Apply density
        # once the handle is released instead of once per mouse pixel.
        self._density_slider.setTracking(False)
        self._density_slider.setFixedWidth(82)
        self._density_slider.setMaximumHeight(20)
        self._density_slider.setProperty(
            "origTip_en", "Percentage of the loaded points drawn"
        )
        self._density_slider.setToolTip(
            t("Percentage of the loaded points drawn")
        )
        self._density_slider.valueChanged.connect(self._on_density_changed)
        controls.addWidget(self._density_slider)
        self._density_label = QLabel("100%")
        controls.addWidget(self._density_label)

        size_label = QLabel(t("Size"))
        size_label.setProperty("origText_en", "Size")
        controls.addWidget(size_label)
        self._size_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._size_slider.setRange(1, 24)
        self._size_slider.setValue(3)
        self._size_slider.setFixedWidth(64)
        self._size_slider.setMaximumHeight(20)
        self._size_slider.setProperty("origTip_en", "OpenGL point size")
        self._size_slider.setToolTip(t("OpenGL point size"))
        self._size_slider.valueChanged.connect(self._on_size_changed)
        controls.addWidget(self._size_slider)
        _add_sep()
        # Cross-section tool: a vertical band through the cloud, charted
        # under the viewport. Toggling it only shows/hides the floating
        # panel; the viewport and the GL upload stay untouched.
        self._section_button = QToolButton(self)
        self._section_button.setText(t("Cross-section"))
        self._section_button.setProperty("origText_en", "Cross-section")
        self._section_button.setMinimumHeight(24)
        self._section_button.setCheckable(True)
        self._section_button.setToolTip(
            t("Chart a vertical slice of the visible cloud"))
        self._section_button.setProperty(
            "origTip_en", "Chart a vertical slice of the visible cloud")
        self._section_button.toggled.connect(self._on_section_toggled)
        controls.addWidget(self._section_button)

        self._view_button = QToolButton(self)
        self._view_button.setText(t("View"))
        self._view_button.setProperty("origText_en", "View")
        self._view_button.setMinimumHeight(24)
        self._view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._view_button.setToolTip(t("Camera angle presets and reset"))
        self._view_button.setProperty("origTip_en", "Camera angle presets and reset")
        self._view_menu = QMenu(self._view_button)
        for preset_key, preset_label in (
            ("iso", "Isometric"),
            ("top", "Top"),
            ("front", "Front"),
            ("side", "Side"),
        ):
            act = self._view_menu.addAction(t(preset_label))
            act.setProperty("origText_en", preset_label)
            act.triggered.connect(lambda _checked=False, p=preset_key: self._gl.set_view_preset(p))
        self._view_menu.addSeparator()
        reset_act = self._view_menu.addAction(t("Reset view"))
        reset_act.setProperty("origText_en", "Reset view")
        reset_act.triggered.connect(lambda _checked=False: self._gl.reset_view())
        self._view_button.setMenu(self._view_menu)
        controls.addWidget(self._view_button)

        self._bg_modes = ("dark", "slate", "light")
        self._bg_index = 0
        self._bg_button = QToolButton(self)
        self._bg_button.setText(t("Bg"))
        self._bg_button.setProperty("origText_en", "Bg")
        self._bg_button.setMinimumHeight(24)
        self._bg_button.setToolTip(t("Cycle viewport background (Dark / Slate / Light)"))
        self._bg_button.setProperty(
            "origTip_en", "Cycle viewport background (Dark / Slate / Light)"
        )
        self._bg_button.clicked.connect(self._cycle_background)
        controls.addWidget(self._bg_button)

        self._axes_button = QToolButton(self)
        self._axes_button.setText(t("Axes"))
        self._axes_button.setProperty("origText_en", "Axes")
        self._axes_button.setMinimumHeight(24)
        self._axes_button.setCheckable(True)
        self._axes_button.setChecked(True)
        self._axes_button.setToolTip(t("Show or hide 3D coordinate axes"))
        self._axes_button.setProperty("origTip_en", "Show or hide 3D coordinate axes")
        self._axes_button.toggled.connect(self._on_axes_toggled)
        controls.addWidget(self._axes_button)

        self._measure_button = QToolButton(self)
        self._measure_button.setText(t("Measure"))
        self._measure_button.setProperty("origText_en", "Measure")
        self._measure_button.setMinimumHeight(24)
        self._measure_button.setCheckable(True)
        self._measure_button.setToolTip(t("Click two points to measure 3D distance, ΔZ, and slope"))
        self._measure_button.toggled.connect(self._on_measure_toggled)
        controls.addWidget(self._measure_button)
        self._measure_world_pts: list[np.ndarray] = []

        controls.addStretch(1)
        self._loaded_label = QLabel("-- pts")
        self._loaded_label.setMinimumWidth(72)
        controls.addWidget(self._loaded_label)
        self.install_snapshot_button(controls)
        self.install_help_button(controls)

        self._layout.insertWidget(0, control_bar)
        self._gl = _GLView(self)
        self._gl.upload_requested.connect(self._request_gl_upload)
        self._gl.points_uploaded.connect(
            self._on_gl_uploaded, Qt.ConnectionType.QueuedConnection
        )
        self._gl.upload_failed.connect(
            self._on_gl_upload_failed, Qt.ConnectionType.QueuedConnection
        )
        self._gl.upload_progress.connect(
            self._on_gl_upload_progress, Qt.ConnectionType.QueuedConnection
        )
        self._frame_sample_at = 0.0
        self._gl.render_failed.connect(
            self._on_gl_render_failed, Qt.ConnectionType.QueuedConnection
        )
        self._gl.measure_picked.connect(self._on_measure_picked)
        self._gl.camera_changed.connect(self._on_camera_changed_overlays)
        self._layout.addWidget(self._gl)
        self._gl.hide()

        if self._edit_mode:
            from lynceus.ui.viewers.class_edit_panel import ClassEditPanel

            self._classify_button = QToolButton(self)
            self._classify_button.setText(t("Classify"))
            self._classify_button.setCheckable(True)
            self._classify_button.setChecked(True)
            self._classify_button.setMinimumHeight(24)
            self._classify_button.setToolTip(
                t("Show or hide the interactive classification panel")
            )
            self._classify_button.toggled.connect(self._on_classify_panel_toggled)
            controls.insertWidget(controls.count() - 3, self._classify_button)

            self._edit_panel = ClassEditPanel(self._gl)
            self._edit_panel.draw_tool_changed.connect(self._gl.set_draw_tool)
            self._edit_panel.rules_changed.connect(self._mark_edit_pending)
            self._edit_panel.crop_regions_changed.connect(self._mark_edit_pending)
            self._edit_panel.preview_requested.connect(self._apply_edit_rules)
            self._edit_panel.reset_preview_requested.connect(self._reset_edit_preview)
            self._edit_panel.add_box_requested.connect(self._on_add_box_rule)
            self._edit_panel.save_requested.connect(self._on_save_class_rules)
            self._edit_panel.load_requested.connect(self._on_load_class_rules)
            self._edit_panel.export_requested.connect(self._on_export_reclassified)
            self._edit_panel.crop_requested.connect(self._on_export_cropped)
            self._gl.lasso_completed.connect(self._on_lasso_completed)
            self._edit_panel.show()

        # Floating classification legend over the viewport (top-right):
        # an inline bar with up to 19 swatch+label pairs eats half the
        # viewer, so the legend floats instead and only shows in
        # classification mode.
        self._class_legend = QWidget(self._gl)
        self._class_legend.setObjectName("pointCloudLegend")
        self._legend_rows = QVBoxLayout(self._class_legend)
        self._legend_rows.setContentsMargins(10, 8, 10, 8)
        self._legend_rows.setSpacing(3)
        self._class_legend.hide()
        self._legend_key = None
        self._legend_checks: dict[int, QCheckBox] = {}

        # Elevation legend: the same ramp the points are colored with plus
        # the z-range of what is on screen (max/mid/min + range). It shares
        # the top-right corner with the class legend, never both at once.
        self._elev_legend = QWidget(self._gl)
        self._elev_legend.setObjectName("pointCloudLegend")
        elev_rows = QVBoxLayout(self._elev_legend)
        elev_rows.setContentsMargins(6, 6, 6, 6)
        elev_rows.setSpacing(4)
        self._elev_title = QLabel(t("Elevation (m)"))
        self._elev_title.setProperty("origText_en", "Elevation (m)")
        elev_rows.addWidget(self._elev_title)
        ramp_row = QHBoxLayout()
        ramp_row.setContentsMargins(0, 0, 0, 0)
        ramp_row.setSpacing(6)
        self._elev_ramp_label = QLabel()
        self._elev_ramp_label.setPixmap(QPixmap.fromImage(elevation_ramp_image()))
        self._elev_ramp_label.setFixedSize(14, 122)
        ramp_row.addWidget(self._elev_ramp_label, 0, Qt.AlignmentFlag.AlignTop)
        ticks = QVBoxLayout()
        ticks.setContentsMargins(0, 0, 0, 0)
        ticks.setSpacing(0)
        self._elev_max = QLabel("--")
        self._elev_mid = QLabel("--")
        self._elev_min = QLabel("--")
        for label in (self._elev_max, self._elev_mid, self._elev_min):
            label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
        ticks.addWidget(self._elev_max)
        ticks.addStretch(1)
        ticks.addWidget(self._elev_mid)
        ticks.addStretch(1)
        ticks.addWidget(self._elev_min)
        tick_host = QWidget(self._elev_legend)
        tick_host.setLayout(ticks)
        tick_host.setFixedHeight(122)
        ramp_row.addWidget(tick_host, 1)
        elev_rows.addLayout(ramp_row)
        self._elev_range = QLabel("")
        elev_rows.addWidget(self._elev_range)
        self._elev_legend.hide()
        self._elev_range_values: tuple[float, float] | None = None

        # Floating stats chip (bottom-left): what is on screen (count, z
        # range and dominant class). Shares the legend chrome, never the
        # top-right corner the legends occupy.
        self._stats_chip = QWidget(self._gl)
        self._stats_chip.setObjectName("pointCloudLegend")
        stats_rows = QVBoxLayout(self._stats_chip)
        stats_rows.setContentsMargins(6, 6, 6, 6)
        stats_rows.setSpacing(2)
        self._stats_labels: list[QLabel] = []
        for _ in range(4):
            label = QLabel("")
            label.hide()
            stats_rows.addWidget(label)
            self._stats_labels.append(label)
        self._stats_chip.hide()
        self._stats_positions: np.ndarray | None = None
        self._stats_classes: np.ndarray | None = None
        # Points currently drawn, after the class filter: the cross-section
        # slices exactly what the operator sees.
        self._visible_positions: np.ndarray | None = None
        self._visible_classes: np.ndarray | None = None

        # Cross-section panel (bottom-right): axis, plane position, band
        # thickness and the section chart. Floating like the legends so the
        # 3D viewport keeps its full size.
        self._section_panel = QWidget(self._gl)
        self._section_panel.setObjectName("pointCloudLegend")
        section_rows = QVBoxLayout(self._section_panel)
        section_rows.setContentsMargins(8, 5, 8, 6)
        section_rows.setSpacing(3)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self._section_title = QLabel(t("Cross-section"))
        self._section_title.setProperty("origText_en", "Cross-section")
        header.addWidget(self._section_title)
        header.addStretch(1)
        self._section_axis = QComboBox(self._section_panel)
        for index, axis in enumerate(("X", "Y")):
            self._section_axis.addItem(axis, axis.lower())
            self._section_axis.setProperty(f"origItem{index}_en", axis)
        self._section_axis.setFixedWidth(52)
        self._section_axis.setMaximumHeight(22)
        self._section_axis.setToolTip(t("Position of the cutting plane"))
        self._section_axis.setProperty(
            "origTip_en", "Position of the cutting plane")
        self._section_axis.currentIndexChanged.connect(self._on_section_axis)
        header.addWidget(self._section_axis)
        section_rows.addLayout(header)
        self._section_pos = QSlider(Qt.Orientation.Horizontal, self._section_panel)
        self._section_pos.setRange(0, 1000)
        self._section_pos.setValue(500)
        # Slicing walks the whole visible cloud: apply on release, not on
        # every mouse pixel (the density slider follows the same rule).
        self._section_pos.setTracking(False)
        self._section_pos.setMaximumHeight(20)
        self._section_pos.setToolTip(t("Position of the cutting plane"))
        self._section_pos.setProperty(
            "origTip_en", "Position of the cutting plane")
        self._section_pos.valueChanged.connect(lambda _v: self._refresh_section())
        section_rows.addWidget(self._section_pos)
        self._section_width = QSlider(
            Qt.Orientation.Horizontal, self._section_panel
        )
        self._section_width.setRange(1, 100)
        self._section_width.setValue(10)
        self._section_width.setTracking(False)
        self._section_width.setMaximumHeight(20)
        self._section_width.setToolTip(t("Thickness of the cutting band"))
        self._section_width.setProperty(
            "origTip_en", "Thickness of the cutting band")
        self._section_width.valueChanged.connect(
            lambda _v: self._refresh_section())
        section_rows.addWidget(self._section_width)
        self._section_stats = QLabel("")
        self._section_stats.setObjectName("viewerLegendText")
        section_rows.addWidget(self._section_stats)
        self._section_chart = _SectionChart(self._section_panel)
        section_rows.addWidget(self._section_chart)
        self._section_panel.hide()

    def help_text(self) -> str | None:
        return (
            "<b>Navigate</b><br>Drag: orbit · Wheel: zoom · "
            "Double-click or F: fit · R: reset view<br><b>Color</b><br>"
            "C cycles RGB / Classification / Elevation / Single color"
            "<br><b>Size</b><br>+ / -: point size · Density: share of "
            "loaded points drawn"
            "<br><b>Cross-section</b><br>Toggle the panel, pick the X or Y "
            "plane, slide its position and thickness: the section is charted "
            "with the same class colors"
        )

    def set_payload(self, payload) -> None:
        tiles = payload.get("tiles") if isinstance(payload, dict) else None
        if not tiles and isinstance(payload, dict) and payload.get("file"):
            tiles = [{"file": payload["file"]}]
        if not tiles:
            self.show_placeholder(t("No data available"))
            self._gl.hide()
            self._class_legend.hide()
            self._elev_legend.hide()
            self._stats_chip.hide()
            self._stats_positions = None
            self._stats_classes = None
            self._close_section()
            return

        self._gl.hide()
        self._hidden_classes = set()
        self._source_file = (
            str(payload["file"])
            if isinstance(payload, dict) and payload.get("file")
            else (str(tiles[0]["file"]) if len(tiles) == 1 and isinstance(tiles[0], dict) and tiles[0].get("file") else None)
        )
        self._loader = _PointCloudLoader(tiles, on_progress=self.load_progress.emit)
        self.start_async_load(self._loader.run, self._on_loaded, self._on_failed)

    def capture_image(self, scale: float = SNAPSHOT_SCALE) -> QImage | None:
        """Supersampled viewport plus the control bar and floating legends.

        The GL scene is re-rendered offscreen (it is resolution
        independent), so the saved image is sharper than a widget grab;
        the chrome is rendered at the same scale so labels stay crisp.
        """
        try:
            scene = self._gl.render_image(scale)
        except Exception:
            scene = None
        if scene is None:
            return super().capture_image(scale)
        width = max(1, int(round(self.width() * scale)))
        height = max(1, int(round(self.height() * scale)))
        canvas = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(QColor.fromRgbF(*BACKGROUND))
        painter = QPainter(canvas)
        painter.scale(scale, scale)
        painter.drawImage(QRectF(self._gl.geometry()), scene)
        for widget in (self._control_bar, self._class_legend, self._elev_legend,
                       self._section_panel):
            if not widget.isVisible():
                continue
            part = widget_image(widget, scale)
            origin = widget.mapTo(self, QPoint(0, 0))
            painter.drawImage(
                QRectF(QPointF(origin), QSizeF(widget.size())), part
            )
        painter.end()
        return canvas

    def _on_load_progress(self, done: float, total: float) -> None:
        self._loaded_label.setText(f"{int(done):,} / {int(total):,} pts")

    def _on_gl_upload_progress(self, done: int, total: int) -> None:
        self._loaded_label.setText(
            f"↑ {done / 1048576:.0f} / {total / 1048576:.0f} MB")

    def _on_frame_sample(self, ms: float) -> None:
        import time

        now = time.monotonic()
        if now - self._frame_sample_at < 0.5:
            return
        self._frame_sample_at = now
        text = self._loaded_label.text()
        base = text.split(" · ")[0]
        self._loaded_label.setText(f"{base} · {ms:.0f} ms/f")

    def _on_color_changed(self, _index: int) -> None:
        mode = self._color_combo.currentData()
        self._gl.set_color_mode(mode)
        self._class_button.setVisible(mode == "classification")
        self._rebuild_class_menu(getattr(self._gl, "_source_classes", None))
        self._apply_class_filter()
        self._refresh_class_legend()
        self._sync_elevation_legend()

    # -- classification filter -------------------------------------------
    def _hidden_codes(self) -> set[int]:
        return set(self._hidden_classes)

    def _save_hidden(self, hidden: set[int]) -> None:
        # Keep hidden classes scoped to the current viewer/cloud only so opening
        # a different cloud always starts with every class visible.
        self._hidden_classes = set(hidden)

    def _rebuild_class_menu(self, classes) -> None:
        """One checkbox row per class present in the loaded cloud."""
        rows = legend_entries(classes)
        codes = tuple(code for code, _name, _rgb in rows)
        if codes == self._class_menu_codes:
            return
        self._class_menu_codes = codes
        self._class_menu.clear()
        self._class_checks.clear()
        hidden = self._hidden_codes()
        for code, name, rgb in rows:
            box = QCheckBox(t(name), self._class_menu)
            box.setProperty("origText_en", name)
            box.setProperty("classRgb", QColor.fromRgbF(*rgb))
            box.setChecked(code not in hidden)
            box.toggled.connect(
                lambda state, c=code: self._on_class_toggled(c, state)
            )
            self._sync_class_row(box)
            action = QWidgetAction(self._class_menu)
            action.setDefaultWidget(box)
            self._class_menu.addAction(action)
            self._class_checks[code] = box
        if rows:
            self._class_menu.addSeparator()
            show_all = QAction(t("Show all classes"), self._class_menu)
            show_all.setProperty("origText_en", "Show all classes")
            show_all.triggered.connect(lambda: self._set_all_classes(True))
            self._class_menu.addAction(show_all)
        self._sync_class_button()

    def _active_codes(self) -> frozenset[int] | None:
        checked = {
            code for code, box in self._class_checks.items() if box.isChecked()
        }
        if not self._class_checks or len(checked) == len(self._class_checks):
            return None  # nothing hidden: keep every class at full color
        return frozenset(checked)

    def _apply_class_filter(self) -> None:
        mode = self._color_combo.currentData()
        if mode == "classification" and self._gl._source_classes is not None:
            codes = self._active_codes()
            # Keep the GL viewport and floating class legend visible even when
            # every class is unchecked; the vertex shader clips hidden classes
            # in 0 ms so the user can toggle classes back on directly from it.
            self._placeholder.hide()
            self._gl.show()
            self._gl.set_active_classes(codes)
            if codes is None:
                self._loaded_label.setText(self._count_label(self._gl.source_point_count()))
            else:
                cls_arr = self._gl._source_classes
                vis = int(np.sum(np.isin(cls_arr, list(codes)))) if codes else 0
                self._loaded_label.setText(self._count_label(vis))
        else:
            self._gl.set_active_classes(None)
        self._sync_class_button()
        self._refresh_class_legend()
        self._refresh_stats_chip()

    def _sync_class_row(self, box: QCheckBox) -> None:
        """Dim the swatch and the label of a class that is switched off."""
        off = not box.isChecked()
        color = box.property("classRgb")
        rgb = (color.redF(), color.greenF(), color.blueF()) if color else (
            0.6, 0.6, 0.6)
        box.setIcon(class_swatch_icon(rgb, 14, dim=off))
        if off != bool(box.property("classOff")):
            box.setProperty("classOff", off)
            box.style().unpolish(box)
            box.style().polish(box)

    def _sync_class_button(self) -> None:
        """Reflect the filter state on the button (count + accent when on)."""
        total = len(self._class_checks)
        shown = sum(1 for box in self._class_checks.values() if box.isChecked())
        text = t("Classes")
        if total and shown < total:
            text = f"{text} ({shown}/{total})"
        self._class_button.setText(text)
        active = bool(total) and shown < total
        if active != bool(self._class_button.property("filterActive")):
            self._class_button.setProperty("filterActive", active)
            self._class_button.style().unpolish(self._class_button)
            self._class_button.style().polish(self._class_button)

    def _on_class_toggled(self, code: int, state: bool) -> None:
        hidden = self._hidden_codes()
        if state:
            hidden.discard(code)
        else:
            hidden.add(code)
        self._save_hidden(hidden)
        # The same class has a row in the Classes menu and in the floating
        # legend: whichever one the operator clicked, both must agree (with
        # signals blocked so the mirror does not re-enter this handler).
        for box in (self._class_checks.get(code),
                    self._legend_checks.get(code)):
            if box is None:
                continue
            if box.isChecked() != state:
                box.blockSignals(True)
                box.setChecked(state)
                box.blockSignals(False)
            self._sync_class_row(box)
        self._apply_class_filter()

    def _set_all_classes(self, visible: bool) -> None:
        for box in (*self._class_checks.values(), *self._legend_checks.values()):
            if box.isChecked() != visible:
                box.blockSignals(True)
                box.setChecked(visible)
                box.blockSignals(False)
            self._sync_class_row(box)
        self._save_hidden(
            set() if visible else set(self._class_menu_codes)
        )
        self._sync_class_button()
        self._apply_class_filter()

    def _on_language_changed(self, _code: str = "") -> None:
        """Re-render the dynamic class surfaces (menu, button, legend)."""
        self._class_menu_codes = ()
        self._legend_key = None
        self._elev_title.setText(t("Elevation (m)"))
        self._section_title.setText(t("Cross-section"))
        self._section_button.setText(t("Cross-section"))
        self._section_button.setToolTip(
            t("Chart a vertical slice of the visible cloud"))
        self._section_axis.setToolTip(t("Position of the cutting plane"))
        self._section_pos.setToolTip(t("Position of the cutting plane"))
        self._section_width.setToolTip(t("Thickness of the cutting band"))
        self._rebuild_class_menu(getattr(self._gl, "_source_classes", None))
        self._sync_class_button()
        self._refresh_class_legend()
        self._refresh_section()
        if self._elev_range_values is not None:
            self._update_elevation_legend(*self._elev_range_values)

    def _refresh_class_legend(self) -> None:
        """Checkable swatches for every ASPRS class present (interactive).

        Unlike the Classes menu (hidden rows for off classes), the legend
        keeps every class listed so the operator can toggle visibility right
        there. Shown only in classification mode; RGB/elevation stay clean.
        """
        classes = getattr(self._gl, "_source_classes", None)
        mode = self._color_combo.currentData()
        entries = legend_entries(classes)
        key = (mode, tuple(code for code, _name, _rgb in entries))
        if key == self._legend_key:
            self._sync_legend_checks()
            self._place_legend()
            self._class_legend.setVisible(
                bool(entries) and mode == "classification")
            return
        self._legend_key = key
        layout = self._legend_rows
        while layout.count():
            child = layout.takeAt(0)
            row = child.widget()
            if row is not None:
                # Unparent before deferring the delete: a detached row stops
                # painting immediately, so shrinking the legend (fewer
                # classes shown) never leaves stale rows over the new ones.
                row.setParent(None)
                row.deleteLater()
        self._legend_checks = {}
        if entries and mode == "classification":
            active = self._active_codes()
            counts_by_code: dict[int, int] = {}
            total_cls = 0
            if classes is not None and len(classes):
                codes_arr, cnt_arr = np.unique(np.asarray(classes), return_counts=True)
                counts_by_code = {
                    int(c): int(n) for c, n in zip(codes_arr, cnt_arr, strict=True)
                }
                total_cls = int(cnt_arr.sum())

            quick_bar = QWidget(self._class_legend)
            quick_layout = QHBoxLayout(quick_bar)
            quick_layout.setContentsMargins(0, 0, 0, 2)
            quick_layout.setSpacing(4)
            btn_all = QToolButton(quick_bar)
            btn_all.setText(t("All"))
            btn_all.setAutoRaise(True)
            btn_all.clicked.connect(lambda _c=False: self._set_all_classes(True))
            btn_none = QToolButton(quick_bar)
            btn_none.setText(t("None"))
            btn_none.setAutoRaise(True)
            btn_none.clicked.connect(lambda _c=False: self._set_all_classes(False))
            btn_inv = QToolButton(quick_bar)
            btn_inv.setText(t("Invert"))
            btn_inv.setAutoRaise(True)
            btn_inv.clicked.connect(lambda _c=False: self._invert_classes())
            quick_layout.addWidget(btn_all)
            quick_layout.addWidget(btn_none)
            quick_layout.addWidget(btn_inv)
            quick_layout.addStretch(1)
            quick_bar.show()
            layout.addWidget(quick_bar)

            for code, name, rgb in entries:
                label_text = t(name)
                if total_cls and code in counts_by_code:
                    pct = 100.0 * counts_by_code[code] / total_cls
                    label_text = f"{label_text} ({pct:.1f}%)"
                box = QCheckBox(label_text, self._class_legend)
                box.setObjectName("viewerLegendText")
                box.setProperty("classRgb", QColor.fromRgbF(*rgb))
                box.setIcon(class_swatch_icon(rgb, 14))
                box.setChecked(active is None or code in active)
                box.toggled.connect(
                    lambda state, c=code: self._on_class_toggled(c, state)
                )
                box.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                box.customContextMenuRequested.connect(
                    lambda pos, c=code, b=box: self._show_class_context_menu(c, b.mapToGlobal(pos))
                )
                self._sync_class_row(box)
                self._legend_checks[code] = box
                layout.addWidget(box)
                box.show()
            self._class_legend.show()
            self._place_legend()
        else:
            self._class_legend.hide()

    def _cycle_background(self) -> None:
        self._bg_index = (self._bg_index + 1) % len(self._bg_modes)
        mode = self._bg_modes[self._bg_index]
        self._gl.set_background_mode(mode)

    def _invert_classes(self) -> None:
        new_hidden = {
            c for c in self._class_menu_codes if c not in self._hidden_classes
        }
        for code, box in self._class_checks.items():
            vis = code not in new_hidden
            box.blockSignals(True)
            box.setChecked(vis)
            box.blockSignals(False)
            self._sync_class_row(box)
        for code, box in self._legend_checks.items():
            vis = code not in new_hidden
            box.blockSignals(True)
            box.setChecked(vis)
            box.blockSignals(False)
            self._sync_class_row(box)
        self._save_hidden(new_hidden)
        self._sync_class_button()
        self._apply_class_filter()

    def _solo_class(self, target_code: int) -> None:
        new_hidden = {c for c in self._class_menu_codes if c != target_code}
        for code, box in self._class_checks.items():
            vis = code == target_code
            box.blockSignals(True)
            box.setChecked(vis)
            box.blockSignals(False)
            self._sync_class_row(box)
        for code, box in self._legend_checks.items():
            vis = code == target_code
            box.blockSignals(True)
            box.setChecked(vis)
            box.blockSignals(False)
            self._sync_class_row(box)
        self._save_hidden(new_hidden)
        self._sync_class_button()
        self._apply_class_filter()

    def _show_class_context_menu(self, code: int, global_pos) -> None:
        menu = QMenu(self)
        act_solo = menu.addAction(t("Solo"))
        act_all = menu.addAction(t("Show all classes"))
        act_inv = menu.addAction(t("Invert"))
        chosen = menu.exec(global_pos)
        if chosen == act_solo:
            self._solo_class(code)
        elif chosen == act_all:
            self._set_all_classes(True)
        elif chosen == act_inv:
            self._invert_classes()

    def _set_preset_view(self, yaw: float, pitch: float) -> None:
        gl = self._gl
        if hasattr(gl, "_yaw") and hasattr(gl, "_pitch"):
            gl._yaw = float(yaw)
            gl._pitch = float(pitch)
            gl.update()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith((".las", ".laz")):
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith((".las", ".laz")):
                from pathlib import Path

                self.set_payload({"file": path, "name": Path(path).name, "kind": "point_cloud"})
                event.acceptProposedAction()
                return
        super().dropEvent(event)

    def _on_axes_toggled(self, checked: bool) -> None:
        self._gl.set_axes_visible(checked)

    def _sync_legend_checks(self) -> None:
        """Reflect the current filter on the legend checkboxes."""
        active = self._active_codes()
        for code, box in self._legend_checks.items():
            state = active is None or code in active
            if box.isChecked() != state:
                box.blockSignals(True)
                box.setChecked(state)
                box.blockSignals(False)

    def _place_legend(self) -> None:
        """Pin the floating legends top-right of the viewport."""
        for legend in (self._class_legend, self._elev_legend):
            if not legend.isVisible():
                continue
            # Rows were just rebuilt: without activating the layout first,
            # its size hint is still the deferred (empty) one and the
            # legend would be frozen at a sliver before the event loop
            # lays the rows out.
            layout = legend.layout()
            if layout is not None:
                layout.activate()
            legend.setFixedSize(legend.sizeHint())
            legend.move(_legend_position(
                self._gl.width(), legend.width(),
            ))

    def _refresh_stats_chip(self) -> None:
        """Summarize the points currently drawn (class filter applied)."""
        positions = self._stats_positions
        classes = self._stats_classes
        if positions is None:
            self._visible_positions = None
            self._visible_classes = None
            self._stats_chip.hide()
            self._refresh_section()
            return
        codes = self._active_codes() if classes is not None else None
        if codes is not None:
            keep = np.isin(classes, list(codes))
            positions = positions[keep]
            classes = classes[keep]
        # The cross-section slices what is on screen, never hidden classes.
        self._visible_positions = positions
        self._visible_classes = classes
        self._update_stats_chip(scene_stats(positions, classes))
        self._refresh_section()

    def _update_stats_chip(self, stats: dict) -> None:
        """Paint the floating summary; hidden when there is nothing to say."""
        lines = stats_chip_lines(stats)
        for index, label in enumerate(self._stats_labels):
            if index < len(lines) and lines[index]:
                label.setText(lines[index])
                label.show()
            else:
                label.clear()
                label.hide()
        self._stats_chip.setVisible(bool(lines))
        self._place_stats_chip()

    def _place_stats_chip(self) -> None:
        """Pin the stats chip bottom-left of the viewport."""
        if not self._stats_chip.isVisible():
            return
        layout = self._stats_chip.layout()
        if layout is not None:
            layout.activate()
        self._stats_chip.setFixedSize(self._stats_chip.sizeHint())
        margin = 8
        self._stats_chip.move(
            margin,
            max(margin, self._gl.height() - self._stats_chip.height() - margin),
        )

    # -- cross-section ---------------------------------------------------
    def _on_section_toggled(self, enabled: bool) -> None:
        """Show/hide the slice panel (the viewport is never touched)."""
        self._section_panel.setVisible(bool(enabled))
        if enabled:
            self._refresh_section()

    def _on_section_axis(self, _index: int) -> None:
        """Both axes have their own span: start the new one centered."""
        self._section_pos.blockSignals(True)
        self._section_pos.setValue(500)
        self._section_pos.blockSignals(False)
        self._refresh_section()

    def _section_range(self, axis: str) -> tuple[float, float]:
        """Along-axis extent of the visible cloud (pure helper call)."""
        positions = self._visible_positions
        if positions is None or len(positions) == 0:
            return (0.0, 0.0)
        x0, x1, y0, y1 = section_extent(positions)
        return (x0, x1) if axis == "x" else (y0, y1)

    def _refresh_section(self) -> None:
        """Slice the visible cloud at the slider position and chart it."""
        if not self._section_button.isChecked():
            return
        positions = self._visible_positions
        classes = self._visible_classes
        axis = self._section_axis.currentData() or "x"
        lo, hi = self._section_range(axis)
        if positions is None or len(positions) == 0 or hi <= lo:
            self._section_chart.set_section(
                np.array([]), np.array([]), None
            )
            self._section_stats.setText(t("No points in the section"))
            self._place_section_panel()
            return
        center = lo + (hi - lo) * (self._section_pos.value() / 1000.0)
        thickness = (hi - lo) * (self._section_width.value() / 100.0)
        along, z, sliced = cross_section(
            positions, classes, axis, center, thickness / 2.0
        )
        self._section_chart.set_section(along, z, sliced)
        stats = cross_section_stats(along, z)
        if not stats["count"]:
            self._section_stats.setText(t("No points in the section"))
        else:
            self._section_stats.setText(
                t("{n} pts · span {d} · z {a} – {b}").format(
                    n=f"{stats['count']:,}",
                    d=f"{stats['span']:.1f}",
                    a=f"{stats['z_min']:.2f}",
                    b=f"{stats['z_max']:.2f}",
                )
            )
        self._place_section_panel()

    def _place_section_panel(self) -> None:
        """Pin the section panel bottom-right of the viewport."""
        if not self._section_panel.isVisible():
            return
        margin = 8
        width = min(460, max(260, self._gl.width() - 2 * margin))
        self._section_panel.setFixedWidth(width)
        layout = self._section_panel.layout()
        if layout is not None:
            layout.activate()
        self._section_panel.setFixedHeight(self._section_panel.sizeHint().height())
        self._section_panel.move(
            max(margin, self._gl.width() - width - margin),
            max(margin,
                self._gl.height() - self._section_panel.height() - margin),
        )

    def _close_section(self) -> None:
        """Reset the slice panel (new payload or a failed load)."""
        self._visible_positions = None
        self._visible_classes = None
        self._section_button.blockSignals(True)
        self._section_button.setChecked(False)
        self._section_button.blockSignals(False)
        self._section_panel.hide()
        self._section_chart.set_section(np.array([]), np.array([]), None)
        self._section_stats.clear()

    def _update_elevation_legend(self, z_min: float, z_max: float) -> None:
        """Label the ramp with the z-range of the points currently drawn."""
        self._elev_range_values = (float(z_min), float(z_max))
        top, mid, bottom, span = elevation_labels(float(z_min), float(z_max))
        self._elev_max.setText(top)
        self._elev_mid.setText(mid)
        self._elev_min.setText(bottom)
        self._elev_range.setText(span)
        self._sync_elevation_legend()

    def _sync_elevation_legend(self) -> None:
        mode = str(self._color_combo.currentData() or "")
        visible = (
            self._elev_range_values is not None
            and (mode == "elevation" or mode.startswith("scalar:"))
        )
        if visible:
            if mode.startswith("scalar:"):
                scalar_name = mode[len("scalar:") :]
                self._elev_title.setText(self._format_scalar_label(scalar_name))
                self._elev_ramp_label.setPixmap(
                    QPixmap.fromImage(self._scalar_ramp_image(scalar_name))
                )
            else:
                self._elev_title.setText(t("Elevation (m)"))
                self._elev_ramp_label.setPixmap(QPixmap.fromImage(elevation_ramp_image()))
        self._elev_legend.setVisible(visible)
        if visible:
            self._place_legend()

    @staticmethod
    def _format_scalar_label(name: str) -> str:
        clean = str(name or "").strip()
        if len(clean) <= 6:
            return clean.upper()
        return clean.replace("_", " ").title()

    @staticmethod
    def _scalar_ramp_image(scalar_name: str, width: int = 14, height: int = 122) -> QImage:
        from PySide6.QtGui import QColor, QLinearGradient, QPainter
        from lynceus.ui.viewers.point_cloud_loader import ramp_stops_for_scalar

        img = QImage(width, height, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        grad = QLinearGradient(0, height - 1, 0, 0)
        for pos, hx in ramp_stops_for_scalar(scalar_name):
            grad.setColorAt(max(0.0, min(1.0, float(pos))), QColor(hx))
        painter = QPainter(img)
        painter.fillRect(0, 0, width, height, grad)
        painter.end()
        return img

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_legend()
        self._place_stats_chip()
        self._place_section_panel()
        self._place_edit_panel()

    def _place_edit_panel(self) -> None:
        if self._edit_panel is None or not self._edit_panel.isVisible():
            return
        margin = 8
        self._edit_panel.adjustSize()
        self._edit_panel.move(margin, margin)
        self._edit_panel.raise_()

    def _on_classify_panel_toggled(self, visible: bool) -> None:
        if self._edit_panel is None:
            return
        self._edit_panel.setVisible(visible)
        if not visible:
            self._gl.set_lasso_mode(False)
        else:
            self._place_edit_panel()
        self._update_saved_overlays()

    def _on_lasso_completed(self, payload) -> None:
        if self._edit_panel is None:
            return
        poly_ndc, mvp_view = payload
        ox, oy, oz = (float(v) for v in self._source_origin)
        mvp_v = np.array(mvp_view, dtype=np.float64)
        mvp_world = mvp_v.copy()
        mvp_world[:, 3] = (
            mvp_world[:, 3]
            - mvp_world[:, 0] * ox
            - mvp_world[:, 1] * oy
            - mvp_world[:, 2] * oz
        )
        # Unproject polygon vertices to 3D world coordinates at the median depth
        # of cloud points inside the polygon so the outline stays anchored in 3D.
        preview_world_pts: list[list[float]] = []
        try:
            inv_mvp = np.linalg.inv(mvp_v)
            anchor_z = 0.0
            base_pos = self._gl._source_positions
            if base_pos is not None and base_pos.shape[0] > 0:
                step = max(1, base_pos.shape[0] // 50_000)
                sample = base_pos[::step].astype(np.float64)
                hom = np.empty((sample.shape[0], 4), dtype=np.float64)
                hom[:, :3] = sample
                hom[:, 3] = 1.0
                clip = hom @ mvp_v.T
                w_arr = clip[:, 3]
                ok = w_arr > 1e-6
                if np.any(ok):
                    nx = clip[ok, 0] / w_arr[ok]
                    ny = clip[ok, 1] / w_arr[ok]
                    nz = clip[ok, 2] / w_arr[ok]
                    in_depth = (nz >= -1.0) & (nz <= 1.0)
                    from lynceus.processing.class_rules import _points_in_polygon_2d

                    hit = in_depth & _points_in_polygon_2d(nx, ny, poly_ndc)
                    if np.any(hit):
                        anchor_z = float(np.median(nz[hit]))
                    elif np.any(in_depth):
                        anchor_z = float(np.median(nz[in_depth]))
            ndc_hom = np.array(
                [[float(x), float(y), anchor_z, 1.0] for x, y in poly_ndc],
                dtype=np.float64,
            )
            world_h = ndc_hom @ inv_mvp.T
            world_w = world_h[:, 3:4]
            if np.all(np.abs(world_w) > 1e-9):
                pts_view = world_h[:, :3] / world_w
                pts_world = pts_view + np.array([ox, oy, oz], dtype=np.float64)
                preview_world_pts = pts_world.tolist()
        except Exception:
            preview_world_pts = []
        geom = {
            "type": "screen_lasso",
            "polygon_ndc": poly_ndc,
            "mvp": mvp_world.tolist(),
        }
        if preview_world_pts:
            geom["preview_world_pts"] = preview_world_pts
        if self._edit_panel.active_mode() == "crop":
            self._edit_panel.add_crop_region(geom)
            self._edit_panel.set_status(t("Crop lasso added."))
        else:
            self._edit_panel.add_rule(geom)
            self._edit_panel.set_status(t("Lasso rule added."))

    def _on_add_box_rule(self) -> None:
        base_pos = self._original_positions if self._original_positions is not None else self._gl._source_positions
        if self._edit_panel is None or base_pos is None:
            return
        from lynceus.ui.viewers.class_edit_panel import _BoxRuleDialog

        pts = base_pos.astype(np.float64) + self._source_origin
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        dlg = _BoxRuleDialog(
            (float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])),
            parent=self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        geom = {"type": "box", "bounds": dlg.bounds()}
        if self._edit_panel.active_mode() == "crop":
            self._edit_panel.add_crop_region(geom)
            self._edit_panel.set_status(t("Crop box added."))
        else:
            self._edit_panel.add_rule(geom)
            self._edit_panel.set_status(t("Box rule added."))

    def _on_camera_changed_overlays(self) -> None:
        self._update_measure_overlay()
        self._update_saved_overlays()

    def _update_saved_overlays(self) -> None:
        overlay = self._gl._lasso_overlay
        if self._edit_panel is None or not self._edit_panel.isVisible():
            overlay.set_saved_overlays([], [], [])
            return
        vw = max(1, self._gl.width())
        vh = max(1, self._gl.height())
        ox, oy, oz = (float(v) for v in self._source_origin)
        polys: list[tuple[QPolygonF, QColor, Qt.PenStyle, str]] = []
        lines: list[tuple[QPointF, QPointF, QColor, Qt.PenStyle]] = []
        tags: list[tuple[QPointF, QColor, str]] = []

        edge_pairs = (
            (0, 1), (1, 3), (3, 2), (2, 0),
            (4, 5), (5, 7), (7, 6), (6, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )

        def _append_shape(entry: dict, color: QColor, style: Qt.PenStyle, label: str) -> None:
            if not entry.get("enabled", True):
                return
            kind = str(entry.get("type") or "").lower()
            if kind == "screen_lasso":
                world_pts = entry.get("preview_world_pts")
                if world_pts and len(world_pts) >= 3:
                    pts: list[QPointF] = []
                    for wp in world_pts:
                        p_view = np.array(
                            [float(wp[0]) - ox, float(wp[1]) - oy, float(wp[2]) - oz],
                            dtype=np.float64,
                        )
                        sp = self._gl.project_point_to_screen(p_view)
                        if sp is not None:
                            pts.append(sp)
                    if len(pts) < 3:
                        return
                else:
                    ndc = entry.get("polygon_ndc") or []
                    if len(ndc) < 3:
                        return
                    pts = [
                        QPointF((float(x) + 1.0) * 0.5 * vw, (1.0 - float(y)) * 0.5 * vh)
                        for x, y in ndc
                    ]
                polys.append((QPolygonF(pts), color, style, label))
                cx = sum(p.x() for p in pts) / len(pts)
                cy = sum(p.y() for p in pts) / len(pts)
                tags.append((QPointF(cx, cy), color, label))
            elif kind == "box":
                b = entry.get("bounds")
                if not b or len(b) != 6:
                    return
                x0, y0, z0, x1, y1, z1 = (float(v) for v in b)
                corners = [
                    np.array([x - ox, y - oy, z - oz], dtype=np.float64)
                    for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)
                ]
                proj = [self._gl.project_point_to_screen(c) for c in corners]
                for i0, i1 in edge_pairs:
                    if proj[i0] is not None and proj[i1] is not None:
                        lines.append((proj[i0], proj[i1], color, style))  # type: ignore[arg-type]
                center = self._gl.project_point_to_screen(
                    np.array([0.5 * (x0 + x1) - ox, 0.5 * (y0 + y1) - oy, 0.5 * (z0 + z1) - oz])
                )
                if center is not None:
                    tags.append((center, color, label))

        for idx, r in enumerate(self._edit_panel.rules(), start=1):
            _append_shape(
                r,
                QColor(34, 197, 94, 220),
                Qt.PenStyle.SolidLine,
                f"#{idx} cls {r.get('target_class', '?')}",
            )
        for idx, r in enumerate(self._edit_panel.crop_regions(), start=1):
            is_sub = str(r.get("op") or "add") == "subtract"
            _append_shape(
                r,
                QColor(248, 113, 113, 220) if is_sub else QColor(56, 189, 248, 220),
                Qt.PenStyle.DashLine if is_sub else Qt.PenStyle.SolidLine,
                f"#{idx} {'−' if is_sub else '+'}",
            )

        overlay.set_saved_overlays(polys, lines, tags)
        if overlay.has_content():
            overlay.setGeometry(self._gl.rect())
            overlay.show()
            overlay.raise_()

    def _mark_edit_pending(self) -> None:
        if self._edit_panel is not None:
            self._edit_panel.set_status(t("Pending changes — click Preview."))
            self._update_saved_overlays()

    def _reset_edit_preview(self) -> None:
        if self._edit_panel is None or self._original_positions is None:
            return
        self._edit_gen = int(getattr(self, "_edit_gen", 0)) + 1
        self._gl._source_positions = self._original_positions
        self._gl._source_rgb = self._original_rgb
        self._gl._source_classes = self._original_classes
        self._gl._display_order = None
        self._stats_positions = self._original_positions
        self._stats_classes = self._original_classes
        if self._original_classes is not None:
            self._rebuild_class_menu(self._original_classes)
        self._apply_class_filter()
        self._request_gl_upload()
        self._edit_panel.set_status(t("Original preview restored."))

    def _apply_edit_rules(self) -> None:
        if self._edit_panel is None or self._original_positions is None:
            return
        full_pos = self._original_positions
        full_rgb = self._original_rgb
        full_cls = self._original_classes
        origin = np.asarray(self._source_origin, dtype=np.float64)
        rules = [dict(r) for r in self._edit_panel.rules()]
        regions = [dict(r) for r in self._edit_panel.crop_regions() if r.get("enabled", True)]
        crop_mode = self._edit_panel.crop_mode()
        gen = int(getattr(self, "_edit_gen", 0)) + 1
        self._edit_gen = gen
        self._edit_panel.set_status(t("Processing preview..."))

        def _work(cancelled):
            if cancelled.is_set():
                return None
            from lynceus.processing.class_rules import apply_class_rules, compute_rules_mask

            need_world = bool(rules or regions)
            xyz_world = (
                (full_pos.astype(np.float64) + origin)
                if need_world
                else None
            )
            cls_out = full_cls
            changed = 0
            if full_cls is not None:
                if rules and xyz_world is not None:
                    cls_out = apply_class_rules(xyz_world, full_cls, rules)
                    changed = int(np.sum(cls_out != full_cls))
                else:
                    cls_out = full_cls
            if cancelled.is_set():
                return None
            if regions and xyz_world is not None:
                mask = compute_rules_mask(xyz_world, regions)
                if crop_mode == "remove":
                    mask = ~mask
                disp_pos = full_pos[mask]
                disp_rgb = full_rgb[mask] if full_rgb is not None else None
                disp_cls = cls_out[mask] if cls_out is not None else None
                kept = int(disp_pos.shape[0])
                total = int(full_pos.shape[0])
            else:
                disp_pos = full_pos
                disp_rgb = full_rgb
                disp_cls = cls_out
                kept = int(full_pos.shape[0])
                total = kept
            return gen, disp_pos, disp_rgb, disp_cls, changed, kept, total, bool(regions)

        def _done(result) -> None:
            if result is None or self._edit_panel is None:
                return
            r_gen, disp_pos, disp_rgb, disp_cls, changed, kept, total, has_regions = result
            if r_gen != getattr(self, "_edit_gen", 0):
                return
            self._gl._source_positions = disp_pos
            self._gl._source_rgb = disp_rgb
            self._gl._source_classes = disp_cls
            self._gl._display_order = None
            self._stats_positions = disp_pos
            self._stats_classes = disp_cls
            if disp_cls is not None:
                self._rebuild_class_menu(disp_cls)
            self._apply_class_filter()
            self._request_gl_upload()
            if has_regions:
                self._edit_panel.set_status(
                    t("{k} / {t} preview pts kept.").format(k=f"{kept:,}", t=f"{total:,}")
                )
            else:
                self._edit_panel.set_status(
                    t("{n} preview points reclassified.").format(n=f"{changed:,}")
                )

        def _err(message: str) -> None:
            if self._edit_panel is not None:
                self._edit_panel.set_status(str(message))

        self.start_async_load(_work, _done, _err, show_loading=False)

    def _on_save_class_rules(self) -> None:
        if self._edit_panel is None:
            return
        from PySide6.QtWidgets import QFileDialog

        from lynceus.processing.class_rules import save_rules

        path, _ = QFileDialog.getSaveFileName(
            self, t("Save Classification Rules"), "class_rules.json", "JSON (*.json)"
        )
        if not path:
            return
        save_rules(path, self._edit_panel.rules())
        self._edit_panel.set_status(t("Rules saved."))

    def _on_load_class_rules(self) -> None:
        if self._edit_panel is None:
            return
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        from lynceus.processing.class_rules import load_rules

        path, _ = QFileDialog.getOpenFileName(
            self, t("Load Classification Rules"), "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            rules = load_rules(path)
        except Exception as exc:
            QMessageBox.critical(self, t("Load Classification Rules"), str(exc))
            return
        self._edit_panel.set_rules(rules)
        self._edit_panel.set_status(t("Loaded {n} rules.").format(n=len(rules)))

    def _on_measure_toggled(self, enabled: bool) -> None:
        self._measure_world_pts.clear()
        self._gl.set_measure_mode(enabled)

    def _update_measure_overlay(self) -> None:
        if not self._measure_world_pts:
            return
        screen_pts: list[QPointF] = []
        for p in self._measure_world_pts:
            sp = self._gl.project_point_to_screen(p)
            if sp is not None:
                screen_pts.append(sp)
        if not screen_pts:
            self._gl._lasso_overlay.set_measure([], "")
            return
        if len(self._measure_world_pts) == 2:
            d = self._measure_world_pts[1] - self._measure_world_pts[0]
            dist_3d = float(np.linalg.norm(d))
            dist_h = float(np.hypot(d[0], d[1]))
            dz = float(d[2])
            slope_deg = float(np.degrees(np.arctan2(abs(dz), max(1e-9, dist_h))))
            label = f"3D: {dist_3d:.2f} m · H: {dist_h:.2f} m · ΔZ: {dz:+.2f} m · {slope_deg:.1f}°"
        else:
            label = t("Pick second point...")
        self._gl._lasso_overlay.set_measure(screen_pts, label)

    def _on_measure_picked(self, xyz_view: np.ndarray) -> None:
        if len(self._measure_world_pts) >= 2:
            self._measure_world_pts.clear()
        self._measure_world_pts.append(np.asarray(xyz_view, dtype=np.float64))
        self._update_measure_overlay()

    def _on_export_cropped(self) -> None:
        if self._edit_panel is None:
            return
        from pathlib import Path

        from PySide6.QtWidgets import QFileDialog, QMessageBox

        if not self._source_file or not Path(self._source_file).is_file():
            QMessageBox.warning(
                self,
                t("Export Cropped LAS/LAZ"),
                t("Export requires a single source LAS/LAZ file."),
            )
            return
        regions = [dict(r) for r in self._edit_panel.crop_regions()]
        if not any(r.get("enabled", True) for r in regions):
            QMessageBox.warning(
                self,
                t("Export Cropped LAS/LAZ"),
                t("Add and enable at least one region in the Crop tab."),
            )
            return
        crop_mode = self._edit_panel.crop_mode()
        src_file = str(self._source_file)
        default_name = f"{Path(src_file).stem}_cropped.laz"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            t("Export Cropped Point Cloud"),
            default_name,
            "LAZ (*.laz);;LAS (*.las)",
        )
        if not dest:
            return

        self._edit_panel.set_status(t("Exporting cropped cloud..."))

        def _work(cancelled):
            import laspy

            from lynceus.processing.class_rules import compute_rules_mask

            kept = 0
            with laspy.open(src_file) as reader:
                hdr = reader.header.copy()
                with laspy.open(dest, mode="w", header=hdr) as writer:
                    for chunk in reader.chunk_iterator(500_000):
                        if cancelled.is_set():
                            return None
                        xyz = np.column_stack(
                            (
                                np.asarray(chunk.x, dtype=np.float64),
                                np.asarray(chunk.y, dtype=np.float64),
                                np.asarray(chunk.z, dtype=np.float64),
                            )
                        )
                        mask = compute_rules_mask(xyz, regions)
                        if crop_mode == "remove":
                            mask = ~mask
                        if np.any(mask):
                            kept += int(np.sum(mask))
                            writer.write_points(chunk[mask])
            return kept

        def _done(kept) -> None:
            if kept is None:
                return
            msg = t("Cropped ({n} pts kept).").format(n=f"{int(kept):,}")
            if self._edit_panel is not None:
                self._edit_panel.set_status(msg)
            QMessageBox.information(
                self,
                t("Export Cropped LAS/LAZ"),
                f"{Path(dest).name}\n{msg}",
            )

        def _err(exc_msg: str) -> None:
            if self._edit_panel is not None:
                self._edit_panel.set_status(str(exc_msg))
            QMessageBox.critical(self, t("Export Cropped LAS/LAZ"), str(exc_msg))

        self.start_async_load(_work, _done, _err, show_loading=False)

    def _on_export_reclassified(self) -> None:
        if self._edit_panel is None:
            return
        from pathlib import Path

        from PySide6.QtWidgets import QFileDialog, QMessageBox

        if not self._source_file or not Path(self._source_file).is_file():
            QMessageBox.warning(
                self,
                t("Export LAS/LAZ"),
                t("Export requires a single source LAS/LAZ file."),
            )
            return
        rules = [dict(r) for r in self._edit_panel.rules()]
        if not rules:
            QMessageBox.warning(
                self,
                t("Export LAS/LAZ"),
                t("No classification rules to apply."),
            )
            return
        src_file = str(self._source_file)
        default_name = f"{Path(src_file).stem}_reclassified.laz"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            t("Export Reclassified Point Cloud"),
            default_name,
            "LAZ (*.laz);;LAS (*.las)",
        )
        if not dest:
            return

        self._edit_panel.set_status(t("Exporting reclassified cloud..."))

        def _work(cancelled):
            import laspy

            from lynceus.processing.class_rules import apply_class_rules

            max_target = max(
                (int(r.get("target_class", 0)) for r in rules if r.get("enabled", True)),
                default=0,
            )
            total_changed = 0
            with laspy.open(src_file) as reader:
                hdr = reader.header.copy()
                if max_target > 31 and hdr.point_format.id < 6:
                    hdr.point_format = laspy.PointFormat(6)
                    hdr.version = laspy.header.Version(1, 4)
                with laspy.open(dest, mode="w", header=hdr) as writer:
                    for chunk in reader.chunk_iterator(500_000):
                        if cancelled.is_set():
                            return None
                        xyz = np.column_stack(
                            (
                                np.asarray(chunk.x, dtype=np.float64),
                                np.asarray(chunk.y, dtype=np.float64),
                                np.asarray(chunk.z, dtype=np.float64),
                            )
                        )
                        cls_in = np.asarray(chunk.classification, dtype=np.uint8)
                        cls_out = apply_class_rules(xyz, cls_in, rules)
                        total_changed += int(np.sum(cls_out != cls_in))
                        if hdr.point_format.id != reader.header.point_format.id:
                            rec = laspy.ScaleAwarePointRecord.zeros(
                                len(chunk), header=hdr
                            )
                            rec.x = chunk.x
                            rec.y = chunk.y
                            rec.z = chunk.z
                            rec.classification = cls_out
                            writer.write_points(rec)
                        else:
                            chunk.classification = cls_out
                            writer.write_points(chunk)
            return total_changed

        def _done(total_changed) -> None:
            if total_changed is None:
                return
            msg = t("Exported ({n} pts changed).").format(n=f"{int(total_changed):,}")
            if self._edit_panel is not None:
                self._edit_panel.set_status(msg)
            QMessageBox.information(
                self,
                t("Export LAS/LAZ"),
                f"{Path(dest).name}\n{msg}",
            )

        def _err(exc_msg: str) -> None:
            if self._edit_panel is not None:
                self._edit_panel.set_status(str(exc_msg))
            QMessageBox.critical(self, t("Export LAS/LAZ"), str(exc_msg))

        self.start_async_load(_work, _done, _err, show_loading=False)

    def _on_density_changed(self, value: int) -> None:
        self._density_label.setText(f"{value}%")
        self._gl.set_density(value)

    def _on_size_changed(self, value: int) -> None:
        self._gl.set_point_size(value)

    def _on_loaded(self, data) -> None:
        if data is None:
            self.show_placeholder(t("No data available"))
            self._stats_chip.hide()
            self._close_section()
            return
        positions, rgb, classes = data[:3]
        display_order = data[3]
        for idx in range(self._color_combo.count() - 1, -1, -1):
            item_data = str(self._color_combo.itemData(idx) or "")
            if item_data.startswith("scalar:"):
                self._color_combo.removeItem(idx)
        extra_scalars = getattr(getattr(self, "_loader", None), "extra_scalars", {}) or {}
        self._gl.set_extra_scalars(extra_scalars)
        for name in extra_scalars:
            self._color_combo.addItem(self._format_scalar_label(name), f"scalar:{name}")
        if extra_scalars:
            self._color_combo.setMinimumWidth(140)
        rgb_index = self._color_combo.findData("rgb")
        class_index = self._color_combo.findData("classification")
        self._color_combo.model().item(rgb_index).setEnabled(rgb is not None)
        self._color_combo.model().item(class_index).setEnabled(classes is not None)
        if classes is not None:
            mode, color_index = "classification", class_index
        elif rgb is not None:
            mode, color_index = "rgb", rgb_index
        else:
            mode, color_index = "elevation", self._color_combo.findData("elevation")
        self._color_combo.blockSignals(True)
        self._color_combo.setCurrentIndex(color_index)
        self._color_combo.blockSignals(False)
        self._placeholder.hide()
        self.mark_content()
        self._progress.show()
        # The GL viewport shows as soon as data is decoded (never alongside
        # the placeholder: both expand, and that split the window half/half).
        # Showing it also creates the GL context, which the upload timer
        # needs: a hidden QOpenGLWidget never initializes and the points
        # would wait forever with "Loading..." on screen.
        self._gl.show()
        self._gl.set_point_size(self._size_slider.value())
        self._class_button.setVisible(mode == "classification")
        self._rebuild_class_menu(classes)
        self._gl.set_points(positions, rgb, classes, display_order, mode)
        self._source_origin = np.asarray(
            getattr(getattr(self, "_loader", None), "origin", np.zeros(3)),
            dtype=np.float64,
        )
        self._original_positions = positions
        self._original_rgb = rgb
        self._original_classes = (
            np.asarray(classes, dtype=np.uint8).copy() if classes is not None else None
        )
        self._loaded_label.setText(f"{self._gl.point_count():,} pts")
        self._stats_positions = positions
        self._stats_classes = classes
        self._refresh_stats_chip()
        self._apply_class_filter()
        self._place_edit_panel()

    def _request_gl_upload(self) -> None:
        source_positions = self._gl._source_positions
        if source_positions is None:
            return
        color_mode = self._gl.color_mode()
        # Keep all points in the 16 B/pt VBO; the vertex shader filters classes
        # via uClassVisible[256] in 0 ms without rebuilding GPU buffers.
        positions = source_positions
        rgb = self._gl._source_rgb
        classes = self._gl._source_classes
        scalar_source = None
        if color_mode.startswith("scalar:"):
            scalar_name = color_mode[len("scalar:") :]
            raw_scalar = (getattr(self._gl, "_source_scalars", None) or {}).get(
                scalar_name
            )
            if raw_scalar is not None and raw_scalar.shape[0] == source_positions.shape[0]:
                scalar_source = raw_scalar
        self._gl.cancel_pending_points_upload()
        total = positions.shape[0]
        if total == 0:
            self._progress.hide()
            self._gl.hide()
            self._loaded_label.setText(self._count_label(0))
            self.show_placeholder(t("No classes selected"))
            return
        count = max(1, int(total * self._gl.density() / 100))
        order = self._gl._display_order
        if (
            (count < total or total > self._gl.lod_target_points)
            and (order is None or order.shape[0] != total)
        ):
            order = _shuffled_order(total)
            self._gl._display_order = order

        def prepare(cancelled):
            if cancelled.is_set():
                return None
            from lynceus.ui.viewers.point_cloud_loader import _pack_vertices_rgba8

            indices = (
                order[:count]
                if (count < total or (order is not None and total > self._gl.lod_target_points))
                else None
            )
            selected_positions = positions if indices is None else positions[indices]
            selected_rgb = rgb if indices is None or rgb is None else rgb[indices]
            selected_classes = (
                classes if indices is None or classes is None else classes[indices]
            )
            selected_scalar = (
                scalar_source
                if indices is None or scalar_source is None
                else scalar_source[indices]
            )
            data = _pack_vertices_rgba8(
                selected_positions,
                selected_rgb,
                selected_classes,
                color_mode,
                scalar_values=selected_scalar,
            )
            if selected_scalar is not None:
                valid = np.isfinite(selected_scalar) & (
                    selected_scalar != np.float32(-9999.0)
                )
                if np.any(valid):
                    z_min = float(selected_scalar[valid].min())
                    z_max = float(selected_scalar[valid].max())
                else:
                    z_min, z_max = 0.0, 1.0
            else:
                z_min = float(selected_positions[:, 2].min())
                z_max = float(selected_positions[:, 2].max())
            return data, count, z_min, z_max

        def prepared(result) -> None:
            if result is None:
                return
            data, point_count, z_min, z_max = result
            self._update_elevation_legend(z_min, z_max)
            self._progress.show()
            self._gl.queue_points_upload(data, point_count)

        self.start_async_load(
            prepare,
            prepared,
            lambda exc: self.show_placeholder(
                t("Error preparing point-cloud preview: {exc}").format(
                    exc=exc)
            ),
            show_loading=False,
        )

    def _on_gl_uploaded(self, point_count: int) -> None:
        self._progress.hide()
        self._placeholder.hide()
        self._gl.show()
        self._loaded_label.setText(self._count_label(point_count))
        self.setWindowTitle(
            f"{viewer_title(self._kind)} ({point_count:,} pts)"
            + (f" — {self._product_title}" if self._product_title else "")
        )

    def _count_label(self, point_count: int) -> str:
        """``N pts``, or ``N / M pts`` when the class filter hides points."""
        if self._gl.active_class_codes() is None:
            return f"{point_count:,} pts"
        source = self._gl.source_point_count()
        if source <= point_count:
            return f"{point_count:,} pts"
        return f"{point_count:,} / {source:,} pts"

    def _on_gl_upload_failed(self, message: str) -> None:
        self._progress.hide()
        self._gl.hide()
        self._class_legend.hide()
        self._elev_legend.hide()
        self._stats_chip.hide()
        self._close_section()
        self.show_placeholder(
            t("Error uploading points to the GPU: {exc}").format(exc=message)
        )

    def _on_gl_render_failed(self, message: str) -> None:
        self._progress.hide()
        self._gl.hide()
        self._class_legend.hide()
        self._elev_legend.hide()
        self._stats_chip.hide()
        self._close_section()
        self.show_placeholder(
            t("Error rendering points on the GPU: {exc}").format(exc=message)
        )

    def _on_failed(self, message: str) -> None:
        self._gl.hide()
        self._class_legend.hide()
        self._elev_legend.hide()
        self._stats_chip.hide()
        self._close_section()
        self.show_placeholder(message)

# Registration uses domain PortType values as the single data contract.
for _kind in ("point_cloud", "classified_point_cloud", "tiles"):
    register(_kind, PointCloud3DViewer)
