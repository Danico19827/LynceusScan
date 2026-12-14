# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
import importlib
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from lynceus.processing.controller import (
    PipelineCallbacks,
    PipelineController,
    resolve_output_root,
)
from lynceus.processing.graph_scope import wired_node_ids
from lynceus.graph_clipboard import (
    decode_subgraph,
    encode_subgraph,
    extract_subgraph,
)
from lynceus.nodes._variants import strategy_options
from lynceus.plugins.locale import t
from lynceus.plugins.registry import manager
from lynceus.ui.nodes import canvas_queue as _queue
from lynceus.ui.nodes import canvas_serializer as _serializer
from lynceus.ui.nodes.canvas_toolbar import CanvasToolbar
from lynceus.ui.nodes.node_item import (
    PORT_PROTRUSION,
    STATUS_IDLE,
    STATUS_PROCESSING,
    NodeItem,
)
from lynceus.ui.nodes.node_library import NODE_MIME_TYPE
from lynceus.ui.nodes.wire_routing import (
    bezier_path,
    closest_segment_index,
    route_wire_path,
    wire_midpoint_arrow,
)
from lynceus.ui.settings_keys import (
    OUTPUT_ROOT_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
    SNAP_KEY,
)
from lynceus.ui.nodes.ports import Port
from lynceus.ui.nodes.widget_factory import create_node_item
from lynceus.ui.nodes.widgets.strategy import StrategyNodeItem
from lynceus.nodes.ports import get_port_color, port_metadata

MIN_ZOOM = 0.1
MAX_ZOOM = 5.0
ZOOM_STEP = 1.25

TOOLBAR_MARGIN = 8
CHIP_MARGIN = 10

NOTICE_MARGIN = 10
NOTICE_MAX_WIDTH = 360
NOTICE_ROW_MAX_TEXT = 300
NOTICE_AUTOHIDE_MS = 7000
NOTICE_MAX_ROWS = 25
PERSISTENT_NOTICE_KINDS = ("warning", "error")
#: Longest failure reason shown per node in the end-of-run report (chars);
#: engine reasons can carry an OOM hint, the full text stays on disk.
FAILURE_REASON_MAX = 200

# Textual progress markers ("Tiling... 14%", "DTM 3/51 | CHM 2/51"): once a
# transient row is updated with such a message it stops auto-hiding, so it
# never flickers during sparse (>autohide gap) heavy phases. It is removed
# explicitly when the run finishes/cancels. The tiling message carries a
# rate suffix ("Tiling... 14% (2.5 M pts/s)"); the optional tail keeps it
# pinned.
_PROGRESS_RE = re.compile(r"%(\s*\(.*\))?$|\d+/\d+", re.IGNORECASE)

WIRE_COLOR = QColor("#8a93a6")
WIRE_GHOST_COLOR = QColor("#3a465c")
WIRE_WIDTH = 2.0
WIRE_HIT_WIDTH = 10.0
WIRE_HIT_MARGIN = 12
WIRE_SNAP_RADIUS = 22.0

# Dim the live canvas while edits are staged against an isolated run snapshot.
PENDING_OPACITY = 0.55

# Undo/redo history (item 9): snapshot-based document history. The stack holds
# committed states (history[cursor] == the live graph); a mutation replaces the
# current slot while it falls inside the merge window, so continuous gestures
# (drags, typing, spin boxes) collapse into a single undo step.
UNDO_LIMIT = 100
UNDO_MERGE_WINDOW = 0.35

# Canvas dot-grid settings (scene units).
GRID_MINOR = 20
GRID_MAJOR_EVERY = 5
SNAP_STEP = GRID_MINOR
CANVAS_BG = QColor("#0b0f1a")
DOT_MINOR_COLOR = QColor(38, 46, 64)
DOT_MAJOR_COLOR = QColor(58, 70, 92)
ORIGIN_COLOR = QColor(47, 58, 79, 110)
# LOD: grid dots fade according to screen-space spacing. Between *_FADE_IN and
# *_FADE_OUT the color interpolates toward the background; below *_FADE_OUT the
# level is skipped.
MINOR_FADE_IN_PX = 14.0
MINOR_FADE_OUT_PX = 7.0
MAJOR_FADE_IN_PX = 8.0
MAJOR_FADE_OUT_PX = 3.0
MAX_DOTS_PER_LEVEL = 60_000


class _WireHandleItem(QGraphicsEllipseItem):
    """Draggable manual bend-point handle on a connection cable with alignment snap."""

    _SNAP_PX = 8.0

    def __init__(self, connection: "Connection", index: int, pos: QPointF, color: QColor, canvas_view):
        super().__init__(-4.5, -4.5, 9.0, 9.0)
        self._conn = connection
        self._index = index
        self._canvas = canvas_view
        self._color = color
        self._snapping = False
        self._hovered = False
        self.setPos(pos)
        self.setBrush(QBrush(color))
        self.setPen(QPen(QColor("#181a20"), 1.5))
        self.setZValue(15)
        self.setAcceptHoverEvents(True)
        self.setVisible(False)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip(t("Drag to route cable (auto-snaps to H/V) · Double-click to remove"))

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.setRect(-6.0, -6.0, 12.0, 12.0)
        self.setBrush(QBrush(self._color.lighter(130)))
        self._conn.path_item.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.setRect(-4.5, -4.5, 9.0, 9.0)
        self.setBrush(QBrush(self._color))
        QTimer.singleShot(80, self._conn.path_item.update)
        super().hoverLeaveEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and not self._snapping:
            # Snap X/Y within 8 px to neighbor points (start, end, adjacent waypoints)
            pos = QPointF(value)
            start = self._canvas._port_scene_pos(self._conn.source)
            end = self._canvas._port_scene_pos(self._conn.target)
            pts = [start, *self._conn.waypoints, end]
            neighbors = [pts[self._index], pts[self._index + 2]]
            for nb in neighbors:
                if abs(pos.x() - nb.x()) <= self._SNAP_PX:
                    pos.setX(nb.x())
                if abs(pos.y() - nb.y()) <= self._SNAP_PX:
                    pos.setY(nb.y())
            return pos
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            if 0 <= self._index < len(self._conn.waypoints):
                self._conn.waypoints[self._index] = self.pos()
                self._canvas._update_connection_path(self._conn)
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        self._canvas._graph_mutated("wire_bend")

    def mouseDoubleClickEvent(self, event) -> None:
        self._canvas._remove_wire_waypoint(self._conn, self._index)
        event.accept()

    def contextMenuEvent(self, event) -> None:
        menu = QMenu()
        rm_act = menu.addAction(t("Remove bend point"))
        clr_act = menu.addAction(t("Clear all bends"))
        chosen = menu.exec(event.screenPos())
        if chosen is rm_act:
            self._canvas._remove_wire_waypoint(self._conn, self._index)
        elif chosen is clr_act:
            self._canvas._clear_wire_waypoints(self._conn)
        event.accept()


class WirePathItem(QGraphicsPathItem):
    """Cable graphics item with directional arrowhead, hover highlight, and bend points."""

    def __init__(
        self,
        on_disconnect: Callable[[], None] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._on_disconnect = on_disconnect
        self.connection: Connection | None = None
        self._hovered = False
        self._drop_highlighted = False
        self.setAcceptHoverEvents(True)

    def set_drop_highlight(self, active: bool) -> None:
        """Highlight wire as an active splice drop target."""
        active = bool(active)
        if active != self._drop_highlighted:
            self._drop_highlighted = active
            self.setZValue(10 if active else -1)
            self.update()

    def boundingRect(self) -> QRectF:
        pad = WIRE_HIT_WIDTH * 0.5 + 8.0
        return super().boundingRect().adjusted(-pad, -pad, pad, pad)

    def shape(self) -> QPainterPath:
        path = self.path()
        if path.isEmpty():
            return path
        stroker = QPainterPathStroker()
        stroker.setWidth(WIRE_HIT_WIDTH)
        stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        return stroker.createStroke(path)

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.setZValue(10)
        if self.connection is not None:
            for h in self.connection.handles:
                h.setVisible(True)
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.setZValue(-1)
        self.update()
        if self.connection is not None:
            QTimer.singleShot(80, self.update)
        super().hoverLeaveEvent(event)

    def _is_focused(self) -> bool:
        if self._hovered or self._drop_highlighted or self.isSelected():
            return True
        if self.connection is None:
            return False
        if (
            self.connection.source.node.isSelected()
            or self.connection.target.node.isSelected()
        ):
            return True
        return any(getattr(h, "_hovered", False) for h in self.connection.handles)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        base_pen = self.pen()
        highlighted = self._is_focused()
        if self.connection is not None:
            for h in self.connection.handles:
                if h.isVisible() != highlighted:
                    h.setVisible(highlighted)
        if highlighted:
            pen = QPen(base_pen)
            pen.setWidthF(base_pen.widthF() + 1.6)
            pen.setColor(base_pen.color().lighter(125))
            painter.setPen(pen)
        else:
            painter.setPen(base_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = self.path()
        painter.drawPath(path)

        if highlighted:
            arrow = wire_midpoint_arrow(path, size=9.0)
            if arrow is not None:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(base_pen.color().lighter(130)))
                painter.drawPolygon(arrow)

    def mouseDoubleClickEvent(self, event) -> None:
        if self.connection is not None:
            views = self.scene().views() if self.scene() else []
            if views and hasattr(views[0], "_add_wire_waypoint"):
                views[0]._add_wire_waypoint(self.connection, event.scenePos())
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu()
        views = self.scene().views() if self.scene() else []
        canvas_view = views[0] if views and hasattr(views[0], "_add_wire_waypoint") else None
        insert_act = (
            menu.addAction(t("Insert node..."))
            if canvas_view and self.connection
            else None
        )
        if insert_act:
            menu.addSeparator()
        add_bend_act = (
            menu.addAction(t("Add bend point")) if canvas_view and self.connection else None
        )
        clear_bends_act = (
            menu.addAction(t("Clear bends"))
            if canvas_view and self.connection and self.connection.waypoints
            else None
        )
        if add_bend_act or clear_bends_act:
            menu.addSeparator()
        disconnect_act = menu.addAction(t("Disconnect"))
        chosen = menu.exec(event.screenPos())
        if chosen is insert_act and canvas_view and self.connection:
            canvas_view._open_insert_on_wire_popup(
                self.connection, event.scenePos(), event.screenPos()
            )
        elif chosen is add_bend_act and canvas_view and self.connection:
            canvas_view._add_wire_waypoint(self.connection, event.scenePos())
        elif chosen is clear_bends_act and canvas_view and self.connection:
            canvas_view._clear_wire_waypoints(self.connection)
        elif chosen is disconnect_act and callable(self._on_disconnect):
            self._on_disconnect()
        event.accept()


@dataclass
class Connection:
    """Visual connection between an output port and an input port."""

    source: Port
    target: Port
    path_item: QGraphicsPathItem
    waypoints: list[QPointF] = field(default_factory=list)
    handles: list = field(default_factory=list)


class NodeGraphScene(QGraphicsScene):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setSceneRect(-1_000_000, -1_000_000, 2_000_000, 2_000_000)


class _LabelEditor(QLineEdit):
    """Inline node-label editor displayed over the node header."""

    cancelled = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)


from lynceus.ui.nodes.canvas_preflight import (
    _run_preferences,
    _setting_bool,
    apply_merge_floor_on_canvas,
    apply_node_config_on_canvas,
    apply_segments_on_canvas,
    focus_loader_on_canvas,
    merge_enabled_for_canvas,
    run_preflight_for_canvas,
)
from lynceus.ui.nodes.notice_tray import (
    NOTICE_KIND_COLORS as NOTICE_KIND_COLORS,
    _NoticeTray as _NoticeTray,
    _notice_family as _notice_family,
    _notice_node as _notice_node,
    failure_report_text as failure_report_text,
)


class NodeCanvasView(QGraphicsView):
    """Node canvas with zoom, pan, drag-and-drop, and pipeline delegation."""

    zoomChanged = Signal(float)
    message_requested = Signal(str, str)  # text, kind ("info"|"action"|"success"|"error")
    graph_changed = Signal()
    node_selected = Signal(object)  # NodeItem | None.
    nodes_selected = Signal(object)  # list[NodeItem]: multi-selection panel.
    node_status_changed = Signal(object, str)
    load_tile_count = Signal(int)
    outputs_updated = Signal(object)  # list[OutputProduct].
    qgis_project_ready = Signal(str)  # session .qgz path after the sweep.
    pipeline_started = Signal()
    pipeline_finished = Signal(dict, list, int, list, dict)  # outputs, tile_results, failed, tiles, metrics
    pipeline_cancelled = Signal()
    pipeline_closed = Signal()  # pool torn down: next queued run may start
    pipeline_progress = Signal(int, int)  # done, total
    inspector_refresh_requested = Signal()  # Refresh the selected node.
    segment_started = Signal(int, int, int)  # k, n, point count of the batch.
    segment_outputs_changed = Signal(int, int, object)  # k, n, batch outputs dict.
    consolidated_outputs_ready = Signal(object)  # final/merged outputs dict.
    barrier_outputs_changed = Signal(str, object)  # iid, barrier payload.
    barrier_started = Signal(str)  # iid of the dispatched barrier.
    download_progress = Signal(str)  # live download progress summary.
    node_preview_requested = Signal(str, str)  # path, node EN name (bridge preview).
    open_preferences_requested = Signal(str)  # preferences section name (EN).
    history_changed = Signal(bool, bool)  # can_undo, can_redo (item 9).
    history_applied = Signal()  # after undo/redo restored a document.

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._scene = NodeGraphScene(self)
        self.setScene(self._scene)
        from lynceus.ui.fonts import font_changed
        from lynceus.ui.theming import theme_changed

        theme_changed.connect(self._on_theme_changed)
        font_changed.connect(self._on_font_changed)
        # Native scene changes (Ctrl+click multi-select, rubber band,
        # background-click deselect) bypass the item signals: funnel every
        # change through the inspector rule here (single -> item, several ->
        # multi panel, zero -> placeholder).
        self._syncing_selection = False
        self._selected_item = None
        self._inspector_multi = None
        self._inspector_busy = False
        self._scene.selectionChanged.connect(self._sync_inspector_to_scene)
        self.setAcceptDrops(True)
        # Drag events are delivered to the viewport widget: without this,
        # Qt logs "drag leave received before drag enter" on every
        # library drop (harmless, but noisy).
        self.viewport().setAcceptDrops(True)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Left-drag on empty space draws a selection band (Ctrl adds to the
        # current selection); the middle button keeps panning (handled in
        # mousePressEvent before the base class sees the event).
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._node_items: list[NodeItem] = []
        self._note_items: list = []
        self._connections: list[Connection] = []
        self._panning = False
        self._space_held = False
        self._pan_start = QPointF()
        self._pan_h_start = 0
        self._pan_v_start = 0
        self._wire_source: Port | None = None
        self._wire_unplugged_from: Port | None = None
        self._wire_snap_target: Port | None = None
        self._ghost_item: QGraphicsPathItem | None = None
        self._quick_insert_popup = None
        self._quick_insert_scene_pos: QPointF | None = None
        self._replace_popup = None
        self._replace_target_item: NodeItem | None = None
        self._wire_insert_popup = None
        self._wire_insert_ctx: tuple[Connection, QPointF] | None = None
        self._drop_highlight_node: NodeItem | None = None
        self._drop_highlight_wire: WirePathItem | None = None
        self._pending_view: tuple[float, float, float] | None = None
        self._note_editor = None
        self._note_editor_item = None
        self._item_by_iid: dict[str, NodeItem] = {}
        self._snap_enabled = _setting_bool(SNAP_KEY, True)
        # Group (subgraph) navigation stack: empty at root level.
        self._group_stack: list[dict] = []
        self._active_group_children: dict[str, list[str]] = {}
        self._flat_node_states: dict[str, str] = {}
        # Restoring a graph must not auto-select an item before its config is
        # available to the Inspector.
        self._restoring = False
        # Undo/redo document history (item 9). Empty until seeded by
        # clear_history(); _undo_active suppresses recording during restores.
        self._history: list[dict] = []
        self._cursor = 0
        self._undo_active = False
        self._merge_since: float | None = None
        self._last_kind: str | None = None  # kind of the recorded mutation
        self._op_kind: str | None = None  # overrides kind during a batch op
        # Session root for the loaded project; None uses the loose output root.
        self.session_root = None

        # Inline label editor; None means inactive.
        self._label_editor: _LabelEditor | None = None
        self._label_editor_item: NodeItem | None = None

        self._pipeline = PipelineController()

        # Active-run state. While running, edits are staged against the graph
        # snapshot and are applied or discarded when the run finishes.
        self._run_active = False
        self._graph_snapshot: dict | None = None
        # File-queue driver: None, or {"iid", "files", "index", "results",
        # "order", "nodes", "edges", "configs", "source_paths", "prefs",
        # "stop", "got_finished"}. One engine run per file, chained from
        # the post-cleanup closed signal (never from finished: the old
        # pool is still alive until cleanup joins it).
        self._file_queue: dict | None = None
        self._queue_flat: list = []
        # Live gallery: per-barrier products published at completion
        # ({iid: [OutputProduct]}), plus whether a segment batch owns the
        # phase display (batches publish authoritatively at batch end).
        self._live_products: dict[str, list] = {}
        self._batch_active = False
        self._had_segments = False
        self._segment_products: dict = {}
        self._flat_products: list = []
        self._latest_node_outputs: dict[str, str] = {}
        # Provisional-styling FYI: shown once per run at the first
        # pre-finish publish, removed when the run ends.
        self._live_notice_shown = False
        self._live_notice_text = ""

        # EULA gates: the UI gate may show dialogs; the controller gate runs in
        # the worker and must never touch Qt.
        self.consent_gate: Callable[[str], tuple[bool, str | None]] | None = None

        self._install_toolbar()
        self._install_group_ui()
        self._toolbar.btn_snap.setChecked(self._snap_enabled)
        self._install_zoom_shortcuts()
        self._install_delete_shortcuts()
        self._install_clipboard_shortcuts()
        self._install_history_shortcuts()
        self.clear_history()

        self.node_status_changed.connect(self._on_node_status)
        self.load_tile_count.connect(self._on_load_tile_count)
        self.pipeline_finished.connect(self._on_pipeline_finished)
        self.pipeline_cancelled.connect(self._on_pipeline_cancelled)
        self.pipeline_closed.connect(self._on_pipeline_closed)
        self.segment_started.connect(self._on_segment_started)
        self.segment_outputs_changed.connect(self._on_segment_outputs)
        self.consolidated_outputs_ready.connect(self._on_consolidated_outputs)
        self.barrier_outputs_changed.connect(self._on_barrier_outputs)
        self.barrier_started.connect(self._on_barrier_started)
        self.download_progress.connect(self._on_download_progress)
        self.graph_changed.connect(self._update_pending_chip)

        self._install_status_chip()
        self._install_notice_tray()
        self.message_requested.connect(self._feed_notice)
        self.pipeline_started.connect(self._on_pipeline_started_tray)
        # Fit/reset/zoom change viewport scrollbars; the scrollarea reflows
        # them one event-loop tick later, so overlays re-anchor deferred.
        self.zoomChanged.connect(self._schedule_reanchor)
        self.viewport().installEventFilter(self)

    def _schedule_reanchor(self, *_args) -> None:
        """Re-anchor overlays after the scrollbars reflow.

        Called on every view change (fit/reset/zoom/wheel/restore). ``zoomChanged``
        fires before the scrollarea has resized the viewport, so the actual
        repositioning runs one event-loop tick later.
        """
        QTimer.singleShot(0, self, self._reanchor_overlays)

    def _reanchor_overlays(self) -> None:
        self._position_status_chip()
        self._position_notice_tray()

    def set_consent_gates(self, gate_ui, gate_worker) -> None:
        """Install UI and worker-thread consent gates from MainWindow.

        The UI gate may show dialogs when adding nodes. The worker gate returns
        a blocking reason and must not access Qt.
        """
        self.consent_gate = gate_ui
        self._pipeline.eula_checker = gate_worker

    # ------------------------------------------------------------------
    # Pending edits during a run (lightweight staging)
    # ------------------------------------------------------------------

    def is_run_active(self) -> bool:
        """Return whether a run is active on the GUI thread."""
        return self._run_active

    def _set_run_pending(self, active: bool) -> None:
        from lynceus.ui.nodes import canvas_staging

        canvas_staging.set_run_pending(self, active)

    def _clear_run_pending(self) -> None:
        from lynceus.ui.nodes import canvas_staging

        canvas_staging.clear_run_pending(self)

    def _pending_has_changes(self) -> bool:
        from lynceus.ui.nodes import canvas_staging

        return canvas_staging.pending_has_changes(self)

    def _install_status_chip(self) -> None:
        """Discreet corner chips while a run lasts.

        They stay out of the toolbar's way: read-only (mouse-transparent),
        positioned over the viewport and NEVER replaced by other messages.
        """
        self._pending_chip = QLabel("", self.viewport())
        self._pending_chip.setObjectName("canvasStatusChip")
        self._pending_chip.setProperty("origText_en", "Changes pending")
        self._pending_chip.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self._pending_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pending_chip.setVisible(False)

        # Segment progress chip ("Segment 2/5 · N points"), shown above the
        # pending-edits chip while a segmented run is queuing/processing.
        self._segment_chip = QLabel("", self.viewport())
        self._segment_chip.setObjectName("canvasSegmentChip")
        self._segment_chip.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self._segment_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._segment_chip.setVisible(False)

        self._download_chip = QLabel("", self.viewport())
        self._download_chip.setObjectName("canvasSegmentChip")
        self._download_chip.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self._download_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._download_chip.setVisible(False)

    def _position_status_chip(self) -> None:
        chip = getattr(self, "_pending_chip", None)
        if chip is None:
            return
        viewport = self.viewport()
        y_bottom = viewport.height() - CHIP_MARGIN
        for extra in (
            getattr(self, "_segment_chip", None),
            getattr(self, "_download_chip", None),
        ):
            if extra is not None and extra.isVisible():
                extra.adjustSize()
                extra.move(
                    viewport.width() - extra.width() - CHIP_MARGIN,
                    y_bottom - extra.height(),
                )
                y_bottom -= extra.height() + CHIP_MARGIN
        chip.adjustSize()
        chip.move(
            viewport.width() - chip.width() - CHIP_MARGIN,
            y_bottom - chip.height(),
        )

    def _install_notice_tray(self) -> None:
        """Stacked notice chips anchored above the pending-changes chip."""
        self._notice_tray = _NoticeTray(self)

    def _on_pipeline_started_tray(self) -> None:
        tray = getattr(self, "_notice_tray", None)
        if tray is not None:
            tray.clear_all()
            tray.set_run_active(True)

    def _feed_notice(self, text: str, kind: str) -> None:
        tray = getattr(self, "_notice_tray", None)
        if tray is None or not text:
            return
        tray.add_notice(text, kind)

    def post_notice(self, text: str, kind: str = "info") -> None:
        """Public entry point for a persistent canvas notice (item 45, etc.).

        Persistent kinds (warning/error) stay until dismissed; callers must
        run this on the GUI thread.
        """
        self._feed_notice(text, kind)

    def _maybe_show_live_notice(self) -> None:
        """One FYI per run: pre-finish products render with generic styles.

        Anything visible before the run ends lacks its final `.qml` sidecar
        (generated post-DAG), so the viewer falls back to generic styling
        until the closing publish refreshes it. Shown once, removed when
        the run ends (finish/cancel/queue close).

        English by policy: engine/run notices stay in English (operators
        share them verbatim); only the surrounding UI chrome is translated.
        """
        if self._live_notice_shown:
            return
        self._live_notice_shown = True
        tray = getattr(self, "_notice_tray", None)
        if tray is None:
            return
        self._live_notice_text = (
            "Provisional styling: product previews use generic styles "
            "until the run finishes."
        )
        tray.add_notice(self._live_notice_text, "warning")

    def _hide_live_notice(self) -> None:
        text = getattr(self, "_live_notice_text", "")
        tray = getattr(self, "_notice_tray", None)
        if tray is not None and text:
            tray.discard(text)
        self._live_notice_text = ""

    def _position_notice_tray(self) -> None:
        tray = getattr(self, "_notice_tray", None)
        if tray is None or not tray.isVisible():
            return
        viewport = self.viewport()
        chip = getattr(self, "_pending_chip", None)
        seg_chip = getattr(self, "_segment_chip", None)
        dl_chip = getattr(self, "_download_chip", None)
        tray.adjustSize()
        y = viewport.height() - tray.height() - NOTICE_MARGIN
        offset = 0
        for extra in (seg_chip, dl_chip, chip):
            if extra is not None and extra.isVisible():
                offset += extra.height() + CHIP_MARGIN
        y -= offset
        x = viewport.width() - tray.width() - NOTICE_MARGIN
        tray.move(max(NOTICE_MARGIN, x), max(NOTICE_MARGIN, y))

    def _update_pending_chip(self) -> None:
        """Show the status chip only while a run has pending edits."""
        chip = getattr(self, "_pending_chip", None)
        if chip is None:
            return
        if self._run_active and self._pending_has_changes():
            chip.setText(t("Changes pending"))
            self._position_status_chip()
            chip.setVisible(True)
        else:
            chip.hide()
        self._position_notice_tray()

    def _ask_apply_pending(self) -> None:
        from lynceus.ui.nodes import canvas_staging

        canvas_staging.ask_apply_pending(self)

    def _discard_pending_changes(self) -> None:
        from lynceus.ui.nodes import canvas_staging

        canvas_staging.discard_pending_changes(self)

    # ------------------------------------------------------------------
    # Live state (GUI thread)
    # ------------------------------------------------------------------

    def _on_node_status(self, item: NodeItem, status: str) -> None:
        item.set_status(status)

    def _on_load_tile_count(self, count: int) -> None:
        for item in self._node_items:
            if item.node_id() == "lynceus.nodes.lidar.source.load_las_laz":
                item.set_tile_count(count)

    def _flatten_products(self, outputs: dict, segment: str | None = None,
                           segment_index: int | None = None,
                           file_overrides: dict | None = None) -> list:
        """Flatten run outputs into gallery products (Qt-free helper).

        ``file_overrides`` maps instance IDs to the file a queue iteration
        actually ran with: lineage basenames and source previews follow the
        iteration file, not the item's stored head.
        """
        failed_nodes = set(
            self._pipeline.session_state.get("failed_nodes", [])
        )
        from lynceus.ui.nodes import canvas_groups

        node_info, custom_labels = canvas_groups.collect_flattened_node_labels(
            self, failed_nodes
        )
        overrides = dict(file_overrides or {})
        source_files: dict[str, str] = {}
        source_paths: dict[str, str] = {}
        for iid, item in self._item_by_iid.items():
            if iid in overrides:
                path = overrides[iid]
            else:
                file_path = getattr(item, "file_path", None)
                if not callable(file_path):
                    continue
                try:
                    path = file_path()
                except Exception:
                    continue
            if path:
                source_files[iid] = Path(path).name
                source_paths[iid] = path
        edges = [
            (c.source.node.iid, c.target.node.iid)
            for c in self._connections
        ]
        from lynceus.ui.outputs_model import flatten_outputs

        return flatten_outputs(
            outputs, node_info, segment=segment,
            segment_index=segment_index, edges=edges,
            custom_labels=custom_labels, source_files=source_files,
            source_paths=source_paths,
        )

    @Slot(int, int, int)
    def _on_segment_started(self, k: int, n: int, points: int) -> None:
        """Show the segment progress chip while batches are queued/processing."""
        self._had_segments = True
        self._batch_active = True
        chip = getattr(self, "_segment_chip", None)
        if chip is None:
            return
        chip.setText(
            t("Segment {k}/{n} · {points} points").format(
                k=k, n=n, points=f"{points:,}"
            )
        )
        chip.setVisible(True)
        self._position_status_chip()

    @Slot(str)
    def _on_download_progress(self, text: str) -> None:
        """Show or hide live download metrics (done/total + MB) in the corner chip."""
        chip = getattr(self, "_download_chip", None)
        if chip is None:
            return
        if text:
            chip.setText(text)
            chip.setVisible(True)
            chip.raise_()
            self._position_status_chip()
        else:
            chip.hide()
        self._position_notice_tray()

    @Slot(int, int, object)
    def _on_segment_outputs(self, k: int, n: int, outputs: dict) -> None:
        """Publish a finished segment's products to the gallery immediately."""
        self._batch_active = False
        if not outputs:
            return
        self._maybe_show_live_notice()
        if self._file_queue is not None:
            # Queue iteration: tag with the file block and accumulate; the
            # gallery refreshes from the accumulated list at each finish.
            label = _queue.queue_file_label(self)
            self._queue_iter = getattr(self, "_queue_iter", [])
            self._queue_iter.extend(self._flatten_products(
                outputs,
                segment=f"{label} · Segment {k}/{n}",
                segment_index=k,
                file_overrides=_queue.queue_override(self),
            ))
            return
        self._segment_products[k] = self._flatten_products(
            outputs,
            segment=f"Segment {k}/{n}",
            segment_index=k,
        )
        self._emit_gallery()

    @Slot(object)
    def _on_consolidated_outputs(self, outputs: dict) -> None:
        """Store the final/merged products (consolidated, no segment tag)."""
        if not outputs:
            return
        self._maybe_show_live_notice()
        # Live entries republished here authoritatively would duplicate.
        for iid in outputs:
            self._live_products.pop(iid, None)
        if self._file_queue is not None:
            self._queue_iter = getattr(self, "_queue_iter", [])
            self._queue_iter.extend(self._flatten_products(
                outputs,
                segment=_queue.queue_file_label(self),
                segment_index=self._file_queue["index"],
                file_overrides=_queue.queue_override(self),
            ))
            return
        for iid, payload in (outputs or {}).items():
            if isinstance(payload, dict) and payload.get("file"):
                self._latest_node_outputs[str(iid)] = str(payload["file"])
        self._flat_products = self._flatten_products(outputs)
        self._emit_gallery()

    @Slot(str, object)
    def _on_barrier_outputs(self, iid: str, payload: dict) -> None:
        """Publish one finished barrier to the gallery immediately.

        Products appear under their node as merges complete (e.g. the CHM
        is previewable while downstream nodes still run) instead of waiting
        for the whole run. Segment batches are skipped: the batch end
        publishes authoritatively and a live entry would duplicate it.
        In file-queue mode the iteration accumulates silently (emitting now
        would hide the previous iterations) and flushes at its finish.
        """
        if not isinstance(payload, dict) or not payload:
            return
        if self._batch_active:
            return
        if self._file_queue is not None:
            flattened = self._flatten_products(
                {iid: payload},
                segment=_queue.queue_file_label(self),
                segment_index=self._file_queue["index"],
                file_overrides=_queue.queue_override(self),
            )
        else:
            flattened = self._flatten_products({iid: payload})
        if not flattened:
            return
        if isinstance(payload, dict) and payload.get("file"):
            self._latest_node_outputs[str(iid)] = str(payload["file"])
        self._maybe_show_live_notice()
        self._live_products[iid] = flattened
        if self._file_queue is None:
            self._emit_gallery()

    @Slot(str)
    def _on_barrier_started(self, iid: str) -> None:
        """Sticky phase chip while a merge/barrier runs (big files).

        Tile counters freeze during a long single merge; the chip names the
        running barrier until the next phase or the finish hides it.
        """
        if self._batch_active:
            return  # the segment chip owns the phase display
        chip = getattr(self, "_segment_chip", None)
        if chip is None:
            return
        item = self._item_by_iid.get(iid)
        try:
            label = item.node_name_en() if item is not None else iid
        except Exception:
            label = iid
        chip.setText(f"Merging {label}...")
        chip.setVisible(True)
        self._position_status_chip()

    def _emit_gallery(self) -> None:
        """Rebuild the gallery from accumulated segment + consolidated products."""
        products = []
        seen: set[tuple] = set()

        def _append_unique(items) -> None:
            for p in items:
                key = (p.iid, p.payload_key, p.path or "", p.segment or "")
                if key in seen:
                    continue
                seen.add(key)
                products.append(p)

        for k in sorted(self._segment_products):
            _append_unique(self._segment_products[k])
        for _iid, live in self._live_products.items():
            _append_unique(live)
        _append_unique(self._flat_products)
        self.outputs_updated.emit(products)

    def _clear_node_statuses(self, only_processing: bool = False) -> None:
        """Return node outlines to the base color.

        ``only_processing`` clears just the pulsing nodes (cancel of a stray
        queued status); otherwise every node goes back to IDLE, so a cancelled
        run never leaves blinking outlines behind.
        """
        for item in self._node_items:
            if not only_processing or item.status() == STATUS_PROCESSING:
                item.set_status(STATUS_IDLE)

    def _on_pipeline_finished(
        self, outputs: dict, tile_results: list, failed: int, tiles: list,
        metrics: dict,
    ) -> None:
        """Publish visualizable products to the gallery on the GUI thread.

        Outputs are indexed by instance ID; failed or removed nodes are omitted.
        Segmented runs already published every segment incrementally and the
        consolidated products via ``consolidated_outputs_ready``; the flat run
        outputs are only re-emitted for non-segmented runs.
        """
        if self._file_queue is not None:
            # Queue iteration: record, stash its gallery block and wait for
            # the post-cleanup closed signal to advance (never here: the
            # pool is still alive until cleanup joins it).
            _queue.record_queue_result(self, outputs, failed, tiles, metrics)
            return
        self._sync_toolbar_state("idle")
        chip = getattr(self, "_segment_chip", None)
        if chip is not None:
            chip.hide()
        dl_chip = getattr(self, "_download_chip", None)
        if dl_chip is not None:
            dl_chip.hide()
        tray = getattr(self, "_notice_tray", None)
        if tray is not None:
            tray.set_run_active(False)
            tray.remove_transient()
        # Safety net: nodes still pulsing after the final statuses (e.g. a node
        # whose "done" never reached the GUI) return to the base outline.
        self._clear_node_statuses(only_processing=True)
        if not self._had_segments:
            for iid, payload in (outputs or {}).items():
                if isinstance(payload, dict) and payload.get("file"):
                    self._latest_node_outputs[str(iid)] = str(payload["file"])
            self._flat_products = self._flatten_products(outputs)
            self._live_products = {}
            self._emit_gallery()
        self._hide_live_notice()

        # Staging: apply/discard the changes made during the run.
        self._ask_apply_pending()

        # Persistent failure summary (item 44): errors in the tray survive
        # until dismissed, unlike the ephemeral status-bar message.
        if failed > 0 and metrics:
            self._feed_notice(self._failure_summary_text(failed, metrics), "error")

    def _failure_summary_text(self, failed: int, metrics: dict) -> str:
        """Persistent end-of-run report: failed nodes, reasons, session."""
        from lynceus.ui.nodes import canvas_groups

        failed_nodes = metrics.get("failed_nodes")
        en_names, custom_labels = canvas_groups.collect_flattened_node_labels(self)
        names: dict = {}
        for iid in failed_nodes or {}:
            item = self._item_by_iid.get(iid)
            if item is not None:
                try:
                    names[iid] = item.display_name()
                    continue
                except Exception:
                    pass
            names[iid] = custom_labels.get(iid) or en_names.get(iid) or iid
        return failure_report_text(
            failed,
            failed_nodes,
            names,
            metrics.get("peak_memory_mb"),
            metrics.get("session_dir") or "",
        )

    def _on_pipeline_cancelled(self) -> None:
        """Reset the toolbar and discard staging after cancellation."""
        if self._file_queue is not None:
            # A queue iteration was cancelled: stop the whole queue; the
            # post-cleanup closed signal finishes with a partial summary.
            self._file_queue["stop"] = True
            return
        self._sync_toolbar_state("idle")
        # A cancelled run leaves nodes in "processing" (the worker never emits
        # a final status): restore every outline to the base color and stop
        # the pulse timers.
        self._clear_node_statuses()
        chip = getattr(self, "_segment_chip", None)
        if chip is not None:
            chip.hide()
        dl_chip = getattr(self, "_download_chip", None)
        if dl_chip is not None:
            dl_chip.hide()
        tray = getattr(self, "_notice_tray", None)
        if tray is not None:
            tray.set_run_active(False)
            tray.remove_transient()
        self._hide_live_notice()
        self._clear_run_pending()

    # ------------------------------------------------------------------
    # File-queue driver (GUI thread, delegated to canvas_queue)
    # ------------------------------------------------------------------

    def _manage_file_queue(self, item) -> None:
        _queue.manage_file_queue(self, item)

    def _record_queue_result(
        self, outputs: dict, failed: int, tiles: list, metrics: dict
    ) -> None:
        _queue.record_queue_result(self, outputs, failed, tiles, metrics)

    def _on_pipeline_closed(self) -> None:
        _queue.on_pipeline_closed(self)

    # ------------------------------------------------------------------
    # Floating toolbar
    # ------------------------------------------------------------------

    def _install_toolbar(self) -> None:
        self._toolbar = CanvasToolbar(self)
        self._toolbar.zoom_in_requested.connect(self.zoom_in)
        self._toolbar.zoom_out_requested.connect(self.zoom_out)
        self._toolbar.reset_requested.connect(self.reset_view)
        self._toolbar.fit_requested.connect(self.fit_content)
        self._toolbar.run_requested.connect(self.run_pipeline)
        self._toolbar.cancel_requested.connect(self.cancel_pipeline)
        self._toolbar.pause_requested.connect(self.pause_pipeline)
        self._toolbar.resume_requested.connect(self.resume_pipeline)
        self._toolbar.snap_toggled.connect(self.set_snap_enabled)
        self._toolbar.layout_requested.connect(self.auto_layout)
        self.zoomChanged.connect(
            lambda scale: self._toolbar.set_zoom_percent(round(scale * 100))
        )
        self._position_toolbar()

    def _position_toolbar(self) -> None:
        if hasattr(self, "_toolbar"):
            self._toolbar.move(TOOLBAR_MARGIN, TOOLBAR_MARGIN)
            if hasattr(self, "_group_breadcrumb"):
                self._group_breadcrumb.move(
                    TOOLBAR_MARGIN,
                    TOOLBAR_MARGIN + self._toolbar.height() + 8,
                )

    def _install_group_ui(self) -> None:
        from lynceus.ui.nodes.canvas_groups import GroupBreadcrumbBar

        self._group_breadcrumb = GroupBreadcrumbBar(self)
        self._group_breadcrumb.level_requested.connect(self.exit_group_to)
        self._position_toolbar()

    def _update_group_breadcrumb(self) -> None:
        if hasattr(self, "_group_breadcrumb"):
            self._group_breadcrumb.update_trail(self._group_stack)
            self._position_toolbar()

    def enter_group(self, group_item) -> None:
        from lynceus.ui.nodes import canvas_groups

        canvas_groups.enter_group(self, group_item)

    def exit_group_to(self, level: int) -> None:
        from lynceus.ui.nodes import canvas_groups

        canvas_groups.exit_to_level(self, level)

    def group_selected(self) -> None:
        if self._focus_is_editing():
            return
        from lynceus.ui.nodes import canvas_groups

        canvas_groups.group_selected(self)

    def ungroup_selected(self) -> None:
        if self._focus_is_editing():
            return
        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        for item in list(self.selected_nodes()):
            if isinstance(item, GroupNodeItem):
                self.ungroup_node(item)

    def ungroup_node(self, group_item) -> None:
        from lynceus.ui.nodes import canvas_groups

        canvas_groups.ungroup_item(self, group_item)

    def _on_port_context_requested(self, port: Port, screen_pos) -> None:
        from lynceus.ui.nodes import canvas_groups
        from lynceus.ui.nodes.widgets.group import _GroupBoundaryItem

        if self._group_stack and isinstance(port.node, _GroupBoundaryItem):
            canvas_groups.show_boundary_port_menu(self, port.node, port, screen_pos)
            return

        menu = QMenu(self)
        if port.kind == "output":
            eligible = [
                n
                for n in self.selected_nodes()
                if n is not port.node and self._find_free_compatible_input(port, n) is not None
            ]
            if eligible:
                connect_act = menu.addAction(
                    t("Connect to {n} selected node(s)").format(n=len(eligible))
                )
                connect_act.triggered.connect(
                    lambda _checked=False, p=port: self._connect_port_to_selected_with_notice(p)
                )
        elif port.kind == "input" and not port.is_full():
            eligible = [
                n
                for n in self.selected_nodes()
                if n is not port.node and self._find_compatible_output(n, port) is not None
            ]
            if eligible:
                connect_act = menu.addAction(
                    t("Connect {n} selected node(s) here").format(n=len(eligible))
                )
                connect_act.triggered.connect(
                    lambda _checked=False, p=port: self._connect_selected_to_input_with_notice(p)
                )

        if self._group_stack and not (port.kind == "input" and port.is_full()):
            if menu.actions():
                menu.addSeparator()
            label = (
                t("Expose as Group Input")
                if port.kind == "input"
                else t("Expose as Group Output")
            )
            expose_act = menu.addAction(label)
            expose_act.triggered.connect(
                lambda _checked=False, p=port: canvas_groups.expose_inner_port(self, p)
            )
            if port.kind == "output":
                batch_out = [
                    n
                    for n in self.selected_nodes()
                    if not isinstance(n, _GroupBoundaryItem) and n.outputs()
                ]
                if port.node in batch_out and len(batch_out) >= 2:
                    batch_expose_act = menu.addAction(
                        t("Expose {n} selected node(s) as Group Output").format(
                            n=len(batch_out)
                        )
                    )
                    batch_expose_act.triggered.connect(
                        lambda _checked=False, p=port: self._expose_selected_outputs_with_notice(p)
                    )

        if menu.actions():
            menu.exec(screen_pos)

    def _apply_pending_view(self) -> None:
        pending = self._pending_view
        if pending is None:
            return
        self._pending_view = None
        scale, cx, cy = pending
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(cx, cy)
        self.zoomChanged.emit(self.transform().m11())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._pending_view is not None:
            QTimer.singleShot(0, self, self._apply_pending_view)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_toolbar()
        self._position_status_chip()
        self._position_notice_tray()
        if self._pending_view is not None and self.isVisible():
            QTimer.singleShot(0, self, self._apply_pending_view)

    # ------------------------------------------------------------------
    # Zoom / view
    # ------------------------------------------------------------------

    def zoom_in(self) -> None:
        self._pending_view = None
        self._zoom_by(ZOOM_STEP)

    def zoom_out(self) -> None:
        self._pending_view = None
        self._zoom_by(1 / ZOOM_STEP)

    def _zoom_by(self, factor: float) -> None:
        new_scale = self.transform().m11() * factor
        if MIN_ZOOM <= new_scale <= MAX_ZOOM:
            self.scale(factor, factor)
            self.zoomChanged.emit(self.transform().m11())

    def fit_content(self) -> None:
        self._pending_view = None
        if not self._node_items and not self._note_items:
            self.reset_view()
            return
        bounds = self._scene.itemsBoundingRect().adjusted(-40, -40, 40, 40)
        self.fitInView(bounds, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoomChanged.emit(self.transform().m11())

    def auto_layout(self, *, fit: bool = True) -> int:
        """Arrange canvas nodes into clean, symmetrical component swimlanes."""
        items = list(self._node_items)
        if not items:
            return 0
        by_iid = {it.iid: it for it in items}
        parents: dict[str, list[str]] = {it.iid: [] for it in items}
        children: dict[str, list[str]] = {it.iid: [] for it in items}
        for conn in self._connections:
            src = conn.source.node.iid
            dst = conn.target.node.iid
            if src in by_iid and dst in by_iid and src != dst:
                if src not in parents[dst]:
                    parents[dst].append(src)
                if dst not in children[src]:
                    children[src].append(dst)

        # Group connected components so independent pipelines stay in clean rows.
        undirected: dict[str, set[str]] = {iid: set() for iid in by_iid}
        for iid in by_iid:
            for p in parents[iid]:
                undirected[iid].add(p)
                undirected[p].add(iid)
        seen: set[str] = set()
        components: list[list[NodeItem]] = []
        orphans: list[NodeItem] = []
        for it in items:
            if it.iid in seen:
                continue
            comp: list[str] = []
            stack = [it.iid]
            seen.add(it.iid)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in undirected[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if len(comp) == 1 and not parents[comp[0]] and not children[comp[0]]:
                orphans.append(by_iid[comp[0]])
            else:
                components.append([by_iid[iid] for iid in comp])

        # Keep component order stable (top-to-bottom by existing Y).
        components.sort(key=lambda c: min(n.pos().y() for n in c))

        col_gap = 100.0
        row_gap = 44.0
        comp_gap = 72.0
        band_y = 0.0
        max_bottom = 0.0

        # Compute global column widths so columns line up cleanly across swimlanes.
        col_widths: dict[int, float] = {}
        comp_layers: list[dict[int, list[NodeItem]]] = []

        for comp in components:
            comp_ids = {n.iid for n in comp}
            depth: dict[str, int] = {}

            def _calc_depth(iid: str, trail: set[str], _cids=comp_ids, _d=depth) -> int:
                if iid in _d:
                    return _d[iid]
                if iid in trail:
                    return 0
                trail.add(iid)
                ps = [p for p in parents[iid] if p in _cids]
                val = (1 + max(_calc_depth(p, trail, _cids, _d) for p in ps)) if ps else 0
                trail.remove(iid)
                _d[iid] = val
                return val

            for n in comp:
                _calc_depth(n.iid, set())

            # Pull source/branch nodes right so they sit immediately before their
            # earliest consumer (prevents long wires spanning empty columns).
            changed = True
            while changed:
                changed = False
                for n in comp:
                    cs = [c for c in children[n.iid] if c in comp_ids]
                    if not cs:
                        continue
                    target_d = min(depth[c] for c in cs) - 1
                    if target_d > depth[n.iid]:
                        depth[n.iid] = target_d
                        changed = True

            layers: dict[int, list[NodeItem]] = {}
            for n in comp:
                d = depth[n.iid]
                layers.setdefault(d, []).append(n)
                w = max(180.0, float(n.boundingRect().width()))
                col_widths[d] = max(col_widths.get(d, 0.0), w)
            comp_layers.append(layers)

        col_x: dict[int, float] = {}
        x_cur = 0.0
        for d in sorted(col_widths):
            col_x[d] = x_cur
            x_cur += col_widths[d] + col_gap

        for layers in comp_layers:
            center_y: dict[str, float] = {}
            placed_tops: list[tuple[NodeItem, float, float]] = []

            for d in sorted(layers):
                col_items = layers[d]
                heights = {
                    n.iid: max(60.0, float(n.boundingRect().height()))
                    for n in col_items
                }
                if d == 0:
                    col_items.sort(key=lambda n: (n.pos().y(), n.pos().x()))
                    y_cur = 0.0
                    tops = []
                    for n in col_items:
                        h = heights[n.iid]
                        tops.append((n, y_cur, h))
                        center_y[n.iid] = y_cur + h * 0.5
                        y_cur += h + row_gap
                else:
                    def _desired_cy(n: NodeItem, _cy=center_y) -> float:
                        ps = [p for p in parents[n.iid] if p in _cy]
                        if ps:
                            return sum(_cy[p] for p in ps) / len(ps)
                        return float(n.pos().y())

                    col_items.sort(key=lambda n: (_desired_cy(n), n.pos().y()))
                    desired = [(n, _desired_cy(n) - heights[n.iid] * 0.5, heights[n.iid]) for n in col_items]
                    # Push down to preserve row_gap without shifting aligned parents upward.
                    tops = []
                    min_y = None
                    for n, ty, h in desired:
                        y_val = ty if min_y is None else max(ty, min_y)
                        tops.append((n, y_val, h))
                        min_y = y_val + h + row_gap
                    # Center the column delta back around average desired center for symmetry.
                    avg_des = sum(ty + h * 0.5 for _n, ty, h in desired) / len(desired)
                    avg_got = sum(ty + h * 0.5 for _n, ty, h in tops) / len(tops)
                    shift = avg_des - avg_got
                    tops = [(n, ty + shift, h) for n, ty, h in tops]
                    for n, ty, h in tops:
                        center_y[n.iid] = ty + h * 0.5

                for n, ty, h in tops:
                    placed_tops.append((n, col_x[d], ty, h))

            # Normalize this component's top edge cleanly to band_y.
            comp_min_y = min(ty for _n, _tx, ty, _h in placed_tops)
            comp_max_y = max(ty + h for _n, _tx, ty, h in placed_tops)
            y_offset = band_y - comp_min_y
            for n, tx, ty, h in placed_tops:
                pos = self.snap_point(QPointF(tx, ty + y_offset))
                n.setPos(pos)
                max_bottom = max(max_bottom, pos.y() + h)
            band_y += (comp_max_y - comp_min_y) + comp_gap

        if orphans:
            orphans.sort(key=lambda n: (n.pos().x(), n.pos().y()))
            orphan_y = max_bottom + row_gap * 1.5
            orphan_x = 0.0
            for it in orphans:
                w = max(180.0, float(it.boundingRect().width()))
                it.setPos(self.snap_point(QPointF(orphan_x, orphan_y)))
                orphan_x += w + col_gap * 0.5

        for conn in self._connections:
            if getattr(conn, "waypoints", None):
                conn.waypoints.clear()
                self._rebuild_wire_handles(conn)
            self._update_connection_path(conn)

        self._graph_mutated("layout")
        if fit:
            self.fit_content()
        return len(items)

    def _install_zoom_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+="), self, activated=self.zoom_in)
        QShortcut(QKeySequence("Ctrl+-"), self, activated=self.zoom_out)
        QShortcut(QKeySequence("Ctrl+G"), self, activated=self.toggle_snap)
        QShortcut(QKeySequence("F5"), self, activated=self.run_pipeline)
        QShortcut(QKeySequence("F"), self, activated=self._shortcut_fit)
        QShortcut(QKeySequence("Shift+A"), self, activated=self._shortcut_quick_insert)

    def _shortcut_fit(self) -> None:
        if not self._focus_is_editing():
            self.fit_content()

    def _shortcut_quick_insert(self) -> None:
        if not self._focus_is_editing() and self._label_editor is None and self._note_editor is None:
            self.open_quick_insert()

    def open_quick_insert(self, scene_pos: QPointF | None = None):
        """Show the searchable floating Quick-Insert popup at the cursor."""
        from lynceus.ui.nodes.quick_insert import QuickInsertPopup

        if scene_pos is None:
            vp = self.viewport()
            cursor_vp = vp.mapFromGlobal(QCursor.pos())
            if vp.rect().contains(cursor_vp):
                scene_pos = self.mapToScene(cursor_vp)
            else:
                scene_pos = self.mapToScene(vp.rect().center())
        self._quick_insert_scene_pos = QPointF(scene_pos)
        if self._quick_insert_popup is None:
            self._quick_insert_popup = QuickInsertPopup(self)
            self._quick_insert_popup.node_chosen.connect(self._on_quick_insert_chosen)
        global_pos = self.viewport().mapToGlobal(self.mapFromScene(scene_pos))
        self._quick_insert_popup.open_at(global_pos)
        return self._quick_insert_popup

    def _on_quick_insert_chosen(self, node_id: str) -> None:
        target = self._quick_insert_scene_pos
        self._quick_insert_scene_pos = None
        if node_id:
            self.add_node(node_id, scene_pos=target)

    def _install_delete_shortcuts(self) -> None:
        # Window-scoped: deleting works wherever the focus is (library,
        # inspector, viewport), unlike the old view-only keyPressEvent.
        QShortcut(
            QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected
        )
        QShortcut(
            QKeySequence(Qt.Key.Key_Backspace),
            self,
            activated=self.delete_selected,
        )

    def delete_selected(self) -> None:
        """Delete selected nodes (with their cables) and loose selected cables.

        Skipped while editing text (rename editor, inspector fields, combo
        boxes, spin boxes), where BKSP/DEL keep their editing meaning.
        """
        if self._focus_is_editing():
            return
        # One undo step for the whole keypress: removed cables and nodes
        # belong to the same gesture.
        self._op_kind = "delete"
        try:
            for connection in list(self._connections):
                if connection.path_item.isSelected():
                    self._disconnect(connection)
            self._syncing_selection = True
            try:
                for item in list(self._node_items):
                    if item.isSelected():
                        self._remove_node(item)
                for note in list(self._note_items):
                    if note.isSelected():
                        self.remove_note(note)
            finally:
                self._syncing_selection = False
        finally:
            self._op_kind = None
        # The inspector follows the single-selection rule after bulk deletes.
        self._sync_inspector_to_scene()

    @staticmethod
    def _focus_is_editing() -> bool:
        """True when keyboard focus sits in a text-editing widget."""
        focus = QApplication.focusWidget()
        if isinstance(focus, QComboBox):
            # Only editable combo boxes own text-editing shortcuts; dropdown
            # pickers (e.g. Inspector band/index selectors) must not swallow
            # canvas Ctrl+C / Ctrl+X / Ctrl+V / Delete shortcuts.
            return focus.isEditable()
        return isinstance(
            focus,
            (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox),
        )

    @staticmethod
    def _forward_edit_op(op_name: str, *, allow_readonly: bool = False) -> None:
        focus = QApplication.focusWidget()
        target = focus
        if isinstance(focus, (QComboBox, QAbstractSpinBox)):
            target = focus.lineEdit() if hasattr(focus, "lineEdit") else None
        if target is None:
            return
        if not allow_readonly and hasattr(target, "isReadOnly") and target.isReadOnly():
            return
        fn = getattr(target, op_name, None)
        if callable(fn):
            fn()

    # ------------------------------------------------------------------
    # Selection and clipboard (item 8 Fase A)
    # ------------------------------------------------------------------

    def _install_clipboard_shortcuts(self) -> None:
        """Window-scoped copy/cut/paste/duplicate/select-all shortcuts.

        Like the delete shortcuts, they work wherever the focus is; the
        handlers forward standard clipboard/edit ops to the focused text
        widget while editing so typing and terminal copy keep working.
        """
        for seq, fn in (
            (QKeySequence.StandardKey.Copy, self._shortcut_copy),
            (QKeySequence.StandardKey.Cut, self._shortcut_cut),
            (QKeySequence.StandardKey.Paste, self._shortcut_paste),
            (QKeySequence("Ctrl+D"), self._shortcut_duplicate),
            (QKeySequence("Ctrl+Shift+G"), self.group_selected),
            (QKeySequence("Ctrl+Shift+U"), self.ungroup_selected),
            (QKeySequence.StandardKey.SelectAll, self._shortcut_select_all),
        ):
            QShortcut(seq, self, activated=fn)

    def _shortcut_copy(self) -> None:
        if self._focus_is_editing():
            self._forward_edit_op("copy", allow_readonly=True)
            return
        self.copy_selection()

    def _shortcut_cut(self) -> None:
        if self._focus_is_editing():
            self._forward_edit_op("cut", allow_readonly=False)
            return
        self.cut_selection()

    def _shortcut_paste(self) -> None:
        if self._focus_is_editing():
            self._forward_edit_op("paste", allow_readonly=False)
            return
        self.paste()

    def _shortcut_duplicate(self) -> None:
        if not self._focus_is_editing():
            self.duplicate()

    def _shortcut_select_all(self) -> None:
        if self._focus_is_editing():
            self._forward_edit_op("selectAll", allow_readonly=True)
            return
        self.select_all()

    # ------------------------------------------------------------------
    # History (item 9: undo/redo)
    # ------------------------------------------------------------------

    def _install_history_shortcuts(self) -> None:
        """Window-scoped undo/redo shortcuts (single binding, text-safe)."""
        for seq, fn in (
            (QKeySequence.StandardKey.Undo, self._shortcut_undo),
            (QKeySequence.StandardKey.Redo, self._shortcut_redo),
            (QKeySequence("Ctrl+Shift+Z"), self._shortcut_redo),
        ):
            QShortcut(seq, self, activated=fn)

    def _shortcut_undo(self) -> None:
        if self._focus_is_editing():
            self._forward_edit_op("undo", allow_readonly=False)
            return
        self.undo()

    def _shortcut_redo(self) -> None:
        if self._focus_is_editing():
            self._forward_edit_op("redo", allow_readonly=False)
            return
        self.redo()

    def _restore_history(self, doc: dict) -> None:
        """Rebuild the graph from a history snapshot without recording.

        Node items are recreated by ``restore_graph``; the selection is
        preserved by instance id so undo/redo keeps the Inspector context.
        """
        selected = {it.iid for it in self.selected_nodes()}
        group_path = [frame["iid"] for frame in self._group_stack]
        self._undo_active = True
        try:
            self.restore_graph(doc)
            if group_path:
                from lynceus.ui.nodes.widgets.group import GroupNodeItem

                for g_iid in group_path:
                    target = self._item_by_iid.get(g_iid)
                    if target is None or not isinstance(target, GroupNodeItem):
                        break
                    self.enter_group(target)
        finally:
            self._undo_active = False
        if selected:
            self._syncing_selection = True
            try:
                for item in self._node_items:
                    item.set_selected(item.iid in selected)
            finally:
                self._syncing_selection = False
            self._sync_inspector_to_scene()

    def _graph_mutated(self, kind: str) -> None:
        """Record the mutation and emit the change signal (single funnel)."""
        self._record_current_state(kind)
        self.graph_changed.emit()

    def _record_current_state(self, kind: str) -> None:
        """Fold the live graph into the history (post-mutation).

        Called on every real canvas mutation (the graph_changed funnels).
        Continuous gestures (drag, typing, spin boxes) keep replacing the
        current slot while they reuse the same ``kind`` inside
        ``UNDO_MERGE_WINDOW``, so they collapse into one undo step; a later
        mutation truncates the redo future.
        """
        if self._undo_active or self._restoring or self._run_active:
            return
        kind = self._op_kind or kind
        now = time.monotonic()
        if (
            self._last_kind == kind
            and self._merge_since is not None
            and now - self._merge_since <= UNDO_MERGE_WINDOW
            and self._cursor == len(self._history) - 1
        ):
            # The current gesture is still underway: refresh the window clock
            # and replace the current slot so undo lands on the final pose.
            if self._history:
                doc = self.document_snapshot()
                if doc != self._history[self._cursor]:
                    self._history[self._cursor] = doc
            self._merge_since = now
            return
        del self._history[self._cursor + 1 :]
        self._history.append(self.document_snapshot())
        if len(self._history) > UNDO_LIMIT + 1:
            del self._history[0]
        self._cursor = len(self._history) - 1
        self._last_kind = kind
        self._merge_since = now
        self._emit_history_state()

    def undo(self) -> None:
        """Step back one committed state (no-op during a run)."""
        if self._run_active or self._undo_active or self._cursor <= 0:
            return
        self._cursor -= 1
        self._restore_history(self._history[self._cursor])
        self._merge_since = None
        self._last_kind = None
        self._emit_history_state()
        self.history_applied.emit()

    def redo(self) -> None:
        """Re-apply the most recently undone state (no-op during a run)."""
        if self._run_active or self._undo_active or self._cursor >= len(self._history) - 1:
            return
        self._cursor += 1
        self._restore_history(self._history[self._cursor])
        self._merge_since = None
        self._last_kind = None
        self._emit_history_state()
        self.history_applied.emit()

    def can_undo(self) -> bool:
        return not self._run_active and self._cursor > 0

    def can_redo(self) -> bool:
        return not self._run_active and self._cursor < len(self._history) - 1

    def _emit_history_state(self) -> None:
        self.history_changed.emit(self.can_undo(), self.can_redo())

    def clear_history(self) -> None:
        """Reset history to the live graph (open/new/template boundaries)."""
        self._history = [self.document_snapshot()]
        self._cursor = 0
        self._merge_since = None
        self._last_kind = None
        self._emit_history_state()

    def document_snapshot(self) -> dict:
        """Project document without view state (history + dirty comparison)."""
        return {
            k: v for k, v in self.serialize_graph().items() if k != "view"
        }

    def select_all(self) -> None:
        """Select every node on the canvas."""
        if not self._node_items:
            return
        self._syncing_selection = True
        try:
            for item in self._node_items:
                item.set_selected(True)
        finally:
            self._syncing_selection = False
        # The funnel updates state atomically (multi -> panel).
        self._sync_inspector_to_scene()

    def copy_selection(self) -> None:
        """Write the selected subgraph to the system clipboard."""
        from lynceus.nodes._subgraph import is_boundary_node_id

        selected = [
            item for item in self.selected_nodes()
            if not is_boundary_node_id(item.node_id())
        ]
        if not selected:
            return
        doc = _serializer.serialize_graph(self)
        iids = {item.iid for item in selected}
        payload = extract_subgraph(doc["nodes"], doc["edges"], iids)
        encoded = encode_subgraph(payload)
        # Keep an in-process fallback only when the OS clipboard refuses setText.
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(encoded)
        NodeCanvasView._fallback_clipboard = (
            "" if (cb is not None and cb.text() == encoded) else encoded
        )

    def cut_selection(self) -> None:
        """Copy the selection to the clipboard and delete it."""
        from lynceus.nodes._subgraph import is_boundary_node_id

        if not any(
            not is_boundary_node_id(item.node_id())
            for item in self.selected_nodes()
        ):
            return
        self.copy_selection()
        self.delete_selected()

    def _clipboard_subgraph(self) -> dict | None:
        cb = QApplication.clipboard()
        raw = cb.text() if cb is not None else ""
        if not (raw or "").strip():
            raw = getattr(NodeCanvasView, "_fallback_clipboard", "")
        return decode_subgraph(raw)

    def paste(
        self,
        offset: QPointF | None = None,
        *,
        target_pos: QPointF | None = None,
    ) -> list[NodeItem] | None:
        """Paste a subgraph from the clipboard (in place, cascade via API).

        New instance ids keep pasted copies isolated; internal edges are
        re-created through ``_create_connection`` so compatibility and
        exclusivity rules hold. External wires never cross the paste.
        """
        payload = self._clipboard_subgraph()
        if payload is None or not payload["nodes"]:
            self.message_requested.emit(
                t("Clipboard does not contain a node graph"), "warning"
            )
            return None
        node_w, node_h = 180.0, 90.0
        base_offset = offset if offset is not None else QPointF(24, 24)
        if offset is None:
            xs = [float(n.get("x", 0.0)) for n in payload["nodes"]]
            ys = [float(n.get("y", 0.0)) for n in payload["nodes"]]
            if target_pos is not None:
                cx = (min(xs) + max(xs)) * 0.5 + node_w * 0.5
                cy = (min(ys) + max(ys)) * 0.5 + node_h * 0.5
                base_offset = QPointF(target_pos.x() - cx, target_pos.y() - cy)
            else:
                vp = self.viewport()
                if (
                    self.isVisible()
                    and vp is not None
                    and vp.width() > 32
                    and vp.height() > 32
                ):
                    view_rect = self.mapToScene(vp.rect()).boundingRect()
                    if not view_rect.isEmpty():
                        dx, dy = base_offset.x(), base_offset.y()
                        pasted_rect = QRectF(
                            min(xs) + dx,
                            min(ys) + dy,
                            (max(xs) - min(xs)) + node_w,
                            (max(ys) - min(ys)) + node_h,
                        )
                        if not pasted_rect.intersects(view_rect):
                            cx = (min(xs) + max(xs)) * 0.5 + node_w * 0.5
                            cy = (min(ys) + max(ys)) * 0.5 + node_h * 0.5
                            center = view_rect.center()
                            base_offset = QPointF(center.x() - cx, center.y() - cy)
        new_items, _remap = self._materialize_subgraph(
            payload["nodes"], payload["edges"], base_offset
        )
        return new_items

    def duplicate(self, rewire: bool = False) -> list[NodeItem] | None:
        """Clone the current selection next to it.

        ``rewire=True`` ("duplicate and rewire") also re-creates boundary
        edges: input copies keep their providers, output copies feed every
        free same-type input slot of the original destinations.
        """
        from lynceus.nodes._subgraph import is_boundary_node_id

        selected = [
            item for item in self.selected_nodes()
            if not is_boundary_node_id(item.node_id())
        ]
        if not selected:
            return None
        doc = _serializer.serialize_graph(self)
        iids = {item.iid for item in selected}
        payload = extract_subgraph(doc["nodes"], doc["edges"], iids)
        new_items, remap = self._materialize_subgraph(
            payload["nodes"], payload["edges"], QPointF(24, 24)
        )
        if rewire:
            _serializer.rewire_boundary(self, payload["boundary"], remap)
        return new_items

    def _materialize_subgraph(
        self, nodes_doc: list, edges_doc: list, offset: QPointF,
    ) -> tuple[list[NodeItem], dict[str, NodeItem]]:
        """Instantiate a subgraph with fresh ids (paste/duplicate core)."""
        return _serializer.materialize_subgraph(self, nodes_doc, edges_doc, offset)

    def _on_fleet_action(self, item: NodeItem, action: str) -> None:
        """Node context-menu fleet actions: the whole selection when the
        clicked item belongs to it, otherwise just the clicked item."""
        selected = self.selected_nodes()
        targets = selected if item in selected else [item]
        if action == "delete":
            self._syncing_selection = True
            try:
                for target in list(targets):
                    self._remove_node(target)
            finally:
                self._syncing_selection = False
            self._sync_inspector_to_scene()
        elif action == "copy":
            self._sync_selection_to(targets)
            self.copy_selection()
        elif action == "cut":
            self._sync_selection_to(targets)
            self.cut_selection()
        elif action == "duplicate":
            self._sync_selection_to(targets)
            self.duplicate()
        elif action == "duplicate_rewire":
            self._sync_selection_to(targets)
            self.duplicate(rewire=True)
        elif action == "group":
            self._sync_selection_to(targets)
            self.group_selected()
        elif action == "set_strategy":
            self._batch_set_strategy("")
        elif action == "paste":
            self.paste()
        elif action == "select_all":
            self.select_all()
        elif action == "toggle_mute":
            new_state = not all(t_item.is_muted() for t_item in targets)
            self._op_kind = "mute"
            try:
                for target in targets:
                    self.set_node_muted(target, new_state)
            finally:
                self._op_kind = None
            self._graph_mutated("mute")
        elif action == "replace":
            self._open_replace_node_popup(item)

    def set_node_muted(self, item: NodeItem, muted: bool) -> None:
        """Toggle mute/bypass state on a node item and record history if standalone."""
        if item not in self._node_items:
            return
        if item.is_muted() == bool(muted):
            return
        item.set_muted(bool(muted))
        item.mark_stale()
        if self._op_kind != "mute":
            self._graph_mutated("mute")

    def _sync_selection_to(self, targets: list) -> None:
        """Make exactly ``targets`` selected (used before fleet operations)."""
        self._syncing_selection = True
        try:
            for other in self._node_items:
                other.set_selected(other in targets)
        finally:
            self._syncing_selection = False

    def _batch_set_strategy(self, key: str) -> None:
        """Apply one strategy to every selected strategy node (homogeneous)."""
        for item in self.selected_nodes():
            if isinstance(item, StrategyNodeItem) and key != item.strategy():
                self.set_strategy(item, key)

    def contextMenuEvent(self, event) -> None:
        """Empty-canvas right-click menu (items own their own menu)."""
        super().contextMenuEvent(event)
        if event.isAccepted():
            return
        from lynceus.ui.nodes.canvas_notes import NoteItem

        target = self.itemAt(event.pos())
        while target is not None and not isinstance(target, (NodeItem, NoteItem, WirePathItem)):
            target = target.parentItem()
        if target is not None:
            return
        self._show_canvas_menu(
            event.globalPos(), scene_pos=self.mapToScene(event.pos())
        )

    def _show_canvas_menu(
        self, global_pos, scene_pos: QPointF | None = None
    ) -> None:
        """Fleet menu for the empty canvas: select-all, paste, notes, layout, and
        selection-dependent batch actions (available after a rubber band)."""
        menu = QMenu(self)
        add_note = menu.addAction(t("Add Note"))
        add_note.triggered.connect(lambda: self._add_note_interactive(scene_pos))
        layout_act = menu.addAction(t("Auto-Layout"))
        layout_act.setEnabled(bool(self._node_items))
        layout_act.triggered.connect(self.auto_layout)
        menu.addSeparator()
        select_all = menu.addAction(t("Select All"))
        select_all.triggered.connect(self.select_all)
        paste = menu.addAction(t("Paste"))
        paste.setShortcut(QKeySequence.StandardKey.Paste)
        paste.triggered.connect(lambda: self.paste(target_pos=scene_pos))
        paste.setEnabled(self._clipboard_subgraph() is not None)
        selected = self.selected_nodes()
        if selected:
            menu.addSeparator()
            copy_act = menu.addAction(t("Copy"))
            copy_act.setShortcut(QKeySequence.StandardKey.Copy)
            copy_act.triggered.connect(self.copy_selection)
            cut_act = menu.addAction(t("Cut"))
            cut_act.setShortcut(QKeySequence.StandardKey.Cut)
            cut_act.triggered.connect(self.cut_selection)
            duplicate = menu.addAction(t("Duplicate"))
            duplicate.setShortcut(QKeySequence("Ctrl+D"))
            duplicate.triggered.connect(lambda: self.duplicate())
            rewire = menu.addAction(t("Duplicate and reconnect"))
            rewire.triggered.connect(lambda: self.duplicate(rewire=True))
            strategy = self._strategy_selection_menu(menu)
            if strategy is not None:
                menu.addSeparator()
                menu.addMenu(strategy)
            from lynceus.nodes._subgraph import is_boundary_node_id
            from lynceus.ui.nodes.widgets.group import GroupNodeItem

            if any(not is_boundary_node_id(it.node_id()) for it in selected):
                menu.addSeparator()
                grp_act = menu.addAction(t("Group selected"))
                grp_act.setShortcut(QKeySequence("Ctrl+Shift+G"))
                grp_act.triggered.connect(self.group_selected)
                if self._group_stack:
                    exp_nodes = [
                        it
                        for it in selected
                        if not is_boundary_node_id(it.node_id()) and it.outputs()
                    ]
                    if exp_nodes:
                        exp_act = menu.addAction(
                            t("Expose {n} selected node(s) as Group Output").format(
                                n=len(exp_nodes)
                            )
                        )
                        exp_act.triggered.connect(
                            lambda _checked=False: self._expose_selected_outputs_with_notice()
                        )
            if any(isinstance(it, GroupNodeItem) for it in selected):
                ungrp_act = menu.addAction(t("Ungroup"))
                ungrp_act.setShortcut(QKeySequence("Ctrl+Shift+U"))
                ungrp_act.triggered.connect(self.ungroup_selected)
            menu.addSeparator()
            delete = menu.addAction(t("Delete"))
            delete.setShortcut(QKeySequence.StandardKey.Delete)
            delete.triggered.connect(self.delete_selected)
        menu.exec(global_pos)

    def _strategy_selection_menu(self, parent) -> None:
        """Build a "Set strategy..." submenu over the strategy families in
        the selection; None when the selection has no strategy nodes."""
        families: dict[str, list] = {}
        for item in self.selected_nodes():
            if isinstance(item, StrategyNodeItem):
                families.setdefault(item.node_id(), []).append(item)
        if not families:
            return None
        from PySide6.QtWidgets import QMenu

        top = QMenu(t("Set strategy..."), parent)
        for node_id, items in sorted(families.items()):
            if len(families) > 1:
                sub = top.addMenu(self._node_name(node_id))
            else:
                sub = top
            for key, label in strategy_options(node_id):
                action = sub.addAction(label)
                action.setCheckable(True)
                action.setChecked(
                    all(item.strategy() == key for item in items)
                )
                action.triggered.connect(
                    lambda _checked=False, k=key: self._batch_set_strategy(k)
                )
            none_action = sub.addAction(t("(none)"))
            none_action.setCheckable(True)
            none_action.setChecked(
                all(item.strategy() == "" for item in items)
            )
            none_action.triggered.connect(lambda: self._batch_set_strategy(""))
        return top

    # ------------------------------------------------------------------
    # Background grid and snap
    # ------------------------------------------------------------------

    def drawBackground(self, painter, rect) -> None:
        painter.fillRect(rect, CANVAS_BG)
        # Whisper of depth: radial falloff toward the exposed edges. One
        # fill, derived live from the background so themes follow. The
        # radius overshoots the view so no circle edge is ever visible.
        # Frame of reference is the viewport (stable across repaints):
        # centering on the exposed rect shades every partial repaint
        # differently, leaving dirty rectangles behind (rubber band on
        # light themes).
        vp = self.mapToScene(self.viewport().rect()).boundingRect()
        center = vp.center()
        radius = max(vp.width(), vp.height()) * 1.2
        if radius > 0:
            vignette = QRadialGradient(center, radius)
            vignette.setColorAt(0.0, CANVAS_BG)
            vignette.setColorAt(1.0, QColor(CANVAS_BG).darker(106))
            painter.fillRect(rect, QBrush(vignette))
        painter.save()
        # Keep grid dots sharp by disabling antialiasing.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self._draw_origin_axes(painter, rect)

        scale = self.transform().m11()
        major_step = GRID_MINOR * GRID_MAJOR_EVERY
        self._draw_dot_level(
            painter, rect, GRID_MINOR, DOT_MINOR_COLOR,
            GRID_MINOR * scale, MINOR_FADE_IN_PX, MINOR_FADE_OUT_PX,
        )
        self._draw_dot_level(
            painter, rect, major_step, DOT_MAJOR_COLOR,
            major_step * scale, MAJOR_FADE_IN_PX, MAJOR_FADE_OUT_PX,
        )
        painter.restore()

    def _draw_origin_axes(self, painter: QPainter, rect) -> None:
        """Draw subtle axes through the origin for orientation."""
        painter.setPen(QPen(ORIGIN_COLOR, 0))
        if rect.left() <= 0 <= rect.right():
            painter.drawLine(QPointF(0, rect.top()), QPointF(0, rect.bottom()))
        if rect.top() <= 0 <= rect.bottom():
            painter.drawLine(QPointF(rect.left(), 0), QPointF(rect.right(), 0))

    @staticmethod
    def _grid_fade(screen_spacing: float, fade_in: float, fade_out: float) -> float:
        """1.0 = fully visible level; 0.0 = hidden (smoothstep)."""
        if screen_spacing >= fade_in:
            return 1.0
        if screen_spacing <= fade_out:
            return 0.0
        t = (screen_spacing - fade_out) / (fade_in - fade_out)
        return t * t * (3.0 - 2.0 * t)

    def _draw_dot_level(
        self,
        painter: QPainter,
        rect,
        step: int,
        color: QColor,
        screen_spacing: float,
        fade_in: float,
        fade_out: float,
    ) -> None:
        factor = self._grid_fade(screen_spacing, fade_in, fade_out)
        if factor <= 0.0:
            return
        left = math.floor(rect.left() / step) * step
        top = math.floor(rect.top() / step) * step
        cols = math.floor((rect.right() - left) / step) + 1
        rows = math.floor((rect.bottom() - top) / step) + 1
        if cols <= 0 or rows <= 0 or cols * rows > MAX_DOTS_PER_LEVEL:
            return
        if factor < 1.0:
            color = QColor(
                round(CANVAS_BG.red() + (color.red() - CANVAS_BG.red()) * factor),
                round(CANVAS_BG.green() + (color.green() - CANVAS_BG.green()) * factor),
                round(CANVAS_BG.blue() + (color.blue() - CANVAS_BG.blue()) * factor),
            )
        points = QPolygonF()
        for col in range(cols):
            x = left + col * step
            for row in range(rows):
                points.append(QPointF(x, top + row * step))
        # Cosmetic zero-width pen: one screen pixel.
        painter.setPen(QPen(color, 0))
        painter.drawPoints(points)

    def set_snap_enabled(self, enabled: bool) -> None:
        self._snap_enabled = bool(enabled)

    def snap_enabled(self) -> bool:
        return self._snap_enabled

    def snap_point(self, pos: QPointF) -> QPointF:
        """Round a scene position to the grid when snapping is enabled."""
        if not self._snap_enabled:
            return pos
        return QPointF(
            round(pos.x() / SNAP_STEP) * SNAP_STEP,
            round(pos.y() / SNAP_STEP) * SNAP_STEP,
        )

    def toggle_snap(self) -> None:
        self._toolbar.btn_snap.toggle()

    # ------------------------------------------------------------------
    # Pipeline (delegated to PipelineController)
    # ------------------------------------------------------------------

    def _typed_edges(self) -> list:
        """Return typed instance edges for the pipeline engine in target slot order."""
        def _target_slot(conn) -> int:
            try:
                return conn.target.node.inputs().index(conn.target)
            except ValueError:
                return 0

        return [
            (
                c.source.node.iid,
                c.target.node.iid,
                c.source.port_type,
                c.target.port_type,
            )
            for c in sorted(self._connections, key=_target_slot)
        ]

    def _pipeline_nodes(self) -> list:
        """Return ``(iid, module_id)`` pairs participating in the run.

        Wired nodes and source nodes with no inputs are included. Input-bearing
        orphan nodes are drafts and are excluded; an isolated loader still
        creates its tile session. Unavailable nodes (missing or disabled
        extension) never participate. Orphan file-inputs with nothing usable
        selected (no file, or a vanished one) are ignored instead of failing
        the run on "file not found".
        """
        wired = wired_node_ids(self._typed_edges())
        sources: set[str] = set()
        for item in self._node_items:
            if item.iid in wired:
                continue
            if not item.is_available():
                continue
            # Live ports: strategy items resolve their variant's ports before
            # this snapshot (the engine does the same per instance).
            if not item.inputs():
                if self._orphan_input_empty(item):
                    continue
                sources.add(item.iid)
        return [
            (item.iid, item.node_id())
            for item in self._node_items
            if item.iid in wired or item.iid in sources
        ]

    @staticmethod
    def _orphan_input_empty(item) -> bool:
        """True when an unwired input node has nothing usable selected."""
        is_empty = getattr(item, "is_empty_source", None)
        if callable(is_empty):
            try:
                return bool(is_empty())
            except Exception:
                return False
        file_path = getattr(item, "file_path", None)
        if not callable(file_path):
            return False
        try:
            path = file_path()
        except Exception:
            return False
        if not path:
            return True
        file_missing = getattr(item, "file_missing", None)
        if not callable(file_missing):
            return False
        try:
            return bool(file_missing())
        except Exception:
            return False

    def _pipeline_configs(self) -> dict:
        """Per-instance configuration edited from the Inspector."""
        return {
            item.iid: item.pipeline_config()
            for item in self._node_items
            if item.pipeline_config()
        }

    def _apply_mute_bypass(self, nodes: list, edges: list) -> tuple[list, list]:
        """Omit muted nodes from execution, bridging 1-in/1-out pass-throughs."""
        muted_iids = {
            item.iid for item in self._node_items if item.is_muted()
        }
        if not muted_iids:
            return nodes, edges
        from lynceus.nodes.ports import can_connect

        cur_edges = list(edges)
        for m_iid in muted_iids:
            incoming = [e for e in cur_edges if e[1] == m_iid]
            outgoing = [e for e in cur_edges if e[0] == m_iid]
            kept = [e for e in cur_edges if e[0] != m_iid and e[1] != m_iid]
            if len(incoming) == 1:
                src_iid, _, src_out_type, _ = incoming[0]
                for _, dst_iid, _, dst_in_type in outgoing:
                    if src_iid != dst_iid and can_connect(src_out_type, dst_in_type):
                        kept.append((src_iid, dst_iid, src_out_type, dst_in_type))
            cur_edges = kept
        filtered_nodes = [
            (iid, mod_id) for iid, mod_id in nodes if iid not in muted_iids
        ]
        return filtered_nodes, cur_edges

    def _pipeline_callbacks(self) -> PipelineCallbacks:
        return PipelineCallbacks(
            on_message=self._emit,
            on_node_status=self._on_worker_node_status,
            on_tile_count=self.load_tile_count.emit,
            on_finished=self.pipeline_finished.emit,
            on_progress=self.pipeline_progress.emit,
            on_cancelled=self.pipeline_cancelled.emit,
            on_segment_started=self.segment_started.emit,
            on_segment_outputs=self.segment_outputs_changed.emit,
            on_consolidated_outputs=self.consolidated_outputs_ready.emit,
            on_run_closed=self.pipeline_closed.emit,
            on_barrier_outputs=self.barrier_outputs_changed.emit,
            on_barrier_started=self.barrier_started.emit,
            on_qgis_project=self.qgis_project_ready.emit,
            on_download_progress=self.download_progress.emit,
        )

    def _current_group_prefix(self) -> str:
        return "::".join(f["iid"] for f in getattr(self, "_group_stack", ()))

    def _reapply_run_statuses(self) -> None:
        """Replay active/last run statuses onto the currently visible scene items."""
        self._item_by_iid = {item.iid: item for item in self._node_items}
        if not self._flat_node_states and not self._run_active:
            return
        from lynceus.ui.nodes.canvas_groups import aggregate_group_status

        prefix = self._current_group_prefix()
        for local_iid, item in self._item_by_iid.items():
            flat_iid = f"{prefix}::{local_iid}" if prefix else local_iid
            if flat_iid in self._flat_node_states:
                item.set_status(self._flat_node_states[flat_iid])
            elif flat_iid in self._active_group_children:
                children = self._active_group_children[flat_iid]
                agg = aggregate_group_status(
                    [self._flat_node_states.get(c, STATUS_IDLE) for c in children]
                )
                if agg is not None:
                    item.set_status(agg)

    def _on_worker_node_status(self, iid: str, status: str) -> None:
        # After a cancel/finish a queued "processing" event could still land;
        # the run is over, so late statuses must not re-pulse the nodes.
        if not self._run_active:
            return
        self._flat_node_states[iid] = status
        prefix = self._current_group_prefix()
        if not prefix:
            item = self._item_by_iid.get(iid)
            if item is not None:
                self.node_status_changed.emit(item, status)
        elif iid.startswith(prefix + "::"):
            local_iid = iid[len(prefix) + 2:]
            if "::" not in local_iid:
                item = self._item_by_iid.get(local_iid)
                if item is not None:
                    self.node_status_changed.emit(item, status)
        if self._active_group_children:
            from lynceus.ui.nodes.canvas_groups import aggregate_group_status

            for gid, children in self._active_group_children.items():
                if iid not in children:
                    continue
                local_gid = (
                    gid[len(prefix) + 2:]
                    if prefix and gid.startswith(prefix + "::")
                    else ("" if prefix else gid)
                )
                if not local_gid or "::" in local_gid:
                    continue
                g_item = self._item_by_iid.get(local_gid)
                if g_item is None:
                    continue
                agg = aggregate_group_status(
                    [self._flat_node_states.get(c, "idle") for c in children]
                )
                if agg is not None:
                    self.node_status_changed.emit(g_item, agg)

    def _merge_enabled(self, nodes) -> bool:
        """Whether any loader in scope already fuses sparse tiles."""
        return merge_enabled_for_canvas(self, nodes)

    def _focus_loader(self, nodes) -> None:
        """Select the first loader so its Tiling settings show in context."""
        focus_loader_on_canvas(self, nodes)

    def _apply_node_config(self, nodes, key: str, value, requires) -> int:
        """Write one config key into matching nodes (project state)."""
        return apply_node_config_on_canvas(self, nodes, key, value, requires)

    def _apply_merge_floor(self, nodes, floor: int) -> None:
        """Write the suggested floor into loader configs (project state)."""
        apply_merge_floor_on_canvas(self, nodes, floor)

    def _apply_segments(self, nodes, cap: int) -> None:
        """Write the suggested batch cap + independent mode into loaders."""
        apply_segments_on_canvas(self, nodes, cap)

    def run_pipeline(self) -> None:
        if self._run_active:
            self._emit(
                t(
                    "A run is already in progress; cancel it or wait for it "
                    "to finish"
                ),
                "warning",
            )
            return

        if not self._node_items:
            self._emit(t("Add at least one node to run a pipeline"))
            return

        unavailable = [
            item.display_name()
            for item in self._node_items
            if not item.is_available()
        ]
        if unavailable:
            self._emit(
                t(
                    "Node(s) use a missing or disabled extension: {names} — "
                    "enable it in File → Extensions, re-import it, or remove "
                    "the node(s) before running"
                ).format(names=", ".join(sorted(unavailable))),
                "warning",
            )
            return

        wired_iids = wired_node_ids(self._typed_edges())
        # Only wired strategy nodes block the run: an orphan without strategy
        # is an empty draft and is ignored by _pipeline_nodes.
        unselected = [
            item.display_name()
            for item in self._node_items
            if item.iid in wired_iids
            and isinstance(item, StrategyNodeItem)
            and not item.strategy()
        ]
        if unselected:
            self._emit(
                t(
                    "Select a product strategy in node(s): {names} — choose "
                    "the strategy with the selector on the node or "
                    "in the Inspector before running"
                ).format(names=", ".join(sorted(unselected))),
                "warning",
            )
            return

        for item in self._node_items:
            item.set_status(STATUS_IDLE)
        self._item_by_iid = {item.iid: item for item in self._node_items}
        self._active_group_children = {}
        self._flat_node_states = {}

        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        has_groups = bool(self._group_stack) or any(
            isinstance(it, GroupNodeItem) for it in self._node_items
        )
        if has_groups:
            from lynceus.ui.nodes import canvas_groups

            flat_run = canvas_groups.prepare_flattened_run(
                canvas_groups.build_root_document(self)
            )
            if flat_run["unselected_strategy"]:
                self._emit(
                    t(
                        "Select a product strategy in node(s): {names} — choose "
                        "the strategy with the selector on the node or "
                        "in the Inspector before running"
                    ).format(names=", ".join(sorted(flat_run["unselected_strategy"]))),
                    "warning",
                )
                return
            if not flat_run["nodes"]:
                self._emit(
                    t(
                        "No connected pipeline to run — connect nodes or add a "
                        "source"
                    )
                )
                return
            if flat_run["missing_loader_file"]:
                self._emit(t("Set a LiDAR file in every Load node"))
                return
            if flat_run["missing_file_path"]:
                self._emit(
                    t("Source file not found: {fp}").format(
                        fp=flat_run["missing_file_path"]
                    )
                )
                return
            self._active_group_children = flat_run["group_children"]
            nodes = flat_run["nodes"]
            run_edges = flat_run["edges"]
            run_configs = flat_run["configs"]
            source_paths = flat_run["source_paths"]
            queue_item = None
            queue_existing = []
        else:
            nodes = self._pipeline_nodes()
            if not nodes:
                # Nodes exist but none participate (all orphans without
                # connected inputs that are not sources): no pipeline to build.
                self._emit(
                    t(
                        "No connected pipeline to run — connect nodes or add a "
                        "source"
                    )
                )
                return
            in_scope = {iid for iid, _ in nodes}
            # File queue: exactly one in-scope input with several queued files
            # chains one run per file; more than one queued input disables the
            # queue with a notice (single classic run on each head file).
            queued_items = [
                item for item in self._node_items
                if item.iid in in_scope
                and getattr(item, "supports_file_queue", False)
                and len(item.file_queue()) > 1
            ]
            queue_item = None
            queue_first: str | None = None
            queue_existing: list[str] = []
            if len(queued_items) > 1:
                self._emit(
                    t(
                        "File queue disabled: {names} have queued files — "
                        "run one queue at a time"
                    ).format(names=", ".join(sorted(
                        item.display_name() for item in queued_items))),
                    "warning",
                )
            elif len(queued_items) == 1:
                from lynceus.nodes import _file_queue as fq

                existing, _missing = fq.partition_existing(
                    queued_items[0].file_queue())
                if existing:
                    queue_item = queued_items[0]
                    queue_first = existing[0]
                    queue_existing = existing
                # All queued files vanished: fall through to the classic single
                # run, which reports the vanished head file as usual.
            load_items = [
                item
                for item in self._node_items
                if item.iid in in_scope
                and item.node_id() == "lynceus.nodes.lidar.source.load_las_laz"
            ]
            source_paths: dict[str, str] = {}
            for item in load_items:
                if queue_item is not None and item.iid == queue_item.iid:
                    # Prefiltered at detection: the queue head for this run.
                    fp = queue_first
                else:
                    fp = item.file_path()
                if not fp:
                    if item.iid not in wired_iids:
                        # Unreachable: file-less orphan loaders never enter the
                        # scope; stay silent instead of failing the run.
                        continue
                    self._emit(
                        t("Set a LiDAR file in every Load node")
                    )
                    return
                if not Path(fp).is_file():
                    if item.iid not in wired_iids:
                        continue
                    self._emit(t("Source file not found: {fp}").format(fp=fp))
                    return
                source_paths[item.iid] = fp
            run_edges = self._typed_edges()
            nodes, run_edges = self._apply_mute_bypass(nodes, run_edges)
            if not nodes:
                self._emit(
                    t(
                        "No connected pipeline to run — connect nodes or add a "
                        "source"
                    )
                )
                return
            run_configs = self._pipeline_configs()
        # source_paths == {} => grafo barreras-only (Input Raster/Table/GPKG, ...)
        # (orphan loaders without a file are ignored by _pipeline_nodes).
        # Pre-flight advisor (item 44): header-only sizing, once per run/queue.
        # None means the operator aborted or jumped to Performance; a dict
        # carries per-run preference overrides (e.g. cache for this run).
        preflight_overrides = run_preflight_for_canvas(
            self, nodes, source_paths, queue_existing if queue_item else None
        )
        if preflight_overrides is None:
            self._sync_toolbar_state("idle")
            return
        # Re-read node configs so preflight mutations (merge_sparse_below,
        # max_points_per_part, merge_segments, resolution) apply on this run.
        if has_groups:
            from lynceus.ui.nodes import canvas_groups

            run_configs = canvas_groups.prepare_flattened_run(
                canvas_groups.build_root_document(self)
            )["configs"]
        else:
            run_configs = self._pipeline_configs()
        # Item 43: configurable output root (Preferences > General). Mapped
        # each run so a live change applies on the next run without reopening.
        self.session_root = resolve_output_root(
            str(QSettings(SETTINGS_ORG, SETTINGS_APP).value(OUTPUT_ROOT_KEY, ""))
        )
        # Isolated snapshot of the canvas: the run executes this; any later
        # edit (nodes/cables/config) stays "pending" and does not
        # affect the session until the next run (see _ask_apply_pending).
        self._graph_snapshot = self.serialize_graph()
        self._run_active = True
        self._emit_history_state()  # undo/redo disable while the run lasts
        # Reset gallery accumulation for this run: segments publish themselves
        # incrementally; the consolidated/final products fill the last block.
        self._had_segments = False
        self._segment_products = {}
        self._flat_products = []
        self._live_products = {}
        self._latest_node_outputs.clear()
        self._batch_active = False
        self._live_notice_shown = False
        self._live_notice_text = ""
        chip = getattr(self, "_segment_chip", None)
        if chip is not None:
            chip.hide()
        dl_chip = getattr(self, "_download_chip", None)
        if dl_chip is not None:
            dl_chip.hide()
        self.outputs_updated.emit([])
        self.pipeline_started.emit()
        self._set_run_pending(True)
        self._sync_toolbar_state("running")
        run_prefs = _run_preferences()
        run_prefs.update(preflight_overrides or {})
        self._pipeline.set_acceleration_mode(run_prefs["acceleration_mode"])
        self._pipeline.set_acceleration_backend(
            run_prefs["acceleration_backend"], run_prefs["acceleration_device"]
        )
        if queue_item is not None:
            _queue.start_file_queue(
                self, queue_item, nodes, run_edges, source_paths,
                run_configs, run_prefs,
            )
            return
        self._pipeline.run(
            nodes, run_edges, source_paths,
            self._pipeline_callbacks(), session_root=self.session_root,
            configs=run_configs,
            max_workers=run_prefs["max_workers"],
            memory_budget_bytes=run_prefs["memory_budget_bytes"],
            operator=run_prefs["operator"],
            keep_intermediates=run_prefs["keep_intermediates"],
            project_name=getattr(self, "project_name", "") or "",
            project_path=getattr(self, "project_path", "") or "",
        )

    def cancel_pipeline(self) -> None:
        if self._file_queue is not None:
            # Stop cancels the whole queue: the current run cancels now and
            # the post-cleanup closed signal finishes with a partial summary.
            self._file_queue["stop"] = True
        self._sync_toolbar_state("cancelling")
        self.message_requested.emit(t("Cancelling pipeline…"), "action")
        self._pipeline.cancel()

    def pause_pipeline(self) -> None:
        self._pipeline.pause()
        self._sync_toolbar_state("paused")

    def resume_pipeline(self) -> None:
        self._pipeline.resume()
        self._sync_toolbar_state("running")

    def _sync_toolbar_state(self, state: str | None = None) -> None:
        """Applies the Run/Pause/Cancel state machine of the toolbar.

        If no explicit state is given, it derives it from the controller
        (source of truth). Invoked on every transition and on finish/cancel.
        """
        state = state or getattr(self._pipeline, "state", "idle")
        if hasattr(self, "_toolbar"):
            self._toolbar.set_state(state)

    def _emit(self, message: str, kind: str = "info") -> None:
        self.message_requested.emit(message, kind)

    # ------------------------------------------------------------------
    # Instance labels (inline editing over the header)
    # ------------------------------------------------------------------

    def _on_node_preview_requested(self, item: NodeItem) -> None:
        """Forward a body double-click on a file-backed node to the bridge preview."""
        preview_file = getattr(item, "preview_file", None)
        path = preview_file() if callable(preview_file) else None
        if path:
            self.node_preview_requested.emit(path, item.node_name_en())

    def _start_label_edit(self, item: NodeItem) -> None:
        """Opens a QLineEdit over the node header for its label."""
        if self._label_editor is not None:
            self._close_label_editor()
        if item not in self._node_items:
            return
        scale = max(self.transform().m11(), 0.05)
        top_left = self.mapFromScene(
            item.mapToScene(QPointF(PORT_PROTRUSION + 8, 4))
        )
        width = int(
            (item.boundingRect().width() - 2 * PORT_PROTRUSION - 44) * scale
        )
        height = int((item._header_height() - 8) * scale)
        editor = _LabelEditor(self.viewport())
        editor.setObjectName("labelEditor")
        editor.setGeometry(
            QRect(top_left.x(), top_left.y(), max(80, width), max(18, height))
        )
        font = editor.font()
        from lynceus.ui.fonts import font_scale

        font.setPointSizeF(max(7.0, 10.0 * scale * font_scale()))
        editor.setFont(font)
        editor.setText(item.label())
        editor.selectAll()
        editor.returnPressed.connect(self._commit_label_editor)
        editor.cancelled.connect(self._close_label_editor)
        editor.installEventFilter(self)
        editor.show()
        editor.setFocus()
        self._label_editor = editor
        self._label_editor_item = item

    def eventFilter(self, obj, event) -> bool:
        # Label editor: commit on focus loss.
        if (
            self._label_editor is not None
            and obj is self._label_editor
            and event.type() == QEvent.Type.FocusOut
        ):
            self._commit_label_editor()
        # Sticky-note editor: commit on focus loss.
        if (
            self._note_editor is not None
            and obj is self._note_editor
            and event.type() == QEvent.Type.FocusOut
        ):
            self._commit_note_editor()
        # Viewport: re-anchor overlays when scrollbars/panel expansion resize
        # the viewport without a view ``resizeEvent``.
        if (
            obj is self.viewport()
            and event.type() == QEvent.Type.Resize
        ):
            self._position_status_chip()
            self._position_notice_tray()
        return super().eventFilter(obj, event)

    def _commit_label_editor(self) -> None:
        item = self._label_editor_item
        text = ""
        if self._label_editor is not None:
            text = self._label_editor.text().strip()
        self._close_label_editor()
        if item is None or item.scene() is None:
            return
        item.set_label(text)
        self._graph_mutated("label")
        if self._selected_item is item:
            self.inspector_refresh_requested.emit()

    def _close_label_editor(self) -> None:
        editor = self._label_editor
        self._label_editor = None
        self._label_editor_item = None
        if editor is not None:
            editor.removeEventFilter(self)
            editor.deleteLater()

    # ------------------------------------------------------------------
    # Sticky notes
    # ------------------------------------------------------------------

    def add_note(
        self,
        text: str = "",
        scene_pos: QPointF | None = None,
        *,
        title: str = "",
        width: float = 220.0,
        height: float = 120.0,
        color: str = "",
        note_id: str | None = None,
    ):
        """Create and attach a sticky NoteItem on the canvas."""
        from lynceus.ui.nodes.canvas_notes import NoteItem

        if scene_pos is None:
            scene_pos = self.mapToScene(self.viewport().rect().center())
        note = NoteItem(
            text=text,
            title=title,
            width=width,
            height=height,
            color=color,
            note_id=note_id,
        )
        note.setPos(self.snap_point(scene_pos))
        note.snap_provider = self.snap_point
        note.moved.connect(lambda _n: self._graph_mutated("note_move"))
        note.changed.connect(lambda _n: self._graph_mutated("note_edit"))
        note.delete_requested.connect(self.remove_note)
        note.edit_requested.connect(self._start_note_edit)
        self._scene.addItem(note)
        self._note_items.append(note)
        self._graph_mutated("note_add")
        return note

    def restore_note_entry(self, entry: dict):
        """Instantiate one serialized sticky note during graph restoration."""
        from lynceus.ui.nodes.canvas_notes import NoteItem

        note = NoteItem.from_dict(entry)
        note.snap_provider = self.snap_point
        note.moved.connect(lambda _n: self._graph_mutated("note_move"))
        note.changed.connect(lambda _n: self._graph_mutated("note_edit"))
        note.delete_requested.connect(self.remove_note)
        note.edit_requested.connect(self._start_note_edit)
        self._scene.addItem(note)
        self._note_items.append(note)
        return note

    def remove_note(self, note) -> None:
        """Delete a sticky note from the scene."""
        if self._note_editor_item is note:
            self._close_note_editor()
        if note in self._note_items:
            self._note_items.remove(note)
            self._scene.removeItem(note)
            self._graph_mutated("note_remove")

    def _add_note_interactive(self, scene_pos: QPointF | None = None) -> None:
        note = self.add_note("", scene_pos=scene_pos)
        self._start_note_edit(note)

    def _start_note_edit(self, note) -> None:
        """Open an inline multi-line editor over a sticky note body."""
        from lynceus.ui.fonts import font_scale
        from lynceus.ui.nodes.canvas_notes import NoteEditor

        if self._note_editor is not None:
            self._close_note_editor()
        if note not in self._note_items:
            return
        scale = max(self.transform().m11(), 0.05)
        body = note.body_rect()
        top_left = self.mapFromScene(note.mapToScene(body.topLeft()))
        width = max(120, int(body.width() * scale))
        height = max(56, int(body.height() * scale))
        editor = NoteEditor(self.viewport())
        editor.setObjectName("noteEditor")
        editor.setGeometry(QRect(top_left.x(), top_left.y(), width, height))
        font = editor.font()
        font.setPointSizeF(max(7.0, 9.0 * scale * font_scale()))
        editor.setFont(font)
        editor.setPlainText(note.text())
        editor.selectAll()
        editor.committed.connect(self._commit_note_editor)
        editor.cancelled.connect(self._close_note_editor)
        editor.installEventFilter(self)
        editor.show()
        editor.setFocus()
        self._note_editor = editor
        self._note_editor_item = note

    def _commit_note_editor(self) -> None:
        note = self._note_editor_item
        text = self._note_editor.toPlainText() if self._note_editor is not None else ""
        self._close_note_editor()
        if note is None or note.scene() is None:
            return
        note.set_text(text)

    def _close_note_editor(self) -> None:
        editor = self._note_editor
        self._note_editor = None
        self._note_editor_item = None
        if editor is not None:
            editor.removeEventFilter(self)
            editor.deleteLater()

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def add_node(self, node_id: str, scene_pos: QPointF | None = None) -> NodeItem:
        """Adds a node to the canvas. Without a position, places it in the
        center of the current view with a small cascading offset."""
        if self.consent_gate is not None:
            ok, message = self.consent_gate(node_id)
            if not ok:
                if message:
                    self.message_requested.emit(message, "error")
                return None
        if scene_pos is None:
            scene_pos = self.mapToScene(self.viewport().rect().center())
            offset = (len(self._node_items) % 8) * 24
            scene_pos += QPointF(offset, offset)

        item = create_node_item(
            node_id,
            self._node_name(node_id),
            self._node_category(node_id),
            self._node_inputs(node_id),
            self._node_outputs(node_id),
            specs=manager.node_specs(node_id),
        )
        try:
            item.set_available(manager.contains(node_id))
        except Exception:  # registry hiccup: treat as unavailable
            item.set_available(False)
        item.setFlags(
            item.flags()
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable
        )
        item.setPos(
            self.snap_point(scene_pos - QPointF(item.boundingRect().width() / 2, 0))
        )
        item.snap_provider = self.snap_point
        item.setZValue(len(self._node_items) + 1)
        if self._run_active:
            item.setOpacity(PENDING_OPACITY)

        item.close_requested.connect(lambda: self._remove_node(item))
        item.selected.connect(self._select_node)
        item.moved.connect(self._update_node_wires)
        item.moved.connect(self._on_node_drag_move)
        item.moved.connect(lambda _item: self._graph_mutated("move"))
        item.drag_finished.connect(self._on_node_drag_finished)
        item.port_pressed.connect(self._start_wire)
        item.port_context_requested.connect(self._on_port_context_requested)
        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        if isinstance(item, GroupNodeItem):
            item.open_group_requested.connect(
                lambda g=item: QTimer.singleShot(0, lambda: self.enter_group(g))
            )
            item.ungroup_requested.connect(
                lambda g=item: QTimer.singleShot(0, lambda: self.ungroup_node(g))
            )
        item.message_requested.connect(
            lambda text: self.message_requested.emit(text, "info")
        )
        item.label_edit_requested.connect(self._start_label_edit)
        item.preview_requested.connect(self._on_node_preview_requested)
        if hasattr(item, "queue_manage_requested"):
            item.queue_manage_requested.connect(
                lambda it=item: self._manage_file_queue(it)
            )
        item.fleet_action_requested.connect(self._on_fleet_action)
        item.selected_items_provider = self.selected_nodes
        if isinstance(item, StrategyNodeItem):
            item.strategy_change_requested.connect(
                lambda key, it=item: self.set_strategy(it, key)
            )
            if not self._restoring:
                node_specs = manager.node_specs(node_id) or {}
                default_strat = str(node_specs.get("default_strategy") or "").strip()
                if default_strat and not item.strategy():
                    item.set_strategy(default_strat)
        if hasattr(item, "file_changed"):
            item.file_changed.connect(
                lambda _it=item: self._graph_mutated("file")
            )

        self._scene.addItem(item)
        self._node_items.append(item)
        self._select_node(item)
        self._graph_mutated("add")
        return item

    def _on_theme_changed(self, _theme_id: str) -> None:
        """Repaint the scene with the refreshed theme constants."""
        self._scene.update()
        self.viewport().update()

    def _on_font_changed(self, _family: str) -> None:
        """Repaint the scene: node chrome sizes and wires follow the font scale."""
        for item in self._node_items:
            item.refresh_layout()
        for conn in self._connections:
            self._update_connection_path(conn)
        for note in self._note_items:
            note.update()
        self._scene.update()
        self.viewport().update()

    def refresh_node_availability(self) -> None:
        """Re-syncs every node's availability against the registry.

        Called after extensions change: disabling/removing an extension marks
        its canvas nodes unavailable (kept but blocked from runs); enabling or
        re-importing restores them. A node restored while its module was
        missing was created without ports; when it becomes available again its
        ports are rebuilt so it can be connected and used normally.
        """
        for item in self._node_items:
            try:
                restored = False
                available = manager.contains(item.node_id())
                if available and not item.is_available():
                    restored = True
                item.set_available(available)
                if restored and not item.inputs() and not item.outputs():
                    inputs, outputs = manager.load_ports(item.node_id())
                    if inputs or outputs:
                        item.rebuild_ports(inputs, outputs)
            except Exception:  # registry hiccup: treat as unavailable
                item.set_available(False)

    def _remove_node(self, item: NodeItem) -> None:
        from lynceus.nodes._subgraph import is_boundary_node_id

        if is_boundary_node_id(item.node_id()):
            return
        if item in self._node_items:
            self._item_by_iid.pop(item.iid, None)
            for connection in list(self._connections):
                if (
                    connection.source.node is item
                    or connection.target.node is item
                ):
                    self._disconnect(connection)
            item.on_node_removed()
            self._node_items.remove(item)
            self._scene.removeItem(item)
            if self.selected_item() is item and not self._syncing_selection:
                self._blank_inspector()
            self._graph_mutated("remove")

    def selected_nodes(self) -> list:
        """Currently selected items (native and custom flags are synced)."""
        return [item for item in self._node_items if item.isSelected()]

    def _select_node(self, item: NodeItem) -> None:
        # Collapse + raise; the funnel owns _selected_item/emission.
        self._syncing_selection = True
        try:
            for other in self._node_items:
                other.set_selected(other is item)
            item.setZValue(max((i.zValue() for i in self._node_items), default=0) + 1)
        finally:
            self._syncing_selection = False
        if not self._restoring:
            self._sync_inspector_to_scene()

    def _sync_inspector_to_scene(self) -> None:
        """Inspector rule from the live scene selection.

        Exactly one selected node shows its config; several show the
        multi-selection panel (``nodes_selected``); zero shows the
        placeholder. Emits only on change (scene signals fire per item
        during bulk updates, and several canvas paths already blank it).
        """
        if self._restoring or self._syncing_selection:
            return
        selected = self.selected_nodes()
        if len(selected) == 1:
            item = selected[0]
            if self._selected_item is not item:
                self._selected_item = item
                self._inspector_multi = None
                self._inspector_busy = True
                self.node_selected.emit(item)
            return
        if len(selected) > 1:
            self._selected_item = None
            items = list(selected)
            if items != self._inspector_multi:
                self._inspector_multi = items
                self._inspector_busy = True
                self.nodes_selected.emit(items)
            return
        self._selected_item = None
        self._inspector_multi = None
        if self._inspector_busy:
            self._inspector_busy = False
            self.node_selected.emit(None)

    def _blank_inspector(self) -> None:
        """Force the placeholder (bulk deletes, graph clear, background click)."""
        self._selected_item = None
        self._inspector_multi = None
        if self._inspector_busy:
            self._inspector_busy = False
            self.node_selected.emit(None)

    def selected_item(self) -> NodeItem | None:
        return getattr(self, "_selected_item", None)

    def on_config_changed(self, iid: str) -> None:
        """Inspector edit: configuration changes never affect a running session,
        so the node just goes stale (strategy changes arrive via
        ``on_strategy_requested``, which keeps canvas and Inspector in sync).

        The value is already written by the Inspector when this arrives, so
        the mutation joins the undo history here (post-mutation record) and
        marks the project dirty.
        """
        for item in self._node_items:
            if item.iid == iid:
                item.mark_stale()
                self._graph_mutated("config")
                return

    def on_strategy_requested(self, iid: str, key: str) -> None:
        """Inspector wants a strategy change: route it through the single
        mutator so cables are cut and ports rebuilt in both views."""
        for item in self._node_items:
            if item.iid != iid:
                continue
            self.set_strategy(item, key)
            return

    def set_strategy(self, item: NodeItem, key: str) -> None:
        """Apply a strategy to a strategy node, preserving compatible cables.

        Ports are rebuilt from the selected variant. Existing incoming and
        outgoing connections whose endpoints remain compatible are rebound to
        the rebuilt ports; only incompatible cables are disconnected, emitting
        a notice only when at least one cable had to be dropped.
        """
        if not isinstance(item, StrategyNodeItem) or key == item.strategy():
            return
        old_inputs = item.inputs()
        old_outputs = item.outputs()
        saved_in: list[tuple[Connection, int, str, str]] = []
        saved_out: list[tuple[Connection, int, str, str]] = []
        for conn in list(self._connections):
            if conn.target.node is item and conn.target in old_inputs:
                saved_in.append((
                    conn,
                    old_inputs.index(conn.target),
                    conn.target.port_type_id,
                    conn.target.name_en or conn.target.name,
                ))
            elif conn.source.node is item and conn.source in old_outputs:
                saved_out.append((
                    conn,
                    old_outputs.index(conn.source),
                    conn.source.port_type_id,
                    conn.source.name_en or conn.source.name,
                ))

        # One undo step for the whole change: any dropped cables belong to it.
        self._op_kind = "strategy"
        dropped = 0
        affected_nodes: set[NodeItem] = {item}
        try:
            item.set_strategy(key)
            new_inputs = item.inputs()
            new_outputs = item.outputs()

            for conn, old_idx, old_type, old_name in saved_in:
                matched_in = self._match_rebuilt_input(
                    conn.source, new_inputs, old_idx, old_type, old_name
                )
                if matched_in is not None:
                    conn.target = matched_in
                    matched_in.connections.append(conn)
                    affected_nodes.add(conn.source.node)
                else:
                    self._disconnect(conn)
                    dropped += 1

            for conn, old_idx, old_type, old_name in saved_out:
                matched_out = self._match_rebuilt_output(
                    conn.target, new_outputs, old_idx, old_type, old_name
                )
                if matched_out is not None:
                    conn.source = matched_out
                    matched_out.connections.append(conn)
                    conn.path_item.setPen(
                        QPen(
                            QColor(get_port_color(matched_out.port_type_id)),
                            WIRE_WIDTH,
                            Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap,
                            Qt.PenJoinStyle.RoundJoin,
                        )
                    )
                    affected_nodes.add(conn.target.node)
                else:
                    self._disconnect(conn)
                    dropped += 1

            item.mark_stale()
        finally:
            self._op_kind = None

        self._propagate_generic_types(item)
        for node in affected_nodes:
            node.on_connection_changed()
        self._update_node_wires(item)
        if dropped > 0 and not self._restoring:
            self.message_requested.emit(
                t(
                    "{n} incompatible connection(s) disconnected after strategy change"
                ).format(n=dropped),
                "warning",
            )
        if self._selected_item is item:
            self.inspector_refresh_requested.emit()
        self._graph_mutated("strategy")

    def _open_replace_node_popup(self, item: NodeItem) -> None:
        """Show the searchable replacement popup next to ``item``."""
        from lynceus.ui.nodes.quick_insert import ReplaceNodePopup

        if self._replace_popup is None:
            self._replace_popup = ReplaceNodePopup(self)
            self._replace_popup.replacement_chosen.connect(
                self._on_replace_node_chosen
            )
        self._replace_target_item = item
        center_scene = item.sceneBoundingRect().center()
        global_pos = self.viewport().mapToGlobal(self.mapFromScene(center_scene))
        self._replace_popup.open_for_node(item, global_pos)

    def _on_replace_node_chosen(self, node_id: str, strategy_key: str) -> None:
        target = self._replace_target_item
        self._replace_target_item = None
        if target is not None and target in self._node_items:
            self.replace_node(target, node_id, strategy_key)

    def _snapshot_node_wires(
        self, item: NodeItem
    ) -> tuple[list[tuple[Connection, int, str, str]], list[tuple[Connection, int, str, str]]]:
        old_inputs = item.inputs()
        old_outputs = item.outputs()
        saved_in: list[tuple[Connection, int, str, str]] = []
        saved_out: list[tuple[Connection, int, str, str]] = []
        for conn in list(self._connections):
            if conn.target.node is item and conn.target in old_inputs:
                saved_in.append((
                    conn,
                    old_inputs.index(conn.target),
                    conn.target.port_type_id,
                    conn.target.name_en or conn.target.name,
                ))
            elif conn.source.node is item and conn.source in old_outputs:
                saved_out.append((
                    conn,
                    old_outputs.index(conn.source),
                    conn.source.port_type_id,
                    conn.source.name_en or conn.source.name,
                ))
        return saved_in, saved_out

    def _transfer_node_wires(
        self,
        saved_in: list[tuple[Connection, int, str, str]],
        saved_out: list[tuple[Connection, int, str, str]],
        replacement: NodeItem,
    ) -> tuple[int, set[NodeItem]]:
        """Rebind compatible saved wires onto ``replacement`` and disconnect others."""
        new_inputs = replacement.inputs()
        new_outputs = replacement.outputs()
        dropped = 0
        affected_nodes: set[NodeItem] = set()
        for conn, old_idx, old_type, old_name in saved_out:
            matched_out = self._match_rebuilt_output(
                conn.target, new_outputs, old_idx, old_type, old_name
            )
            if matched_out is not None:
                if conn in conn.source.connections:
                    conn.source.connections.remove(conn)
                conn.source = matched_out
                matched_out.connections.append(conn)
                conn.path_item.setPen(
                    QPen(
                        QColor(get_port_color(matched_out.port_type_id)),
                        WIRE_WIDTH,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                affected_nodes.add(conn.target.node)
            else:
                self._disconnect(conn)
                dropped += 1

        for conn, old_idx, old_type, old_name in saved_in:
            matched_in = self._match_rebuilt_input(
                conn.source, new_inputs, old_idx, old_type, old_name
            )
            if matched_in is not None:
                if conn in conn.target.connections:
                    conn.target.connections.remove(conn)
                conn.target = matched_in
                matched_in.connections.append(conn)
                affected_nodes.add(conn.source.node)
            else:
                self._disconnect(conn)
                dropped += 1
        return dropped, affected_nodes

    def _finalize_node_replace(
        self, new_item: NodeItem, dropped: int, affected_nodes: set[NodeItem]
    ) -> None:
        affected_nodes.add(new_item)
        self._propagate_generic_types(new_item)
        for node in affected_nodes:
            node.on_connection_changed()
        self._update_node_wires(new_item)
        self._select_node(new_item)
        self._sync_inspector_to_scene()
        if dropped > 0 and not self._restoring:
            self.message_requested.emit(
                t(
                    "{n} incompatible connection(s) disconnected after replacing node"
                ).format(n=dropped),
                "warning",
            )
        self._graph_mutated("replace")

    def replace_node(
        self, item: NodeItem, new_node_id: str, strategy_key: str = ""
    ) -> NodeItem | None:
        """Swap ``item`` in place for ``new_node_id`` while preserving compatible wires."""
        from lynceus.nodes._subgraph import GROUP_NODE_ID, is_boundary_node_id

        if (
            item not in self._node_items
            or is_boundary_node_id(item.node_id())
            or item.node_id() == GROUP_NODE_ID
        ):
            return None
        if self.consent_gate is not None:
            ok, message = self.consent_gate(new_node_id)
            if not ok:
                if message:
                    self.message_requested.emit(message, "error")
                return None

        old_pos = item.pos()
        old_muted = item.is_muted()
        saved_in, saved_out = self._snapshot_node_wires(item)

        prev_restoring = self._restoring
        self._restoring = True
        self._syncing_selection = True
        dropped = 0
        affected_nodes: set[NodeItem] = set()
        new_item: NodeItem | None = None
        try:
            new_item = self.add_node(new_node_id, old_pos)
            if new_item is None:
                return None
            new_item.setPos(old_pos)
            if strategy_key and isinstance(new_item, StrategyNodeItem):
                new_item.set_strategy(strategy_key)
            if old_muted:
                new_item.set_muted(True)

            dropped, affected_nodes = self._transfer_node_wires(
                saved_in, saved_out, new_item
            )
            self._remove_node(item)
            new_item.mark_stale()
        finally:
            self._restoring = prev_restoring
            self._syncing_selection = False

        self._finalize_node_replace(new_item, dropped, affected_nodes)
        return new_item

    def replace_node_with_existing(
        self, target: NodeItem, replacement: NodeItem
    ) -> bool:
        """Replace ``target`` with an existing canvas ``replacement`` node."""
        from lynceus.nodes._subgraph import GROUP_NODE_ID, is_boundary_node_id

        if (
            target is replacement
            or target not in self._node_items
            or replacement not in self._node_items
            or is_boundary_node_id(target.node_id())
            or target.node_id() == GROUP_NODE_ID
        ):
            return False

        old_pos = target.pos()
        saved_in, saved_out = self._snapshot_node_wires(target)

        prev_restoring = self._restoring
        self._restoring = True
        self._syncing_selection = True
        dropped = 0
        affected_nodes: set[NodeItem] = set()
        try:
            replacement.setPos(old_pos)
            dropped, affected_nodes = self._transfer_node_wires(
                saved_in, saved_out, replacement
            )
            self._remove_node(target)
            replacement.mark_stale()
        finally:
            self._restoring = prev_restoring
            self._syncing_selection = False

        self._finalize_node_replace(replacement, dropped, affected_nodes)
        return True

    def _open_insert_on_wire_popup(
        self, conn: Connection, scene_pos: QPointF, screen_pos: QPoint
    ) -> None:
        """Show the searchable popup of nodes that can splice onto ``conn``."""
        from lynceus.ui.nodes.quick_insert import InsertOnWirePopup

        if self._wire_insert_popup is None:
            self._wire_insert_popup = InsertOnWirePopup(self)
            self._wire_insert_popup.node_chosen.connect(
                self._on_insert_on_wire_chosen
            )
        self._wire_insert_ctx = (conn, QPointF(scene_pos))
        self._wire_insert_popup.open_for_wire(conn.source, conn.target, screen_pos)

    def _on_insert_on_wire_chosen(self, node_id: str, strategy_key: str) -> None:
        ctx = self._wire_insert_ctx
        self._wire_insert_ctx = None
        if ctx is None:
            return
        conn, scene_pos = ctx
        if conn in self._connections:
            self.insert_node_on_wire(conn, node_id, scene_pos, strategy_key)

    @staticmethod
    def _match_splice_ports(conn: Connection, item: NodeItem) -> tuple[Port, Port] | None:
        """Return ``(in_port, out_port)`` on ``item`` that can splice ``conn``."""
        in_match = None
        for p in item.inputs():
            if (
                not p.is_full()
                and p.group_conflict() is None
                and conn.source.can_connect_to(p)
            ):
                in_match = p
                break
        if in_match is None:
            return None
        out_match = None
        for p in item.outputs():
            if p.can_connect_to(conn.target):
                out_match = p
                break
        if out_match is None:
            return None
        return in_match, out_match

    def insert_node_on_wire(
        self,
        conn: Connection,
        new_node_id: str,
        scene_pos: QPointF,
        strategy_key: str = "",
    ) -> NodeItem | None:
        """Create ``new_node_id`` at ``scene_pos`` and splice it onto ``conn``."""
        if conn not in self._connections:
            return None
        if self.consent_gate is not None:
            ok, message = self.consent_gate(new_node_id)
            if not ok:
                if message:
                    self.message_requested.emit(message, "error")
                return None

        src_port = conn.source
        dst_port = conn.target
        prev_restoring = self._restoring
        self._restoring = True
        self._syncing_selection = True
        new_item: NodeItem | None = None
        spliced = False
        try:
            new_item = self.add_node(new_node_id, scene_pos)
            if new_item is None:
                return None
            new_item.setPos(
                self.snap_point(
                    scene_pos
                    - QPointF(
                        new_item.boundingRect().width() / 2.0,
                        new_item.boundingRect().height() / 2.0,
                    )
                )
            )
            if strategy_key and isinstance(new_item, StrategyNodeItem):
                new_item.set_strategy(strategy_key)
            ports = self._match_splice_ports(conn, new_item)
            if ports is not None:
                in_port, out_port = ports
                self._disconnect(conn)
                self._create_connection(src_port, in_port)
                self._create_connection(out_port, dst_port)
                spliced = True
        finally:
            self._restoring = prev_restoring
            self._syncing_selection = False

        if new_item is not None:
            self._propagate_generic_types(new_item)
            src_port.node.on_connection_changed()
            dst_port.node.on_connection_changed()
            new_item.on_connection_changed()
            self._update_node_wires(new_item)
            self._select_node(new_item)
            self._sync_inspector_to_scene()
            self._graph_mutated("insert_on_wire" if spliced else "add")
        return new_item

    def splice_existing_node_on_wire(
        self, item: NodeItem, conn: Connection
    ) -> bool:
        """Splice an existing unconnected canvas node ``item`` onto ``conn``."""
        if (
            item not in self._node_items
            or conn not in self._connections
            or conn.source.node is item
            or conn.target.node is item
        ):
            return False
        ports = self._match_splice_ports(conn, item)
        if ports is None:
            return False
        in_port, out_port = ports
        src_port = conn.source
        dst_port = conn.target
        prev_restoring = self._restoring
        self._restoring = True
        try:
            self._disconnect(conn)
            self._create_connection(src_port, in_port)
            self._create_connection(out_port, dst_port)
        finally:
            self._restoring = prev_restoring
        self._propagate_generic_types(item)
        src_port.node.on_connection_changed()
        dst_port.node.on_connection_changed()
        item.on_connection_changed()
        self._update_node_wires(item)
        self._graph_mutated("insert_on_wire")
        return True

    def _node_has_connections(self, item: NodeItem) -> bool:
        return any(
            c.source.node is item or c.target.node is item
            for c in self._connections
        )

    def _set_drop_highlights(
        self, node: NodeItem | None = None, wire: WirePathItem | None = None
    ) -> None:
        if self._drop_highlight_node is not None and self._drop_highlight_node is not node:
            self._drop_highlight_node.set_drop_highlight(False)
        self._drop_highlight_node = node
        if node is not None:
            node.set_drop_highlight(True)

        if self._drop_highlight_wire is not None and self._drop_highlight_wire is not wire:
            self._drop_highlight_wire.set_drop_highlight(False)
        self._drop_highlight_wire = wire
        if wire is not None:
            wire.set_drop_highlight(True)

    def _find_replace_target_at(
        self, scene_pos: QPointF, exclude_item: NodeItem | None = None
    ) -> NodeItem | None:
        from lynceus.nodes._subgraph import GROUP_NODE_ID, is_boundary_node_id

        matches = [
            it
            for it in self._node_items
            if it is not exclude_item
            and not is_boundary_node_id(it.node_id())
            and it.node_id() != GROUP_NODE_ID
            and it.sceneBoundingRect().contains(scene_pos)
        ]
        if not matches:
            return None
        matches.sort(key=lambda it: it.zValue(), reverse=True)
        return matches[0]

    def _find_wire_at(
        self, scene_pos: QPointF, exclude_node: NodeItem | None = None
    ) -> Connection | None:
        for conn in self._connections:
            if conn.source.node is exclude_node or conn.target.node is exclude_node:
                continue
            path_item = conn.path_item
            if path_item.shape().contains(path_item.mapFromScene(scene_pos)):
                return conn
        return None

    def _outputs_satisfy_target(
        self, cand_out_types: list[str], target: NodeItem
    ) -> bool:
        from lynceus.nodes.ports import can_connect

        out_ports = target.outputs()
        if not cand_out_types or not out_ports:
            return False
        required_targets = [
            conn.target.port_type_id
            for port in out_ports
            for conn in port.connections
        ]
        if required_targets:
            return all(
                any(can_connect(ct, dst_t) for ct in cand_out_types)
                for dst_t in required_targets
            )
        target_types = [p.port_type_id for p in out_ports]
        return any(
            can_connect(ct, st) or ct == st
            for ct in cand_out_types
            for st in target_types
        )

    def _confirm_replace_node(self, target: NodeItem, new_label: str) -> bool:
        return (
            QMessageBox.question(
                self,
                t("Replace node"),
                t(
                    "Replace '{old}' with '{new}'? Compatible output connections will be kept."
                ).format(old=target.display_label(), new=new_label),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            == QMessageBox.StandardButton.Yes
        )

    def _on_node_drag_move(self, item: NodeItem) -> None:
        if not getattr(item, "_dragging", False) or len(self.selected_nodes()) > 1:
            self._set_drop_highlights(None, None)
            return
        center = item.sceneBoundingRect().center()
        target = self._find_replace_target_at(center, exclude_item=item)
        if target is not None:
            directly_wired = any(
                (c.source.node is item and c.target.node is target)
                or (c.source.node is target and c.target.node is item)
                for c in self._connections
            )
            out_types = [p.port_type_id for p in item.outputs()]
            if not directly_wired and self._outputs_satisfy_target(out_types, target):
                self._set_drop_highlights(node=target, wire=None)
                return

        if not self._node_has_connections(item):
            conn = self._find_wire_at(center, exclude_node=item)
            if conn is not None and self._match_splice_ports(conn, item) is not None:
                self._set_drop_highlights(node=None, wire=conn.path_item)
                return

        self._set_drop_highlights(None, None)

    def _on_node_drag_finished(self, item: NodeItem) -> None:
        self._set_drop_highlights(None, None)
        if item not in self._node_items or len(self.selected_nodes()) > 1:
            return
        center = item.sceneBoundingRect().center()
        target = self._find_replace_target_at(center, exclude_item=item)
        if target is not None:
            directly_wired = any(
                (c.source.node is item and c.target.node is target)
                or (c.source.node is target and c.target.node is item)
                for c in self._connections
            )
            out_types = [p.port_type_id for p in item.outputs()]
            if not directly_wired and self._outputs_satisfy_target(out_types, target):
                if self._confirm_replace_node(target, item.display_label()):
                    self.replace_node_with_existing(target, item)
                return

        if not self._node_has_connections(item):
            conn = self._find_wire_at(center, exclude_node=item)
            if conn is not None and self._match_splice_ports(conn, item) is not None:
                self.splice_existing_node_on_wire(item, conn)

    @staticmethod
    def _match_rebuilt_input(
        source: Port,
        new_inputs: list[Port],
        old_idx: int,
        old_type: str,
        old_name: str,
    ) -> Port | None:
        def _ok(candidate: Port) -> bool:
            return (
                not candidate.is_full()
                and candidate.group_conflict() is None
                and source.can_connect_to(candidate)
            )

        if 0 <= old_idx < len(new_inputs) and _ok(new_inputs[old_idx]):
            return new_inputs[old_idx]
        for candidate in new_inputs:
            if (
                candidate.port_type_id == old_type
                or (candidate.name_en or candidate.name) == old_name
            ) and _ok(candidate):
                return candidate
        for candidate in new_inputs:
            if _ok(candidate):
                return candidate
        return None

    @staticmethod
    def _match_rebuilt_output(
        target: Port,
        new_outputs: list[Port],
        old_idx: int,
        old_type: str,
        old_name: str,
    ) -> Port | None:
        if 0 <= old_idx < len(new_outputs) and new_outputs[old_idx].can_connect_to(target):
            return new_outputs[old_idx]
        for candidate in new_outputs:
            if (
                candidate.port_type_id == old_type
                or (candidate.name_en or candidate.name) == old_name
            ) and candidate.can_connect_to(target):
                return candidate
        for candidate in new_outputs:
            if candidate.can_connect_to(target):
                return candidate
        return None

    def on_node_renamed(self, _iid: str) -> None:
        """Renamed from the Inspector: cosmetic, marks the project dirty."""
        self._graph_mutated("label")

    def retranslate_items(self) -> None:
        """Re-apply translations to the item labels."""
        for item in self._node_items:
            item.retranslate()
        self._update_pending_chip()

    def _update_node_wires(self, item: NodeItem) -> None:
        if len(self._connections) <= 200:
            for connection in self._connections:
                self._update_connection_path(connection)
            return
        for connection in self._connections:
            if (
                connection.source.node is item
                or connection.target.node is item
            ):
                self._update_connection_path(connection)

    # ------------------------------------------------------------------
    # Projects (graph serialization)
    # ------------------------------------------------------------------

    def clear_graph(self) -> None:
        """Removes all nodes and connections from the canvas."""
        # Restoring/opening must not pollute the undo history with the
        # intermediate disconnects this method emits.
        self._pending_view = None
        prev_restoring = self._restoring
        self._restoring = True
        try:
            for connection in list(self._connections):
                self._disconnect(connection)
            self._close_note_editor()
            for note in list(self._note_items):
                self._scene.removeItem(note)
            self._note_items.clear()
            self._syncing_selection = True
            try:
                for item in list(self._node_items):
                    item.on_node_removed()
                    self._scene.removeItem(item)
                self._node_items.clear()
            finally:
                self._syncing_selection = False
        finally:
            self._restoring = prev_restoring
        self._blank_inspector()

    def serialize_graph(self) -> dict:
        """Live graph as a project document: nodes, edges and view."""
        from lynceus.ui.nodes import canvas_groups

        return canvas_groups.build_root_document(self)

    def restore_graph(self, data: dict) -> list[str]:
        """Rebuild the graph from an already-validated project document."""
        if not self._restoring and getattr(self, "_group_stack", None):
            self._group_stack.clear()
            self._update_group_breadcrumb()
        return _serializer.restore_graph(
            self, data, min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM
        )

    # ------------------------------------------------------------------
    # Connections
    # ------------------------------------------------------------------

    @staticmethod
    def _can_wire_pair(p1: Port, p2: Port) -> bool:
        if p1.kind == p2.kind or p1.node is p2.node:
            return False
        in_p = p2 if p1.kind == "output" else p1
        if in_p.is_full() or in_p.group_conflict() is not None:
            return False
        return p1.can_connect_to(p2)

    def _compatible_ports_for(self, source: Port) -> dict[NodeItem, set[Port]]:
        compat: dict[NodeItem, set[Port]] = {source.node: {source}}
        for item in self._node_items:
            if item is source.node:
                continue
            candidates = item.inputs() if source.kind == "output" else item.outputs()
            matched = {p for p in candidates if self._can_wire_pair(source, p)}
            if matched:
                compat[item] = matched
        return compat

    def _clear_wire_drag_state(self) -> None:
        self._wire_snap_target = None
        for item in self._node_items:
            item.set_wire_drag_state(False)

    def _start_wire(self, port: Port) -> None:
        self._wire_unplugged_from = None
        initial_pos = self._port_scene_pos(port)
        if port.kind == "input" and port.connections:
            # Dragging from a wired input unplugs the existing cable and lets
            # the operator redirect its upstream output to another socket.
            existing = port.connections[-1]
            orig_source = existing.source
            self._wire_unplugged_from = port
            self._disconnect(existing)
            port = orig_source
        self._wire_source = port
        self._wire_snap_target = None
        compat_by_item = self._compatible_ports_for(port)
        for item in self._node_items:
            item.set_wire_drag_state(True, compat_by_item.get(item), None)

        self._ghost_item = QGraphicsPathItem()
        ghost = QColor(get_port_color(port.port_type_id)).darker(125)
        self._ghost_item.setPen(
            QPen(ghost, WIRE_WIDTH, Qt.PenStyle.DashLine,
                 Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        self._ghost_item.setZValue(0)
        self._scene.addItem(self._ghost_item)
        self.viewport().grabMouse()
        self._update_ghost(initial_pos)

    def _compatible_port_at(
        self, scene_pos: QPointF, source: Port, radius: float = WIRE_SNAP_RADIUS
    ) -> Port | None:
        best_port: Port | None = None
        best_dist = radius + 1e-6
        for item in self._node_items:
            if item is source.node:
                continue
            candidates = item.inputs() if source.kind == "output" else item.outputs()
            for port in candidates:
                if not self._can_wire_pair(source, port):
                    continue
                dist = (self._port_scene_pos(port) - scene_pos).manhattanLength()
                if dist <= best_dist:
                    best_dist = dist
                    best_port = port
        return best_port

    def _port_at_kind(self, scene_pos: QPointF, kind: str) -> Port | None:
        for item in self._node_items:
            ports = item.inputs() if kind == "input" else item.outputs()
            for port in ports:
                if (self._port_scene_pos(port) - scene_pos).manhattanLength() <= WIRE_HIT_MARGIN:
                    return port
        return None

    def _update_ghost(self, scene_pos: QPointF) -> None:
        if self._wire_source is None or self._ghost_item is None:
            return
        snap = self._compatible_port_at(scene_pos, self._wire_source)
        if snap is not self._wire_snap_target:
            self._wire_snap_target = snap
            compat_by_item = self._compatible_ports_for(self._wire_source)
            for item in self._node_items:
                item.set_wire_drag_state(
                    True,
                    compat_by_item.get(item),
                    snap if (snap is not None and snap.node is item) else None,
                )
        start = self._port_scene_pos(self._wire_source)
        end = self._port_scene_pos(snap) if snap is not None else scene_pos
        base_color = QColor(get_port_color(self._wire_source.port_type_id))
        if snap is not None:
            self._ghost_item.setPen(
                QPen(
                    base_color,
                    WIRE_WIDTH + 0.5,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
        else:
            self._ghost_item.setPen(
                QPen(
                    base_color.darker(125),
                    WIRE_WIDTH,
                    Qt.PenStyle.DashLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
        if self._wire_source.kind == "output":
            self._ghost_item.setPath(self._bezier(start, end))
        else:
            self._ghost_item.setPath(self._bezier(end, start))

    def _finish_wire(self, scene_pos: QPointF) -> None:
        source = self._wire_source
        unplugged_from = self._wire_unplugged_from
        self._wire_source = None
        self._wire_unplugged_from = None
        self.viewport().releaseMouse()
        self._clear_wire_drag_state()
        if self._ghost_item is not None:
            self._scene.removeItem(self._ghost_item)
            self._ghost_item = None
        if source is None:
            return

        target_kind = "input" if source.kind == "output" else "output"
        target = self._compatible_port_at(scene_pos, source)
        if target is None:
            target = self._port_at_kind(scene_pos, target_kind)
        if target is None:
            from lynceus.ui.nodes import canvas_groups

            if source.kind == "output":
                if canvas_groups.handle_group_node_wire_drop(self, source, scene_pos):
                    return
                if canvas_groups.handle_boundary_wire_drop(self, source, scene_pos):
                    return
            if unplugged_from is not None:
                # Releasing an unplugged cable on empty canvas simply leaves it disconnected.
                return
            start = self._port_scene_pos(source)
            if (scene_pos - start).manhattanLength() > 22.0:
                if source.kind == "output":
                    self._offer_quick_add(source, scene_pos)
                else:
                    self._offer_quick_add_producer(source, scene_pos)
            return

        out_port, in_port = (
            (source, target) if source.kind == "output" else (target, source)
        )
        if in_port.is_full():
            self.message_requested.emit(t("Input already connected"), "error")
            return

        selected = self.selected_nodes()
        other_selected = [n for n in selected if n is not out_port.node]
        if in_port.node in selected and len(other_selected) >= 2:
            count = self.connect_output_to_selected(out_port, preferred_in_port=in_port)
            if count > 1:
                self.message_requested.emit(
                    t("Connected {n} selected node(s)").format(n=count), "info"
                )
            return
        other_sources = [n for n in selected if n is not in_port.node]
        if out_port.node in selected and in_port.node not in selected and len(other_sources) >= 2:
            from lynceus.nodes._subgraph import GROUP_OUTPUT_ID

            if in_port.node.node_id() == GROUP_OUTPUT_ID and self._group_stack:
                from lynceus.ui.nodes import canvas_groups

                count = canvas_groups.expose_selected_as_group_outputs(
                    self, preferred_port=out_port
                )
                if count > 0:
                    self.message_requested.emit(
                        t("Exposed {n} port(s) as Group Output").format(n=count), "info"
                    )
                return
            count = self.connect_selected_to_input(in_port)
            if count > 1:
                self.message_requested.emit(
                    t("Connected {n} selected node(s)").format(n=count), "info"
                )
            return

        self._create_connection(out_port, in_port)

    def _find_free_compatible_input(
        self,
        out_port: Port,
        node: NodeItem,
        *,
        preferred: Port | None = None,
    ) -> Port | None:
        """Return the best free compatible input port on *node* for *out_port*."""
        if preferred is not None:
            for p in node.inputs():
                if (
                    not p.is_full()
                    and p.name == preferred.name
                    and p.port_type_id == preferred.port_type_id
                    and self._can_wire_pair(out_port, p)
                    and p.group_conflict() is None
                ):
                    return p
        for p in node.inputs():
            if (
                not p.is_full()
                and self._can_wire_pair(out_port, p)
                and p.group_conflict() is None
            ):
                return p
        return None

    def connect_output_to_selected(
        self,
        out_port: Port,
        preferred_in_port: Port | None = None,
    ) -> int:
        """Connect *out_port* to a free compatible input on every selected node."""
        connected = 0
        for node in self.selected_nodes():
            if node is out_port.node:
                continue
            if preferred_in_port is not None and node is preferred_in_port.node:
                target_in = (
                    preferred_in_port
                    if not preferred_in_port.is_full()
                    and preferred_in_port.group_conflict() is None
                    else None
                )
            else:
                target_in = self._find_free_compatible_input(
                    out_port, node, preferred=preferred_in_port
                )
            if target_in is None:
                continue
            self._create_connection(out_port, target_in)
            connected += 1
        return connected

    def _connect_port_to_selected_with_notice(self, out_port: Port) -> None:
        count = self.connect_output_to_selected(out_port)
        if count > 0:
            self.message_requested.emit(
                t("Connected {n} selected node(s)").format(n=count), "info"
            )

    def _find_compatible_output(self, node: NodeItem, in_port: Port) -> Port | None:
        """Return the first output port on *node* whose type can feed *in_port*."""
        for p in node.outputs():
            if p.can_connect_to(in_port):
                return p
        return None

    def connect_selected_to_input(self, in_port: Port) -> int:
        """Connect all selected source nodes into *in_port* (growing dynamic slots)."""
        target_node = in_port.node
        sources = sorted(
            (n for n in self.selected_nodes() if n is not target_node),
            key=lambda n: (n.pos().y(), n.pos().x()),
        )
        connected = 0
        for src_node in sources:
            out_port = self._find_compatible_output(src_node, in_port)
            if out_port is None:
                continue
            target_in = self._find_free_compatible_input(
                out_port, target_node, preferred=in_port
            )
            if target_in is None:
                continue
            self._create_connection(out_port, target_in)
            connected += 1
        return connected

    def _connect_selected_to_input_with_notice(self, in_port: Port) -> None:
        count = self.connect_selected_to_input(in_port)
        if count > 0:
            self.message_requested.emit(
                t("Connected {n} selected node(s)").format(n=count), "info"
            )

    def _expose_selected_outputs_with_notice(self, preferred_port: Port | None = None) -> None:
        from lynceus.ui.nodes import canvas_groups

        count = canvas_groups.expose_selected_as_group_outputs(
            self, preferred_port=preferred_port
        )
        if count > 0:
            self.message_requested.emit(
                t("Exposed {n} port(s) as Group Output").format(n=count), "info"
            )

    def _exec_quick_add_menu(
        self,
        matches: list[tuple[str, str, str, str | None]],
        scene_pos: QPointF,
    ) -> tuple[str, str | None] | None:
        if not matches:
            return None
        matches.sort(key=lambda item: (t(item[0]) if item[0] else "", t(item[1])))
        menu = QMenu(self)
        title_act = menu.addAction(t("Connect to new node..."))
        title_act.setEnabled(False)
        menu.addSeparator()
        if len(matches) <= 6:
            for cat, name, nid, strat in matches:
                label = f"{t(cat)} · {t(name)}" if cat else t(name)
                act = menu.addAction(label)
                act.setData((nid, strat))
        else:
            by_cat: dict[str, list[tuple[str, str, str | None]]] = {}
            for cat, name, nid, strat in matches:
                by_cat.setdefault(t(cat) if cat else t("Other"), []).append(
                    (t(name), nid, strat)
                )
            for cat_label, entries in by_cat.items():
                sub = menu.addMenu(cat_label)
                for node_label, nid, strat in entries:
                    act = sub.addAction(node_label)
                    act.setData((nid, strat))
        chosen = menu.exec(self.mapToGlobal(self.mapFromScene(scene_pos)))
        if chosen is None or not chosen.data():
            return None
        nid, strat = chosen.data()
        return str(nid), strat

    def _offer_quick_add(self, source: Port, scene_pos: QPointF) -> None:
        """Offer compatible consumer nodes when dropping an output wire onto empty canvas."""
        from lynceus.nodes.ports import can_connect_port

        matches: list[tuple[str, str, str, str | None]] = []
        for info in manager.list_nodes():
            in_ports, _ = manager.load_ports(info.node_id)
            matched_strategy: str | None = None
            if not in_ports and manager.has_variants(info.node_id):
                for v in manager.list_variants(info.node_id):
                    try:
                        vmod = manager.import_variant(info.node_id, v["key"])
                    except Exception:
                        continue
                    v_in = tuple(getattr(vmod, "INPUTS", ()))
                    if any(can_connect_port(source.port_type_id, rp) for rp in v_in):
                        matched_strategy = v["key"]
                        in_ports = v_in
                        break
            for raw_p in in_ports:
                pdef = port_metadata(raw_p)
                if can_connect_port(source.port_type_id, pdef):
                    matches.append((
                        info.category or "",
                        info.name or info.node_id,
                        info.node_id,
                        matched_strategy,
                    ))
                    break
        pick = self._exec_quick_add_menu(matches, scene_pos)
        if pick is None:
            return
        nid, strat = pick
        new_item = self.add_node(nid, scene_pos=scene_pos)
        if new_item is None:
            return
        if strat and isinstance(new_item, StrategyNodeItem):
            self.set_strategy(new_item, strat)
        for in_port in new_item.inputs():
            if not in_port.is_full() and in_port.group_conflict() is None:
                if source.can_connect_to(in_port):
                    self._create_connection(source, in_port)
                    break

    def _offer_quick_add_producer(self, target: Port, scene_pos: QPointF) -> None:
        """Offer compatible producer nodes when dragging an input wire onto empty canvas."""
        from lynceus.nodes.ports import can_connect_port

        in_def = target.input_def()
        matches: list[tuple[str, str, str, str | None]] = []
        for info in manager.list_nodes():
            _, out_ports = manager.load_ports(info.node_id)
            matched_strategy: str | None = None
            if not out_ports and manager.has_variants(info.node_id):
                for v in manager.list_variants(info.node_id):
                    try:
                        vmod = manager.import_variant(info.node_id, v["key"])
                    except Exception:
                        continue
                    v_out = tuple(getattr(vmod, "OUTPUTS", ()))
                    if any(
                        can_connect_port(port_metadata(op).port_type, in_def)
                        for op in v_out
                    ):
                        matched_strategy = v["key"]
                        out_ports = v_out
                        break
            for raw_p in out_ports:
                pdef = port_metadata(raw_p)
                if can_connect_port(pdef.port_type, in_def):
                    matches.append((
                        info.category or "",
                        info.name or info.node_id,
                        info.node_id,
                        matched_strategy,
                    ))
                    break
        pick = self._exec_quick_add_menu(matches, scene_pos)
        if pick is None:
            return
        nid, strat = pick
        new_item = self.add_node(nid, scene_pos=scene_pos)
        if new_item is None:
            return
        if strat and isinstance(new_item, StrategyNodeItem):
            self.set_strategy(new_item, strat)
        for out_port in new_item.outputs():
            if out_port.can_connect_to(target):
                self._create_connection(out_port, target)
                break

    def _propagate_generic_types(self, start_node: NodeItem) -> None:
        """Bind/widen ``type_var`` ports downstream from ``start_node`` and refresh wires."""
        visited: set[NodeItem] = set()
        queue: deque[NodeItem] = deque([start_node])
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            node.sync_generic_ports()
            self._update_node_wires(node)
            for conn in list(self._connections):
                if conn.source.node is not node:
                    continue
                out_p = conn.source
                in_p = conn.target
                conn.path_item.setPen(
                    QPen(
                        QColor(get_port_color(out_p.port_type_id)),
                        WIRE_WIDTH,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                if not out_p.can_connect_to(in_p):
                    if not self._restoring:
                        self.message_requested.emit(
                            t("Incompatible connection: {a} → {b}").format(
                                a=out_p.port_type_id, b=in_p.port_type_id
                            ),
                            "error",
                        )
                    self._disconnect(conn)
                    continue
                queue.append(in_p.node)

    def _create_connection(self, source: Port, target: Port) -> None:
        from lynceus.nodes.ports import ANY_PORT_ID

        if target.port_type_id == ANY_PORT_ID:
            from lynceus.ui.nodes import canvas_groups

            canvas_groups.promote_virtual_port(self, source, target)
            return

        if not source.can_connect_to(target):
            self.message_requested.emit(
                t("Incompatible connection: {a} → {b}").format(
                    a=source.port_type_id, b=target.port_type_id
                ),
                "error",
            )
            return

        conflict = target.group_conflict()
        if conflict is not None:
            self.message_requested.emit(
                t(
                    "Cannot connect '{target}': it is mutually exclusive "
                    "with '{conflict}', which is already connected"
                ).format(target=target.name, conflict=conflict.name),
                "error",
            )
            return

        path_item = WirePathItem()
        path_item.setPen(QPen(QColor(get_port_color(source.port_type_id)),
                                 WIRE_WIDTH, Qt.PenStyle.SolidLine,
                                 Qt.PenCapStyle.RoundCap,
                                 Qt.PenJoinStyle.RoundJoin))
        path_item.setFlags(
            path_item.flags() | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
        )
        path_item.setZValue(0)
        if self._run_active:
            path_item.setOpacity(PENDING_OPACITY)
        self._scene.addItem(path_item)

        connection = Connection(source, target, path_item)
        path_item.connection = connection
        path_item._on_disconnect = lambda c=connection: self._disconnect(c)
        self._connections.append(connection)
        source.connections.append(connection)
        target.connections.append(connection)
        self._update_connection_path(connection)
        self._propagate_generic_types(target.node)
        source.node.on_connection_changed()
        target.node.on_connection_changed()
        if not self._restoring and self._selected_item in (source.node, target.node):
            self.inspector_refresh_requested.emit()
        if (
            not self._restoring
            and target.node.node_id() == "lynceus.nodes.lidar.terrain.generate_chm"
        ):
            src_id = source.node.node_id()
            try:
                dst_slot = target.node.inputs().index(target)
            except ValueError:
                dst_slot = -1
            if (
                (src_id == "lynceus.nodes.lidar.terrain.generate_dsm" and dst_slot == 0)
                or (src_id == "lynceus.nodes.lidar.terrain.generate_dtm" and dst_slot == 1)
            ):
                self.message_requested.emit(
                    t(
                        "Warning: Generate DSM/DTM appears wired to the swapped input on "
                        "Generate CHM (check DTM vs DSM ports)."
                    ),
                    "warning",
                )
        self._graph_mutated("connect")

    def _disconnect(self, connection: Connection) -> None:
        if connection in self._connections:
            self._connections.remove(connection)
            if connection in connection.source.connections:
                connection.source.connections.remove(connection)
            if connection in connection.target.connections:
                connection.target.connections.remove(connection)
            for h in list(connection.handles):
                self._scene.removeItem(h)
            connection.handles.clear()
            self._scene.removeItem(connection.path_item)
            self._propagate_generic_types(connection.target.node)
            connection.source.node.on_connection_changed()
            connection.target.node.on_connection_changed()
            if not self._restoring and self._selected_item in (
                connection.source.node,
                connection.target.node,
            ):
                self.inspector_refresh_requested.emit()
            from lynceus.ui.nodes import canvas_groups

            canvas_groups.on_connection_removed(self, connection)
            self._graph_mutated("disconnect")

    def _rebuild_wire_handles(self, connection: Connection) -> None:
        for h in list(connection.handles):
            self._scene.removeItem(h)
        connection.handles.clear()
        color = QColor(get_port_color(connection.source.port_type_id))
        for idx, pt in enumerate(connection.waypoints):
            handle = _WireHandleItem(connection, idx, pt, color, self)
            self._scene.addItem(handle)
            connection.handles.append(handle)
        if hasattr(connection.path_item, "_is_focused"):
            vis = connection.path_item._is_focused()
            for h in connection.handles:
                h.setVisible(vis)

    def _add_wire_waypoint(self, connection: Connection, pos: QPointF) -> None:
        start = self._port_scene_pos(connection.source)
        end = self._port_scene_pos(connection.target)
        pts = [start, *connection.waypoints, end]
        idx = closest_segment_index(pts, pos)
        connection.waypoints.insert(idx, QPointF(pos))
        self._rebuild_wire_handles(connection)
        self._update_connection_path(connection)
        self._graph_mutated("wire_bend")

    def _remove_wire_waypoint(self, connection: Connection, idx: int) -> None:
        if 0 <= idx < len(connection.waypoints):
            connection.waypoints.pop(idx)
            self._rebuild_wire_handles(connection)
            self._update_connection_path(connection)
            self._graph_mutated("wire_bend")

    def _clear_wire_waypoints(self, connection: Connection) -> None:
        connection.waypoints.clear()
        self._rebuild_wire_handles(connection)
        self._update_connection_path(connection)
        self._graph_mutated("wire_bend")

    def _update_connection_path(self, connection: Connection) -> None:
        start = self._port_scene_pos(connection.source)
        end = self._port_scene_pos(connection.target)
        # Exclude currently dragged nodes so wires stay still underneath when
        # dropping a node onto a wire to insert it.
        grabber = self._scene.mouseGrabberItem()
        dragging = set(self._scene.selectedItems()) if isinstance(grabber, NodeItem) else set()
        if isinstance(grabber, NodeItem):
            dragging.add(grabber)
        obstacles = [
            item.mapRectToScene(item.boundingRect())
            for item in self._node_items
            if item is not connection.source.node
            and item is not connection.target.node
            and item not in dragging
        ]
        connection.path_item.setPath(
            route_wire_path(
                start,
                end,
                obstacles=obstacles,
                waypoints=connection.waypoints or None,
            )
        )

    def _port_scene_pos(self, port: Port) -> QPointF:
        return port.node.mapToScene(port.node.port_center(port))

    def _input_at(self, scene_pos: QPointF) -> Port | None:
        for item in self._node_items:
            for port in item.inputs():
                center = self._port_scene_pos(port)
                if (center - scene_pos).manhattanLength() <= WIRE_HIT_MARGIN:
                    return port
        return None

    @staticmethod
    def _bezier(start: QPointF, end: QPointF) -> QPainterPath:
        return bezier_path(start, end)

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------

    def wheelEvent(self, event) -> None:
        self._pending_view = None
        if self._label_editor is not None:
            self._commit_label_editor()
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        self._zoom_by(factor)

    def reset_view(self) -> None:
        self._pending_view = None
        self.resetTransform()
        self.centerOn(0, 0)
        self.zoomChanged.emit(self.transform().m11())

    def set_zoom_100(self) -> None:
        self._pending_view = None
        self.resetTransform()
        self.zoomChanged.emit(self.transform().m11())

    def mousePressEvent(self, event) -> None:
        if self._label_editor is not None:
            self._commit_label_editor()
        if self._note_editor is not None:
            self._commit_note_editor()
        if event.button() == Qt.MouseButton.MiddleButton or (
            self._space_held and event.button() == Qt.MouseButton.LeftButton
        ):
            self._pending_view = None
            self._panning = True
            self._pan_start = event.position()
            self._pan_h_start = self.horizontalScrollBar().value()
            self._pan_v_start = self.verticalScrollBar().value()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            # Right-click never reaches the scene: a press on empty space
            # would clear a multi-selection before its menu opens, showing
            # the bare-canvas menu instead of the fleet one. The menu itself
            # travels via contextMenuEvent (items own theirs, the canvas
            # shows selection actions when anything is selected).
            event.accept()
            return
        # Left-press on empty space falls through to the base class, which
        # owns the rubber-band selection (replace by default, Ctrl to add).
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._wire_source is not None:
            self._update_ghost(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        if self._panning:
            delta = event.position() - self._pan_start
            self.horizontalScrollBar().setValue(
                self._pan_h_start - round(delta.x())
            )
            self.verticalScrollBar().setValue(self._pan_v_start - round(delta.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._wire_source is not None:
            self._finish_wire(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        if self._panning and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            self._panning = False
            if self._space_held:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def event(self, event) -> bool:
        if (
            event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Tab
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and self._label_editor is None
            and self._note_editor is None
            and not self._focus_is_editing()
        ):
            self.open_quick_insert()
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            if self._group_stack and self._wire_source is None:
                self.exit_group_to(len(self._group_stack) - 1)
                event.accept()
                return
        if (
            event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
            and self._label_editor is None
            and not self._focus_is_editing()
        ):
            self._space_held = True
            if not self._panning:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if not self._panning:
                self.unsetCursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        if self._space_held:
            self._space_held = False
            if not self._panning:
                self.unsetCursor()
        super().focusOutEvent(event)

    # NOTE: deletion lives in window-scoped QShortcuts, not in keyPressEvent,
    # so Delete/Backspace work wherever the focus is (see
    # _install_delete_shortcuts).

    # ------------------------------------------------------------------
    # Drop from the library
    # ------------------------------------------------------------------

    def _node_id_replaces_target(self, node_id: str, target: NodeItem) -> bool:
        from lynceus.nodes.ports import port_metadata

        if node_id == target.node_id():
            return False
        _, cand_out = manager.load_ports(node_id)
        out_types = [port_metadata(p).port_type for p in cand_out]
        return self._outputs_satisfy_target(out_types, target)

    @staticmethod
    def _node_id_fits_wire(node_id: str, conn: Connection) -> bool:
        from lynceus.nodes.ports import can_connect, port_metadata

        cand_in, cand_out = manager.load_ports(node_id)
        in_types = [port_metadata(p).port_type for p in cand_in]
        out_types = [port_metadata(p).port_type for p in cand_out]
        return (
            any(can_connect(conn.source.port_type_id, it) for it in in_types)
            and any(can_connect(ot, conn.target.port_type_id) for ot in out_types)
        )

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(NODE_MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if not event.mimeData().hasFormat(NODE_MIME_TYPE):
            event.ignore()
            return
        node_id = bytes(event.mimeData().data(NODE_MIME_TYPE)).decode("utf-8")
        scene_pos = self.mapToScene(event.position().toPoint())
        target = self._find_replace_target_at(scene_pos)
        if target is not None and self._node_id_replaces_target(node_id, target):
            self._set_drop_highlights(node=target, wire=None)
        else:
            conn = self._find_wire_at(scene_pos)
            if conn is not None and self._node_id_fits_wire(node_id, conn):
                self._set_drop_highlights(node=None, wire=conn.path_item)
            else:
                self._set_drop_highlights(None, None)
        event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_highlights(None, None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drop_highlights(None, None)
        node_id = bytes(event.mimeData().data(NODE_MIME_TYPE)).decode("utf-8")
        scene_pos = self.mapToScene(event.position().toPoint())
        target = self._find_replace_target_at(scene_pos)
        if target is not None and self._node_id_replaces_target(node_id, target):
            if self._confirm_replace_node(target, t(self._node_name(node_id))):
                self.replace_node(target, node_id)
        else:
            conn = self._find_wire_at(scene_pos)
            if conn is not None and self._node_id_fits_wire(node_id, conn):
                self.insert_node_on_wire(conn, node_id, scene_pos)
            else:
                self.add_node(node_id, scene_pos)
        self.viewport().update()
        event.acceptProposedAction()

    # ------------------------------------------------------------------
    # Node metadata
    # ------------------------------------------------------------------

    def _node_name(self, node_id: str) -> str:
        info = manager.node_info(node_id)
        if info is not None:
            return info.name
        try:
            return getattr(importlib.import_module(node_id), "NODE_NAME", node_id)
        except ImportError:
            return node_id

    def _node_category(self, node_id: str) -> str:
        info = manager.node_info(node_id)
        if info is not None:
            return info.category
        try:
            return getattr(importlib.import_module(node_id), "NODE_CATEGORY", "")
        except ImportError:
            return ""

    def _node_inputs(self, node_id: str) -> tuple:
        return manager.load_ports(node_id)[0]

    def latest_output_file(self, iid: str) -> str | None:
        """Latest output file path emitted by node *iid* in this canvas session."""
        return self._latest_node_outputs.get(str(iid))

    def _node_outputs(self, node_id: str) -> tuple:
        return manager.load_ports(node_id)[1]
