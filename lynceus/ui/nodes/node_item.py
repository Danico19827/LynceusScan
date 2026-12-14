# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
import uuid
import weakref
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QPainter,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QApplication, QGraphicsItem, QGraphicsObject

from lynceus.nodes.ports import (
    PortDef,
    PortType,
    accepted_input_specs,
    get_display_name,
    get_port_color,
    port_metadata,
    resolve_generic_ports,
)
from lynceus.plugins.locale import t
from lynceus.ui.nodes.ports import Port

MAX_DYNAMIC_PORTS = 8

NODE_WIDTH = 240  # Minimum frame width.
PORT_PROTRUSION = 6  # Port marker protrusion from the node edge.
PORT_DOT_SIZE = 12
PORT_HIT_RADIUS = 9
PORT_LABEL_SPACING = 6
HEADER_HEIGHT = 30
ROW_HEIGHT = 18
ROW_SPACING = 4
CONTENT_PADDING = 4
CORNER_RADIUS = 8

FILL = QColor("#1c2333")
BORDER = QColor("#2f3a4f")
BORDER_SELECTED = QColor("#7d9fd4")
TITLE_COLOR = QColor("#e6e9f0")
CATEGORY_COLOR = QColor("#8a93a6")
LABEL_COLOR = QColor("#aeb7c6")
DOT_FILL = QColor("#8a93a6")
DOT_BORDER = QColor("#2f3a4f")
CLOSE_COLOR = QColor("#8a93a6")
CLOSE_HOVER = QColor("#e08a8a")
BUTTON_FILL = QColor("#2f3a4f")
BUTTON_FILL_HOVER = QColor("#3a465c")
BUTTON_TEXT = QColor("#e6e9f0")

# Processing states.
STATUS_IDLE = "idle"
STATUS_PROCESSING = "processing"
STATUS_DONE = "done"
STATUS_CACHED = "cached"
STATUS_ERROR = "error"

STATUS_BORDER = {
    STATUS_IDLE: BORDER,
    STATUS_DONE: QColor("#6fbf73"),
    STATUS_CACHED: QColor("#4da6a6"),
    STATUS_ERROR: QColor("#d97a7a"),
}
PULSE_BORDER = QColor("#7d9fd4")
PULSE_DIM_BORDER = QColor("#4d6a9e")
PULSE_INTERVAL_MS = 250
UNAVAILABLE_OPACITY = 0.45
MUTED_OPACITY = 0.55
CACHE_BADGE_BG = QColor("#1b4d4f")
CACHE_BADGE_FG = QColor("#8fe0e0")
MUTED_BADGE_BG = QColor("#5c4418")
MUTED_BADGE_FG = QColor("#f0c46c")
ONLINE_BADGE_BG = QColor("#16394d")
ONLINE_BADGE_FG = QColor("#67c8f7")


def _category_badge(category: str) -> str:
    """Short localized leaf badge for N-level categories (e.g. Geospatial/LiDAR -> LIDAR)."""
    leaf = (category or "").split("/")[-1].strip()
    return t(leaf).upper() if leaf else ""


def _port_label_font() -> QFont:
    from lynceus.ui.fonts import scaled_point_size

    font = QFont()
    font.setPointSize(scaled_point_size(8))
    return font


PORT_CYCLE_INTERVAL_MS = 2000


class _PortCycleTicker:
    """Shared 2 s ticker advancing unwired polymorphic socket colors cleanly."""

    def __init__(self) -> None:
        self.step = 0
        self._items: weakref.WeakSet = weakref.WeakSet()
        self._timer: QTimer | None = None

    def register(self, item: "NodeItem") -> None:
        self._items.add(item)
        self._sync_timer()

    def unregister(self, item: "NodeItem") -> None:
        self._items.discard(item)
        self._sync_timer()

    def _has_cycling_item(self) -> bool:
        for it in list(self._items):
            try:
                if it.has_cycling_ports():
                    return True
            except RuntimeError:
                self._items.discard(it)
        return False

    def _sync_timer(self) -> None:
        if self._has_cycling_item():
            if self._timer is None:
                app = QApplication.instance()
                self._timer = QTimer(app)
                self._timer.setInterval(PORT_CYCLE_INTERVAL_MS)
                self._timer.timeout.connect(self._tick)
            if not self._timer.isActive():
                self._timer.start()
        elif self._timer is not None and self._timer.isActive():
            self._timer.stop()

    def _tick(self) -> None:
        self.step += 1
        any_left = False
        for it in list(self._items):
            try:
                if it.has_cycling_ports():
                    any_left = True
                    it.update()
            except RuntimeError:
                self._items.discard(it)
        if not any_left and self._timer is not None:
            self._timer.stop()


_PORT_CYCLE_TICKER = _PortCycleTicker()


def _is_dark_surface() -> bool:
    """Return True when the current node surface fill is dark."""
    return (
        0.299 * FILL.redF() + 0.587 * FILL.greenF() + 0.114 * FILL.blueF()
    ) < 0.5


def _port_active_border_color() -> QColor:
    """Return a theme-aware high-contrast stroke color for active port sockets."""
    return QColor(TITLE_COLOR)


def _port_label_color(highlighted: bool) -> QColor:
    """Return the themed text color for a port label."""
    return QColor(TITLE_COLOR if highlighted else LABEL_COLOR)


class NodeItem(QGraphicsObject):
    """Vector-painted node item with header, ports, and content.

    The item remains sharp at every zoom. Its dimensions grow with port labels
    and port count; port markers protrude horizontally, never vertically.
    """

    close_requested = Signal()
    selected = Signal(object)
    moved = Signal(object)
    drag_finished = Signal(object)
    port_pressed = Signal(object)
    port_context_requested = Signal(object, object)  # port, screen_pos
    message_requested = Signal(str)
    label_edit_requested = Signal(object)  # the item itself
    preview_requested = Signal(object)  # file-backed item double-clicked on its body
    queue_manage_requested = Signal(object)  # queue-capable item menu
    fleet_action_requested = Signal(object, str)  # item, action string

    def __init__(
        self,
        node_id: str,
        node_name: str,
        category: str,
        inputs: tuple = (),
        outputs: tuple = (),
        parent=None,
    ):
        super().__init__(parent)
        self._node_id = node_id
        # Instance identity is stable in saved projects; module IDs are not
        # unique because multiple copies of a node type may coexist.
        self.iid = uuid.uuid4().hex[:8]
        # Keep the registry's English name as the translation source.
        self._node_name_en = node_name
        from lynceus.plugins.registry import manager

        self._node_name = t(node_name)
        info = manager.node_info(node_id)
        self._requires_network = bool(
            getattr(info, "requires_network", False) if info is not None else False
        )
        # A custom instance label is cosmetic and does not affect execution.
        self._label = ""
        self._category = category
        self._selected = False
        self._dragging = False
        self._drag_offset = QPointF()
        self._defer_select = False  # collapse-to-single on release, not press
        self._press_moved = False
        self._hover_region = None  # None | "close" | Port | "content" | "button"
        self._hovered_port: Port | None = None
        self._drag_active = False
        self._drag_compatible_ports: set[Port] = set()
        self._drag_snap_port: Port | None = None
        self._input_ports: list[Port] = []
        self._output_ports: list[Port] = []
        self._declared_inputs: tuple[PortDef, ...] = ()
        self._declared_outputs: tuple[PortDef, ...] = ()
        self.snap_provider = None  # callable QPointF -> QPointF (set by canvas)
        self.selected_items_provider = None  # callable -> list (set by canvas)
        # Inspector overrides merged over module defaults during DAG compilation.
        self._pipeline_config: dict = {}
        self._frame_width = NODE_WIDTH
        self._height = HEADER_HEIGHT + 20

        self.setAcceptHoverEvents(True)

        self._status = STATUS_IDLE
        self._pulse_on = False
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(PULSE_INTERVAL_MS)
        self._pulse_timer.timeout.connect(self._toggle_pulse)
        self._available = True
        self._muted = False
        self._drop_highlight = False

        self._update_tooltip()

        self._add_ports(inputs, outputs)

    def _add_ports(self, inputs: tuple, outputs: tuple) -> None:
        """Builds the input/output ports from port metadata tuples.

        Shared by __init__ and `rebuild_ports` so a placeholder node that
        gains its module (re-enabled extension) gets identical ports.
        """
        self._declared_inputs = tuple(port_metadata(item) for item in inputs)
        self._declared_outputs = tuple(port_metadata(item) for item in outputs)
        dyn_slot = 0
        for d in self._declared_inputs:
            auto_typed = d.name is None
            slot_num = None
            if d.dynamic:
                dyn_slot += 1
                slot_num = dyn_slot
            label_en = d.name if d.name is not None else get_display_name(d.port_type)
            self.add_input(
                t(label_en),
                d.port_type,
                name_en=label_en,
                required=d.required,
                group=d.group,
                accepts=d.accepts,
                type_var=d.type_var,
                dynamic=d.dynamic,
                auto_typed=auto_typed,
                dynamic_slot=slot_num,
            )

        for d in self._declared_outputs:
            auto_typed = d.name is None
            label_en = d.name if d.name is not None else get_display_name(d.port_type)
            self.add_output(
                t(label_en),
                d.port_type,
                name_en=label_en,
                required=d.required,
                group=d.group,
                accepts=d.accepts,
                type_var=d.type_var,
                auto_typed=auto_typed,
            )

        self._recompute()
        _PORT_CYCLE_TICKER.register(self)

    def has_cycling_ports(self) -> bool:
        """True if this node currently holds an unwired multi-format port."""
        return any(p.cycle_colors() for p in self._input_ports + self._output_ports)

    def rebuild_ports(self, inputs: tuple, outputs: tuple) -> None:
        """Rebuilds ports on a node that was unavailable (no module).

        Used when a disabled/missing extension is re-enabled: the node keeps
        its identity, position and config but gains its connectable ports.
        A placeholder has no ports and, therefore, no connections to lose.
        """
        self._input_ports = []
        self._output_ports = []
        self._add_ports(inputs, outputs)
        self._update_tooltip()
        self.update()

    def set_wire_drag_state(
        self,
        active: bool,
        compatible: set[Port] | None = None,
        snapped: Port | None = None,
    ) -> None:
        """Highlight compatible sockets and dim incompatible ones during a wire drag."""
        compat = set(compatible) if compatible else set()
        if (
            self._drag_active == bool(active)
            and self._drag_compatible_ports == compat
            and self._drag_snap_port is snapped
        ):
            return
        self._drag_active = bool(active)
        self._drag_compatible_ports = compat
        self._drag_snap_port = snapped
        self.update()

    def _dynamic_template(self) -> PortDef | None:
        for d in reversed(self._declared_inputs):
            if d.dynamic:
                return d
        return None

    def ensure_dynamic_input_index(self, index: int) -> None:
        """Grow dynamic input slots to cover ``index`` when restoring saved edges."""
        tpl = self._dynamic_template()
        if tpl is None or index < len(self._input_ports):
            return
        limit = index + 1
        changed = False
        while len(self._input_ports) < limit:
            slot_num = len(self._input_ports) + 1
            active_id = self._input_ports[0].port_type_id if self._input_ports else tpl.port_type
            specialized = bool(self._input_ports and self._input_ports[0].specialized)
            base_label = get_display_name(active_id if specialized else tpl.port_type)
            name_en = f"{base_label} {slot_num}"
            port = Port(
                self,
                "input",
                f"{t(base_label)} {slot_num}",
                tpl.port_type,
                1,
                name_en=name_en,
                required=False,
                group=tpl.group,
                accepts=tpl.accepts,
                type_var=tpl.type_var,
                dynamic=True,
                auto_typed=False,
                dynamic_slot=slot_num,
            )
            if specialized:
                port.port_type_id = str(active_id)
                port.specialized = True
            self._input_ports.append(port)
            changed = True
        if changed:
            self._recompute()

    def sync_generic_ports(self) -> bool:
        """Bind ``type_var`` ports from wired inputs and adjust dynamic slot count."""
        has_generic = any(
            p.type_var is not None or p.dynamic
            for p in self._input_ports + self._output_ports
        )
        if not has_generic:
            return False

        changed = False
        tpl = self._dynamic_template()
        if tpl is not None and any(p.dynamic for p in self._input_ports):
            dyn_indices = [i for i, p in enumerate(self._input_ports) if p.dynamic]
            if dyn_indices and all(self._input_ports[i].connections for i in dyn_indices):
                slot_num = len(self._input_ports) + 1
                name_en = f"{get_display_name(tpl.port_type)} {slot_num}"
                self._input_ports.append(
                    Port(
                        self,
                        "input",
                        t(name_en),
                        tpl.port_type,
                        1,
                        name_en=name_en,
                        required=False,
                        group=tpl.group,
                        accepts=tpl.accepts,
                        type_var=tpl.type_var,
                        dynamic=True,
                        auto_typed=False,
                        dynamic_slot=slot_num,
                    )
                )
                changed = True
            else:
                last_connected = max(
                    (i for i, p in enumerate(self._input_ports) if p.connections),
                    default=-1,
                )
                desired_len = max(
                    len(self._declared_inputs),
                    last_connected + 2,
                )
                while (
                    len(self._input_ports) > desired_len
                    and self._input_ports[-1].dynamic
                    and not self._input_ports[-1].connections
                ):
                    self._input_ports.pop()
                    changed = True

        conn_types = {
            idx: port.connections[0].source.port_type_id
            for idx, port in enumerate(self._input_ports)
            if port.connections
            and not (
                port.connections[0].source.type_var is not None
                and not port.connections[0].source.specialized
            )
        }
        in_defs = tuple(p.input_def() for p in self._input_ports)
        out_defs = (
            self._declared_outputs
            if len(self._declared_outputs) == len(self._output_ports)
            else tuple(p.input_def() for p in self._output_ports)
        )
        resolved_in, resolved_out, bindings = resolve_generic_ports(
            in_defs, out_defs, conn_types
        )

        for port, new_id in zip(self._input_ports, resolved_in, strict=False):
            is_bound = bool(port.type_var and port.type_var in bindings)
            if port.port_type_id != new_id or port.specialized != is_bound:
                port.port_type_id = new_id
                port.specialized = is_bound
                changed = True
            if port.auto_typed:
                disp_en = get_display_name(new_id)
                if port.name_en != disp_en or port.name != t(disp_en):
                    port.name_en = disp_en
                    port.name = t(disp_en)
                    changed = True
            elif port.dynamic and port.dynamic_slot is not None:
                base_en = get_display_name(new_id)
                want_en = f"{base_en} {port.dynamic_slot}"
                want_loc = f"{t(base_en)} {port.dynamic_slot}"
                if port.name_en != want_en or port.name != want_loc:
                    port.name_en = want_en
                    port.name = want_loc
                    changed = True

        for port, new_id in zip(self._output_ports, resolved_out, strict=False):
            is_bound = bool(port.type_var and port.type_var in bindings)
            if port.port_type_id != new_id or port.specialized != is_bound:
                port.port_type_id = new_id
                port.specialized = is_bound
                changed = True
            if port.auto_typed:
                disp_en = get_display_name(new_id)
                if port.name_en != disp_en or port.name != t(disp_en):
                    port.name_en = disp_en
                    port.name = t(disp_en)
                    changed = True

        if changed:
            self._recompute()
            _PORT_CYCLE_TICKER._sync_timer()
            self.update()
        return changed

    # ---------- Processing state ----------

    def set_status(self, status: str) -> None:
        self._status = status
        if status == STATUS_PROCESSING:
            self._pulse_on = True
            self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse_on = False
        self.update()

    def status(self) -> str:
        return self._status

    # ---------- instance label ----------

    def display_name(self) -> str:
        """Custom label if set; otherwise the type name."""
        return self._label or self._node_name

    def _canvas_header_title(self) -> str:
        """Header title rendered on the canvas card (includes active index for Spectral Index)."""
        if self._label:
            return self._label
        if self._node_id == "lynceus.nodes.raster.ops.vegetation_index":
            idx = str(self._pipeline_config.get("index", "ndvi") or "ndvi").strip().upper()
            if idx:
                return f"{self._node_name} ({idx})"
        return self._node_name

    def set_label(self, label: str) -> None:
        """Set or clear the visible instance label."""
        label = (label or "").strip()
        if label == self._label:
            return
        self._label = label
        self._update_tooltip()
        self.update()

    def retranslate(self) -> None:
        """Reapply translations to registry names and labeled ports."""
        self._node_name = t(self._node_name_en)
        for port in self._input_ports + self._output_ports:
            if port.dynamic and port.dynamic_slot is not None:
                base_en = get_display_name(port.port_type_id)
                port.name = f"{t(base_en)} {port.dynamic_slot}"
            elif port.name_en is not None:
                port.name = t(port.name_en)
        self._update_tooltip()
        self._recompute()
        self.update()

    def label(self) -> str:
        return self._label

    def display_label(self) -> str:
        """Human-readable label for prompts and dialogs."""
        return self._label or self._node_name

    def set_drop_highlight(self, active: bool) -> None:
        """Highlight this node as a compatible drop/replace target."""
        active = bool(active)
        if active != self._drop_highlight:
            self._drop_highlight = active
            self.update()

    def _update_tooltip(self) -> None:
        tip = f"{self._node_name}  ·  #{self.iid}"
        if self._label:
            tip = f"{self._label}\n{tip}"
        if not self._available:
            tip += "\n" + t("Unavailable — extension missing or disabled")
        elif self._muted:
            tip += "\n" + t("Muted — bypassed during execution")
        self.setToolTip(tip)

    def _toggle_pulse(self) -> None:
        self._pulse_on = not self._pulse_on
        self.update()

    def _spine_color(self) -> QColor:
        """Data-type identity: first output port color, else first input."""
        ports = list(self._output_ports) + list(self._input_ports)
        if ports:
            return QColor(get_port_color(ports[0].port_type_id))
        return QColor(BORDER)

    def _border_color(self) -> QColor:
        if self._status == STATUS_PROCESSING:
            return PULSE_BORDER if self._pulse_on else PULSE_DIM_BORDER
        return STATUS_BORDER.get(self._status, BORDER)

    # ---------- API ----------

    def node_id(self) -> str:
        return self._node_id

    def _refresh_opacity(self) -> None:
        if not self._available:
            self.setOpacity(UNAVAILABLE_OPACITY)
        elif self._muted:
            self.setOpacity(MUTED_OPACITY)
        else:
            self.setOpacity(1.0)

    def set_available(self, available: bool) -> None:
        """Flags node availability (its module registered in the registry).

        Unavailable nodes (disabled or missing extension) stay on the canvas
        keeping their configuration, but are dimmed and blocked from runs.
        """
        available = bool(available)
        if available == self._available:
            return
        self._available = available
        self._refresh_opacity()
        self._update_tooltip()
        self.update()

    def is_available(self) -> bool:
        return self._available

    def set_muted(self, muted: bool) -> None:
        """Mute/bypass this node visually and during pipeline compilation."""
        muted = bool(muted)
        if muted == self._muted:
            return
        self._muted = muted
        self._refresh_opacity()
        self._update_tooltip()
        self.update()

    def is_muted(self) -> bool:
        return self._muted

    def is_orphan_draft(self) -> bool:
        """True when an idle node has required inputs but no wires at all."""
        if not self._available or self._status != STATUS_IDLE:
            return False
        if not any(p.required for p in self._input_ports):
            return False
        return not any(p.connections for p in self._input_ports + self._output_ports)

    def node_name(self) -> str:
        return self._node_name

    def node_name_en(self) -> str:
        return self._node_name_en

    def inputs(self) -> list[Port]:
        return list(self._input_ports)

    def outputs(self) -> list[Port]:
        return list(self._output_ports)

    def add_input(
        self,
        name: str,
        port_type,
        name_en: str | None = None,
        required: bool = True,
        group: str | None = None,
        accepts: tuple | None = None,
        type_var: str | None = None,
        dynamic: bool = False,
        auto_typed: bool = False,
        dynamic_slot: int | None = None,
    ) -> Port:
        return self._add_port(
            "input",
            name,
            port_type,
            name_en,
            required=required,
            group=group,
            accepts=accepts,
            type_var=type_var,
            dynamic=dynamic,
            auto_typed=auto_typed,
            dynamic_slot=dynamic_slot,
        )

    def add_output(
        self,
        name: str,
        port_type,
        name_en: str | None = None,
        required: bool = True,
        group: str | None = None,
        accepts: tuple | None = None,
        type_var: str | None = None,
        auto_typed: bool = False,
    ) -> Port:
        return self._add_port(
            "output",
            name,
            port_type,
            name_en,
            required=required,
            group=group,
            accepts=accepts,
            type_var=type_var,
            auto_typed=auto_typed,
        )

    def _add_port(
        self,
        kind: str,
        name: str,
        port_type,
        name_en: str | None = None,
        required: bool = True,
        group: str | None = None,
        accepts: tuple | None = None,
        type_var: str | None = None,
        dynamic: bool = False,
        auto_typed: bool = False,
        dynamic_slot: int | None = None,
    ) -> Port:
        max_connections = None if kind == "output" else 1
        port = Port(
            self,
            kind,
            name,
            port_type,
            max_connections,
            name_en,
            required=required,
            group=group,
            accepts=accepts,
            type_var=type_var,
            dynamic=dynamic,
            auto_typed=auto_typed,
            dynamic_slot=dynamic_slot,
        )
        (self._input_ports if kind == "input" else self._output_ports).append(port)
        self._recompute()
        return port

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        # Native Qt selection stays in lockstep: deletion and hit paths read
        # isSelected(), painting reads _selected; itemChange() mirrors back
        # selections made natively (rubber-band later, accessibility tools).
        if self.isSelected() != selected:
            self.setSelected(selected)
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedChange:
            self._selected = bool(value)
            self.update()
        return super().itemChange(change, value)

    # ---------- pipeline configuration (Inspector) ----------

    def set_pipeline_config(self, config: dict) -> None:
        """Replaces the per-instance configuration (config_schema keys)."""
        self._pipeline_config = dict(config)
        if self._node_id == "lynceus.nodes.raster.ops.vegetation_index":
            self._recompute()

    def pipeline_config(self) -> dict:
        return dict(self._pipeline_config)

    def mark_stale(self) -> None:
        """After editing the configuration, a green (done) node goes idle."""
        if self._status in (STATUS_DONE, STATUS_CACHED):
            self.set_status(STATUS_IDLE)

    def capture_config(self) -> dict:
        """Configurable node state to persist into a project."""
        out: dict = {}
        if self._pipeline_config:
            out["pipeline"] = dict(self._pipeline_config)
        if self._muted:
            out["muted"] = True
        return out

    def apply_config(self, config: dict) -> None:
        """Restores the state from a project (overridden per node)."""
        cfg = config.get("pipeline")
        if isinstance(cfg, dict):
            self._pipeline_config = {
                k: v for k, v in cfg.items() if isinstance(k, str)
            }
            if self._node_id == "lynceus.nodes.raster.ops.vegetation_index":
                self._recompute()
        self.set_muted(bool(config.get("muted", False)))

    def content_height(self) -> float:
        return 0.0

    # ---------- responsive layout ----------

    @staticmethod
    def _header_height() -> float:
        from lynceus.ui.fonts import scaled_px

        return float(scaled_px(HEADER_HEIGHT))

    @staticmethod
    def _row_height() -> float:
        from lynceus.ui.fonts import scaled_px

        return float(scaled_px(ROW_HEIGHT))

    @staticmethod
    def _row_spacing() -> float:
        from lynceus.ui.fonts import scaled_px

        return float(scaled_px(ROW_SPACING))

    @staticmethod
    def _content_padding() -> float:
        from lynceus.ui.fonts import scaled_px

        return float(scaled_px(CONTENT_PADDING))

    def _side_width(self, ports: list[Port]) -> float:
        if not ports:
            return 0.0
        fm = QFontMetrics(_port_label_font())
        widest = max(fm.horizontalAdvance(port.name) for port in ports)
        return PORT_DOT_SIZE + PORT_LABEL_SPACING + widest

    def _ports_height(self) -> float:
        rows = max(len(self._input_ports), len(self._output_ports))
        if not rows:
            return 0.0
        return rows * (self._row_height() + self._row_spacing()) + self._content_padding()

    def refresh_layout(self) -> None:
        """Recompute metrics-driven geometry (font scale changes)."""
        self._recompute()

    def _header_width(self) -> float:
        from lynceus.ui.fonts import scaled_px

        cat_fm = QFontMetrics(self._font(7.5, bold=True))
        title_fm = QFontMetrics(self._font(10, bold=True))
        cat_w = cat_fm.horizontalAdvance(_category_badge(self._category))
        title_w = title_fm.horizontalAdvance(self._canvas_header_title())
        close_area = scaled_px(26)
        # Left pad (10) + category + gap (10) + title + gap (12) + close button area
        return min(float(scaled_px(380)), 10 + cat_w + 10 + title_w + 12 + close_area)

    def _recompute(self) -> None:
        from lynceus.ui.fonts import scaled_px

        left = 10 + self._side_width(self._input_ports)
        right = 10 + self._side_width(self._output_ports)
        self._frame_width = max(
            float(scaled_px(NODE_WIDTH)),
            left + right + 24,
            self._header_width(),
            int(self.content_height()) + 20,
        )
        self._width = self._frame_width + 2 * PORT_PROTRUSION

        ports_height = self._ports_height()
        content_height = self.content_height()
        body = ports_height + (scaled_px(8) + content_height if content_height else 0)
        self._height = self._header_height() + body + scaled_px(16)

        self.prepareGeometryChange()
        self.update()

    def boundingRect(self) -> QRectF:
        # Include the outer selection ring (frame ±3.5 + half pen 1.1) and AA margin
        # so dragging selected post-run nodes never leaves ghost trails.
        return QRectF(0, 0, self._width, self._height).adjusted(-6.0, -6.0, 6.0, 6.0)

    def _port_y(self, index: int) -> float:
        rh = self._row_height()
        rs = self._row_spacing()
        return (
            self._header_height()
            + self._content_padding()
            + index * (rh + rs)
            + rh / 2
        )

    def port_center(self, port: Port) -> QPointF:
        """Port dot center in item coordinates."""
        if port.kind == "input":
            x = PORT_PROTRUSION
        else:
            x = self._frame_width + PORT_PROTRUSION
        ports = self._input_ports if port.kind == "input" else self._output_ports
        return QPointF(x, self._port_y(ports.index(port)))

    def _content_rect(self) -> QRectF:
        from lynceus.ui.fonts import scaled_px

        return QRectF(
            PORT_PROTRUSION + 10,
            self._header_height() + self._content_padding() + self._ports_height() + scaled_px(8),
            self._frame_width - 20,
            self.content_height(),
        )

    # ---------- painting ----------

    def _header_badges(self) -> list[tuple[str, QColor, QColor]]:
        """Compact right-aligned header badges (ONLINE / MUTED / CACHE)."""
        badges: list[tuple[str, QColor, QColor]] = []
        if self._muted:
            badges.append((t("MUTED"), MUTED_BADGE_BG, MUTED_BADGE_FG))
        elif self._status == STATUS_CACHED:
            badges.append((t("CACHE"), CACHE_BADGE_BG, CACHE_BADGE_FG))
        if self._requires_network:
            badges.append((t("ONLINE"), ONLINE_BADGE_BG, ONLINE_BADGE_FG))
        return badges

    def _close_rect(self, frame_right: float) -> QRectF:
        from lynceus.ui.fonts import scaled_px

        size = float(scaled_px(16))
        y = max(2.0, (self._header_height() - size) / 2.0)
        return QRectF(frame_right - size - 10.0, y, size, size)

    def paint(self, painter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        hdr_h = self._header_height()
        frame = QRectF(PORT_PROTRUSION, 1, self._frame_width, self._height - 2)
        border = self._border_color() if self._status != STATUS_IDLE else (
            BORDER_SELECTED if self._selected else BORDER
        )
        pen_style = (
            Qt.PenStyle.DashLine
            if self.is_orphan_draft() and not self._selected
            else Qt.PenStyle.SolidLine
        )
        painter.setBrush(FILL)
        painter.setPen(QPen(border, 1.3 if pen_style == Qt.PenStyle.DashLine else 1.2, pen_style))
        painter.drawRoundedRect(frame, CORNER_RADIUS, CORNER_RADIUS)
        # Header band: lift dark surfaces, gently shade light surfaces so
        # light themes keep a visible header band instead of clipping to white.
        if FILL.lightnessF() > 0.5:
            band = QColor(FILL).darker(
                114 if self._hover_region is not None else 107
            )
        else:
            band = QColor(FILL).lighter(
                125 if self._hover_region is not None else 115
            )
        painter.setBrush(band)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(
            QRectF(frame.x() + 2, frame.y() + 2,
                   frame.width() - 4, hdr_h - 2),
            CORNER_RADIUS - 2, CORNER_RADIUS - 2,
        )
        if self._selected and self._status != STATUS_IDLE:
            # A successfully run node keeps its status border; the outer
            # ring carries the selection so multi-selections stay readable
            # on done/cached/error/processing nodes.
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(BORDER_SELECTED, 2.2))
            painter.drawRoundedRect(
                frame.adjusted(-3.5, -3.5, 3.5, 3.5),
                CORNER_RADIUS + 3.5,
                CORNER_RADIUS + 3.5,
            )

        if self._drop_highlight:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#38bdf8"), 2.5, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(
                frame.adjusted(-4.0, -4.0, 4.0, 4.0),
                CORNER_RADIUS + 4.0,
                CORNER_RADIUS + 4.0,
            )

        self._paint_header(painter, frame)
        accent = self.header_accent()
        if accent is not None:
            painter.setPen(QPen(accent, 2))
            painter.drawLine(
                QPointF(frame.x() + 2, frame.y() + hdr_h),
                QPointF(frame.right() - 2, frame.y() + hdr_h),
            )
        self._paint_close(painter, frame)
        for port in self._input_ports:
            self._paint_port(painter, port)
        for port in self._output_ports:
            self._paint_port(painter, port)

        self.paint_content(painter, self._content_rect())

    def header_accent(self) -> QColor | None:
        """Hairline under the header in the dominant port color."""
        return self._spine_color()

    def _paint_header(self, painter: QPainter, frame: QRectF) -> None:
        from lynceus.ui.fonts import scaled_px

        hdr_h = self._header_height()
        category_font = self._font(7.5, bold=True)
        cat_fm = QFontMetrics(category_font)
        painter.setFont(category_font)
        painter.setPen(CATEGORY_COLOR)
        category_text = _category_badge(self._category)
        cat_baseline = 1.0 + (hdr_h + cat_fm.ascent() - cat_fm.descent()) / 2.0
        painter.drawText(QPointF(frame.x() + 10, cat_baseline), category_text)

        # Paint right-aligned status/mute badges before computing title width.
        right_limit = self._close_rect(frame.right()).left() - 6.0
        badges = self._header_badges()
        if badges:
            badge_font = self._font(7.0, bold=True)
            badge_fm = QFontMetrics(badge_font)
            pad_x = float(scaled_px(5))
            pill_h = min(hdr_h - 6.0, float(badge_fm.height() + scaled_px(4)))
            pill_y = 1.0 + (hdr_h - pill_h) / 2.0
            for label, bg_col, fg_col in reversed(badges):
                text_w = badge_fm.horizontalAdvance(label)
                pill_w = text_w + 2.0 * pad_x
                pill_x = right_limit - pill_w
                if pill_x <= frame.x() + 50:
                    break
                pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)
                painter.setBrush(bg_col)
                painter.setPen(QPen(fg_col, 0.9))
                painter.drawRoundedRect(pill_rect, pill_h / 2.0, pill_h / 2.0)
                painter.setFont(badge_font)
                painter.setPen(fg_col)
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)
                right_limit = pill_x - 5.0

        title_font = self._font(10, bold=True)
        title_fm = QFontMetrics(title_font)
        painter.setFont(title_font)
        painter.setPen(TITLE_COLOR)
        x_title = (
            frame.x()
            + 10
            + cat_fm.horizontalAdvance(category_text)
            + 10
        )
        max_title_w = max(20, int(right_limit - x_title))
        title_text = title_fm.elidedText(
            self._canvas_header_title(), Qt.TextElideMode.ElideRight, max_title_w
        )
        title_baseline = 1.0 + (hdr_h + title_fm.ascent() - title_fm.descent()) / 2.0
        painter.drawText(QPointF(x_title, title_baseline), title_text)

    def _paint_close(self, painter: QPainter, frame: QRectF) -> None:
        close_rect = self._close_rect(frame.right())
        painter.setFont(self._font(10))
        painter.setPen(CLOSE_HOVER if self._hover_region == "close" else CLOSE_COLOR)
        painter.drawText(close_rect, Qt.AlignmentFlag.AlignCenter, "\u2715")

    @staticmethod
    def _draw_port_shape(
        painter: QPainter,
        center: QPointF,
        radius: float,
        *,
        polymorphic: bool,
    ) -> None:
        if polymorphic:
            h = radius + 1.0
            poly = QPolygonF(
                [
                    QPointF(center.x(), center.y() - h),
                    QPointF(center.x() + h, center.y()),
                    QPointF(center.x(), center.y() + h),
                    QPointF(center.x() - h, center.y()),
                ]
            )
            painter.drawPolygon(poly)
        else:
            painter.drawEllipse(center, radius, radius)

    def _paint_port(self, painter: QPainter, port: Port) -> None:
        center = self.port_center(port)
        hovered = self._hovered_port is port
        base = QColor(port.active_display_color(_PORT_CYCLE_TICKER.step))
        poly = port.is_polymorphic()
        radius = PORT_DOT_SIZE / 2

        dimmed = False
        snapped = False
        drag_compat = False
        if self._drag_active:
            if port is self._drag_snap_port:
                snapped = True
            elif port in self._drag_compatible_ports:
                drag_compat = True
            else:
                dimmed = True

        painter.save()
        if dimmed:
            painter.setOpacity(0.28)

        filled = bool(port.connections) or port.required
        dark = _is_dark_surface()

        if snapped:
            halo = QColor(base)
            halo.setAlpha(155)
            painter.setBrush(halo)
            painter.setPen(Qt.PenStyle.NoPen)
            self._draw_port_shape(painter, center, radius + 5.0, polymorphic=poly)
            fill = base.lighter(120) if dark else base.darker(115)
            border, pen_w = _port_active_border_color(), 1.6
        elif drag_compat:
            halo = QColor(base)
            halo.setAlpha(95)
            painter.setBrush(halo)
            painter.setPen(Qt.PenStyle.NoPen)
            self._draw_port_shape(painter, center, radius + 3.5, polymorphic=poly)
            fill = base if filled else QColor(base.red(), base.green(), base.blue(), 40)
            compat_border = base.lighter(140) if dark else base.darker(135)
            border = _port_active_border_color() if hovered else compat_border
            pen_w = 1.5
        elif hovered:
            halo = QColor(base)
            halo.setAlpha(65)
            painter.setBrush(halo)
            painter.setPen(Qt.PenStyle.NoPen)
            self._draw_port_shape(painter, center, radius + 3.0, polymorphic=poly)
            if filled:
                fill = base.lighter(115) if dark else base.darker(110)
                border = base.darker(120) if dark else base.darker(150)
                pen_w = 1.5
            else:
                fill = QColor(base.red(), base.green(), base.blue(), 45)
                border = base.lighter(120) if dark else base.darker(125)
                pen_w = 1.6
        elif filled:
            fill, border, pen_w = base, base.darker(140), 1.2
        else:
            # Unconnected optional port: hollow shape with edge color.
            fill = QColor(base)
            fill.setAlpha(0)
            border, pen_w = base, 1.4

        painter.setBrush(fill)
        painter.setPen(QPen(border, pen_w))
        self._draw_port_shape(painter, center, radius, polymorphic=poly)

        font = _port_label_font()
        if snapped or drag_compat:
            font.setBold(True)
        fm = QFontMetrics(font)
        painter.setFont(font)
        painter.setPen(_port_label_color(snapped or drag_compat or hovered))
        baseline = center.y() + (fm.ascent() - fm.descent()) / 2
        label = port.name
        if port.kind == "input":
            painter.drawText(
                QPointF(center.x() + radius + PORT_LABEL_SPACING, baseline),
                label,
            )
        else:
            width = fm.horizontalAdvance(label)
            painter.drawText(
                QPointF(
                    center.x() - radius - PORT_LABEL_SPACING - width,
                    baseline,
                ),
                label,
            )
        painter.restore()

    def paint_content(self, painter: QPainter, rect: QRectF) -> None:
        pass

    @staticmethod
    def _font(size: float, bold: bool = False) -> QFont:
        from lynceus.ui.fonts import font_scale

        font = QFont()
        font.setBold(bold)
        font.setPointSizeF(max(1.0, size * font_scale()))
        return font

    @staticmethod
    def paint_button(
        painter: QPainter,
        rect: QRectF,
        text: str,
        hovered: bool,
        font_size: float = 9,
    ) -> None:
        """Draws a reusable painted button for any content."""
        from lynceus.ui.fonts import font_scale

        painter.setBrush(BUTTON_FILL_HOVER if hovered else BUTTON_FILL)
        painter.setPen(QPen(BORDER, 1))
        painter.drawRoundedRect(rect, 4, 4)
        font = QFont()
        font.setPointSizeF(max(1.0, font_size * font_scale()))
        painter.setFont(font)
        painter.setPen(BUTTON_TEXT)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    # ---------- interaction ----------

    def _hit_region(self, pos: QPointF):
        close_rect = self._close_rect(self._frame_width + PORT_PROTRUSION)
        if close_rect.contains(pos):
            return "close"
        if pos.y() <= self._header_height():
            return "title"
        for port in self._input_ports + self._output_ports:
            if (pos - self.port_center(port)).manhattanLength() <= PORT_HIT_RADIUS:
                return port
        if self._content_rect().contains(pos):
            return "content"
        return "body"

    def on_content_click(self, region) -> None:
        pass

    def on_connection_changed(self) -> None:
        """Hook: called when something connects/disconnects to its ports."""
        _PORT_CYCLE_TICKER._sync_timer()
        self.update()

    def on_node_removed(self) -> None:
        """Hook: called when the node is removed from the canvas."""
        _PORT_CYCLE_TICKER.unregister(self)

    def mousePressEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        if region == "close":
            self.close_requested.emit()
            event.accept()
            return
        if isinstance(region, Port):
            if event.button() == Qt.MouseButton.LeftButton:
                self.port_pressed.emit(region)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and (
            event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            # Ctrl+click: let Qt handle native multi-selection, but prevent
            # content actions (Browse, menus). Don't accept here; if we do,
            # Qt's default selection handler won't run.
            super().mousePressEvent(event)
            return
        if region in ("content", "button"):
            self.on_content_click(region)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_offset = event.scenePos() - self.pos()
            self._press_moved = False
            multi = False
            provider = self.selected_items_provider
            if self._selected and callable(provider):
                try:
                    multi = sum(1 for _ in provider()) > 1
                except Exception:
                    multi = False
            # Pressing a member of a multi-selection defers the collapse to
            # release: a press+drag moves the formation, a bare click
            # collapses to this node. Pressing outside any selection
            # collapses immediately, as before.
            self._defer_select = multi
            if not multi:
                self.selected.emit(self)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            new_pos = event.scenePos() - self._drag_offset
            if self.snap_provider is not None:
                new_pos = self.snap_provider(new_pos)
            delta = new_pos - self.pos()
            moved = not delta.isNull()
            self._press_moved = self._press_moved or moved
            self.setPos(new_pos)
            self.moved.emit(self)
            if not delta.isNull() and self._selected:
                # The leader snaps; companions follow by the same delta so
                # the formation holds while multi-dragging a selection.
                provider = self.selected_items_provider
                peers = []
                if callable(provider):
                    try:
                        peers = [p for p in provider() if p is not self]
                    except Exception:
                        peers = []
                for peer in peers:
                    peer.setPos(peer.pos() + delta)
                    peer.moved.emit(peer)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging:
            was_moved = self._press_moved
            self._dragging = False
            if self._defer_select and not was_moved:
                # Bare click on a member: collapse the multi-selection here.
                self._defer_select = False
                self.selected.emit(self)
            elif was_moved:
                self.drag_finished.emit(self)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def preview_file(self) -> str | None:
        """Existing file backing this node, if it is file-backed.

        Loaders and product inputs expose ``file_path``; anything else (or a
        missing/vanished file) yields None so double-click stays a no-op.
        """
        file_path = getattr(self, "file_path", None)
        if not callable(file_path):
            return None
        try:
            path = file_path()
        except Exception:
            return None
        if not path or not Path(path).is_file():
            return None
        return path

    def mouseDoubleClickEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        if region == "title":
            self.label_edit_requested.emit(self)
            event.accept()
            return
        if region == "body" and self.preview_file():
            self.preview_requested.emit(self)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def hoverMoveEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        self._hover_region = region if isinstance(region, (str, Port)) else None
        self._hovered_port = region if isinstance(region, Port) else None
        if isinstance(region, Port):
            import html as _html

            type_label = t(get_display_name(region.port_type_id))
            dot_color = _html.escape(get_port_color(region.port_type_id))
            dot = f"<span style='color:{dot_color};'>&#9679;</span>"
            if region.kind == "output":
                head_txt = (
                    f"{region.name} ({type_label})"
                    if region.name and region.name != type_label
                    else (region.name or type_label)
                )
                tip = f"<div>{dot} {_html.escape(head_txt)}</div>"
            else:
                req_label = t("Required") if region.required else t("Optional")
                head_txt = (
                    f"{region.name} ({type_label})"
                    if region.name and region.name != type_label
                    else (region.name or type_label)
                )
                tip = f"<div>{dot} {_html.escape(head_txt)} — {_html.escape(req_label)}</div>"
                in_def = region.input_def()
                specs = [
                    s
                    for s in accepted_input_specs(in_def)
                    if s.port_id != PortType.DATA.value
                ]
                if len(specs) > 1:
                    shown = specs[:4]
                    chips = ", ".join(
                        f"<span style='color:{_html.escape(s.color)};'>&#9679;</span> "
                        f"{_html.escape(t(s.display_name))}"
                        for s in shown
                    )
                    if len(specs) > 4:
                        chips += ", " + _html.escape(
                            t("+{n} more…").format(n=len(specs) - 4)
                        )
                    accepts_line = _html.escape(t("Accepts: {types}")).replace(
                        "{types}", chips
                    )
                    tip += f"<div style='margin-top:3px;max-width:340px;'>{accepts_line}</div>"
            self.setToolTip(tip)
        else:
            self._update_tooltip()
        self.update()
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hover_region = None
        self._hovered_port = None
        self.update()
        super().hoverLeaveEvent(event)

    def contextMenuEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        if isinstance(region, Port):
            self.port_context_requested.emit(region, event.screenPos())
            event.accept()
            return
        from PySide6.QtWidgets import QMenu

        from lynceus.nodes._subgraph import is_boundary_node_id

        menu = QMenu()
        rename_action = menu.addAction(t("Rename..."))
        rename_action.triggered.connect(
            lambda: self.label_edit_requested.emit(self)
        )
        if getattr(self, "supports_file_queue", False):
            queue_action = menu.addAction(t("Manage queue..."))
            queue_action.triggered.connect(
                lambda: self.queue_manage_requested.emit(self)
            )
        is_boundary = is_boundary_node_id(self.node_id())
        if not is_boundary:
            mute_label = t("Unmute node") if self._muted else t("Mute node")
            mute_act = menu.addAction(mute_label)
            mute_act.triggered.connect(
                lambda: self.fleet_action_requested.emit(self, "toggle_mute")
            )
            if self.outputs():
                replace_act = menu.addAction(t("Replace node..."))
                replace_act.triggered.connect(
                    lambda: self.fleet_action_requested.emit(self, "replace")
                )
        menu.addSeparator()
        if not is_boundary:
            copy_act = menu.addAction(t("Copy"))
            copy_act.setShortcut(QKeySequence.StandardKey.Copy)
            copy_act.triggered.connect(
                lambda: self.fleet_action_requested.emit(self, "copy")
            )
            cut_act = menu.addAction(t("Cut"))
            cut_act.setShortcut(QKeySequence.StandardKey.Cut)
            cut_act.triggered.connect(
                lambda: self.fleet_action_requested.emit(self, "cut")
            )
        duplicate = menu.addAction(t("Duplicate"))
        duplicate.setShortcut(QKeySequence("Ctrl+D"))
        duplicate.triggered.connect(
            lambda: self.fleet_action_requested.emit(self, "duplicate")
        )
        duplicate_rewire = menu.addAction(t("Duplicate and reconnect"))
        duplicate_rewire.triggered.connect(
            lambda: self.fleet_action_requested.emit(self, "duplicate_rewire")
        )
        if not is_boundary:
            group_act = menu.addAction(t("Group selected"))
            group_act.setShortcut(QKeySequence("Ctrl+Shift+G"))
            group_act.triggered.connect(
                lambda: self.fleet_action_requested.emit(self, "group")
            )
        menu.addSeparator()
        delete = menu.addAction(t("Delete"))
        delete.setShortcut(QKeySequence.StandardKey.Delete)
        delete.triggered.connect(
            lambda: self.fleet_action_requested.emit(self, "delete")
        )
        menu.exec(event.screenPos())
        event.accept()
