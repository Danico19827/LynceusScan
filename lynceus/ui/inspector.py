# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Right panel: per-node configuration inspector.

The form is generated from config_schema of the module; values are stored
per instance (iid) and the engine applies them as overrides over the
defaults when compiling the DAG (build_dag).
"""

import html
import math
import weakref

from PySide6.QtCore import QEvent, QPointF, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QPainter, QPainterPath, QTextDocument
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QStyleOptionSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lynceus.nodes._variants import STRATEGY_FIELD, strategy_options
from lynceus.nodes.ports import (
    ANY_PORT_ID,
    PortType,
    accepted_input_specs,
    all_specs,
    get_display_name,
    get_port_color,
)
from lynceus.plugins.locale import t
from lynceus.processing.steps import (
    discover_node_capabilities,
    effective_node_caps,
)
from lynceus.ui.fonts import font_changed
from lynceus.ui.icons import ICON_CHEVRON_DOWN, ICON_CHEVRON_RIGHT, bind_themed_icon
from lynceus.ui.node_library import extract_summary_text
from lynceus.ui.theming import theme_changed
from lynceus.ui.translate import ORIG_ITEM_ROLE

_INT32_MAX = 2**31 - 1
_FLOAT_MAX = 1e9


def _value_differs(value, default) -> bool:
    """Whether a field value differs from its schema default.

    Floats are compared with a small tolerance (the double spin box only
    displays a limited number of decimals, so a raw comparison could flag
    spurious differences).
    """
    if default is None:
        return False
    try:
        if isinstance(value, float) or isinstance(default, float):
            return abs(float(value) - float(default)) > 1e-6
        return value != default
    except (TypeError, ValueError):
        return value != default


def _update_spin_cursor(spin, event) -> None:
    """Set the pointing-hand cursor over the up/down buttons of a spin box.

    The spin buttons are style-drawn sub-controls (not real child widgets),
    so we locate them via QStyle.subControlRect() and react to the hover
    position. Over the editable area the normal I-beam cursor is kept.
    """
    etype = event.type()
    if etype in (
        QEvent.Type.MouseMove,
        QEvent.Type.HoverMove,
        QEvent.Type.Enter,
    ):
        opt = QStyleOptionSpinBox()
        spin.initStyleOption(opt)
        up = spin.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox,
            opt,
            QStyle.SubControl.SC_SpinBoxUp,
            spin,
        )
        down = spin.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox,
            opt,
            QStyle.SubControl.SC_SpinBoxDown,
            spin,
        )
        pos = event.position().toPoint()
        if up.contains(pos) or down.contains(pos):
            spin.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            spin.setCursor(Qt.CursorShape.IBeamCursor)
    elif etype == QEvent.Type.Leave:
        spin.setCursor(Qt.CursorShape.IBeamCursor)


def _paint_spin_arrows(spin, event) -> None:
    """Redraw the up/down arrows of a style-sheet spin box.

    Once a stylesheet defines ::up-button/::down-button (required for correct
    click hit-testing on Windows), Qt stops painting the default arrows, so
    we draw them on top of the transparent sub-control area.
    """
    opt = QStyleOptionSpinBox()
    spin.initStyleOption(opt)
    style = spin.style()
    up = style.subControlRect(
        QStyle.ComplexControl.CC_SpinBox,
        opt,
        QStyle.SubControl.SC_SpinBoxUp,
        spin,
    )
    down = style.subControlRect(
        QStyle.ComplexControl.CC_SpinBox,
        opt,
        QStyle.SubControl.SC_SpinBoxDown,
        spin,
    )
    if up.width() <= 0 or down.width() <= 0:
        return

    painter = QPainter(spin)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = opt.palette.text().color()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        _paint_arrow(painter, up, True)
        _paint_arrow(painter, down, False)
    finally:
        painter.end()


def _paint_arrow(painter: QPainter, rect, pointing_up: bool) -> None:
    """Fill a small triangle centered in `rect` (vertically centered too)."""
    cx = (rect.left() + rect.right()) / 2.0
    half = 3.0
    tip_off = 2.0
    cy = (rect.top() + rect.bottom()) / 2.0
    if pointing_up:
        tip = QPointF(cx, cy - tip_off)
        base_y = cy + tip_off
    else:
        tip = QPointF(cx, cy + tip_off)
        base_y = cy - tip_off
    path = QPainterPath()
    path.moveTo(tip)
    path.lineTo(QPointF(cx - half, base_y))
    path.lineTo(QPointF(cx + half, base_y))
    path.closeSubpath()
    painter.drawPath(path)


class _CursorSpinBox(QSpinBox):
    """QSpinBox that shows a pointing hand when hovering its buttons."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def event(self, event) -> bool:
        _update_spin_cursor(self, event)
        return super().event(event)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spin_arrows(self, event)


class _CursorDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that shows a pointing hand when hovering its buttons."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def event(self, event) -> bool:
        _update_spin_cursor(self, event)
        return super().event(event)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spin_arrows(self, event)


class _NoWheelComboBox(QComboBox):
    """QComboBox that ignores accidental wheel scrolling when unfocused."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class _ClickableFieldLabel(QLabel):
    """Word-wrapped QLabel paired with a QCheckBox so clicking toggles it."""

    def __init__(
        self,
        text: str,
        buddy_checkbox: QCheckBox | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._buddy_checkbox = buddy_checkbox
        if buddy_checkbox is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if (
            self._buddy_checkbox is not None
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self._buddy_checkbox.toggle()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class InspectorPanel(QWidget):
    """Inspector: configuration form for the selected node."""

    config_changed = Signal(str)  # iid of edited instance
    label_changed = Signal(str)  # iid of renamed instance
    strategy_change_requested = Signal(str, str)  # iid, variant key
    bulk_action_requested = Signal(str)  # "delete"

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("inspectorPanel")
        self._item = None
        self._multi = None
        self._building = False
        self._param_rows: dict[str, list[QWidget]] = {}
        self._param_blocks: dict[str, QWidget] = {}
        self._visible_rules: dict[str, dict] = {}
        self._group_headers: list[tuple[QLabel, list[str]]] = []
        self._wrapped_labels: list[tuple[QLabel, int]] = []
        self._adv_form: QVBoxLayout | None = None
        self._last_vp_w: int = 0
        self._current_schema: dict = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 8, 6)
        root.setSpacing(4)

        header_box = QVBoxLayout()
        header_box.setContentsMargins(0, 0, 0, 2)
        header_box.setSpacing(2)
        self._title = QLabel(t("Inspector"))
        self._title.setProperty("origText_en", "Inspector")
        self._title.setObjectName("inspectorTitle")
        header_box.addWidget(self._title)

        self._subtitle = QLabel("")
        self._subtitle.setObjectName("inspectorSubtitle")
        self._subtitle.setWordWrap(True)
        header_box.addWidget(self._subtitle)
        root.addLayout(header_box)

        self._scroll = QScrollArea()
        self._scroll.setObjectName("inspectorScrollArea")
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._form_host = QWidget()
        self._form_host.setObjectName("inspectorFormHost")
        self._form = QVBoxLayout(self._form_host)
        self._form.setContentsMargins(0, 2, 6, 10)
        self._form.setSpacing(0)
        self._scroll.setWidget(self._form_host)
        self._scroll.viewport().installEventFilter(self)
        root.addWidget(self._scroll, 1)

        self._footer = QLabel(t("Changes apply on the next run"))
        self._footer.setProperty(
            "origText_en", "Changes apply on the next run"
        )
        self._footer.setObjectName("panelHint")
        self._footer.setWordWrap(True)
        self._footer.setMinimumSize(0, 0)
        root.addWidget(self._footer)

        panel_ref = weakref.ref(self)

        def _on_theme(_arg: str = "") -> None:
            panel = panel_ref()
            if panel is not None:
                panel._on_theme_changed()

        def _cleanup_theme(_obj=None, cb=_on_theme) -> None:
            for sig in (theme_changed, font_changed):
                try:
                    sig.disconnect(cb)
                except (RuntimeError, TypeError):
                    pass

        theme_changed.connect(_on_theme)
        font_changed.connect(_on_theme)
        self.destroyed.connect(_cleanup_theme)

        self._rebuild()

    # ---------- API ----------

    def set_node(self, item) -> None:
        """Show configuration for the node (None shows placeholder)."""
        if self._multi is not None:
            self._multi = None
        if self._item is item:
            return
        self._item = item
        self._rebuild()

    def set_multi(self, items: list) -> None:
        """Show the multi-selection panel for several selected nodes."""
        items = [i for i in items if i is not None]
        if self._multi == items and self._item is None:
            return
        self._item = None
        self._multi = items
        self._rebuild()

    def _render_multi(self) -> None:
        """Multi-selection panel: count, type list and batch actions."""
        count = len(self._multi)
        self._title.setText(
            t("{n} nodes selected").format(n=count)
        )
        self._title.setProperty("origText_en", "{n} nodes selected")
        grouped: dict[str, list] = {}
        for item in self._multi:
            grouped.setdefault(item.node_id(), []).append(item)
        labels = sorted(
            (
                f"{len(items)}× {items[0].display_name()}"
                for items in grouped.values()
            ),
            key=str.lower,
        )
        self._subtitle.setText(", ".join(labels))
        hint = QLabel(
            t("Batch actions apply to every selected node")
        )
        hint.setObjectName("panelHint")
        hint.setWordWrap(True)
        self._form.addWidget(hint)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 6, 0, 0)
        from PySide6.QtWidgets import QPushButton

        delete = QPushButton(t("Delete"), self)
        delete.clicked.connect(
            lambda: self.bulk_action_requested.emit("delete")
        )
        buttons.addWidget(delete)
        buttons.addStretch(1)
        host = QWidget(self)
        host.setLayout(buttons)
        self._form.addWidget(host)
        self._form.addStretch(1)

    def refresh(self) -> None:
        """Re-read current node state (e.g. after inline rename)."""
        self._rebuild()

    def eventFilter(self, obj, event) -> bool:
        """Reflow form width and wrapped labels whenever the dock resizes."""
        if (
            obj is self._scroll.viewport()
            and event.type() == QEvent.Type.Resize
            and not self._building
        ):
            self._sync_viewport_width()
        return super().eventFilter(obj, event)

    def _on_theme_changed(self) -> None:
        """Re-measure wrapped labels when theme font scales or stylesheets swap."""
        self._sync_viewport_width(force=True)
        self._schedule_viewport_sync()

    def _schedule_viewport_sync(self) -> None:
        """Re-sync wrapped labels after Qt updates scrollbars asynchronously."""
        panel_ref = weakref.ref(self)

        def _deferred() -> None:
            panel = panel_ref()
            if panel is None or panel._building:
                return
            try:
                panel._sync_viewport_width(force=True)
            except RuntimeError:
                pass

        QTimer.singleShot(0, _deferred)

    def _relayout_form(self) -> None:
        """Recompute nested wrapper and form layouts bottom-up synchronously."""
        seen: set[int] = set()
        for lbl, _inset in self._wrapped_labels:
            pw = lbl.parentWidget()
            if pw is None or pw is self._form_host:
                continue
            lay = pw.layout()
            if lay is not None and id(lay) not in seen:
                seen.add(id(lay))
                lay.invalidate()
                lay.activate()
                pw.updateGeometry()
        if self._adv_form is not None:
            self._adv_form.invalidate()
            self._adv_form.activate()
            adv_w = self._adv_form.parentWidget()
            if adv_w is not None:
                adv_w.updateGeometry()
        self._form.invalidate()
        self._form.activate()
        self._form_host.updateGeometry()

    def _sync_viewport_width(self, *, force: bool = False) -> None:
        """Match form width and wrapped-label heights to the current viewport."""
        vp_w = max(100, self._scroll.viewport().width())
        if not force and vp_w == self._last_vp_w:
            return
        self._last_vp_w = vp_w
        fm = self._form.contentsMargins()
        content_w = max(100, vp_w - fm.left() - fm.right())
        self._available_w = content_w
        self._form_host.setMaximumWidth(vp_w)
        for lbl, inset in self._wrapped_labels:
            if lbl.parent() is None:
                continue
            if not lbl.text():
                lbl.setFixedHeight(0)
                lbl.setMaximumWidth(16777215)
            else:
                self._measure_wrapped_label(lbl, max(80, content_w - inset))
        self._relayout_form()

    # ---------- form construction ----------

    def _rebuild(self) -> None:
        self._building = True
        # Capture the available content width from the scroll viewport BEFORE
        # clearing the form. Note QScrollArea.viewport().width() excludes the
        # vertical scrollbar area when shown.
        vp_w = max(100, self._scroll.viewport().width())
        self._last_vp_w = vp_w
        fm = self._form.contentsMargins()
        content_w = max(100, vp_w - fm.left() - fm.right())
        available_w = content_w
        self._available_w = content_w
        # Cap the form host to the visible width: widgetResizable cannot
        # shrink the host below its minimumSizeHint, and if some label
        # forces a large minimum the form overflows horizontally, sliding
        # the field column (and the numeric spin buttons) under the
        # vertical scrollbar.
        self._form_host.setMaximumWidth(vp_w)
        # Invalidate layout cache so QFormLayout recomputes from scratch
        # when the new widgets are added.
        self._form.invalidate()
        self._form_host.updateGeometry()
        self._param_rows = {}
        self._param_blocks = {}
        self._visible_rules = {}
        self._group_headers = []
        self._wrapped_labels = []
        self._adv_form = None
        self._current_schema = {}
        try:
            while self._form.count():
                row = self._form.takeAt(0)
                widget = row.widget()
                if widget is not None:
                    widget.hide()
                    widget.setParent(None)
                    widget.deleteLater()

            if self._item is None and self._multi:
                self._render_multi()
                return

            if self._item is None:
                self._title.setText(t("Inspector"))
                self._title.setProperty("origText_en", "Inspector")
                self._subtitle.setText("")
                placeholder = QLabel(
                    t("Select a node\nto inspect its configuration")
                )
                placeholder.setObjectName("inspectorPlaceholder")
                placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._form.addWidget(placeholder)
                self._form.addStretch(1)
                return

            from lynceus.nodes._subgraph import is_boundary_node_id

            if is_boundary_node_id(self._item.node_id()):
                title_en = self._item.node_name_en()
                self._title.setText(t(title_en))
                self._title.setProperty("origText_en", title_en)
                self._subtitle.setText(t("Group boundary"))
                hint = QLabel(
                    t(
                        "Connect wires to the '+' port (or right-click ports) "
                        "to expose, rename, or remove group ports."
                    )
                )
                hint.setObjectName("inspectorPlaceholder")
                hint.setWordWrap(True)
                self._measure_wrapped_label(hint, available_w)
                self._wrapped_labels.append((hint, 0))
                self._form.addWidget(hint)
                self._form.addStretch(1)
                return

            # Effective capabilities (strategy-aware): variant params
            # extend the base schema, so per-variant settings are visible.
            try:
                caps = effective_node_caps(
                    self._item.node_id(), self._item.pipeline_config()
                )
            except Exception:
                caps = discover_node_capabilities(self._item.node_id())
            schema = caps.get("config_schema") or {}
            # A strategy family without exposed options renders its variants
            # (the family base can't know them: variants are discovered).
            if isinstance(schema, dict) and STRATEGY_FIELD in schema:
                strategy_spec = dict(schema[STRATEGY_FIELD])
                if not strategy_spec.get("options"):
                    opts = strategy_options(self._item.node_id())
                    if opts:
                        strategy_spec["options"] = [
                            ("(none) — no strategy", ""),
                            *[(label, key) for key, label in opts],
                        ]
                schema = dict(schema)
                schema[STRATEGY_FIELD] = strategy_spec
            self._current_schema = dict(schema) if isinstance(schema, dict) else {}
            description = caps.get("description", "")
            module_id = self._item.node_id()
            title_orig = (
                self._item.label()
                if self._item.label()
                else self._item.node_name_en()
            )
            self._title.setText(t(title_orig))
            self._title.setProperty("origText_en", title_orig)
            self._subtitle.setText(
                f"{module_id.rsplit('.', 1)[-1]}  ·  #{self._item.iid}"
            )

            # Instance label (compact single row)
            label_edit = QLineEdit(self._item.label())
            label_edit.setPlaceholderText(self._item.node_name())
            label_edit.setClearButtonEnabled(True)
            label_edit.setToolTip(t("Custom display name (empty = node type)"))
            label_edit.editingFinished.connect(self._on_label_edited)
            label_row = QWidget(self._form_host)
            label_row_l = QHBoxLayout(label_row)
            label_row_l.setContentsMargins(0, 2, 0, 6)
            label_row_l.setSpacing(8)
            label_orig = "Label"
            form_label = QLabel(t(label_orig), label_row)
            form_label.setObjectName("inspectorInlineLabel")
            form_label.setProperty("origText_en", label_orig)
            form_label.ensurePolished()
            form_label.setMinimumHeight(
                QFontMetrics(form_label.font()).height() + 4
            )
            form_label.setSizePolicy(
                QSizePolicy.Policy.Maximum,
                QSizePolicy.Policy.Preferred,
            )
            label_row_l.addWidget(form_label)
            label_row_l.addWidget(label_edit, 1)
            self._form.addWidget(label_row)

            if description:
                summary_text = extract_summary_text(
                    t(description), max_chars=260
                )
                if summary_text:
                    summary_wrap = QWidget(self._form_host)
                    summary_wrap_l = QVBoxLayout(summary_wrap)
                    summary_wrap_l.setContentsMargins(0, 0, 0, 6)
                    summary_wrap_l.setSpacing(0)
                    summary_lbl = QLabel(summary_text, summary_wrap)
                    summary_lbl.setObjectName("inspectorSummary")
                    summary_lbl.setWordWrap(True)
                    summary_lbl.setAlignment(
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
                    )
                    self._measure_wrapped_label(summary_lbl, available_w)
                    self._wrapped_labels.append((summary_lbl, 0))
                    summary_wrap_l.addWidget(summary_lbl)
                    self._form.addWidget(summary_wrap)

            self._add_input_ports_section(available_w)

            if not self._current_schema:
                note_orig = "This node has no configurable options"
                note = QLabel(t(note_orig))
                note.setProperty("origText_en", note_orig)
                note.setObjectName("inspectorPlaceholder")
                note.setWordWrap(True)
                self._measure_wrapped_label(note, available_w)
                self._wrapped_labels.append((note, 0))
                self._form.addWidget(note)
                if description:
                    self._add_description_visible(description, expanded=True)
                self._form.addStretch(1)
                return

            current = self._item.pipeline_config()

            core_groups: dict[str, list[tuple[str, dict]]] = {}
            adv_groups: dict[str, list[tuple[str, dict]]] = {}
            for key, spec in self._current_schema.items():
                if not isinstance(spec, dict):
                    continue
                group = spec.get("group", "")
                if spec.get("advanced", False):
                    adv_groups.setdefault(group, []).append((key, spec))
                else:
                    core_groups.setdefault(group, []).append((key, spec))

            for group_name, items in core_groups.items():
                header = None
                if group_name:
                    header = QLabel(t(group_name).upper(), self._form_host)
                    header.setProperty("origText_en", group_name)
                    header.setObjectName("inspectorGroupHeader")
                    header.setContentsMargins(0, 0, 0, 0)
                    header.setWordWrap(True)
                    header.setMinimumSize(0, 0)
                    self._measure_wrapped_label(header, available_w)
                    self._wrapped_labels.append((header, 0))
                    self._form.addWidget(header)
                for key, spec in items:
                    self._add_schema_row(
                        self._form,
                        self._form_host,
                        key,
                        spec,
                        current,
                        available_w,
                    )
                if header is not None:
                    self._group_headers.append((header, [k for k, _ in items]))

            if adv_groups:
                self._add_advanced_section(adv_groups, current, available_w)

            self._refresh_visibility()

            # Placed below parameters so actionable fields are immediately reachable.
            if description:
                self._add_description_visible(description, expanded=False)

            self._form.addStretch(1)
            self._relayout_form()

            # _measure_wrapped_label accounts for QSS contentsMargins() and
            # RichText/FontMetrics bounds so wrapped rows never clip or bloat.
        finally:
            self._building = False
        self._sync_viewport_width(force=True)
        self._schedule_viewport_sync()

    def _add_input_ports_section(self, available_w: int) -> None:
        """Show each input port and all upstream data formats compatible with it."""
        if self._item is None or not hasattr(self._item, "inputs"):
            return
        live_inputs = list(self._item.inputs() or ())
        if not live_inputs:
            return

        hdr_en = "Input ports"
        header = QLabel(t(hdr_en).upper(), self._form_host)
        header.setObjectName("inspectorGroupHeader")
        header.setProperty("origText_en", hdr_en)
        header.setContentsMargins(0, 0, 0, 0)
        header.setWordWrap(True)
        header.setMinimumSize(0, 0)
        self._measure_wrapped_label(header, available_w)
        self._wrapped_labels.append((header, 0))
        self._form.addWidget(header)

        rows_html: list[str] = []
        for port in live_inputs:
            p_name = t(port.name_en) if getattr(port, "name_en", None) else str(port.name)
            req_txt = t("Required") if port.required else t("Optional")

            specs = list(accepted_input_specs(port.input_def()))
            if not specs:
                specs = [
                    s
                    for s in all_specs()
                    if s.port_id not in (ANY_PORT_ID, PortType.DATA.value)
                ]
            fmt_parts = [
                f'<span style="color:{s.color};">\u25cf</span> {html.escape(t(s.display_name))}'
                for s in specs
            ]
            accepts_txt = (
                " \u00b7 ".join(fmt_parts)
                if fmt_parts
                else html.escape(t(get_display_name(port.port_type_id)))
            )

            conn_html = ""
            if getattr(port, "connections", None):
                conn = port.connections[-1]
                src_type = conn.source.port_type_id
                c_col = get_port_color(src_type)
                c_lbl = html.escape(t(get_display_name(src_type)))
                conn_html = (
                    f' &nbsp;·&nbsp; <span style="color:{c_col}; font-weight:600;">'
                    f'\u25cf {html.escape(t("Connected"))}: {c_lbl}</span>'
                )

            rows_html.append(
                f"<div><b>{html.escape(p_name)}</b> "
                f'<span style="opacity:0.75;">({html.escape(req_txt)})</span>'
                f"{conn_html}<br>"
                f'<span style="opacity:0.88;">{html.escape(t("Accepts"))}: {accepts_txt}</span>'
                f"</div>"
            )

        wrap = QWidget(self._form_host)
        wrap_l = QVBoxLayout(wrap)
        wrap_l.setContentsMargins(0, 0, 0, 6)
        wrap_l.setSpacing(0)
        lbl = QLabel("".join(rows_html), wrap)
        lbl.setObjectName("inspectorPortsSummary")
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setWordWrap(True)
        lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._measure_wrapped_label(lbl, available_w)
        self._wrapped_labels.append((lbl, 0))
        wrap_l.addWidget(lbl)
        self._form.addWidget(wrap)

    def _measure_wrapped_label(
        self, label: QLabel, available_w: int | None = None
    ) -> None:
        """Size a word-wrapped QLabel cleanly with zero excess vertical space."""
        label.ensurePolished()
        cm = label.contentsMargins()
        pad_x = cm.left() + cm.right()
        pad_y = cm.top() + cm.bottom()
        outer_w = max(
            80,
            available_w
            if available_w is not None
            else getattr(self, "_available_w", 320),
        )
        label.setMaximumWidth(outer_w)
        inner_w = max(50, outer_w - pad_x - 2)
        label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        text = label.text() or ""
        if not text:
            label.setFixedHeight(0)
            return
        doc = QTextDocument()
        doc.setDefaultFont(label.font())
        if label.textFormat() == Qt.TextFormat.RichText:
            doc.setDocumentMargin(4)
            doc.setHtml(text)
            doc.setTextWidth(inner_w)
            h = math.ceil(doc.size().height()) + pad_y + 4
        else:
            doc.setDocumentMargin(0)
            doc.setPlainText(text)
            doc.setTextWidth(inner_w)
            doc_h = math.ceil(doc.size().height())
            fm_h = QFontMetrics(label.font()).boundingRect(
                QRect(0, 0, inner_w, 100_000),
                Qt.TextFlag.TextWordWrap,
                text,
            ).height()
            h = max(doc_h, fm_h) + pad_y + 2
        label.setFixedHeight(h)

    def _add_schema_row(
        self,
        form: QVBoxLayout,
        host: QWidget,
        key: str,
        spec: dict,
        current: dict,
        available_w: int,
        *,
        base_inset: int = 0,
    ) -> None:
        """Append one compact stacked parameter block with optional hint and impact."""
        value = current.get(key, spec.get("default"))
        row_widgets: list[QWidget] = []

        block = QWidget(host)
        block.setObjectName("inspectorParamBlock")
        blk_layout = QVBoxLayout(block)
        blk_layout.setContentsMargins(0, 2, 0, 8)
        blk_layout.setSpacing(3)

        field_orig = str(spec.get("label") or str(key).replace("_", " "))
        description_text = spec.get("description", "")
        impact_text = spec.get("impact", "")
        tooltip_parts = []
        if description_text:
            tooltip_parts.append(t(description_text))
        if impact_text:
            tooltip_parts.append(t(impact_text))
        tooltip = "\n\n".join(tooltip_parts) if tooltip_parts else ""

        widget = self._make_field(key, spec, value)
        if tooltip:
            widget.setToolTip(tooltip)

        is_bool = isinstance(widget, QCheckBox)
        if is_bool:
            field_label = _ClickableFieldLabel(t(field_orig), widget, block)
        else:
            field_label = QLabel(t(field_orig), block)
        field_label.setObjectName("inspectorFieldLabel")
        field_label.setProperty("origText_en", field_orig)
        field_label.setWordWrap(True)
        field_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        field_label.setMinimumSize(0, 0)
        if tooltip:
            field_label.setToolTip(tooltip)

        if is_bool:
            lbl_inset = base_inset + 24
            self._measure_wrapped_label(
                field_label, max(80, available_w - lbl_inset)
            )
            self._wrapped_labels.append((field_label, lbl_inset))
            row_l = QHBoxLayout()
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(8)
            row_l.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
            row_l.addWidget(field_label, 1)
            blk_layout.addLayout(row_l)
        else:
            self._measure_wrapped_label(
                field_label, max(80, available_w - base_inset)
            )
            self._wrapped_labels.append((field_label, base_inset))
            blk_layout.addWidget(field_label)
            blk_layout.addWidget(widget)

        row_widgets.extend((field_label, widget))

        option_hints = spec.get("option_hints")
        if isinstance(widget, QComboBox) and isinstance(option_hints, dict) and option_hints:
            hints_map = {str(k): str(v) for k, v in option_hints.items()}
            hint_label = QLabel("", block)
            hint_label.setObjectName("inspectorOptionHint")
            hint_label.setWordWrap(True)
            hint_label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            )
            hint_label.setMinimumSize(0, 0)

            def _sync_hint(
                _idx: int = -1,
                cb=widget,
                lbl=hint_label,
                hmap=hints_map,
                k=key,
                inset=base_inset,
            ) -> None:
                if lbl.parent() is None:
                    return
                w = max(80, getattr(self, "_available_w", available_w) - inset)
                data_val = cb.currentData()
                lookup = "" if data_val is None else str(data_val)
                hint_en = hmap.get(lookup, "")
                lbl.setProperty("_hasHint", bool(hint_en))
                lbl.setProperty("origText_en", hint_en)
                if hint_en:
                    lbl.setText(t(hint_en))
                    self._measure_wrapped_label(lbl, w)
                else:
                    lbl.setText("")
                    lbl.setFixedHeight(0)
                    lbl.setMaximumWidth(16777215)
                lbl.setVisible(bool(hint_en) and self._is_param_visible(k))
                if not self._building:
                    self._relayout_form()

            _sync_hint()
            widget.currentIndexChanged.connect(_sync_hint)
            self._wrapped_labels.append((hint_label, base_inset))
            blk_layout.addWidget(hint_label)
            row_widgets.append(hint_label)

        sub_help = impact_text or description_text
        if sub_help:
            impact_label = QLabel(t(sub_help), block)
            impact_label.setProperty("origText_en", sub_help)
            impact_label.setObjectName("inspectorImpact")
            impact_label.setWordWrap(True)
            impact_label.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            )
            if is_bool:
                impact_label.setContentsMargins(23, 0, 0, 0)
            self._measure_wrapped_label(
                impact_label, max(80, available_w - base_inset)
            )
            self._wrapped_labels.append((impact_label, base_inset))
            blk_layout.addWidget(impact_label)
            row_widgets.append(impact_label)

        form.addWidget(block)
        self._param_rows[key] = row_widgets
        self._param_blocks[key] = block
        visible_when = spec.get("visible_when")
        if isinstance(visible_when, dict) and visible_when:
            self._visible_rules[key] = dict(visible_when)

    def _add_advanced_section(
        self,
        adv_groups: dict[str, list[tuple[str, dict]]],
        current: dict,
        available_w: int,
    ) -> None:
        """Add a collapsible Advanced options block preserving full control."""
        any_modified = any(
            _value_differs(
                current.get(key, spec.get("default")), spec.get("default")
            )
            for items in adv_groups.values()
            for key, spec in items
        )
        toggle_wrap = QWidget(self._form_host)
        toggle_wrap_l = QVBoxLayout(toggle_wrap)
        toggle_wrap_l.setContentsMargins(0, 6, 0, 4)
        toggle_wrap_l.setSpacing(0)

        toggle = QToolButton(toggle_wrap)
        toggle.setObjectName("inspectorAdvancedToggle")
        toggle.setCheckable(True)
        toggle.setChecked(any_modified)
        toggle.setAutoRaise(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        toggle.setText(t("Advanced options"))
        toggle.setProperty("origText_en", "Advanced options")
        toggle.setIconSize(QSize(12, 12))
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        toggle_wrap_l.addWidget(toggle)

        content = QWidget(self._form_host)
        content.setObjectName("inspectorAdvancedContent")
        adv_form = QVBoxLayout(content)
        self._adv_form = adv_form
        adv_inset = 10
        adv_form.setContentsMargins(adv_inset, 4, 0, 4)
        adv_form.setSpacing(0)

        for group_name, items in adv_groups.items():
            header = None
            if group_name and group_name.strip().lower() != "advanced":
                header = QLabel(t(group_name).upper(), content)
                header.setProperty("origText_en", group_name)
                header.setObjectName("inspectorGroupHeader")
                header.setContentsMargins(0, 0, 0, 0)
                header.setWordWrap(True)
                header.setMinimumSize(0, 0)
                self._measure_wrapped_label(header, max(80, available_w - adv_inset))
                self._wrapped_labels.append((header, adv_inset))
                adv_form.addWidget(header)
            for key, spec in items:
                self._add_schema_row(
                    adv_form,
                    content,
                    key,
                    spec,
                    current,
                    available_w,
                    base_inset=adv_inset,
                )
            if header is not None:
                self._group_headers.append((header, [k for k, _ in items]))

        refresh_icon = bind_themed_icon(
            toggle,
            lambda: (
                ICON_CHEVRON_DOWN if toggle.isChecked() else ICON_CHEVRON_RIGHT
            ),
            "muted",
            12,
        )

        def _sync(is_open: bool) -> None:
            refresh_icon()
            content.setVisible(is_open)
            if is_open:
                self._sync_viewport_width(force=True)
                self._schedule_viewport_sync()
            else:
                self._relayout_form()

        self._form.addWidget(toggle_wrap)
        self._form.addWidget(content)
        toggle.toggled.connect(_sync)
        _sync(any_modified)

    def _effective_config(self) -> dict:
        """Current instance config overlaid onto schema defaults."""
        merged = {
            k: spec.get("default")
            for k, spec in self._current_schema.items()
            if isinstance(spec, dict)
        }
        if self._item is not None:
            merged.update(self._item.pipeline_config())
        return merged

    def _is_param_visible(self, key: str) -> bool:
        """Evaluate ``visible_when`` predicate for parameter ``key``."""
        rule = self._visible_rules.get(key)
        if not rule:
            return True
        cfg = self._effective_config()
        for dep_key, expected in rule.items():
            actual = cfg.get(dep_key)
            if isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            elif isinstance(expected, bool):
                if bool(actual) is not expected:
                    return False
            else:
                if actual != expected:
                    return False
        return True

    def _refresh_visibility(self) -> None:
        """Show/hide conditional parameter blocks and empty group headers live."""
        if not self._param_rows:
            return
        vis_map: dict[str, bool] = {}
        for key, widgets in self._param_rows.items():
            vis = self._is_param_visible(key)
            vis_map[key] = vis
            block = self._param_blocks.get(key)
            if block is not None:
                block.setVisible(vis)
            for w in widgets:
                if w.objectName() == "inspectorOptionHint":
                    w.setVisible(vis and bool(w.property("_hasHint")))
                else:
                    w.setVisible(vis)
        for header, member_keys in self._group_headers:
            header.setVisible(any(vis_map.get(k, True) for k in member_keys))
        if not self._building:
            self._relayout_form()

    def _add_description_visible(self, description: str, expanded: bool = False) -> None:
        """Add a collapsible node guide section below parameters."""
        toggle_wrap = QWidget(self._form_host)
        toggle_wrap_l = QVBoxLayout(toggle_wrap)
        toggle_wrap_l.setContentsMargins(0, 6, 0, 4)
        toggle_wrap_l.setSpacing(0)

        toggle = QToolButton(toggle_wrap)
        toggle.setObjectName("inspectorGuideToggle")
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setAutoRaise(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        toggle.setText(t("Node guide"))
        toggle.setProperty("origText_en", "Node guide")
        toggle.setIconSize(QSize(12, 12))
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        toggle_wrap_l.addWidget(toggle)

        desc_label = QLabel(t(description), self._form_host)
        desc_label.setProperty("origText_en", description)
        desc_label.setObjectName("inspectorDescription")
        desc_label.setWordWrap(True)
        desc_label.setTextFormat(Qt.TextFormat.RichText)
        desc_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self._measure_wrapped_label(desc_label)
        self._wrapped_labels.append((desc_label, 0))

        refresh_icon = bind_themed_icon(
            toggle,
            lambda: ICON_CHEVRON_DOWN if toggle.isChecked() else ICON_CHEVRON_RIGHT,
            "muted",
            12,
        )

        def _sync(is_open: bool) -> None:
            refresh_icon()
            desc_label.setVisible(is_open)
            if is_open:
                self._sync_viewport_width(force=True)
                self._schedule_viewport_sync()
            else:
                self._relayout_form()

        self._form.addWidget(toggle_wrap)
        self._form.addWidget(desc_label)
        toggle.toggled.connect(_sync)
        _sync(expanded)

    def _make_field(self, key: str, spec: dict, value):
        """Create the appropriate widget based on type/options in the schema."""
        ftype = str(spec.get("type", "str")).lower()
        options = spec.get("options") or spec.get("enum")

        if options:
            combo = _NoWheelComboBox()
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(10)
            combo.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )
            for option in options:
                if (
                    isinstance(option, (tuple, list))
                    and len(option) == 2
                    and isinstance(option[1], (str, int, float))
                ):
                    label, data = option[0], option[1]
                else:
                    label, data = option, option
                combo.addItem(t(str(label)), data)
                combo.setItemData(
                    combo.count() - 1, str(label), ORIG_ITEM_ROLE
                )
            if value is not None:
                index = combo.findData(value)
                if index < 0:
                    index = combo.findText(str(value))
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.currentIndexChanged.connect(
                lambda index, k=key, cb=combo: self._on_value(k, cb.itemData(index))
            )
            return combo

        if ftype == "bool":
            box = QCheckBox()
            box.setChecked(bool(value))
            box.toggled.connect(
                lambda checked, k=key: self._on_value(k, bool(checked))
            )
            return box

        if ftype == "int":
            minimum = spec.get("minimum", spec.get("min", -_INT32_MAX))
            maximum = spec.get("maximum", spec.get("max", _INT32_MAX))
            spin = _CursorSpinBox()
            spin.setRange(int(minimum), int(maximum))
            if "step" in spec:
                spin.setSingleStep(max(1, int(spec["step"])))
            # Thousands grouping follows the system locale (e.g. 100.000.000),
            # so big point caps are readable at a glance. Editing/parsing is
            # handled by Qt; the stored value stays a plain int.
            spin.setGroupSeparatorShown(True)
            try:
                spin.setValue(int(value))
            except (TypeError, ValueError):
                pass
            spin.valueChanged.connect(
                lambda v, k=key: self._on_value(k, int(v))
            )
            return self._wrap_numeric_field(key, spec, spin)

        if ftype == "float":
            spin = _CursorDoubleSpinBox()
            spin.setDecimals(3)
            minimum = float(spec.get("minimum", spec.get("min", -_FLOAT_MAX)))
            maximum = float(spec.get("maximum", spec.get("max", _FLOAT_MAX)))
            spin.setRange(minimum, maximum)
            # Step follows the schema's floor: fields that accept hundredths
            # (raster resolutions down to 0.01 m) step in hundredths instead
            # of jumping five hundredths at a time.
            step = spec.get("step")
            if step is not None:
                spin.setSingleStep(float(step))
            else:
                spin.setSingleStep(0.01 if minimum <= 0.01 else 0.05)
            try:
                spin.setValue(float(value))
            except (TypeError, ValueError):
                pass
            spin.valueChanged.connect(
                lambda v, k=key: self._on_value(k, float(v))
            )
            return self._wrap_numeric_field(key, spec, spin)

        if ftype in ("file", "dir", "folder"):
            from pathlib import Path

            from PySide6.QtWidgets import QFileDialog

            container = QWidget()
            row = QHBoxLayout(container)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            edit = QLineEdit()
            if value is not None:
                edit.setText(str(value))
                edit.setCursorPosition(0)
            edit.textEdited.connect(
                lambda text, k=key: self._on_value(k, str(text))
            )
            btn = QToolButton()
            btn.setText(t("Browse..."))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

            def _pick(_checked=False, k=key, e=edit, kind=ftype, sp=spec) -> None:
                cur = e.text().strip()
                start = str(Path(cur).parent) if (cur and kind == "file") else cur
                title = t(str(sp.get("label") or ("Select folder" if kind != "file" else "Select file")))
                if kind == "file":
                    flt = str(sp.get("file_filter") or "All Files (*)")
                    chosen, _ = QFileDialog.getOpenFileName(container, title, start, flt)
                else:
                    chosen = QFileDialog.getExistingDirectory(container, title, start)
                if chosen:
                    e.setText(chosen)
                    e.setCursorPosition(0)
                    self._on_value(k, chosen)

            btn.clicked.connect(_pick)
            row.addWidget(edit, 1)
            row.addWidget(btn, 0)
            return container

        edit = QLineEdit()
        if value is not None:
            edit.setText(str(value))
            edit.setCursorPosition(0)
        edit.textEdited.connect(
            lambda text, k=key: self._on_value(k, str(text))
        )
        return edit

    def _wrap_numeric_field(self, key, spec, spin) -> QWidget:
        """Wrap a spin box with a reset button and 'modified' highlight.

        Returns a container holding [spin | reset]. The reset button is
        visible only while the current value differs from the schema
        default; the spin gets the dynamic property `modified` so the QSS
        can highlight it.
        """
        container = QWidget()
        container.setObjectName("numericField")
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(spin, 1)

        default = spec.get("default")
        reset_btn = QToolButton()
        reset_btn.setObjectName("paramReset")
        reset_btn.setText("\u21ba")  # rotated open arrow (↺)
        reset_btn.setAutoRaise(True)
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.setToolTip(t("Reset to default"))
        reset_btn.setProperty("origTip_en", "Reset to default")
        if default is None:
            reset_btn.setEnabled(False)
        layout.addWidget(reset_btn)

        def _refresh() -> None:
            diff = _value_differs(spin.value(), default)
            reset_btn.setVisible(diff)
            spin.setProperty("modified", diff)
            st = spin.style()
            st.unpolish(spin)
            st.polish(spin)
            spin.update()

        def _on_reset() -> None:
            if default is not None:
                spin.setValue(default)

        spin.valueChanged.connect(_refresh)
        reset_btn.clicked.connect(_on_reset)
        # Initial state (based on the value already set on the spin).
        _refresh()
        return container

    def _on_value(self, key: str, value) -> None:
        """Write value to the instance and signal stale mark."""
        if self._building or self._item is None:
            return
        if key == STRATEGY_FIELD:
            # Strategy edits go through the canvas (single mutator): it cuts
            # cables, rebuilds ports and refreshes both views. Nothing is
            # written here, otherwise the canvas guard would no-op.
            self.strategy_change_requested.emit(self._item.iid, str(value or ""))
            return
        config = self._item.pipeline_config()
        config[key] = value
        self._item.set_pipeline_config(config)
        self._refresh_visibility()
        self.config_changed.emit(self._item.iid)

    def _on_label_edited(self) -> None:
        """Apply edited label (cosmetic: does not mark stale)."""
        if self._building or self._item is None:
            return
        sender = self.sender()
        if isinstance(sender, QLineEdit):
            self._item.set_label(sender.text())
            self.label_changed.emit(self._item.iid)
