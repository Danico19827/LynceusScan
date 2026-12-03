# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Group container node item and inner boundary items."""

from __future__ import annotations

import copy

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QFontMetrics, QKeySequence
from PySide6.QtWidgets import QMenu

from lynceus.nodes._subgraph import default_subgraph, normalize_subgraph
from lynceus.nodes._variants import STRATEGY_FIELD, strategy_options
from lynceus.nodes.flow.group import GROUP_INPUT_ID, GROUP_NODE_ID, GROUP_OUTPUT_ID
from lynceus.nodes.ports import ANY_PORT_ID, get_display_name
from lynceus.plugins.locale import t
from lynceus.plugins.registry import manager


_GENERIC_OUTPUT_PORT_IDS = frozenset({"raster", "vector", "table", "point_cloud"})


def _is_generic_port_label(name: str, port_type: str) -> bool:
    if not name:
        return True
    if port_type not in _GENERIC_OUTPUT_PORT_IDS:
        return False
    en_type = get_display_name(port_type)
    return name in (t(en_type), en_type, port_type)


def _derive_entry_output_name(entry: dict, src_out: int, current_name: str) -> str:
    node_id = str(entry.get("id", "") or "")
    cfg = entry.get("config") if isinstance(entry.get("config"), dict) else {}
    label = str(entry.get("label", "") or "")

    if node_id == GROUP_NODE_ID:
        sub_doc = cfg.get("subgraph") if isinstance(cfg, dict) else None
        if isinstance(sub_doc, dict):
            sub_outs = sub_doc.get("outputs", [])
            if isinstance(src_out, int) and 0 <= src_out < len(sub_outs):
                inner_name = str(sub_outs[src_out].get("name", "") or "")
                inner_ptype = str(sub_outs[src_out].get("port_type", "") or "")
                if inner_name and not _is_generic_port_label(inner_name, inner_ptype):
                    return inner_name
        if label and label != t("Group"):
            return f"{label} \u00b7 {current_name}" if current_name else label
        return current_name

    if label:
        return label

    strat_key = str(cfg.get(STRATEGY_FIELD, "") or "")
    if strat_key and manager.has_variants(node_id):
        for key, strat_label in strategy_options(node_id):
            if key == strat_key and strat_label:
                return t(strat_label)
        return strat_key.upper()

    info = manager.node_info(node_id)
    if info is not None and info.name:
        return t(info.name)
    return current_name


def resolve_generic_output_names(sub: dict) -> dict:
    """Fill generic Group Output port names from their connected source nodes."""
    nodes = sub.get("nodes", [])
    for n in nodes:
        if isinstance(n, dict) and n.get("id") == GROUP_NODE_ID:
            cfg = n.get("config")
            if isinstance(cfg, dict) and isinstance(cfg.get("subgraph"), dict):
                cfg["subgraph"] = resolve_generic_output_names(cfg["subgraph"])

    outputs = sub.get("outputs", [])
    if not outputs:
        return sub
    nodes_by_iid = {
        str(n["iid"]): n for n in nodes if isinstance(n, dict) and n.get("iid")
    }
    for edge in sub.get("edges", []):
        if not isinstance(edge, dict) or edge.get("dst") != GROUP_OUTPUT_ID:
            continue
        dst_in = edge.get("dst_in")
        if not isinstance(dst_in, int) or not (0 <= dst_in < len(outputs)):
            continue
        out_meta = outputs[dst_in]
        ptype = str(out_meta.get("port_type", "") or "")
        cur_name = str(out_meta.get("name", "") or "")
        if not _is_generic_port_label(cur_name, ptype):
            continue
        src_entry = nodes_by_iid.get(str(edge.get("src", "")))
        if src_entry is None:
            continue
        derived = _derive_entry_output_name(
            src_entry, edge.get("src_out", 0), cur_name
        )
        if derived:
            out_meta["name"] = derived
    return sub
from lynceus.ui.fonts import scaled_px
from lynceus.ui.nodes.node_item import LABEL_COLOR, NodeItem
from lynceus.ui.nodes.ports import Port


class GroupNodeItem(NodeItem):
    """Container node representing an encapsulated sub-pipeline."""

    open_group_requested = Signal(object)
    ungroup_requested = Signal(object)

    def __init__(
        self,
        node_id: str,
        node_name: str,
        category: str,
        inputs: tuple = (),
        outputs: tuple = (),
        parent=None,
    ):
        self._subgraph: dict = default_subgraph()
        super().__init__(node_id, node_name, category, inputs, outputs, parent)
        self._rebuild_exposed_ports()

    def subgraph(self) -> dict:
        return copy.deepcopy(self._subgraph)

    def set_subgraph(self, raw: dict) -> None:
        self._subgraph = resolve_generic_output_names(normalize_subgraph(raw))
        self._rebuild_exposed_ports()

    def _rebuild_exposed_ports(self) -> None:
        self._input_ports.clear()
        self._output_ports.clear()
        for entry in self._subgraph.get("inputs", []):
            if not isinstance(entry, dict):
                continue
            ptype = str(entry.get("port_type", "") or "")
            if not ptype:
                continue
            name = str(entry.get("name") or ptype)
            req = bool(entry.get("required", True))
            acc = entry.get("accepts")
            accepts_t = tuple(str(a) for a in acc) if isinstance(acc, (list, tuple)) and acc else None
            self.add_input(name, ptype, required=req, accepts=accepts_t)
        # Always keep a trailing gray '+' virtual socket for dynamic inputs
        self.add_input("+", ANY_PORT_ID, required=False)
        for entry in self._subgraph.get("outputs", []):
            if not isinstance(entry, dict):
                continue
            ptype = str(entry.get("port_type", "") or "")
            if not ptype:
                continue
            name = str(entry.get("name") or ptype)
            self.add_output(name, ptype)
        self._recompute()

    def capture_config(self) -> dict:
        out: dict = {"subgraph": copy.deepcopy(self._subgraph)}
        if self._muted:
            out["muted"] = True
        return out

    def apply_config(self, config: dict) -> None:
        if isinstance(config, dict):
            if "subgraph" in config:
                self.set_subgraph(config["subgraph"])
            self.set_muted(bool(config.get("muted", False)))

    def content_height(self) -> float:
        return float(scaled_px(46))

    def _open_button_rect(self, content: QRectF) -> QRectF:
        return QRectF(
            content.x(),
            content.y() + scaled_px(20),
            content.width(),
            scaled_px(24),
        )

    def _summary_text(self) -> str:
        nodes = self._subgraph.get("nodes", [])
        edges = self._subgraph.get("edges", [])
        n_nodes = len(nodes)
        if n_nodes == 0:
            return t("Empty group — double-click to edit")
        n_edges = len(edges)
        return t("{nodes} nodes · {edges} wires").format(
            nodes=n_nodes, edges=n_edges
        )

    def paint_content(self, painter, rect: QRectF) -> None:
        font = self._font(8.5)
        fm = QFontMetrics(font)
        painter.setFont(font)
        painter.setPen(LABEL_COLOR)
        summary = fm.elidedText(
            self._summary_text(),
            Qt.TextElideMode.ElideRight,
            max(20, int(rect.width())),
        )
        painter.drawText(
            QRectF(rect.x(), rect.y(), rect.width(), scaled_px(16)),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            summary,
        )
        self.paint_button(
            painter,
            self._open_button_rect(rect),
            t("Open Group"),
            self._hover_region == "open_group",
        )

    def _hit_region(self, pos):
        if self._open_button_rect(self._content_rect()).contains(pos):
            return "open_group"
        return super()._hit_region(pos)

    def mousePressEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._hit_region(event.pos()) == "open_group"
        ):
            self.open_group_requested.emit(self)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        if region == "title":
            self.label_edit_requested.emit(self)
            event.accept()
            return
        if region in ("body", "open_group"):
            self.open_group_requested.emit(self)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu()
        open_act = menu.addAction(t("Open Group"))
        open_act.triggered.connect(lambda: self.open_group_requested.emit(self))
        ungroup_act = menu.addAction(t("Ungroup"))
        ungroup_act.setShortcut(QKeySequence("Ctrl+Shift+U"))
        ungroup_act.triggered.connect(lambda: self.ungroup_requested.emit(self))
        menu.addSeparator()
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
        rename_act = menu.addAction(t("Rename..."))
        rename_act.triggered.connect(
            lambda: self.label_edit_requested.emit(self)
        )
        mute_act = menu.addAction(
            t("Unmute node") if self._muted else t("Mute node")
        )
        mute_act.triggered.connect(
            lambda: self.fleet_action_requested.emit(self, "toggle_mute")
        )
        menu.addSeparator()
        delete_act = menu.addAction(t("Delete"))
        delete_act.setShortcut(QKeySequence.StandardKey.Delete)
        delete_act.triggered.connect(
            lambda: self.fleet_action_requested.emit(self, "delete")
        )
        menu.exec(event.screenPos())


class _GroupBoundaryItem(NodeItem):
    """Non-deletable boundary node inside a Group (Input or Output)."""

    def __init__(
        self,
        node_id: str,
        node_name: str,
        ports_meta: list[dict],
        is_input_boundary: bool,
        parent=None,
    ):
        self._is_input_boundary = is_input_boundary
        self._ports_meta: list[dict] = [
            dict(p) for p in (ports_meta or []) if isinstance(p, dict)
        ]
        super().__init__(node_id, node_name, "Flow", (), (), parent)
        self.iid = GROUP_INPUT_ID if is_input_boundary else GROUP_OUTPUT_ID
        self._rebuild_boundary_ports()

    def _rebuild_boundary_ports(self) -> None:
        self._input_ports.clear()
        self._output_ports.clear()
        for entry in self._ports_meta:
            ptype = str(entry.get("port_type", "") or "")
            if not ptype:
                continue
            name = str(entry.get("name") or ptype)
            acc = entry.get("accepts")
            accepts_t = tuple(str(a) for a in acc) if isinstance(acc, (list, tuple)) and acc else None
            if self._is_input_boundary:
                self.add_output(name, ptype, accepts=accepts_t)
            else:
                self.add_input(name, ptype, required=False, accepts=accepts_t)
        if not self._is_input_boundary:
            self.add_input("+", ANY_PORT_ID, required=False)
        self._recompute()

    def ports_meta(self) -> list[dict]:
        return [dict(p) for p in self._ports_meta]

    def remove_exposed_port(self, port: Port) -> int:
        ports = self._output_ports if self._is_input_boundary else self._input_ports
        if port not in ports:
            return -1
        idx = ports.index(port)
        ports.pop(idx)
        if 0 <= idx < len(self._ports_meta):
            self._ports_meta.pop(idx)
        self._recompute()
        return idx

    def rename_exposed_port(self, port: Port, new_name: str) -> None:
        ports = self._output_ports if self._is_input_boundary else self._input_ports
        if port not in ports:
            return
        idx = ports.index(port)
        port.name = new_name
        if 0 <= idx < len(self._ports_meta):
            self._ports_meta[idx]["name"] = new_name
        self._recompute()

    def content_height(self) -> float:
        return float(scaled_px(22))

    def paint_content(self, painter, rect: QRectF) -> None:
        font = self._font(8.0)
        fm = QFontMetrics(font)
        painter.setFont(font)
        painter.setPen(LABEL_COLOR)
        hint = fm.elidedText(
            t("Drop wire here to expose"),
            Qt.TextElideMode.ElideRight,
            max(20, int(rect.width())),
        )
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            hint,
        )

    def _paint_close(self, painter, frame: QRectF) -> None:
        # Boundary nodes cannot be closed/deleted inside a group.
        return

    def _hit_region(self, pos):
        region = super()._hit_region(pos)
        return "body" if region == "close" else region

    def contextMenuEvent(self, event) -> None:
        region = self._hit_region(event.pos())
        if isinstance(region, Port):
            self.port_context_requested.emit(region, event.screenPos())
        event.accept()


class GroupInputNodeItem(_GroupBoundaryItem):
    def __init__(self, ports_meta: list[dict], parent=None):
        super().__init__(
            GROUP_INPUT_ID, t("Group Input"), ports_meta, True, parent
        )


class GroupOutputNodeItem(_GroupBoundaryItem):
    def __init__(self, ports_meta: list[dict], parent=None):
        super().__init__(
            GROUP_OUTPUT_ID, t("Group Output"), ports_meta, False, parent
        )
