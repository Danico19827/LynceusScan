# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Group (subgraph) navigation, breadcrumb bar, grouping, and ungrouping."""

from __future__ import annotations

import copy
import uuid

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsItem,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QMenu,
    QToolButton,
)

from lynceus.nodes._subgraph import (
    is_boundary_node_id,
    normalize_subgraph,
)
from lynceus.nodes.flow.group import (
    GROUP_INPUT_ID,
    GROUP_NODE_ID,
    GROUP_OUTPUT_ID,
)
from lynceus.nodes.ports import ANY_PORT_ID
from lynceus.plugins.locale import t
from lynceus.ui.nodes.ports import Port
from lynceus.ui.nodes.widgets.group import (
    GroupInputNodeItem,
    GroupNodeItem,
    GroupOutputNodeItem,
    _GroupBoundaryItem,
    resolve_generic_output_names,
)


class GroupBreadcrumbBar(QFrame):
    """Floating breadcrumb bar shown when editing inside a Group node."""

    level_requested = Signal(int)  # 0 = Root, k = stack index k

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("canvasToolbarBar")
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(8, 4, 8, 4)
        self._layout.setSpacing(4)
        self._layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        self.hide()

    def update_trail(self, stack: list[dict]) -> None:
        self.setUpdatesEnabled(False)
        try:
            while self._layout.count():
                child = self._layout.takeAt(0)
                w = child.widget()
                if w is not None:
                    w.hide()
                    w.setParent(None)
                    w.deleteLater()

            if not stack:
                self.hide()
                return

            back_btn = QToolButton(self)
            back_btn.setText(f"\u2190 {t('Back')}")
            back_btn.setAutoRaise(True)
            back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            back_btn.clicked.connect(
                lambda: self.level_requested.emit(len(stack) - 1)
            )
            self._layout.addWidget(back_btn)

            sep = QFrame(self)
            sep.setObjectName("toolbarSeparator")
            sep.setFixedSize(1, 16)
            self._layout.addWidget(sep)

            root_btn = QToolButton(self)
            root_btn.setText(t("Root"))
            root_btn.setAutoRaise(True)
            root_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            root_btn.clicked.connect(lambda: self.level_requested.emit(0))
            self._layout.addWidget(root_btn)

            for idx, entry in enumerate(stack):
                arrow = QLabel("\u203a", self)
                arrow.setObjectName("panelHint")
                self._layout.addWidget(arrow)

                label = str(entry.get("label") or t("Group"))
                is_current = idx == len(stack) - 1
                if is_current:
                    lbl = QLabel(label, self)
                    lbl.setObjectName("runsTitle")
                    self._layout.addWidget(lbl)
                else:
                    btn = QToolButton(self)
                    btn.setText(label)
                    btn.setAutoRaise(True)
                    btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    target_level = idx + 1
                    btn.clicked.connect(
                        lambda _chk=False, lv=target_level: self.level_requested.emit(lv)
                    )
                    self._layout.addWidget(btn)
        finally:
            self.setUpdatesEnabled(True)

        if stack:
            for idx in range(self._layout.count()):
                w = self._layout.itemAt(idx).widget()
                if w is not None:
                    w.show()
            self._layout.invalidate()
            self._layout.activate()
            self.adjustSize()
            self.show()
            self.raise_()


def _find_boundary(canvas, boundary_id: str) -> _GroupBoundaryItem | None:
    for item in canvas._node_items:
        if item.iid == boundary_id and isinstance(item, _GroupBoundaryItem):
            return item
    return None


def _attach_boundary_item(
    canvas, item: _GroupBoundaryItem, pos: QPointF
) -> _GroupBoundaryItem:
    item.setFlags(
        item.flags()
        | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
        | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable
    )
    item.setPos(pos)
    item.snap_provider = canvas.snap_point
    item.setZValue(len(canvas._node_items) + 1)
    item.selected.connect(canvas._select_node)
    item.moved.connect(canvas._update_node_wires)
    item.moved.connect(lambda _item: canvas._graph_mutated("move"))
    item.port_pressed.connect(canvas._start_wire)
    item.port_context_requested.connect(canvas._on_port_context_requested)
    item.label_edit_requested.connect(canvas._start_label_edit)
    item.selected_items_provider = canvas.selected_nodes
    canvas._scene.addItem(item)
    canvas._node_items.append(item)
    return item


def _raw_serialize(canvas) -> dict:
    from lynceus.ui.nodes.canvas_serializer import serialize_graph

    return serialize_graph(canvas)


def _raw_restore(canvas, doc: dict) -> list[str]:
    from lynceus.ui.nodes.canvas import MAX_ZOOM, MIN_ZOOM
    from lynceus.ui.nodes.canvas_serializer import restore_graph

    return restore_graph(canvas, doc, min_zoom=MIN_ZOOM, max_zoom=MAX_ZOOM)


def capture_current_subgraph(canvas) -> dict:
    """Capture the active inner-group canvas as a normalized subgraph dict."""
    raw = _raw_serialize(canvas)
    in_item = _find_boundary(canvas, GROUP_INPUT_ID)
    out_item = _find_boundary(canvas, GROUP_OUTPUT_ID)

    nodes = [
        n for n in raw.get("nodes", [])
        if not is_boundary_node_id(n.get("id"))
    ]
    sub = normalize_subgraph({
        "inputs": in_item.ports_meta() if in_item is not None else [],
        "outputs": out_item.ports_meta() if out_item is not None else [],
        "nodes": nodes,
        "edges": raw.get("edges", []),
        "input_pos": (
            [in_item.pos().x(), in_item.pos().y()]
            if in_item is not None else [-300.0, 0.0]
        ),
        "output_pos": (
            [out_item.pos().x(), out_item.pos().y()]
            if out_item is not None else [300.0, 0.0]
        ),
        "view": raw.get("view"),
    })
    return resolve_generic_output_names(sub)


def _inject_subgraph_into_doc(doc: dict, group_iid: str, sub: dict) -> dict:
    out_doc = copy.deepcopy(doc)
    for entry in out_doc.get("nodes", []):
        if entry.get("iid") == group_iid:
            cfg = entry.get("config")
            if not isinstance(cfg, dict):
                cfg = {}
                entry["config"] = cfg
            cfg["subgraph"] = copy.deepcopy(sub)
            break
    return out_doc


def _subgraph_from_doc_and_frame(doc: dict, frame: dict) -> dict:
    """Rebuild a normalized subgraph from a serialized inner canvas doc and its frame."""
    return normalize_subgraph({
        "inputs": frame.get("inputs", []),
        "outputs": frame.get("outputs", []),
        "nodes": [
            n for n in doc.get("nodes", [])
            if not is_boundary_node_id(n.get("id"))
        ],
        "edges": doc.get("edges", []),
        "input_pos": frame.get("input_pos", [-300.0, 0.0]),
        "output_pos": frame.get("output_pos", [300.0, 0.0]),
        "view": doc.get("view"),
    })


def build_root_document(canvas) -> dict:
    """Return the complete root project document, flushing any open group."""
    stack = getattr(canvas, "_group_stack", [])
    if not stack:
        return _raw_serialize(canvas)
    current_sub = capture_current_subgraph(canvas)
    doc = _inject_subgraph_into_doc(
        stack[-1]["doc"], stack[-1]["iid"], current_sub
    )
    for idx in range(len(stack) - 2, -1, -1):
        parent_frame = stack[idx]
        child_sub = _subgraph_from_doc_and_frame(doc, parent_frame)
        doc = _inject_subgraph_into_doc(
            parent_frame["doc"], parent_frame["iid"], child_sub
        )
    return doc


def _restore_subgraph_canvas(canvas, sub: dict) -> None:
    sub = resolve_generic_output_names(normalize_subgraph(sub))
    doc = {
        "nodes": sub.get("nodes", []),
        "edges": [],
        "view": sub.get("view"),
    }
    _raw_restore(canvas, doc)

    in_pos = sub.get("input_pos", [-300.0, 0.0])
    out_pos = sub.get("output_pos", [300.0, 0.0])
    in_item = _attach_boundary_item(
        canvas,
        GroupInputNodeItem(sub.get("inputs", [])),
        QPointF(in_pos[0], in_pos[1]),
    )
    out_item = _attach_boundary_item(
        canvas,
        GroupOutputNodeItem(sub.get("outputs", [])),
        QPointF(out_pos[0], out_pos[1]),
    )

    items_by_iid = {item.iid: item for item in canvas._node_items}
    items_by_iid[GROUP_INPUT_ID] = in_item
    items_by_iid[GROUP_OUTPUT_ID] = out_item

    for edge in sub.get("edges", []):
        src_item = items_by_iid.get(edge.get("src"))
        dst_item = items_by_iid.get(edge.get("dst"))
        if src_item is None or dst_item is None:
            continue
        src_port = _pick_port(
            src_item.outputs(), edge.get("src_out"), edge.get("out_type", "")
        )
        dst_port = _pick_port(
            dst_item.inputs(), edge.get("dst_in"), edge.get("in_type", "")
        )
        if src_port is not None and dst_port is not None and not dst_port.is_full():
            before_n = len(canvas._connections)
            canvas._create_connection(src_port, dst_port)
            _restore_edge_waypoints(canvas, edge, before_n)

    if not sub.get("view"):
        canvas.fit_content()


def _restore_edge_waypoints(canvas, edge: dict, before_n: int) -> None:
    """Restore manual bend waypoints onto the newly created Connection if present."""
    raw_wps = edge.get("waypoints")
    if not isinstance(raw_wps, list) or not raw_wps or len(canvas._connections) <= before_n:
        return
    conn = canvas._connections[-1]
    for pt in raw_wps:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                conn.waypoints.append(QPointF(float(pt[0]), float(pt[1])))
            except (TypeError, ValueError):
                pass
    if conn.waypoints and hasattr(canvas, "_rebuild_wire_handles"):
        canvas._rebuild_wire_handles(conn)
        canvas._update_connection_path(conn)


def _pick_port(ports: list[Port], index, ptype: str) -> Port | None:
    if isinstance(index, int) and 0 <= index < len(ports):
        return ports[index]
    for p in ports:
        if p.port_type_id == ptype and not p.is_full():
            return p
    for p in ports:
        if p.port_type_id == ptype:
            return p
    return None


def _sync_top_frame_boundaries(canvas) -> None:
    """Refresh the top stack frame's boundary ports/positions from the live canvas."""
    stack = getattr(canvas, "_group_stack", None)
    if not stack:
        return
    in_item = _find_boundary(canvas, GROUP_INPUT_ID)
    out_item = _find_boundary(canvas, GROUP_OUTPUT_ID)
    if in_item is not None:
        stack[-1]["inputs"] = in_item.ports_meta()
        stack[-1]["input_pos"] = [in_item.pos().x(), in_item.pos().y()]
    if out_item is not None:
        stack[-1]["outputs"] = out_item.ports_meta()
        stack[-1]["output_pos"] = [out_item.pos().x(), out_item.pos().y()]


def enter_group(canvas, group_item: GroupNodeItem) -> None:
    """Push the parent graph and open ``group_item``'s inner flow."""
    _sync_top_frame_boundaries(canvas)
    sub = group_item.subgraph()
    parent_doc = _raw_serialize(canvas)
    canvas._group_stack.append({
        "iid": group_item.iid,
        "label": group_item.display_name(),
        "doc": parent_doc,
        "inputs": sub.get("inputs", []),
        "outputs": sub.get("outputs", []),
        "input_pos": sub.get("input_pos", [-300.0, 0.0]),
        "output_pos": sub.get("output_pos", [300.0, 0.0]),
    })
    prev = canvas._restoring
    canvas._restoring = True
    try:
        _restore_subgraph_canvas(canvas, sub)
    finally:
        canvas._restoring = prev
    canvas._update_group_breadcrumb()
    canvas._sync_inspector_to_scene()
    canvas._reapply_run_statuses()


def exit_to_level(canvas, target_level: int) -> None:
    """Exit group levels down to ``target_level`` (0 = root)."""
    stack = canvas._group_stack
    if len(stack) <= target_level:
        return
    sub = capture_current_subgraph(canvas)
    updated_doc: dict = {}
    while len(stack) > target_level:
        frame = stack.pop()
        updated_doc = _inject_subgraph_into_doc(
            frame["doc"], frame["iid"], sub
        )
        if len(stack) > target_level and stack:
            sub = _subgraph_from_doc_and_frame(updated_doc, stack[-1])

    prev = canvas._restoring
    canvas._restoring = True
    try:
        if stack:
            parent_sub = _subgraph_from_doc_and_frame(updated_doc, stack[-1])
            _restore_subgraph_canvas(canvas, parent_sub)
        else:
            _raw_restore(canvas, updated_doc)
    finally:
        canvas._restoring = prev
    canvas._update_group_breadcrumb()
    canvas._sync_inspector_to_scene()
    canvas._reapply_run_statuses()


_GENERIC_PORT_IDS = frozenset({"raster", "vector", "table", "point_cloud"})


def _exposed_output_name(source_port: Port) -> str:
    """Derive a descriptive Group Output port name from ``source_port``."""
    from lynceus.nodes.ports import get_display_name
    from lynceus.ui.nodes.widgets.strategy import StrategyNodeItem

    node = source_port.node
    port_name = str(source_port.name or "")
    en_type_name = get_display_name(source_port.port_type_id)
    is_generic = (
        not port_name
        or source_port.port_type_id in _GENERIC_PORT_IDS
    )

    if isinstance(node, GroupNodeItem):
        if port_name and port_name not in (t(en_type_name), en_type_name, source_port.port_type_id):
            return port_name
        grp_label = node.label()
        if grp_label and grp_label != t("Group"):
            return f"{grp_label} \u00b7 {port_name}" if port_name else grp_label
        return port_name

    custom_label = node.label() if hasattr(node, "label") else ""
    if custom_label:
        return custom_label if is_generic else f"{custom_label} \u00b7 {port_name}"

    if isinstance(node, StrategyNodeItem) and node.strategy():
        strat = t(node._strategy_label())
        if is_generic or len(node.outputs()) == 1:
            return strat
        return f"{strat} \u00b7 {port_name}"

    node_title = node.display_name() if hasattr(node, "display_name") else ""
    if is_generic and node_title:
        return node_title

    return port_name


def group_selected(canvas) -> GroupNodeItem | None:
    """Encapsulate selected nodes into a new GroupNodeItem."""
    selected = [
        item for item in canvas.selected_nodes()
        if not is_boundary_node_id(item.node_id())
    ]
    if not selected:
        return None

    selected_iids = {item.iid for item in selected}
    cx = sum(item.pos().x() for item in selected) / len(selected)
    cy = sum(item.pos().y() for item in selected) / len(selected)
    min_x = min(item.pos().x() for item in selected)
    max_x = max(item.pos().x() + item.boundingRect().width() for item in selected)

    internal_edges: list[dict] = []
    ext_in_conns = []
    ext_out_conns = []
    for conn in list(canvas._connections):
        s_node = conn.source.node
        d_node = conn.target.node
        s_in = s_node.iid in selected_iids
        d_in = d_node.iid in selected_iids
        if s_in and d_in:
            e_doc: dict = {
                "src": s_node.iid,
                "src_out": s_node.outputs().index(conn.source),
                "dst": d_node.iid,
                "dst_in": d_node.inputs().index(conn.target),
                "out_type": conn.source.port_type_id,
                "in_type": conn.target.port_type_id,
            }
            if getattr(conn, "waypoints", None):
                e_doc["waypoints"] = [[round(p.x(), 2), round(p.y(), 2)] for p in conn.waypoints]
            internal_edges.append(e_doc)
        elif (not s_in) and d_in:
            ext_in_conns.append(conn)
        elif s_in and (not d_in):
            ext_out_conns.append(conn)

    # Expose inputs from external incoming connections (dedup by source port)
    exposed_inputs: list[dict] = []
    ext_in_map: dict[tuple[str, int], int] = {}
    ext_in_bindings: list[tuple[Port, int]] = []
    for conn in ext_in_conns:
        s_key = (conn.source.node.iid, conn.source.node.outputs().index(conn.source))
        if s_key not in ext_in_map:
            idx = len(exposed_inputs)
            ext_in_map[s_key] = idx
            exposed_inputs.append({
                "port_type": conn.target.port_type_id,
                "name": conn.target.name,
                "required": conn.target.required,
            })
            ext_in_bindings.append((conn.source, idx))
        else:
            idx = ext_in_map[s_key]
        internal_edges.append({
            "src": GROUP_INPUT_ID,
            "src_out": idx,
            "dst": conn.target.node.iid,
            "dst_in": conn.target.node.inputs().index(conn.target),
            "out_type": conn.target.port_type_id,
            "in_type": conn.target.port_type_id,
        })

    # If no external incoming wires, auto-expose unconnected required inputs
    if not exposed_inputs:
        for item in selected:
            for in_idx, p in enumerate(item.inputs()):
                if not p.is_full() and p.required:
                    g_idx = len(exposed_inputs)
                    exposed_inputs.append({
                        "port_type": p.port_type_id,
                        "name": p.name,
                        "required": True,
                    })
                    internal_edges.append({
                        "src": GROUP_INPUT_ID,
                        "src_out": g_idx,
                        "dst": item.iid,
                        "dst_in": in_idx,
                        "out_type": p.port_type_id,
                        "in_type": p.port_type_id,
                    })

    # Expose outputs from external outgoing connections (dedup by inner source)
    exposed_outputs: list[dict] = []
    ext_out_map: dict[tuple[str, int], int] = {}
    ext_out_bindings: list[tuple[int, Port]] = []
    for conn in ext_out_conns:
        s_idx = conn.source.node.outputs().index(conn.source)
        s_key = (conn.source.node.iid, s_idx)
        if s_key not in ext_out_map:
            g_idx = len(exposed_outputs)
            ext_out_map[s_key] = g_idx
            exposed_outputs.append({
                "port_type": conn.source.port_type_id,
                "name": _exposed_output_name(conn.source),
            })
            internal_edges.append({
                "src": conn.source.node.iid,
                "src_out": s_idx,
                "dst": GROUP_OUTPUT_ID,
                "dst_in": g_idx,
                "out_type": conn.source.port_type_id,
                "in_type": conn.source.port_type_id,
            })
        else:
            g_idx = ext_out_map[s_key]
        ext_out_bindings.append((g_idx, conn.target))

    # If no external outgoing wires, auto-expose outputs of sink nodes
    if not exposed_outputs:
        internal_sources = {
            e["src"] for e in internal_edges if e["src"] != GROUP_INPUT_ID
        }
        sinks = [it for it in selected if it.iid not in internal_sources]
        if not sinks:
            sinks = [selected[-1]]
        for item in sinks:
            for out_idx, p in enumerate(item.outputs()):
                g_idx = len(exposed_outputs)
                exposed_outputs.append({
                    "port_type": p.port_type_id,
                    "name": _exposed_output_name(p),
                })
                internal_edges.append({
                    "src": item.iid,
                    "src_out": out_idx,
                    "dst": GROUP_OUTPUT_ID,
                    "dst_in": g_idx,
                    "out_type": p.port_type_id,
                    "in_type": p.port_type_id,
                })

    inner_nodes = [
        {
            "iid": item.iid,
            "id": item.node_id(),
            "x": item.pos().x(),
            "y": item.pos().y(),
            "label": item.label(),
            "config": item.capture_config(),
        }
        for item in selected
    ]
    sub = normalize_subgraph({
        "inputs": exposed_inputs,
        "outputs": exposed_outputs,
        "nodes": inner_nodes,
        "edges": internal_edges,
        "input_pos": [min_x - 260.0, cy],
        "output_pos": [max_x + 120.0, cy],
    })

    canvas._op_kind = "group"
    try:
        for item in list(selected):
            canvas._remove_node(item)
        group_item = canvas.add_node(GROUP_NODE_ID, QPointF(cx, cy))
        if isinstance(group_item, GroupNodeItem):
            group_item.set_subgraph(sub)
            for src_port, g_in_idx in ext_in_bindings:
                if 0 <= g_in_idx < len(group_item.inputs()):
                    canvas._create_connection(src_port, group_item.inputs()[g_in_idx])
            for g_out_idx, dst_port in ext_out_bindings:
                if 0 <= g_out_idx < len(group_item.outputs()):
                    canvas._create_connection(group_item.outputs()[g_out_idx], dst_port)
            canvas._select_node(group_item)
            canvas._graph_mutated("group")
            return group_item
    finally:
        canvas._op_kind = None
    return None


def ungroup_item(canvas, group_item: GroupNodeItem) -> None:
    """Expand a GroupNodeItem back onto the parent canvas."""
    if not isinstance(group_item, GroupNodeItem):
        return
    sub = group_item.subgraph()
    inner_nodes = sub.get("nodes", [])
    if not inner_nodes:
        canvas._remove_node(group_item)
        return

    gx, gy = group_item.pos().x(), group_item.pos().y()
    in_cx = sum(float(n.get("x", 0.0)) for n in inner_nodes) / len(inner_nodes)
    in_cy = sum(float(n.get("y", 0.0)) for n in inner_nodes) / len(inner_nodes)
    dx, dy = gx - in_cx, gy - in_cy

    # Snapshot external wires attached to the group before removing it
    ext_in: dict[int, Port] = {}
    ext_out: dict[int, list[Port]] = {}
    for conn in list(canvas._connections):
        if conn.target.node is group_item:
            ext_in[group_item.inputs().index(conn.target)] = conn.source
        elif conn.source.node is group_item:
            idx = group_item.outputs().index(conn.source)
            ext_out.setdefault(idx, []).append(conn.target)

    canvas._op_kind = "ungroup"
    try:
        canvas._remove_node(group_item)
        new_items: dict[str, object] = {}
        for entry in inner_nodes:
            nid = entry.get("id", "")
            item = canvas.add_node(
                nid,
                QPointF(float(entry.get("x", 0.0)) + dx, float(entry.get("y", 0.0)) + dy),
            )
            if item is None:
                continue
            orig_iid = str(entry.get("iid") or uuid.uuid4().hex)
            if isinstance(entry.get("label"), str):
                item.set_label(entry["label"])
            if isinstance(entry.get("config"), dict):
                item.apply_config(entry["config"])
            new_items[orig_iid] = item

        for edge in sub.get("edges", []):
            src_id = edge.get("src")
            dst_id = edge.get("dst")
            if src_id == GROUP_INPUT_ID:
                ext_src = ext_in.get(edge.get("src_out"))
                dst_item = new_items.get(dst_id)
                if ext_src is not None and dst_item is not None:
                    dp = _pick_port(
                        dst_item.inputs(), edge.get("dst_in"), edge.get("in_type", "")
                    )
                    if dp is not None and not dp.is_full():
                        canvas._create_connection(ext_src, dp)
                continue
            if dst_id == GROUP_OUTPUT_ID:
                ext_dsts = ext_out.get(edge.get("dst_in"), [])
                src_item = new_items.get(src_id)
                if src_item is not None:
                    sp = _pick_port(
                        src_item.outputs(), edge.get("src_out"), edge.get("out_type", "")
                    )
                    if sp is not None:
                        for dp in ext_dsts:
                            if not dp.is_full():
                                canvas._create_connection(sp, dp)
                continue
            src_item = new_items.get(src_id)
            dst_item = new_items.get(dst_id)
            if src_item is None or dst_item is None:
                continue
            sp = _pick_port(
                src_item.outputs(), edge.get("src_out"), edge.get("out_type", "")
            )
            dp = _pick_port(
                dst_item.inputs(), edge.get("dst_in"), edge.get("in_type", "")
            )
            if sp is not None and dp is not None and not dp.is_full():
                canvas._create_connection(sp, dp)

        canvas._graph_mutated("ungroup")
    finally:
        canvas._op_kind = None


def _rebuild_item_preserving_wires(
    canvas,
    item,
    rebuild_fn,
    *,
    removed_in_idx: int | None = None,
) -> None:
    """Rebuild ``item``'s ports while rebinding existing Connection objects."""
    saved_in: list[tuple[object, int]] = []
    saved_out: list[tuple[object, int]] = []
    old_in = item.inputs()
    old_out = item.outputs()
    for conn in list(canvas._connections):
        if conn.target.node is item and conn.target in old_in:
            saved_in.append((conn, old_in.index(conn.target)))
        elif conn.source.node is item and conn.source in old_out:
            saved_out.append((conn, old_out.index(conn.source)))

    rebuild_fn()
    new_in = item.inputs()
    new_out = item.outputs()

    for conn, idx in saved_in:
        if removed_in_idx is not None and idx > removed_in_idx:
            idx -= 1
        if 0 <= idx < len(new_in) and new_in[idx].port_type_id != ANY_PORT_ID:
            conn.target = new_in[idx]
        else:
            canvas._disconnect(conn)
    for conn, idx in saved_out:
        if 0 <= idx < len(new_out):
            conn.source = new_out[idx]
        else:
            canvas._disconnect(conn)
    canvas._update_node_wires(item)


def _rebuild_group_preserving_wires(
    canvas,
    group_item: GroupNodeItem,
    sub: dict,
    *,
    removed_in_idx: int | None = None,
) -> None:
    """Update ``group_item`` ports while rebinding existing Connection objects."""
    _rebuild_item_preserving_wires(
        canvas,
        group_item,
        lambda: group_item.set_subgraph(sub),
        removed_in_idx=removed_in_idx,
    )


def _rebuild_boundary_preserving_wires(
    canvas,
    boundary: _GroupBoundaryItem,
    *,
    removed_in_idx: int | None = None,
) -> None:
    """Rebuild boundary ports while rebinding existing Connection objects."""
    _rebuild_item_preserving_wires(
        canvas,
        boundary,
        boundary._rebuild_boundary_ports,
        removed_in_idx=removed_in_idx,
    )


def promote_virtual_port(canvas, source_port: Port, target_port: Port) -> bool:
    """Convert a gray '+' virtual input port into a typed port and connect."""
    if target_port.port_type_id != ANY_PORT_ID:
        return False
    node = target_port.node
    if isinstance(node, GroupNodeItem):
        sub = node.subgraph()
        sub.setdefault("inputs", []).append({
            "port_type": source_port.port_type_id,
            "name": source_port.name,
            "required": True,
        })
        _rebuild_group_preserving_wires(canvas, node, sub)
        if len(node.inputs()) >= 2:
            canvas._create_connection(source_port, node.inputs()[-2])
        canvas._graph_mutated("group_port")
        return True
    if isinstance(node, GroupOutputNodeItem):
        node._ports_meta.append({
            "port_type": source_port.port_type_id,
            "name": _exposed_output_name(source_port),
        })
        _rebuild_boundary_preserving_wires(canvas, node)
        if len(node.inputs()) >= 2:
            canvas._create_connection(source_port, node.inputs()[-2])
        canvas._graph_mutated("group_port")
        return True
    return False


def on_connection_removed(canvas, connection) -> None:
    """Remove dynamically exposed input port when its wire is disconnected."""
    if getattr(canvas, "_pruning_group_port", False) or getattr(canvas, "_restoring", False):
        return
    op_kind = getattr(canvas, "_op_kind", None)
    if op_kind in ("remove", "group", "ungroup"):
        return
    target = connection.target
    if target.port_type_id == ANY_PORT_ID:
        return
    node = target.node
    if op_kind == "delete" and node.isSelected():
        return
    canvas._pruning_group_port = True
    try:
        if isinstance(node, GroupNodeItem):
            inputs = node.inputs()
            if target not in inputs:
                return
            idx = inputs.index(target)
            sub = node.subgraph()
            sub_inputs = sub.get("inputs", [])
            if 0 <= idx < len(sub_inputs):
                sub_inputs.pop(idx)
                # Drop/reindex internal edges from GROUP_INPUT_ID
                cleaned_edges = []
                for e in sub.get("edges", []):
                    if e.get("src") == GROUP_INPUT_ID:
                        s_out = e.get("src_out")
                        if s_out == idx:
                            continue
                        if isinstance(s_out, int) and s_out > idx:
                            e = dict(e)
                            e["src_out"] = s_out - 1
                    cleaned_edges.append(e)
                sub["edges"] = cleaned_edges
                _rebuild_group_preserving_wires(
                    canvas, node, sub, removed_in_idx=idx
                )
        elif isinstance(node, GroupOutputNodeItem):
            inputs = node.inputs()
            if target not in inputs:
                return
            idx = inputs.index(target)
            if 0 <= idx < len(node._ports_meta):
                node._ports_meta.pop(idx)
                _rebuild_boundary_preserving_wires(
                    canvas, node, removed_in_idx=idx
                )
    finally:
        canvas._pruning_group_port = False


def handle_group_node_wire_drop(
    canvas, source_port: Port, scene_pos: QPointF
) -> bool:
    """Auto-expose an input port on a GroupNodeItem when dropping a wire on it."""
    for item in reversed(canvas._node_items):
        if not isinstance(item, GroupNodeItem) or item is source_port.node:
            continue
        if item.boundingRect().contains(item.mapFromScene(scene_pos)):
            sub = item.subgraph()
            sub.setdefault("inputs", []).append({
                "port_type": source_port.port_type_id,
                "name": source_port.name,
                "required": True,
            })
            _rebuild_group_preserving_wires(canvas, item, sub)
            if len(item.inputs()) >= 2:
                canvas._create_connection(source_port, item.inputs()[-2])
            canvas._graph_mutated("group_port")
            return True
    return False


def handle_boundary_wire_drop(canvas, source_port: Port, scene_pos: QPointF) -> bool:
    """Auto-expose a Group Input or Output port when dropping a wire on its boundary."""
    if not getattr(canvas, "_group_stack", None):
        return False
    if source_port.kind == "input":
        in_item = _find_boundary(canvas, GROUP_INPUT_ID)
        if in_item is None or source_port.node is in_item:
            return False
        local_pos = in_item.mapFromScene(scene_pos)
        if not in_item.boundingRect().contains(local_pos):
            return False
        expose_inner_port(canvas, source_port)
        return True
    out_item = _find_boundary(canvas, GROUP_OUTPUT_ID)
    if out_item is None or source_port.node is out_item:
        return False
    local_pos = out_item.mapFromScene(scene_pos)
    if not out_item.boundingRect().contains(local_pos):
        return False
    selected = [
        n
        for n in canvas.selected_nodes()
        if not isinstance(n, _GroupBoundaryItem) and n.outputs()
    ]
    if source_port.node in selected and len(selected) >= 2:
        count = expose_selected_as_group_outputs(canvas, preferred_port=source_port)
        if count > 0:
            canvas.message_requested.emit(
                t("Exposed {n} port(s) as Group Output").format(n=count), "info"
            )
        return count > 0
    out_item._ports_meta.append({
        "port_type": source_port.port_type_id,
        "name": _exposed_output_name(source_port),
    })
    _rebuild_boundary_preserving_wires(canvas, out_item)
    if len(out_item.inputs()) >= 2:
        canvas._create_connection(source_port, out_item.inputs()[-2])
    return True


def show_boundary_port_menu(
    canvas, boundary: _GroupBoundaryItem, port: Port, global_pos
) -> None:
    """Context menu to rename or remove an exposed port on a boundary node."""
    menu = QMenu(canvas)
    batch_act = None
    if boundary.node_id() == GROUP_OUTPUT_ID:
        eligible = [
            n
            for n in canvas.selected_nodes()
            if not isinstance(n, _GroupBoundaryItem) and n.outputs()
        ]
        if eligible:
            batch_act = menu.addAction(
                t("Expose {n} selected node(s) as Group Output").format(n=len(eligible))
            )
            menu.addSeparator()
    rename_act = menu.addAction(t("Rename port..."))
    remove_act = menu.addAction(t("Remove exposed port"))
    chosen = menu.exec(global_pos)
    if chosen is batch_act and batch_act is not None:
        count = expose_selected_as_group_outputs(canvas)
        if count > 0:
            canvas.message_requested.emit(
                t("Exposed {n} port(s) as Group Output").format(n=count), "info"
            )
    elif chosen is rename_act:
        new_name, ok = QInputDialog.getText(
            canvas, t("Rename port"), t("Port name:"), text=port.name
        )
        if ok and new_name.strip():
            boundary.rename_exposed_port(port, new_name.strip())
            canvas._update_node_wires(boundary)
            canvas._graph_mutated("port_rename")
    elif chosen is remove_act:
        for conn in list(canvas._connections):
            if conn.source is port or conn.target is port:
                canvas._disconnect(conn)
        boundary.remove_exposed_port(port)
        canvas._update_node_wires(boundary)
        canvas._graph_mutated("port_remove")


def expose_selected_as_group_outputs(
    canvas, preferred_port: Port | None = None
) -> int:
    """Expose one output port per selected inner node onto GroupOutputNodeItem."""
    if not getattr(canvas, "_group_stack", None):
        return 0
    out_item = _find_boundary(canvas, GROUP_OUTPUT_ID)
    if out_item is None:
        return 0
    selected = sorted(
        (
            n
            for n in canvas.selected_nodes()
            if not isinstance(n, _GroupBoundaryItem) and n.outputs()
        ),
        key=lambda n: (n.pos().y(), n.pos().x()),
    )
    if not selected:
        return 0

    already_exposed = {
        conn.source
        for conn in canvas._connections
        if conn.target is not None and conn.target.node is out_item
    }
    ports_to_wire: list[Port] = []
    start_idx = len(out_item._ports_meta)
    for node in selected:
        if preferred_port is not None and node is preferred_port.node:
            out_port = preferred_port
        else:
            out_port = node.outputs()[0]
        if out_port in already_exposed:
            continue
        out_item._ports_meta.append({
            "port_type": out_port.port_type_id,
            "name": _exposed_output_name(out_port),
        })
        ports_to_wire.append(out_port)
    if not ports_to_wire:
        return 0

    _rebuild_boundary_preserving_wires(canvas, out_item)
    new_inputs = out_item.inputs()[start_idx : start_idx + len(ports_to_wire)]
    connected = 0
    for src_port, dst_port in zip(ports_to_wire, new_inputs, strict=False):
        canvas._create_connection(src_port, dst_port)
        connected += 1
    return connected


def expose_inner_port(canvas, port: Port) -> None:
    """Expose an inner node's port onto GroupInputNodeItem or GroupOutputNodeItem."""
    if not getattr(canvas, "_group_stack", None):
        return
    if port.kind == "input":
        if port.is_full():
            return
        boundary = _find_boundary(canvas, GROUP_INPUT_ID)
        if boundary is None:
            return
        meta_entry: dict = {
            "port_type": port.port_type_id,
            "name": port.name,
            "required": port.required,
        }
        if port.accepts:
            meta_entry["accepts"] = list(port.accepts)
        boundary._ports_meta.append(meta_entry)
        _rebuild_boundary_preserving_wires(canvas, boundary)
        canvas._create_connection(boundary.outputs()[-1], port)
    else:
        boundary = _find_boundary(canvas, GROUP_OUTPUT_ID)
        if boundary is None:
            return
        boundary._ports_meta.append({
            "port_type": port.port_type_id,
            "name": _exposed_output_name(port),
        })
        _rebuild_boundary_preserving_wires(canvas, boundary)
        canvas._create_connection(port, boundary.inputs()[-2])


def prepare_flattened_run(root_doc: dict) -> dict:
    """Flatten ``root_doc`` and extract scoped nodes/edges/configs/sources."""
    from lynceus.nodes._subgraph import GROUP_NODE_ID, flatten_project_doc
    from lynceus.nodes.ports import PortType, can_connect
    from lynceus.plugins.registry import manager
    from lynceus.processing.graph_scope import (
        collect_loader_sources,
        find_unselected_strategy_iids,
        scope_active_iids,
        wired_iids,
    )

    flat = flatten_project_doc(root_doc)
    entries = flat["nodes"]
    raw_edges = flat["edges"]

    def _norm_port(value: str) -> str:
        try:
            return PortType(value).value
        except ValueError:
            return value

    typed_edges = [
        (
            str(e["src"]),
            str(e["dst"]),
            _norm_port(str(e.get("out_type", ""))),
            _norm_port(str(e.get("in_type", ""))),
        )
        for e in sorted(raw_edges, key=lambda e: int(e.get("dst_in", 0)))
    ]

    # Collect muted flattened iids: directly muted nodes plus all descendants
    # of any muted Group node in the hierarchy.
    muted_group_iids: set[str] = set()

    def _collect_muted_groups(sub: dict, prefix: str) -> None:
        for raw_node in sub.get("nodes") or []:
            if str(raw_node.get("id", "")) != GROUP_NODE_ID:
                continue
            raw_iid = str(raw_node.get("iid") or raw_node.get("id", ""))
            full_iid = f"{prefix}::{raw_iid}" if prefix else raw_iid
            cfg = raw_node.get("config") or {}
            if isinstance(cfg, dict) and bool(cfg.get("muted", False)):
                muted_group_iids.add(full_iid)
            inner = cfg.get("subgraph") if isinstance(cfg, dict) else None
            if isinstance(inner, dict):
                _collect_muted_groups(inner, full_iid)

    _collect_muted_groups(root_doc, "")

    by_iid = {str(e.get("iid") or e.get("id", "")): e for e in entries}
    muted_iids: set[str] = set()
    for g_iid in muted_group_iids:
        muted_iids.update(flat["group_children"].get(g_iid, ()))
    for iid, entry in by_iid.items():
        cfg = entry.get("config") or {}
        if isinstance(cfg, dict) and bool(cfg.get("muted", False)):
            muted_iids.add(iid)

    if muted_iids:
        cur_edges = list(typed_edges)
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
        typed_edges = cur_edges

    wired = wired_iids(typed_edges)

    node_order: list[str] = []
    modules: dict[str, str] = {}
    pipeline_cfgs: dict[str, dict] = {}
    flat_fps: dict[str, str] = {}

    for iid, entry in by_iid.items():
        if iid in muted_iids:
            continue
        node_id = str(entry.get("id", ""))
        if not manager.contains(node_id):
            continue
        node_order.append(iid)
        modules[iid] = node_id
        cfg = entry.get("config") or {}
        if isinstance(cfg, dict):
            pipeline_cfgs[iid] = dict(cfg.get("pipeline") or {})
            flat_fps[iid] = str(cfg.get("file_path", "") or "")
        else:
            pipeline_cfgs[iid] = {}
            flat_fps[iid] = ""

    unselected_strategy: list[str] = []
    for iid in find_unselected_strategy_iids(
        node_order, modules, pipeline_cfgs, wired
    ):
        node_id = modules[iid]
        info = manager.node_info(node_id)
        unselected_strategy.append(info.name if info else node_id)

    active = scope_active_iids(
        node_order, modules, pipeline_cfgs, flat_fps, wired
    )
    scope_nodes = [(iid, modules[iid]) for iid in active]
    configs = {iid: pipeline_cfgs[iid] for iid in active if pipeline_cfgs[iid]}
    source_paths, empty_loaders, missing_files = collect_loader_sources(
        active, modules, pipeline_cfgs, flat_fps, wired
    )

    return {
        "nodes": scope_nodes,
        "edges": typed_edges,
        "configs": configs,
        "source_paths": source_paths,
        "group_children": flat["group_children"],
        "unselected_strategy": unselected_strategy,
        "missing_loader_file": bool(empty_loaders),
        "missing_file_path": missing_files[0] if missing_files else None,
    }


def aggregate_group_status(child_statuses: list[str]) -> str | None:
    """Compute aggregate status for a GroupNodeItem from its inner nodes."""
    if not child_statuses:
        return None
    if "error" in child_statuses:
        return "error"
    if "processing" in child_statuses:
        return "processing"
    if all(s == "cached" for s in child_statuses):
        return "cached"
    if all(s in ("done", "cached") for s in child_statuses):
        return "done"
    return None


def collect_flattened_node_labels(
    canvas, failed_nodes: set[str] | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(node_info, custom_labels)`` covering root and grouped nodes.

    Flattened group children use ``<group_iid>::<inner_iid>`` keys matching
    :func:`flatten_project_doc`. Each grouped node receives a readable
    ``"<Group> › <Node>"`` label so the product gallery never falls back to raw
    instance IDs.
    """
    from lynceus.plugins.registry import manager

    failed = failed_nodes or set()
    node_info: dict[str, str] = {}
    custom_labels: dict[str, str] = {}

    def _walk_subgraph(sub: dict, prefix: str, chain: list[str]) -> None:
        for entry in sub.get("nodes", []):
            if not isinstance(entry, dict):
                continue
            inner_iid = str(entry.get("iid") or entry.get("id", ""))
            node_id = str(entry.get("id", ""))
            if not inner_iid:
                continue
            flat_iid = f"{prefix}::{inner_iid}"
            cfg = entry.get("config") or {}
            raw_label = str(entry.get("label", "") or "") or (
                str(cfg.get("label", "") or "") if isinstance(cfg, dict) else ""
            )

            if node_id == GROUP_NODE_ID:
                sub_doc = cfg.get("subgraph") if isinstance(cfg, dict) else None
                grp_name = raw_label or t("Group")
                if isinstance(sub_doc, dict):
                    _walk_subgraph(sub_doc, flat_iid, [*chain, grp_name])
                continue

            if flat_iid in failed:
                continue
            info = manager.node_info(node_id)
            en_name = info.name if info is not None else node_id
            node_info[flat_iid] = en_name
            display = raw_label or t(en_name)
            custom_labels[flat_iid] = " \u203a ".join([*chain, display])

    if getattr(canvas, "_group_stack", None):
        root_doc = build_root_document(canvas)
        for entry in root_doc.get("nodes", []):
            if not isinstance(entry, dict):
                continue
            iid = str(entry.get("iid") or entry.get("id", ""))
            node_id = str(entry.get("id", ""))
            if not iid:
                continue
            cfg = entry.get("config") or {}
            raw_label = str(entry.get("label", "") or "") or (
                str(cfg.get("label", "") or "") if isinstance(cfg, dict) else ""
            )
            if node_id == GROUP_NODE_ID:
                sub_doc = cfg.get("subgraph") if isinstance(cfg, dict) else None
                grp_name = raw_label or t("Group")
                if isinstance(sub_doc, dict):
                    _walk_subgraph(sub_doc, iid, [grp_name])
                continue
            if iid not in failed:
                info = manager.node_info(node_id)
                node_info[iid] = info.name if info is not None else node_id
            if raw_label:
                custom_labels[iid] = raw_label
        return node_info, custom_labels

    for item in canvas._node_items:
        if isinstance(item, GroupNodeItem):
            grp_name = item.label() or t(item.node_name_en())
            _walk_subgraph(item.subgraph(), item.iid, [grp_name])
            continue
        if item.iid not in failed:
            node_info[item.iid] = item.node_name_en()
        lbl = item.label()
        if lbl:
            custom_labels[item.iid] = lbl

    return node_info, custom_labels
