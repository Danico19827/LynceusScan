# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Graph serialization, restoration, and subgraph materialization helpers for NodeCanvasView."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF

from lynceus.plugins.locale import t

if TYPE_CHECKING:
    from lynceus.ui.nodes.node_item import NodeItem


def serialize_graph(canvas) -> dict:
    """Serialize the live canvas graph as a project document."""
    nodes = [
        {
            "iid": item.iid,
            "id": item.node_id(),
            "x": item.pos().x(),
            "y": item.pos().y(),
            "label": item.label(),
            "config": item.capture_config(),
        }
        for item in canvas._node_items
    ]
    edges = []
    for c in canvas._connections:
        src_item = c.source.node
        dst_item = c.target.node
        entry = {
            "src": src_item.iid,
            "src_out": src_item.outputs().index(c.source),
            "dst": dst_item.iid,
            "dst_in": dst_item.inputs().index(c.target),
            "out_type": c.source.port_type_id,
            "in_type": c.target.port_type_id,
        }
        if getattr(c, "waypoints", None):
            entry["waypoints"] = [[round(p.x(), 2), round(p.y(), 2)] for p in c.waypoints]
        edges.append(entry)
    notes = [
        note.to_dict()
        for note in getattr(canvas, "_note_items", ())
    ]
    center = canvas.mapToScene(canvas.viewport().rect().center())
    doc: dict = {
        "nodes": nodes,
        "edges": edges,
        "view": {
            "scale": canvas.transform().m11(),
            "cx": center.x(),
            "cy": center.y(),
        },
    }
    if notes:
        doc["notes"] = notes
    return doc


def _restore_node_entry(
    canvas,
    entry: dict,
    items_by_iid: dict[str, NodeItem],
    items_by_module: dict[str, list[NodeItem]],
    warnings: list[str],
) -> None:
    """Instantiate and configure one serialized node entry on the canvas."""
    node_id = entry["id"]
    try:
        item = canvas.add_node(node_id)
    except Exception as exc:
        warnings.append(
            t("Node skipped ({node_id}): {exc}").format(node_id=node_id, exc=exc)
        )
        return
    saved_iid = entry.get("iid")
    if isinstance(saved_iid, str) and saved_iid:
        if hasattr(canvas, "_item_by_iid"):
            canvas._item_by_iid.pop(item.iid, None)
            canvas._item_by_iid[saved_iid] = item
        item.iid = saved_iid
    items_by_iid.setdefault(item.iid, item)
    items_by_module.setdefault(node_id, []).append(item)
    try:
        item.setPos(float(entry.get("x", 0)), float(entry.get("y", 0)))
    except (TypeError, ValueError):
        pass
    try:
        entry_label = entry.get("label")
        if isinstance(entry_label, str):
            item.set_label(entry_label)
        config = entry.get("config")
        if isinstance(config, dict):
            item.apply_config(config)
    except Exception as exc:
        warnings.append(
            t("Node kept with defaults ({node_id}): {exc}").format(
                node_id=node_id, exc=exc
            )
        )


def _resolve_edge_endpoint(
    ref,
    items_by_iid: dict[str, NodeItem],
    items_by_module: dict[str, list[NodeItem]],
):
    """Resolve an edge endpoint by iid (v2) or by module id (legacy v1)."""
    if ref in items_by_iid:
        return items_by_iid[ref], None
    candidates = items_by_module.get(ref, [])
    if not candidates:
        return None, t("edge endpoint not resolvable: {ref}").format(ref=ref)
    warning = (
        t("legacy edge matched by node type ({ref})").format(ref=ref)
        if len(candidates) > 1
        else None
    )
    return candidates[0], warning


def _restore_edge_entry(
    canvas,
    edge: dict,
    items_by_iid: dict[str, NodeItem],
    items_by_module: dict[str, list[NodeItem]],
    warnings: list[str],
) -> None:
    """Validate and reconnect one serialized edge entry on the canvas."""
    src_ref, dst_ref = edge.get("src"), edge.get("dst")
    label = f"{src_ref} -> {dst_ref}"
    src_node, w1 = _resolve_edge_endpoint(src_ref, items_by_iid, items_by_module)
    dst_node, w2 = _resolve_edge_endpoint(dst_ref, items_by_iid, items_by_module)
    for warn in (w1, w2):
        if warn:
            warnings.append(warn)
    if src_node is None or dst_node is None:
        warnings.append(t("Edge skipped: {label}").format(label=label))
        return
    in_i = edge.get("dst_in", 0)
    if isinstance(in_i, int) and in_i >= 0:
        dst_node.ensure_dynamic_input_index(in_i)
    outs, ins = src_node.outputs(), dst_node.inputs()
    out_i = edge.get("src_out", 0)
    if (
        not isinstance(out_i, int)
        or not isinstance(in_i, int)
        or not (0 <= out_i < len(outs) and 0 <= in_i < len(ins))
    ):
        warnings.append(
            t("Edge skipped (bad port index): {label}").format(label=label)
        )
        return
    if not outs[out_i].can_connect_to(ins[in_i]):
        warnings.append(
            t("Edge skipped (incompatible types): {label}").format(label=label)
        )
        return
    if ins[in_i].is_full():
        warnings.append(
            t("Edge skipped (input already connected): {label}").format(label=label)
        )
        return
    before_n = len(canvas._connections)
    canvas._create_connection(outs[out_i], ins[in_i])
    raw_wps = edge.get("waypoints")
    if isinstance(raw_wps, list) and raw_wps and len(canvas._connections) > before_n:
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


def _restore_view_state(canvas, view, min_zoom: float, max_zoom: float) -> None:
    """Apply saved zoom and center coordinates to the canvas view."""
    if not isinstance(view, dict) or not view:
        return
    try:
        scale = float(view.get("scale", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    scale = max(min_zoom, min(max_zoom, scale))
    try:
        cx = float(view.get("cx", 0))
        cy = float(view.get("cy", 0))
    except (TypeError, ValueError):
        cx = cy = 0.0
    canvas.resetTransform()
    canvas.scale(scale, scale)
    canvas.centerOn(cx, cy)
    canvas.zoomChanged.emit(canvas.transform().m11())
    if hasattr(canvas, "_pending_view"):
        canvas._pending_view = (
            None if canvas.isVisible() else (scale, cx, cy)
        )


def _toposort_edges(edges: list) -> list:
    """Order serialized edges upstream-to-downstream so generic types specialize in order."""
    from collections import deque

    if len(edges) <= 1:
        return list(edges)
    indeg: dict = {}
    out_adj: dict = {}
    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            continue
        s, d = edge.get("src"), edge.get("dst")
        indeg.setdefault(s, 0)
        indeg.setdefault(d, 0)
        if s != d:
            indeg[d] += 1
        out_adj.setdefault(s, []).append((idx, edge, d))

    queue = deque(node for node, deg in indeg.items() if deg == 0)
    ordered: list = []
    seen_idx: set[int] = set()
    while queue:
        u = queue.popleft()
        for idx, edge, v in out_adj.get(u, ()):
            if idx not in seen_idx:
                seen_idx.add(idx)
                ordered.append(edge)
            if v != u:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
    for idx, edge in enumerate(edges):
        if idx not in seen_idx:
            ordered.append(edge)
    return ordered


def restore_graph(
    canvas, data: dict, *, min_zoom: float, max_zoom: float
) -> list[str]:
    """Rebuild the canvas graph from an already-validated project document."""
    warnings: list[str] = []
    canvas.clear_graph()
    canvas._restoring = True
    items_by_iid: dict[str, NodeItem] = {}
    items_by_module: dict[str, list[NodeItem]] = {}
    for entry in data.get("nodes", []):
        _restore_node_entry(
            canvas, entry, items_by_iid, items_by_module, warnings
        )
    for edge in _toposort_edges(data.get("edges", [])):
        _restore_edge_entry(
            canvas, edge, items_by_iid, items_by_module, warnings
        )
    raw_notes = data.get("notes")
    if isinstance(raw_notes, list) and hasattr(canvas, "restore_note_entry"):
        for entry in raw_notes:
            if isinstance(entry, dict):
                try:
                    canvas.restore_note_entry(entry)
                except Exception as exc:
                    warnings.append(
                        t("Note skipped: {exc}").format(exc=exc)
                    )
    _restore_view_state(canvas, data.get("view"), min_zoom, max_zoom)
    canvas._restoring = False
    canvas._selected_item = None
    canvas._syncing_selection = True
    try:
        for other in canvas._node_items:
            other.set_selected(False)
    finally:
        canvas._syncing_selection = False
    canvas._sync_inspector_to_scene()
    return warnings


def create_doc_edge(canvas, edge: dict, old_to_new: dict) -> None:
    """Re-create one internal edge across a remapped node set."""
    src = old_to_new.get(edge.get("src"))
    dst = old_to_new.get(edge.get("dst"))
    if src is None or dst is None:
        return
    out_i, in_i = edge.get("src_out"), edge.get("dst_in")
    if not isinstance(out_i, int) or not isinstance(in_i, int):
        return
    if in_i >= 0:
        dst.ensure_dynamic_input_index(in_i)
    outs, ins = src.outputs(), dst.inputs()
    if not (0 <= out_i < len(outs) and 0 <= in_i < len(ins)):
        return
    if not outs[out_i].can_connect_to(ins[in_i]) or ins[in_i].is_full():
        return
    before_n = len(canvas._connections)
    canvas._create_connection(outs[out_i], ins[in_i])
    raw_wps = edge.get("waypoints")
    if isinstance(raw_wps, list) and raw_wps and len(canvas._connections) > before_n:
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


def materialize_subgraph(
    canvas, nodes_doc: list, edges_doc: list, offset: QPointF
) -> tuple[list[NodeItem], dict[str, NodeItem]]:
    """Instantiate a subgraph with fresh ids (paste/duplicate core)."""
    old_to_new: dict[str, NodeItem] = {}
    new_items: list[NodeItem] = []
    if not nodes_doc:
        return new_items, old_to_new
    canvas._restoring = True
    try:
        for entry in nodes_doc:
            node_id = entry.get("id")
            if not isinstance(node_id, str):
                continue
            try:
                item = canvas.add_node(node_id)
            except Exception:
                continue
            old_iid = entry.get("iid")
            item.iid = uuid.uuid4().hex[:8]
            try:
                item.setPos(
                    canvas.snap_point(
                        QPointF(
                            float(entry.get("x", 0)), float(entry.get("y", 0))
                        )
                        + offset
                    )
                )
            except (TypeError, ValueError):
                pass
            label = entry.get("label")
            if isinstance(label, str) and label:
                item.set_label(label)
            config = entry.get("config")
            if isinstance(config, dict):
                item.apply_config(config)
            if isinstance(old_iid, str):
                old_to_new[old_iid] = item
            new_items.append(item)
        for edge in _toposort_edges(edges_doc):
            create_doc_edge(canvas, edge, old_to_new)
    finally:
        canvas._restoring = False
    if new_items:
        canvas._syncing_selection = True
        try:
            for item in canvas._node_items:
                item.set_selected(item in new_items)
        finally:
            canvas._syncing_selection = False
        canvas._sync_inspector_to_scene()
    canvas._graph_mutated("paste")
    return new_items, old_to_new


def rewire_boundary(canvas, boundary: list, old_to_new: dict) -> None:
    """Re-create boundary edges of a duplicated selection."""
    live = {item.iid: item for item in canvas._node_items}
    for edge in boundary:
        out_i = edge.get("src_out")
        in_i = edge.get("dst_in")
        if not isinstance(out_i, int) or not isinstance(in_i, int):
            continue
        if edge.get("src_selected") and edge.get("dst_selected"):
            continue
        if not edge.get("src_selected") and not edge.get("dst_selected"):
            continue
        if edge.get("dst_selected"):
            src_item = live.get(edge.get("src"))
            dst_item = old_to_new.get(edge.get("dst"))
            if src_item is None or dst_item is None:
                continue
            outs, ins = src_item.outputs(), dst_item.inputs()
            if not (0 <= out_i < len(outs)) or not (0 <= in_i < len(ins)):
                continue
            if not ins[in_i].is_full() and outs[out_i].can_connect_to(ins[in_i]):
                canvas._create_connection(outs[out_i], ins[in_i])
            continue
        src_item = old_to_new.get(edge.get("src"))
        dst_item = live.get(edge.get("dst"))
        if src_item is None or dst_item is None:
            continue
        outs = src_item.outputs()
        if not (0 <= out_i < len(outs)):
            continue
        in_type = edge.get("in_type")
        for port in dst_item.inputs():
            if port.port_type_id != in_type or port.is_full():
                continue
            if port.group_conflict() is not None:
                continue
            if outs[out_i].can_connect_to(port):
                canvas._create_connection(outs[out_i], port)
                break
