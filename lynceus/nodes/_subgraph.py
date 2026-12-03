# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Qt-free subgraph normalization, node collection, and flattening."""

from __future__ import annotations

import copy
from typing import Any

from lynceus.nodes.flow.group import (
    GROUP_INPUT_ID,
    GROUP_NODE_ID,
    GROUP_OUTPUT_ID,
)


def is_group_node_id(node_id: Any) -> bool:
    return node_id == GROUP_NODE_ID


def is_boundary_node_id(node_id: Any) -> bool:
    return node_id in (GROUP_INPUT_ID, GROUP_OUTPUT_ID)


def default_subgraph() -> dict:
    """Return an empty, normalized subgraph payload."""
    return {
        "inputs": [],
        "outputs": [],
        "nodes": [],
        "edges": [],
        "input_pos": [-300.0, 0.0],
        "output_pos": [300.0, 0.0],
    }


def normalize_subgraph(raw: Any) -> dict:
    """Normalize a raw subgraph dict into a safe canonical shape."""
    base = default_subgraph()
    if not isinstance(raw, dict):
        return base
    for key in ("inputs", "outputs", "nodes", "edges"):
        val = raw.get(key)
        if isinstance(val, list):
            base[key] = copy.deepcopy(val)
    for pos_key in ("input_pos", "output_pos"):
        pos = raw.get(pos_key)
        if isinstance(pos, (list, tuple)) and len(pos) == 2:
            try:
                base[pos_key] = [float(pos[0]), float(pos[1])]
            except (TypeError, ValueError):
                pass
    if isinstance(raw.get("view"), dict):
        base["view"] = copy.deepcopy(raw["view"])
    return base


def get_entry_subgraph(entry: dict) -> dict:
    """Extract normalized subgraph from a serialized node entry."""
    cfg = entry.get("config")
    if isinstance(cfg, dict):
        return normalize_subgraph(cfg.get("subgraph"))
    return default_subgraph()


def collect_all_node_ids(doc: dict) -> set[str]:
    """Recursively collect all real node IDs in a project document."""
    ids: set[str] = set()
    for entry in doc.get("nodes", []) or []:
        if not isinstance(entry, dict):
            continue
        nid = entry.get("id")
        if not isinstance(nid, str) or not nid or is_boundary_node_id(nid):
            continue
        ids.add(nid)
        if is_group_node_id(nid):
            sub = get_entry_subgraph(entry)
            ids.update(collect_all_node_ids(sub))
    return ids


def _entry_iid(entry: dict) -> str:
    return str(entry.get("iid") or entry.get("id") or "")


def _edge_src_index(edge: dict) -> int | None:
    val = edge.get("src_out")
    return int(val) if isinstance(val, int) else None


def _edge_dst_index(edge: dict) -> int | None:
    val = edge.get("dst_in")
    return int(val) if isinstance(val, int) else None


def _match_boundary_targets(
    edges: list[dict],
    boundary_iid: str,
    port_index: int | None,
    port_type: str,
) -> list[dict]:
    """Find inner edges leaving ``__group_input__`` matching port_index/type."""
    exact = [
        e for e in edges
        if e.get("src") == boundary_iid
        and port_index is not None
        and _edge_src_index(e) == port_index
    ]
    if exact:
        return exact
    return [
        e for e in edges
        if e.get("src") == boundary_iid
        and (e.get("out_type") == port_type or not port_type)
    ]


def _match_boundary_source(
    edges: list[dict],
    boundary_iid: str,
    port_index: int | None,
    port_type: str,
) -> dict | None:
    """Find the inner edge entering ``__group_output__`` matching port_index/type."""
    if port_index is not None:
        for e in edges:
            if e.get("dst") == boundary_iid and _edge_dst_index(e) == port_index:
                return e
    for e in edges:
        if e.get("dst") == boundary_iid and (
            e.get("in_type") == port_type or not port_type
        ):
            return e
    return None


def flatten_project_doc(doc: dict) -> dict:
    """Recursively flatten all Group nodes in a project document.

    Returns a dict with:
    - ``nodes``: flattened list of node dicts (no group/boundary nodes)
    - ``edges``: flattened list of edge dicts
    - ``group_children``: ``{top_group_iid: [flat_child_iid, ...]}``
    """
    raw_nodes = list(doc.get("nodes", []) or [])
    raw_edges = list(doc.get("edges", []) or [])

    flat_nodes: list[dict] = []
    group_children: dict[str, list[str]] = {}
    # Maps group_iid -> flattened subgraph {"nodes", "edges"}
    expanded_groups: dict[str, dict] = {}

    for entry in raw_nodes:
        if not isinstance(entry, dict):
            continue
        nid = str(entry.get("id", ""))
        if is_boundary_node_id(nid):
            continue
        iid = _entry_iid(entry)
        if not is_group_node_id(nid):
            flat_nodes.append(copy.deepcopy(entry))
            continue

        sub = get_entry_subgraph(entry)
        sub_flat = flatten_project_doc(sub)
        prefix = f"{iid}::"
        child_iids: list[str] = []
        for child in sub_flat["nodes"]:
            c_copy = copy.deepcopy(child)
            c_iid = prefix + _entry_iid(c_copy)
            c_copy["iid"] = c_iid
            flat_nodes.append(c_copy)
            child_iids.append(c_iid)

        prefixed_edges: list[dict] = []
        for edge in sub_flat["edges"]:
            e_copy = copy.deepcopy(edge)
            if e_copy.get("src") != GROUP_INPUT_ID:
                e_copy["src"] = prefix + str(e_copy.get("src", ""))
            if e_copy.get("dst") != GROUP_OUTPUT_ID:
                e_copy["dst"] = prefix + str(e_copy.get("dst", ""))
            prefixed_edges.append(e_copy)

        group_children[iid] = child_iids
        for nested_gid, nested_children in sub_flat["group_children"].items():
            group_children[prefix + nested_gid] = [
                prefix + c for c in nested_children
            ]

        expanded_groups[iid] = {
            "nodes": child_iids,
            "edges": prefixed_edges,
        }

    # Start with all internal edges (excluding boundary-connected ones, which
    # are rewired through external edges below).
    rebuilt_edges: list[dict] = []
    for gdata in expanded_groups.values():
        for e in gdata["edges"]:
            if e.get("src") == GROUP_INPUT_ID or e.get("dst") == GROUP_OUTPUT_ID:
                continue
            rebuilt_edges.append(e)

    # Rewire outer edges, resolving chains through group boundaries (including
    # pass-throughs where GroupInput -> GroupOutput directly).
    def _resolve_incoming_targets(
        group_iid: str,
        dst_in: int | None,
        in_type: str,
    ) -> list[tuple[str, int | None, str]]:
        gdata = expanded_groups[group_iid]
        matches = _match_boundary_targets(
            gdata["edges"], GROUP_INPUT_ID, dst_in, in_type
        )
        targets: list[tuple[str, int | None, str]] = []
        for m in matches:
            targets.append((
                str(m.get("dst", "")),
                _edge_dst_index(m),
                str(m.get("in_type", in_type)),
            ))
        return targets

    def _resolve_outgoing_source(
        group_iid: str,
        src_out: int | None,
        out_type: str,
        visited: set[tuple[str, int | None]] | None = None,
    ) -> tuple[str, int | None, str] | None:
        visited = visited or set()
        key = (group_iid, src_out)
        if key in visited:
            return None
        visited.add(key)
        gdata = expanded_groups[group_iid]
        inner = _match_boundary_source(
            gdata["edges"], GROUP_OUTPUT_ID, src_out, out_type
        )
        if inner is None:
            return None
        inner_src = str(inner.get("src", ""))
        if inner_src == GROUP_INPUT_ID:
            # Pass-through inside group: trace external wire feeding that input
            pass_idx = _edge_src_index(inner)
            pass_type = str(inner.get("out_type", out_type))
            for ext in raw_edges:
                if ext.get("dst") == group_iid and (
                    pass_index_match(ext, pass_idx, pass_type)
                ):
                    ext_src = str(ext.get("src", ""))
                    if ext_src in expanded_groups:
                        return _resolve_outgoing_source(
                            ext_src,
                            _edge_src_index(ext),
                            str(ext.get("out_type", pass_type)),
                            visited,
                        )
                    return (
                        ext_src,
                        _edge_src_index(ext),
                        str(ext.get("out_type", pass_type)),
                    )
            return None
        return (
            inner_src,
            _edge_src_index(inner),
            str(inner.get("out_type", out_type)),
        )

    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("src", ""))
        dst = str(edge.get("dst", ""))
        src_out = _edge_src_index(edge)
        dst_in = _edge_dst_index(edge)
        out_type = str(edge.get("out_type", ""))
        in_type = str(edge.get("in_type", ""))

        if src in expanded_groups:
            resolved_src = _resolve_outgoing_source(src, src_out, out_type)
            if resolved_src is None:
                continue
            r_src, r_src_out, r_out_type = resolved_src
        else:
            r_src, r_src_out, r_out_type = src, src_out, out_type

        if dst in expanded_groups:
            for t_dst, t_dst_in, t_in_type in _resolve_incoming_targets(
                dst, dst_in, in_type
            ):
                if t_dst == GROUP_OUTPUT_ID:
                    continue
                new_edge: dict[str, Any] = {
                    "src": r_src,
                    "dst": t_dst,
                    "out_type": r_out_type,
                    "in_type": t_in_type,
                }
                if r_src_out is not None:
                    new_edge["src_out"] = r_src_out
                if t_dst_in is not None:
                    new_edge["dst_in"] = t_dst_in
                rebuilt_edges.append(new_edge)
        else:
            new_edge = {
                "src": r_src,
                "dst": dst,
                "out_type": r_out_type,
                "in_type": in_type,
            }
            if r_src_out is not None:
                new_edge["src_out"] = r_src_out
            if dst_in is not None:
                new_edge["dst_in"] = dst_in
            rebuilt_edges.append(new_edge)

    return {
        "nodes": flat_nodes,
        "edges": rebuilt_edges,
        "group_children": group_children,
    }


def pass_index_match(edge: dict, port_idx: int | None, port_type: str) -> bool:
    if port_idx is not None and _edge_dst_index(edge) is not None:
        return _edge_dst_index(edge) == port_idx
    return str(edge.get("in_type", "")) == port_type
