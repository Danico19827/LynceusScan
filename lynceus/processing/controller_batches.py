# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tile-batch and segmentation helpers for the pipeline controller."""

from __future__ import annotations

import hashlib
from typing import NamedTuple

from lynceus.processing.steps import (
    _port_id,
    discover_node_capabilities,
    effective_node_caps,
    prune_nodes,
)


class _DeferredPlan(NamedTuple):
    """Return container for the deferred-and-signatures phase."""

    iids: list
    edges: list
    deferred: set
    segment_iids_run: list
    segment_edges_run: list
    providers_by_port: dict
    seg_sig: str


def _resolve_segment_cap(
    configs: dict | None, loader_iid: str, *, modules: dict
) -> int:
    """Resolve the loader's ``max_points_per_part`` cap."""
    cfg = configs.get(loader_iid, {}) if configs else {}
    cap = cfg.get("max_points_per_part")
    if cap:
        return int(cap)
    schema = discover_node_capabilities(
        modules.get(loader_iid, loader_iid)
    ).get("config_schema", {})
    return int(schema.get("max_points_per_part", {}).get("default", 0))


def _resolve_merge_segments(
    configs: dict | None, tiling_triggers: list, *, modules: dict
) -> bool:
    """Whether segment batches merge into one final product."""
    flags = []
    for lid in tiling_triggers or ():
        cfg = configs.get(lid, {}) if configs else {}
        if "merge_segments" in cfg:
            flags.append(bool(cfg["merge_segments"]))
            continue
        schema = discover_node_capabilities(
            modules.get(lid, lid)
        ).get("config_schema", {})
        flags.append(True)
        for group in schema.get("groups", ()):
            for param in group.get("params", ()):
                if param.get("key") == "merge_segments":
                    flags[-1] = bool(param.get("default", True))
    return all(flags) if flags else True


def _build_batches(tiles: list[dict], max_points_per_part=0) -> list[list[dict]]:
    """Group tiles into sequential batches not exceeding ``max_points_per_part``."""
    cap = int(max_points_per_part or 0)
    if cap <= 0:
        return [list(tiles)]
    ordered = sorted(
        tiles,
        key=lambda t: (
            t.get("row", 0),
            t.get("col", 0),
            t.get("sub_row", 0),
            t.get("sub_col", 0),
        ),
    )
    batches: list[list[dict]] = []
    current: list[dict] = []
    count = 0
    for tile in ordered:
        n = int(tile.get("point_count") or 0)
        if current and count + n > cap:
            batches.append(current)
            current, count = [], 0
        current.append(tile)
        count += n
    if current:
        batches.append(current)
    return batches


def _oversized_batches(
    segments: list[list[dict]], max_points_per_part
) -> list[tuple[int, int]]:
    """Batches whose point total still exceeds the cap."""
    cap = int(max_points_per_part or 0)
    oversized: list[tuple[int, int]] = []
    for batch_tiles in segments:
        points = sum(int(t.get("point_count") or 0) for t in batch_tiles)
        if points > cap:
            oversized.append((len(batch_tiles), points))
    return oversized


def _deferred_nodes(
    iids: list[str],
    edges: list,
    configs: dict | None = None,
    *,
    modules: dict,
) -> set[str]:
    """Nodes deferred to the final consolidation session."""
    seed = {
        iid
        for iid in iids
        if effective_node_caps(
            modules.get(iid, iid), (configs or {}).get(iid)
        ).get("consolidator")
    }
    if not seed:
        return set()
    deferred = set(seed)
    pending = list(seed)
    while pending:
        src = pending.pop()
        for s, dst, _out, _in in edges:
            if s == src and dst not in deferred:
                deferred.add(dst)
                pending.append(dst)
    return deferred


def _batch_scope(batch_tiles: list[dict], batch_index: int) -> str:
    """Stable per-batch fingerprint scope (index + exact tile content)."""
    tile_ids = "\n".join(sorted(t["tile_id"] for t in batch_tiles))
    return f"seg{batch_index:04d}:{hashlib.sha1(tile_ids.encode()).hexdigest()[:12]}"


def _prune_independent_segments(
    iids: list,
    edges: list,
    configs: dict,
    tiling_triggers: list,
    cb,
    *,
    modules: dict,
    node_caps,
    node_display_name,
) -> tuple[list, list]:
    if not _resolve_merge_segments(configs, tiling_triggers, modules=modules):
        skipped = {
            iid for iid in iids if node_caps(iid, configs).get("consolidator")
        }
        if skipped:
            if cb.on_message:
                names = sorted(node_display_name(i) for i in skipped)
                cb.on_message(
                    "Independent segments: skipping Consolidate "
                    f"node(s) {', '.join(names)}; segment products "
                    "stay separate with no final merge.",
                    "warning",
                )
            iids, edges = prune_nodes(iids, edges, skipped)
    return iids, edges


def _deferred_segments(
    iids: list,
    edges: list,
    configs: dict,
    *,
    modules: dict,
) -> tuple[set, list, list]:
    deferred = _deferred_nodes(iids, edges, configs, modules=modules)
    segment_iids_run = [i for i in iids if i not in deferred]
    segment_edges_run = [
        e for e in edges if e[0] not in deferred and e[1] not in deferred
    ]
    return deferred, segment_iids_run, segment_edges_run


def _segment_provider_maps(edges: list, deferred: set) -> dict[str, dict[str, list[str]]]:
    providers_by_port: dict[str, dict[str, list[str]]] = {}
    if deferred:
        for s, d, out, _in in edges:
            if d in deferred and s not in deferred:
                port_id = _port_id(out)
                providers_by_port.setdefault(d, {}).setdefault(
                    port_id, []
                ).append(s)
    return providers_by_port


def _segment_signature(
    segment_iids_run: list,
    segment_edges_run: list,
    configs: dict,
    batches: list,
    deferred: set,
    *,
    node_fingerprints,
    run_source_fps,
) -> str:
    if not deferred:
        return ""
    seg_sig_parts = []
    for batch_index, (_batch_dir, batch_tiles) in enumerate(batches):
        scope = _batch_scope(batch_tiles, batch_index)
        seg_fps = node_fingerprints(
            segment_iids_run,
            segment_edges_run,
            configs,
            run_source_fps,
            scope=scope,
        )
        seg_sig_parts.append(
            scope + "|" + "|".join(seg_fps[i] for i in segment_iids_run)
        )
    return hashlib.sha1("\n".join(seg_sig_parts).encode()).hexdigest()[:16]


def _plan_deferred(
    iids: list,
    edges: list,
    configs: dict,
    tiling_triggers: list,
    batches: list,
    cb,
    *,
    modules: dict,
    node_caps,
    node_display_name,
    node_fingerprints,
    run_source_fps,
) -> _DeferredPlan:
    iids, edges = _prune_independent_segments(
        iids,
        edges,
        configs,
        tiling_triggers,
        cb,
        modules=modules,
        node_caps=node_caps,
        node_display_name=node_display_name,
    )
    deferred, segment_iids_run, segment_edges_run = _deferred_segments(
        iids, edges, configs, modules=modules
    )
    providers_by_port = _segment_provider_maps(edges, deferred)
    seg_sig = _segment_signature(
        segment_iids_run,
        segment_edges_run,
        configs,
        batches,
        deferred,
        node_fingerprints=node_fingerprints,
        run_source_fps=run_source_fps,
    )
    return _DeferredPlan(
        iids,
        edges,
        deferred,
        segment_iids_run,
        segment_edges_run,
        providers_by_port,
        seg_sig,
    )
