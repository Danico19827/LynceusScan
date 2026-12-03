# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Qt-free pipeline graph scoping and pre-run validation helpers.

Shared between the headless CLI (``lynceus.cli``) and the GUI canvas so
orphan filtering, strategy checks, and file-input resolution follow a
single domain contract.
"""

from __future__ import annotations

from pathlib import Path

LOAD_MODULE = "lynceus.nodes.lidar.source.load_las_laz"


def wired_iids(edges: list) -> set[str]:
    """Return all node instance IDs touched by at least one edge."""
    wired: set[str] = set()
    for edge in edges:
        if len(edge) >= 2:
            wired.add(edge[0])
            wired.add(edge[1])
    return wired


wired_node_ids = wired_iids


def is_strategy_family(module_id: str) -> bool:
    """True when ``module_id`` is a strategy-bearing node family."""
    from lynceus.plugins.registry import manager

    try:
        return bool(manager.list_variants(module_id))
    except Exception:
        return False


def effective_specs_for(module_id: str, config: dict | None) -> dict:
    """Return effective PROCESSING_SPECS for an instance (never raises)."""
    from lynceus.nodes._variants import effective_specs

    try:
        specs = effective_specs(module_id, config or {})
    except Exception:
        return {}
    return specs if isinstance(specs, dict) else {}


def instance_ports(module_id: str, config: dict | None):
    """Per-instance ``(inputs, outputs)`` ports, mirroring the engine gate."""
    from lynceus.nodes._variants import resolved_ports
    from lynceus.plugins.registry import manager

    try:
        return resolved_ports(module_id, config or {})
    except Exception:
        pass
    try:
        return manager.load_ports(module_id)
    except Exception:
        return ((object(),), ())


def file_input_key(module_id: str, pipeline: dict | None) -> str:
    """Config key holding this input's file (``""`` when not file-backed)."""
    if module_id == LOAD_MODULE:
        return "file_path"
    fkey = effective_specs_for(module_id, pipeline).get("input_file_key")
    return str(fkey or "")


def _path_present(raw: object) -> bool:
    if not raw:
        return False
    p = Path(str(raw))
    return p.is_file() or (p.is_dir() and p.suffix.lower() in {".gdb", ".safe"})


def orphan_input_empty(
    module_id: str,
    pipeline: dict | None,
    flat_file_path: str = "",
) -> bool:
    """True when an unwired file-backed or strategy node has nothing usable."""
    cfg = pipeline or {}
    if is_strategy_family(module_id) and not str(
        cfg.get("strategy", "") or ""
    ).strip():
        return True
    fkey = effective_specs_for(module_id, cfg).get("input_file_key")
    if fkey:
        path = cfg.get(fkey) or flat_file_path
        return not _path_present(path)
    if module_id == LOAD_MODULE:
        return not flat_file_path or not Path(str(flat_file_path)).is_file()
    return False


def scope_active_iids(
    node_order: list[str],
    modules: dict[str, str],
    pipeline_cfgs: dict[str, dict],
    flat_fps: dict[str, str],
    wired: set[str],
) -> list[str]:
    """Return participating node instance IDs in graph order (wired + usable orphans)."""
    active: list[str] = []
    for iid in node_order:
        if iid in wired:
            active.append(iid)
            continue
        module_id = modules[iid]
        cfg = pipeline_cfgs.get(iid)
        inputs, _outputs = instance_ports(module_id, cfg)
        if inputs:
            continue
        if orphan_input_empty(module_id, cfg, flat_fps.get(iid, "")):
            continue
        active.append(iid)
    return active


def find_unselected_strategy_iids(
    node_order: list[str],
    modules: dict[str, str],
    pipeline_cfgs: dict[str, dict],
    wired: set[str],
) -> list[str]:
    """Return wired strategy-family node instance IDs lacking a chosen strategy."""
    return [
        iid
        for iid in node_order
        if iid in wired
        and is_strategy_family(modules[iid])
        and not str((pipeline_cfgs.get(iid) or {}).get("strategy", "") or "").strip()
    ]


def collect_loader_sources(
    active_iids: list[str],
    modules: dict[str, str],
    pipeline_cfgs: dict[str, dict],
    flat_fps: dict[str, str],
    wired: set[str],
    overrides: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Collect valid LiDAR loader paths and report missing/absent wired files."""
    source_paths: dict[str, str] = {}
    empty_wired_loaders: list[str] = []
    missing_wired_files: list[str] = []
    for iid in active_iids:
        if modules.get(iid) != LOAD_MODULE:
            continue
        path = (
            (overrides or {}).get(iid)
            or flat_fps.get(iid, "")
            or str((pipeline_cfgs.get(iid) or {}).get("file_path", "") or "")
        )
        if not path:
            if iid in wired:
                empty_wired_loaders.append(iid)
            continue
        if not Path(path).is_file():
            if iid in wired:
                missing_wired_files.append(path)
            continue
        source_paths[iid] = path
    return source_paths, empty_wired_loaders, missing_wired_files
