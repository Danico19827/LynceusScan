# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Extended MCP tools: project editing, data inspection, extensions, preferences.

Kept separate from ``lynceus.mcp_server`` so tool schemas and stdio transport
stay concise and easy to maintain.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from lynceus import project as project_io
from lynceus.nodes.ports import can_connect, port_metadata
from lynceus.plugins.registry import manager
from lynceus.processing.graph_scope import instance_ports
from lynceus.ui import settings_keys as sk

_SAFE_PREFS: dict[str, tuple[str, Any, dict[str, Any]]] = {
    "cpu_percent": (sk.CPU_PERCENT_KEY, sk.CPU_PERCENT_DEFAULT, {"type": "int", "min": 10, "max": 100}),
    "memory_percent": (sk.MEMORY_PERCENT_KEY, sk.MEMORY_PERCENT_DEFAULT, {"type": "int", "min": 10, "max": 95}),
    "acceleration_mode": (sk.ACCEL_MODE_KEY, "auto", {"type": "str", "choices": ("auto", "on", "off")}),
    "acceleration_backend": (sk.ACCEL_BACKEND_KEY, "auto", {"type": "str", "choices": ("auto", "cpu", "cuda", "opencl", "directml")}),
    "acceleration_device": (sk.ACCEL_DEVICE_KEY, "", {"type": "str"}),
    "keep_intermediates": (sk.KEEP_INTERMEDIATES_KEY, sk.KEEP_INTERMEDIATES_DEFAULT, {"type": "bool"}),
    "output_root": (sk.OUTPUT_ROOT_KEY, "", {"type": "str"}),
    "operator_name": (sk.OPERATOR_NAME_KEY, "", {"type": "str"}),
    "operator_org": (sk.OPERATOR_ORG_KEY, "", {"type": "str"}),
    "theme": (sk.THEME_KEY, sk.THEME_DEFAULT, {"type": "str"}),
    "font_size": (sk.FONT_SIZE_KEY, sk.FONT_SIZE_DEFAULT, {"type": "int", "min": 70, "max": 150}),
    "show_start_dialog": (sk.SHOW_START_KEY, True, {"type": "bool"}),
    "snap_enabled": (sk.SNAP_KEY, False, {"type": "bool"}),
    "recent_limit": (sk.RECENT_LIMIT_KEY, sk.RECENT_LIMIT_DEFAULT, {"type": "int", "min": 1, "max": 50}),
    "qgis_executable": (sk.QGIS_EXECUTABLE_KEY, "", {"type": "str"}),
    "display_point_budget": (sk.DISPLAY_BUDGET_KEY, sk.DISPLAY_BUDGET_DEFAULT, {"type": "str"}),
    "display_raster_cells": (sk.DISPLAY_RASTER_CELLS_KEY, sk.DISPLAY_RASTER_CELLS_DEFAULT, {"type": "int", "min": 100_000, "max": 50_000_000}),
    "display_table_rows": (sk.DISPLAY_TABLE_ROWS_KEY, sk.DISPLAY_TABLE_ROWS_DEFAULT, {"type": "int", "min": 100, "max": 500_000}),
}


def _bootstrap() -> None:
    from lynceus.cli import _bootstrap as cli_bootstrap

    cli_bootstrap()


def _require_path(args: dict[str, Any], key: str = "project_path") -> Path:
    raw = str(args.get(key) or "").strip()
    if not raw:
        raise ValueError(f"{key} is required")
    return Path(raw)


def _find_node(doc: dict[str, Any], iid: str) -> dict[str, Any]:
    for node in doc.get("nodes") or ():
        if isinstance(node, dict) and str(node.get("iid") or "") == iid:
            return node
    raise ValueError(f"Node instance not found: {iid}")


def _new_iid(existing: set[str]) -> str:
    while True:
        cand = uuid.uuid4().hex[:8]
        if cand not in existing:
            return cand


def _save_doc(path: Path, doc: dict[str, Any]) -> None:
    payload = {k: v for k, v in doc.items() if k not in ("format", "version", "saved_at")}
    project_io.save_project(path, payload)


# ------------------------------------------------------------------
# Project (.lynx) inspection and editing
# ------------------------------------------------------------------


def tool_get_project(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    doc = project_io.load_project(path)
    return {
        "project_path": str(path),
        "version": doc.get("version"),
        "saved_at": doc.get("saved_at"),
        "nodes": doc.get("nodes") or [],
        "edges": doc.get("edges") or [],
        "missing_nodes": project_io.validate_nodes(doc),
    }


def tool_create_project(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    if path.suffix.lower() != project_io.PROJECT_SUFFIX:
        path = path.with_suffix(project_io.PROJECT_SUFFIX)
    if path.exists() and not bool(args.get("overwrite", False)):
        raise ValueError(f"Project already exists: {path} (pass overwrite=true to replace)")
    doc: dict[str, Any] = {"nodes": [], "edges": []}
    if args.get("name"):
        doc["name"] = str(args["name"])
    project_io.save_project(path, doc)
    return {"created": True, "project_path": str(path)}


def tool_add_node(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    node_id = str(args.get("node_id") or "").strip()
    if not node_id:
        raise ValueError("node_id is required")
    resolved = manager.resolve_node_id(node_id) or node_id
    if not manager.contains(resolved):
        raise ValueError(f"Unknown node_id: {node_id}")
    doc = project_io.load_project(path)
    nodes = list(doc.get("nodes") or [])
    existing_iids = {str(n.get("iid") or "") for n in nodes if isinstance(n, dict)}
    iid = str(args.get("iid") or "").strip() or _new_iid(existing_iids)
    if iid in existing_iids:
        raise ValueError(f"Duplicate node iid: {iid}")
    cfg_in = args.get("config")
    node_entry: dict[str, Any] = {
        "id": resolved,
        "iid": iid,
        "x": float(args.get("x", 0.0) or 0.0),
        "y": float(args.get("y", 0.0) or 0.0),
        "config": {"pipeline": dict(cfg_in)} if isinstance(cfg_in, dict) else {"pipeline": {}},
    }
    nodes.append(node_entry)
    doc["nodes"] = nodes
    _save_doc(path, doc)
    return {"added": True, "project_path": str(path), "node": node_entry}


def tool_remove_node(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    iid = str(args.get("iid") or "").strip()
    if not iid:
        raise ValueError("iid is required")
    doc = project_io.load_project(path)
    before_n = len(doc.get("nodes") or [])
    doc["nodes"] = [
        n for n in (doc.get("nodes") or []) if not (isinstance(n, dict) and str(n.get("iid") or "") == iid)
    ]
    if len(doc["nodes"]) == before_n:
        raise ValueError(f"Node instance not found: {iid}")
    before_e = len(doc.get("edges") or [])
    doc["edges"] = [
        e
        for e in (doc.get("edges") or [])
        if isinstance(e, dict) and str(e.get("src") or "") != iid and str(e.get("dst") or "") != iid
    ]
    _save_doc(path, doc)
    return {
        "removed": True,
        "iid": iid,
        "edges_removed": before_e - len(doc["edges"]),
    }


def tool_update_node_config(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    iid = str(args.get("iid") or "").strip()
    updates = args.get("config")
    if not iid or not isinstance(updates, dict):
        raise ValueError("iid and config (object) are required")
    merge = bool(args.get("merge", True))
    doc = project_io.load_project(path)
    node = _find_node(doc, iid)
    cfg = node.setdefault("config", {})
    pipeline = cfg.setdefault("pipeline", {}) if isinstance(cfg, dict) else {}
    if not isinstance(pipeline, dict):
        pipeline = {}
        cfg["pipeline"] = pipeline
    if merge:
        pipeline.update(updates)
    else:
        cfg["pipeline"] = dict(updates)
    _save_doc(path, doc)
    return {"updated": True, "iid": iid, "config": cfg["pipeline"]}


def tool_connect_nodes(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    src_iid = str(args.get("src_iid") or "").strip()
    dst_iid = str(args.get("dst_iid") or "").strip()
    out_type = str(args.get("out_type") or "").strip()
    in_type = str(args.get("in_type") or "").strip()
    if not (src_iid and dst_iid and out_type and in_type):
        raise ValueError("src_iid, dst_iid, out_type, and in_type are required")
    if src_iid == dst_iid:
        raise ValueError("Cannot connect a node to itself")
    if not can_connect(out_type, in_type):
        raise ValueError(f"Incompatible port types: {out_type} -> {in_type}")

    doc = project_io.load_project(path)
    src_node = _find_node(doc, src_iid)
    dst_node = _find_node(doc, dst_iid)
    src_cfg = (src_node.get("config") or {}).get("pipeline") or {}
    dst_cfg = (dst_node.get("config") or {}).get("pipeline") or {}
    _si, src_out = instance_ports(str(src_node["id"]), src_cfg)
    dst_in, _do = instance_ports(str(dst_node["id"]), dst_cfg)
    def _pid(p) -> str:
        pt = port_metadata(p).port_type
        return str(pt.value if hasattr(pt, "value") else pt)

    out_ids = [_pid(p) for p in src_out]
    in_ids = [_pid(p) for p in dst_in]
    if out_type not in out_ids:
        raise ValueError(f"Source {src_iid} has no output port '{out_type}' (available: {out_ids})")
    if in_type not in in_ids:
        raise ValueError(f"Target {dst_iid} has no input port '{in_type}' (available: {in_ids})")

    edge = {
        "src": src_iid,
        "dst": dst_iid,
        "src_out": out_ids.index(out_type),
        "dst_in": in_ids.index(in_type),
        "out_type": out_type,
        "in_type": in_type,
    }
    edges = list(doc.get("edges") or [])
    if edge not in edges:
        edges.append(edge)
    doc["edges"] = edges
    _save_doc(path, doc)
    return {"connected": True, "edge": edge}


def tool_disconnect_nodes(args: dict[str, Any]) -> dict[str, Any]:
    _bootstrap()
    path = _require_path(args)
    src_iid = str(args.get("src_iid") or "").strip()
    dst_iid = str(args.get("dst_iid") or "").strip()
    out_type = str(args.get("out_type") or "").strip()
    in_type = str(args.get("in_type") or "").strip()
    if not (src_iid and dst_iid):
        raise ValueError("src_iid and dst_iid are required")
    doc = project_io.load_project(path)
    before = list(doc.get("edges") or [])
    kept = []
    for e in before:
        if not isinstance(e, dict):
            kept.append(e)
            continue
        match = (
            str(e.get("src") or "") == src_iid
            and str(e.get("dst") or "") == dst_iid
            and (not out_type or str(e.get("out_type") or "") == out_type)
            and (not in_type or str(e.get("in_type") or "") == in_type)
        )
        if not match:
            kept.append(e)
    doc["edges"] = kept
    _save_doc(path, doc)
    return {"disconnected": True, "edges_removed": len(before) - len(kept)}


# ------------------------------------------------------------------
# Data inspection & preflight
# ------------------------------------------------------------------


def tool_inspect_cloud_header(args: dict[str, Any]) -> dict[str, Any]:
    from lynceus.processing.point_counts import read_header

    path = _require_path(args, "path")
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    info = read_header(str(path))
    if info is None:
        raise ValueError(f"Could not read LAS/LAZ header: {path}")
    return {"path": str(path), **info}


def tool_inspect_raster_info(args: dict[str, Any]) -> dict[str, Any]:
    import rasterio

    path = _require_path(args, "path")
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    with rasterio.open(path) as ds:
        return {
            "path": str(path),
            "driver": ds.driver,
            "width": int(ds.width),
            "height": int(ds.height),
            "count": int(ds.count),
            "dtypes": list(ds.dtypes),
            "crs": str(ds.crs) if ds.crs else None,
            "res": [float(ds.res[0]), float(ds.res[1])],
            "bounds": [float(ds.bounds.left), float(ds.bounds.bottom), float(ds.bounds.right), float(ds.bounds.top)],
            "nodata": ds.nodata,
            "descriptions": list(ds.descriptions),
        }


def tool_preflight_project(args: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    from lynceus.processing.hardware import system_memory_bytes
    from lynceus.processing.preflight import build_preflight
    from lynceus.processing.steps import effective_node_caps

    _bootstrap()
    path = _require_path(args)
    doc = project_io.load_project(path)
    sources: list[str] = []
    factors: list[float] = []
    has_mosaic = False
    tile_size_m = 100.0
    for node in doc.get("nodes") or ():
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or "")
        cfg = (node.get("config") or {}).get("pipeline") or {}
        caps = effective_node_caps(nid, cfg)
        if caps.get("triggers_tiling"):
            fp = str(cfg.get("file_path") or cfg.get("source_file") or "").strip()
            if fp:
                sources.append(fp)
            if cfg.get("tile_size_m"):
                tile_size_m = float(cfg["tile_size_m"])
        if caps.get("tile_task") is not None:
            factors.append(float(caps.get("tile_weight_factor", 1.0) or 1.0))
        outputs = caps.get("output_files") or {}
        if any(str(v).lower().endswith((".tif", ".tiff")) for v in outputs.values()):
            has_mosaic = True
    if not sources:
        return {"preflight": None, "note": "No LiDAR source files configured in project."}
    ram = system_memory_bytes()
    pf = build_preflight(
        sources,
        factors,
        workers=int(args.get("workers", 4) or 4),
        tile_size_m=tile_size_m,
        has_mosaic=has_mosaic,
        total_ram_bytes=float(ram) if ram > 0 else None,
        adaptive=True,
    )
    return {"preflight": asdict(pf) if pf is not None else None}


# ------------------------------------------------------------------
# Extensions
# ------------------------------------------------------------------


def tool_list_installed_extensions(_args: dict[str, Any]) -> dict[str, Any]:
    from lynceus.plugins import catalog

    _bootstrap()
    ext_dirs = [str(p) for p in manager.plugin_dirs]
    versions: dict[str, str] = {}
    for d in ext_dirs:
        try:
            versions.update(catalog.installed_extension_versions(d))
        except Exception:
            pass
    return {
        "extension_dirs": ext_dirs,
        "installed_versions": versions,
        "node_count": len(manager.node_ids()),
        "load_errors": list(getattr(manager, "errors", []) or []),
    }


def tool_list_catalog_extensions(args: dict[str, Any]) -> dict[str, Any]:
    from lynceus.plugins import catalog

    _bootstrap()
    entries = catalog.list_catalog(url=str(args.get("catalog_url") or "") or None)
    return {"count": len(entries), "extensions": entries}


def tool_install_extension(args: dict[str, Any]) -> dict[str, Any]:
    from lynceus.plugins import catalog

    if not bool(args.get("confirm", False)):
        return {
            "installed": False,
            "requires_confirmation": True,
            "message": "Pass confirm=true to download and install a signed extension from the catalog.",
        }
    ext_id = str(args.get("extension_id") or "").strip()
    if not ext_id:
        raise ValueError("extension_id is required")
    _bootstrap()
    target_dir = Path(manager.plugin_dirs[0]) if manager.plugin_dirs else Path("extensions")
    result = catalog.download_and_install(
        ext_id,
        target_dir,
        url=str(args.get("catalog_url") or "") or None,
    )
    return {"installed": True, "result": result}


# ------------------------------------------------------------------
# Allow-listed preferences
# ------------------------------------------------------------------


def _qsettings():
    from PySide6.QtCore import QSettings

    return QSettings(sk.SETTINGS_ORG, sk.SETTINGS_APP)


def tool_get_preferences(_args: dict[str, Any]) -> dict[str, Any]:
    settings = _qsettings()
    out: dict[str, Any] = {}
    for name, (key, default, _spec) in _SAFE_PREFS.items():
        val = settings.value(key, default)
        if isinstance(default, bool) and not isinstance(val, bool):
            val = str(val).strip().lower() not in ("", "0", "false", "no", "off")
        elif isinstance(default, int):
            try:
                val = int(val)
            except (TypeError, ValueError):
                val = default
        out[name] = val
    return {"preferences": out}


def tool_set_preferences(args: dict[str, Any]) -> dict[str, Any]:
    updates = args.get("updates")
    if not isinstance(updates, dict) or not updates:
        raise ValueError("updates (non-empty object) is required")
    settings = _qsettings()
    applied: dict[str, Any] = {}
    for name, raw_val in updates.items():
        if name not in _SAFE_PREFS:
            raise ValueError(f"Preference '{name}' is not allowed (allowed: {sorted(_SAFE_PREFS)})")
        key, _default, spec = _SAFE_PREFS[name]
        kind = spec["type"]
        if kind == "bool":
            val: Any = bool(raw_val)
        elif kind == "int":
            val = int(raw_val)
            if "min" in spec and val < spec["min"]:
                raise ValueError(f"{name} must be >= {spec['min']}")
            if "max" in spec and val > spec["max"]:
                raise ValueError(f"{name} must be <= {spec['max']}")
        else:
            val = str(raw_val)
            if "choices" in spec and val not in spec["choices"]:
                raise ValueError(f"{name} must be one of {list(spec['choices'])}")
        settings.setValue(key, val)
        applied[name] = val
    settings.sync()
    return {"updated": True, "applied": applied}


EXTENDED_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_project",
        "description": "Read a .lynx project file and return its nodes, configs, edges, and any missing node ids.",
        "inputSchema": {"type": "object", "properties": {"project_path": {"type": "string"}}, "required": ["project_path"]},
    },
    {
        "name": "create_project",
        "description": "Create a new empty .lynx project file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string"},
                "name": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            "required": ["project_path"],
        },
    },
    {
        "name": "add_node",
        "description": "Add a node instance to a .lynx project file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string"},
                "node_id": {"type": "string"},
                "iid": {"type": "string"},
                "config": {"type": "object"},
                "x": {"type": "number"},
                "y": {"type": "number"},
            },
            "required": ["project_path", "node_id"],
        },
    },
    {
        "name": "remove_node",
        "description": "Remove a node instance (and all attached edges) from a .lynx project file.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_path": {"type": "string"}, "iid": {"type": "string"}},
            "required": ["project_path", "iid"],
        },
    },
    {
        "name": "update_node_config",
        "description": "Update (merge or replace) a node instance's pipeline config in a .lynx project file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string"},
                "iid": {"type": "string"},
                "config": {"type": "object"},
                "merge": {"type": "boolean"},
            },
            "required": ["project_path", "iid", "config"],
        },
    },
    {
        "name": "connect_nodes",
        "description": "Connect two node instances in a .lynx project file after validating port compatibility.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string"},
                "src_iid": {"type": "string"},
                "dst_iid": {"type": "string"},
                "out_type": {"type": "string"},
                "in_type": {"type": "string"},
            },
            "required": ["project_path", "src_iid", "dst_iid", "out_type", "in_type"],
        },
    },
    {
        "name": "disconnect_nodes",
        "description": "Remove matching edge(s) between two node instances in a .lynx project file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string"},
                "src_iid": {"type": "string"},
                "dst_iid": {"type": "string"},
                "out_type": {"type": "string"},
                "in_type": {"type": "string"},
            },
            "required": ["project_path", "src_iid", "dst_iid"],
        },
    },
    {
        "name": "inspect_cloud_header",
        "description": "Read LAS/LAZ header metadata (point count, CRS, bounds, format) without decoding points.",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "inspect_raster_info",
        "description": "Read GeoTIFF/raster metadata (CRS, shape, bands, resolution, bounds, nodata).",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "preflight_project",
        "description": "Run pre-flight sizing and memory estimates on a .lynx project before execution.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_path": {"type": "string"}, "workers": {"type": "integer"}},
            "required": ["project_path"],
        },
    },
    {
        "name": "list_installed_extensions",
        "description": "List installed extension versions, extension directories, and any load errors.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_catalog_extensions",
        "description": "List extensions available in the signed online catalog.",
        "inputSchema": {"type": "object", "properties": {"catalog_url": {"type": "string"}}},
    },
    {
        "name": "install_extension",
        "description": "Download and install a signed extension from the catalog (requires confirm=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "extension_id": {"type": "string"},
                "confirm": {"type": "boolean"},
                "catalog_url": {"type": "string"},
            },
            "required": ["extension_id"],
        },
    },
    {
        "name": "get_preferences",
        "description": "Read allow-listed LynceusScan preferences (performance, display, output root, operator, theme).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "set_preferences",
        "description": "Update allow-listed LynceusScan preferences with type and range validation.",
        "inputSchema": {
            "type": "object",
            "properties": {"updates": {"type": "object"}},
            "required": ["updates"],
        },
    },
]

EXTENDED_DISPATCH: dict[str, Any] = {
    "get_project": tool_get_project,
    "create_project": tool_create_project,
    "add_node": tool_add_node,
    "remove_node": tool_remove_node,
    "update_node_config": tool_update_node_config,
    "connect_nodes": tool_connect_nodes,
    "disconnect_nodes": tool_disconnect_nodes,
    "inspect_cloud_header": tool_inspect_cloud_header,
    "inspect_raster_info": tool_inspect_raster_info,
    "preflight_project": tool_preflight_project,
    "list_installed_extensions": tool_list_installed_extensions,
    "list_catalog_extensions": tool_list_catalog_extensions,
    "install_extension": tool_install_extension,
    "get_preferences": tool_get_preferences,
    "set_preferences": tool_set_preferences,
}


# ------------------------------------------------------------------
# Live GUI bridge tools (control an open LynceusScan window)
# ------------------------------------------------------------------


def _live(action: str, args: dict[str, Any]) -> dict[str, Any]:
    from lynceus.live_protocol import send_live_command

    return send_live_command(action, args)


_LIVE_TOOL_SPECS: list[tuple[str, str, dict[str, Any], list[str]]] = [
    ("live_status", "Return status of the open LynceusScan window (project, node/edge counts, running state).", {}, []),
    ("live_get_graph", "Read the current live canvas graph (nodes, configs, edges) from the open window.", {}, []),
    (
        "live_add_node",
        "Add a node directly onto the open LynceusScan canvas in real time.",
        {"node_id": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}, "config": {"type": "object"}},
        ["node_id"],
    ),
    ("live_remove_node", "Remove a node instance (by iid) from the open canvas in real time.", {"iid": {"type": "string"}}, ["iid"]),
    (
        "live_move_node",
        "Move a node instance on the open canvas in real time.",
        {"iid": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}},
        ["iid", "x", "y"],
    ),
    (
        "live_connect_nodes",
        "Connect two node instances on the open canvas in real time.",
        {"src_iid": {"type": "string"}, "dst_iid": {"type": "string"}, "out_type": {"type": "string"}, "in_type": {"type": "string"}},
        ["src_iid", "dst_iid", "out_type", "in_type"],
    ),
    (
        "live_disconnect_nodes",
        "Disconnect matching edge(s) between two nodes on the open canvas in real time.",
        {"src_iid": {"type": "string"}, "dst_iid": {"type": "string"}, "out_type": {"type": "string"}, "in_type": {"type": "string"}},
        ["src_iid", "dst_iid"],
    ),
    (
        "live_update_node_config",
        "Update a node instance's configuration on the open canvas in real time.",
        {"iid": {"type": "string"}, "config": {"type": "object"}},
        ["iid", "config"],
    ),
    ("live_run_pipeline", "Start running the pipeline on the open LynceusScan canvas.", {}, []),
    ("live_cancel_pipeline", "Cancel the currently running pipeline on the open canvas.", {}, []),
    ("live_save_project", "Save the currently open project in LynceusScan.", {}, []),
]

for _tname, _tdesc, _tprops, _treq in _LIVE_TOOL_SPECS:
    _schema: dict[str, Any] = {"type": "object", "properties": _tprops}
    if _treq:
        _schema["required"] = _treq
    EXTENDED_TOOLS.append({"name": _tname, "description": _tdesc, "inputSchema": _schema})
    _action = _tname[len("live_") :]
    EXTENDED_DISPATCH[_tname] = lambda args, _a=_action: _live(_a, args)
