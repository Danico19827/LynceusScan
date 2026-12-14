# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Model Context Protocol (MCP) stdio server for LynceusScan.

Exposes the Qt-free node catalog, project templates, project validation,
headless pipeline execution, and session inspection over standard JSON-RPC 2.0
stdio transport (``python -m lynceus.mcp_server``).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from lynceus import __version__
from lynceus.ai.products_io import (
    list_recent_sessions,
    list_session_products,
    read_product,
    resolve_product_path,
)
from lynceus.ai.prompts import (
    clean_config_schema,
    describe_strategies,
    node_summary,
    plain_description,
)
from lynceus.cli import _bootstrap, _build_run, _load_document
from lynceus.nodes._variants import strategy_options
from lynceus.nodes.ports import port_metadata
from lynceus.plugins.registry import manager
from lynceus.processing.graph_scope import instance_ports
from lynceus.processing.steps import effective_node_caps
from lynceus.mcp_tools import EXTENDED_DISPATCH, EXTENDED_TOOLS
from lynceus.templates import list_templates

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2024-11-05"

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_nodes",
        "description": "List discovered LynceusScan processing nodes with summaries, optionally filtered by category or keyword.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category filter (e.g. LiDAR, Raster, Forestry, Weather, Table, Flow).",
                },
                "search": {
                    "type": "string",
                    "description": "Optional case-insensitive substring across node names, ids, descriptions, and strategies.",
                },
            },
        },
    },
    {
        "name": "get_node_schema",
        "description": "Return cleaned description, strategy descriptions, ports, output_files, and config_schema for a specific node_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "Canonical node id."},
                "strategy": {
                    "type": "string",
                    "description": "Optional strategy key for variant-family nodes.",
                },
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "list_templates",
        "description": "List available .lynx project templates with metadata and validation status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "validate_project",
        "description": "Validate a .lynx project file against node registry, ports, sources, and consent gates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string", "description": "Path to .lynx project file."},
            },
            "required": ["project_path"],
        },
    },
    {
        "name": "run_project",
        "description": "Execute a .lynx project headlessly via lynceus.cli and return its JSON report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string", "description": "Path to .lynx project file."},
                "output_root": {"type": "string", "description": "Optional output directory."},
                "workers": {"type": "integer", "description": "Optional worker process count."},
                "keep_intermediates": {
                    "type": "boolean",
                    "description": "Keep intermediate tile artifacts (default true).",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional source overrides (PATH or iid=PATH).",
                },
            },
            "required": ["project_path"],
        },
    },
    {
        "name": "list_sessions",
        "description": "List recent output run sessions with status and metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "output_root": {"type": "string", "description": "Optional sessions root directory."},
                "limit": {"type": "integer", "description": "Maximum sessions to return (default 20)."},
            },
        },
    },
    {
        "name": "get_session_summary",
        "description": "Read session_meta.json, session_state.json, and quality_report.json for a session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_dir": {"type": "string", "description": "Path to a session directory."},
            },
            "required": ["session_dir"],
        },
    },
    {
        "name": "read_terminal_output",
        "description": (
            "Read live or previous Python terminal output (stdout, stderr, logging, "
            "warnings, tracebacks, worker logs) with filtering and error/warning summaries "
            "so the AI can diagnose failures and give feedback."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": ["terminal", "app_log", "previous"],
                    "description": "Log stream to read (default 'terminal').",
                },
                "tail_lines": {
                    "type": "integer",
                    "description": "Maximum trailing lines to return (1-2000, default 200).",
                },
                "since_line": {
                    "type": "integer",
                    "description": "Optional 1-based line number to read from incrementally.",
                },
                "search": {
                    "type": "string",
                    "description": "Optional case-insensitive regex or substring filter.",
                },
                "level": {
                    "type": "string",
                    "enum": ["all", "warnings_and_errors", "errors"],
                    "description": "Severity filter (default 'all').",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum text payload size in characters (default 32000).",
                },
            },
        },
    },
    {
        "name": "list_products",
        "description": (
            "List output products and reports for a session (or the latest session by default), "
            "including JSON, CSV tables, TXT/logs, GeoPackage/GeoJSON, GeoTIFF, LAS/LAZ, and images."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_dir": {"type": "string", "description": "Optional session directory (defaults to latest session)."},
                "kind": {"type": "string", "description": "Optional filter: json, table_csv, text, vector, raster, image, point_cloud."},
                "include_session_files": {"type": "boolean", "description": "Include top-level session JSON/CSV/TXT reports (default true)."},
            },
        },
    },
    {
        "name": "read_product",
        "description": (
            "Read and analyze a product file by full path or filename: JSON, CSV/TSV (with numeric stats & sample rows), "
            "TXT/logs, GeoPackage/GeoJSON attribute tables, GeoTIFF band stats, LAS/LAZ headers, sidecar metadata, "
            "and PNG/JPG image previews (returned as MCP image blocks when enabled)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Full path or product filename."},
                "session_dir": {"type": "string", "description": "Optional session directory when resolving by filename."},
                "max_chars": {"type": "integer", "description": "Max text/JSON char limit (default 24000)."},
                "max_rows": {"type": "integer", "description": "Sample rows per page for CSV/vector tables (default 50)."},
                "offset": {"type": "integer", "description": "0-based row/line offset for pagination."},
                "search": {"type": "string", "description": "Optional case-insensitive substring filter."},
                "include_sidecar": {"type": "boolean", "description": "Include compact .meta.json sidecar (default true)."},
                "include_image": {"type": "boolean", "description": "Include visual PNG/image attachment (default true for images, false for rasters)."},
            },
            "required": ["path"],
        },
    },
]

_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "lynceus://nodes",
        "name": "LynceusScan Node Catalog",
        "description": "All discovered processing nodes and their categories/strategies.",
        "mimeType": "application/json",
    },
    {
        "uri": "lynceus://templates",
        "name": "LynceusScan Project Templates",
        "description": "Available built-in and user .lynx templates.",
        "mimeType": "application/json",
    },
    {
        "uri": "lynceus://terminal",
        "name": "LynceusScan Live Python Terminal",
        "description": "Tail of the live captured Python terminal output (stdout, stderr, logs, tracebacks).",
        "mimeType": "text/plain",
    },
]


def _ensure_bootstrapped() -> None:
    if not manager.list_nodes():
        _bootstrap()


def _format_ports(ports_seq) -> list[dict[str, Any]]:
    out = []
    for item in ports_seq or ():
        meta = port_metadata(item)
        out.append({
            "type": meta.port_type,
            "name": meta.name,
            "required": bool(meta.required),
            "group": meta.group,
        })
    return out


def tool_list_nodes(args: dict[str, Any]) -> dict[str, Any]:
    _ensure_bootstrapped()
    cat_filter = str(args.get("category") or "").strip().lower()
    search_q = str(args.get("search") or "").strip().lower()
    rows = []
    for info in sorted(manager.list_nodes(), key=lambda i: (i.category, i.name)):
        if cat_filter and cat_filter not in info.category.lower():
            continue
        variants = [key for key, _label in strategy_options(info.node_id)]
        desc = plain_description(getattr(info, "description", ""))
        if search_q:
            hay = " ".join(
                [
                    info.node_id,
                    str(info.name or ""),
                    str(info.category or ""),
                    str(info.subcategory or ""),
                    desc,
                    " ".join(variants),
                ]
            ).lower()
            if search_q not in hay:
                continue
        rows.append({
            "id": info.node_id,
            "name": info.name,
            "category": info.category,
            "subcategory": info.subcategory or "",
            "summary": node_summary(getattr(info, "description", "")),
            "source": info.source,
            "strategies": variants,
        })
    return {"count": len(rows), "nodes": rows}


def tool_get_node_schema(args: dict[str, Any]) -> dict[str, Any]:
    _ensure_bootstrapped()
    node_id = str(args.get("node_id") or "").strip()
    if not node_id:
        raise ValueError("node_id is required")
    info = manager.node_info(node_id)
    if info is None:
        raise ValueError(f"Unknown node_id: {node_id}")
    strategy = str(args.get("strategy") or "").strip()
    cfg = {"strategy": strategy} if strategy else {}
    caps = effective_node_caps(node_id, cfg)
    inputs, outputs = instance_ports(node_id, cfg)
    specs = manager.node_specs(node_id) or {}
    return {
        "id": info.node_id,
        "name": info.name,
        "category": info.category,
        "subcategory": info.subcategory or "",
        "description": plain_description(getattr(info, "description", "")),
        "output_files": caps.get("output_files") or specs.get("output_files") or {},
        "strategies": describe_strategies(node_id, strategy_options(node_id)),
        "inputs": _format_ports(inputs),
        "outputs": _format_ports(outputs),
        "config_schema": clean_config_schema(caps.get("config_schema")),
    }


def tool_list_templates(_args: dict[str, Any]) -> dict[str, Any]:
    items = []
    for tpl in list_templates():
        items.append({
            "name": tpl.name,
            "description": tpl.description,
            "author": tpl.author,
            "version": tpl.version,
            "tags": list(tpl.tags),
            "source": tpl.source,
            "path": str(tpl.path),
            "valid": tpl.valid,
            "error": tpl.error,
        })
    return {"count": len(items), "templates": items}


def tool_validate_project(args: dict[str, Any]) -> dict[str, Any]:
    _ensure_bootstrapped()
    project_path = str(args.get("project_path") or "").strip()
    if not project_path:
        raise ValueError("project_path is required")
    doc, error = _load_document(project_path)
    if error:
        return {"valid": False, "project": project_path, "errors": [error], "blocks": []}
    from lynceus import project as project_io

    errors: list[str] = []
    missing = project_io.validate_nodes(doc)
    if missing:
        errors.append("Unknown node(s): " + ", ".join(missing))
    _spec, problems, blocks = _build_run(doc, {})
    errors.extend(problems)
    return {
        "valid": not errors and not blocks,
        "project": project_path,
        "nodes": len(doc.get("nodes", [])),
        "edges": len(doc.get("edges", [])),
        "errors": errors,
        "blocks": blocks,
    }


def tool_run_project(args: dict[str, Any]) -> dict[str, Any]:
    project_path = str(args.get("project_path") or "").strip()
    if not project_path:
        raise ValueError("project_path is required")
    cmd = [sys.executable, "-m", "lynceus.cli", "run", project_path, "--json"]
    if args.get("output_root"):
        cmd.extend(["-o", str(args["output_root"])])
    if args.get("workers"):
        cmd.extend(["-w", str(int(args["workers"]))])
    if args.get("keep_intermediates") is False:
        cmd.append("--no-intermediates")
    for src in args.get("sources") or ():
        cmd.extend(["-s", str(src)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    stdout = (proc.stdout or "").strip()
    if stdout:
        try:
            payload = json.loads(stdout)
            payload["exit_code"] = proc.returncode
            return payload
        except json.JSONDecodeError:
            pass
    return {
        "status": "error" if proc.returncode else "ok",
        "exit_code": proc.returncode,
        "stdout": stdout,
        "stderr": (proc.stderr or "").strip(),
    }


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def tool_list_sessions(args: dict[str, Any]) -> dict[str, Any]:
    return list_recent_sessions(
        output_root=args.get("output_root"),
        limit=int(args.get("limit") or 20),
    )


def tool_list_products(args: dict[str, Any]) -> dict[str, Any]:
    _ensure_bootstrapped()
    return list_session_products(
        session_dir=args.get("session_dir"),
        kind=str(args.get("kind") or ""),
        include_session_files=bool(args.get("include_session_files", True)),
    )


def tool_read_product(args: dict[str, Any]) -> dict[str, Any]:
    _ensure_bootstrapped()
    resolved = resolve_product_path(
        str(args.get("path") or ""),
        session_dir=args.get("session_dir"),
    )
    return read_product(
        resolved,
        max_chars=int(args.get("max_chars") or 24_000),
        max_rows=int(args.get("max_rows") or 50),
        offset=int(args.get("offset") or 0),
        search=str(args.get("search") or ""),
        include_sidecar=bool(args.get("include_sidecar", True)),
        include_image=args.get("include_image"),
        vision_supported=True,
    )


def tool_get_session_summary(args: dict[str, Any]) -> dict[str, Any]:
    session_dir = Path(str(args.get("session_dir") or "").strip())
    if not session_dir.is_dir():
        raise ValueError(f"Session directory not found: {session_dir}")
    return {
        "session_dir": str(session_dir),
        "meta": _read_json_if_exists(session_dir / "session_meta.json"),
        "state": _read_json_if_exists(session_dir / "session_state.json"),
        "quality_report": _read_json_if_exists(session_dir / "quality_report.json"),
    }


def tool_read_terminal_output(args: dict[str, Any]) -> dict[str, Any]:
    from lynceus.console_capture import read_terminal_output

    since_raw = args.get("since_line")
    return read_terminal_output(
        source=str(args.get("source") or "terminal"),
        tail_lines=int(args.get("tail_lines") or 200),
        since_line=int(since_raw) if since_raw is not None else None,
        search=str(args.get("search") or ""),
        level=str(args.get("level") or "all"),
        max_chars=int(args.get("max_chars") or 32_000),
    )


_TOOL_DISPATCH = {
    "list_nodes": tool_list_nodes,
    "get_node_schema": tool_get_node_schema,
    "list_templates": tool_list_templates,
    "validate_project": tool_validate_project,
    "run_project": tool_run_project,
    "list_sessions": tool_list_sessions,
    "get_session_summary": tool_get_session_summary,
    "read_terminal_output": tool_read_terminal_output,
    "list_products": tool_list_products,
    "read_product": tool_read_product,
    **EXTENDED_DISPATCH,
}
_TOOLS.extend(EXTENDED_TOOLS)


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request; returns None for notifications."""
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "lynceusscan", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = _TOOL_DISPATCH.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            data = handler(arguments)
            attachment = None
            if isinstance(data, dict) and "_image_attachment" in data:
                data = dict(data)
                cand = data.pop("_image_attachment", None)
                if isinstance(cand, dict) and cand.get("data_b64"):
                    attachment = cand
            content_blocks: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": json.dumps(data, indent=2, ensure_ascii=False, default=str),
                }
            ]
            if attachment is not None:
                content_blocks.append(
                    {
                        "type": "image",
                        "data": str(attachment["data_b64"]),
                        "mimeType": str(attachment.get("mime_type") or "image/png"),
                    }
                )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": content_blocks,
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": _RESOURCES}}
    if method == "resources/read":
        uri = params.get("uri")
        if uri == "lynceus://nodes":
            payload = tool_list_nodes({})
        elif uri == "lynceus://templates":
            payload = tool_list_templates({})
        elif uri == "lynceus://terminal":
            diag = tool_read_terminal_output({"source": "terminal", "tail_lines": 300})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "text/plain",
                            "text": diag.get("text", ""),
                        }
                    ]
                },
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown resource: {uri}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                    }
                ]
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(stdin=None, stdout=None) -> int:
    """Run the blocking JSON-RPC 2.0 stdio loop."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    # Windows stdio defaults to the ANSI code page; MCP frames are UTF-8.
    for stream in (in_stream, out_stream):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    for raw in in_stream:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            resp = handle_request(req)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
