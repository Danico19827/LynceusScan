# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared session-layout paths (no NODE_ID: ignored by discovery).

Branch isolation (F4.2): same-module instances over overlapping tiles
write tile-task outputs under an instance scope (``<kind>/<scope>/``)
and barrier finals under ``artifacts/<scope>/``. Anything without scope
keeps the legacy layout, so single-instance graphs never change a byte
on disk. Scopes are canvas instance ids (stable per project); they never
enter fingerprints.
"""

from __future__ import annotations

import re

from pathlib import Path

# Single-segment replacement for characters illegal on Windows (e.g. `::` in
# flattened group child IIDs `<group_iid>::<child_iid>`).
_WIN_ILLEGAL_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def fs_safe_scope(raw: object) -> str:
    """Convert a logical node/scope ID into a Windows-safe single path segment."""
    text = str(raw or "")
    if not text:
        return ""
    safe = text.replace("::", "__")
    safe = _WIN_ILLEGAL_CHARS.sub("_", safe).rstrip(" .")
    if not safe or safe in {".", ".."}:
        return "_"
    return safe


def node_dir_name(ctx: dict | None, default: str = "") -> str:
    """Return a filesystem-safe directory name for ``ctx['node_iid']``."""
    raw = str(ctx.get("node_iid") or "") if isinstance(ctx, dict) else ""
    if not raw:
        raw = default
    return fs_safe_scope(raw)


def tile_scope(ctx: dict | None) -> str:
    """Instance scope for this task ("" = legacy shared layout)."""
    if not isinstance(ctx, dict):
        return ""
    return fs_safe_scope(ctx.get("tile_scope") or "")


def scoped_dir(ctx: dict, base: str) -> Path:
    """Session-relative subdirectory for tile-task outputs of one instance."""
    session = Path(ctx["session_dir"])
    scope = tile_scope(ctx)
    out = session / base / scope if scope else session / base
    out.mkdir(parents=True, exist_ok=True)
    return out


def scoped_file(ctx: dict, name: str) -> str:
    """Session file for a barrier final of one instance."""
    session = Path(ctx["session_dir"])
    scope = tile_scope(ctx)
    out = session / scope / name if scope else session / name
    out.parent.mkdir(parents=True, exist_ok=True)
    return str(out)


def scope_for(base: str, scope: str) -> str:
    """Pure variant for engine-side resolution (no ctx needed)."""
    safe = fs_safe_scope(scope)
    return f"{base}/{safe}" if base and safe else base


def tile_raster_path(tile: dict, ctx: dict, kind: str) -> str:
    """Per-tile GeoTIFF output path inside the scoped ``kind`` directory."""
    return str(scoped_dir(ctx, kind) / f"{tile['tile_id']}.tif")
