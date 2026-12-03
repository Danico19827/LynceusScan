# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Source-tiling helpers for the pipeline controller."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from lynceus.processing import provenance as prov
from lynceus.processing.controller_telemetry import _tiling_message
from lynceus.processing.crs_metric import (
    CRS_MODE_AUTO_UTM,
    resolve_source_reproject_plan,
)

_DEFAULT_TILING_PARAMS: tuple[float, float, int, int, str] = (100.0, 10.0, 0, 0, "")


def _normalize_tiling_params(plan: dict | None) -> tuple[float, float, int, int, str]:
    """Return canonical ``(tile_size_m, buffer_m, max_points_per_tile, merge_sparse_below, reproject_crs)``."""
    cfg = plan or {}
    return (
        float(cfg.get("tile_size_m") or 100.0),
        float(cfg.get("buffer_m") or 10.0),
        int(cfg.get("max_points_per_tile") or 0),
        int(cfg.get("merge_sparse_below") or 0),
        str(cfg.get("_effective_reproject_crs") or "").strip(),
    )


def _tiling_param_tag(plan: dict | None) -> str:
    """Short deterministic parameter tag for non-default tiling configs.

    Default configs keep ``""`` so legacy ``cache/tiles/<source_fp>[_<fmt>]``
    directories and tests remain untouched.
    """
    params = _normalize_tiling_params(plan)
    if params == _DEFAULT_TILING_PARAMS:
        return ""
    ts, buf, mp, ms, rcrs = params
    raw = f"{ts:.6g}|{buf:.6g}|{mp}|{ms}|{rcrs}" if rcrs else f"{ts:.6g}|{buf:.6g}|{mp}|{ms}"
    return "p" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def _legacy_cache_matches(legacy_dir: Path, plan: dict | None, fmt: str) -> bool:
    """True when ``legacy_dir`` holds a manifest matching ``plan`` and ``fmt``."""
    manifest_path = legacy_dir / "tiling_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_fmt = str(doc.get("output_format", "laz"))
        if manifest_fmt != str(fmt or "laz"):
            return False
        ts, buf, mp, ms, rcrs = _normalize_tiling_params(plan)
        return (
            float(doc.get("tile_size_m", 100.0)) == ts
            and float(doc.get("buffer_m", 10.0)) == buf
            and float(doc.get("max_points_per_tile", 0)) == float(mp)
            and float(doc.get("merge_sparse_below", 0)) == float(ms)
            and str(doc.get("reproject_crs", "")) == rcrs
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _enrich_tiling_plan_crs(
    tiling_triggers: list,
    source_paths: dict,
    tiling_plan: dict | None,
) -> dict[str, dict]:
    """Attach resolved ``_effective_reproject_crs`` per loader for cache isolation."""
    enriched: dict[str, dict] = {
        iid: dict(cfg or {}) for iid, cfg in (tiling_plan or {}).items()
    }
    for iid in tiling_triggers or ():
        plan = dict(enriched.get(iid) or {})
        src = (source_paths or {}).get(iid)
        if src:
            mode = str(plan.get("reproject_mode") or CRS_MODE_AUTO_UTM)
            custom = str(plan.get("target_crs") or "")
            crs_plan = resolve_source_reproject_plan(
                src, mode=mode, custom_crs=custom, strict=False
            )
            plan["_effective_reproject_crs"] = (
                crs_plan.target_crs if crs_plan.active else ""
            )
        else:
            plan.setdefault("_effective_reproject_crs", "")
        enriched[iid] = plan
    return enriched


def _block_missing_tiling_source(iid: str, cb) -> None:
    if cb.on_node_status:
        cb.on_node_status(iid, "error")
    if cb.on_message:
        cb.on_message("No source file set for LiDAR input", "error")
    if cb.on_finished:
        cb.on_finished({}, [], 0, [], {"blocked_by_source": True})


def _tiling_blocked(
    iid: str,
    source_path: str,
    src_tiles: list,
    cb,
    *,
    cancel_flag,
) -> bool:
    if src_tiles:
        return False
    if cancel_flag():
        return True
    if cb.on_node_status:
        cb.on_node_status(iid, "error")
    if cb.on_message:
        cb.on_message(
            f"No tiles generated — check the source file "
            f"({Path(source_path).name})",
            "error",
        )
    if cb.on_finished:
        cb.on_finished({}, [], 0, [], {"blocked_by_tiles": True})
    return True


def _record_tiling_output(
    iid: str,
    tiling: Any,
    src_tiles: list,
    all_tiles: list,
    first_crs,
    cb,
) -> Any:
    if cb.on_node_status:
        cb.on_node_status(iid, "done")
    if cb.on_tile_count:
        cb.on_tile_count(len(src_tiles))
    if first_crs is None:
        first_crs = tiling.crs
    for t in src_tiles:
        t["src_iid"] = iid
    all_tiles.extend(src_tiles)
    return first_crs


def _run_tiling_loop(
    tiling_triggers: list,
    source_paths: dict,
    source_fps: dict,
    session_root: Path,
    tiling_plan: dict,
    intermediate_fmt: str,
    cb,
    *,
    tiles_dir_for,
    run_memory_budget_bytes,
    tile_seen_cb,
    acceleration,
    modules: dict,
    provenance_blueprint,
    cancel_flag,
    tiler_cls,
    monotonic,
    tilings: dict,
) -> tuple[list, Any, Any] | None:
    last_tiling_pct: dict[str, int] = {}
    tiling_rate_state: dict[str, list] = {}
    all_tiles: list[dict] = []
    first_crs = None
    tiling: Any = None
    for iid in tiling_triggers:
        source_path = source_paths.get(iid)
        if not source_path:
            _block_missing_tiling_source(iid, cb)
            return None

        source_fp = source_fps[iid]
        source_tag = hashlib.sha1(source_fp.encode()).hexdigest()[:8]
        plan = tiling_plan.get(iid, {})
        try:
            tiles_dir = tiles_dir_for(session_root, source_fp, intermediate_fmt, plan)
        except TypeError:
            tiles_dir = tiles_dir_for(session_root, source_fp, intermediate_fmt)

        def tiling_progress(p: int, t: int, _iid: str = iid) -> None:
            pct = int(p / t * 100) if t else 0
            now = monotonic()
            st = tiling_rate_state.get(_iid)
            if st is None:
                st = tiling_rate_state[_iid] = [now, p, 0.0]
            rate = (p - st[1]) / max(now - st[0], 1e-9) / 1e6
            if last_tiling_pct.get(_iid) != pct or (now - st[2]) >= 30.0:
                last_tiling_pct[_iid] = pct
                st[2] = now
                cb.on_message(_tiling_message(p, t, rate), "info")
            if (now - st[0]) >= 60.0:
                st[0], st[1] = now, p

        tiler = tiler_cls(
            source_path,
            tiles_dir,
            tile_size=float(plan.get("tile_size_m") or 100.0),
            buffer_m=float(plan.get("buffer_m") or 10.0),
            max_points_per_tile=int(plan.get("max_points_per_tile") or 0),
            merge_sparse_below=int(plan.get("merge_sparse_below") or 0),
            output_format=intermediate_fmt,
            memory_budget_bytes=run_memory_budget_bytes,
            progress_callback=tiling_progress if cb.on_message else None,
            tile_callback=tile_seen_cb if cb.on_tile_count else None,
            status_callback=(
                (lambda msg: cb.on_message(msg, "info"))
                if cb.on_message
                else None
            ),
            tag=source_tag,
            acceleration=acceleration,
            reproject_mode=str(plan.get("reproject_mode") or CRS_MODE_AUTO_UTM),
            target_crs=str(plan.get("target_crs") or ""),
            provenance=prov.build_provenance(
                {
                    "module_id": modules.get(iid, iid),
                    "node_iid": iid,
                    "node_fps": {},
                    "provenance": provenance_blueprint,
                }
            ),
        )
        tiling = tiler.run(cancel_flag=cancel_flag)
        tilings[iid] = tiling
        src_tiles = tiling.tiles_generated
        if _tiling_blocked(iid, source_path, src_tiles, cb, cancel_flag=cancel_flag):
            return None
        first_crs = _record_tiling_output(
            iid, tiling, src_tiles, all_tiles, first_crs, cb
        )
    return all_tiles, first_crs, tiling
