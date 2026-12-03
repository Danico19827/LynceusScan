# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Source QA and input-CRS helpers for the pipeline controller."""

from __future__ import annotations

from pathlib import Path

from lynceus.processing.controller_telemetry import (
    _crs_origin_warnings,
    _flag_warnings,
    _ingest_warnings,
)


def _store_source_qa(
    iid: str, tiling, flag_counts: dict, density_counts: dict
) -> dict:
    counts = dict(getattr(tiling, "flag_counts", None) or {})
    if counts:
        total = int(getattr(tiling, "total_points", 0) or 0)
        flag_counts[iid] = {"total_points": total, "flags": counts}
    density = dict(getattr(tiling, "density_counts", None) or {})
    if density:
        density_counts[iid] = density
    return counts


def _emit_source_qa_warnings(
    iid,
    tiling,
    counts: dict,
    source_paths: dict,
    cb,
    *,
    flag_warnings=_flag_warnings,
    ingest_warnings=_ingest_warnings,
    crs_origin_warnings=_crs_origin_warnings,
) -> None:
    if not cb.on_message:
        return
    name = Path((source_paths or {}).get(iid, "")).name or iid
    total = int(getattr(tiling, "total_points", 0) or 0)
    meta = getattr(tiling, "source_meta", None) or {}
    for text in flag_warnings(name, total, counts):
        cb.on_message(text, "warning")
    for text in ingest_warnings(
        name,
        getattr(tiling, "crs", None),
        meta.get("point_format_id"),
        meta.get("version"),
    ):
        cb.on_message(text, "warning")
    for text in crs_origin_warnings(name, (source_paths or {}).get(iid, "")):
        cb.on_message(text, "warning")
    try:
        from lynceus.processing.tiler import _has_copc_vlr

        is_copc = _has_copc_vlr(meta.get("vlrs"))
    except Exception:
        is_copc = False
    if is_copc:
        cb.on_message(
            f"{name}: COPC source tiled as plain LAZ "
            "(octree streaming not preserved); point data intact.",
            "warning",
        )
    reproj_warn = meta.get("reproject_warning")
    if reproj_warn:
        cb.on_message(f"{name}: {reproj_warn}", "warning")


def _qa_sources(
    tiling_triggers: list,
    source_paths: dict,
    cb,
    *,
    tilings: dict,
    flag_counts: dict,
    density_counts: dict,
    emit_source_qa_warnings=_emit_source_qa_warnings,
) -> None:
    for iid in tiling_triggers:
        tiling = tilings.get(iid)
        if tiling is None:
            continue
        counts = _store_source_qa(iid, tiling, flag_counts, density_counts)
        emit_source_qa_warnings(iid, tiling, counts, source_paths, cb)


def _resolve_input_crs(configs: dict, iids: list[str], node_caps) -> str:
    """Resolve CRS for a barrier-only run from the first raster input."""
    for iid in iids:
        caps = node_caps(iid, configs)
        fkey = caps.get("input_file_key")
        if not fkey:
            continue
        path = (configs.get(iid) or {}).get(fkey) or ""
        if not path or not Path(path).is_file():
            continue
        try:
            import rasterio

            with rasterio.open(path) as ds:
                if ds.crs is not None:
                    return ds.crs.to_string()
        except Exception:
            continue
    return ""
