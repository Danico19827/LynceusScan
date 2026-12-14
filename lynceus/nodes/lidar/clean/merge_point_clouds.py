# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Merge Point Clouds (combine multiple LAZ/LAS clouds or tiled streams)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType
from lynceus.processing.stream_format import provider_tile_file

NODE_ID = "lynceus.nodes.lidar.clean.merge_point_clouds"
NODE_NAME = "Merge Point Clouds"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Merge Point Clouds</b> -- Combine Multiple Point Clouds into One LAZ<br><br>"
    "Combines two or more point clouds (tiled LiDAR streams, synthetic "
    "<i>Raster to Point Cloud</i> layers, or previously merged clouds) into a "
    "single unified <code>.laz</code> file.<br><br>"
    "<b>How it works:</b> Extra <b>Point Cloud</b> input slots appear "
    "automatically as you connect layers (up to 8 per node). Uses the widest "
    "compatible LAS point format (preserving RGB and shared attributes) and "
    "recomputes header offsets cleanly.<br><br>"
    "<b>Tips:</b> Useful for combining LiDAR tiles with photogrammetry or "
    "satellite-derived point clouds."
)

INPUTS = (
    PortDef(PortType.POINT_CLOUD, "Point Cloud 1", dynamic=True),
    PortDef(PortType.POINT_CLOUD, "Point Cloud 2", required=False, dynamic=True),
)
OUTPUTS = (PortDef(PortType.POINT_CLOUD, "Point Cloud"),)

_MAX_MERGE_INPUTS = 8
_RGB_UPGRADE_MAP = {0: 2, 1: 3, 4: 5, 6: 7, 9: 10}

PROCESSING_SPECS = {
    "barrier_task": "barrier_merge_point_clouds",
    "output_files": {"point_cloud": "merged_cloud.laz"},
    "output_port": "point_cloud",
    "output_globs": ("merged_cloud.laz",),
    "point_cloud_export": True,
    "config_schema": {
        "trim_tile_overlap": {
            "type": "bool",
            "default": True,
            "label": "Trim tile buffer overlap",
            "description": "When merging tiled LiDAR streams, discard temporary buffer overlap points outside each tile's core bounds so no duplicates appear along seams.",
            "group": "Merge",
        },
        "source_id_offset": {
            "type": "bool",
            "default": True,
            "label": "Tag Point Source ID by input",
            "description": "Assign each connected input a distinct Point Source ID (1, 2, 3...) so you can still distinguish merged clouds later.",
            "group": "Attributes",
            "advanced": True,
        },
    },
}


def _collect_cloud_inputs(ctx: dict) -> list[tuple[int, Path, tuple[float, float, float, float] | None]]:
    """Return `[(input_idx, laz_path, core_bounds_or_None)]` from barriers & tiled sources."""
    items: list[tuple[int, Path, tuple[float, float, float, float] | None]] = []
    seen_paths: set[str] = set()

    pos = 0
    while True:
        key = f"in{pos}_path"
        if pos >= _MAX_MERGE_INPUTS and key not in ctx:
            break
        raw = str(ctx.get(key) or "").strip()
        if raw:
            p = Path(raw)
            if p.is_file():
                rp = str(p.resolve())
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    items.append((pos + 1, p, None))
        pos += 1

    session_dir = Path(str(ctx.get("session_dir") or "."))
    trim_overlap = bool(ctx.get("trim_tile_overlap", True))
    src_idx_base = len(items) + 1
    for s_i, src in enumerate(ctx.get("_point_cloud_sources") or []):
        pc_dir = str(src.get("point_cloud_dir") or "").strip()
        for tile in src.get("tiles") or []:
            tid = str(tile.get("tile_id") or "")
            if pc_dir:
                cand = provider_tile_file(
                    session_dir, pc_dir, tid, ctx.get("intermediate_ext")
                )
            else:
                cand = Path(str(tile.get("file") or ""))
            if cand is None or not cand.is_file():
                continue
            rp = str(cand.resolve())
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            bounds = tile.get("bounds") if trim_overlap else None
            core = (
                (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
                if bounds and len(bounds) == 4
                else None
            )
            items.append((src_idx_base + s_i, cand, core))

    return items


def barrier_merge_point_clouds(ctx: dict) -> dict:
    """Merge all wired point clouds and tiled streams into merged_cloud.laz."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    inputs = _collect_cloud_inputs(ctx)
    if not inputs:
        raise RuntimeError("Merge Point Clouds: no valid point cloud inputs connected")

    tag_src_id = bool(ctx.get("source_id_offset", True))
    out_dir = Path(str(ctx.get("session_dir") or ".")) / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "merged_cloud.laz"

    any_rgb = False
    max_pdrf = 0
    max_ver = (1, 2)
    min_x, min_y, min_z = math.inf, math.inf, math.inf
    first_header = None
    total_est = 0

    for _idx, p, _core in inputs:
        with laspy.open(str(p), laz_backend=_laz_backend()) as reader:
            hdr = reader.header
            if first_header is None:
                first_header = hdr
            pdrf = int(hdr.point_format.id)
            if pdrf in (2, 3, 5, 7, 8, 10):
                any_rgb = True
            max_pdrf = max(max_pdrf, pdrf)
            try:
                parts = tuple(int(v) for v in str(hdr.version).split(".")[:2])
                if parts > max_ver:
                    max_ver = parts
            except ValueError:
                pass
            if hdr.point_count > 0:
                min_x = min(min_x, float(hdr.mins[0]))
                min_y = min(min_y, float(hdr.mins[1]))
                min_z = min(min_z, float(hdr.mins[2]))
            total_est += int(hdr.point_count)

    if total_est == 0 or first_header is None:
        raise RuntimeError("Merge Point Clouds: all connected point clouds are empty")

    target_pdrf = _RGB_UPGRADE_MAP.get(max_pdrf, max_pdrf) if any_rgb else max_pdrf
    if target_pdrf >= 6 and max_ver < (1, 4):
        max_ver = (1, 4)

    out_header = laspy.LasHeader(
        version=f"{max_ver[0]}.{max_ver[1]}",
        point_format=target_pdrf,
    )
    out_header.scales = first_header.scales.copy()
    out_header.offsets = np.array(
        [
            math.floor(min_x) if math.isfinite(min_x) else 0.0,
            math.floor(min_y) if math.isfinite(min_y) else 0.0,
            math.floor(min_z) if math.isfinite(min_z) else 0.0,
        ],
        dtype=np.float64,
    )
    provenance.copy_product_vlrs(out_header, first_header)
    provenance.copy_header_identity(out_header, first_header)
    prov_doc = ctx.get("_provenance")
    provenance.fill_las_header(out_header, prov_doc)

    target_dims = set(out_header.point_format.dimension_names) - {"X", "Y", "Z"}
    written = 0

    with laspy.open(str(out_path), mode="w", header=out_header, laz_backend=_laz_backend()) as writer:
        for src_id, p, core in inputs:
            with laspy.open(str(p), laz_backend=_laz_backend()) as reader:
                for chunk in reader.chunk_iterator(1_000_000):
                    if core is not None:
                        x0, y0, x1, y1 = core
                        xs = np.asarray(chunk.x, dtype=np.float64)
                        ys = np.asarray(chunk.y, dtype=np.float64)
                        mask = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
                        if not np.any(mask):
                            continue
                        chunk = chunk[mask]
                    n = len(chunk)
                    if n == 0:
                        continue
                    out_rec = laspy.ScaleAwarePointRecord.zeros(
                        n,
                        point_format=out_header.point_format,
                        scales=out_header.scales,
                        offsets=out_header.offsets,
                    )
                    out_rec.x = chunk.x
                    out_rec.y = chunk.y
                    out_rec.z = chunk.z
                    src_dims = set(chunk.point_format.dimension_names)
                    for dim in target_dims & src_dims:
                        out_rec[dim] = chunk[dim]
                    if tag_src_id and "point_source_id" in target_dims:
                        out_rec["point_source_id"] = np.full(n, src_id, dtype=np.uint16)
                    writer.write_points(out_rec)
                    written += n

    provenance.write_sidecar(out_path, prov_doc)
    return {
        "file": str(out_path),
        "kind": "Point Cloud",
        "node": NODE_ID,
        "point_count": int(written),
    }
