# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Core Raster operation node: generate contour lines from a DTM mosaic."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from lynceus.nodes._paths import scoped_file
from lynceus.nodes.ports import PortType

logger = logging.getLogger(__name__)

NODE_ID = "lynceus.nodes.raster.ops.contour_lines"
NODE_NAME = "Contour Lines"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Contour Lines</b> -- Elevation Contours from a Terrain Raster<br><br>"
    "Extracts smooth vector elevation contour lines from any Digital Terrain "
    "Model (DTM) or elevation raster, tagging bold index contours ready for "
    "QGIS or CAD export.<br><br>"
    "<b>How it works:</b> Traces elevation intervals across the terrain raster, "
    "marks index contours (every Nth line) for map styling, gently smooths "
    "stair-stepped raster corners, and filters out tiny noise loops.<br><br>"
    "<b>Tips:</b> Connect a bare-earth DTM rather than a DSM for clean ground "
    "contours, then wire the output into <i>Export Vector</i> (AutoCAD DXF) to "
    "create true 3D contour polylines."
)

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.VECTOR,)

_CONTOUR_QML_SPEC: dict[str, Any] = {
    "type": "categorized",
    "field": "is_major",
    "name": "Contour Lines",
    "categories": [
        {
            "value": 0,
            "color": "#a88766",
            "label": "Minor contour",
            "line_width": 0.3,
        },
        {
            "value": 1,
            "color": "#5c3a21",
            "label": "Index contour",
            "line_width": 0.85,
        },
    ],
    "labeling": {
        "field": "elevation",
        "filter": '"is_major" = 1',
        "description": "Index contour elevation",
        "color": "#4a2e19",
        "font_size": 8.0,
        "buffer_color": "#ffffff",
        "buffer_size": 1.0,
    },
}

PROCESSING_SPECS = {
    "barrier_task": "barrier_contour_lines",
    "input_ports": ("raster",),
    "output_files": {"vector": "contours.gpkg"},
    "output_port": "vector",
    "output_globs": ("contours.gpkg", "contours.qml"),
    "qml": {
        "contours.gpkg": _CONTOUR_QML_SPEC,
    },
    "config_schema": {
        "interval_m": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.05,
            "maximum": 500.0,
            "step": 0.5,
            "label": "Contour interval (m)",
            "description": "Vertical spacing in meters between consecutive contour lines.",
            "impact": "Smaller intervals (e.g. 0.5-1 m) show fine micro-relief; larger intervals (5-10 m) stay legible on steep slopes and large sites.",
            "group": "Contours",
        },
        "major_every": {
            "type": "int",
            "default": 5,
            "minimum": 1,
            "maximum": 50,
            "step": 1,
            "label": "Index contour every N lines",
            "description": "Marks every Nth contour line as a bold major index contour in output attributes and styling.",
            "impact": "For a 1 m interval, setting 5 highlights every 5 m contour (5 m, 10 m, 15 m...).",
            "group": "Contours",
        },
        "simplify_tol_m": {
            "type": "float",
            "default": 0.25,
            "minimum": 0.0,
            "maximum": 50.0,
            "step": 0.1,
            "label": "Line smoothing tolerance (m)",
            "description": "Removes tiny zig-zag vertices along raster pixel stairs up to this distance (0 keeps pixel-exact lines).",
            "impact": "Values around 0.25-0.5 m give clean CAD/GIS curves and smaller files without shifting contour accuracy noticeably.",
            "group": "Geometry",
        },
        "min_length_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.0,
            "maximum": 500.0,
            "step": 1.0,
            "label": "Minimum contour length (m)",
            "description": "Discards tiny closed contour rings shorter than this length (0 keeps all rings).",
            "impact": "Removes isolated single-mound bumps and noise loops for cleaner topographic maps and CAD exports.",
            "group": "Geometry",
        },
    },
}




def _extract_contour_columns(
    dem: np.ndarray,
    transform,
    interval_m: float,
    major_every: int,
    simplify_tol_m: float,
    min_length_m: float,
) -> tuple[list[float], list[int], list[float], list]:
    """Extract contour lines via C++ contourpy + vectorized Shapely 2.0 ops."""
    import contourpy
    import shapely

    rows, cols = dem.shape
    if rows < 2 or cols < 2:
        return [], [], [], []

    valid = dem[np.isfinite(dem)]
    if valid.size == 0:
        return [], [], [], []

    z_min = float(valid.min())
    z_max = float(valid.max())
    start = np.ceil(z_min / interval_m) * interval_m
    if start <= z_min:
        start += interval_m
    if start > z_max:
        return [], [], [], []
    levels = np.arange(start, z_max + interval_m * 0.25, interval_m)

    xs = np.arange(cols, dtype=np.float64) + 0.5
    ys = np.arange(rows, dtype=np.float64) + 0.5
    cg = contourpy.contour_generator(
        x=xs, y=ys, z=dem, line_type=contourpy.LineType.Separate
    )

    a, b, c = float(transform.a), float(transform.b), float(transform.c)
    d_tr, e, f = float(transform.d), float(transform.e), float(transform.f)
    axis_aligned = (b == 0.0 and d_tr == 0.0)

    elevs: list[float] = []
    majors: list[int] = []
    lengths_out: list[float] = []
    geoms_out: list = []

    for level in levels:
        lvl = float(round(float(level), 6))
        lines = cg.lines(lvl)
        if not lines:
            continue
        valid_lines = [pts for pts in lines if len(pts) >= 2]
        if not valid_lines:
            continue
        lengths_arr = np.fromiter(
            (len(pts) for pts in valid_lines),
            dtype=np.intp,
            count=len(valid_lines),
        )
        stacked = np.concatenate(valid_lines, axis=0)
        if axis_aligned:
            coords = np.empty_like(stacked, dtype=np.float64)
            coords[:, 0] = a * stacked[:, 0] + c
            coords[:, 1] = e * stacked[:, 1] + f
        else:
            coords = np.column_stack((
                a * stacked[:, 0] + b * stacked[:, 1] + c,
                d_tr * stacked[:, 0] + e * stacked[:, 1] + f,
            ))
        indices = np.repeat(
            np.arange(len(valid_lines), dtype=np.intp), lengths_arr
        )
        geoms = np.atleast_1d(shapely.linestrings(coords, indices=indices))
        if simplify_tol_m > 0.0:
            geoms = shapely.simplify(geoms, simplify_tol_m, preserve_topology=False)
        lens = shapely.length(geoms)
        keep = (~shapely.is_empty(geoms)) & (lens >= min_length_m)
        if not np.any(keep):
            continue

        kept_geoms = geoms[keep]
        kept_lens = np.round(lens[keep], 3)
        n_kept = int(kept_geoms.size)
        idx_step = int(round(lvl / interval_m))
        is_major = 1 if (major_every > 0 and idx_step % major_every == 0) else 0

        elevs.extend([lvl] * n_kept)
        majors.extend([is_major] * n_kept)
        lengths_out.extend(kept_lens.tolist())
        geoms_out.extend(kept_geoms.tolist())

    return elevs, majors, lengths_out, geoms_out


def _extract_contours(
    dem: np.ndarray,
    transform,
    interval_m: float,
    major_every: int,
    simplify_tol_m: float,
    min_length_m: float,
) -> list[dict[str, Any]]:
    elevs, majors, lengths, geoms = _extract_contour_columns(
        dem, transform, interval_m, major_every, simplify_tol_m, min_length_m
    )
    return [
        {
            "elevation": el,
            "is_major": mj,
            "length_m": ln,
            "geometry": gm,
        }
        for el, mj, ln, gm in zip(elevs, majors, lengths, geoms, strict=True)
    ]


def _merge_window_contours(
    elevs: list[float],
    majors: list[int],
    geoms: list,
    *,
    min_length_m: float,
) -> tuple[list[float], list[int], list[float], list]:
    """Merge contour segments split across 2048 px window boundaries."""
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import linemerge

    grouped: dict[tuple[float, int], list] = {}
    for el, mj, gm in zip(elevs, majors, geoms, strict=True):
        grouped.setdefault((el, mj), []).append(gm)

    out_elevs: list[float] = []
    out_majors: list[int] = []
    out_lengths: list[float] = []
    out_geoms: list = []
    for (el, mj), parts in grouped.items():
        merged = linemerge(parts) if len(parts) > 1 else parts[0]
        lines = (
            list(merged.geoms)
            if isinstance(merged, MultiLineString)
            else [merged]
        )
        for line in lines:
            if not isinstance(line, LineString) or line.is_empty:
                continue
            length = float(line.length)
            if length < min_length_m:
                continue
            out_elevs.append(el)
            out_majors.append(mj)
            out_lengths.append(length)
            out_geoms.append(line)
    return out_elevs, out_majors, out_lengths, out_geoms


def barrier_contour_lines(ctx: dict) -> dict:
    """Generate elevation contour lines (GeoPackage) from a wired DTM mosaic."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window

    session = Path(ctx["session_dir"])
    dtm_path = Path(
        ctx.get("dtm_mosaic_path")
        or ctx.get("in0_path")
        or ctx.get("raster_path")
        or str(session / "dtm_mosaic.tif")
    )
    if not dtm_path.is_file():
        raise FileNotFoundError(f"DTM mosaic not found: {dtm_path}")

    out_path = Path(scoped_file(ctx, "contours.gpkg"))
    interval_m = max(0.05, float(ctx.get("interval_m", 1.0)))
    major_every = max(1, int(ctx.get("major_every", 5)))
    simplify_tol_m = max(0.0, float(ctx.get("simplify_tol_m", 0.25)))
    min_length_m = max(0.0, float(ctx.get("min_length_m", 2.0)))

    all_elevs: list[float] = []
    all_majors: list[int] = []
    all_lengths: list[float] = []
    all_geoms: list = []
    crs = None
    win_size = 2048
    multi_window = False
    with rasterio.open(dtm_path) as src:
        crs = src.crs
        nodata = src.nodata
        nodata_f = float(nodata) if nodata is not None else None
        multi_window = src.width > win_size or src.height > win_size
        for row_off in range(0, src.height, win_size):
            h = min(win_size + 1, src.height - row_off)
            for col_off in range(0, src.width, win_size):
                w = min(win_size + 1, src.width - col_off)
                win = Window(col_off, row_off, w, h)
                raw = src.read(1, window=win)
                valid = np.isfinite(raw)
                if nodata_f is not None:
                    valid &= raw != nodata_f
                if not valid.any():
                    continue
                arr = raw.astype(np.float64, copy=True)
                arr[~valid] = np.nan
                win_tr = src.window_transform(win)
                elevs, majors, lengths, geoms = _extract_contour_columns(
                    arr,
                    win_tr,
                    interval_m=interval_m,
                    major_every=major_every,
                    simplify_tol_m=simplify_tol_m,
                    min_length_m=min_length_m,
                )
                all_elevs.extend(elevs)
                all_majors.extend(majors)
                all_lengths.extend(lengths)
                all_geoms.extend(geoms)

    if multi_window and all_geoms:
        all_elevs, all_majors, all_lengths, all_geoms = _merge_window_contours(
            all_elevs, all_majors, all_geoms, min_length_m=min_length_m
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {
            "elevation": all_elevs,
            "is_major": all_majors,
            "length_m": all_lengths,
            "geometry": all_geoms,
        },
        geometry="geometry",
        crs=crs,
    )
    gdf.to_file(str(out_path), driver="GPKG")

    try:
        from lynceus.processing.qml_style import style_categorized_vector_file

        style_categorized_vector_file(
            str(out_path),
            field=_CONTOUR_QML_SPEC["field"],
            categories=_CONTOUR_QML_SPEC["categories"],
            name=_CONTOUR_QML_SPEC["name"],
            labeling=_CONTOUR_QML_SPEC["labeling"],
        )
    except Exception as exc:
        logger.debug("Contour QML sidecar skipped: %s", exc)

    return {
        "file": str(out_path),
        "vector": str(out_path),
        "kind_label": "Contour Lines",
        "kind_group": "Vector",
        "count": len(gdf),
    }
