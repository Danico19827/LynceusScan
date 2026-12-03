# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Core LiDAR analysis node: georeferenced scan boundary polygon from point cloud."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from lynceus.nodes._paths import scoped_dir, scoped_file
from lynceus.nodes._point_source import clean_crs, point_src
from lynceus.nodes.ports import PortType

logger = logging.getLogger(__name__)

NODE_ID = "lynceus.nodes.lidar.analysis.scan_boundary"
NODE_NAME = "Scan Area & Perimeter"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Analysis"
NODE_DESCRIPTION = (
    "<b>Scan Area &amp; Perimeter</b> -- Actual Covered Footprint<br><br>"
    "Traces the true geographic footprint covered by your point cloud as a "
    "clean vector polygon or outline (excluding empty diagonal corners from the "
    "file header) and saves it to a GeoPackage.<br><br>"
    "<b>How it works:</b> Detects which grid cells contain actual LiDAR "
    "points, merges contiguous covered cells, fills small interior pinholes, "
    "and simplifies staircase edges into smooth vector geometry.<br><br>"
    "<b>Tips:</b> Great for clipping satellite imagery to your exact drone or "
    "airborne LiDAR survey area, or reporting accurate surveyed hectares."
)
INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "tile_task": "tile_scan_boundary",
    "barrier_task": "consolidate_scan_boundary",
    "tile_weight_factor": 0.25,
    "output_files": {"vector": "scan_boundary.gpkg"},
    "output_port": "vector",
    "output_globs": ("scan_boundary.gpkg",),
    "config_schema": {
        "output_mode": {
            "type": "str",
            "default": "polygon",
            "label": "Geometry output",
            "options": [
                ("Polygon (filled covered area)", "polygon"),
                ("Perimeter (outline boundary only)", "perimeter"),
            ],
            "option_hints": {
                "polygon": "Creates filled polygons -- ideal for area calculation in hectares or clipping imagery/rasters.",
                "perimeter": "Exports just the boundary contour lines -- useful as a clean map overlay border.",
            },
            "description": "Whether to export filled footprint polygons or boundary lines only.",
            "impact": "Use Polygon to mask rasters or compute hectares; choose Perimeter for thin cartographic outlines.",
            "group": "Boundary",
        },
        "cell_size_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.25,
            "maximum": 100.0,
            "step": 0.5,
            "label": "Footprint grid size (m)",
            "description": "Grid spacing in meters used to detect where points exist.",
            "impact": "Smaller values (0.5-2 m) hug tight scan edges and clearings closely; larger values (5-10 m) bridge sparse flight gaps into one smoother outer shape.",
            "group": "Boundary",
        },
        "min_hole_area_m2": {
            "type": "float",
            "default": 25.0,
            "minimum": 0.0,
            "maximum": 100000.0,
            "step": 5.0,
            "label": "Fill small holes up to (m²)",
            "description": "Closes interior gaps smaller than this area in square meters.",
            "impact": "Removes tiny empty holes over lakes or shadows while keeping large un-flown courtyards intact. Set to 0 to keep every hole.",
            "group": "Geometry",
        },
        "simplify_tol_m": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "step": 0.5,
            "label": "Border smoothing tolerance (m)",
            "description": "Simplification tolerance in meters for cleaning jagged grid staircase steps.",
            "impact": "Higher values produce lightweight polygons with fewer vertices; 0 preserves exact pixel step corners.",
            "group": "Geometry",
            "advanced": True,
        },
    },
}




def _occupancy_polygons(
    x: np.ndarray,
    y: np.ndarray,
    cell_size_m: float,
) -> list[Any]:
    """Rasterize XY points to an occupancy mask and vectorize covered cells."""
    if x.size == 0:
        return []
    x_min = float(np.floor(x.min() / cell_size_m) * cell_size_m)
    y_max = float(np.ceil(y.max() / cell_size_m) * cell_size_m)
    x_max = float(np.ceil(x.max() / cell_size_m) * cell_size_m)
    y_min = float(np.floor(y.min() / cell_size_m) * cell_size_m)

    ncols = max(1, int(np.ceil((x_max - x_min) / cell_size_m)) + 1)
    nrows = max(1, int(np.ceil((y_max - y_min) / cell_size_m)) + 1)
    cols = np.clip(((x - x_min) / cell_size_m).astype(np.int64), 0, ncols - 1)
    rows = np.clip(((y_max - y) / cell_size_m).astype(np.int64), 0, nrows - 1)

    mask = np.zeros((nrows, ncols), dtype=np.uint8)
    mask[rows, cols] = 1
    return _mask_to_polygons(mask, x_min, y_max, cell_size_m)


def _strip_small_holes(geom, min_hole_area_m2: float):
    from shapely.geometry import MultiPolygon, Polygon

    if min_hole_area_m2 <= 0.0:
        return geom

    def _clean_poly(poly: Polygon) -> Polygon:
        kept_interiors = [
            ring for ring in poly.interiors if Polygon(ring).area >= min_hole_area_m2
        ]
        return Polygon(poly.exterior, kept_interiors)

    if isinstance(geom, Polygon):
        return _clean_poly(geom)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([_clean_poly(p) for p in geom.geoms])
    return geom


def _mask_to_polygons(
    mask: np.ndarray, x_min: float, y_max: float, cell_size_m: float
) -> list[Any]:
    """Vectorize an occupied uint8 mask into merged polygons."""
    from affine import Affine
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    if not mask.any():
        return []
    transform = Affine(cell_size_m, 0.0, x_min, 0.0, -cell_size_m, y_max)
    polys = [
        shape(geom)
        for geom, val in shapes(mask, mask=(mask == 1), transform=transform)
        if val == 1
    ]
    if not polys:
        return []
    merged = unary_union(polys)
    return [merged] if not merged.is_empty else []


def tile_scan_boundary(tile: dict, ctx: dict) -> dict:
    """Compute per-tile occupancy boundary polygon via chunked streaming."""
    import geopandas as gpd
    import laspy

    from lynceus.processing.tiler import _laz_backend

    cell_size_m = max(0.25, float(ctx.get("cell_size_m", 2.0)))
    src_path = point_src(tile, ctx)
    has_core = (
        "core_x_min" in tile
        and "core_x_max" in tile
        and "core_y_min" in tile
        and "core_y_max" in tile
    )
    if has_core:
        cx_min = float(tile["core_x_min"])
        cx_max = float(tile["core_x_max"])
        cy_min = float(tile["core_y_min"])
        cy_max = float(tile["core_y_max"])

    n_pts = 0
    polys: list[Any] = []
    with laspy.open(str(src_path), laz_backend=_laz_backend()) as reader:
        header = reader.header
        bx0, by0 = (cx_min, cy_min) if has_core else (float(header.mins[0]), float(header.mins[1]))
        bx1, by1 = (cx_max, cy_max) if has_core else (float(header.maxs[0]), float(header.maxs[1]))
        valid_bounds = (
            math.isfinite(bx0)
            and math.isfinite(bx1)
            and math.isfinite(by0)
            and math.isfinite(by1)
            and bx1 >= bx0
            and by1 >= by0
        )
        mask: np.ndarray | None = None
        if valid_bounds:
            x_min = float(math.floor(bx0 / cell_size_m) * cell_size_m)
            x_max = float(math.ceil(bx1 / cell_size_m) * cell_size_m)
            y_min = float(math.floor(by0 / cell_size_m) * cell_size_m)
            y_max = float(math.ceil(by1 / cell_size_m) * cell_size_m)
            ncols = max(1, int(math.ceil((x_max - x_min) / cell_size_m)) + 1)
            nrows = max(1, int(math.ceil((y_max - y_min) / cell_size_m)) + 1)
            if nrows * ncols <= 64_000_000:
                mask = np.zeros((nrows, ncols), dtype=np.uint8)

        xs_fallback: list[np.ndarray] = []
        ys_fallback: list[np.ndarray] = []
        for chunk in reader.chunk_iterator(2_000_000):
            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)
            if has_core:
                in_core = (
                    (x >= cx_min)
                    & (x <= cx_max)
                    & (y >= cy_min)
                    & (y <= cy_max)
                )
                x = x[in_core]
                y = y[in_core]
            if x.size == 0:
                continue
            n_pts += int(x.size)
            if mask is not None:
                if not has_core and (
                    float(x.min()) < x_min
                    or float(x.max()) > x_max
                    or float(y.min()) < y_min
                    or float(y.max()) > y_max
                ):
                    # Stale LAS header bounds: fall back to full coordinate extent.
                    mask = None
                else:
                    cols = np.clip(((x - x_min) / cell_size_m).astype(np.int64), 0, ncols - 1)
                    rows = np.clip(((y_max - y) / cell_size_m).astype(np.int64), 0, nrows - 1)
                    mask[rows, cols] = 1
            if mask is None:
                xs_fallback.append(x)
                ys_fallback.append(y)

        if mask is not None:
            if n_pts > 0:
                polys = _mask_to_polygons(mask, x_min, y_max, cell_size_m)
        elif xs_fallback:
            polys = _occupancy_polygons(
                np.concatenate(xs_fallback),
                np.concatenate(ys_fallback),
                cell_size_m=cell_size_m,
            )

    tile_id = str(tile.get("tile_id") or "tile")
    out_path = scoped_dir(ctx, "scan_boundary") / f"boundary_{tile_id}.gpkg"
    crs = clean_crs(ctx.get("crs"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if polys:
        gdf = gpd.GeoDataFrame(
            [{"point_count": n_pts, "geometry": g} for g in polys],
            crs=crs,
        )
    else:
        gdf = gpd.GeoDataFrame(
            {"point_count": [], "geometry": []},
            geometry="geometry",
            crs=crs,
        )
    gdf.to_file(str(out_path), driver="GPKG")
    return {
        "tile_id": tile_id,
        "node": NODE_ID,
        "output": str(out_path),
        "point_count": n_pts,
    }


def consolidate_scan_boundary(ctx: dict) -> dict:
    """Dissolve per-tile polygons into a georeferenced scan area or perimeter."""
    import json
    import geopandas as gpd
    from shapely.ops import unary_union

    tile_paths = sorted(scoped_dir(ctx, "scan_boundary").glob("boundary_*.gpkg"))
    out_path = Path(scoped_file(ctx, "scan_boundary.gpkg"))
    output_mode = str(ctx.get("output_mode", "polygon")).strip().lower()
    min_hole_area_m2 = max(0.0, float(ctx.get("min_hole_area_m2", 25.0)))
    simplify_tol_m = max(0.0, float(ctx.get("simplify_tol_m", 1.0)))

    geoms = []
    total_pts = 0
    crs = clean_crs(ctx.get("crs"))
    for vpath in tile_paths:
        sub = gpd.read_file(str(vpath))
        if crs is None and sub.crs is not None:
            crs = sub.crs
        if not sub.empty and "point_count" in sub.columns:
            total_pts += int(sub["point_count"].iloc[0])
        geoms.extend([g for g in sub.geometry if g is not None and not g.is_empty])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_perimeter = output_mode == "perimeter"
    default_metric = "perimeter_m" if is_perimeter else "area_ha"
    if geoms:
        merged = unary_union(geoms)
        merged = _strip_small_holes(merged, min_hole_area_m2)
        if simplify_tol_m > 0.0:
            merged = merged.simplify(simplify_tol_m, preserve_topology=True)
        area_m2 = float(merged.area)
        area_ha = area_m2 / 10_000.0
        perimeter_m = float(merged.length)
        density = (total_pts / area_m2) if area_m2 > 0.0 else 0.0
        if is_perimeter:
            row = {
                "perimeter_m": round(perimeter_m, 2),
                "area_ha": round(area_ha, 4),
                "area_m2": round(area_m2, 2),
                "point_count": int(total_pts),
                "geometry": merged.boundary,
            }
        else:
            row = {
                "area_ha": round(area_ha, 4),
                "area_m2": round(area_m2, 2),
                "perimeter_m": round(perimeter_m, 2),
                "point_count": int(total_pts),
                "mean_density_pts_m2": round(density, 2),
                "geometry": merged,
            }
        gdf = gpd.GeoDataFrame([row], crs=crs)
    else:
        gdf = gpd.GeoDataFrame(
            {
                "area_ha": [],
                "area_m2": [],
                "perimeter_m": [],
                "point_count": [],
                "geometry": [],
            },
            geometry="geometry",
            crs=crs,
        )
    gdf.to_file(str(out_path), driver="GPKG")

    meta_path = Path(f"{out_path}.meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "default_metric": default_metric,
                "metrics_computed": [
                    "perimeter_m" if is_perimeter else "area_ha",
                    "area_ha" if is_perimeter else "area_m2",
                    "area_m2" if is_perimeter else "perimeter_m",
                    "point_count",
                    *([] if is_perimeter else ["mean_density_pts_m2"]),
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    result: dict[str, Any] = {
        "file": str(out_path),
        "node": NODE_ID,
        "kind_label": "Scan Area & Perimeter",
        "kind_group": "Vector",
    }
    if geoms and area_m2 > 0.0:
        result["area_m2"] = round(area_m2, 3)
    return result
