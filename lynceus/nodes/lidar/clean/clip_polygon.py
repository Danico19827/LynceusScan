# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Clip by Polygon (area-of-interest mask).

Keeps only points inside a WKT polygon (plus an optional outward buffer)
and physically deletes the rest, tile by tile. The polygon is read as
planar XY in the cloud CRS: no reprojection is applied, so WKT
coordinates must already match the survey CRS.
"""

from __future__ import annotations

import functools
from pathlib import Path

from lynceus.nodes._point_source import clean_crs, point_src, run_clean
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.clean.clip_polygon"
NODE_NAME = "Clip by Polygon"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Clip by Polygon</b> -- Area of Interest Crop<br><br>"
    "Keeps only LiDAR points falling inside your study-area polygon (plus an "
    "optional safety margin) and discards everything outside.<br><br>"
    "<b>How it works:</b> Uses a connected vector layer from the optional "
    "<i>Vector</i> input port (reprojecting it automatically to match the point "
    "cloud coordinate system) or falls back to a pasted WKT polygon string.<br><br>"
    "<b>Tips:</b> Connect an <i>Input Vector</i> node (GeoPackage, Shapefile, "
    "or GeoJSON) for convenience, and add a small 5-10 m buffer if you plan "
    "to classify ground near the boundary."
)

INPUTS = (
    PortType.POINT_CLOUD,
    PortDef(PortType.VECTOR, required=False),
)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_clip_polygon",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clip_polygon",
    "output_globs": ("clip_polygon/**/*.laz",),
    "config_schema": {
        "buffer_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1000.0,
            "label": "Outward safety margin (m)",
            "description": "Optional outward expansion in meters added around the polygon edge before clipping.",
            "impact": "Add a small buffer (5-20 m) to prevent edge artifacts if terrain classification or smoothing runs afterwards; leave at 0 for an exact cut.",
            "group": "Area",
        },
        "polygon_wkt": {
            "type": "str",
            "default": "",
            "label": "WKT polygon (when no Vector wired)",
            "description": "Optional Well-Known Text polygon in the point cloud's coordinate system when no vector layer is connected.",
            "impact": "Ignored whenever a Vector input is wired. When used standalone, leaving this empty stops the run cleanly so points are not lost by mistake.",
            "group": "Area",
        },
    },
}




def _load_polygon(wkt: str, buffer_m: float):
    """Parse and buffer the AOI polygon, failing loud on bad input."""
    import shapely

    text = (wkt or "").strip()
    if not text:
        raise RuntimeError(
            f"{NODE_ID}: polygon_wkt is empty; paste a WKT polygon "
            "instead of clipping nothing"
        )
    try:
        geom = shapely.from_wkt(text)
    except Exception as exc:
        raise RuntimeError(
            f"{NODE_ID}: polygon_wkt is not valid WKT ({exc})"
        ) from exc
    if geom.is_empty:
        raise RuntimeError(f"{NODE_ID}: polygon_wkt is an empty geometry")
    if buffer_m and float(buffer_m) > 0:
        geom = geom.buffer(float(buffer_m))
    return geom


@functools.lru_cache(maxsize=16)
def _load_vector_polygon_cached(
    vector_path: str,
    mtime_ns: int,
    target_crs: str,
    buffer_m: float,
):
    """Read, optionally reproject, union, and buffer polygonal AOI features."""
    del mtime_ns  # Cache invalidation key only.
    import pyogrio
    import pyproj
    import shapely

    gdf = pyogrio.read_dataframe(vector_path)
    if gdf.empty:
        raise RuntimeError(f"{NODE_ID}: wired vector AOI contains 0 features")

    valid = gdf.geometry.notna() & ~gdf.geometry.is_empty
    gdf = gdf.loc[valid]
    if gdf.empty:
        raise RuntimeError(f"{NODE_ID}: wired vector AOI has only empty geometries")

    if target_crs and gdf.crs is not None:
        src_crs = pyproj.CRS.from_user_input(gdf.crs)
        dst_crs = pyproj.CRS.from_user_input(target_crs)
        if src_crs != dst_crs:
            gdf = gdf.to_crs(dst_crs)

    polys = [
        g for g in gdf.geometry.tolist()
        if getattr(g, "geom_type", "") in ("Polygon", "MultiPolygon")
    ]
    if not polys:
        raise RuntimeError(
            f"{NODE_ID}: wired vector AOI must contain Polygon or MultiPolygon features"
        )
    geom = shapely.unary_union(polys)
    if geom.is_empty:
        raise RuntimeError(f"{NODE_ID}: union of wired vector AOI polygons is empty")
    if buffer_m and buffer_m > 0.0:
        geom = shapely.buffer(geom, float(buffer_m))
    return geom


def _load_vector_polygon(vector_path: str, target_crs: str | None, buffer_m: float):
    """Cache-aware loader for wired AOI GeoPackages."""
    path = Path(vector_path)
    if not path.is_file():
        raise RuntimeError(f"{NODE_ID}: wired vector AOI not found: {vector_path}")
    mtime_ns = path.stat().st_mtime_ns
    return _load_vector_polygon_cached(
        str(path), mtime_ns, target_crs or "", float(buffer_m or 0.0)
    )


def _tile_crs(tile: dict, ctx: dict) -> str | None:
    """Resolve the point-cloud tile CRS string (header first, ctx fallback)."""
    import laspy

    src_path = point_src(tile, ctx)
    try:
        with laspy.open(src_path) as fh:
            parsed = fh.header.parse_crs()
            if parsed is not None:
                return str(parsed)
    except Exception:
        pass
    return clean_crs(ctx.get("crs"))


def tile_clip_polygon(tile: dict, ctx: dict) -> dict:
    """Keep points inside the wired AOI vector or WKT polygon; drop the rest."""
    import numpy as np
    import shapely

    buffer_m = float(ctx.get("buffer_m", 0.0) or 0.0)
    vector_path = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    if vector_path:
        target_crs = _tile_crs(tile, ctx)
        geom = _load_vector_polygon(vector_path, target_crs, buffer_m)
    else:
        geom = _load_polygon(str(ctx.get("polygon_wkt", "")), buffer_m)

    def mask_fn(record) -> np.ndarray:
        x = np.asarray(record.x, dtype=np.float64)
        y = np.asarray(record.y, dtype=np.float64)
        if x.size == 0:
            return np.zeros(0, dtype=bool)
        # The geometry parsed cleanly above; a failure here is a real
        # bug and must fail the tile, never pass silently.
        return np.asarray(shapely.covers(geom, shapely.points(x, y)),
                         dtype=bool)

    return run_clean(tile, ctx, NODE_ID, "clip_polygon", mask_fn,
                     force_remove=True)
