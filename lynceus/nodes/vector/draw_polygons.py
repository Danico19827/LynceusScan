# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Draw Polygons (interactive satellite-map polygon digitizer)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.draw_polygons"
NODE_NAME = "Draw Polygons"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>Draw Polygons</b> -- Create Georeferenced Polygons on a Satellite Map<br><br>"
    "Opens an interactive 2D map with high-resolution satellite imagery (Esri World "
    "Imagery, EOX Sentinel-2 10 m, OpenStreetMap, OpenTopoMap, CyclOSM) so you can "
    "digitize one or more georeferenced polygons directly inside your workflow.<br><br>"
    "<b>Tools included:</b> Free polygon, freehand/curved drawing, rectangle, circle, "
    "vertex editing (move, insert midpoint, delete), curve smoothing, polygon split/cut, "
    "fill/outline toggle, and per-polygon labels.<br><br>"
    "<b>Tips:</b> Enable <b>Group polygons by label</b> to merge multiple polygons with "
    "the same label (e.g. 'Trees') into a single MultiPolygon feature."
)

INPUTS = ()
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_draw_polygons",
    "output_port": "vector",
    "output_globs": ("*/vector.gpkg",),
    "session_file": "vector.gpkg",
    "memory_factor": 1.5,
    "config_schema": {
        "basemap": {
            "type": "choice",
            "default": "satellite",
            "choices": [
                ("satellite", "Satellite Hi-Res (Esri)"),
                ("satellite_eox", "Satellite 10m (EOX Sentinel-2)"),
                ("osm", "Streets (OpenStreetMap)"),
                ("topo", "Topographic (OpenTopoMap)"),
                ("cyclosm", "Terrain & Paths (CyclOSM)"),
            ],
            "label": "Basemap layer",
            "description": "Default background imagery shown when opening the interactive map editor.",
            "group": "Map",
        },
        "group_by_label": {
            "type": "bool",
            "default": False,
            "label": "Group polygons by label",
            "description": "Dissolve polygons sharing the same label into a single MultiPolygon feature.",
            "group": "Output",
        },
        "target_crs": {
            "type": "str",
            "default": "auto",
            "label": "Output CRS",
            "description": (
                "Leave as 'auto' to assign the standard WGS 84 / UTM zone for "
                "the polygon location (e.g. EPSG:32720), or enter any explicit "
                "CRS (e.g. EPSG:4326, EPSG:3857, EPSG:5345)."
            ),
            "group": "Output",
        },
    },
}

_EARTH_RADIUS_M = 6378137.0


def empty_feature_collection() -> dict:
    """Return an empty GeoJSON FeatureCollection dict."""
    return {"type": "FeatureCollection", "features": []}


def normalize_feature_collection(raw) -> dict:
    """Coerce dict or JSON string into a clean GeoJSON FeatureCollection."""
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return empty_feature_collection()
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return empty_feature_collection()
    if not isinstance(raw, dict) or raw.get("type") != "FeatureCollection":
        return empty_feature_collection()
    features = raw.get("features")
    if not isinstance(features, list):
        return empty_feature_collection()
    clean: list[dict] = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry")
        if not isinstance(geom, dict):
            continue
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if gtype not in ("Polygon", "MultiPolygon") or not coords:
            continue
        props = feat.get("properties")
        clean.append(
            {
                "type": "Feature",
                "properties": dict(props) if isinstance(props, dict) else {},
                "geometry": {"type": gtype, "coordinates": coords},
            }
        )
    return {"type": "FeatureCollection", "features": clean}


def geodesic_ring_area_m2(ring: list[tuple[float, float]] | list[list[float]]) -> float:
    """Approximate geodesic area (m²) of a lon/lat ring using spherical excess.

    Pure-math implementation (no pyproj/GDAL) so the GUI can display live area
    without loading a second PROJ stack.
    """
    n = len(ring)
    if n < 3:
        return 0.0
    pts = [(float(p[0]), float(p[1])) for p in ring]
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    total = 0.0
    for i in range(len(pts) - 1):
        lon1, lat1 = math.radians(pts[i][0]), math.radians(pts[i][1])
        lon2, lat2 = math.radians(pts[i + 1][0]), math.radians(pts[i + 1][1])
        total += (lon2 - lon1) * (2.0 + math.sin(lat1) + math.sin(lat2))
    return abs(total * (_EARTH_RADIUS_M ** 2) / 2.0)


def feature_area_m2(feature: dict) -> float:
    """Total geodesic area (m²) of a GeoJSON Polygon or MultiPolygon feature."""
    geom = feature.get("geometry") or {}
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon":
        if not coords:
            return 0.0
        outer = geodesic_ring_area_m2(coords[0])
        holes = sum(geodesic_ring_area_m2(h) for h in coords[1:])
        return max(0.0, outer - holes)
    if gtype == "MultiPolygon":
        total = 0.0
        for poly in coords:
            if not poly:
                continue
            outer = geodesic_ring_area_m2(poly[0])
            holes = sum(geodesic_ring_area_m2(h) for h in poly[1:])
            total += max(0.0, outer - holes)
        return total
    return 0.0


def format_area(area_m2: float) -> str:
    """Human-readable metric area label (m², ha, or km²)."""
    if area_m2 < 10_000.0:
        return f"{area_m2:,.0f} m\u00b2"
    ha = area_m2 / 10_000.0
    if ha < 100.0:
        return f"{ha:,.2f} ha"
    if ha < 10_000.0:
        return f"{ha:,.1f} ha"
    return f"{area_m2 / 1_000_000.0:,.2f} km\u00b2"


def smooth_ring_chaikin(
    ring: list[tuple[float, float]], iterations: int = 2
) -> list[tuple[float, float]]:
    """Corner-cutting Chaikin smoothing on a closed lon/lat polygon ring."""
    pts = [(float(x), float(y)) for x, y in ring]
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    for _ in range(max(1, int(iterations))):
        out: list[tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        pts = out
    pts.append(pts[0])
    return pts


def rectangle_ring_lonlat(
    lon0: float, lat0: float, lon1: float, lat1: float
) -> list[tuple[float, float]]:
    """Return a closed 5-point lon/lat ring for an axis-aligned rectangle."""
    minx, maxx = min(lon0, lon1), max(lon0, lon1)
    miny, maxy = min(lat0, lat1), max(lat0, lat1)
    return [
        (minx, miny),
        (maxx, miny),
        (maxx, maxy),
        (minx, maxy),
        (minx, miny),
    ]


def circle_ring_lonlat(
    center_lon: float,
    center_lat: float,
    radius_m: float,
    segments: int = 48,
) -> list[tuple[float, float]]:
    """Return a closed lon/lat ring approximating a geodesic circle."""
    radius_m = max(1.0, float(radius_m))
    segments = max(12, int(segments))
    lat_rad = math.radians(center_lat)
    dlat = math.degrees(radius_m / _EARTH_RADIUS_M)
    cos_lat = max(1e-6, math.cos(lat_rad))
    dlon = dlat / cos_lat
    pts: list[tuple[float, float]] = []
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        pts.append(
            (center_lon + dlon * math.cos(ang), center_lat + dlat * math.sin(ang))
        )
    pts.append(pts[0])
    return pts


def split_polygon_ring_by_line(
    ring: list[tuple[float, float]],
    line_pts: list[tuple[float, float]],
) -> list[list[tuple[float, float]]]:
    """Split a polygon ring with a 2+ point cut line using shapely (no PROJ)."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import split

    if len(ring) < 3 or len(line_pts) < 2:
        return []
    poly = Polygon(ring)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return []
    cutter = LineString(line_pts)
    result = split(poly, cutter)
    out: list[list[tuple[float, float]]] = []
    for geom in getattr(result, "geoms", ()):
        if geom.geom_type == "Polygon" and not geom.is_empty:
            coords = [(float(x), float(y)) for x, y in geom.exterior.coords]
            if len(coords) >= 4:
                out.append(coords)
    return out


def summarize_feature_collection(raw) -> tuple[int, float]:
    """Return ``(polygon_count, total_area_m2)`` for a GeoJSON FeatureCollection."""
    fc = normalize_feature_collection(raw)
    feats = fc["features"]
    total = sum(feature_area_m2(f) for f in feats)
    return len(feats), total


def auto_utm_epsg(lon: float, lat: float) -> str:
    """Return the standard WGS 84 / UTM (or polar stereographic) EPSG code."""
    lon_f = float(lon)
    lat_f = float(lat)
    if lat_f >= 84.0:
        return "EPSG:3413"
    if lat_f <= -80.0:
        return "EPSG:3031"
    zone = int(math.floor((lon_f + 180.0) / 6.0)) % 60 + 1
    prefix = 32600 if lat_f >= 0.0 else 32700
    return f"EPSG:{prefix + zone}"


def _feature_collection_bounds_lonlat(
    raw,
) -> tuple[float, float, float, float] | None:
    """Return ``(min_lon, min_lat, max_lon, max_lat)`` across all features, or None."""
    fc = normalize_feature_collection(raw)
    min_lon = float("inf")
    min_lat = float("inf")
    max_lon = float("-inf")
    max_lat = float("-inf")
    found = False
    for feat in fc["features"]:
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        rings = (
            [coords[0]]
            if gtype == "Polygon" and coords and coords[0]
            else [p[0] for p in coords if p and p[0]]
            if gtype == "MultiPolygon"
            else []
        )
        for ring in rings:
            for pt in ring:
                lon_f = float(pt[0])
                lat_f = float(pt[1])
                if math.isfinite(lon_f) and math.isfinite(lat_f):
                    min_lon = min(min_lon, lon_f)
                    max_lon = max(max_lon, lon_f)
                    min_lat = min(min_lat, lat_f)
                    max_lat = max(max_lat, lat_f)
                    found = True
    if not found:
        return None
    return (min_lon, min_lat, max_lon, max_lat)


def feature_collection_centroid_lonlat(raw) -> tuple[float, float] | None:
    """Return bounding-box midpoint ``(lon, lat)`` of all features, or None."""
    bounds = _feature_collection_bounds_lonlat(raw)
    if bounds is None:
        return None
    min_lon, min_lat, max_lon, max_lat = bounds
    return (min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0


def resolve_target_crs(raw, target_crs: str | None = "auto") -> str:
    """Resolve ``'auto'`` to UTM EPSG for local extents, or ``EPSG:4326`` for wide/polar extents."""
    cleaned = str(target_crs or "").strip()
    if cleaned and cleaned.lower() != "auto":
        return cleaned
    bounds = _feature_collection_bounds_lonlat(raw)
    if bounds is None:
        return "EPSG:4326"
    min_lon, min_lat, max_lon, max_lat = bounds
    if (max_lon - min_lon) > 12.0 or min_lat <= -80.0 or max_lat >= 84.0:
        return "EPSG:4326"
    return auto_utm_epsg((min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0)


def barrier_draw_polygons(ctx: dict) -> dict:
    """Materialize drawn georeferenced polygons as a canonical GeoPackage."""
    import geopandas as gpd
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from lynceus.nodes._paths import node_dir_name
    from lynceus.processing import provenance

    fc = normalize_feature_collection(ctx.get("features_geojson"))
    feats = fc["features"]
    if not feats:
        raise RuntimeError(
            f"{NODE_NAME}: no polygons drawn yet — click 'Open Map Editor...' "
            "on the node to draw at least one polygon."
        )

    rows: list[dict] = []
    warnings: list[str] = []
    for idx, feat in enumerate(feats, start=1):
        geom = shape(feat["geometry"])
        if not geom.is_valid:
            geom = geom.buffer(0)
            warnings.append(f"Polygon #{idx} had self-intersections and was repaired.")
        if geom.is_empty:
            continue
        props = feat.get("properties") or {}
        label = str(props.get("label") or props.get("name") or f"Polygon {idx}").strip()
        area_m2 = feature_area_m2(feat)
        rows.append(
            {
                "label": label,
                "area_m2": round(area_m2, 2),
                "area_ha": round(area_m2 / 10_000.0, 4),
                "geometry": geom,
            }
        )

    if not rows:
        raise RuntimeError(f"{NODE_NAME}: all drawn polygons were empty.")

    if bool(ctx.get("group_by_label", False)):
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row["label"], []).append(row)
        merged_rows: list[dict] = []
        for label, group_items in grouped.items():
            union_geom = unary_union([r["geometry"] for r in group_items])
            total_m2 = sum(r["area_m2"] for r in group_items)
            merged_rows.append(
                {
                    "label": label,
                    "parts": len(group_items),
                    "area_m2": round(total_m2, 2),
                    "area_ha": round(total_m2 / 10_000.0, 4),
                    "geometry": union_geom,
                }
            )
        rows = merged_rows

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    raw_crs = str(ctx.get("target_crs", "auto") or "auto").strip()
    target_crs = resolve_target_crs(fc, raw_crs)
    if target_crs.upper() != "EPSG:4326":
        import numpy as np
        import shapely

        gdf_proj = gdf.to_crs(target_crs)
        if np.isfinite(shapely.get_coordinates(gdf_proj.geometry)).all():
            gdf = gdf_proj
        else:
            warnings.append(
                f"Reprojection to {target_crs} produced non-finite coordinates; kept EPSG:4326."
            )
            target_crs = "EPSG:4326"

    session = Path(ctx["session_dir"])
    dst = session / node_dir_name(ctx) / "vector.gpkg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("vector.tmp.gpkg")
    gdf.to_file(str(tmp), driver="GPKG", layer="drawn_polygons")
    tmp.replace(dst)

    prov_doc = provenance.build_provenance(ctx, "vector.gpkg")
    provenance.embed_gpkg_metadata(dst, prov_doc)
    provenance.write_sidecar(
        dst,
        prov_doc,
        {
            "layer": "drawn_polygons",
            "features": len(gdf),
            "group_by_label": bool(ctx.get("group_by_label", False)),
            "target_crs": target_crs or "EPSG:4326",
        },
    )
    payload: dict = {
        "file": str(dst),
        "kind": "Vector",
        "node": NODE_ID,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
