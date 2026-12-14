# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Fetch OSM (Overpass API or local .osm.pbf vector extraction)."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.parse
import urllib.request

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.fetch_osm"
NODE_NAME = "Fetch OSM"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Fetch OSM</b> -- Download OpenStreetMap Context Layers<br><br>"
    "Fetches OpenStreetMap buildings, roads, waterways, landuse, or custom OSM "
    "tags clipped to your connected <b>AOI</b> (or manual WGS84 bounding box) via "
    "the Overpass API, or reads a local <code>.osm.pbf</code> extract.<br><br>"
    "<b>How it works:</b> Queries OSM features cleanly, reconstructs point, line, "
    "or polygon geometries with their key attributes, and outputs a GeoPackage "
    "reprojected into your project's target CRS.<br><br>"
    "<b>Tips:</b> Wire a <i>Scan Area &amp; Perimeter</i> or parcel polygon to "
    "<b>AOI</b> so downloads stay fast and tightly scoped."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        name="AOI",
        required=False,
        accepts=(PortType.VECTOR, PortType.RASTER),
    ),
)
OUTPUTS = (PortType.VECTOR,)

_OVERPASS_URL = "https://overpass-api.de/api/interpreter"

_PRESET_FILTERS = {
    "buildings": ('"building"', True),
    "roads": ('"highway"', False),
    "waterways": ('"waterway"', False),
    "landuse": ('"landuse"', True),
    "amenities": ('"amenity"', False),
}

PROCESSING_SPECS = {
    "barrier_task": "barrier_fetch_osm",
    "requires_network": True,
    "input_ports": ("data",),
    "output_files": {"vector": "osm_features.gpkg"},
    "output_port": "vector",
    "output_globs": ("osm_features.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "source_mode": {
            "type": "str",
            "default": "overpass",
            "label": "OSM source",
            "options": [
                ("Overpass API (online query by AOI)", "overpass"),
                ("Local .osm.pbf file (offline)", "local_pbf"),
            ],
            "description": "Download live features from Overpass API or extract from a local .osm.pbf extract.",
            "impact": "Overpass needs internet and a small/medium AOI; local PBF works offline.",
            "group": "Source",
        },
        "preset": {
            "type": "str",
            "default": "buildings",
            "label": "Feature preset",
            "options": [
                ("Buildings (polygons)", "buildings"),
                ("Roads & paths (highway)", "roads"),
                ("Waterways & rivers", "waterways"),
                ("Landuse polygons", "landuse"),
                ("Amenities / POIs", "amenities"),
                ("Custom OSM tag key=value", "custom"),
            ],
            "description": "Predefined OpenStreetMap layer theme or custom tag filter.",
            "impact": "Determines which OSM tags and geometry types are extracted.",
            "group": "Query",
            "visible_when": {"source_mode": "overpass"},
        },
        "custom_tag_key": {
            "type": "str",
            "default": "power",
            "label": "Custom OSM tag key",
            "description": "OSM tag key to query (for example 'power', 'railway', 'natural').",
            "impact": "Used only when Feature preset is Custom.",
            "group": "Query",
            "visible_when": {"source_mode": "overpass", "preset": "custom"},
        },
        "custom_tag_value": {
            "type": "str",
            "default": "",
            "label": "Custom tag value (blank = any)",
            "description": "Optional exact tag value (e.g. 'line' for power=line).",
            "impact": "Leave blank to fetch every feature carrying the key.",
            "group": "Query",
            "visible_when": {"source_mode": "overpass", "preset": "custom"},
        },
        "bbox_wgs84": {
            "type": "str",
            "default": "",
            "label": "Manual WGS84 bbox (min_lon,min_lat,max_lon,max_lat)",
            "description": "Fallback WGS84 bounding box used when no AOI input is connected.",
            "impact": "Ignored automatically when an AOI layer is wired.",
            "group": "Area",
            "visible_when": {"source_mode": "overpass"},
        },
        "pbf_path": {
            "type": "str",
            "default": "",
            "label": "Local .osm.pbf path",
            "description": "Path to a local .osm.pbf extract.",
            "impact": "Read via GDAL's OGR OSM driver.",
            "group": "Source",
            "visible_when": {"source_mode": "local_pbf"},
        },
        "pbf_layer": {
            "type": "str",
            "default": "multipolygons",
            "label": "PBF layer",
            "options": [
                ("Multipolygons", "multipolygons"),
                ("Lines", "lines"),
                ("Points", "points"),
            ],
            "description": "OGR OSM geometry layer to extract from the .osm.pbf file.",
            "impact": "Selects polygons, roads/lines, or point nodes.",
            "group": "Source",
            "visible_when": {"source_mode": "local_pbf"},
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = match AOI or EPSG:4326)",
            "description": "Optional destination CRS for the output GeoPackage.",
            "impact": "Reprojects features automatically after extraction.",
            "group": "Projection",
        },
        "timeout_s": {
            "type": "int",
            "default": 60,
            "minimum": 5,
            "maximum": 300,
            "label": "Overpass request timeout (s)",
            "description": "HTTP timeout for Overpass queries.",
            "impact": "Raise slightly for dense urban AOIs.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _resolve_aoi_bbox_and_crs(ctx: dict) -> tuple[tuple[float, float, float, float], str]:
    import pyogrio
    import pyproj
    import rasterio
    from rasterio.warp import transform_bounds

    in_raw = str(
        ctx.get("in0_path") or ctx.get("vector_path") or ctx.get("raster_path") or ctx.get("data_path") or ""
    ).strip()
    target_crs = str(ctx.get("target_crs", "") or "").strip()

    if in_raw and Path(in_raw).exists():
        p = Path(in_raw)
        if p.suffix.lower() in {".tif", ".tiff", ".vrt"}:
            with rasterio.open(str(p)) as src:
                if src.crs is None:
                    raise RuntimeError("Fetch OSM: connected AOI raster has no CRS")
                wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                return tuple(float(v) for v in wgs), target_crs or src.crs.to_string()
        gdf = pyogrio.read_dataframe(str(p))
        if gdf.empty:
            raise RuntimeError("Fetch OSM: connected AOI vector contains 0 features")
        if gdf.crs is None:
            raise RuntimeError("Fetch OSM: connected AOI vector has no CRS")
        in_crs = pyproj.CRS.from_user_input(gdf.crs).to_string()
        gdf_wgs = gdf.to_crs("EPSG:4326")
        bounds = tuple(float(v) for v in gdf_wgs.total_bounds)
        return bounds, target_crs or in_crs

    manual = str(ctx.get("bbox_wgs84", "") or "").strip()
    parts = [s.strip() for s in manual.split(",") if s.strip()]
    if len(parts) != 4:
        raise RuntimeError(
            "Fetch OSM: connect an AOI layer or provide bbox_wgs84 as 'min_lon,min_lat,max_lon,max_lat'"
        )
    vals = tuple(float(v) for v in parts)
    return vals, target_crs or "EPSG:4326"


def _overpass_elements_to_rows(elements: list[dict], prefer_poly: bool) -> list[dict]:
    import shapely

    rows: list[dict] = []
    for el in elements:
        etype = el.get("type")
        tags = el.get("tags") or {}
        if not isinstance(tags, dict):
            tags = {}
        geom = None
        if etype == "node" and "lat" in el and "lon" in el:
            geom = shapely.Point(float(el["lon"]), float(el["lat"]))
        elif etype == "way":
            pts = el.get("geometry") or []
            coords = [(float(pt["lon"]), float(pt["lat"])) for pt in pts if "lon" in pt and "lat" in pt]
            if len(coords) >= 2:
                is_closed = len(coords) >= 4 and coords[0] == coords[-1]
                if prefer_poly and is_closed:
                    geom = shapely.Polygon(coords)
                else:
                    geom = shapely.LineString(coords)
        if geom is None or geom.is_empty:
            continue
        row = {
            "osm_type": str(etype),
            "osm_id": int(el.get("id", 0) or 0),
            "name": str(tags.get("name", "") or ""),
            "tags_json": json.dumps(tags, ensure_ascii=False),
            "geometry": geom,
        }
        for key in ("building", "highway", "waterway", "landuse", "amenity", "natural"):
            if key in tags:
                row[key] = str(tags[key])
        rows.append(row)
    return rows


def barrier_fetch_osm(ctx: dict) -> dict:
    """Download OSM features via Overpass API or extract from local .osm.pbf."""
    import geopandas as gpd
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    mode = str(ctx.get("source_mode", "overpass") or "overpass").strip().lower()
    out_path = Path(scoped_file(ctx, "osm_features.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_crs = str(ctx.get("target_crs", "") or "").strip()

    if mode == "local_pbf":
        pbf_raw = str(ctx.get("pbf_path", "") or "").strip()
        pbf_path = Path(pbf_raw)
        if not pbf_raw or not pbf_path.is_file():
            raise RuntimeError(f"Fetch OSM: local .osm.pbf file not found: {pbf_raw or '(none selected)'}")
        layer = str(ctx.get("pbf_layer", "multipolygons") or "multipolygons").strip()
        gdf = pyogrio.read_dataframe(str(pbf_path), layer=layer)
        if target_crs and gdf.crs is not None:
            gdf = gdf.to_crs(pyproj.CRS.from_user_input(target_crs))
    else:
        bbox, resolved_crs = _resolve_aoi_bbox_and_crs(ctx)
        min_lon, min_lat, max_lon, max_lat = bbox
        preset = str(ctx.get("preset", "buildings") or "buildings").strip().lower()
        if preset == "custom":
            key = str(ctx.get("custom_tag_key", "") or "").strip()
            val = str(ctx.get("custom_tag_value", "") or "").strip()
            if not key:
                raise RuntimeError("Fetch OSM: custom_tag_key is required when preset='custom'")
            tag_expr = f'["{key}"="{val}"]' if val else f'["{key}"]'
            prefer_poly = False
        else:
            key_expr, prefer_poly = _PRESET_FILTERS.get(preset, ('"building"', True))
            tag_expr = f"[{key_expr}]"

        query = (
            "[out:json][timeout:{to}];"
            "(nwr{tag}({s},{w},{n},{e}););"
            "out body geom;"
        ).format(
            to=int(ctx.get("timeout_s", 60) or 60),
            tag=tag_expr,
            s=min_lat,
            w=min_lon,
            n=max_lat,
            e=max_lon,
        )
        data = urllib.parse.urlencode({"data": query}).encode("utf-8")
        req = urllib.request.Request(
            _OVERPASS_URL,
            data=data,
            headers={"User-Agent": "LynceusScan/1.0 (Open-Source Geospatial ETL)"},
        )
        from lynceus.processing.download_progress import (
            clear_download_progress,
            report_download_progress,
        )

        report_download_progress(ctx, "OpenStreetMap", 0, 1, unit="query", force=True)
        try:
            with urllib.request.urlopen(req, timeout=int(ctx.get("timeout_s", 60) or 60)) as resp:
                raw_bytes = resp.read()
            report_download_progress(
                ctx,
                "OpenStreetMap",
                1,
                1,
                unit="query",
                bytes_done=len(raw_bytes),
                force=True,
            )
            doc = json.loads(raw_bytes.decode("utf-8"))
        finally:
            clear_download_progress(ctx, "OpenStreetMap")
        elements = doc.get("elements") or []
        rows = _overpass_elements_to_rows(elements, prefer_poly)
        if rows:
            gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
            if resolved_crs and resolved_crs.upper() != "EPSG:4326":
                gdf = gdf.to_crs(pyproj.CRS.from_user_input(resolved_crs))
        else:
            crs_final = pyproj.CRS.from_user_input(resolved_crs or "EPSG:4326")
            gdf = gpd.GeoDataFrame(
                {"osm_type": [], "osm_id": [], "name": [], "tags_json": []},
                geometry=[],
                crs=crs_final,
            )

    pyogrio.write_dataframe(gdf, str(out_path), driver="GPKG", layer="osm_features")
    prov_doc = provenance.build_provenance(ctx, "osm_features.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(out_path, prov_doc, {"mode": mode, "features": len(gdf)})

    payload: dict = {
        "file": str(out_path),
        "kind": "OSM Vector",
        "node": NODE_ID,
        "count": len(gdf),
    }
    if len(gdf) == 0:
        payload["warnings"] = ["Fetch OSM: query returned 0 features in the target area."]
    return payload
