# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Fetch OGC Features (OGC API Features REST & WFS)."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.parse
import urllib.request

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.fetch_ogc_features"
NODE_NAME = "Fetch OGC Features (WFS / API)"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Fetch OGC Features (WFS / OGC API)</b> -- Connect to Public &amp; Corporate Vector Services<br><br>"
    "Streams vector features directly from an <b>OGC API - Features</b> endpoint "
    "(<code>/collections/&lt;id&gt;/items</code>) or a classic <b>WFS</b> service, "
    "with automatic <code>bbox</code> filtering from an optional connected <b>AOI</b> "
    "and safe pagination.<br><br>"
    "<b>How it works:</b> Downloads GeoJSON/GML features cleanly into a local "
    "GeoPackage layer ready for clipping, spatial joins, or reporting.<br><br>"
    "<b>Tips:</b> Paste the collection items URL for OGC API Features or the base "
    "WFS URL plus layer/typeName."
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

PROCESSING_SPECS = {
    "barrier_task": "barrier_fetch_ogc_features",
    "requires_network": True,
    "input_ports": ("data",),
    "output_files": {"vector": "ogc_features.gpkg"},
    "output_port": "vector",
    "output_globs": ("ogc_features.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "protocol": {
            "type": "str",
            "default": "ogc_api",
            "label": "Service protocol",
            "options": [
                ("OGC API - Features (REST GeoJSON)", "ogc_api"),
                ("WFS (Web Feature Service via GDAL/OGR)", "wfs"),
            ],
            "description": "OGC standard protocol exposed by the remote server.",
            "impact": "OGC API streams paginated GeoJSON; WFS uses GDAL's OGR WFS driver.",
            "group": "Service",
        },
        "service_url": {
            "type": "str",
            "default": "",
            "label": "Endpoint URL",
            "description": "Collection items URL for OGC API Features (e.g. https://.../collections/parcels/items) or base WFS URL.",
            "impact": "Remote server queried for features.",
            "group": "Service",
        },
        "layer_name": {
            "type": "str",
            "default": "",
            "label": "WFS typeName / layer (WFS only)",
            "description": "Layer or typeName to read from the WFS endpoint.",
            "impact": "Required when a WFS server publishes multiple feature types.",
            "group": "Service",
            "visible_when": {"protocol": "wfs"},
        },
        "bbox_wgs84": {
            "type": "str",
            "default": "",
            "label": "Manual WGS84 bbox (min_lon,min_lat,max_lon,max_lat)",
            "description": "Optional bounding box filter used when no AOI layer is connected.",
            "impact": "Prevents downloading entire national datasets.",
            "group": "Area",
        },
        "max_features": {
            "type": "int",
            "default": 10000,
            "minimum": 1,
            "maximum": 500000,
            "label": "Max features safety cap",
            "description": "Maximum number of features fetched across paginated requests.",
            "impact": "Bounds download time and memory on huge catalogs.",
            "group": "Safety",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = match AOI or keep native)",
            "description": "Optional destination CRS for the saved GeoPackage.",
            "impact": "Reprojects remote features automatically into your project's coordinate system.",
            "group": "Projection",
        },
    },
}


def _optional_aoi_bbox_wgs84(ctx: dict) -> tuple[tuple[float, float, float, float] | None, str]:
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
                    raise RuntimeError("Fetch OGC Features: connected AOI raster has no CRS")
                wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                return tuple(float(v) for v in wgs), target_crs or src.crs.to_string()
        gdf = pyogrio.read_dataframe(str(p))
        if gdf.crs is None:
            raise RuntimeError("Fetch OGC Features: connected AOI vector has no CRS")
        in_crs = pyproj.CRS.from_user_input(gdf.crs).to_string()
        wgs = tuple(float(v) for v in gdf.to_crs("EPSG:4326").total_bounds)
        return wgs, target_crs or in_crs

    manual = str(ctx.get("bbox_wgs84", "") or "").strip()
    if manual:
        parts = [float(s.strip()) for s in manual.split(",") if s.strip()]
        if len(parts) != 4:
            raise RuntimeError("Fetch OGC Features: bbox_wgs84 must have 4 comma-separated numbers")
        return (parts[0], parts[1], parts[2], parts[3]), target_crs
    return None, target_crs


def barrier_fetch_ogc_features(ctx: dict) -> dict:
    """Fetch vector features from an OGC API - Features or WFS service."""
    import geopandas as gpd
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    url = str(ctx.get("service_url", "") or "").strip()
    if not url:
        raise RuntimeError("Fetch OGC Features: service_url is required")
    protocol = str(ctx.get("protocol", "ogc_api") or "ogc_api").strip().lower()
    max_features = max(1, int(ctx.get("max_features", 10000) or 10000))
    bbox, resolved_crs = _optional_aoi_bbox_wgs84(ctx)

    out_path = Path(scoped_file(ctx, "ogc_features.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if protocol == "wfs":
        wfs_dsn = url if url.upper().startswith("WFS:") else f"WFS:{url}"
        layer_name = str(ctx.get("layer_name", "") or "").strip() or None
        gdf = pyogrio.read_dataframe(wfs_dsn, layer=layer_name, bbox=bbox, max_features=max_features)
    else:
        parsed = urllib.parse.urlparse(url)
        qparams = urllib.parse.parse_qs(parsed.query)
        qparams.setdefault("limit", [str(min(1000, max_features))])
        if bbox is not None:
            qparams["bbox"] = [f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"]
        next_url: str | None = urllib.parse.urlunparse(
            parsed._replace(query=urllib.parse.urlencode(qparams, doseq=True))
        )
        from lynceus.processing.download_progress import (
            clear_download_progress,
            report_download_progress,
        )

        features: list[dict] = []
        bytes_done = 0
        try:
            while next_url and len(features) < max_features:
                req = urllib.request.Request(
                    next_url,
                    headers={"Accept": "application/geo+json, application/json", "User-Agent": "LynceusScan/1.0"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw_bytes = resp.read()
                bytes_done += len(raw_bytes)
                doc = json.loads(raw_bytes.decode("utf-8"))
                batch = doc.get("features") or []
                if not batch:
                    break
                features.extend(batch)
                report_download_progress(
                    ctx,
                    "OGC Features",
                    min(len(features), max_features),
                    max_features,
                    unit="features",
                    bytes_done=bytes_done,
                )
                nxt = next(
                    (
                        lk.get("href")
                        for lk in (doc.get("links") or [])
                        if isinstance(lk, dict) and lk.get("rel") == "next" and lk.get("href")
                    ),
                    None,
                )
                next_url = str(nxt) if nxt else None
        finally:
            clear_download_progress(ctx, "OGC Features")
        features = features[:max_features]
        if features:
            gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        else:
            gdf = gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:4326")

    if resolved_crs and gdf.crs is not None:
        dst_crs = pyproj.CRS.from_user_input(resolved_crs)
        if pyproj.CRS.from_user_input(gdf.crs) != dst_crs:
            gdf = gdf.to_crs(dst_crs)

    pyogrio.write_dataframe(gdf, str(out_path), driver="GPKG", layer="ogc_features")
    prov_doc = provenance.build_provenance(ctx, "ogc_features.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {"protocol": protocol, "service_url": url, "features": len(gdf)},
    )
    return {
        "file": str(out_path),
        "kind": "OGC Vector Features",
        "node": NODE_ID,
        "count": len(gdf),
    }
