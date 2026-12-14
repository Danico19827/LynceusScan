# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Fetch OGC WCS (Web Coverage Service raster ingestion)."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.parse

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.fetch_ogc_wcs"
NODE_NAME = "Fetch OGC WCS"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Fetch OGC WCS</b> -- Download Remote Raster Coverages<br><br>"
    "Reads gridded raster coverages (DEMs, orthophotos, soil or environmental "
    "grids) directly from an <b>OGC Web Coverage Service (WCS)</b> via GDAL/Rasterio, "
    "clipped to an optional connected <b>AOI</b> or manual bounding box.<br><br>"
    "<b>How it works:</b> Fetches only the intersecting coverage extent in the "
    "target CRS and saves a local tiled GeoTIFF for downstream terrain, raster, "
    "or zonal workflows.<br><br>"
    "<b>Tips:</b> Provide the GetCoverage / WCS base URL and coverage identifier, "
    "and limit resolution or bbox so huge national services download quickly."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        name="AOI",
        required=False,
        accepts=(PortType.VECTOR, PortType.RASTER),
    ),
)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_fetch_ogc_wcs",
    "requires_network": True,
    "input_ports": ("data",),
    "output_files": {"raster": "wcs_coverage.tif"},
    "output_port": "raster",
    "output_globs": ("wcs_coverage.tif",),
    "qml": {"wcs_coverage.tif": "generic"},
    "memory_factor": 2.0,
    "config_schema": {
        "service_url": {
            "type": "str",
            "default": "",
            "label": "WCS URL (or GDAL WCS XML/DSN)",
            "description": "Base WCS service URL (or full GetCoverage URL / GDAL WCS descriptor).",
            "impact": "Identifies the OGC Web Coverage Service to read from.",
            "group": "Service",
        },
        "coverage_id": {
            "type": "str",
            "default": "",
            "label": "Coverage ID (blank if full URL)",
            "description": "WCS coverage identifier appended as coverageId when using a base WCS URL.",
            "impact": "Selects the specific raster layer served by the WCS endpoint.",
            "group": "Service",
        },
        "version": {
            "type": "str",
            "default": "2.0.1",
            "label": "WCS version",
            "options": [
                ("2.0.1 (recommended)", "2.0.1"),
                ("1.1.1", "1.1.1"),
                ("1.0.0", "1.0.0"),
            ],
            "description": "OGC WCS protocol version.",
            "impact": "Matches the WCS server specification.",
            "group": "Service",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = keep coverage CRS)",
            "description": "Optional output CRS (e.g. EPSG:32719).",
            "impact": "Reprojects downloaded coverage via WarpedVRT when needed.",
            "group": "Projection",
        },
    },
}


def _build_wcs_uri(url: str, coverage_id: str, version: str) -> str:
    if url.startswith("WCS:") or url.lower().endswith(".xml"):
        return url
    if "request=getcoverage" in url.lower():
        return url
    parsed = urllib.parse.urlparse(url)
    q = urllib.parse.parse_qs(parsed.query)
    q.setdefault("service", ["WCS"])
    q.setdefault("version", [version])
    if coverage_id:
        if version.startswith("2."):
            q.setdefault("coverageId", [coverage_id])
        else:
            q.setdefault("coverage", [coverage_id])
    full = urllib.parse.urlunparse(parsed._replace(query=urllib.parse.urlencode(q, doseq=True)))
    return f"WCS:{full}"


def barrier_fetch_ogc_wcs(ctx: dict) -> dict:
    """Read an OGC WCS raster coverage via GDAL/Rasterio and save as tiled GeoTIFF."""
    from contextlib import nullcontext

    import pyogrio
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _build_geotiff_overviews

    url = str(ctx.get("service_url", "") or "").strip()
    if not url:
        raise RuntimeError("Fetch OGC WCS: service_url is required")
    coverage_id = str(ctx.get("coverage_id", "") or "").strip()
    version = str(ctx.get("version", "2.0.1") or "2.0.1").strip()
    target_crs_str = str(ctx.get("target_crs", "") or "").strip()

    aoi_raw = str(
        ctx.get("in0_path") or ctx.get("vector_path") or ctx.get("raster_path") or ctx.get("data_path") or ""
    ).strip()
    aoi_wgs = None
    if aoi_raw and Path(aoi_raw).exists():
        p = Path(aoi_raw)
        if p.suffix.lower() in {".tif", ".tiff", ".vrt"}:
            with rasterio.open(str(p)) as rds:
                if rds.crs is not None:
                    aoi_wgs = transform_bounds(rds.crs, "EPSG:4326", *rds.bounds)
        else:
            gdf = pyogrio.read_dataframe(str(p))
            if not gdf.empty and gdf.crs is not None:
                aoi_wgs = tuple(float(v) for v in gdf.to_crs("EPSG:4326").total_bounds)

    dsn = _build_wcs_uri(url, coverage_id, version)
    out_path = Path(scoped_file(ctx, "wcs_coverage.tif"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov_doc = provenance.build_provenance(ctx, "wcs_coverage.tif")

    with rasterio.open(dsn) as base_src:
        dst_crs = CRS.from_user_input(target_crs_str) if target_crs_str else None
        need_warp = bool(dst_crs is not None and base_src.crs != dst_crs)
        src_ctx = (
            WarpedVRT(base_src, crs=dst_crs, resampling=Resampling.bilinear)
            if need_warp
            else nullcontext(base_src)
        )
        with src_ctx as src:
            if aoi_wgs is not None and src.crs is not None:
                sb = transform_bounds("EPSG:4326", src.crs, *aoi_wgs)
                win = from_bounds(*sb, transform=src.transform).round_offsets().round_lengths()
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                data = src.read(window=win)
                out_transform = src.window_transform(win)
            else:
                data = src.read()
                out_transform = src.transform

            count, height, width = data.shape
            tiled = width >= 256 and height >= 256
            profile = {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "count": count,
                "dtype": data.dtype,
                "crs": src.crs,
                "transform": out_transform,
                "nodata": src.nodata if src.nodata is not None else -9999.0,
                "tiled": tiled,
                "compress": "deflate",
            }
            if tiled:
                profile.update({"blockxsize": 256, "blockysize": 256})
            with rasterio.open(str(out_path), "w", **profile) as dst:
                dst.write(data)
                _build_geotiff_overviews(dst, width, height)
                dst.update_tags(lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True))

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {"service_url": url, "coverage_id": coverage_id},
    )
    return {
        "file": str(out_path),
        "kind": "WCS Raster",
        "node": NODE_ID,
    }
