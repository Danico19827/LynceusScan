# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Sample Raster at Points (nearest/bilinear multi-raster extraction)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.sample_raster_points"
NODE_NAME = "Sample Raster at Points"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Sample Raster at Points</b> -- Extract Raster Values at Vector Points<br><br>"
    "Samples pixel values from 1 to 8 wired rasters (DTM, DSM, CHM, slope, NDVI, "
    "satellite bands) at each point feature (or geometry centroid), appending the "
    "extracted columns to both an enriched GeoPackage and a CSV table.<br><br>"
    "<b>How it works:</b> Automatically transforms point coordinates to each "
    "raster's CRS before sampling with <b>Bilinear</b> or <b>Nearest Neighbor</b> "
    "interpolation.<br><br>"
    "<b>Tips:</b> Ideal for field inventory plots, soil sample locations, GNSS "
    "checkpoints, and extracting training tables from multiple terrain/imagery layers."
)

MAX_SAMPLE_RASTERS = 8

INPUTS = (
    PortDef(PortType.VECTOR, name="Points"),
    PortDef(PortType.RASTER, name="Raster 1", dynamic=True),
    PortDef(PortType.RASTER, name="Raster 2", required=False, dynamic=True),
)
OUTPUTS = (
    PortDef(PortType.VECTOR, name="Sampled Points"),
    PortDef(PortType.TABLE, name="Sampled Table"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_sample_raster_points",
    "input_ports": ("vector", "raster"),
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "sampled_points.gpkg",
        "table": "sampled_points.csv",
    },
    "output_port": "vector",
    "output_globs": ("sampled_points.gpkg", "sampled_points.csv"),
    "memory_factor": 2.0,
    "config_schema": {
        "interpolation": {
            "type": "str",
            "default": "bilinear",
            "label": "Sampling interpolation",
            "options": [
                ("Bilinear (smooth continuous values, recommended)", "bilinear"),
                ("Nearest Neighbor (exact class / integer codes)", "nearest"),
            ],
            "description": "Method used to sample raster pixels at each point coordinate.",
            "impact": "Use Nearest for land-cover classes or masks; Bilinear for elevation or indices.",
            "group": "Sampling",
        },
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band index (1-based)",
            "description": "Raster band read from each connected raster.",
            "impact": "Use 1 for single-band rasters.",
            "group": "Sampling",
        },
        "column_prefixes": {
            "type": "str",
            "default": "",
            "label": "Column names (comma-separated, blank = auto from filename)",
            "description": "Optional column names matching connected rasters (e.g. 'dtm, slope, ndvi').",
            "impact": "Controls output column names on the enriched points and CSV table.",
            "group": "Output",
        },
    },
}


def _sample_single_raster(
    raster_path: Path,
    pts_gdf,
    *,
    band: int,
    interpolation: str,
) -> list[float | None]:
    import numpy as np
    import pyproj
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(str(raster_path)) as src:
        if band < 1 or band > src.count:
            raise RuntimeError(
                f"{NODE_NAME}: band {band} out of range for {raster_path.name} (1..{src.count})"
            )
        work_gdf = pts_gdf
        if pts_gdf.crs is not None and src.crs is not None:
            if pyproj.CRS.from_user_input(pts_gdf.crs) != pyproj.CRS.from_user_input(src.crs):
                work_gdf = pts_gdf.to_crs(src.crs)

        nodata = src.nodata
        tr = src.transform
        h, w = int(src.height), int(src.width)
        results: list[float | None] = [None] * len(work_gdf)

        coords: list[tuple[int, float, float]] = []
        for idx, geom in enumerate(work_gdf.geometry.tolist()):
            if geom is None or geom.is_empty:
                continue
            pt = geom if geom.geom_type == "Point" else geom.centroid
            coords.append((idx, float(pt.x), float(pt.y)))
        if not coords:
            return results

        if interpolation == "nearest":
            for idx, x, y in coords:
                r, c = src.index(x, y)
                if 0 <= r < h and 0 <= c < w:
                    val = float(src.read(band, window=Window(c, r, 1, 1))[0, 0])
                    if math.isfinite(val) and (nodata is None or not math.isfinite(float(nodata)) or val != float(nodata)):
                        results[idx] = val
            return results

        # Bilinear
        band_arr = src.read(band).astype(np.float64)
        valid = np.isfinite(band_arr)
        if nodata is not None and math.isfinite(float(nodata)):
            valid &= band_arr != float(nodata)
        for idx, x, y in coords:
            col_f = (x - tr.c) / tr.a - 0.5
            row_f = (y - tr.f) / tr.e - 0.5
            c0 = int(math.floor(col_f))
            r0 = int(math.floor(row_f))
            if c0 < 0 or r0 < 0 or c0 + 1 >= w or r0 + 1 >= h:
                # Fallback to nearest if right on pixel edge
                ri, ci = int(round(row_f)), int(round(col_f))
                if 0 <= ri < h and 0 <= ci < w and valid[ri, ci]:
                    results[idx] = float(band_arr[ri, ci])
                continue
            if not (valid[r0, c0] and valid[r0, c0 + 1] and valid[r0 + 1, c0] and valid[r0 + 1, c0 + 1]):
                continue
            fx = col_f - c0
            fy = row_f - r0
            v = (
                band_arr[r0, c0] * (1 - fx) * (1 - fy)
                + band_arr[r0, c0 + 1] * fx * (1 - fy)
                + band_arr[r0 + 1, c0] * (1 - fx) * fy
                + band_arr[r0 + 1, c0 + 1] * fx * fy
            )
            results[idx] = float(v)
        return results


def barrier_sample_raster_points(ctx: dict) -> dict:
    """Sample 1..8 connected rasters at vector point locations."""
    import pyogrio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    pts_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    if not pts_raw:
        raise RuntimeError(f"{NODE_NAME} requires a vector layer wired to Points")
    pts_path = Path(pts_raw)
    if not pts_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: Points file not found: {pts_path}")

    raster_paths: list[Path] = []
    seen: set[Path] = set()
    for pos in range(1, MAX_SAMPLE_RASTERS + 1):
        raw = ctx.get(f"in{pos}_path")
        if raw:
            rp = Path(str(raw))
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                raster_paths.append(rp)
    if not raster_paths:
        raw_r = ctx.get("raster_path") or ctx.get("imagery_path")
        if raw_r and Path(str(raw_r)).is_file():
            raster_paths.append(Path(str(raw_r)))
    if not raster_paths:
        raise RuntimeError(f"{NODE_NAME} requires at least one raster wired to Raster 1")

    interp = str(ctx.get("interpolation", "bilinear") or "bilinear").strip().lower()
    band = max(1, int(ctx.get("band", 1) or 1))
    custom_names = [c.strip() for c in str(ctx.get("column_prefixes", "") or "").split(",") if c.strip()]

    gdf = pyogrio.read_dataframe(str(pts_path))
    if gdf.empty:
        raise RuntimeError(f"{NODE_NAME}: Points layer contains 0 features")

    out_gdf = gdf.copy()
    used_names = set(out_gdf.columns)
    for idx, rp in enumerate(raster_paths):
        col = custom_names[idx] if idx < len(custom_names) else rp.stem
        while col in used_names:
            col = f"{col}_{idx + 1}"
        used_names.add(col)
        out_gdf[col] = _sample_single_raster(rp, out_gdf, band=band, interpolation=interp)

    out_vec = Path(scoped_file(ctx, "sampled_points.gpkg"))
    out_csv = Path(scoped_file(ctx, "sampled_points.csv"))
    out_vec.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(out_gdf, str(out_vec), driver="GPKG", layer="sampled_points")

    tab_df = out_gdf.drop(columns=[out_gdf.geometry.name]).copy()
    tab_df["x"] = [float((g if g.geom_type == "Point" else g.centroid).x) if (g is not None and not g.is_empty) else math.nan for g in out_gdf.geometry]
    tab_df["y"] = [float((g if g.geom_type == "Point" else g.centroid).y) if (g is not None and not g.is_empty) else math.nan for g in out_gdf.geometry]
    tab_df.to_csv(str(out_csv), index=False, encoding="utf-8-sig")

    prov_doc = provenance.build_provenance(ctx, "sampled_points.gpkg")
    provenance.embed_gpkg_metadata(out_vec, prov_doc)
    provenance.write_sidecar(out_vec, prov_doc, {"points": len(out_gdf), "rasters": [r.name for r in raster_paths]})
    return {
        "file": str(out_vec),
        "kind": "Sampled Points",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
