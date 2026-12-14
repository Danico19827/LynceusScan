# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Sample Raster(s) to Point Cloud (inject arbitrary rasters as ExtraBytes)."""

from __future__ import annotations

import math
from pathlib import Path
import re

from lynceus.nodes._point_source import (
    clean_crs,
    clean_out_path,
    point_src,
    read_cloud,
)
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.clean.sample_raster_to_cloud"
NODE_NAME = "Sample Raster to Point Cloud"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Sample Raster to Point Cloud</b> -- Inject Raster Values into LAZ<br><br>"
    "Samples one or many rasters or imagery layers (NDVI, FWI, slope, CHM, "
    "temperature, etc.) at every point's XY location and stores the values as "
    "named <code>ExtraBytes</code> dimensions inside the LAS/LAZ point cloud.<br><br>"
    "<b>How it works:</b> Extra <b>Raster</b> input slots appear automatically "
    "as you connect layers (no limit on how many rasters you can inject). "
    "Coordinates are reprojected automatically when CRS differ, and all existing "
    "ASPRS attributes and prior extra dimensions are preserved.<br><br>"
    "<b>Tips:</b> Connect multiple spectral indices, terrain derivatives, and "
    "FWI rasters at once so each LiDAR point carries full environmental context."
)

INPUTS = (
    PortDef(PortType.POINT_CLOUD, "Point Cloud"),
    PortDef(
        PortType.DATA,
        accepts=(PortType.RASTER, PortType.IMAGERY),
        name="Raster 1",
        dynamic=True,
    ),
)
OUTPUTS = (PortDef(PortType.POINT_CLOUD, "Point Cloud"),)

PROCESSING_SPECS = {
    "tile_task": "tile_sample_raster_to_cloud",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "sampled",
    "output_globs": ("sampled/**/*.laz",),
    "config_schema": {
        "band_mode": {
            "type": "str",
            "default": "first",
            "label": "Band sampling mode",
            "options": [
                ("First band only (recommended for indices/single-band)", "first"),
                ("All bands (band 1..N per raster)", "all"),
            ],
            "description": "Whether to sample only Band 1 of each connected raster or every band in multiband imagery.",
            "group": "Sampling",
        },
        "custom_names": {
            "type": "str",
            "default": "",
            "label": "Custom attribute names (comma-separated, optional)",
            "description": "Optional comma-separated LAS ExtraBytes names matching input order (e.g. 'ndvi, fwi, slope'). Blank = auto-named from raster filename.",
            "group": "Attributes",
        },
        "nodata_fill": {
            "type": "float",
            "default": -9999.0,
            "minimum": -1e9,
            "maximum": 1e9,
            "label": "Out-of-bounds / NoData fill value",
            "description": "Float32 marker stored when a point falls outside a raster or on a NoData pixel.",
            "group": "Attributes",
            "advanced": True,
        },
    },
}


def _sanitize_dim_name(raw: str, used: set[str], fallback_idx: int) -> str:
    """Return a unique LAS ExtraBytes-safe ASCII name (<= 31 chars)."""
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip()).strip("_")
    if not clean or clean[0].isdigit():
        clean = f"r_{clean}" if clean else f"raster_{fallback_idx}"
    base = clean[:28]
    cand = base[:31]
    suffix = 2
    while cand.lower() in used:
        tag = f"_{suffix}"
        cand = f"{base[: 31 - len(tag)]}{tag}"
        suffix += 1
    used.add(cand.lower())
    return cand


def _wired_raster_paths(ctx: dict) -> list[str]:
    """Collect all wired raster/imagery paths from in1..inN in port order."""
    indexed: list[tuple[int, str]] = []
    for key, val in ctx.items():
        if not key.startswith("in") or not key.endswith("_path"):
            continue
        mid = key[2:-5]
        if not mid.isdigit():
            continue
        pos = int(mid)
        if pos < 1:
            continue
        path_str = str(val or "").strip()
        if path_str and Path(path_str).is_file():
            indexed.append((pos, path_str))
    indexed.sort(key=lambda item: item[0])
    paths = [p for _pos, p in indexed]
    if not paths:
        for fallback in ("raster_path", "imagery_path"):
            val = str(ctx.get(fallback) or "").strip()
            if val and Path(val).is_file():
                paths.append(val)
    return paths


def _provenance_label(raster_path: str, tags: dict) -> str:
    """Extract a clean attribute name (e.g. 'ndvi', 'bai') from sidecar or tags."""
    import json

    meta_path = Path(raster_path).with_suffix(".meta.json")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in ("index", "preset", "kind"):
                val = str(meta.get(key) or "").strip()
                if val:
                    return val
        except Exception:
            pass

    raw_prov = tags.get("lynceus_provenance")
    if not raw_prov:
        return ""
    try:
        doc = json.loads(raw_prov)
        params = (doc.get("node") or {}).get("parameters") or {}
        for key in ("index", "preset"):
            val = str(params.get(key) or "").strip()
            if val:
                return val
        prod_name = str((doc.get("product") or {}).get("name") or "").strip()
        if prod_name and prod_name not in ("vegetation_index.tif", "rgb_composite.tif"):
            return Path(prod_name).stem
    except Exception:
        pass
    return ""


def _sample_raster_bands(
    raster_path: str,
    xs,
    ys,
    cloud_crs,
    *,
    all_bands: bool,
    nodata_fill: float,
    grid_cache: dict | None = None,
) -> tuple[list[tuple[int, object]], str]:
    """Sample Band 1 (or all bands) at `(xs, ys)` returning `([(band_idx, float32)], prov_label)`."""
    import numpy as np
    import rasterio
    from rasterio.vrt import WarpedVRT

    with rasterio.open(raster_path) as raw_ds:
        prov_label = _provenance_label(raster_path, raw_ds.tags())
        need_warp = bool(cloud_crs and raw_ds.crs and raw_ds.crs != cloud_crs)
        vrt = WarpedVRT(raw_ds, crs=cloud_crs) if need_warp else None
        ds = vrt if vrt is not None else raw_ds
        try:
            grid_key = (
                str(ds.crs) if ds.crs else "",
                tuple(round(float(v), 9) for v in ds.transform[:6]),
                int(ds.width),
                int(ds.height),
            )
            cached = grid_cache.get(grid_key) if grid_cache is not None else None
            if cached is None:
                inv = ~ds.transform
                cols_f, rows_f = inv * (xs, ys)
                cols = np.floor(cols_f).astype(np.int64)
                rows = np.floor(rows_f).astype(np.int64)
                inside = (
                    (rows >= 0) & (rows < ds.height) & (cols >= 0) & (cols < ds.width)
                )
                if np.any(inside):
                    r0 = int(rows[inside].min())
                    r1 = int(rows[inside].max()) + 1
                    c0 = int(cols[inside].min())
                    c1 = int(cols[inside].max()) + 1
                    rr = rows[inside] - r0
                    cc = cols[inside] - c0
                    cached = (True, inside, r0, r1, c0, c1, rr, cc)
                else:
                    cached = (False, inside, 0, 0, 0, 0, None, None)
                if grid_cache is not None:
                    grid_cache[grid_key] = cached

            has_inside, inside, r0, r1, c0, c1, rr, cc = cached
            band_indices = list(range(1, ds.count + 1)) if all_bands else [1]
            n_pts = len(xs)
            if not has_inside:
                return (
                    [(b, np.full(n_pts, nodata_fill, dtype=np.float32)) for b in band_indices],
                    prov_label,
                )

            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            arr = ds.read(band_indices, window=win).astype(np.float32, copy=False)
            nd = ds.nodata
            scales = ds.scales
            offsets = ds.offsets

            results: list[tuple[int, object]] = []
            for idx, b in enumerate(band_indices):
                out_col = np.full(n_pts, nodata_fill, dtype=np.float32)
                vals = arr[idx, rr, cc]
                ok = np.isfinite(vals)
                if nd is not None and math.isfinite(float(nd)):
                    ok &= vals != np.float32(float(nd))
                sc = float(scales[b - 1]) if b - 1 < len(scales) else 1.0
                off = float(offsets[b - 1]) if b - 1 < len(offsets) else 0.0
                if sc != 1.0 or off != 0.0:
                    vals = vals * np.float32(sc) + np.float32(off)
                out_col[inside] = np.where(ok, vals, np.float32(nodata_fill)).astype(np.float32)
                results.append((b, out_col))
            return results, prov_label
        finally:
            if vrt is not None:
                vrt.close()


def tile_sample_raster_to_cloud(tile: dict, ctx: dict) -> dict:
    """Sample all wired rasters at each tile point and write LAZ with ExtraBytes."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    rasters = _wired_raster_paths(ctx)
    if not rasters:
        raise RuntimeError("Sample Raster to Point Cloud: connect at least one Raster or Imagery input")

    src = point_src(tile, ctx)
    cloud, header, scales, offsets = read_cloud(src)
    cloud_crs = clean_crs(ctx.get("crs"))
    all_bands = str(ctx.get("band_mode", "first") or "first").strip().lower() == "all"
    nodata_fill = float(ctx.get("nodata_fill", -9999.0) if ctx.get("nodata_fill") is not None else -9999.0)
    custom_raw = [
        c.strip()
        for c in str(ctx.get("custom_names", "") or "").split(",")
        if c.strip()
    ]

    xs = cloud["X"].astype(np.float64) * scales[0] + offsets[0]
    ys = cloud["Y"].astype(np.float64) * scales[1] + offsets[1]

    existing_dims = {d.lower() for d in header.point_format.dimension_names}
    sampled_cols: list[tuple[str, str, object]] = []
    grid_cache: dict = {}
    for r_idx, r_path in enumerate(rasters):
        stem = Path(r_path).stem
        band_arrays, prov_label = _sample_raster_bands(
            r_path,
            xs,
            ys,
            cloud_crs,
            all_bands=all_bands,
            nodata_fill=nodata_fill,
            grid_cache=grid_cache,
        )
        base_label = (
            custom_raw[r_idx]
            if r_idx < len(custom_raw)
            else (prov_label or stem)
        )
        multi = len(band_arrays) > 1
        for b_idx, arr in band_arrays:
            raw_name = f"{base_label}_b{b_idx}" if multi else base_label
            dim_name = _sanitize_dim_name(raw_name, existing_dims, r_idx + 1)
            desc = f"Sampled from {Path(r_path).name} (band {b_idx})"[:31]
            sampled_cols.append((dim_name, desc, arr))

    new_header = laspy.LasHeader(
        version=str(header.version),
        point_format=int(header.point_format.id),
    )
    new_header.offsets = offsets.copy()
    new_header.scales = scales.copy()
    for extra in list(header.point_format.extra_dimensions):
        new_header.add_extra_dim(
            laspy.ExtraBytesParams(
                name=extra.name,
                type=extra.dtype,
                description=getattr(extra, "description", "") or "",
            )
        )
    for dim_name, desc, _arr in sampled_cols:
        new_header.add_extra_dim(
            laspy.ExtraBytesParams(name=dim_name, type=np.float32, description=desc)
        )

    prov_doc = ctx.get("_provenance")
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    provenance.fill_las_header(new_header, prov_doc)

    n_pts = len(cloud)
    out_rec = laspy.ScaleAwarePointRecord.zeros(
        n_pts,
        point_format=new_header.point_format,
        scales=new_header.scales,
        offsets=new_header.offsets,
    )
    from lynceus.processing.point_features import copy_dimensions, wrap_record

    copy_dimensions(wrap_record(cloud, header, scales, offsets), out_rec)
    for dim_name, _desc, arr in sampled_cols:
        out_rec[dim_name] = arr

    out = Path(clean_out_path(tile, ctx, "sampled"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with laspy.open(str(out), mode="w", header=new_header, laz_backend=_laz_backend()) as writer:
        writer.write_points(out_rec)

    return {
        "tile_id": tile.get("tile_id", ""),
        "node": NODE_ID,
        "output": str(out),
        "file": str(out),
        "sampled_dimensions": [name for name, _d, _a in sampled_cols],
        "points": n_pts,
    }
