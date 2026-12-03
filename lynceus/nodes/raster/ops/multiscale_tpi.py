# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Multi-Scale TPI & Landforms (radius in meters + Weiss 10-class landforms)."""

from __future__ import annotations

import json
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.multiscale_tpi"
NODE_NAME = "Multi-Scale TPI & Landforms"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Multi-Scale TPI &amp; Landforms</b> -- Macro Relief &amp; Landform Classes<br><br>"
    "Computes Topographic Position Index (<code>TPI</code>) across any neighborhood "
    "radius in meters (5 m to 1000 m, optional annular ring) using fast FFT convolution, "
    "or classifies the terrain into the <b>10 Weiss (2001) / Jenness Landforms</b> "
    "(1 = Canyons, 5 = Plains, 6 = Open Slopes, 10 = Mountain Tops/Ridges) from "
    "fine + coarse TPI and slope.<br><br>"
    "<b>How it works:</b> Unlike 3x3 local TPI (which looks nearly identical to total "
    "curvature at 1 m pixels), configuring a 50–300 m radius separates true valleys, "
    "benches, midslopes, and hilltops cleanly.<br><br>"
    "<b>Tips:</b> Use <b>Landform Classification</b> directly on a bare-earth DTM."
)

INPUTS = (PortDef(PortType.RASTER, name="DTM"),)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_multiscale_tpi",
    "input_ports": ("raster",),
    "output_files": {"raster": "multiscale_tpi.tif"},
    "output_port": "raster",
    "output_globs": ("multiscale_tpi.tif",),
    "qml": {"multiscale_tpi.tif": "diverging"},
    "memory_factor": 4.0,
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "tpi",
            "label": "Output mode",
            "options": [
                ("Multi-Scale TPI (meters difference)", "tpi"),
                ("Weiss 10-Class Landforms (fine + coarse TPI)", "landforms"),
            ],
            "description": "Compute continuous elevation difference vs. neighborhood mean or 10 landform classes.",
            "impact": "TPI outputs signed elevation deviation; Landforms outputs discrete codes 1..10.",
            "group": "Method",
        },
        "radius_m": {
            "type": "float",
            "default": 50.0,
            "minimum": 2.0,
            "maximum": 2000.0,
            "label": "Outer neighborhood radius (m)",
            "description": "Search radius in meters used for circular/annular neighborhood mean.",
            "impact": "20–50 m reveals local gullies/berms; 150–500 m reveals valleys and ridges.",
            "group": "Multi-Scale TPI",
            "visible_when": {"mode": "tpi"},
        },
        "inner_radius_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1900.0,
            "label": "Inner annulus exclusion radius (m, 0 = full disk)",
            "description": "Optional inner radius creating a ring/annulus neighborhood.",
            "impact": "Annulus mode suppresses immediate neighbor noise.",
            "group": "Multi-Scale TPI",
            "visible_when": {"mode": "tpi"},
            "advanced": True,
        },
        "small_radius_m": {
            "type": "float",
            "default": 25.0,
            "minimum": 2.0,
            "maximum": 500.0,
            "label": "Fine-scale TPI radius (m)",
            "description": "Small neighborhood radius for Weiss landform classification.",
            "impact": "Captures local gullies vs. small spurs.",
            "group": "Landforms",
            "visible_when": {"mode": "landforms"},
        },
        "large_radius_m": {
            "type": "float",
            "default": 150.0,
            "minimum": 10.0,
            "maximum": 2000.0,
            "label": "Coarse-scale TPI radius (m)",
            "description": "Macro neighborhood radius for Weiss landform classification.",
            "impact": "Captures broad valleys vs. major ridge crests.",
            "group": "Landforms",
            "visible_when": {"mode": "landforms"},
        },
        "slope_threshold_deg": {
            "type": "float",
            "default": 5.0,
            "minimum": 0.5,
            "maximum": 45.0,
            "label": "Flat vs. slope threshold (degrees)",
            "description": "Slope cutoff separating plains (class 5) from open slopes (class 6).",
            "impact": "Standard Weiss threshold is 5–6 degrees.",
            "group": "Landforms",
            "visible_when": {"mode": "landforms"},
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker preserved for empty pixels.",
            "impact": "Keep -9999.0 for QGIS compatibility.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def compute_tpi_radius(
    arr,
    *,
    cell_x: float,
    cell_y: float,
    radius_m: float,
    inner_radius_m: float = 0.0,
    nodata: float = -9999.0,
):
    """Fast NoData-aware circular/annular TPI using FFT convolution."""
    import numpy as np
    from scipy.signal import fftconvolve

    valid = (arr != nodata) & np.isfinite(arr)
    if not valid.any():
        return np.full(arr.shape, nodata, dtype=np.float64)

    cx = max(abs(float(cell_x)), 1e-6)
    cy = max(abs(float(cell_y)), 1e-6)
    rx = max(1, int(round(radius_m / cx)))
    ry = max(1, int(round(radius_m / cy)))
    yy, xx = np.ogrid[-ry : ry + 1, -rx : rx + 1]
    dist_m = np.hypot(xx * cx, yy * cy)
    kernel = (dist_m <= radius_m) & (dist_m > inner_radius_m if inner_radius_m > 0 else dist_m >= 0)
    # Always exclude center pixel itself so TPI measures against surrounding neighbors.
    kernel[ry, rx] = False
    if not kernel.any():
        kernel[:, :] = True
        kernel[ry, rx] = False
    k_f = kernel.astype(np.float64)

    vals = np.where(valid, arr, 0.0).astype(np.float64, copy=False)
    wts = valid.astype(np.float64)
    num = fftconvolve(vals, k_f, mode="same")
    den = fftconvolve(wts, k_f, mode="same")
    out = np.full(arr.shape, nodata, dtype=np.float64)
    ok = valid & (den > 0.5)
    out[ok] = arr[ok] - (num[ok] / den[ok])
    return out


def classify_weiss_landforms(
    arr,
    *,
    cell_x: float,
    cell_y: float,
    small_radius_m: float,
    large_radius_m: float,
    slope_threshold_deg: float,
    nodata: float = -9999.0,
):
    """Classify DTM into Weiss (2001) 10 discrete landform classes (1..10)."""
    import numpy as np

    from lynceus.processing.terrain_ops import slope_from_dem

    sn = compute_tpi_radius(arr, cell_x=cell_x, cell_y=cell_y, radius_m=small_radius_m, nodata=nodata)
    ln = compute_tpi_radius(arr, cell_x=cell_x, cell_y=cell_y, radius_m=large_radius_m, nodata=nodata)
    slope = slope_from_dem(arr, cell_x, cell_y, nodata=nodata)

    valid = (sn != nodata) & (ln != nodata) & (slope != nodata) & np.isfinite(sn) & np.isfinite(ln)
    out = np.full(arr.shape, nodata, dtype=np.float32)
    if not valid.any():
        return out

    s_std = max(float(np.std(sn[valid])), 1e-6)
    l_std = max(float(np.std(ln[valid])), 1e-6)
    sz = (sn - float(np.mean(sn[valid]))) / s_std
    lz = (ln - float(np.mean(ln[valid]))) / l_std

    # 1..10 Weiss / Jenness classes:
    # 1 Canyons/deeply incised streams, 2 Midslope drainages, 3 Upland drainages,
    # 4 U-shaped valleys, 5 Plains, 6 Open slopes, 7 Upper slopes/mesas,
    # 8 Local ridges/hills in valleys, 9 Midslope ridges, 10 Mountain tops/high ridges
    cls = np.zeros(arr.shape, dtype=np.float32)
    s_lo, s_hi = sz <= -1.0, sz >= 1.0
    s_mid = (~s_lo) & (~s_hi)
    l_lo, l_hi = lz <= -1.0, lz >= 1.0
    l_mid = (~l_lo) & (~l_hi)

    cls[s_lo & l_lo] = 1.0
    cls[s_lo & l_mid] = 2.0
    cls[s_lo & l_hi] = 3.0
    cls[s_mid & l_lo] = 4.0
    cls[s_mid & l_mid & (slope < slope_threshold_deg)] = 5.0
    cls[s_mid & l_mid & (slope >= slope_threshold_deg)] = 6.0
    cls[s_mid & l_hi] = 7.0
    cls[s_hi & l_lo] = 8.0
    cls[s_hi & l_mid] = 9.0
    cls[s_hi & l_hi] = 10.0

    out[valid] = cls[valid]
    return out


def barrier_multiscale_tpi(ctx: dict) -> dict:
    """Compute Multi-Scale TPI (radius in m) or Weiss 10-class Landforms."""
    import numpy as np
    import rasterio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _build_geotiff_overviews, load_dem_masked

    in_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a DTM wired to DTM")
    in_path = Path(in_raw)
    if not in_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input DTM not found: {in_path}")

    mode = str(ctx.get("mode", "tpi") or "tpi").strip().lower()
    nodata = float(ctx.get("nodata_value", -9999.0))
    arr, transform, src_crs, _ = load_dem_masked(in_path, nodata)
    cell_x, cell_y = abs(float(transform.a)), abs(float(transform.e))

    if mode == "landforms":
        small_r = float(ctx.get("small_radius_m", 25.0) or 25.0)
        large_r = max(small_r + 1.0, float(ctx.get("large_radius_m", 150.0) or 150.0))
        slope_thr = float(ctx.get("slope_threshold_deg", 5.0) or 5.0)
        grid = classify_weiss_landforms(
            arr,
            cell_x=cell_x,
            cell_y=cell_y,
            small_radius_m=small_r,
            large_radius_m=large_r,
            slope_threshold_deg=slope_thr,
            nodata=nodata,
        ).astype(np.float32)
    else:
        radius_m = float(ctx.get("radius_m", 50.0) or 50.0)
        inner_r = float(ctx.get("inner_radius_m", 0.0) or 0.0)
        if inner_r >= radius_m:
            raise RuntimeError(f"{NODE_NAME}: inner_radius_m must be strictly smaller than radius_m")
        grid = compute_tpi_radius(
            arr,
            cell_x=cell_x,
            cell_y=cell_y,
            radius_m=radius_m,
            inner_radius_m=inner_r,
            nodata=nodata,
        ).astype(np.float32)

    out_path = Path(scoped_file(ctx, "multiscale_tpi.tif"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov_doc = provenance.build_provenance(ctx, "multiscale_tpi.tif")

    h, w = grid.shape
    tiled = w >= 256 and h >= 256
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": src_crs,
        "transform": transform,
        "nodata": nodata,
        "tiled": tiled,
        "compress": "deflate",
    }
    if tiled:
        profile.update({"blockxsize": 256, "blockysize": 256})
    with rasterio.open(str(out_path), "w", **profile) as dst:
        dst.write(grid, 1)
        _build_geotiff_overviews(dst, w, h)
        dst.update_tags(lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True))

    provenance.write_sidecar(out_path, prov_doc, {"mode": mode})
    return {
        "file": str(out_path),
        "kind": "Landforms" if mode == "landforms" else "Multi-Scale TPI",
        "node": NODE_ID,
    }
