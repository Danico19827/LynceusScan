# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Focal & Morphological Filter (windowed spatial & binary morphology)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.focal_filter"
NODE_NAME = "Focal & Morphological Filter"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Focal &amp; Morphological Filter</b> -- Spatial Smoothing, Edges &amp; Morphology<br><br>"
    "Applies neighborhood convolution or morphological operators across any raster: "
    "NoData-aware <b>Mean</b>, <b>Median</b>, <b>Majority</b>, <b>Min / Max / Std</b>, "
    "edge detectors (<b>Sobel</b> / <b>Laplacian</b>), and binary/grayscale morphology "
    "(<b>Erosion</b>, <b>Dilation</b>, <b>Opening</b>, <b>Closing</b>).<br><br>"
    "<b>How it works:</b> Streams through <code>dem_mosaic</code> with halo padding so "
    "neighborhood edges remain exact even on large multi-gigabyte rasters.<br><br>"
    "<b>Tips:</b> Use <b>Majority</b> or <b>Opening / Closing</b> to clean salt-and-pepper "
    "pixels in classification masks, or <b>Sobel</b> to highlight terrain breaklines."
)

INPUTS = (PortDef(PortType.RASTER, name="Raster"),)
OUTPUTS = (PortDef(PortType.RASTER),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_focal_filter",
    "input_ports": ("raster",),
    "output_files": {"raster": "focal_filtered.tif"},
    "output_port": "raster",
    "output_globs": ("focal_filtered.tif",),
    "qml": {"focal_filtered.tif": "generic"},
    "memory_factor": 4.0,
    "merge_copies": 4.0,
    "merge_cell_bytes": 8,
    "config_schema": {
        "operation": {
            "type": "str",
            "default": "median",
            "label": "Filter operation",
            "options": [
                ("Focal Median (NoData-aware noise removal)", "median"),
                ("Focal Mean (NoData-aware smoothing)", "mean"),
                ("Focal Majority (mode for discrete classes)", "majority"),
                ("Focal Minimum", "min"),
                ("Focal Maximum", "max"),
                ("Focal Standard Deviation", "std"),
                ("Sobel Edge Magnitude", "sobel"),
                ("Laplacian Edge Filter", "laplacian"),
                ("Morphological Erosion (shrink features)", "erosion"),
                ("Morphological Dilation (expand features)", "dilation"),
                ("Morphological Opening (remove small specks)", "opening"),
                ("Morphological Closing (fill small holes)", "closing"),
            ],
            "description": "Neighborhood operator applied to each valid cell.",
            "impact": "Respects NoData cells so boundaries never bleed into invalid data.",
            "group": "Filter",
        },
        "window_size": {
            "type": "int",
            "default": 3,
            "minimum": 3,
            "maximum": 21,
            "label": "Window size (odd pixels, 3..21)",
            "description": "Neighborhood kernel width and height in pixels (must be odd).",
            "impact": "Larger windows smooth broader features or fill larger gaps.",
            "group": "Filter",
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


def apply_focal_op(arr, *, operation: str, size: int, nodata: float):
    """Apply a NoData-aware focal or morphological filter on a float64 2D array."""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import (
        grey_closing,
        grey_dilation,
        grey_erosion,
        grey_opening,
        laplace,
        sobel,
        uniform_filter,
    )

    from lynceus.processing.terrain_ops import median_nodata

    valid = (arr != nodata) & np.isfinite(arr)
    if not valid.any():
        return np.full(arr.shape, nodata, dtype=np.float64)

    if operation == "median":
        return median_nodata(arr, size=size, nodata=nodata)

    if operation == "mean":
        vals = np.where(valid, arr, 0.0)
        wts = valid.astype(np.float64)
        num = uniform_filter(vals, size=size, mode="nearest")
        den = uniform_filter(wts, size=size, mode="nearest")
        return np.where(valid & (den > 0), num / np.maximum(den, 1e-12), nodata)

    if operation == "std":
        vals = np.where(valid, arr, 0.0)
        wts = valid.astype(np.float64)
        m1 = uniform_filter(vals, size=size, mode="nearest")
        m2 = uniform_filter(vals * vals, size=size, mode="nearest")
        den = uniform_filter(wts, size=size, mode="nearest")
        mean1 = m1 / np.maximum(den, 1e-12)
        mean2 = m2 / np.maximum(den, 1e-12)
        var = np.maximum(0.0, mean2 - mean1 * mean1)
        return np.where(valid & (den > 0), np.sqrt(var), nodata)

    if operation in {"min", "erosion"}:
        filled = np.where(valid, arr, np.inf)
        res = grey_erosion(filled, size=(size, size), mode="nearest")
        return np.where(valid & np.isfinite(res), res, nodata)

    if operation in {"max", "dilation"}:
        filled = np.where(valid, arr, -np.inf)
        res = grey_dilation(filled, size=(size, size), mode="nearest")
        return np.where(valid & np.isfinite(res), res, nodata)

    if operation == "opening":
        filled = np.where(valid, arr, np.nan)
        mean_fill = float(np.nanmedian(filled))
        work = np.where(valid, arr, mean_fill)
        res = grey_opening(work, size=(size, size), mode="nearest")
        return np.where(valid, res, nodata)

    if operation == "closing":
        filled = np.where(valid, arr, np.nan)
        mean_fill = float(np.nanmedian(filled))
        work = np.where(valid, arr, mean_fill)
        res = grey_closing(work, size=(size, size), mode="nearest")
        return np.where(valid, res, nodata)

    if operation == "sobel":
        pad_fill = float(np.median(arr[valid]))
        work = np.where(valid, arr, pad_fill)
        gx = sobel(work, axis=1, mode="nearest")
        gy = sobel(work, axis=0, mode="nearest")
        mag = np.hypot(gx, gy)
        return np.where(valid, mag, nodata)

    if operation == "laplacian":
        pad_fill = float(np.median(arr[valid]))
        work = np.where(valid, arr, pad_fill)
        lap = laplace(work, mode="nearest")
        return np.where(valid, lap, nodata)

    if operation == "majority":
        pad = size // 2
        int_arr = np.where(valid, np.rint(arr).astype(np.int64), np.iinfo(np.int64).min)
        padded = np.pad(int_arr, pad, mode="reflect")
        view = sliding_window_view(padded, (size, size)).reshape(arr.shape[0], arr.shape[1], size * size)
        uniq = np.unique(int_arr[valid])
        best_cnt = np.zeros(arr.shape, dtype=np.int32)
        best_val = np.zeros(arr.shape, dtype=np.float64)
        for cls_v in uniq:
            cnt = np.sum(view == cls_v, axis=2)
            better = cnt > best_cnt
            best_cnt = np.where(better, cnt, best_cnt)
            best_val = np.where(better, float(cls_v), best_val)
        return np.where(valid & (best_cnt > 0), best_val, nodata)

    raise RuntimeError(f"{NODE_NAME}: unsupported operation {operation!r}")


def barrier_focal_filter(ctx: dict) -> dict:
    """Apply focal or morphological filter over the wired raster safely."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.nodes._point_source import clean_crs
    from lynceus.processing import provenance
    from lynceus.processing.raster import dem_mosaic

    in_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a raster wired to Raster")
    in_path = Path(in_raw)
    if not in_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input raster not found: {in_path}")

    op = str(ctx.get("operation", "median") or "median").strip().lower()
    size = max(3, int(ctx.get("window_size", 3) or 3))
    if size % 2 == 0:
        size += 1
    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "focal_filtered.tif")
    prov_doc = provenance.build_provenance(ctx, "focal_filtered.tif")

    _, empty = dem_mosaic(
        in_path,
        out_path,
        dem_fn=lambda arr, _cx, _cy: apply_focal_op(arr, operation=op, size=size, nodata=nodata),
        halo_cells=size // 2,
        copies=4.0,
        nodata=nodata,
        crs_out=clean_crs(ctx.get("crs")) or None,
        metadata=prov_doc,
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )
    payload = {
        "file": out_path,
        "kind": f"Focal ({op})",
        "node": NODE_ID,
    }
    if empty:
        payload["warnings"] = [f"{NODE_NAME}: input has no valid pixels; output is all-NODATA"]
    return payload
