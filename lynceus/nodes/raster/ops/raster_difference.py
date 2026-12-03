# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Raster Difference (streaming A - B and cut/fill volume summary CSV)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.raster_difference"
NODE_NAME = "Raster Difference"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Raster Difference</b> -- Surface Change &amp; Cut/Fill Volume (A - B)<br><br>"
    "Compares two elevation or value rasters cell by cell "
    "(<code>Raster A - Raster B</code>) and produces both a change map and a "
    "cut/fill volume summary table.<br><br>"
    "<b>How it works:</b> If Raster B uses a different coordinate system or pixel "
    "grid, it is automatically aligned onto Raster A before subtraction. Positive "
    "values show gain or fill (surface A is higher than B); negative values show "
    "loss, excavation, or cut (A is lower than B). Cells empty in either raster "
    "stay empty.<br><br>"
    "<b>Tips:</b> Set <b>Minimum change threshold</b> just above your survey noise "
    "level (for example <code>0.05</code> to <code>0.15</code> m) so tiny sensor "
    "variations are treated as zero change in volume totals."
)

INPUTS = (
    PortDef(PortType.RASTER, name="Raster A"),
    PortDef(PortType.RASTER, name="Raster B"),
)
OUTPUTS = (PortType.RASTER, PortType.TABLE)

_DIFF_BLOCK = 2048

PROCESSING_SPECS = {
    "barrier_task": "barrier_raster_difference",
    "input_ports": ("raster", "raster"),
    "output_ports": ("raster", "table"),
    "output_files": {
        "raster": "raster_difference.tif",
        "table": "difference_summary.csv",
    },
    "output_port": "raster",
    "output_globs": ("raster_difference.tif", "difference_summary.csv"),
    "qml": {"raster_difference.tif": "diverging"},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "band_a": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band from Raster A",
            "description": "1-based band number to read from Raster A.",
            "impact": "Use 1 for single-band terrain rasters, or pick the matching band index when comparing multi-band stacks.",
            "group": "Input",
        },
        "band_b": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band from Raster B",
            "description": "1-based band number to read from Raster B.",
            "impact": "Select the band in Raster B that represents the same measurement as Band A.",
            "group": "Input",
        },
        "resampling": {
            "type": "str",
            "default": "bilinear",
            "label": "Grid alignment resampling",
            "options": [
                ("Bilinear (smooth surfaces, recommended)", "bilinear"),
                ("Nearest Neighbor (exact classes / masks)", "nearest"),
                ("Cubic (high-detail terrain)", "cubic"),
            ],
            "option_hints": {
                "bilinear": "Averages the 4 nearest pixels smoothly; best default for elevation and continuous surfaces.",
                "nearest": "Copies exact original pixel values without blending; best for classified maps or masks.",
                "cubic": "Smooth 16-neighbor interpolation; sharper on steep terrain when downsampling/upsampling.",
            },
            "description": "Method used to resample Raster B if its grid or coordinate system differs from Raster A.",
            "impact": "Ignored automatically when both rasters already share the exact same pixel grid and CRS.",
            "group": "Alignment",
        },
        "threshold": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1000.0,
            "label": "Minimum change threshold (ignore smaller noise)",
            "description": "Changes smaller than or equal to this absolute amount count as zero in cut/fill totals.",
            "impact": "Filters out minor survey noise when computing fill_volume and cut_volume while preserving the full difference raster.",
            "group": "Volume",
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker written to pixels where either input has no data.",
            "impact": "Keep -9999.0 for compatibility with QGIS and standard GIS software.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _same_raster_grid(src_a, src_b) -> bool:
    """Return True when both open datasets share dimensions, CRS, and transform."""
    if int(src_a.width) != int(src_b.width) or int(src_a.height) != int(src_b.height):
        return False
    if src_a.crs != src_b.crs:
        return False
    return bool(src_a.transform.almost_equals(src_b.transform, precision=1e-6))


def _valid_float_mask(arr, src_nodata, out_nodata: float):
    import numpy as np

    mask = np.isfinite(arr) & (arr != float(out_nodata))
    if src_nodata is not None and not (
        isinstance(src_nodata, float) and math.isnan(src_nodata)
    ):
        mask &= arr != float(src_nodata)
    return mask


def barrier_raster_difference(ctx: dict) -> dict:
    """Stream-compute A - B onto A's grid and export difference GeoTIFF + CSV."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _open_tiled_output, _stamp_provenance_tag

    a_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    b_raw = str(ctx.get("in1_path") or "").strip()
    if not a_raw or not b_raw:
        raise RuntimeError(
            "Raster Difference requires two wired rasters (Raster A and Raster B)"
        )
    a_path = Path(a_raw)
    b_path = Path(b_raw)
    if not a_path.is_file() or not b_path.is_file():
        raise RuntimeError(
            "Raster Difference requires valid files for both Raster A and Raster B"
        )

    band_a = int(ctx.get("band_a", 1) or 1)
    band_b = int(ctx.get("band_b", 1) or 1)
    threshold = float(ctx.get("threshold", 0.0) or 0.0)
    if threshold < 0.0 or not math.isfinite(threshold):
        raise RuntimeError("Raster Difference: threshold must be >= 0")
    nodata = float(ctx.get("nodata_value", -9999.0))
    resampling_key = str(ctx.get("resampling", "bilinear") or "bilinear").strip().lower()
    resamp_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    if resampling_key not in resamp_map:
        raise RuntimeError(
            f"Raster Difference: unsupported resampling {resampling_key!r}"
        )
    resamp = resamp_map[resampling_key]

    out_tif = Path(scoped_file(ctx, "raster_difference.tif"))
    out_csv = Path(scoped_file(ctx, "difference_summary.csv"))
    tmp_tif = out_tif.with_name(out_tif.name + ".tmp")
    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    prov_tif = provenance.build_provenance(ctx, "raster_difference.tif")
    prov_csv = provenance.build_provenance(ctx, "difference_summary.csv")
    warnings: list[str] = []

    n = 0
    mean = 0.0
    m2 = 0.0
    min_diff = math.inf
    max_diff = -math.inf
    cut_cells = 0
    fill_cells = 0
    unchanged_cells = 0
    cut_sum = 0.0
    fill_sum = 0.0
    pixel_area = 0.0
    area_units = "m2"

    with rasterio.open(str(a_path)) as src_a, rasterio.open(str(b_path)) as src_b:
        if band_a < 1 or band_a > src_a.count:
            raise RuntimeError(
                f"Raster Difference: Raster A has {src_a.count} band(s), requested band {band_a}"
            )
        if band_b < 1 or band_b > src_b.count:
            raise RuntimeError(
                f"Raster Difference: Raster B has {src_b.count} band(s), requested band {band_b}"
            )
        if (src_a.crs is None) != (src_b.crs is None):
            raise RuntimeError(
                "Raster Difference: one raster has a CRS while the other has none"
            )

        if src_a.crs is not None and src_a.crs.is_geographic:
            area_units = "deg2"
            warnings.append(
                "Raster A uses a geographic CRS (degrees); area and volume columns are expressed in degree-based units rather than meters."
            )

        t = src_a.transform
        pixel_area = abs(float(t.a) * float(t.e) - float(t.b) * float(t.d))
        out_w, out_h = int(src_a.width), int(src_a.height)
        exact_grid = _same_raster_grid(src_a, src_b)

        vrt_ctx = (
            None
            if exact_grid
            else WarpedVRT(
                src_b,
                crs=src_a.crs,
                transform=src_a.transform,
                width=out_w,
                height=out_h,
                resampling=resamp,
                dtype="float64",
                src_nodata=src_b.nodata,
                nodata=nodata,
            )
        )

        out_tif.parent.mkdir(parents=True, exist_ok=True)
        try:
            reader_b = vrt_ctx if vrt_ctx is not None else src_b
            b_nodata_cmp = nodata if vrt_ctx is not None else src_b.nodata

            with _open_tiled_output(
                tmp_tif,
                out_w,
                out_h,
                src_a.transform,
                src_a.crs,
                nodata,
                1,
                "float32",
            ) as dst:
                _stamp_provenance_tag(dst, prov_tif)
                dst.set_band_description(1, "difference")

                for br0 in range(0, out_h, _DIFF_BLOCK):
                    bh = min(_DIFF_BLOCK, out_h - br0)
                    for bc0 in range(0, out_w, _DIFF_BLOCK):
                        bw = min(_DIFF_BLOCK, out_w - bc0)
                        win = Window(bc0, br0, bw, bh)
                        a_blk = src_a.read(band_a, window=win).astype(np.float64)
                        va = _valid_float_mask(a_blk, src_a.nodata, nodata)
                        if not va.any():
                            continue

                        b_blk = reader_b.read(band_b, window=win).astype(np.float64)
                        vb = _valid_float_mask(b_blk, b_nodata_cmp, nodata)
                        both = va & vb
                        if not both.any():
                            continue

                        raw = a_blk[both] - b_blk[both]
                        finite_pair = np.isfinite(raw)
                        if not finite_pair.any():
                            continue

                        vals = raw[finite_pair]
                        out_blk = np.full((bh, bw), nodata, dtype=np.float32)
                        flat_both = np.flatnonzero(both)[finite_pair]
                        out_blk.ravel()[flat_both] = vals.astype(np.float32)
                        dst.write(out_blk, 1, window=win)

                        bn = int(vals.size)
                        bmean = float(vals.mean())
                        bm2 = float(np.sum((vals - bmean) ** 2))
                        if n == 0:
                            n, mean, m2 = bn, bmean, bm2
                        else:
                            delta = bmean - mean
                            new_n = n + bn
                            mean = mean + delta * (bn / new_n)
                            m2 = m2 + bm2 + delta * delta * (n * bn / new_n)
                            n = new_n

                        min_diff = min(min_diff, float(vals.min()))
                        max_diff = max(max_diff, float(vals.max()))

                        cut_m = vals < -threshold
                        fill_m = vals > threshold
                        cut_c = int(cut_m.sum())
                        fill_c = int(fill_m.sum())
                        cut_cells += cut_c
                        fill_cells += fill_c
                        unchanged_cells += bn - cut_c - fill_c
                        if cut_c:
                            cut_sum += float(np.sum(-vals[cut_m]))
                        if fill_c:
                            fill_sum += float(np.sum(vals[fill_m]))

            tmp_tif.replace(out_tif)
        finally:
            if vrt_ctx is not None:
                vrt_ctx.close()
            if tmp_tif.exists():
                tmp_tif.unlink(missing_ok=True)

    if n == 0:
        warnings.append(
            "Raster Difference: no overlapping valid pixels between Raster A and Raster B (all NODATA)"
        )

    cut_area = cut_cells * pixel_area
    fill_area = fill_cells * pixel_area
    cut_volume = cut_sum * pixel_area
    fill_volume = fill_sum * pixel_area
    net_volume = fill_volume - cut_volume
    std_diff = math.sqrt(max(0.0, m2 / n)) if n > 0 else float("nan")

    def _fmt(val: float) -> str:
        if not math.isfinite(val):
            return ""
        return f"{val:.6f}"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "valid_cells",
                    "pixel_area",
                    "area_units",
                    "threshold",
                    "cut_cells",
                    "fill_cells",
                    "unchanged_cells",
                    "cut_area",
                    "fill_area",
                    "cut_volume",
                    "fill_volume",
                    "net_volume",
                    "mean_diff",
                    "std_diff",
                    "min_diff",
                    "max_diff",
                ]
            )
            writer.writerow(
                [
                    n,
                    _fmt(pixel_area),
                    area_units,
                    _fmt(threshold),
                    cut_cells,
                    fill_cells,
                    unchanged_cells,
                    _fmt(cut_area),
                    _fmt(fill_area),
                    _fmt(cut_volume),
                    _fmt(fill_volume),
                    _fmt(net_volume),
                    _fmt(mean) if n > 0 else "",
                    _fmt(std_diff),
                    _fmt(min_diff) if n > 0 else "",
                    _fmt(max_diff) if n > 0 else "",
                ]
            )
        tmp_csv.replace(out_csv)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    provenance.write_sidecar(
        out_tif,
        prov_tif,
        {"raster_a": str(a_path), "raster_b": str(b_path), "threshold": threshold},
    )
    provenance.write_sidecar(
        out_csv,
        prov_csv,
        {"raster_a": str(a_path), "raster_b": str(b_path), "valid_cells": n},
    )

    payload: dict = {
        "file": str(out_tif),
        "csv": str(out_csv),
        "kind": "Raster Difference",
        "node": NODE_ID,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
