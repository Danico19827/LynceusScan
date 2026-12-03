# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared barrier machinery for Merge Rasters & multiband consolidation.

Supports both single-band continuous mosaics (via ``finish_mosaic``) and
multiband rasters/satellite imagery (via bounded 2048px WarpedVRT streaming).
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil

MAX_MERGE_INPUTS = 8
_MERGE_BLOCK = 2048

MERGE_CONFIG_SCHEMA = {
    "method": {
        "type": "str",
        "default": "first",
        "label": "Overlap rule",
        "options": [
            ("Keep first input (port order)", "first"),
            ("Keep last input", "last"),
            ("Minimum value", "min"),
            ("Maximum value", "max"),
        ],
        "option_hints": {
            "first": "Where rasters overlap, keeps pixels from Raster 1 first (then Raster 2, etc.).",
            "last": "Where rasters overlap, later-wired inputs overwrite earlier ones.",
            "min": "Takes the lowest valid pixel value across overlapping inputs.",
            "max": "Takes the highest valid pixel value across overlapping inputs.",
        },
        "description": "Rule deciding which pixel value wins where two input rasters overlap.",
        "impact": "Adjacent non-overlapping tiles combine identically under every rule; matters only inside overlap zones.",
        "group": "Merge",
    },
    "nodata_value": {
        "type": "float",
        "default": -9999.0,
        "minimum": -99999.0,
        "maximum": 99999.0,
        "label": "No-data value",
        "description": "Numeric marker written to cells with no valid pixel in any input raster.",
        "impact": "Keep -9999.0 for compatibility with QGIS and standard GIS software.",
        "group": "Advanced",
        "advanced": True,
    },
}


def _wired_inputs(task_ctx: dict) -> list[str]:
    """Provider files actually wired, in plug order."""
    files = []
    pos = 0
    while True:
        key = f"in{pos}_path"
        if pos >= MAX_MERGE_INPUTS and key not in task_ctx:
            break
        path = task_ctx.get(key, "") or ""
        if path and Path(path).is_file():
            files.append(str(path))
        pos += 1
    return files


def _describe(path: str) -> dict:
    """Header facts needed for merge validation (no pixel reads)."""
    import rasterio

    with rasterio.open(path) as src:
        return {
            "crs": str(src.crs) if src.crs else "",
            "dtype": str(src.dtypes[0]) if src.dtypes else "float32",
            "count": int(src.count),
            "res": (abs(float(src.transform.a)), abs(float(src.transform.e))),
            "nodata": src.nodata,
            "bounds": (
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ),
            "descriptions": tuple(src.descriptions or ()),
        }


def _copy_bands_sidecar(files: list[str], out_path: Path) -> None:
    """Propagate ``.bands.json`` sidecar from the first source that carries one."""
    for src_file in files:
        sidecar = Path(src_file).with_suffix(".bands.json")
        if sidecar.is_file():
            shutil.copy2(str(sidecar), str(out_path.with_suffix(".bands.json")))
            return


def merge_multiband_windowed(
    files: list[str],
    out_path: str | Path,
    *,
    crs: str | None,
    nodata: float,
    method: str = "first",
    metadata: dict | None = None,
) -> bool:
    """Stream-merge multi-band rasters/imagery in 2048px blocks.

    Returns True if any valid data was written, False when all-NODATA.
    """
    from affine import Affine
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    from lynceus.processing.raster_io import _open_tiled_output

    infos = [_describe(p) for p in files]
    dtype_str = infos[0]["dtype"]
    dtype_obj = np.dtype(dtype_str)
    count = infos[0]["count"]
    res_x, res_y = infos[0]["res"]
    res_x = res_x if res_x > 0 else 1.0
    res_y = res_y if res_y > 0 else 1.0

    src_nd = infos[0]["nodata"]
    out_nodata = (
        src_nd
        if src_nd is not None
        else (
            float(nodata)
            if dtype_obj.kind == "f"
            else (int(nodata) if dtype_obj.kind == "i" else 0)
        )
    )
    nd_scalar = (
        float("nan")
        if isinstance(out_nodata, float) and math.isnan(out_nodata)
        else dtype_obj.type(out_nodata)
    )

    west = min(i["bounds"][0] for i in infos)
    south = min(i["bounds"][1] for i in infos)
    east = max(i["bounds"][2] for i in infos)
    north = max(i["bounds"][3] for i in infos)
    dst_w = max(1, int(math.ceil((east - west) / res_x - 1e-6)))
    dst_h = max(1, int(math.ceil((north - south) / res_y - 1e-6)))
    dst_transform = Affine(res_x, 0.0, west, 0.0, -res_y, north)
    dst_crs = crs or infos[0]["crs"] or None

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.with_name(out.name + ".tmp")

    srcs = []
    vrts = []
    written_valid = False
    try:
        for path in files:
            src = rasterio.open(path)
            srcs.append(src)
            vrts.append(
                WarpedVRT(
                    src,
                    crs=dst_crs,
                    transform=dst_transform,
                    width=dst_w,
                    height=dst_h,
                    resampling=Resampling.nearest,
                    src_nodata=src.nodata,
                    nodata=out_nodata,
                    dtype=dtype_str,
                )
            )

        with _open_tiled_output(
            tmp_path,
            dst_w,
            dst_h,
            dst_transform,
            dst_crs,
            out_nodata,
            count,
            dtype_str,
            metadata=metadata,
        ) as dst:
            for b_i, desc in enumerate(infos[0]["descriptions"], start=1):
                if desc:
                    dst.set_band_description(b_i, desc)

            nd_is_nan = isinstance(out_nodata, float) and math.isnan(out_nodata)
            for r0 in range(0, dst_h, _MERGE_BLOCK):
                bh = min(_MERGE_BLOCK, dst_h - r0)
                for c0 in range(0, dst_w, _MERGE_BLOCK):
                    bw = min(_MERGE_BLOCK, dst_w - c0)
                    win = Window(c0, r0, bw, bh)
                    acc = np.full((count, bh, bw), nd_scalar, dtype=dtype_obj)
                    valid_acc = np.zeros((count, bh, bw), dtype=bool)
                    for vrt in vrts:
                        arr = vrt.read(window=win)
                        if dtype_obj.kind == "f":
                            v = np.isfinite(arr)
                        else:
                            v = np.ones_like(arr, dtype=bool)
                        if not nd_is_nan and out_nodata is not None:
                            v &= arr != out_nodata
                        if not v.any():
                            continue
                        if method == "first":
                            take = v & ~valid_acc
                            acc[take] = arr[take]
                        elif method == "last":
                            acc[v] = arr[v]
                        elif method == "min":
                            both = v & valid_acc
                            only_new = v & ~valid_acc
                            acc[only_new] = arr[only_new]
                            acc[both] = np.minimum(acc[both], arr[both])
                        elif method == "max":
                            both = v & valid_acc
                            only_new = v & ~valid_acc
                            acc[only_new] = arr[only_new]
                            acc[both] = np.maximum(acc[both], arr[both])
                        valid_acc |= v

                    if valid_acc.any():
                        written_valid = True
                        dst.write(acc, window=win)

        tmp_path.replace(out)
    finally:
        for vrt in vrts:
            try:
                vrt.close()
            except Exception:
                pass
        for src in srcs:
            try:
                src.close()
            except Exception:
                pass
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    _copy_bands_sidecar(files, out)
    return written_valid


def merge_rasters(
    task_ctx: dict,
    *,
    session_file: str,
    kind_label: str,
    display_label: str,
    module_id: str,
    nodata_default: float = -9999.0,
) -> dict:
    """Fuse wired compatible rasters into one shared-scale mosaic."""
    import numpy as np

    from lynceus.nodes._paths import scoped_file
    from lynceus.nodes._point_source import clean_crs
    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        _raster_shape,
        _valid_box_streaming,
        finish_mosaic,
        write_geotiff,
    )

    files = _wired_inputs(task_ctx)
    if len(files) < 2:
        raise RuntimeError(
            f"Merge {display_label} needs at least two rasters wired "
            f"(got {len(files)})"
        )
    nodata = float(task_ctx.get("nodata_value", nodata_default))
    method = str(task_ctx.get("method", "first"))
    if method not in ("first", "last", "min", "max"):
        raise RuntimeError(
            f"Merge {display_label}: unknown method {method!r} "
            "(expected first/last/min/max)"
        )

    infos = [_describe(path) for path in files]
    crs_set = {info["crs"] for info in infos if info["crs"]}
    if len(crs_set) > 1:
        raise RuntimeError(
            f"Merge {display_label} needs one CRS, got "
            + ", ".join(sorted(f"'{crs}'" for crs in crs_set))
        )
    dtypes = {info["dtype"] for info in infos}
    counts = {info["count"] for info in infos}
    if len(dtypes) > 1 or len(counts) > 1:
        raise RuntimeError(
            f"Merge {display_label} needs matching dtype/bands, got "
            f"dtype={sorted(dtypes)} bands={sorted(counts)}"
        )
    warnings: list[str] = []
    resolutions = {info["res"] for info in infos}
    if len(resolutions) > 1:
        warnings.append(
            f"Merge {display_label}: inputs differ in resolution; "
            "resampling to the first input's grid (nearest)"
        )

    prov_doc = provenance.build_provenance(task_ctx, session_file)
    out_path = scoped_file(task_ctx, session_file)
    _, _, first_transform, first_crs, _ = _raster_shape(files[0])
    crs_in = str(first_crs) if first_crs else None
    crs_out = clean_crs(task_ctx.get("crs")) or crs_in
    band_count = infos[0]["count"]

    if band_count > 1:
        written = merge_multiband_windowed(
            files,
            out_path,
            crs=crs_out,
            nodata=nodata,
            method=method,
            metadata=prov_doc,
        )
        if not written:
            warnings.append(
                f"Merge {display_label}: every input is all-NODATA; "
                "merged written as all-NODATA"
            )
    else:
        bounds = [_valid_box_streaming(str(path), nodata) for path in files]
        if all(bound is None for bound in bounds):
            width, height, first_transform, _, _ = _raster_shape(files[0])
            grid = np.full((height, width), nodata, dtype=np.float32)
            write_geotiff(
                out_path,
                grid,
                first_transform,
                crs=crs_out,
                nodata=nodata,
                metadata=prov_doc,
            )
            return {
                "file": out_path,
                "kind": kind_label,
                "node": module_id,
                "display_name": display_label,
                "warnings": [
                    f"Merge {display_label}: every input is all-NODATA; "
                    "merged written as all-NODATA"
                ],
            }

        finish_mosaic(
            files,
            out_path,
            crs=crs_out,
            nodata=nodata,
            metadata=prov_doc,
            method=method,
            memory_budget_bytes=task_ctx.get("_raster_grid_memory_budget_bytes"),
            notes=task_ctx.setdefault("_bounded_notes", []),
        )
        _copy_bands_sidecar(files, Path(out_path))

    payload = {
        "file": out_path,
        "kind": kind_label,
        "node": module_id,
        "display_name": display_label,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
