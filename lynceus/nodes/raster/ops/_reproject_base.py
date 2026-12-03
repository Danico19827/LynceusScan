# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared windowed barrier machinery for Reproject / Resample Raster.

This module is NOT a node (no NODE_ID): variant modules call
``run_reproject_raster`` with their typed product contract. Reads and writes
stream through ``rasterio.vrt.WarpedVRT`` in bounded 2048x2048 blocks so large
mosaics and multi-band imagery reproject without loading full arrays into RAM.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil

REPROJECT_FAMILY_ID = "lynceus.nodes.raster.ops.reproject_raster"
_REPROJECT_BLOCK = 2048

REPROJECT_CONFIG_SCHEMA = {
    "target_crs": {
        "type": "str",
        "default": "",
        "label": "Target CRS (e.g. EPSG:32719)",
        "description": "Destination Coordinate Reference System such as EPSG:32719 (leave blank to keep source CRS or match Reference Raster).",
        "impact": "Reprojects the entire raster or image into the requested coordinate system.",
        "group": "Projection",
    },
    "resolution": {
        "type": "float",
        "default": 0.0,
        "minimum": 0.0,
        "maximum": 10000.0,
        "label": "Target pixel size (0 = automatic)",
        "description": "Output pixel size in units of the target CRS (0 lets the warp choose automatically or keep source spacing).",
        "impact": "Use to resample coarser or finer pixels when not snapping directly to a Reference Raster.",
        "group": "Projection",
    },
    "resampling": {
        "type": "str",
        "default": "bilinear",
        "label": "Resampling method",
        "options": [
            ("Bilinear (smooth surfaces, recommended)", "bilinear"),
            ("Nearest Neighbor (discrete classes / masks)", "nearest"),
            ("Cubic (sharp terrain / imagery)", "cubic"),
            ("Average (downsampling)", "average"),
            ("Lanczos (high-quality imagery)", "lanczos"),
        ],
        "option_hints": {
            "bilinear": "Smooth 4-pixel interpolation; ideal default for elevation models (DTM/DSM/CHM) and continuous rasters.",
            "nearest": "Preserves exact integer values without blending; required for classified maps, land cover, and QA bands.",
            "cubic": "Smooth 16-pixel curve fit; sharper detail than bilinear on high-resolution terrain.",
            "average": "Averages all contributing pixels when reducing resolution to coarser pixels.",
            "lanczos": "Sharpest resampling kernel for optical imagery while preserving edges.",
        },
        "description": "How new pixel values are calculated from neighboring input pixels.",
        "impact": "Use Nearest Neighbor for classes/categories; Bilinear, Cubic, or Average for continuous elevation and imagery.",
        "group": "Resampling",
    },
    "snap_to_reference": {
        "type": "bool",
        "default": True,
        "label": "Snap pixel grid to Reference Raster",
        "description": "Align the exact pixel origin, extent, and pixel size to the connected Reference Raster.",
        "impact": "Ensures 1-to-1 pixel alignment when subtracting rasters, clipping, or combining layers.",
        "group": "Projection",
    },
}


def _resolve_nodata(src) -> float | int:
    """Resolve a sensible NODATA fill value matching ``src.dtypes[0]``."""
    import numpy as np

    if src.nodata is not None:
        return src.nodata
    dtype_obj = np.dtype(src.dtypes[0])
    if dtype_obj.kind == "f":
        return -9999.0
    if dtype_obj.kind == "i":
        return -9999 if dtype_obj.itemsize >= 2 else -128
    return 0


def _valid_block_any(data, nodata) -> bool:
    """Return True if at least one pixel in ``data`` is finite and not NODATA."""
    import numpy as np

    mask = np.isfinite(data)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        mask &= data != nodata
    return bool(mask.any())


def _resolve_target_grid(
    src,
    *,
    ref_path: Path | None,
    target_crs_str: str,
    resolution: float,
    snap_to_reference: bool,
    display_label: str,
):
    """Compute ``(dst_crs, dst_transform, dst_width, dst_height)`` for warping."""
    from affine import Affine
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import calculate_default_transform

    if ref_path is not None:
        if not ref_path.is_file():
            raise RuntimeError(
                f"Reproject / Resample {display_label}: wired Reference Grid not found: {ref_path}"
            )
        with rasterio.open(str(ref_path)) as ref:
            if ref.crs is not None and src.crs is None:
                raise RuntimeError(
                    f"Reproject / Resample {display_label}: source raster has no CRS and cannot warp to Reference Grid"
                )
            if target_crs_str:
                try:
                    dst_crs = CRS.from_user_input(target_crs_str)
                except Exception as exc:
                    raise RuntimeError(
                        f"Reproject / Resample {display_label}: invalid target_crs {target_crs_str!r} ({exc})"
                    ) from exc
            else:
                dst_crs = ref.crs if ref.crs is not None else src.crs

            if snap_to_reference and (not target_crs_str or dst_crs == ref.crs):
                return ref.crs, ref.transform, int(ref.width), int(ref.height)

            if resolution > 0.0:
                res_arg: tuple[float, float] = (resolution, resolution)
            else:
                res_arg = (abs(float(ref.transform.a)), abs(float(ref.transform.e)))

            if src.crs is None and dst_crs is None:
                left, bottom, right, top = src.bounds
                rx, ry = res_arg
                w = max(1, int(math.ceil((right - left) / rx - 1e-6)))
                h = max(1, int(math.ceil((top - bottom) / ry - 1e-6)))
                return None, Affine(rx, 0.0, left, 0.0, -ry, top), w, h

            if src.crs is None:
                raise RuntimeError(
                    f"Reproject / Resample {display_label}: source raster has no CRS"
                )
            dst_transform, dst_w, dst_h = calculate_default_transform(
                src.crs,
                dst_crs,
                src.width,
                src.height,
                *src.bounds,
                resolution=res_arg,
            )
            return dst_crs, dst_transform, int(dst_w), int(dst_h)

    if not target_crs_str and resolution <= 0.0:
        raise RuntimeError(
            f"Reproject / Resample {display_label} requires a target_crs, a positive resolution, or a wired Reference Grid"
        )

    dst_crs = src.crs
    if target_crs_str:
        if src.crs is None:
            raise RuntimeError(
                f"Reproject / Resample {display_label}: source raster has no CRS and cannot reproject to {target_crs_str!r}"
            )
        try:
            dst_crs = CRS.from_user_input(target_crs_str)
        except Exception as exc:
            raise RuntimeError(
                f"Reproject / Resample {display_label}: invalid target_crs {target_crs_str!r} ({exc})"
            ) from exc

    res_opt = resolution if resolution > 0.0 else None
    if src.crs is None and dst_crs is None:
        left, bottom, right, top = src.bounds
        w = max(1, int(math.ceil((right - left) / resolution - 1e-6)))
        h = max(1, int(math.ceil((top - bottom) / resolution - 1e-6)))
        return None, Affine(resolution, 0.0, left, 0.0, -resolution, top), w, h

    dst_transform, dst_w, dst_h = calculate_default_transform(
        src.crs,
        dst_crs,
        src.width,
        src.height,
        *src.bounds,
        resolution=res_opt,
    )
    return dst_crs, dst_transform, int(dst_w), int(dst_h)


def run_reproject_raster(
    ctx: dict,
    *,
    input_port: str,
    session_file: str,
    kind_label: str,
    display_label: str,
    module_id: str,
) -> dict:
    """Reproject or resample a wired raster in bounded 2048x2048 blocks."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _open_tiled_output, _stamp_provenance_tag

    in_raw = str(
        ctx.get("in0_path") or ctx.get(f"{input_port}_path") or ctx.get("raster_path") or ""
    ).strip()
    in_path = Path(in_raw) if in_raw else Path(ctx["session_dir"]) / f"{input_port}.tif"
    if not in_path.is_file():
        raise RuntimeError(
            f"Reproject / Resample {display_label} requires an input {display_label} raster"
        )

    ref_raw = str(ctx.get("in1_path") or ctx.get("reference_raster_path") or "").strip()
    if not ref_raw and input_port != "raster":
        cand = str(ctx.get("raster_path") or "").strip()
        if cand and cand != str(in_path):
            ref_raw = cand
    ref_path = Path(ref_raw) if ref_raw else None

    target_crs_str = str(ctx.get("target_crs", "") or "").strip()
    resolution = float(ctx.get("resolution", 0.0) or 0.0)
    if resolution < 0.0 or not math.isfinite(resolution):
        raise RuntimeError(
            f"Reproject / Resample {display_label}: resolution must be >= 0"
        )
    resampling_key = str(ctx.get("resampling", "bilinear") or "bilinear").strip().lower()
    resamp_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "average": Resampling.average,
        "lanczos": Resampling.lanczos,
    }
    if resampling_key not in resamp_map:
        raise RuntimeError(
            f"Reproject / Resample {display_label}: unsupported resampling {resampling_key!r}"
        )
    resamp = resamp_map[resampling_key]
    snap_to_reference = bool(ctx.get("snap_to_reference", True))

    out_path = Path(scoped_file(ctx, session_file))
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    prov_doc = provenance.build_provenance(ctx, session_file)
    warnings: list[str] = []

    written_valid = False
    with rasterio.open(str(in_path)) as src:
        dst_crs, dst_transform, dst_w, dst_h = _resolve_target_grid(
            src,
            ref_path=ref_path,
            target_crs_str=target_crs_str,
            resolution=resolution,
            snap_to_reference=snap_to_reference,
            display_label=display_label,
        )
        dtype_str = str(src.dtypes[0])
        nodata = _resolve_nodata(src)
        count = int(src.count)
        descriptions = tuple(src.descriptions or ())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with WarpedVRT(
                src,
                crs=dst_crs,
                transform=dst_transform,
                width=dst_w,
                height=dst_h,
                resampling=resamp,
                src_nodata=src.nodata,
                nodata=nodata,
            ) as vrt:
                with _open_tiled_output(
                    tmp_path,
                    dst_w,
                    dst_h,
                    dst_transform,
                    dst_crs,
                    nodata,
                    count,
                    dtype_str,
                ) as dst:
                    _stamp_provenance_tag(dst, prov_doc)
                    for band_idx, desc in enumerate(descriptions, start=1):
                        if desc:
                            dst.set_band_description(band_idx, desc)

                    for br0 in range(0, dst_h, _REPROJECT_BLOCK):
                        bh = min(_REPROJECT_BLOCK, dst_h - br0)
                        for bc0 in range(0, dst_w, _REPROJECT_BLOCK):
                            bw = min(_REPROJECT_BLOCK, dst_w - bc0)
                            win = Window(bc0, br0, bw, bh)
                            data = vrt.read(window=win)
                            if not _valid_block_any(data, nodata):
                                continue
                            dst.write(data, window=win)
                            written_valid = True

            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    if not written_valid:
        warnings.append(
            f"Reproject / Resample {display_label}: no valid cells remained after warping (all NODATA)"
        )
    else:
        from lynceus.processing.qml_style import style_passthrough_raster

        style_passthrough_raster(out_path, in_path=in_path, in_type=input_port)

    bands_sidecar = in_path.with_suffix(".bands.json")
    if bands_sidecar.is_file():
        shutil.copy2(str(bands_sidecar), str(out_path.with_suffix(".bands.json")))

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_raster": str(in_path),
            "reference_grid": str(ref_path) if ref_path else None,
            "target_crs": str(dst_crs) if dst_crs else None,
            "resolution": resolution,
            "resampling": resampling_key,
            "snap_to_reference": snap_to_reference,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": kind_label,
        "node": module_id,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
