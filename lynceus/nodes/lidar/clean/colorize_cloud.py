# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Colorize Point Cloud from an Orthomosaic GeoTIFF.

Tile task: samples R/G/B bands of a wired orthomosaic (Imagery or Raster)
with automatic CRS reprojection and dtype scaling (uint8 0..255 -> uint16
0..65535), upgrading LAS point formats without RGB (PDRF 0->2, 1->3, 6->7)
so color channels travel cleanly into viewers and exports.
"""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes._point_source import (
    clean_crs,
    clean_out_path,
    point_src,
    read_cloud,
)
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.clean.colorize_cloud"
NODE_NAME = "Colorize Point Cloud"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Colorize Point Cloud</b> -- RGB from Orthomosaic<br><br>"
    "Assigns true-color Red, Green, and Blue (RGB) channels to every LiDAR "
    "point by sampling a georeferenced orthomosaic or multiband raster.<br><br>"
    "<b>How it works:</b> Reads the wired <i>Orthomosaic</i> window covering "
    "each tile (reprojecting point XY automatically if coordinate systems "
    "differ), scales 8-bit or float values into standard 16-bit LAS RGB "
    "(0-65535), and upgrades point formats lacking RGB (for example PDRF 0->2, "
    "1->3, or 6->7) while preserving all existing attributes and CRS.<br><br>"
    "<b>Tips:</b> Connect an <i>Input Raster</i> or <i>Input Imagery</i> node "
    "holding a drone or aerial RGB GeoTIFF, then attach <i>Export Point Cloud</i> "
    "to save the colorized LAZ."
)

INPUTS = (
    PortType.POINT_CLOUD,
    PortDef(
        PortType.DATA,
        accepts=(PortType.IMAGERY, PortType.RASTER),
        name="Orthomosaic",
    ),
)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_colorize_cloud",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "colorized",
    "output_globs": ("colorized/**/*.laz",),
    "config_schema": {
        "red_band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Red band index",
            "description": "1-based raster band index used for the LAS Red channel.",
            "impact": "Standard RGB GeoTIFFs use bands 1, 2, 3.",
            "group": "Bands",
        },
        "green_band": {
            "type": "int",
            "default": 2,
            "minimum": 1,
            "maximum": 64,
            "label": "Green band index",
            "description": "1-based raster band index used for the LAS Green channel.",
            "impact": "Change if your imagery stores bands in BGR or multispectral order.",
            "group": "Bands",
        },
        "blue_band": {
            "type": "int",
            "default": 3,
            "minimum": 1,
            "maximum": 64,
            "label": "Blue band index",
            "description": "1-based raster band index used for the LAS Blue channel.",
            "impact": "Change if your imagery stores bands in BGR or multispectral order.",
            "group": "Bands",
        },
        "sampling": {
            "type": "str",
            "default": "bilinear",
            "label": "Pixel sampling",
            "options": [
                ("Bilinear (smooth)", "bilinear"),
                ("Nearest pixel (sharp)", "nearest"),
            ],
            "option_hints": {
                "bilinear": "Interpolates colors smoothly across pixel boundaries; avoids blocky edges on dense clouds.",
                "nearest": "Picks the exact color of the containing pixel; preserves sharp boundaries and avoids blending across edges.",
            },
            "description": "How RGB values are sampled from the orthomosaic at each point location.",
            "impact": "Bilinear looks cleaner on high-density drone clouds; Nearest is slightly faster and keeps raw pixel values.",
            "group": "Sampling",
        },
        "scale_mode": {
            "type": "str",
            "default": "auto",
            "label": "Color value scaling",
            "options": [
                ("Auto-detect from raster dtype", "auto"),
                ("8-bit (0-255 -> 0-65535)", "uint8"),
                ("16-bit native (0-65535)", "uint16"),
                ("Float 0-1 -> 0-65535", "float01"),
            ],
            "option_hints": {
                "auto": "Automatically multiplies uint8 rasters by 257 (0-255 -> 0-65535), keeps uint16 as-is, and scales float rasters in [0, 1] or [0, 255].",
                "uint8": "Treats source pixel values as 0-255 and scales linearly to 0-65535.",
                "uint16": "Writes source pixel values directly into LAS 16-bit RGB channels.",
                "float01": "Scales normalized reflectance values in [0, 1] to 0-65535.",
            },
            "description": "How orthomosaic pixel intensities are converted into 16-bit LAS RGB channels.",
            "impact": "LAS viewers expect 16-bit RGB (0-65535). Auto-detect handles standard 8-bit drone orthomosaics automatically.",
            "group": "Sampling",
        },
        "outside_policy": {
            "type": "str",
            "default": "black",
            "label": "Points outside orthomosaic",
            "options": [
                ("Set to black (0, 0, 0)", "black"),
                ("Keep original RGB if present", "preserve"),
            ],
            "option_hints": {
                "black": "Assigns (0, 0, 0) to points outside imagery bounds or on NoData pixels.",
                "preserve": "Leaves existing point RGB values untouched when available (falls back to black on non-RGB inputs).",
            },
            "description": "Color assigned to points falling outside the orthomosaic extent or on NoData pixels.",
            "impact": "Points are never dropped; only their RGB channels are affected.",
            "group": "Sampling",
            "advanced": True,
        },
    },
}

_RGB_UPGRADE_MAP = {
    0: 2,
    1: 3,
    4: 5,
    6: 7,
    9: 10,
}

_SAMPLE_BLOCK = 524_288


def _target_rgb_format(header) -> tuple[int, str]:
    """Return ``(target_pdrf_id, target_version_str)`` guaranteed to have RGB."""
    pdrf = int(header.point_format.id)
    target_pdrf = _RGB_UPGRADE_MAP.get(pdrf, pdrf)
    version = str(header.version)
    if target_pdrf >= 6:
        try:
            major, minor = (int(p) for p in version.split(".")[:2])
        except ValueError:
            major, minor = 1, 4
        if (major, minor) < (1, 4):
            version = "1.4"
    return target_pdrf, version


def _build_rgb_header(header, scales, offsets, prov_doc: dict):
    """Create output LAS header with RGB support, copying VLRs and extra dims."""
    import laspy

    from lynceus.processing import provenance

    target_pdrf, target_version = _target_rgb_format(header)
    new_header = laspy.LasHeader(
        version=target_version, point_format=target_pdrf
    )
    new_header.offsets = offsets.copy()
    new_header.scales = scales.copy()
    try:
        for extra in header.point_format.extra_dimensions:
            new_header.add_extra_dim(
                laspy.ExtraBytesParams(
                    name=extra.name,
                    type=extra.dtype,
                    description=getattr(extra, "description", "") or "",
                )
            )
    except Exception:
        pass
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    provenance.fill_las_header(new_header, prov_doc)
    return new_header


def _upgrade_record_to_rgb(old_rec, new_header, scales, offsets):
    """Copy all shared dimensions from ``old_rec`` into an RGB-capable record."""
    import laspy
    import numpy as np

    n = len(old_rec)
    new_rec = laspy.ScaleAwarePointRecord.zeros(
        n,
        point_format=new_header.point_format,
        scales=scales,
        offsets=offsets,
    )
    old_dims = set(old_rec.point_format.dimension_names)
    new_dims = set(new_rec.point_format.dimension_names)
    shared = old_dims & new_dims
    for dim in shared:
        if dim in ("X", "Y", "Z"):
            continue
        try:
            new_rec[dim] = np.asarray(old_rec[dim])
        except Exception:
            continue
    new_rec.X = np.asarray(old_rec.X)
    new_rec.Y = np.asarray(old_rec.Y)
    new_rec.Z = np.asarray(old_rec.Z)
    return new_rec


def _scale_to_uint16(vals, src_dtype: str, scale_mode: str):
    """Scale sampled RGB array of shape ``(3, N)`` into LAS uint16 [0..65535]."""
    import numpy as np

    mode = scale_mode
    if mode == "auto":
        dt = str(src_dtype).lower()
        if dt == "uint8":
            mode = "uint8"
        elif dt == "uint16":
            mode = "uint16"
        else:
            finite = vals[np.isfinite(vals)]
            vmax = float(np.max(finite)) if finite.size else 0.0
            if vmax <= 1.0:
                mode = "float01"
            elif vmax <= 255.0:
                mode = "uint8"
            else:
                mode = "uint16"

    if mode == "uint8":
        scaled = np.rint(np.clip(vals, 0.0, 255.0) * 257.0)
    elif mode == "float01":
        scaled = np.rint(np.clip(vals, 0.0, 1.0) * 65535.0)
    else:
        scaled = np.rint(np.clip(vals, 0.0, 65535.0))
    return scaled.astype(np.uint16)


def _sample_rgb_orthomosaic(
    xs,
    ys,
    ortho_path: str,
    cloud_crs: str | None,
    bands: tuple[int, int, int],
    sampling: str,
    scale_mode: str,
):
    """Sample 3 RGB bands from ``ortho_path`` at ``(xs, ys)``.

    Returns ``(rgb_u16, hit_mask)`` where ``rgb_u16`` has shape ``(3, N)``
    dtype ``uint16`` and ``hit_mask`` is a boolean array of valid hits.
    """
    import numpy as np
    import pyproj
    import rasterio
    from rasterio.windows import Window

    n = int(xs.size)
    rgb_u16 = np.zeros((3, n), dtype=np.uint16)
    hit_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return rgb_u16, hit_mask

    with rasterio.open(str(ortho_path)) as src:
        max_band = max(bands)
        if max_band > src.count:
            raise RuntimeError(
                f"{NODE_ID}: orthomosaic {Path(ortho_path).name!r} has {src.count} "
                f"band(s), cannot read RGB bands {list(bands)}"
            )
        tr = src.transform
        if tr.b != 0 or tr.d != 0:
            raise RuntimeError(f"{NODE_ID}: rotated orthomosaic is unsupported")
        width, height = src.width, src.height
        nodata = src.nodata
        src_dtype = str(src.dtypes[bands[0] - 1])

        rx, ry = xs, ys
        if src.crs is not None and cloud_crs:
            c_crs = pyproj.CRS.from_user_input(cloud_crs)
            r_crs = pyproj.CRS.from_user_input(src.crs)
            if c_crs != r_crs:
                transformer = pyproj.Transformer.from_crs(
                    c_crs, r_crs, always_xy=True
                )
                rx, ry = transformer.transform(xs, ys)
                rx = np.asarray(rx, dtype=np.float64)
                ry = np.asarray(ry, dtype=np.float64)

        left, bottom, right, top = src.bounds
        in_bbox = (
            np.isfinite(rx)
            & np.isfinite(ry)
            & (rx >= left)
            & (rx <= right)
            & (ry >= bottom)
            & (ry <= top)
        )
        if not in_bbox.any():
            return rgb_u16, hit_mask

        idx_in = np.flatnonzero(in_bbox)
        bx = rx[idx_in]
        by = ry[idx_in]
        cols_f = (bx - tr.c) / tr.a - 0.5
        if tr.e > 0:
            rows_f = (by - tr.f) / tr.e - 0.5
        else:
            rows_f = (tr.f - by) / (-tr.e) - 0.5

        cf = np.clip(cols_f, 0.0, max(0.0, float(width - 1)))
        rf = np.clip(rows_f, 0.0, max(0.0, float(height - 1)))

        c0 = max(0, int(np.floor(cf.min())) - 1)
        r0 = max(0, int(np.floor(rf.min())) - 1)
        c1 = min(width - 1, int(np.ceil(cf.max())) + 1)
        r1 = min(height - 1, int(np.ceil(rf.max())) + 1)
        if c1 < c0 or r1 < r0:
            return rgb_u16, hit_mask

        win = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        data = src.read(list(bands), window=win).astype(np.float64)
        valid = np.all(np.isfinite(data), axis=0)
        if nodata is not None and math.isfinite(float(nodata)):
            nd_f = float(nodata)
            valid &= ~np.all(data == nd_f, axis=0)

        bh, bw = valid.shape
        sampled_f = np.zeros((3, idx_in.size), dtype=np.float64)
        valid_pts = np.zeros(idx_in.size, dtype=bool)

        for lo in range(0, idx_in.size, _SAMPLE_BLOCK):
            hi = min(idx_in.size, lo + _SAMPLE_BLOCK)
            lc = cf[lo:hi] - c0
            lr = rf[lo:hi] - r0
            if sampling == "nearest":
                ci = np.clip(np.rint(lc).astype(np.int64), 0, bw - 1)
                ri = np.clip(np.rint(lr).astype(np.int64), 0, bh - 1)
                ok = valid[ri, ci]
                if not ok.any():
                    continue
                hit = np.flatnonzero(ok)
                sampled_f[:, lo + hit] = data[:, ri[hit], ci[hit]]
                valid_pts[lo + hit] = True
            else:
                x0 = np.clip(np.floor(lc).astype(np.int64), 0, bw - 1)
                y0 = np.clip(np.floor(lr).astype(np.int64), 0, bh - 1)
                x1 = np.minimum(x0 + 1, bw - 1)
                y1 = np.minimum(y0 + 1, bh - 1)
                fx = np.clip(lc - x0, 0.0, 1.0)
                fy = np.clip(lr - y0, 0.0, 1.0)
                ok = (
                    valid[y0, x0]
                    & valid[y0, x1]
                    & valid[y1, x0]
                    & valid[y1, x1]
                )
                if not ok.any():
                    continue
                hit = np.flatnonzero(ok)
                ax, ay = x0[hit], y0[hit]
                bx_i, by_i = x1[hit], y1[hit]
                fx_i, fy_i = fx[hit], fy[hit]
                w00 = (1.0 - fx_i) * (1.0 - fy_i)
                w10 = fx_i * (1.0 - fy_i)
                w01 = (1.0 - fx_i) * fy_i
                w11 = fx_i * fy_i
                sampled_f[:, lo + hit] = (
                    data[:, ay, ax] * w00
                    + data[:, ay, bx_i] * w10
                    + data[:, by_i, ax] * w01
                    + data[:, by_i, bx_i] * w11
                )
                valid_pts[lo + hit] = True

        if valid_pts.any():
            hit_local = np.flatnonzero(valid_pts)
            rgb_valid = _scale_to_uint16(
                sampled_f[:, hit_local], src_dtype, scale_mode
            )
            dst_idx = idx_in[hit_local]
            rgb_u16[:, dst_idx] = rgb_valid
            hit_mask[dst_idx] = True

    return rgb_u16, hit_mask


def tile_colorize_cloud(tile: dict, ctx: dict) -> dict:
    """Sample RGB from wired orthomosaic and write colorized LAS/LAZ tile."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    out_path = clean_out_path(tile, ctx, "colorized")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    ortho_path = str(
        ctx.get("in1_path")
        or ctx.get("imagery_path")
        or ctx.get("raster_path")
        or ctx.get("data_path")
        or ""
    ).strip()
    if not ortho_path or not Path(ortho_path).is_file():
        raise RuntimeError(
            f"{NODE_ID}: orthomosaic raster missing at {ortho_path!r}; "
            "connect an Input Raster or Input Imagery node to Orthomosaic."
        )

    bands = (
        int(ctx.get("red_band", 1) or 1),
        int(ctx.get("green_band", 2) or 2),
        int(ctx.get("blue_band", 3) or 3),
    )
    sampling = str(ctx.get("sampling", "bilinear") or "bilinear").strip().lower()
    if sampling not in ("bilinear", "nearest"):
        raise ValueError(
            f"{NODE_ID}: unknown sampling {sampling!r} (expected 'bilinear' or 'nearest')"
        )
    scale_mode = str(ctx.get("scale_mode", "auto") or "auto").strip().lower()
    outside_policy = str(ctx.get("outside_policy", "black") or "black").strip().lower()

    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    src = point_src(tile, ctx)
    cloud, header, scales, offsets = read_cloud(src)

    new_header = _build_rgb_header(header, scales, offsets, prov_doc)
    backend = _laz_backend()

    if cloud.shape[0] == 0:
        empty_rec = laspy.ScaleAwarePointRecord.zeros(
            0,
            point_format=new_header.point_format,
            scales=scales,
            offsets=offsets,
        )
        with laspy.open(
            str(out_path), mode="w", header=new_header, laz_backend=backend
        ) as writer:
            writer.write_points(empty_rec)
        return {
            "tile_id": tile["tile_id"],
            "node": NODE_ID,
            "output": out_path,
            "colorized": 0,
            "warnings": [
                f"{tile['tile_id']}: no points in source; empty colorized tile written"
            ],
        }

    old_rec = laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )
    had_rgb = {"red", "green", "blue"} <= set(header.point_format.dimension_names)
    if int(header.point_format.id) != int(new_header.point_format.id):
        out_rec = _upgrade_record_to_rgb(old_rec, new_header, scales, offsets)
    else:
        out_rec = laspy.ScaleAwarePointRecord(
            cloud.copy(), new_header.point_format, scales=scales, offsets=offsets
        )

    cloud_crs = None
    try:
        parsed = header.parse_crs()
        if parsed is not None:
            cloud_crs = str(parsed)
    except Exception:
        pass
    if not cloud_crs:
        cloud_crs = clean_crs(ctx.get("crs"))

    xs = np.asarray(old_rec.x, dtype=np.float64)
    ys = np.asarray(old_rec.y, dtype=np.float64)
    rgb_u16, hit_mask = _sample_rgb_orthomosaic(
        xs, ys, ortho_path, cloud_crs, bands, sampling, scale_mode
    )

    if outside_policy == "preserve" and had_rgb:
        r_out = np.asarray(old_rec.red, dtype=np.uint16).copy()
        g_out = np.asarray(old_rec.green, dtype=np.uint16).copy()
        b_out = np.asarray(old_rec.blue, dtype=np.uint16).copy()
        if hit_mask.any():
            r_out[hit_mask] = rgb_u16[0, hit_mask]
            g_out[hit_mask] = rgb_u16[1, hit_mask]
            b_out[hit_mask] = rgb_u16[2, hit_mask]
    else:
        r_out = rgb_u16[0]
        g_out = rgb_u16[1]
        b_out = rgb_u16[2]

    out_rec.red = r_out
    out_rec.green = g_out
    out_rec.blue = b_out

    with laspy.open(
        str(out_path), mode="w", header=new_header, laz_backend=backend
    ) as writer:
        writer.write_points(out_rec)

    colorized_n = int(hit_mask.sum())
    outside_n = int(hit_mask.size - colorized_n)
    warnings: list[str] = []
    if outside_n > 0:
        warnings.append(
            f"{tile['tile_id']}: {outside_n} point(s) fell outside orthomosaic coverage or on NoData."
        )
    result: dict = {
        "tile_id": tile["tile_id"],
        "node": NODE_ID,
        "output": out_path,
        "colorized": colorized_n,
        "outside": outside_n,
        "point_format": int(new_header.point_format.id),
    }
    if warnings:
        result["warnings"] = warnings
    return result
