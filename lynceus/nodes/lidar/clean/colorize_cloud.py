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

_SAMPLE_BLOCK = 262_144
_RASTER_META_CACHE: dict[tuple[str, int, tuple[int, int, int]], dict] = {}
_TRANSFORMER_CACHE: dict[tuple[str, str], object] = {}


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


def _resolve_rgb_bands(src, ortho_path: str, bands: tuple[int, int, int]) -> tuple[int, int, int]:
    """Auto-resolve R/G/B band indices from sidecar or band descriptions when default (1,2,3)."""
    if bands != (1, 2, 3) or src.count < 3:
        return bands
    name_to_idx: dict[str, int] = {}
    try:
        from lynceus.processing.imagery import read_bands_sidecar

        sc = read_bands_sidecar(Path(ortho_path))
        if isinstance(sc, dict):
            for b in sc.get("bands") or []:
                if isinstance(b, dict) and b.get("name") and b.get("index"):
                    name_to_idx[str(b["name"]).strip().lower()] = int(b["index"])
    except Exception:
        pass
    if not name_to_idx:
        for i, desc in enumerate(src.descriptions or (), start=1):
            if desc:
                name_to_idx[str(desc).strip().lower()] = i
    if {"red", "green", "blue"}.issubset(name_to_idx):
        return (name_to_idx["red"], name_to_idx["green"], name_to_idx["blue"])
    return bands


def _parse_qml_stops(ortho_path: str) -> list[tuple[float, tuple[int, int, int]]] | None:
    """Parse ``<item value=... color=#rrggbb/>`` ramp stops from companion ``.qml``."""
    import xml.etree.ElementTree as ET

    qml_path = Path(ortho_path).with_suffix(".qml")
    if not qml_path.is_file():
        return None
    try:
        root = ET.fromstring(qml_path.read_text(encoding="utf-8", errors="ignore"))
        stops: list[tuple[float, tuple[int, int, int]]] = []
        for item in root.iter("item"):
            val_s = item.attrib.get("value")
            col_s = item.attrib.get("color", "")
            if val_s is None or not col_s.startswith("#") or len(col_s) < 7:
                continue
            v = float(val_s)
            r = int(col_s[1:3], 16)
            g = int(col_s[3:5], 16)
            b = int(col_s[5:7], 16)
            if math.isfinite(v):
                stops.append((v, (r, g, b)))
        if len(stops) >= 2:
            stops.sort(key=lambda s: s[0])
            return stops
    except Exception:
        pass
    return None


def _global_stretch_bounds(
    src,
    bands: tuple[int, ...],
    nodata,
) -> tuple[list[tuple[float, float]], bool]:
    """Compute seamless global ``(p2, p98)`` per band and detect reflectance imagery."""
    import numpy as np

    is_reflectance = False
    try:
        tags = src.tags() or {}
        sf = tags.get("scale_factor")
        if sf is not None and 0.0 < float(sf) < 0.01:
            is_reflectance = True
    except Exception:
        pass

    ov_w = min(256, max(1, src.width))
    ov_h = min(256, max(1, src.height))
    ov = src.read(list(bands), out_shape=(len(bands), ov_h, ov_w)).astype(np.float64)
    bounds: list[tuple[float, float]] = []
    max_obs = 0.0
    for i in range(len(bands)):
        arr = ov[i]
        m = np.isfinite(arr)
        if nodata is not None and math.isfinite(float(nodata)):
            m &= arr != float(nodata)
        vals = arr[m]
        if vals.size:
            lo = float(np.percentile(vals, 2.0))
            hi = float(np.percentile(vals, 98.0))
            max_obs = max(max_obs, float(np.max(vals)))
            if hi <= lo:
                lo = 0.0
                hi = max(1.0, float(np.max(vals)) * 1.25)
            bounds.append((lo, hi))
        else:
            bounds.append((0.0, 1.0))

    src_dtype = str(src.dtypes[bands[0] - 1]).lower()
    if src_dtype == "uint16" and 0.0 < max_obs <= 12000.0:
        is_reflectance = True
    return bounds, is_reflectance


def _scale_to_uint16(
    vals,
    src_dtype: str,
    scale_mode: str,
    *,
    stretch_bounds: list[tuple[float, float]] | None = None,
    is_reflectance: bool = False,
):
    """Scale sampled RGB array of shape ``(3, N)`` into LAS uint16 [0..65535]."""
    import numpy as np

    mode = scale_mode
    if mode == "auto":
        dt = str(src_dtype).lower()
        if dt == "uint8":
            mode = "uint8"
        elif is_reflectance:
            mode = "stretch"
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

    if mode == "stretch" and stretch_bounds and len(stretch_bounds) == 3:
        out = np.empty_like(vals, dtype=np.float32)
        for c in range(3):
            lo, hi = stretch_bounds[c]
            span = max(1e-6, hi - lo)
            out[c] = np.clip((vals[c] - lo) / span, 0.0, 1.0) * 65535.0
        return np.rint(out).astype(np.uint16)
    if mode == "uint8":
        scaled = np.rint(np.clip(vals, 0.0, 255.0) * 257.0)
    elif mode == "float01":
        scaled = np.rint(np.clip(vals, 0.0, 1.0) * 65535.0)
    else:
        scaled = np.rint(np.clip(vals, 0.0, 65535.0))
    return scaled.astype(np.uint16)


def _get_cached_raster_meta(src, ortho_path: str, bands: tuple[int, int, int]) -> dict:
    """Cache per-worker raster metadata, resolved RGB bands, global stretch, and QML."""
    try:
        mtime_ns = Path(ortho_path).stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    key = (str(ortho_path), mtime_ns, bands)
    cached = _RASTER_META_CACHE.get(key)
    if cached is not None:
        return cached

    single_band = src.count == 1
    eff_bands = bands
    if not single_band:
        eff_bands = _resolve_rgb_bands(src, ortho_path, bands)
        max_band = max(eff_bands)
        if max_band > src.count:
            raise RuntimeError(
                f"{NODE_ID}: orthomosaic {Path(ortho_path).name!r} has {src.count} "
                f"band(s), cannot read RGB bands {list(eff_bands)}"
            )
    read_bands = (1,) if single_band else eff_bands
    tr = src.transform
    if tr.b != 0 or tr.d != 0:
        raise RuntimeError(f"{NODE_ID}: rotated orthomosaic is unsupported")
    nodata = src.nodata
    src_dtype = str(src.dtypes[read_bands[0] - 1])
    stretch_bounds, is_reflectance = _global_stretch_bounds(src, read_bands, nodata)
    qml_stops = _parse_qml_stops(ortho_path) if single_band else None
    meta = {
        "single_band": single_band,
        "read_bands": list(read_bands),
        "tr": tr,
        "width": src.width,
        "height": src.height,
        "nodata": nodata,
        "src_dtype": src_dtype,
        "stretch_bounds": stretch_bounds,
        "is_reflectance": is_reflectance,
        "qml_stops": qml_stops,
        "bounds": tuple(src.bounds),
        "crs": src.crs,
    }
    if len(_RASTER_META_CACHE) > 16:
        _RASTER_META_CACHE.clear()
    _RASTER_META_CACHE[key] = meta
    return meta


def _transform_xy_fast(xs, ys, cloud_crs: str, src_crs, pixel_size: float):
    """Transform XY coordinates using a fast local affine fit when sub-pixel accurate."""
    import numpy as np
    import pyproj

    c_key = str(cloud_crs)
    r_key = str(src_crs)
    tr_key = (c_key, r_key)
    transformer = _TRANSFORMER_CACHE.get(tr_key)
    if transformer is None:
        c_crs = pyproj.CRS.from_user_input(cloud_crs)
        r_crs = pyproj.CRS.from_user_input(src_crs)
        if c_crs == r_crs:
            _TRANSFORMER_CACHE[tr_key] = False
            return xs, ys
        transformer = pyproj.Transformer.from_crs(c_crs, r_crs, always_xy=True)
        _TRANSFORMER_CACHE[tr_key] = transformer
    elif transformer is False:
        return xs, ys

    if xs.size <= 4096:
        rx, ry = transformer.transform(xs, ys)
        return np.asarray(rx, dtype=np.float64), np.asarray(ry, dtype=np.float64)

    x0 = float(np.min(xs))
    x1 = float(np.max(xs))
    y0 = float(np.min(ys))
    y1 = float(np.max(ys))
    if not (math.isfinite(x0) and math.isfinite(x1) and math.isfinite(y0) and math.isfinite(y1)):
        rx, ry = transformer.transform(xs, ys)
        return np.asarray(rx, dtype=np.float64), np.asarray(ry, dtype=np.float64)

    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    gx = np.array([x0, x1, x0, x1, xm, xm, x0, x1, xm], dtype=np.float64)
    gy = np.array([y0, y0, y1, y1, ym, y0, ym, ym, y1], dtype=np.float64)
    tx, ty = transformer.transform(gx, gy)
    tx = np.asarray(tx, dtype=np.float64)
    ty = np.asarray(ty, dtype=np.float64)
    if np.all(np.isfinite(tx)) and np.all(np.isfinite(ty)):
        # Least-squares affine fit over the 9 tile sample points.
        A = np.column_stack([np.ones_like(gx), gx - xm, gy - ym])
        cx, *_ = np.linalg.lstsq(A, tx, rcond=None)
        cy, *_ = np.linalg.lstsq(A, ty, rcond=None)
        err_x = float(np.max(np.abs(A @ cx - tx)))
        err_y = float(np.max(np.abs(A @ cy - ty)))
        tol = max(1e-4, 0.02 * float(pixel_size))
        if err_x <= tol and err_y <= tol:
            dx = xs - xm
            dy = ys - ym
            rx = cx[0] + cx[1] * dx + cx[2] * dy
            ry = cy[0] + cy[1] * dx + cy[2] * dy
            return rx, ry

    rx, ry = transformer.transform(xs, ys)
    return np.asarray(rx, dtype=np.float64), np.asarray(ry, dtype=np.float64)


def _colorize_single_band(vals_1d, qml_stops, stretch_bounds: list[tuple[float, float]]):
    """Map a 1D array of single-band values to ``(3, N)`` uint16 RGB."""
    import numpy as np

    if qml_stops:
        xs = np.array([s[0] for s in qml_stops], dtype=np.float64)
        rs = np.array([s[1][0] for s in qml_stops], dtype=np.float64)
        gs = np.array([s[1][1] for s in qml_stops], dtype=np.float64)
        bs = np.array([s[1][2] for s in qml_stops], dtype=np.float64)
        r = np.rint(np.clip(np.interp(vals_1d, xs, rs), 0.0, 255.0) * 257.0).astype(np.uint16)
        g = np.rint(np.clip(np.interp(vals_1d, xs, gs), 0.0, 255.0) * 257.0).astype(np.uint16)
        b = np.rint(np.clip(np.interp(vals_1d, xs, bs), 0.0, 255.0) * 257.0).astype(np.uint16)
        return np.vstack((r, g, b))

    lo, hi = stretch_bounds[0]
    span = max(1e-6, hi - lo)
    norm = np.clip((vals_1d - lo) / span, 0.0, 1.0)
    gray = np.rint(norm * 65535.0).astype(np.uint16)
    return np.vstack((gray, gray, gray))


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
    import rasterio
    from rasterio.windows import Window

    n = int(xs.size)
    rgb_u16 = np.zeros((3, n), dtype=np.uint16)
    hit_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return rgb_u16, hit_mask

    with rasterio.open(str(ortho_path)) as src:
        meta = _get_cached_raster_meta(src, ortho_path, bands)
        single_band = meta["single_band"]
        read_bands = meta["read_bands"]
        tr = meta["tr"]
        width = meta["width"]
        height = meta["height"]
        nodata = meta["nodata"]
        src_dtype = meta["src_dtype"]
        stretch_bounds = meta["stretch_bounds"]
        is_reflectance = meta["is_reflectance"]
        qml_stops = meta["qml_stops"]
        left, bottom, right, top = meta["bounds"]
        src_crs = meta["crs"]

        rx, ry = xs, ys
        if src_crs is not None and cloud_crs:
            px_sz = min(abs(float(tr.a)), abs(float(tr.e)))
            rx, ry = _transform_xy_fast(xs, ys, cloud_crs, src_crs, px_sz)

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
        raw_data = src.read(read_bands, window=win)
        uint8_fast = (
            sampling == "nearest"
            and not single_band
            and str(src_dtype).lower() == "uint8"
            and scale_mode in ("auto", "uint8")
            and nodata is None
        )
        if uint8_fast:
            data_u8 = raw_data
            valid = None
        else:
            data_f = raw_data.astype(np.float32, copy=False)
            valid = np.all(np.isfinite(data_f), axis=0)
            if nodata is not None and math.isfinite(float(nodata)):
                nd_f = np.float32(nodata)
                valid &= ~np.all(data_f == nd_f, axis=0)

        bh = raw_data.shape[1]
        bw = raw_data.shape[2]

        for lo in range(0, idx_in.size, _SAMPLE_BLOCK):
            hi = min(idx_in.size, lo + _SAMPLE_BLOCK)
            lc = cf[lo:hi] - c0
            lr = rf[lo:hi] - r0
            if uint8_fast:
                ci = np.clip(np.rint(lc).astype(np.int64), 0, bw - 1)
                ri = np.clip(np.rint(lr).astype(np.int64), 0, bh - 1)
                dst_idx = idx_in[lo:hi]
                rgb_u16[:, dst_idx] = data_u8[:, ri, ci].astype(np.uint16) * np.uint16(257)
                hit_mask[dst_idx] = True
                continue

            if sampling == "nearest":
                ci = np.clip(np.rint(lc).astype(np.int64), 0, bw - 1)
                ri = np.clip(np.rint(lr).astype(np.int64), 0, bh - 1)
                ok = valid[ri, ci]
                if not ok.any():
                    continue
                hit = np.flatnonzero(ok)
                chunk_vals = data_f[:, ri[hit], ci[hit]]
            else:
                x0 = np.clip(np.floor(lc).astype(np.int64), 0, bw - 1)
                y0 = np.clip(np.floor(lr).astype(np.int64), 0, bh - 1)
                x1 = np.minimum(x0 + 1, bw - 1)
                y1 = np.minimum(y0 + 1, bh - 1)
                fx = (lc - x0).astype(np.float32)
                fy = (lr - y0).astype(np.float32)
                np.clip(fx, 0.0, 1.0, out=fx)
                np.clip(fy, 0.0, 1.0, out=fy)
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
                w00 = (np.float32(1.0) - fx_i) * (np.float32(1.0) - fy_i)
                w10 = fx_i * (np.float32(1.0) - fy_i)
                w01 = (np.float32(1.0) - fx_i) * fy_i
                w11 = fx_i * fy_i
                chunk_vals = (
                    data_f[:, ay, ax] * w00
                    + data_f[:, ay, bx_i] * w10
                    + data_f[:, by_i, ax] * w01
                    + data_f[:, by_i, bx_i] * w11
                )

            if single_band:
                rgb_valid = _colorize_single_band(
                    chunk_vals[0], qml_stops, stretch_bounds
                )
            else:
                rgb_valid = _scale_to_uint16(
                    chunk_vals,
                    src_dtype,
                    scale_mode,
                    stretch_bounds=stretch_bounds,
                    is_reflectance=is_reflectance,
                )
            dst_idx = idx_in[lo + hit]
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
