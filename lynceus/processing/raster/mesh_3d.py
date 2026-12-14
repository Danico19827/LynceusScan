# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Georeferenced 3D terrain mesh, glTF 2.0 (.glb) I/O, and hydrological flood solver.

Qt-free domain/processing module shared by:
- ``lynceus.nodes.raster.ops.terrain_mesh``
- ``lynceus.nodes.raster.ops.stream_network``
- ``lynceus.nodes.raster.ops.flood_simulation``
- ``lynceus.ui.viewers.mesh_3d``
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942   # b"BIN\0"

_COMP_FLOAT = 5126
_COMP_UINT = 5125

_D8_DR = (-1, -1, 0, 1, 1, 1, 0, -1)
_D8_DC = (0, 1, 1, 1, 0, -1, -1, -1)
_D8_DIST = (1.0, math.sqrt(2.0), 1.0, math.sqrt(2.0), 1.0, math.sqrt(2.0), 1.0, math.sqrt(2.0))


@dataclass(slots=True)
class Mesh3DScene:
    """In-memory georeferenced 3D terrain (+ optional water) scene."""

    terrain_positions: np.ndarray   # (N, 3) float32 local (east, north, up)
    terrain_normals: np.ndarray     # (N, 3) float32
    terrain_colors: np.ndarray      # (N, 3) float32 RGB in [0, 1]
    terrain_indices: np.ndarray     # (M,) uint32 triangle indices
    origin_xyz: tuple[float, float, float]
    crs: str
    bounds: tuple[float, float, float, float]  # (minx, miny, maxx, maxy)
    cell_size: tuple[float, float]             # (dx, dy)
    grid_shape: tuple[int, int]                # (rows, cols) of decimated grid
    z_min: float
    z_max: float
    # Optional interactive grid + water surface
    has_water: bool = False
    terrain_grid_z: np.ndarray | None = None   # (rows, cols) float32 local Z (NaN=nodata)
    water_grid_wse: np.ndarray | None = None   # (rows, cols) float32 local WSE (NaN=dry)
    flow_grid_vx: np.ndarray | None = None     # (rows, cols) float32 m/s east
    flow_grid_vy: np.ndarray | None = None     # (rows, cols) float32 m/s north
    water_positions: np.ndarray | None = None  # (Nw, 3) float32
    water_normals: np.ndarray | None = None    # (Nw, 3) float32
    water_flow_uv: np.ndarray | None = None    # (Nw, 2) float32 (vx, vy)
    water_depth_uv: np.ndarray | None = None   # (Nw, 2) float32 (depth_m, speed_ms)
    water_indices: np.ndarray | None = None    # (Mw,) uint32
    water_stats: dict[str, float] | None = None
    # Optional high-resolution UV-mapped overlay texture (RGBA uint8, A=0 for NoData)
    terrain_uv: np.ndarray | None = None       # (N, 2) float32 UV in [0, 1]
    overlay_rgba: np.ndarray | None = None     # (H_tex, W_tex, 4) uint8


def _hypsometric_rgb(z: np.ndarray, z_min: float, z_max: float) -> np.ndarray:
    """Natural terrain hypsometric color ramp (valley green -> ochre -> rock -> peak)."""
    span = max(z_max - z_min, 1e-6)
    t = np.clip((z - z_min) / span, 0.0, 1.0).astype(np.float32)
    stops = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    palette = np.array(
        [
            [0.24, 0.44, 0.26],  # valley green
            [0.52, 0.62, 0.34],  # olive / grass
            [0.72, 0.62, 0.44],  # warm earth / ochre
            [0.58, 0.50, 0.44],  # rock
            [0.90, 0.90, 0.92],  # high ridge
        ],
        dtype=np.float32,
    )
    rgb = np.empty((t.size, 3), dtype=np.float32)
    flat_t = t.ravel()
    for ch in range(3):
        rgb[:, ch] = np.interp(flat_t, stops, palette[:, ch])
    return rgb.reshape((*z.shape, 3))


def read_raster_decimated(
    path: str | Path, max_dim: int = 512
) -> tuple[np.ndarray, float, float, float, float, str]:
    """Read band 1 of a raster decimated to at most ``max_dim`` on its longest side.

    Uses rasterio's native overview/windowed resampling so multi-gigabyte DTMs
    load in milliseconds without allocating full-resolution arrays.
    Returns ``(z_grid, x0, y0, dx, dy, crs_str)``.
    """
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(str(path)) as src:
        rows, cols = src.height, src.width
        scale = max(1.0, max(rows, cols) / max(16, int(max_dim)))
        out_h = max(2, int(round(rows / scale)))
        out_w = max(2, int(round(cols / scale)))
        arr = src.read(
            1,
            out_shape=(out_h, out_w),
            resampling=Resampling.bilinear,
        ).astype(np.float32)
        if src.nodata is not None and math.isfinite(float(src.nodata)):
            arr[arr == float(src.nodata)] = np.nan
        arr[~np.isfinite(arr)] = np.nan
        tr = src.transform
        dx = abs(float(tr.a)) * (cols / out_w)
        dy = abs(float(tr.e)) * (rows / out_h)
        x0 = float(tr.c) + 0.5 * dx
        y0 = float(tr.f) - 0.5 * dy
        crs_str = src.crs.to_string() if src.crs else ""
    return arr, x0, y0, max(dx, 1e-6), max(dy, 1e-6), crs_str


def decimate_grid(
    arr: np.ndarray,
    transform: Any,
    max_dim: int = 512,
) -> tuple[np.ndarray, float, float, float, float]:
    """Subsample a 2D raster grid so max(rows, cols) <= max_dim.

    Returns ``(grid, x0, y0, dx, dy)`` where ``(x0, y0)`` is the center of cell
    ``(0, 0)`` in CRS coordinates, ``dx > 0`` (east), and ``dy > 0`` (north step,
    note rows go north->south so ``y(r) = y0 - r * dy``).
    """
    rows, cols = arr.shape
    step = max(1, math.ceil(max(rows, cols) / max(16, int(max_dim))))
    sub = arr[::step, ::step].astype(np.float32, copy=False)
    dx_raw = abs(float(transform.a)) * step
    dy_raw = abs(float(transform.e)) * step
    # Cell center of (0, 0)
    x0 = float(transform.c) + 0.5 * float(transform.a)
    y0 = float(transform.f) + 0.5 * float(transform.e)
    return sub, x0, y0, max(dx_raw, 1e-6), max(dy_raw, 1e-6)


def compute_grid_normals(z: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Compute smooth per-cell surface normals (east, north, up) for a 2D Z grid."""
    z_clean = np.where(np.isfinite(z), z, 0.0).astype(np.float32)
    # Row index increases southward -> dZ/dNorth = -dZ/dRow
    dz_dr, dz_dc = np.gradient(z_clean, dy, dx)
    nx = -dz_dc
    ny = dz_dr  # -(-dz_dr) because north = -row
    nz = np.ones_like(z_clean, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.where(norm > 1e-8, norm, 1.0)
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1).astype(np.float32)


def triangulate_grid(
    z_grid: np.ndarray,
    x_origin_local: float,
    y_origin_local: float,
    dx: float,
    dy: float,
    z_offset: float = 0.0,
    colors_grid: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build indexed triangle mesh arrays for valid cells of a 2D elevation grid.

    Returns ``(positions, normals, colors, indices)`` with vertex compaction so
    only vertices belonging to valid triangles are emitted.
    """
    rows, cols = z_grid.shape
    if valid_mask is None:
        valid = np.isfinite(z_grid)
    else:
        valid = valid_mask & np.isfinite(z_grid)

    if rows < 2 or cols < 2 or not valid.any():
        empty3 = np.zeros((0, 3), dtype=np.float32)
        return empty3, empty3, empty3, np.zeros((0,), dtype=np.uint32)

    # Quad validity: all 4 corners must be valid
    q_valid = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    qr, qc = np.nonzero(q_valid)
    if qr.size == 0:
        empty3 = np.zeros((0, 3), dtype=np.float32)
        return empty3, empty3, empty3, np.zeros((0,), dtype=np.uint32)

    # Full-grid vertex indices
    v00 = qr * cols + qc
    v01 = v00 + 1
    v10 = (qr + 1) * cols + qc
    v11 = v10 + 1

    tris = np.empty((qr.size * 2, 3), dtype=np.uint32)
    # Counter-clockwise when viewed from +Z (east=X, north=Y, up=Z)
    tris[0::2, 0] = v00
    tris[0::2, 1] = v10
    tris[0::2, 2] = v01
    tris[1::2, 0] = v01
    tris[1::2, 1] = v10
    tris[1::2, 2] = v11

    used_verts, inverse = np.unique(tris.ravel(), return_inverse=True)
    compact_indices = inverse.astype(np.uint32)

    rr = (used_verts // cols).astype(np.float32)
    cc = (used_verts % cols).astype(np.float32)
    px = x_origin_local + cc * dx
    py = y_origin_local - rr * dy
    pz = (z_grid.ravel()[used_verts] - z_offset).astype(np.float32)
    positions = np.stack([px, py, pz], axis=-1).astype(np.float32)

    normals_full = compute_grid_normals(z_grid, dx, dy).reshape(-1, 3)
    normals = normals_full[used_verts].astype(np.float32)

    if colors_grid is not None:
        colors = colors_grid.reshape(-1, 3)[used_verts].astype(np.float32)
    else:
        z_fin = z_grid[valid]
        z_lo = float(np.nanmin(z_fin))
        z_hi = float(np.nanmax(z_fin))
        colors = _hypsometric_rgb(z_grid, z_lo, z_hi).reshape(-1, 3)[used_verts].astype(np.float32)

    return positions, normals, colors, compact_indices


def _hex_to_rgb01(color: str) -> tuple[float, float, float]:
    """Parse ``#RRGGBB`` into normalized ``(r, g, b)`` floats in ``[0, 1]``."""
    raw = str(color or "").strip().lstrip("#")
    if len(raw) == 6:
        try:
            return (
                int(raw[0:2], 16) / 255.0,
                int(raw[2:4], 16) / 255.0,
                int(raw[4:6], 16) / 255.0,
            )
        except ValueError:
            pass
    return (0.5, 0.5, 0.5)


def sample_overlay_colors(
    overlay_path: str | Path,
    target_rows: int,
    target_cols: int,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    target_crs: str,
) -> np.ndarray | None:
    """Sample an optional overlay raster onto the mesh grid, honoring its ``.qml``.

    NoData pixels in the overlay are returned as ``NaN`` so callers can
    composite them over the underlying terrain shading (e.g. rasterized
    contours with a transparent NoData background).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    from lynceus.processing.qml_style import (
        read_multiband_stretch,
        read_palette_entries,
        read_ramp_stops,
    )

    path = Path(overlay_path)
    if not path.is_file():
        return None
    qml_path = path.with_suffix(".qml")
    has_qml = qml_path.is_file()

    dst_transform = from_origin(x0 - 0.5 * dx, y0 + 0.5 * dy, dx, dy)
    with rasterio.open(str(path)) as src:
        src_crs = src.crs.to_string() if src.crs else target_crs
        src_count = int(src.count)
        src_dtype = str(src.dtypes[0]).lower() if src.dtypes else ""
        scales = tuple(src.scales or ())
        offsets = tuple(src.offsets or ())
        nodata = src.nodata

        mb_stretch = read_multiband_stretch(str(qml_path)) if (has_qml and src_count >= 3) else None
        palette = read_palette_entries(str(qml_path)) if (has_qml and src_count < 3) else None
        ramp = None if (palette is not None or src_count >= 3) else (
            read_ramp_stops(str(qml_path)) if has_qml else None
        )

        if src_count >= 3:
            if mb_stretch is not None:
                rgb_bands = mb_stretch[0]
            else:
                rgb_bands = (1, 2, 3)
                try:
                    from lynceus.processing.imagery import band_map_for_raster

                    bmap = band_map_for_raster(path)
                    if all(k in bmap for k in ("red", "green", "blue")):
                        rgb_bands = (bmap["red"], bmap["green"], bmap["blue"])
                except Exception:
                    pass
            band_indices = [
                b if 1 <= b <= src_count else i + 1
                for i, b in enumerate(rgb_bands)
            ]
        else:
            band_indices = [1]

        sample_h = max(1, min(int(src.height), 256))
        sample_w = max(1, min(int(src.width), 256))
        sample_arr = src.read(
            band_indices[0],
            out_shape=(sample_h, sample_w),
            resampling=Resampling.nearest,
        ).astype(np.float32)
        s_valid = np.isfinite(sample_arr)
        has_nodata = nodata is not None and math.isfinite(float(nodata))
        if has_nodata:
            s_valid &= sample_arr != np.float32(nodata)
        valid_frac = float(s_valid.mean()) if s_valid.size else 0.0

        # Sparse overlays (e.g. rasterized contour lines) and paletted/discrete
        # layers must use nearest resampling so NaN neighbors do not erase thin
        # lines or blend discrete class IDs.
        resamp = (
            Resampling.nearest
            if (palette is not None or valid_frac < 0.12)
            else Resampling.bilinear
        )
        vrt_kwargs: dict[str, Any] = {
            "crs": target_crs or src_crs or "EPSG:4326",
            "transform": dst_transform,
            "width": target_cols,
            "height": target_rows,
            "resampling": resamp,
            "src_nodata": nodata if has_nodata else None,
            "nodata": np.nan,
            "dtype": "float32",
        }
        if src.crs is None:
            vrt_kwargs["src_crs"] = target_crs or "EPSG:4326"
        with WarpedVRT(src, **vrt_kwargs) as vrt:
            dst = vrt.read(band_indices).astype(np.float32, copy=False)

        for out_i, band_idx in enumerate(band_indices):
            sc = float(scales[band_idx - 1]) if 1 <= band_idx <= len(scales) else 1.0
            off = float(offsets[band_idx - 1]) if 1 <= band_idx <= len(offsets) else 0.0
            if not np.isfinite(sc) or sc == 0.0:
                sc = 1.0
            if not np.isfinite(off):
                off = 0.0
            if sc != 1.0 or off != 0.0:
                fin_b = np.isfinite(dst[out_i])
                if fin_b.any():
                    dst[out_i, fin_b] = dst[out_i, fin_b] * sc + off

    if src_count >= 3:
        rgb = np.stack([dst[0], dst[1], dst[2]], axis=-1)
        fin = np.all(np.isfinite(rgb), axis=-1)
        if not fin.any():
            return None
        if mb_stretch is not None:
            limits = mb_stretch[1]
            for ch, b_idx in enumerate(band_indices):
                lo, hi = limits.get(b_idx, (0.0, 1.0))
                span = max(float(hi) - float(lo), 1e-6)
                rgb[:, :, ch] = np.clip((rgb[:, :, ch] - float(lo)) / span, 0.0, 1.0)
        else:
            # Standard 8-bit RGB orthophotos keep exact /255 mapping; satellite
            # reflectance (float 0..0.3 or scaled/unscaled 12-16 bit uint16)
            # needs a robust 2%-98% per-channel stretch or it renders near-black.
            has_scale = any(
                (1 <= b <= len(scales) and scales[b - 1] not in (0.0, 1.0))
                for b in band_indices
            )
            if src_dtype == "uint8" and not has_scale:
                rgb = np.clip(rgb / 255.0, 0.0, 1.0)
            else:
                for ch in range(3):
                    vals = rgb[:, :, ch][fin]
                    lo = float(np.nanpercentile(vals, 2))
                    hi = float(np.nanpercentile(vals, 98))
                    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                        lo = float(np.nanmin(vals))
                        hi = float(np.nanmax(vals))
                    span = max(hi - lo, 1e-6)
                    rgb[:, :, ch] = np.clip((rgb[:, :, ch] - lo) / span, 0.0, 1.0)
        rgb[~fin] = np.nan
        return rgb.astype(np.float32)

    band = dst[0]
    fin = np.isfinite(band)
    if not fin.any():
        return None

    rgb = np.full((target_rows, target_cols, 3), np.nan, dtype=np.float32)
    if palette is not None:
        rounded = np.rint(band[fin]).astype(np.int64)
        out_px = np.zeros((rounded.size, 3), dtype=np.float32)
        matched = np.zeros(rounded.size, dtype=bool)
        for val, hex_col, _lbl in palette:
            m = rounded == int(val)
            if m.any():
                out_px[m] = _hex_to_rgb01(hex_col)
                matched |= m
        if not matched.all():
            # Any valid pixel outside declared palette entries falls back to nearest color
            p_vals = np.array([int(e[0]) for e in palette], dtype=np.int64)
            p_cols = np.array([_hex_to_rgb01(e[1]) for e in palette], dtype=np.float32)
            idx = np.argmin(np.abs(rounded[~matched, None] - p_vals[None, :]), axis=1)
            out_px[~matched] = p_cols[idx]
        rgb[fin] = out_px
        return rgb

    if ramp is not None:
        _min_v, _max_v, stops_list = ramp
        stop_vals = np.array([float(s[0]) for s in stops_list], dtype=np.float32)
        stop_cols = np.array([_hex_to_rgb01(s[1]) for s in stops_list], dtype=np.float32)
        vals = band[fin]
        out_px = np.empty((vals.size, 3), dtype=np.float32)
        for ch in range(3):
            out_px[:, ch] = np.interp(vals, stop_vals, stop_cols[:, ch])
        rgb[fin] = out_px
        return rgb

    lo, hi = float(np.nanpercentile(band[fin], 2)), float(np.nanpercentile(band[fin], 98))
    span = max(hi - lo, 1e-6)
    norm = np.clip((band[fin] - lo) / span, 0.0, 1.0)
    stops = np.array([0.0, 0.33, 0.66, 1.0], dtype=np.float32)
    pal = np.array(
        [
            [0.18, 0.22, 0.45],
            [0.16, 0.56, 0.55],
            [0.45, 0.78, 0.34],
            [0.95, 0.88, 0.22],
        ],
        dtype=np.float32,
    )
    out_px = np.empty((norm.size, 3), dtype=np.float32)
    for ch in range(3):
        out_px[:, ch] = np.interp(norm, stops, pal[:, ch])
    rgb[fin] = out_px
    return rgb


def _base_surface_colors(
    z_grid: np.ndarray,
    dx: float,
    dy: float,
    color_mode: str,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    """Compute base terrain vertex colors for elevation or hillshade mode."""
    if color_mode == "hillshade":
        normals = compute_grid_normals(z_grid, dx, dy)
        light = np.array([-0.45, 0.45, 0.77], dtype=np.float32)
        light /= np.linalg.norm(light)
        shade = np.clip(np.einsum("ijk,k->ij", normals, light), 0.18, 1.0)
        return np.stack([shade * 0.85, shade * 0.83, shade * 0.78], axis=-1).astype(np.float32)
    return _hypsometric_rgb(z_grid, z_min, z_max).astype(np.float32)


def _overlay_texture_shape(
    overlay_path: str | Path,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    target_crs: str,
    min_rows: int,
    min_cols: int,
    max_dim: int = 4096,
) -> tuple[int, int]:
    """Choose a crisp overlay texture resolution matching the raster's native detail."""
    import rasterio
    from rasterio.warp import transform_bounds

    path = Path(overlay_path)
    try:
        with rasterio.open(str(path)) as src:
            w, h = int(src.width), int(src.height)
            if w <= 0 or h <= 0:
                return min_rows, min_cols
            src_crs = src.crs.to_string() if src.crs else target_crs
            if src_crs and target_crs and src_crs != target_crs:
                b_minx, b_miny, b_maxx, b_maxy = transform_bounds(
                    src_crs, target_crs, *src.bounds, densify_pts=8
                )
            else:
                b_minx, b_miny, b_maxx, b_maxy = src.bounds
            ov_dx = max(abs(float(b_maxx - b_minx)) / w, 1e-6)
            ov_dy = max(abs(float(b_maxy - b_miny)) / h, 1e-6)
            est_cols = int(round(max(maxx - minx, 1e-6) / ov_dx))
            est_rows = int(round(max(maxy - miny, 1e-6) / ov_dy))
            tex_cols = max(min_cols, min(max_dim, est_cols))
            tex_rows = max(min_rows, min(max_dim, est_rows))
            return tex_rows, tex_cols
    except Exception:
        return min_rows, min_cols


def _upsample_dem_for_overlay(
    z_grid: np.ndarray,
    valid: np.ndarray,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    target_rows: int,
    target_cols: int,
    ov_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Smoothly bicubic-upsample a coarse DEM to align with a sharper overlay."""
    from scipy.ndimage import binary_dilation, distance_transform_edt, zoom

    rows, cols = z_grid.shape
    z_fin = z_grid[valid]
    z_min_raw = float(np.nanmin(z_fin))
    z_max_raw = float(np.nanmax(z_fin))
    span = max(z_max_raw - z_min_raw, 1e-3)

    if not valid.all():
        dist_coarse, indices = distance_transform_edt(~valid, return_indices=True)
        z_filled = z_grid[tuple(indices)].astype(np.float32)
    else:
        dist_coarse = None
        z_filled = z_grid.astype(np.float32)

    order = 3 if (rows >= 4 and cols >= 4) else 1
    z_up = zoom(
        z_filled,
        (target_rows / rows, target_cols / cols),
        order=order,
        mode="nearest",
    ).astype(np.float32)
    if z_up.shape != (target_rows, target_cols):
        z_up = z_up[:target_rows, :target_cols]
    np.clip(z_up, z_min_raw - 0.05 * span, z_max_raw + 0.05 * span, out=z_up)

    if dist_coarse is None:
        valid_up = np.ones((target_rows, target_cols), dtype=bool)
    else:
        dist_up = zoom(
            dist_coarse.astype(np.float32),
            (target_rows / rows, target_cols / cols),
            order=1,
            mode="nearest",
        )
        if dist_up.shape != (target_rows, target_cols):
            dist_up = dist_up[:target_rows, :target_cols]
        valid_up = dist_up <= 0.5
        if ov_valid is not None and ov_valid.any():
            ov_resamp = zoom(
                ov_valid.astype(np.float32),
                (target_rows / ov_valid.shape[0], target_cols / ov_valid.shape[1]),
                order=1,
                mode="nearest",
            )
            if ov_resamp.shape != (target_rows, target_cols):
                ov_resamp = ov_resamp[:target_rows, :target_cols]
            ov_mask_up = binary_dilation(ov_resamp > 0.05)
            valid_up |= (dist_up <= 2.0) & ov_mask_up

    z_up[~valid_up] = np.nan
    dx_up = (maxx - minx) / max(target_cols, 1)
    dy_up = (maxy - miny) / max(target_rows, 1)
    x0_up = minx + 0.5 * dx_up
    y0_up = maxy - 0.5 * dy_up
    return z_up, valid_up, x0_up, y0_up, dx_up, dy_up


def build_terrain_mesh_scene(
    dem_path: str | Path,
    *,
    overlay_path: str | Path | None = None,
    max_grid_dim: int = 512,
    color_mode: str = "elevation",
    smooth_passes: int = 0,
    overlay_max_dim: int = 4096,
) -> Mesh3DScene:
    """Build a georeferenced 3D terrain mesh scene from a raster."""
    z_grid, x0, y0, dx, dy, crs_str = read_raster_decimated(dem_path, max_dim=max_grid_dim)
    valid = np.isfinite(z_grid)
    if not valid.any():
        raise ValueError("Input elevation raster contains no valid pixels.")

    rows, cols = z_grid.shape
    minx = x0 - 0.5 * dx
    maxx = x0 + (cols - 0.5) * dx
    maxy = y0 + 0.5 * dy
    miny = y0 - (rows - 0.5) * dy

    overlay_rgb: np.ndarray | None = None
    tex_rows = 0
    tex_cols = 0
    if overlay_path:
        tex_rows, tex_cols = _overlay_texture_shape(
            overlay_path,
            minx,
            miny,
            maxx,
            maxy,
            crs_str,
            rows,
            cols,
            max_dim=max(int(overlay_max_dim), max(int(max_grid_dim), max(rows, cols))),
        )
        dx_tex = (maxx - minx) / max(tex_cols, 1)
        dy_tex = (maxy - miny) / max(tex_rows, 1)
        x0_tex = minx + 0.5 * dx_tex
        y0_tex = maxy - 0.5 * dy_tex
        overlay_rgb = sample_overlay_colors(
            overlay_path, tex_rows, tex_cols, x0_tex, y0_tex, dx_tex, dy_tex, crs_str
        )
        target_max = min(int(max_grid_dim), max(tex_rows, tex_cols))
        if max(rows, cols) < int(max_grid_dim) and target_max > max(rows, cols):
            up_factor = target_max / max(rows, cols)
            if up_factor > 1.25:
                up_rows = max(rows, int(round(rows * up_factor)))
                up_cols = max(cols, int(round(cols * up_factor)))
                ov_valid = (
                    np.all(np.isfinite(overlay_rgb), axis=-1)
                    if overlay_rgb is not None
                    else None
                )
                z_grid, valid, x0, y0, dx, dy = _upsample_dem_for_overlay(
                    z_grid,
                    valid,
                    minx,
                    miny,
                    maxx,
                    maxy,
                    up_rows,
                    up_cols,
                    ov_valid=ov_valid,
                )
                rows, cols = z_grid.shape

    if smooth_passes > 0:
        from scipy.ndimage import uniform_filter

        for _ in range(min(int(smooth_passes), 5)):
            z_fill = np.where(valid, z_grid, np.nanmean(z_grid[valid]))
            sm = uniform_filter(z_fill, size=3, mode="nearest")
            z_grid = np.where(valid, sm, np.nan).astype(np.float32)

    z_min = float(np.nanmin(z_grid[valid]))
    z_max = float(np.nanmax(z_grid[valid]))

    # Local origin = center of the grid in CRS coordinates, z0 = z_min
    cx = x0 + 0.5 * (cols - 1) * dx
    cy = y0 - 0.5 * (rows - 1) * dy
    z0 = z_min
    x_local_origin = x0 - cx
    y_local_origin = y0 - cy

    colors_grid = (
        _base_surface_colors(z_grid, dx, dy, color_mode, z_min, z_max)
        if color_mode == "hillshade"
        else None
    )

    positions, normals, colors, indices = triangulate_grid(
        z_grid,
        x_local_origin,
        y_local_origin,
        dx,
        dy,
        z_offset=z0,
        colors_grid=colors_grid,
        valid_mask=valid,
    )

    terrain_uv: np.ndarray | None = None
    overlay_rgba: np.ndarray | None = None
    if overlay_rgb is not None and positions.shape[0] > 0:
        ov_valid = np.all(np.isfinite(overlay_rgb), axis=-1)
        overlay_rgba = np.zeros((tex_rows, tex_cols, 4), dtype=np.uint8)
        overlay_rgba[ov_valid, :3] = np.clip(
            overlay_rgb[ov_valid] * 255.0 + 0.5, 0.0, 255.0
        ).astype(np.uint8)
        overlay_rgba[ov_valid, 3] = 255
        u = ((positions[:, 0] - x_local_origin) + 0.5 * dx) / max(cols * dx, 1e-6)
        v = ((y_local_origin - positions[:, 1]) + 0.5 * dy) / max(rows * dy, 1e-6)
        terrain_uv = np.column_stack([u, v]).astype(np.float32)

    return Mesh3DScene(
        terrain_positions=positions,
        terrain_normals=normals,
        terrain_colors=colors,
        terrain_indices=indices,
        origin_xyz=(cx, cy, z0),
        crs=crs_str or "",
        bounds=(minx, miny, maxx, maxy),
        cell_size=(dx, dy),
        grid_shape=(rows, cols),
        z_min=z_min,
        z_max=z_max,
        terrain_grid_z=(z_grid - z0).astype(np.float32),
        terrain_uv=terrain_uv,
        overlay_rgba=overlay_rgba,
    )


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def write_glb(scene: Mesh3DScene, out_path: str | Path) -> Path:
    """Serialize a ``Mesh3DScene`` to a georeferenced glTF 2.0 binary (``.glb``)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _add_array(arr: np.ndarray, acc_type: str, comp_type: int, target: int | None = None, min_max: bool = False) -> int:
        arr_c = np.ascontiguousarray(arr)
        _pad4(bin_buf)
        offset = len(bin_buf)
        raw_bytes = arr_c.tobytes()
        bin_buf.extend(raw_bytes)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw_bytes),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)

        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr_c.shape[0]),
            "type": acc_type,
        }
        if min_max and arr_c.size > 0:
            if acc_type == "SCALAR":
                acc["min"] = [float(np.min(arr_c))]
                acc["max"] = [float(np.max(arr_c))]
            else:
                acc["min"] = [float(x) for x in np.min(arr_c, axis=0)]
                acc["max"] = [float(x) for x in np.max(arr_c, axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # Terrain mesh
    t_pos = _add_array(scene.terrain_positions.astype(np.float32), "VEC3", _COMP_FLOAT, target=34962, min_max=True)
    t_nrm = _add_array(scene.terrain_normals.astype(np.float32), "VEC3", _COMP_FLOAT, target=34962)
    t_col = _add_array(scene.terrain_colors.astype(np.float32), "VEC3", _COMP_FLOAT, target=34962)
    t_idx = _add_array(scene.terrain_indices.astype(np.uint32), "SCALAR", _COMP_UINT, target=34963)

    t_attrs_dict: dict[str, int] = {
        "POSITION": t_pos,
        "NORMAL": t_nrm,
        "COLOR_0": t_col,
    }
    images_list: list[dict[str, Any]] = []
    samplers_list: list[dict[str, Any]] = []
    textures_list: list[dict[str, Any]] = []
    materials_list: list[dict[str, Any]] = []

    if (
        scene.terrain_uv is not None
        and scene.overlay_rgba is not None
        and scene.terrain_uv.shape[0] == scene.terrain_positions.shape[0]
    ):
        import io
        from PIL import Image

        t_uv = _add_array(scene.terrain_uv.astype(np.float32), "VEC2", _COMP_FLOAT, target=34962)
        t_attrs_dict["TEXCOORD_0"] = t_uv

        png_buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(scene.overlay_rgba, dtype=np.uint8), mode="RGBA").save(
            png_buf, format="PNG", optimize=False, compress_level=3
        )
        png_bytes = png_buf.getvalue()
        _pad4(bin_buf)
        png_off = len(bin_buf)
        bin_buf.extend(png_bytes)
        png_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": png_off, "byteLength": len(png_bytes)})
        images_list.append({"bufferView": png_bv, "mimeType": "image/png"})
        samplers_list.append({"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071})
        textures_list.append({"sampler": 0, "source": 0})
        materials_list.append({
            "name": "terrain_overlay",
            "alphaMode": "MASK",
            "alphaCutoff": 0.1,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
            },
        })

    t_prim_dict: dict[str, Any] = {
        "attributes": t_attrs_dict,
        "indices": t_idx,
        "mode": 4,
    }
    if materials_list:
        t_prim_dict["material"] = 0

    meshes: list[dict[str, Any]] = [
        {
            "name": "terrain",
            "primitives": [t_prim_dict],
        }
    ]
    nodes: list[dict[str, Any]] = [{"name": "terrain", "mesh": 0}]

    water_extras: dict[str, Any] = {}
    if scene.has_water and scene.water_positions is not None and scene.water_positions.shape[0] > 0:
        w_pos = _add_array(scene.water_positions.astype(np.float32), "VEC3", _COMP_FLOAT, target=34962, min_max=True)
        w_nrm = _add_array(scene.water_normals.astype(np.float32), "VEC3", _COMP_FLOAT, target=34962)
        w_flow = _add_array(scene.water_flow_uv.astype(np.float32), "VEC2", _COMP_FLOAT, target=34962)
        w_dep = _add_array(scene.water_depth_uv.astype(np.float32), "VEC2", _COMP_FLOAT, target=34962)
        w_idx = _add_array(scene.water_indices.astype(np.uint32), "SCALAR", _COMP_UINT, target=34963)
        meshes.append(
            {
                "name": "water",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": w_pos,
                            "NORMAL": w_nrm,
                            "TEXCOORD_0": w_flow,
                            "TEXCOORD_1": w_dep,
                        },
                        "indices": w_idx,
                        "mode": 4,
                    }
                ],
            }
        )
        nodes.append({"name": "water", "mesh": 1})

    # Optional interactive grid buffers stored as non-VBO bufferViews for real-time water slider
    grid_accessors: dict[str, int] = {}
    if scene.terrain_grid_z is not None:
        grid_accessors["terrain_grid_z"] = _add_array(
            scene.terrain_grid_z.ravel().astype(np.float32), "SCALAR", _COMP_FLOAT
        )
    if scene.has_water and scene.water_grid_wse is not None:
        grid_accessors["water_grid_wse"] = _add_array(
            scene.water_grid_wse.ravel().astype(np.float32), "SCALAR", _COMP_FLOAT
        )
    if scene.has_water and scene.flow_grid_vx is not None and scene.flow_grid_vy is not None:
        grid_accessors["flow_grid_vx"] = _add_array(
            scene.flow_grid_vx.ravel().astype(np.float32), "SCALAR", _COMP_FLOAT
        )
        grid_accessors["flow_grid_vy"] = _add_array(
            scene.flow_grid_vy.ravel().astype(np.float32), "SCALAR", _COMP_FLOAT
        )

    _pad4(bin_buf)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "LynceusScan 3D Terrain & Hydrology Engine"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
        "extras": {
            "crs": scene.crs,
            "origin_xyz": list(scene.origin_xyz),
            "bounds": list(scene.bounds),
            "cell_size": list(scene.cell_size),
            "grid_shape": list(scene.grid_shape),
            "z_min": scene.z_min,
            "z_max": scene.z_max,
            "has_water": bool(scene.has_water),
            "water_stats": scene.water_stats or {},
            "grid_accessors": grid_accessors,
            **water_extras,
        },
    }

    if images_list:
        gltf["images"] = images_list
        gltf["samplers"] = samplers_list
        gltf["textures"] = textures_list
        gltf["materials"] = materials_list

    json_bytes = bytearray(json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    while len(json_bytes) % 4:
        json_bytes.extend(b" ")

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total_len)
    chunk0_hdr = struct.pack("<II", len(json_bytes), _CHUNK_JSON)
    chunk1_hdr = struct.pack("<II", len(bin_buf), _CHUNK_BIN)

    out.write_bytes(header + chunk0_hdr + bytes(json_bytes) + chunk1_hdr + bytes(bin_buf))
    return out


def read_glb(path: str | Path) -> Mesh3DScene:
    """Read a georeferenced ``.glb`` file written by :func:`write_glb`."""
    raw = Path(path).read_bytes()
    if len(raw) < 20:
        raise ValueError("Invalid GLB file (too small).")
    magic, version, _total = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ValueError("Unsupported GLB header.")

    pos = 12
    json_chunk = b""
    bin_chunk = b""
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, pos)
        pos += 8
        payload = raw[pos : pos + clen]
        pos += clen
        if ctype == _CHUNK_JSON:
            json_chunk = payload
        elif ctype == _CHUNK_BIN:
            bin_chunk = payload

    gltf = json.loads(json_chunk.decode("utf-8"))
    accessors = gltf["accessors"]
    bvs = gltf["bufferViews"]
    extras = gltf.get("extras") or {}

    def _read_acc(acc_idx: int) -> np.ndarray:
        acc = accessors[acc_idx]
        bv = bvs[acc["bufferView"]]
        offset = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        comp = acc["componentType"]
        dtype = np.float32 if comp == _COMP_FLOAT else np.uint32
        arr = np.frombuffer(bin_chunk[offset : offset + length], dtype=dtype).copy()
        atype = acc["type"]
        if atype == "VEC3":
            return arr.reshape(-1, 3)
        if atype == "VEC2":
            return arr.reshape(-1, 2)
        return arr

    t_prim = gltf["meshes"][0]["primitives"][0]
    t_attrs = t_prim["attributes"]
    t_pos = _read_acc(t_attrs["POSITION"])
    t_nrm = _read_acc(t_attrs["NORMAL"])
    t_col = _read_acc(t_attrs["COLOR_0"]) if "COLOR_0" in t_attrs else np.full_like(t_pos, 0.7)
    t_uv = _read_acc(t_attrs["TEXCOORD_0"]) if "TEXCOORD_0" in t_attrs else None
    t_idx = _read_acc(t_prim["indices"])

    overlay_rgba: np.ndarray | None = None
    if gltf.get("images"):
        import io
        from PIL import Image

        img_bv = bvs[gltf["images"][0]["bufferView"]]
        img_off = int(img_bv.get("byteOffset", 0))
        img_len = int(img_bv["byteLength"])
        pil_img = Image.open(io.BytesIO(bin_chunk[img_off : img_off + img_len])).convert("RGBA")
        overlay_rgba = np.asarray(pil_img, dtype=np.uint8)

    has_water = len(gltf.get("meshes", [])) > 1
    w_pos = w_nrm = w_flow = w_dep = w_idx = None
    if has_water:
        w_prim = gltf["meshes"][1]["primitives"][0]
        w_attrs = w_prim["attributes"]
        w_pos = _read_acc(w_attrs["POSITION"])
        w_nrm = _read_acc(w_attrs["NORMAL"])
        w_flow = _read_acc(w_attrs["TEXCOORD_0"])
        w_dep = _read_acc(w_attrs["TEXCOORD_1"])
        w_idx = _read_acc(w_prim["indices"])

    grid_shape = tuple(int(v) for v in extras.get("grid_shape", [0, 0]))
    ga = extras.get("grid_accessors") or {}
    t_grid_z = (
        _read_acc(ga["terrain_grid_z"]).reshape(grid_shape)
        if "terrain_grid_z" in ga and grid_shape[0] > 0
        else None
    )
    w_grid_wse = (
        _read_acc(ga["water_grid_wse"]).reshape(grid_shape)
        if "water_grid_wse" in ga and grid_shape[0] > 0
        else None
    )
    f_grid_vx = (
        _read_acc(ga["flow_grid_vx"]).reshape(grid_shape)
        if "flow_grid_vx" in ga and grid_shape[0] > 0
        else None
    )
    f_grid_vy = (
        _read_acc(ga["flow_grid_vy"]).reshape(grid_shape)
        if "flow_grid_vy" in ga and grid_shape[0] > 0
        else None
    )

    origin = tuple(float(v) for v in extras.get("origin_xyz", [0.0, 0.0, 0.0]))
    bounds = tuple(float(v) for v in extras.get("bounds", [0.0, 0.0, 0.0, 0.0]))
    cell = tuple(float(v) for v in extras.get("cell_size", [1.0, 1.0]))
    return Mesh3DScene(
        terrain_positions=t_pos,
        terrain_normals=t_nrm,
        terrain_colors=t_col,
        terrain_indices=t_idx,
        origin_xyz=(origin[0], origin[1], origin[2]),
        crs=str(extras.get("crs") or ""),
        bounds=(bounds[0], bounds[1], bounds[2], bounds[3]),
        cell_size=(cell[0], cell[1]),
        grid_shape=(grid_shape[0], grid_shape[1]),
        z_min=float(extras.get("z_min", 0.0)),
        z_max=float(extras.get("z_max", 0.0)),
        has_water=has_water,
        terrain_grid_z=t_grid_z,
        water_grid_wse=w_grid_wse,
        flow_grid_vx=f_grid_vx,
        flow_grid_vy=f_grid_vy,
        water_positions=w_pos,
        water_normals=w_nrm,
        water_flow_uv=w_flow,
        water_depth_uv=w_dep,
        water_indices=w_idx,
        water_stats=extras.get("water_stats") or None,
        terrain_uv=t_uv,
        overlay_rgba=overlay_rgba,
    )


def write_ply(scene: Mesh3DScene, out_path: str | Path) -> Path:
    """Export terrain mesh as a binary-little-endian PLY with vertex colors."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_verts = scene.terrain_positions.shape[0]
    n_faces = scene.terrain_indices.size // 3
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment CRS: {scene.crs or 'local'}\n"
        f"comment Origin XYZ: {scene.origin_xyz[0]:.6f} {scene.origin_xyz[1]:.6f} {scene.origin_xyz[2]:.6f}\n"
        f"element vertex {n_verts}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {n_faces}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ]
    )
    verts = np.empty(n_verts, dtype=v_dtype)
    verts["x"] = scene.terrain_positions[:, 0]
    verts["y"] = scene.terrain_positions[:, 1]
    verts["z"] = scene.terrain_positions[:, 2]
    verts["nx"] = scene.terrain_normals[:, 0]
    verts["ny"] = scene.terrain_normals[:, 1]
    verts["nz"] = scene.terrain_normals[:, 2]
    rgb_u8 = np.clip(scene.terrain_colors * 255.0, 0, 255).astype(np.uint8)
    verts["r"] = rgb_u8[:, 0]
    verts["g"] = rgb_u8[:, 1]
    verts["b"] = rgb_u8[:, 2]

    f_dtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    faces = np.empty(n_faces, dtype=f_dtype)
    tris = scene.terrain_indices.reshape(-1, 3).astype(np.int32)
    faces["n"] = 3
    faces["i0"] = tris[:, 0]
    faces["i1"] = tris[:, 1]
    faces["i2"] = tris[:, 2]

    with out.open("wb") as fh:
        fh.write(header)
        fh.write(verts.tobytes())
        fh.write(faces.tobytes())
    return out


def write_obj(scene: Mesh3DScene, out_path: str | Path) -> Path:
    """Export terrain mesh as Wavefront OBJ (georeferenced origin comment)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# LynceusScan 3D Terrain Mesh",
        f"# CRS: {scene.crs or 'local'}",
        f"# Origin XYZ: {scene.origin_xyz[0]:.6f} {scene.origin_xyz[1]:.6f} {scene.origin_xyz[2]:.6f}",
    ]
    pos = scene.terrain_positions
    col = scene.terrain_colors
    for i in range(pos.shape[0]):
        lines.append(
            f"v {pos[i,0]:.4f} {pos[i,1]:.4f} {pos[i,2]:.4f} {col[i,0]:.3f} {col[i,1]:.3f} {col[i,2]:.3f}"
        )
    tris = scene.terrain_indices.reshape(-1, 3) + 1
    for i in range(tris.shape[0]):
        lines.append(f"f {tris[i,0]} {tris[i,1]} {tris[i,2]}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Hydrological Flood & Flow Simulation Solver
# ---------------------------------------------------------------------------

def _d8_steepest_receiver(filled: np.ndarray, valid: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """Return D8 steepest-descent neighbor index ``(nr, nc)`` (-1 if sink/outlet) and unit (vx, vy)."""
    rows, cols = filled.shape
    best_slope = np.zeros((rows, cols), dtype=np.float32)
    best_dir = np.full((rows, cols), -1, dtype=np.int8)
    for k in range(8):
        dr, dc = _D8_DR[k], _D8_DC[k]
        step_m = math.hypot(dc * dx, dr * dy)
        r0 = max(0, -dr)
        r1 = rows - max(0, dr)
        c0 = max(0, -dc)
        c1 = cols - max(0, dc)
        nr0, nr1 = r0 + dr, r1 + dr
        nc0, nc1 = c0 + dc, c1 + dc
        v_pair = valid[r0:r1, c0:c1] & valid[nr0:nr1, nc0:nc1]
        drop = (filled[r0:r1, c0:c1] - filled[nr0:nr1, nc0:nc1]) / step_m
        better = v_pair & (drop > best_slope[r0:r1, c0:c1])
        best_slope[r0:r1, c0:c1][better] = drop[better]
        best_dir[r0:r1, c0:c1][better] = k
    return best_dir, best_slope


def simulate_flood_from_vectors(
    dtm: np.ndarray,
    valid: np.ndarray,
    source_mask: np.ndarray | None,
    dx: float,
    dy: float,
    *,
    mode: str = "rainfall",
    water_depth_m: float = 1.5,
    volume_m3: float = 50000.0,
    rainfall_mm: float = 80.0,
    infiltration_mm: float = 10.0,
    runoff_coeff: float = 0.70,
    manning_n: float = 0.035,
    head_loss_per_m: float = 0.0015,
    cascade_downslope: bool = True,
    min_depth_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """2D Local-Inertial Shallow-Water Hydrodynamic Solver (Bates et al., 2010).

    Solves mass and momentum conservation on the DEM grid with Manning friction,
    adaptive CFL time stepping, bed-step weir flow over ridges/levees, and free
    outflow at open DEM boundaries.

    Modes:
    - ``rainfall``: Storm rainfall (mm - infiltration) * runoff_coeff falling across
      the terrain (or source polygons), flowing down slopes and ponding in hollows.
    - ``overflow``: Channel/vector hydrograph maintaining stage along ``source_mask``
      and propagating 2D flood waves through valleys and floodplains.
    - ``volume``: Ground-up / basin volume fill (m³) injected at ``source_mask``
      (or lowest terrain cell) and spreading hydrostatically.

    Returns ``(depth_m, wse_m, flow_vx, flow_vy, stats)``.
    """
    from scipy.ndimage import binary_erosion, uniform_filter

    del head_loss_per_m, cascade_downslope  # superseded by physical Manning + 2D inertia

    rows, cols = dtm.shape
    cell_area = dx * dy

    def _empty_result():
        empty = np.full((rows, cols), np.nan, dtype=np.float32)
        zeros = np.zeros((rows, cols), dtype=np.float32)
        return np.where(valid, 0.0, np.nan).astype(np.float32), empty, zeros, zeros, {
            "flooded_area_m2": 0.0,
            "total_volume_m3": 0.0,
            "max_depth_m": 0.0,
            "mean_depth_m": 0.0,
            "max_velocity_ms": 0.0,
        }

    if rows < 2 or cols < 2 or not valid.any():
        return _empty_result()

    src_cells = (valid & source_mask) if source_mask is not None else np.zeros((rows, cols), dtype=bool)
    if mode == "overflow" and not src_cells.any():
        return _empty_result()

    g = np.float32(9.81)
    n_safe = max(0.008, float(manning_n))
    n2 = np.float32(n_safe * n_safe)
    z = np.where(valid, dtm, np.float32(1e9)).astype(np.float32)
    h = np.zeros((rows, cols), dtype=np.float32)
    qx = np.zeros((rows, cols - 1), dtype=np.float32)
    qy = np.zeros((rows - 1, cols), dtype=np.float32)

    fx_valid = valid[:, :-1] & valid[:, 1:]
    fy_valid = valid[:-1, :] & valid[1:, :]
    z_max_x = np.maximum(z[:, :-1], z[:, 1:])
    z_max_y = np.maximum(z[:-1, :], z[1:, :])
    interior = binary_erosion(valid, structure=np.ones((3, 3), dtype=bool), border_value=0)
    outlet_mask = valid & (~interior)
    min_cell_d = min(dx, dy)
    dt_max = max(0.25, min_cell_d / 2.0)

    def _step(dt_s: float, drain_edges: bool = True) -> None:
        nonlocal h, qx, qy
        dt = np.float32(dt_s)
        wse = z + h

        # X-faces momentum (eastward positive)
        h_fx = np.maximum(wse[:, :-1], wse[:, 1:]) - z_max_x
        act_x = fx_valid & (h_fx > 1e-4)
        h_fx_s = np.maximum(h_fx, np.float32(1e-4))
        sx = (wse[:, :-1] - wse[:, 1:]) / np.float32(dx)
        denom_x = np.float32(1.0) + g * dt * n2 * np.abs(qx) / np.power(h_fx_s, np.float32(7.0 / 3.0))
        qx_cand = (qx + g * h_fx * dt * sx) / denom_x
        qmax_x = h_fx_s * np.sqrt(g * h_fx_s)
        qx = np.where(act_x, np.clip(qx_cand, -qmax_x, qmax_x), np.float32(0.0))

        # Y-faces momentum (southward positive)
        h_fy = np.maximum(wse[:-1, :], wse[1:, :]) - z_max_y
        act_y = fy_valid & (h_fy > 1e-4)
        h_fy_s = np.maximum(h_fy, np.float32(1e-4))
        sy = (wse[:-1, :] - wse[1:, :]) / np.float32(dy)
        denom_y = np.float32(1.0) + g * dt * n2 * np.abs(qy) / np.power(h_fy_s, np.float32(7.0 / 3.0))
        qy_cand = (qy + g * h_fy * dt * sy) / denom_y
        qmax_y = h_fy_s * np.sqrt(g * h_fy_s)
        qy = np.where(act_y, np.clip(qy_cand, -qmax_y, qmax_y), np.float32(0.0))

        # Exact mass-conserving flux limiter: no cell can export more water than it holds
        rx = dt / np.float32(dx)
        ry = dt / np.float32(dy)
        outflow = np.zeros_like(h)
        outflow[:, :-1] += np.maximum(np.float32(0.0), qx) * rx
        outflow[:, 1:] += np.maximum(np.float32(0.0), -qx) * rx
        outflow[:-1, :] += np.maximum(np.float32(0.0), qy) * ry
        outflow[1:, :] += np.maximum(np.float32(0.0), -qy) * ry
        scale = np.where(
            outflow > h, h / np.maximum(outflow, np.float32(1e-12)), np.float32(1.0)
        )
        qx = np.where(qx >= 0, qx * scale[:, :-1], qx * scale[:, 1:])
        qy = np.where(qy >= 0, qy * scale[:-1, :], qy * scale[1:, :])

        # Continuity (mass conservation)
        dh = np.zeros_like(h)
        dh[:, :-1] -= qx * rx
        dh[:, 1:] += qx * rx
        dh[:-1, :] -= qy * ry
        dh[1:, :] += qy * ry
        h = np.where(valid, np.maximum(np.float32(0.0), h + dh), np.float32(0.0))

        if drain_edges:
            h[outlet_mask] *= np.float32(0.55)

    def _cfl_dt() -> float:
        h_mx = max(0.05, float(np.max(h)))
        return min(dt_max * 1.5, 0.60 * min_cell_d / math.sqrt(9.81 * h_mx))

    if mode == "rainfall":
        rain_mask = src_cells if src_cells.any() else valid
        eff_rain_m = max(0.0, float(rainfall_mm) - max(0.0, float(infiltration_mm))) / 1000.0
        eff_rain_m *= max(0.01, min(1.0, float(runoff_coeff)))
        if eff_rain_m <= 1e-5:
            return _empty_result()

        n_rain = 160
        n_drain = max(360, int(max(rows, cols) * 1.8))
        dh_rain = np.float32(eff_rain_m / n_rain)
        for _ in range(n_rain):
            h[rain_mask] += dh_rain
            _step(_cfl_dt(), drain_edges=True)
        for _ in range(n_drain):
            _step(_cfl_dt(), drain_edges=True)

    elif mode == "volume":
        target_vol = max(0.0, float(volume_m3))
        if target_vol <= 1e-3:
            return _empty_result()
        if src_cells.any():
            vol_mask = src_cells
        else:
            vr, vc = np.nonzero(valid)
            min_i = int(np.argmin(dtm[vr, vc]))
            vol_mask = np.zeros((rows, cols), dtype=bool)
            vol_mask[int(vr[min_i]), int(vc[min_i])] = True
        n_inj_cells = max(1, int(np.count_nonzero(vol_mask)))
        n_inj = 120
        n_settle = 240
        dh_inj = np.float32((target_vol / (n_inj_cells * cell_area)) / n_inj)
        # Keep closed basin fill conserving volume unless overflowing edges naturally
        for _ in range(n_inj):
            h[vol_mask] += dh_inj
            _step(_cfl_dt(), drain_edges=True)
        for _ in range(n_settle):
            _step(_cfl_dt(), drain_edges=True)

    else:
        # overflow: maintain river/vector hydrograph stage and propagate 2D flood wave
        depth0 = max(0.05, float(water_depth_m))
        for _ in range(240):
            h[src_cells] = np.maximum(h[src_cells], np.float32(depth0))
            _step(_cfl_dt(), drain_edges=True)
        for _ in range(80):
            _step(_cfl_dt(), drain_edges=True)

    depth_floor = min(0.02, max(0.005, float(min_depth_m))) if mode == "rainfall" else 0.01
    wet = valid & (h >= depth_floor)
    depth = np.where(valid, np.where(wet, h, np.float32(0.0)), np.nan).astype(np.float32)
    wse_out = np.where(wet, z + h, np.nan).astype(np.float32)

    # Cell-centered physical velocity (vx east, vy north) from face discharges qx, qy
    qc_x = np.zeros((rows, cols), dtype=np.float32)
    qc_x[:, :-1] += 0.5 * qx
    qc_x[:, 1:] += 0.5 * qx
    qc_y = np.zeros((rows, cols), dtype=np.float32)
    qc_y[:-1, :] += 0.5 * qy
    qc_y[1:, :] += 0.5 * qy

    h_vel = np.maximum(h, np.float32(0.02))
    raw_vx = np.where(wet, qc_x / h_vel, np.float32(0.0))
    raw_vy = np.where(wet, -qc_y / h_vel, np.float32(0.0))  # north = -row

    # Lightly smooth velocity field for clean visual streamlines
    vx_s = uniform_filter(raw_vx, size=3, mode="nearest")
    vy_s = uniform_filter(raw_vy, size=3, mode="nearest")
    flow_vx = np.where(wet, np.clip(vx_s, -8.0, 8.0), np.float32(0.0)).astype(np.float32)
    flow_vy = np.where(wet, np.clip(vy_s, -8.0, 8.0), np.float32(0.0)).astype(np.float32)
    speed = np.hypot(flow_vx, flow_vy)

    wet_count = int(np.count_nonzero(wet))
    if wet_count > 0:
        d_vals = depth[wet]
        s_vals = speed[wet]
        stats = {
            "flooded_area_m2": float(wet_count * cell_area),
            "total_volume_m3": float(np.sum(d_vals) * cell_area),
            "max_depth_m": float(np.max(d_vals)),
            "mean_depth_m": float(np.mean(d_vals)),
            "max_velocity_ms": float(np.max(s_vals)),
        }
    else:
        stats = {
            "flooded_area_m2": 0.0,
            "total_volume_m3": 0.0,
            "max_depth_m": 0.0,
            "mean_depth_m": 0.0,
            "max_velocity_ms": 0.0,
        }

    return depth, wse_out, flow_vx, flow_vy, stats


def build_water_mesh_arrays(
    z_grid_local: np.ndarray,
    wse_grid_local: np.ndarray,
    flow_vx: np.ndarray,
    flow_vy: np.ndarray,
    x_local_origin: float,
    y_local_origin: float,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build triangulated water surface mesh for wet cells + 1-cell dry shore tuck."""
    rows, cols = z_grid_local.shape
    wet = np.isfinite(wse_grid_local) & np.isfinite(z_grid_local) & (wse_grid_local > z_grid_local)
    if rows < 2 or cols < 2 or not wet.any():
        e3 = np.zeros((0, 3), dtype=np.float32)
        e2 = np.zeros((0, 2), dtype=np.float32)
        return e3, e3, e2, e2, np.zeros((0,), dtype=np.uint32)

    # Expand wet mask by 1 cell around shores and tuck dry corners 0.05 m below terrain
    from scipy.ndimage import binary_dilation, binary_erosion

    valid_z = np.isfinite(z_grid_local)
    near_wet = binary_dilation(wet, structure=np.ones((3, 3), dtype=bool)) & valid_z
    # Interior valid cells: outer DEM boundary tucks down to terrain so side views
    # never show an open floating gap at the dataset edge.
    interior = binary_erosion(valid_z, structure=np.ones((3, 3), dtype=bool), border_value=0)
    wse_surf = np.where(wet & interior, wse_grid_local, z_grid_local - 0.05).astype(np.float32)
    depth_grid = np.where(wet, np.maximum(0.0, wse_grid_local - z_grid_local), 0.0).astype(np.float32)
    speed_grid = np.hypot(flow_vx, flow_vy).astype(np.float32)

    q_valid = (
        (wet[:-1, :-1] | wet[:-1, 1:] | wet[1:, :-1] | wet[1:, 1:])
        & near_wet[:-1, :-1] & near_wet[:-1, 1:] & near_wet[1:, :-1] & near_wet[1:, 1:]
    )
    qr, qc = np.nonzero(q_valid)
    if qr.size == 0:
        e3 = np.zeros((0, 3), dtype=np.float32)
        e2 = np.zeros((0, 2), dtype=np.float32)
        return e3, e3, e2, e2, np.zeros((0,), dtype=np.uint32)

    v00 = qr * cols + qc
    v01 = v00 + 1
    v10 = (qr + 1) * cols + qc
    v11 = v10 + 1

    tris = np.empty((qr.size * 2, 3), dtype=np.uint32)
    tris[0::2, 0] = v00
    tris[0::2, 1] = v10
    tris[0::2, 2] = v01
    tris[1::2, 0] = v01
    tris[1::2, 1] = v10
    tris[1::2, 2] = v11

    used_verts, inverse = np.unique(tris.ravel(), return_inverse=True)
    compact_indices = inverse.astype(np.uint32)

    rr = (used_verts // cols).astype(np.float32)
    cc = (used_verts % cols).astype(np.float32)
    px = x_local_origin + cc * dx
    py = y_local_origin - rr * dy
    pz = wse_surf.ravel()[used_verts].astype(np.float32)
    positions = np.stack([px, py, pz], axis=-1).astype(np.float32)

    normals = compute_grid_normals(wse_surf, dx, dy).reshape(-1, 3)[used_verts].astype(np.float32)
    flow_uv = np.stack(
        [flow_vx.ravel()[used_verts], flow_vy.ravel()[used_verts]], axis=-1
    ).astype(np.float32)
    depth_uv = np.stack(
        [depth_grid.ravel()[used_verts], speed_grid.ravel()[used_verts]], axis=-1
    ).astype(np.float32)

    return positions, normals, flow_uv, depth_uv, compact_indices
