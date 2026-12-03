# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""NODATA-aware morphological filters, Horn DEM derivatives, and pit-free canopy compositing without Qt."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

NODATA = -9999.0


def fill_holes(
    array: np.ndarray,
    resolution: float,
    max_dist_m: float,
    nodata: float = NODATA,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Fill small gaps by copying the nearest valid cell.

    Uses scipy distance_transform_edt to find, for every NODATA cell, the
    closest valid cell and its value. Cells farther than *max_dist_m* from
    any valid data remain NODATA (avoids extrapolation artifacts at edges).

    ``valid`` overrides the ``array != nodata`` test when the sentinel is
    not comparable (NaN) or the caller already holds the mask.
    """
    if valid is None:
        valid = array != nodata
    valid = np.asarray(valid, dtype=bool)
    if valid.all() or not valid.any():
        return array
    h, w = valid.shape
    row_any = np.flatnonzero(valid.any(axis=1))
    col_any = np.flatnonzero(valid.any(axis=0))
    if resolution > 0 and math.isfinite(float(max_dist_m)) and max_dist_m >= 0:
        pad = int(math.ceil(max_dist_m / resolution))
        r0 = max(0, int(row_any[0]) - pad)
        r1 = min(h, int(row_any[-1]) + pad + 1)
        c0 = max(0, int(col_any[0]) - pad)
        c1 = min(w, int(col_any[-1]) + pad + 1)
    else:
        r0, r1, c0, c1 = 0, h, 0, w

    sub_val = valid[r0:r1, c0:c1]
    if sub_val.all():
        return array
    sub_arr = array[r0:r1, c0:c1]
    dist_pixels, indices = distance_transform_edt(
        ~sub_val, return_distances=True, return_indices=True
    )
    dist_pixels *= resolution
    to_fill = (~sub_val) & (dist_pixels <= max_dist_m)
    if not to_fill.any():
        return array
    out = array.copy()
    out[r0:r1, c0:c1][to_fill] = sub_arr[indices[0][to_fill], indices[1][to_fill]]
    return out


def smooth_nodata(
    arr: np.ndarray,
    sigma: float,
    nodata: float = NODATA,
) -> np.ndarray:
    """Gaussian smoothing that ignores NODATA cells.

    Instead of smoothing the raw array (which contaminates valid cells
    near NODATA boundaries with -9999.0), this computes a weighted average
    using only valid contributions.
    """
    valid = arr != nodata
    if not valid.any():
        return arr
    if sigma <= 0:
        return arr.copy()
    if valid.all():
        work = arr if arr.dtype in (np.float32, np.float64) else arr.astype(np.float32)
        return gaussian_filter(work, sigma=sigma).astype(arr.dtype, copy=False)

    h, w = valid.shape
    pad = int(4.0 * float(sigma)) + 1
    row_any = np.flatnonzero(valid.any(axis=1))
    col_any = np.flatnonzero(valid.any(axis=0))
    r0 = max(0, int(row_any[0]) - pad)
    r1 = min(h, int(row_any[-1]) + pad + 1)
    c0 = max(0, int(col_any[0]) - pad)
    c1 = min(w, int(col_any[-1]) + pad + 1)

    sub_arr = arr[r0:r1, c0:c1]
    sub_val = valid[r0:r1, c0:c1]
    work_dtype = np.float64 if arr.dtype == np.float64 else np.float32
    mask = sub_val.astype(np.float32)
    data = np.where(sub_val, sub_arr, work_dtype(0.0)).astype(work_dtype, copy=False)
    smoothed_data = gaussian_filter(data, sigma=sigma)
    smoothed_weights = gaussian_filter(mask, sigma=sigma)
    result = arr.copy()
    upd = sub_val & (smoothed_weights > 0)
    result[r0:r1, c0:c1][upd] = (
        smoothed_data[upd] / smoothed_weights[upd]
    ).astype(arr.dtype)
    return result


def median_nodata(
    arr: np.ndarray,
    size: int = 3,
    nodata: float = NODATA,
) -> np.ndarray:
    """Median filter where only valid cells vote inside each window.

    Each valid cell is replaced by the median of the valid values in its
    neighborhood; NODATA cells are never used as votes, so output edges stay
    clean (no -9999.0 bleeding into valid data like a plain scipy filter).
    NODATA cells remain NODATA.

    Banded NaN-median (reflect-padded like ``scipy.ndimage`` defaults):
    vectorized like ``generic_filter`` output, without the per-window Python
    callback, and with bounded memory on large mosaics.
    """
    import warnings

    from numpy.lib.stride_tricks import sliding_window_view

    valid = arr != nodata
    if valid.sum() == 0:
        return arr
    if size <= 1:
        return arr.copy()
    pad = size // 2
    data = np.where(valid, arr, np.nan).astype(np.float32)
    padded = np.pad(data, pad, mode="reflect")
    result = arr.copy()
    # Row bands with halo: peak ~= band * width * size^2 floats.
    band = max(1, min(arr.shape[0], 512))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, arr.shape[0], band):
            stop = min(arr.shape[0], start + band)
            view = sliding_window_view(
                padded[start : stop + 2 * pad, :], (size, size)
            )
            med = np.nanmedian(view.reshape(stop - start, -1, size * size), axis=2)
            chunk_valid = valid[start:stop]
            chunk_out = result[start:stop]
            chunk_out[chunk_valid] = med[chunk_valid].astype(arr.dtype)
    return result


# ---------------------------------------------------------------------------
# Terrain derivatives (Horn 1981 & morphometric indices).
# ---------------------------------------------------------------------------

def _window_3x3(arr: np.ndarray, nodata: float):
    """Extract aligned 3x3 neighbor views (in float64) and full-window validity mask.

    Only cells whose entire 3x3 neighborhood is finite and distinct from
    ``nodata`` are marked valid; border cells remain False so callers leave
    them as ``nodata``.
    """
    valid = (arr != nodata) & np.isfinite(arr)
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:
        row_ok = valid[:-2, :] & valid[1:-1, :] & valid[2:, :]
        inner_ok = row_ok[:, :-2] & row_ok[:, 1:-1] & row_ok[:, 2:]
    else:
        inner_ok = np.zeros(
            (max(0, arr.shape[0] - 2), max(0, arr.shape[1] - 2)),
            dtype=bool,
        )
    filled = np.where(valid, arr, 0.0).astype(np.float64, copy=False)
    c = filled[1:-1, 1:-1]
    n = filled[:-2, 1:-1]
    s = filled[2:, 1:-1]
    e = filled[1:-1, 2:]
    w = filled[1:-1, :-2]
    ne = filled[:-2, 2:]
    nw = filled[:-2, :-2]
    se = filled[2:, 2:]
    sw = filled[2:, :-2]
    return (c, n, s, e, w, ne, nw, se, sw), inner_ok


def _horn_gradients(arr: np.ndarray, cell_x: float, cell_y: float,
                    nodata: float):
    """Horn 3x3 weighted east/north gradients with a validity mask.

    Only cells whose full 3x3 window is valid are computed; anything
    else (including the 1-cell rim) is left to the caller as NODATA.
    """
    (_c, n, s, e, w, ne, nw, se, sw), ok = _window_3x3(arr, nodata)
    dzdx = np.empty_like(e)
    buf = np.empty_like(e)
    np.subtract(ne, nw, out=dzdx)
    np.subtract(e, w, out=buf)
    buf *= 2.0
    dzdx += buf
    np.subtract(se, sw, out=buf)
    dzdx += buf
    dzdx /= 8.0 * cell_x

    dzdy = np.empty_like(n)
    np.subtract(nw, sw, out=dzdy)
    np.subtract(n, s, out=buf)
    buf *= 2.0
    dzdy += buf
    np.subtract(ne, se, out=buf)
    dzdy += buf
    dzdy /= 8.0 * cell_y
    return dzdx, dzdy, ok


def slope_from_dem(arr: np.ndarray, cell_x: float, cell_y: float | None = None,
                   nodata: float = NODATA, z_factor: float = 1.0) -> np.ndarray:
    """Return slope in degrees using Horn (1981) 3x3 operators.

    Reference: Horn, "Hill shading and the reflectance map", Proc. IEEE
    69(1):14-47, 1981 (DOI 10.1109/PROC.1981.11918).

    Math implemented: ``slope = arctan(hypot(dzdx, dzdy))`` with Horn's
    weighted differences (opposite neighbor 1x, orthogonal 2x) over the
    cell size; ``z_factor`` exaggerates elevations first (ESRI-style).
    Output degrees in [0, 90]. Cells whose 3x3 window touches NODATA
    (including the 1-cell rim) read NODATA by design. Units: input meters,
    output degrees.
    """
    if cell_y is None:
        cell_y = cell_x
    out = np.full(arr.shape, nodata, dtype=np.float64)
    dzdx, dzdy, ok = _horn_gradients(arr, cell_x, cell_y, nodata)
    with np.errstate(invalid="ignore"):
        out[1:-1, 1:-1][ok] = np.degrees(
            np.arctan(np.hypot(dzdx[ok], dzdy[ok]) * z_factor))
    return out


def aspect_from_dem(arr: np.ndarray, cell_x: float, cell_y: float | None = None,
                    nodata: float = NODATA, z_factor: float = 1.0) -> np.ndarray:
    """Return aspect in degrees clockwise from north (Horn 1981).

    Same reference and operators as :func:`slope_from_dem`. Aspect is the
    direction of steepest DESCENT: ``atan2(-dzdx, -dzdy)`` folded to
    [0, 360), so a slope descending eastward reads 90 (East) and one
    descending northward reads 0 (North). Flat cells (zero gradient)
    read -1
    (ArcGIS-style "no aspect", declared): 0 always means north, never
    flat. Same NODATA window rule as slope. Units: input meters, output
    degrees.
    """
    if cell_y is None:
        cell_y = cell_x
    out = np.full(arr.shape, nodata, dtype=np.float64)
    dzdx, dzdy, ok = _horn_gradients(arr, cell_x, cell_y, nodata)
    with np.errstate(invalid="ignore"):
        raw = np.degrees(np.arctan2(-dzdx[ok] * z_factor,
                                     -dzdy[ok] * z_factor)) % 360.0
        flat = np.hypot(dzdx[ok], dzdy[ok]) == 0.0
        raw[flat] = -1.0
        out[1:-1, 1:-1][ok] = raw
    return out


def hillshade_from_dem(arr: np.ndarray, cell_x: float, cell_y: float | None = None,
                        nodata: float = NODATA, azimuth_deg: float = 315.0,
                        altitude_deg: float = 45.0,
                        z_factor: float = 1.0) -> np.ndarray:
    """Return hillshade 0-255 for a sun position (Horn 1981 + ESRI model).

    Same reference and operators as :func:`slope_from_dem`; shading
    follows the standard ``255 * (cos(zen)*cos(slope) + sin(zen)*
    sin(slope)*cos(az - aspect))`` with azimuth clockwise from north and
    ``zen = 90 - altitude``. Flat cells shade uniformly (the aspect term
    vanishes with slope) regardless of the -1 aspect convention. Same
    NODATA window rule as slope. Defaults 315/45 are the cartographic
    standard (northwest light). Units: input meters, output 0-255.
    """
    if cell_y is None:
        cell_y = cell_x
    out = np.full(arr.shape, nodata, dtype=np.float64)
    dzdx, dzdy, ok = _horn_gradients(arr, cell_x, cell_y, nodata)
    with np.errstate(invalid="ignore"):
        dx_ok = dzdx[ok]
        dy_ok = dzdy[ok]
        g = np.hypot(dx_ok, dy_ok) * z_factor
        inv_s = 1.0 / np.hypot(1.0, g)
        cos_s = inv_s
        sin_s = g * inv_s
        dx_z = dx_ok * z_factor
        dy_z = dy_ok * z_factor
        grad_z = np.hypot(dx_z, dy_z)
        safe_g = np.where(grad_z > 0.0, grad_z, 1.0)
        sin_a = np.where(grad_z > 0.0, -dx_z / safe_g, 0.0)
        cos_a = np.where(grad_z > 0.0, -dy_z / safe_g, 1.0)
        zen = np.radians(90.0 - altitude_deg)
        az = np.radians(azimuth_deg)
        cos_diff = np.cos(az) * cos_a + np.sin(az) * sin_a
        out[1:-1, 1:-1][ok] = 255.0 * (
            np.cos(zen) * cos_s + np.sin(zen) * sin_s * cos_diff
        )
    return out


def multidirectional_hillshade_from_dem(
    arr: np.ndarray,
    cell_x: float,
    cell_y: float | None = None,
    nodata: float = NODATA,
    altitude_deg: float = 30.0,
    z_factor: float = 1.0,
) -> np.ndarray:
    """Return multidirectional hillshade 0-255 using Mark (1992) / GDAL weighting.

    Combines four sun azimuths (225, 270, 315, 360 degrees) weighted by
    ``sin^2(aspect - az_i)`` so slopes orthogonal to a single light beam
    retain crisp relief without deep shadow occlusion. Sum of weights equals
    2.0 everywhere. Same 3x3 NODATA window and 1-cell rim convention.
    """
    if cell_y is None:
        cell_y = cell_x
    out = np.full(arr.shape, nodata, dtype=np.float64)
    dzdx, dzdy, ok = _horn_gradients(arr, cell_x, cell_y, nodata)
    with np.errstate(invalid="ignore"):
        dx_ok = dzdx[ok]
        dy_ok = dzdy[ok]
        g = np.hypot(dx_ok, dy_ok) * z_factor
        inv_s = 1.0 / np.hypot(1.0, g)
        cos_s = inv_s
        sin_s = g * inv_s
        dx_z = dx_ok * z_factor
        dy_z = dy_ok * z_factor
        grad_z = np.hypot(dx_z, dy_z)
        safe_g = np.where(grad_z > 0.0, grad_z, 1.0)
        sin_a = np.where(grad_z > 0.0, -dx_z / safe_g, 0.0)
        cos_a = np.where(grad_z > 0.0, -dy_z / safe_g, 1.0)
        zen = np.radians(90.0 - altitude_deg)
        cos_part = np.cos(zen) * cos_s
        sin_part = np.sin(zen) * sin_s
        weighted = np.zeros_like(g)
        for az_deg in (225.0, 270.0, 315.0, 360.0):
            az = np.radians(az_deg)
            caz, saz = np.cos(az), np.sin(az)
            cos_diff = caz * cos_a + saz * sin_a
            sin_diff = sin_a * caz - cos_a * saz
            shade = np.clip(
                255.0 * (cos_part + sin_part * cos_diff),
                0.0,
                255.0,
            )
            weighted += (sin_diff * sin_diff) * shade
        out[1:-1, 1:-1][ok] = np.clip(0.5 * weighted, 0.0, 255.0)
    return out


def tri_from_dem(
    arr: np.ndarray,
    cell_x: float,
    cell_y: float | None = None,
    nodata: float = NODATA,
    z_factor: float = 1.0,
) -> np.ndarray:
    """Return Riley et al. (1999) Terrain Ruggedness Index over a 3x3 window.

    ``TRI = sqrt(sum_{k=1..8} ((z_k - z_c) * z_factor)^2)``. Same 3x3 NODATA
    window and 1-cell rim convention. Units match input elevation units.
    """
    _ = cell_x, cell_y
    (c, *rest), ok = _window_3x3(arr, nodata)
    out = np.full(arr.shape, nodata, dtype=np.float64)
    sq_sum = np.zeros_like(c)
    buf = np.empty_like(c)
    for nb in rest:
        np.subtract(nb, c, out=buf)
        np.multiply(buf, buf, out=buf)
        np.add(sq_sum, buf, out=sq_sum)
    out[1:-1, 1:-1][ok] = np.sqrt(sq_sum[ok]) * abs(float(z_factor))
    return out


def tpi_from_dem(
    arr: np.ndarray,
    cell_x: float,
    cell_y: float | None = None,
    nodata: float = NODATA,
    z_factor: float = 1.0,
) -> np.ndarray:
    """Return Weiss (2001) Topographic Position Index (center minus neighbor mean).

    Positive values mark ridges/peaks; negative values mark valleys/pits; zero
    marks flat ground or constant planar slopes. Same 3x3 NODATA window.
    """
    _ = cell_x, cell_y
    (c, *rest), ok = _window_3x3(arr, nodata)
    out = np.full(arr.shape, nodata, dtype=np.float64)
    nb_sum = rest[0].copy()
    for nb in rest[1:]:
        np.add(nb_sum, nb, out=nb_sum)
    nb_sum *= 0.125
    out[1:-1, 1:-1][ok] = (c[ok] - nb_sum[ok]) * float(z_factor)
    return out


def roughness_from_dem(
    arr: np.ndarray,
    cell_x: float,
    cell_y: float | None = None,
    nodata: float = NODATA,
    z_factor: float = 1.0,
) -> np.ndarray:
    """Return 3x3 local elevation range (max - min) per Wilson et al. (2007)."""
    _ = cell_x, cell_y
    neighbors, ok = _window_3x3(arr, nodata)
    out = np.full(arr.shape, nodata, dtype=np.float64)
    hi = neighbors[0].copy()
    lo = neighbors[0].copy()
    for nb in neighbors[1:]:
        np.maximum(hi, nb, out=hi)
        np.minimum(lo, nb, out=lo)
    np.subtract(hi, lo, out=hi)
    out[1:-1, 1:-1][ok] = hi[ok] * abs(float(z_factor))
    return out


def curvature_from_dem(
    arr: np.ndarray,
    cell_x: float,
    cell_y: float | None = None,
    nodata: float = NODATA,
    curvature_type: str = "total",
    z_factor: float = 1.0,
) -> np.ndarray:
    """Return Zevenbergen & Thorne (1987) 3x3 surface curvature (1/m).

    Supports ``"total"`` (or ``"mean"``), ``"profile"`` (slope-line), and
    ``"plan"`` (contour) curvature. Convex surfaces read positive, concave
    surfaces read negative, and flat cells read 0 for profile/plan.
    """
    kind = str(curvature_type or "total").strip().lower()
    if kind == "mean":
        kind = "total"
    if kind not in {"total", "profile", "plan"}:
        raise ValueError(
            f"Unknown curvature_type {curvature_type!r}; "
            "expected 'total', 'profile', or 'plan'"
        )
    if cell_y is None:
        cell_y = cell_x
    (c, n, s, e, w, ne, nw, se, sw), ok = _window_3x3(arr, nodata)
    zf = float(z_factor)
    d = ((w + e) * zf - 2.0 * c * zf) / (2.0 * cell_x * cell_x)
    ee = ((n + s) * zf - 2.0 * c * zf) / (2.0 * cell_y * cell_y)
    f = ((ne - nw - se + sw) * zf) / (4.0 * cell_x * cell_y)
    g = ((e - w) * zf) / (2.0 * cell_x)
    h = ((n - s) * zf) / (2.0 * cell_y)
    p = g * g + h * h

    if kind == "total":
        vals = -2.0 * (d + ee)
    elif kind == "profile":
        denom = np.where(p > 0.0, p, 1.0)
        vals = np.where(
            p > 0.0, -2.0 * (d * g * g + ee * h * h + f * g * h) / denom, 0.0
        )
    else:
        denom = np.where(p > 0.0, p, 1.0)
        vals = np.where(
            p > 0.0, -2.0 * (d * h * h + ee * g * g - f * g * h) / denom, 0.0
        )

    out = np.full(arr.shape, nodata, dtype=np.float64)
    out[1:-1, 1:-1][ok] = vals[ok]
    return out


# ---------------------------------------------------------------------------
# Pit-free canopy compositing (Khosravipour et al. 2014, mosaic-level).
# ---------------------------------------------------------------------------

def pit_free_canopy(dsm: np.ndarray, nodata: float,
                    factors: tuple[int, ...] = (1, 2, 4)) -> np.ndarray:
    """Fill canopy pits with a multi-resolution maximum composite.

    Reference: Khosravipour, Skidmore, Isenburg, Larrañaga, "Generating
    Pit-free Canopy Height Models from Airborne Lidar",
    Photogramm. Eng. Remote Sens. 80(9):863-872, 2014
    (DOI 10.14358/PERS.80.9.863).

    Math implemented: the DSM is block-max downsampled at each factor,
    nearest-upsampled back, and composited per-pixel with a NODATA-aware
    maximum. A pit cell (low between high neighbors) takes the coarser
    maximum and fills. Units: input meters, output meters.

    Mappings vs the paper (declared): the paper assigns LiDAR points to
    multi-resolution rasters; here the already-gridded DSM mosaic is
    composited, so sub-cell pit geometry is lost and crown edges bias
    slightly upward (coarse maxima bleed outward). Use for tree
    segmentation, not for precise height measurement. All-NODATA stacks
    stay NODATA. Deterministic (no randomness, no ties to break).
    """
    grid = np.asarray(dsm, dtype=np.float64)
    rows, cols = grid.shape
    composite = np.full((rows, cols), -np.inf)
    any_valid = np.zeros((rows, cols), dtype=bool)
    for factor in dict.fromkeys(max(1, int(f)) for f in factors):
        if factor <= 1:
            coarse = grid
        else:
            import warnings

            pad_r = (-rows) % factor
            pad_c = (-cols) % factor
            padded = np.pad(grid, ((0, pad_r), (0, pad_c)), mode="edge")
            blocked = padded.reshape((rows + pad_r) // factor, factor,
                                     (cols + pad_c) // factor, factor)
            # All-NODATA blocks are legitimate (voids): nanmax warns
            # with a plain RuntimeWarning that errstate cannot catch.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                coarse_small = np.nanmax(
                    np.where(blocked == nodata, np.nan, blocked), axis=(1, 3))
            coarse = np.repeat(np.repeat(coarse_small, factor, axis=0),
                               factor, axis=1)[:rows, :cols]
        valid = np.isfinite(coarse) & (coarse != nodata)
        composite = np.where(valid & (coarse > composite), coarse, composite)
        any_valid |= valid
    return np.where(any_valid, composite, nodata)
