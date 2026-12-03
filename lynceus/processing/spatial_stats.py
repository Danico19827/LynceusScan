# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Domain-agnostic spatial, datum, and histogram statistical primitives.

Provides reusable out-of-core building blocks for any spatial domain
(topography, hydrology, mining, urban, agriculture, forestry):
- CRS projection validation (`require_projected_crs`)
- Multi-resolution grid nesting validation (`grid_alignment`)
- 2D Inverse-Distance Weighted (IDW) interpolation (`interpolate_idw_2d`)
- Authoritative raster-or-point datum resolution (`resolve_ground_datum`)
- Vectorized 1D histogram binning, percentiles, Bowley skewness, and
  Shannon entropy (`hist_bins`, `bin_values`, `percentile_from_hist`,
  `quantile_skewness`, `shannon_entropy`, `strata_entropy`)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_IDW_RADIUS_M = 50.0
DEFAULT_IDW_NEIGHBORS = 8
DEFAULT_IDW_SAMPLE_MAX = 200_000


def hist_bins(max_value: float) -> int:
    """Number of unit bins covering ``[0, ceil(max_value)]`` plus overflow."""
    limit = max(1, int(np.ceil(float(max_value))))
    return limit + 1


def bin_values(values, max_value: float) -> np.ndarray:
    """Unit bin index per value, clipping (never discarding) both ends."""
    bins = np.floor(np.asarray(values, dtype=np.float64)).astype(np.int64)
    np.maximum(bins, 0, out=bins)
    last = hist_bins(max_value) - 1
    np.minimum(bins, last, out=bins)
    return bins


def shannon_entropy(hists) -> np.ndarray:
    """Shannon entropy over histogram bins (0 for a single occupied bin)."""
    h = np.asarray(hists, dtype=np.float64)
    totals = h.sum(axis=1)
    out = np.full(len(h), np.nan, dtype=np.float64)
    positive = totals > 0
    if not positive.any():
        return out
    rows = h[positive]
    occupied = (rows > 0).sum(axis=1)
    props = np.divide(
        rows,
        totals[positive, None],
        out=np.zeros_like(rows),
        where=totals[positive, None] > 0,
    )
    safe = np.where(props > 0, props, 1.0)
    ent = -np.sum(np.where(props > 0, safe * np.log(safe), 0.0), axis=1)
    out[positive] = np.where(occupied <= 1, 0.0, ent)
    return out


def strata_entropy(hists, breaks: tuple[int, int] = (2, 10)) -> np.ndarray:
    """Shannon entropy over 3 vertical strata ``[0, b0), [b0, b1), [b1, inf)``."""
    h = np.asarray(hists, dtype=np.float64)
    totals = h.sum(axis=1)
    out = np.full(len(h), np.nan, dtype=np.float64)
    positive = totals > 0
    if not positive.any():
        return out
    b0, b1 = breaks
    rows = h[positive]
    s3 = np.stack(
        [
            rows[:, 0:b0].sum(axis=1),
            rows[:, b0:b1].sum(axis=1),
            rows[:, b1:].sum(axis=1),
        ],
        axis=1,
    )
    s3 = s3 / totals[positive, None]
    safe = np.where(s3 > 0, s3, 1.0)
    out[positive] = -np.sum(np.where(s3 > 0, safe * np.log(safe), 0.0), axis=1)
    return out


def percentile_from_hist(hists, percentiles) -> dict[int, np.ndarray]:
    """Histogram percentiles with linear interpolation inside each bin."""
    h = np.asarray(hists, dtype=np.float64)
    totals = h.sum(axis=1)
    out: dict[int, np.ndarray] = {}
    if len(h) == 0:
        for p in percentiles:
            out[int(p)] = np.zeros(0, dtype=np.float64)
        return out
    cum = np.cumsum(h, axis=1)
    for p in percentiles:
        target = p / 100.0 * totals
        idx = np.argmax(cum >= target[:, None], axis=1)
        idx = np.clip(idx, 0, h.shape[1] - 1)
        prev = np.where(
            idx > 0, cum[np.arange(len(cum)), np.maximum(idx - 1, 0)], 0.0
        )
        width = h[np.arange(len(cum)), idx]
        frac = np.where(
            width > 0, (target - prev) / np.maximum(width, 1e-300), 0.5
        )
        value = idx + np.clip(frac, 0.0, 1.0)
        value = np.where(totals > 0, value, np.nan)
        out[int(p)] = value
    return out


def quantile_skewness(hists) -> np.ndarray:
    """Bowley quantile skewness ``(p90 - 2*p50 + p10) / (p90 - p10)``."""
    p = percentile_from_hist(hists, (10, 50, 90))
    span = p[90] - p[10]
    with np.errstate(invalid="ignore", divide="ignore"):
        skew = np.where(span > 0, (p[90] - 2 * p[50] + p[10]) / span, 0.0)
    return np.where(np.isnan(p[50]), np.nan, skew)


def require_projected_crs(crs, owner: str):
    """Validate that a metric operation uses a projected CRS (never geographic)."""
    if crs in (None, "", "Unknown"):
        return None
    try:
        from rasterio.crs import CRS
    except Exception:
        return None
    try:
        parsed = CRS.from_user_input(crs)
    except Exception:
        return None
    if parsed.is_geographic:
        raise RuntimeError(
            f"{owner}: a projected CRS is required for a metric grid; got "
            f"{parsed.to_string()}. Reproject the source to a projected CRS "
            "in metres (e.g. a UTM zone)."
        )
    return parsed


def grid_alignment(
    grid_size: float, pixel_size: float, origin_x: float, origin_y: float
) -> tuple[bool, float]:
    """Return ``(aligned, ratio)`` testing whether ``grid_size`` nests in ``pixel_size``."""
    if pixel_size <= 0:
        return False, 0.0
    ratio = float(grid_size) / float(pixel_size)
    multiple = abs(ratio - round(ratio)) <= 1e-6
    origin_ok = (
        abs(origin_x / pixel_size - round(origin_x / pixel_size)) <= 1e-6
        and abs(origin_y / pixel_size - round(origin_y / pixel_size)) <= 1e-6
    )
    return bool(multiple and origin_ok), ratio


def ground_reference_label(dtm_path: str, ground_count: int) -> str:
    """Metadata label for the elevation datum available to point metrics."""
    if dtm_path and Path(str(dtm_path)).is_file():
        return "dtm_bilinear"
    return "idw_points" if int(ground_count) > 0 else "none"


def interpolate_idw_2d(
    xs,
    ys,
    gx,
    gy,
    gz,
    radius_m: float = DEFAULT_IDW_RADIUS_M,
    neighbors: int = DEFAULT_IDW_NEIGHBORS,
    sample_max: int = DEFAULT_IDW_SAMPLE_MAX,
) -> np.ndarray:
    """Interpolate reference Z per (xs, ys) via 2D inverse-distance weighting."""
    from scipy.spatial import cKDTree

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ref = np.full(xs.shape, np.nan, dtype=np.float64)
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    gz = np.asarray(gz, dtype=np.float64)
    if gx.size == 0 or xs.size == 0:
        return ref
    if gx.size > sample_max:
        stride = int(np.ceil(gx.size / sample_max))
        gx, gy, gz = gx[::stride], gy[::stride], gz[::stride]
    tree = cKDTree(np.column_stack((gx, gy)))
    k = max(1, min(int(neighbors), gx.size))
    chunk = 500_000
    for start in range(0, xs.size, chunk):
        stop = min(start + chunk, xs.size)
        dist, idx = tree.query(
            np.column_stack((xs[start:stop], ys[start:stop])),
            k=k,
            distance_upper_bound=float(radius_m),
        )
        if k == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        valid = np.isfinite(dist) & (idx < gx.size)
        safe_idx = np.where(valid, idx, 0)
        safe_dist = np.where(valid, dist, 0.0)
        weights = np.where(valid, 1.0 / np.maximum(safe_dist, 1e-6) ** 2, 0.0)
        total = weights.sum(axis=1)
        values = np.sum(weights * gz[safe_idx], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            est = np.where(total > 0, values / total, np.nan)
        ref[start:stop] = est
    return ref


def resolve_ground_datum(
    xs,
    ys,
    gx,
    gy,
    gz,
    dtm_path: str,
    owner: str,
    radius_m: float = DEFAULT_IDW_RADIUS_M,
):
    """Resolve Z datum per point: authoritative bilinear DTM, else 2D IDW."""
    dtm = str(dtm_path or "")
    if dtm:
        if Path(dtm).is_file():
            try:
                from lynceus.nodes._point_source import bilinear_dtm_reference

                ref = bilinear_dtm_reference(xs, ys, dtm, owner)
            except Exception as exc:
                raise RuntimeError(
                    f"{owner}: DTM sampling failed ({exc}); the wired DTM "
                    "is authoritative, so the run cannot silently switch "
                    "to ground-point interpolation"
                ) from exc
            finite = np.isfinite(ref)
            dropped = int((~finite).sum())
            warning = None
            if dropped:
                warning = (
                    f"{owner}: {dropped} returns outside DTM coverage; "
                    "their cells may become NODATA"
                )
            return ref, dropped, warning
        if gx.size == 0:
            return None, 0, (
                f"{owner}: DTM product missing and no ground points in "
                "tile; no datum to normalize heights"
            )
        warning = (
            f"{owner}: DTM product missing; ground interpolation from "
            "points used"
        )
        ref = interpolate_idw_2d(xs, ys, gx, gy, gz, radius_m=radius_m)
        return ref, int(np.isnan(ref).sum()), warning
    if gx.size == 0:
        return None, 0, (
            f"{owner}: no ground points in tile and no DTM wired; no datum "
            "to normalize heights (point metrics NODATA)"
        )
    ref = interpolate_idw_2d(xs, ys, gx, gy, gz, radius_m=radius_m)
    dropped = int(np.isnan(ref).sum())
    warning = None
    if dropped:
        warning = (
            f"{owner}: {dropped} returns have no ground point within "
            f"{radius_m:g} m; their cells may become NODATA"
        )
    return ref, dropped, warning
