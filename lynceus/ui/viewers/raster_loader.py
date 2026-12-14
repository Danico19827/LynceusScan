# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""GeoTIFF overview/window loading, colormap LUTs, statistics, and profile sampling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from PySide6.QtGui import QImage

from lynceus.processing.qml_style import (
    RAMPS,
    read_palette_entries,
    read_ramp_stops,
)
from lynceus.ui.viewers.palette import elevation_colors

NODATA_FALLBACK = -9999.0
DISPLAY_MAX_CELLS = 4_000_000
#: Upper bound for a capture read: a 2x viewport is a few million cells,
#: the cap only guards absurd windows (≈290 MB of float32 at 24 MP).
SNAPSHOT_MAX_CELLS = 24_000_000
RASTER_STATS_SAMPLE_MAX = 250_000
# Cross-section profile: a drawn line samples at most this many cells (a
# diagonal across a 100 MP raster still yields a smooth chart) and the
# chart panel keeps a fixed, compact height.
PROFILE_MAX_SAMPLES = 4000
PROFILE_CHART_HEIGHT = 110
CHECKER_A = (26, 34, 51)
CHECKER_B = (19, 26, 40)
# Zoom refine: reload the viewport at native resolution once magnified past
# this ratio over the current image (debounced, async, superseding).
_REFINE_DEBOUNCE_MS = 300
_REFINE_RATIO = 1.5
_REFINE_MARGIN = 0.5
# Smooth zoom: per-tick easing toward the wheel target (QGIS-like glide).
_ZOOM_TICK_MS = 15
_ZOOM_EASE = 0.25
_ZOOM_MIN_REL = 0.01
_ZOOM_MAX_ABS = 500.0


def _r2d_attr(name: str, default):
    """Resolve an attribute through ``raster_2d`` when loaded (test-patch safe)."""
    mod = sys.modules.get("lynceus.ui.viewers.raster_2d")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _zoom_factor(delta: float) -> float:
    """Zoom step for a wheel delta: a 120-unit notch is ~x1.2, smooth
    trackpad deltas land in between (gradual, never jumps)."""
    try:
        step = float(delta)
    except (TypeError, ValueError):
        return 1.0
    if step == 0.0:
        return 1.0
    return pow(1.0015, step)


def _affine_coeffs(transform) -> tuple | None:
    """A 2D affine as ``(a, b, c, d, e, f)``; None when unreadable."""
    try:
        return (
            float(transform.a),
            float(transform.b),
            float(transform.c),
            float(transform.d),
            float(transform.e),
            float(transform.f),
        )
    except (AttributeError, TypeError, ValueError):
        return None


def _sig_moved(requested: tuple, current: tuple, tol: float = 1e-6) -> bool:
    """Whether a viewport scene-rect drifted past float noise (pure)."""
    scale = max(
        1.0,
        abs(current[2] - current[0]) + abs(current[3] - current[1]),
    )
    return any(
        abs(a - b) > tol * scale
        for a, b in zip(requested, current, strict=False)
    )


def display_max_cells() -> int:
    """Raster cells drawn in 2D previews (Preferences > Display)."""
    try:
        from PySide6.QtCore import QSettings

        from lynceus.ui.settings_keys import (
            DISPLAY_RASTER_CELLS_KEY,
            SETTINGS_APP,
            SETTINGS_ORG,
        )

        value = int(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                DISPLAY_RASTER_CELLS_KEY, DISPLAY_MAX_CELLS
            )
        )
        return value if value > 0 else DISPLAY_MAX_CELLS
    except Exception:
        return DISPLAY_MAX_CELLS


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    return (
        int(hex_color[1:3], 16),
        int(hex_color[3:5], 16),
        int(hex_color[5:7], 16),
    )


def _ramp_colors(
    array: np.ndarray,
    minimum: float,
    maximum: float,
    stops: list[tuple[float, tuple[int, int, int]]],
) -> np.ndarray:
    """Map values through QML ramp stops (QGIS formula).

    Linear interpolation between item values over [minimum, maximum];
    outside values clip to the edge colors (QGIS ``clip="0"``).
    """
    positions = np.array([pos for pos, _ in stops], dtype=np.float64)
    flat = array.astype(np.float64).ravel()
    if maximum <= minimum:
        flat = np.zeros_like(flat)
    rgb = np.empty(array.shape + (3,), dtype=np.float64)
    for channel in range(3):
        channel_vals = np.array(
            [color[channel] for _, color in stops], dtype=np.float64
        )
        rgb[..., channel] = np.interp(flat, positions, channel_vals).reshape(
            array.shape
        )
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _invalid_mask(array: np.ndarray, nodata: float) -> np.ndarray:
    """Invalid-cell mask: the file tag plus NaN, always.

    A raster without a tag (or with NaN voids beside a tag) must never read
    its voids as data, whatever the fallback says.
    """
    mask = array == nodata
    try:
        mask = mask | ~np.isfinite(array)
    except TypeError:
        pass
    return mask


def _continuous_ramp(
    sidecar_qml: str | None,
) -> tuple[float, float, list] | None:
    """QML ramp as ``(minimum, maximum, [(value, rgb), ...])`` or None.

    The same mapping QGIS renders from the product sidecar; without a
    continuous sidecar the legacy elevation ramp applies (foreign files).
    """
    if not sidecar_qml:
        return None
    parsed = read_ramp_stops(sidecar_qml)
    if parsed is None:
        return None
    minimum, maximum, stops = parsed
    return minimum, maximum, [
        (value, _hex_rgb(color)) for value, color, _ in stops
    ]


def _discrete_style(
    array: np.ndarray,
    nodata: float,
    sidecar_qml: str | None = None,
) -> tuple[dict[int, tuple[int, int, int]], list[tuple[int, str]]] | None:
    """Return a categorical LUT when the raster represents discrete classes.

    Prefer the pipeline's paletted ``.qml`` sidecar so the preview matches
    QGIS. Without a sidecar, use the generic class palette only for small
    integer class sets; otherwise return None and use the continuous ramp.
    """
    if sidecar_qml:
        entries = read_palette_entries(sidecar_qml)
        if entries is not None:
            lut = {value: _hex_rgb(color) for value, color, _ in entries}
            labels = [(value, label) for value, _, label in entries]
            return lut, labels
    mask = _invalid_mask(array, nodata)
    valid_count = int((~mask).sum())
    if valid_count == 0:
        return None

    stride = max(1, int(np.ceil(array.size / RASTER_STATS_SAMPLE_MAX)))
    sample = array.ravel()[::stride]
    sample = sample[~_invalid_mask(sample, nodata)]
    values = np.unique(sample)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return None
    # Range first: huge finite strays (e.g. an untagged foreign tag) are
    # integral after rint and would overflow the int cast with a warning.
    if float(values.min()) < 0 or float(values.max()) >= 10:
        return None
    if not np.all(np.isclose(values, np.rint(values))):
        return None
    classes = values.astype(int)
    if not (2 <= classes.size <= 8 and classes.min() >= 0 and classes.max() < 10):
        return None
    stops = RAMPS["classes"]["stops"]
    lut = {int(value): _hex_rgb(color) for value, color, _ in stops}
    labels = [(int(value), label) for value, _, label in stops]
    return lut, labels


def _raster_to_image(
    array: np.ndarray,
    nodata: float,
    ramp: tuple[float, float, list] | None = None,
    lut: dict[int, tuple[int, int, int]] | None = None,
    hidden: frozenset[int] | set[int] | None = None,
    transparent_nodata: bool = False,
) -> tuple[QImage | None, tuple[float, float]]:
    """Convert an array to an RGB/RGBA QImage and return its value range."""
    invalid = _invalid_mask(array, nodata)
    valid_count = int((~invalid).sum())
    if valid_count == 0:
        return None, (0.0, 0.0)
    mask = invalid
    if hidden and lut is not None:
        mask = invalid | np.isin(array, list(hidden))
    flat = array.ravel()
    stride = max(1, int(np.ceil(flat.size / RASTER_STATS_SAMPLE_MAX)))
    stats = flat[::stride]
    stats = stats[~_invalid_mask(stats, nodata)]
    if stats.size == 0:
        stats = array[~invalid]
    vmin, vmax = np.percentile(stats, (2, 98))
    if vmax <= vmin:
        vmin, vmax = float(stats.min()), float(stats.max())

    h, w = array.shape
    if lut is not None:
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for cls, (r, g, b) in lut.items():
            rgb[array == cls] = (r, g, b)
    elif ramp is not None:
        minimum, maximum, stops = ramp
        rgb = _ramp_colors(array, minimum, maximum, stops)
        vmin, vmax = float(minimum), float(maximum)
    else:
        if vmax == vmin:
            norm = np.zeros_like(array, dtype=float)
        else:
            norm = np.clip((array - vmin) / (vmax - vmin), 0.0, 1.0)
        norm = np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0)
        rgb = (elevation_colors(norm) * 255.0).astype(np.uint8)

    if transparent_nodata:
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        rgba[mask] = (0, 0, 0, 0)
        img = QImage(
            rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888
        ).copy()
        return img, (float(vmin), float(vmax))

    checker = np.bitwise_xor(
        np.arange(h, dtype=np.uint8)[:, None] & 1,
        np.arange(w, dtype=np.uint8)[None, :] & 1,
    )
    image = rgb.copy()
    image[mask] = CHECKER_A
    image[mask & (checker == 1)] = CHECKER_B
    img = QImage(
        image.data, w, h, image.strides[0], QImage.Format.Format_RGB888
    ).copy()
    return img, (float(vmin), float(vmax))


def _checker_image(h: int, w: int) -> QImage:
    """NODATA checkerboard tile (zoomed into a void keeps showing the cut)."""
    checker = np.bitwise_xor(
        np.arange(h, dtype=np.uint8)[:, None] & 1,
        np.arange(w, dtype=np.uint8)[None, :] & 1,
    )
    image = np.empty((h, w, 3), dtype=np.uint8)
    image[...] = CHECKER_A
    image[checker == 1] = CHECKER_B
    return QImage(
        image.data, w, h, image.strides[0], QImage.Format.Format_RGB888
    ).copy()


def profile_samples(
    array: np.ndarray,
    origin: tuple[float, float],
    scale: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    nodata: float,
    coeffs: tuple | None = None,
    max_samples: int = PROFILE_MAX_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample cell values along a line over the loaded array (pure)."""
    ox, oy = float(origin[0]), float(origin[1])
    sx, sy = float(scale[0]), float(scale[1])
    if sx <= 0 or sy <= 0 or array.size == 0:
        return np.array([]), np.array([])
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    c0, r0 = (x0 - ox) / sx, (y0 - oy) / sy
    c1, r1 = (x1 - ox) / sx, (y1 - oy) / sy
    length = float(np.hypot(c1 - c0, r1 - r0))
    if length <= 0.0:
        return np.array([]), np.array([])
    count = int(min(max_samples, max(2, np.ceil(length) + 1)))
    t = np.linspace(0.0, 1.0, count)
    fcol = c0 + (c1 - c0) * t
    frow = r0 + (r1 - r0) * t
    cols = np.floor(fcol).astype(np.int64)
    rows = np.floor(frow).astype(np.int64)
    h, w = array.shape
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    values = np.full(count, np.nan, dtype=np.float64)
    if inside.any():
        picked = array[rows[inside], cols[inside]].astype(np.float64)
        picked[_invalid_mask(picked, nodata)] = np.nan
        values[inside] = picked
    if coeffs is not None:
        a, b, c, d, e, f = coeffs
        px = ox + fcol * sx
        py = oy + frow * sy
        wx = c + a * px + b * py
        wy = f + d * px + e * py
        steps = np.hypot(np.diff(wx), np.diff(wy))
        distances = np.concatenate(([0.0], np.cumsum(steps)))
    else:
        distances = t * length
    return distances, values


def profile_summary(distances: np.ndarray, values: np.ndarray) -> dict:
    """Length and value statistics of a profile (pure, NaN-aware)."""
    valid = values[np.isfinite(values)] if values.size else np.array([])
    summary = {
        "count": int(values.size),
        "valid": int(valid.size),
        "length": float(distances[-1]) if distances.size else 0.0,
        "z_min": None,
        "z_max": None,
        "z_mean": None,
    }
    if valid.size:
        summary["z_min"] = float(valid.min())
        summary["z_max"] = float(valid.max())
        summary["z_mean"] = float(valid.mean())
    return summary


def profile_csv_rows(
    distances: np.ndarray, values: np.ndarray, separator: str = ","
) -> list[str]:
    """CSV lines for an exported profile (pure, determinism-friendly)."""
    rows = [f"distance{separator}value"]
    for distance, value in zip(distances, values, strict=False):
        cell = f"{value:.4f}" if np.isfinite(value) else ""
        rows.append(f"{distance:.3f}{separator}{cell}")
    return rows


def _valid_bounds(array: np.ndarray, nodata: float) -> tuple | None:
    """Valid-data bounding box as ``(r0, r1, c0, c1)`` (inclusive)."""
    valid = ~_invalid_mask(array, nodata)
    rows_ok = np.any(valid, axis=1)
    cols_ok = np.any(valid, axis=0)
    if not rows_ok.any():
        return None
    r0, r1 = np.flatnonzero(rows_ok)[[0, -1]]
    c0, c1 = np.flatnonzero(cols_ok)[[0, -1]]
    return (int(r0), int(r1), int(c0), int(c1))


def raster_stats(
    array: np.ndarray,
    nodata: float,
    sample_max: int = RASTER_STATS_SAMPLE_MAX,
) -> dict:
    """Valid-cell statistics for the info bar (pure, sampled)."""
    mask = _invalid_mask(array, nodata)
    total = int(array.size)
    valid = int((~mask).sum())
    stats = {
        "total": total,
        "valid": valid,
        "nodata_pct": 0.0,
        "mean": None,
        "median": None,
    }
    if valid == 0:
        return stats
    stats["nodata_pct"] = 100.0 * (1.0 - valid / total) if total else 0.0
    flat = array.ravel()
    stride = max(1, int(np.ceil(flat.size / max(1, sample_max))))
    sample = flat[::stride]
    sample = sample[~_invalid_mask(sample, nodata)]
    if sample.size == 0:
        sample = array[~mask]
    stats["mean"] = float(np.mean(sample))
    stats["median"] = float(np.median(sample))
    return stats


def _crop_valid(array, transform, nodata):
    """Crop to valid-data bounds; the transform update is exact for any affine."""
    bounds = _valid_bounds(array, nodata)
    if bounds is None:
        return None, transform
    r0, r1, c0, c1 = bounds
    array = array[r0 : r1 + 1, c0 : c1 + 1]
    coeffs = _affine_coeffs(transform)
    if coeffs is None:
        return array, transform
    a, b, c, d, e, f = coeffs
    return array, Affine(
        a, b, c + a * c0 + b * r0, d, e, f + d * c0 + e * r0
    )


def _decimate_average(array, transform, step, nodata):
    """Downsample by integer nodata-aware block averaging (display)."""
    step = max(2, int(step))
    h, w = array.shape
    pad_h = (-h) % step
    pad_w = (-w) % step
    if pad_h or pad_w:
        array = np.pad(
            array,
            ((0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=nodata,
        )
    hh, ww = array.shape
    blocks = array.reshape(hh // step, step, ww // step, step)
    ok = ~_invalid_mask(blocks, nodata)
    sums = np.where(ok, blocks.astype(np.float64), 0.0).sum(axis=(1, 3))
    counts = ok.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(
            counts > 0, sums / np.maximum(counts, 1), nodata
        ).astype(np.float32)
    coeffs = _affine_coeffs(transform)
    if coeffs is None:
        return out, transform
    a, b, c, d, e, f = coeffs
    return out, Affine(a * step, b * step, c, d * step, e * step, f)


def _render_products(
    array,
    transform,
    nodata,
    path,
    origin=(0, 0),
    step=(1.0, 1.0),
    budget=None,
    transparent_nodata: bool = False,
):
    """Shared render step (overview and viewport windows alike)."""
    bounds = _valid_bounds(array, nodata)
    if bounds is None:
        return None, None, None, None, None, None, None, None
    r0, r1, c0, c1 = bounds
    array = array[r0 : r1 + 1, c0 : c1 + 1]
    ox, oy = origin
    sx, sy = step
    origin_full = (ox + c0 * sx, oy + r0 * sy)
    h, w = array.shape
    budget_fn = _r2d_attr("display_max_cells", display_max_cells)
    budget = budget_fn() if budget is None else budget
    if h * w > budget:
        s = int(np.ceil((h * w / budget) ** 0.5))
        array, _ = _decimate_average(array, transform, s, nodata)
        sx, sy = sx * s, sy * s
    discrete = _discrete_style(
        array, nodata, sidecar_qml=str(Path(path).with_suffix(".qml"))
    )
    lut = discrete[0] if discrete is not None else None
    ramp = None
    if lut is None:
        ramp = _continuous_ramp(str(Path(path).with_suffix(".qml")))
    image, vrange = _raster_to_image(
        array, nodata, ramp=ramp, lut=lut,
        transparent_nodata=transparent_nodata,
    )
    if image is None:
        return None, None, None, None, None, None, None, None
    return (
        image,
        vrange,
        discrete,
        ramp,
        origin_full,
        (sx, sy),
        array,
        nodata,
    )


def _rgb_to_image(
    cube: np.ndarray,
    nodata: float,
    transparent_nodata: bool = False,
) -> tuple[QImage | None, tuple[float, float]]:
    """Render a 3-band `(3, H, W)` float32 cube with per-band 2-98% stretch."""
    mask = (
        _invalid_mask(cube[0], nodata)
        | _invalid_mask(cube[1], nodata)
        | _invalid_mask(cube[2], nodata)
    )
    if bool(mask.all()):
        return None, (0.0, 0.0)

    _, h, w = cube.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid_global = ~mask
    for band_idx in range(3):
        band = cube[band_idx]
        flat = band.ravel()
        stride = max(1, int(np.ceil(flat.size / RASTER_STATS_SAMPLE_MAX)))
        sample = flat[::stride]
        valid_s = sample[~_invalid_mask(sample, nodata)]
        if valid_s.size == 0:
            valid_s = band[valid_global]
        lo, hi = np.percentile(valid_s, (2, 98))
        if hi <= lo:
            lo, hi = float(valid_s.min()), float(valid_s.max())
        if hi > lo:
            norm = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
        else:
            norm = np.where(valid_global, 0.5, 0.0)
        rgb[..., band_idx] = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)

    if transparent_nodata:
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        rgba[mask] = (0, 0, 0, 0)
        img = QImage(
            rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888
        ).copy()
        return img, (0.0, 1.0)

    checker = np.bitwise_xor(
        np.arange(h, dtype=np.uint8)[:, None] & 1,
        np.arange(w, dtype=np.uint8)[None, :] & 1,
    )
    image = rgb.copy()
    image[mask] = CHECKER_A
    image[mask & (checker == 1)] = CHECKER_B
    img = QImage(
        image.data, w, h, image.strides[0], QImage.Format.Format_RGB888
    ).copy()
    return img, (0.0, 1.0)


def _render_rgb_products(
    cube: np.ndarray,
    transform,
    nodata: float,
    origin=(0, 0),
    step=(1.0, 1.0),
    budget=None,
    transparent_nodata: bool = False,
):
    """Shared RGB composite render step returning the 8-tuple expected by RasterViewer."""
    invalid = (
        _invalid_mask(cube[0], nodata)
        | _invalid_mask(cube[1], nodata)
        | _invalid_mask(cube[2], nodata)
    )
    valid = ~invalid
    rows_ok = np.any(valid, axis=1)
    cols_ok = np.any(valid, axis=0)
    if not rows_ok.any():
        return None, None, None, None, None, None, None, None
    r0, r1 = int(np.flatnonzero(rows_ok)[0]), int(np.flatnonzero(rows_ok)[-1])
    c0, c1 = int(np.flatnonzero(cols_ok)[0]), int(np.flatnonzero(cols_ok)[-1])
    cube = cube[:, r0 : r1 + 1, c0 : c1 + 1]
    ox, oy = origin
    sx, sy = step
    origin_full = (ox + c0 * sx, oy + r0 * sy)
    h, w = cube.shape[1], cube.shape[2]
    budget_fn = _r2d_attr("display_max_cells", display_max_cells)
    budget = budget_fn() if budget is None else budget
    if h * w > budget:
        s = int(np.ceil((h * w / budget) ** 0.5))
        bands_dec = [
            _decimate_average(cube[i], transform, s, nodata)[0]
            for i in range(3)
        ]
        cube = np.stack(bands_dec, axis=0)
        sx, sy = sx * s, sy * s
        h, w = cube.shape[1], cube.shape[2]

    image, _ = _rgb_to_image(
        cube, nodata, transparent_nodata=transparent_nodata
    )
    if image is None:
        return None, None, None, None, None, None, None, None

    invalid_out = (
        _invalid_mask(cube[0], nodata)
        | _invalid_mask(cube[1], nodata)
        | _invalid_mask(cube[2], nodata)
    )
    valid_out = ~invalid_out
    summary = np.full((h, w), nodata, dtype=np.float32)
    if valid_out.any():
        mean_band = np.mean(cube.astype(np.float64), axis=0)
        summary[valid_out] = mean_band[valid_out].astype(np.float32)
        svals = summary[valid_out]
        vrange = (float(svals.min()), float(svals.max()))
    else:
        vrange = (0.0, 0.0)
    return (
        image,
        vrange,
        None,
        None,
        origin_full,
        (sx, sy),
        summary,
        nodata,
    )


def _window_for_pixels(
    x0, y0, x1, y1, raster_w, raster_h, budget
) -> tuple | None:
    """Pixel window for a full-grid rect: ``(Window, out_shape)``."""
    from rasterio.windows import Window

    c0 = max(0, int(np.floor(min(x0, x1))))
    c1 = min(int(raster_w), int(np.ceil(max(x0, x1))))
    r0 = max(0, int(np.floor(min(y0, y1))))
    r1 = min(int(raster_h), int(np.ceil(max(y0, y1))))
    if c1 <= c0 or r1 <= r0 or budget <= 0:
        return None
    w, h = c1 - c0, r1 - r0
    if w * h <= budget:
        return Window(c0, r0, w, h), None
    scale = max(1.0, np.sqrt(w * h / budget))
    out_w = max(1, int(w / scale))
    out_h = max(1, int(h / scale))
    return Window(c0, r0, w, h), (out_h, out_w)


def _load_window(
    path: str,
    windowed,
    budget=None,
    rgb_bands: tuple[int, int, int] | None = None,
):
    """Read and style one pixel window (viewport reload + captures)."""
    window, out_shape = windowed
    rio = _r2d_attr("rasterio", rasterio)
    render_fn = _r2d_attr("_render_products", _render_products)
    with rio.open(str(path)) as src:
        nodata = src.nodata if src.nodata is not None else NODATA_FALLBACK
        use_rgb = (
            rgb_bands is not None
            and len(rgb_bands) == 3
            and all(1 <= int(b) <= src.count for b in rgb_bands)
        )
        bands_arg: object = [int(b) for b in rgb_bands] if use_rgb else 1
        if out_shape is None:
            array = src.read(bands_arg, window=window).astype(np.float32)
            step = (1.0, 1.0)
        else:
            array = src.read(
                bands_arg,
                window=window,
                out_shape=out_shape,
                resampling=rio.enums.Resampling.nearest,
            ).astype(np.float32, copy=False)
            step = (window.width / out_shape[1], window.height / out_shape[0])
        transform = src.window_transform(window)
    origin = (window.col_off, window.row_off)
    if use_rgb:
        rendered = _render_rgb_products(
            array, transform, nodata, origin=origin, step=step, budget=budget
        )
    else:
        rendered = render_fn(
            array, transform, nodata, path, origin=origin, step=step, budget=budget
        )
    if rendered[0] is None:
        h, w = (array.shape[1], array.shape[2]) if array.ndim == 3 else array.shape
        void = np.full((h, w), nodata, dtype=np.float32)
        return (
            _checker_image(h, w),
            origin,
            step,
            void,
            nodata,
            (0.0, 0.0),
            None,
            None,
            True,
        )
    (
        image,
        vrange,
        discrete,
        ramp,
        origin_full,
        out_step,
        array,
        nodata,
    ) = rendered
    return (
        image,
        origin_full,
        out_step,
        array,
        nodata,
        vrange,
        discrete,
        ramp,
        False,
    )


def load_overview(
    path: str,
    max_cells: int,
    cancelled,
    transparent_nodata: bool = False,
    rgb_bands: tuple[int, int, int] | None = None,
):
    """Load the full-extent decimated overview of ``path``."""
    if cancelled.is_set():
        return None
    rio = _r2d_attr("rasterio", rasterio)
    render_fn = _r2d_attr("_render_products", _render_products)
    with rio.open(str(path)) as src:
        nodata = src.nodata if src.nodata is not None else NODATA_FALLBACK
        full = (src.width, src.height, src.transform)
        scale = max(1.0, np.sqrt(src.width * src.height / max_cells))
        out_width = max(1, int(np.ceil(src.width / scale)))
        out_height = max(1, int(np.ceil(src.height / scale)))
        use_rgb = (
            rgb_bands is not None
            and len(rgb_bands) == 3
            and all(1 <= int(b) <= src.count for b in rgb_bands)
        )
        bands_arg: object = [int(b) for b in rgb_bands] if use_rgb else 1
        array = src.read(
            bands_arg,
            out_shape=(out_height, out_width),
            resampling=rio.enums.Resampling.nearest,
        ).astype(np.float32, copy=False)
        step = (src.width / out_width, src.height / out_height)
        transform = src.transform * Affine.scale(
            src.width / out_width, src.height / out_height
        )
    if cancelled.is_set():
        return None
    if use_rgb:
        rendered = _render_rgb_products(
            array,
            transform,
            nodata,
            origin=(0, 0),
            step=step,
            transparent_nodata=transparent_nodata,
        )
    else:
        rendered = render_fn(
            array, transform, nodata, path, origin=(0, 0), step=step,
            transparent_nodata=transparent_nodata,
        )
    if rendered[0] is None:
        return None
    (
        image,
        vrange,
        discrete,
        ramp,
        origin_full,
        out_step,
        array,
        nodata,
    ) = rendered
    return (
        image,
        origin_full,
        out_step,
        array,
        nodata,
        vrange,
        discrete,
        ramp,
        full,
    )
