# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Point-cloud data loader, preview cache, downsampling, and pure cloud math."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import laspy
import numpy as np

from lynceus.plugins.locale import t
from lynceus.ui.viewers.palette import elevation_colors

DISPLAY_POINT_BUDGET = 1_500_000
MIN_DISPLAY_POINT_BUDGET = 750_000
MAX_DISPLAY_POINT_BUDGET = 100_000_000
POINT_MEMORY_ESTIMATE = 88  # retained arrays, upload preparation, and VBO allowance
VIEWER_CHUNK = 1_000_000

BACKGROUND = (0.043, 0.059, 0.102)  # #0b0f1a
SINGLE_COLOR = (0.49, 0.62, 0.83)  # #7d9fd4
GRID_COLOR = (0.18, 0.23, 0.31)  # #2f3a4f

# ASPRS LAS class names for the classification legend (catalog keys).
CLASS_NAMES = (
    "Created",             # 0 never classified
    "Unclassified",        # 1
    "Ground",              # 2
    "Low vegetation",      # 3
    "Medium vegetation",   # 4
    "High vegetation",     # 5
    "Building",            # 6
    "Low point",           # 7 noise
    "Model key-point",     # 8
    "Water",               # 9
    "Rail",                # 10
    "Road surface",        # 11
    "Overlap",             # 12
    "Wire guard",          # 13
    "Wire conductor",      # 14
    "Transmission tower",  # 15
    "Wire connector",      # 16
    "Bridge deck",         # 17
    "High noise",          # 18
)

CLASS_COLORS = np.array(
    [
        (0.58, 0.64, 0.72),  # 0 created / never classified (#94A3B8)
        (0.80, 0.84, 0.88),  # 1 unclassified (#CBD5E1)
        (0.83, 0.64, 0.45),  # 2 ground (#D4A373)
        (0.64, 0.90, 0.21),  # 3 low vegetation (#A3E635)
        (0.13, 0.77, 0.37),  # 4 medium vegetation (#22C55E)
        (0.02, 0.47, 0.34),  # 5 high vegetation (#047857)
        (0.98, 0.45, 0.09),  # 6 building (#F97316)
        (0.98, 0.75, 0.14),  # 7 low noise (#FBBF24)
        (0.99, 0.88, 0.28),  # 8 model key point (#FDE047)
        (0.22, 0.74, 0.97),  # 9 water (#38BDF8)
        (0.66, 0.33, 0.97),  # 10 rail (#A855F7)
        (0.39, 0.45, 0.55),  # 11 road surface (#64748B)
        (0.98, 0.57, 0.24),  # 12 overlap (#FB923C)
        (0.96, 0.45, 0.71),  # 13 wire guard (#F472B6)
        (0.91, 0.47, 0.98),  # 14 wire conductor (#E879F9)
        (0.93, 0.28, 0.60),  # 15 transmission tower (#EC4899)
        (0.18, 0.83, 0.75),  # 16 wire connector (#2DD4BF)
        (0.94, 0.27, 0.27),  # 17 bridge deck (#EF4444)
        (1.00, 0.18, 0.39),  # 18 high noise (#FF2E63)
    ],
    dtype=np.float32,
)


def _build_class_color_lut() -> np.ndarray:
    """Build 256-entry RGB LUT: curated ASPRS 0-18 + distinct golden-angle 19-255."""
    import colorsys

    lut = np.empty((256, 3), dtype=np.float32)
    lut[: len(CLASS_COLORS)] = CLASS_COLORS
    golden = 0.6180339887498949
    for code in range(len(CLASS_COLORS), 256):
        hue = (code * golden) % 1.0
        sat = 0.72 + 0.16 * (code % 2)
        val = 0.86 + 0.10 * ((code // 2) % 2)
        lut[code] = colorsys.hsv_to_rgb(hue, sat, val)
    return lut


_CLASS_COLOR_LUT = _build_class_color_lut()


def _pc3d_attr(name: str, default):
    """Resolve an attribute through ``point_cloud_3d`` when loaded (test-patch safe)."""
    mod = sys.modules.get("lynceus.ui.viewers.point_cloud_3d")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def legend_entries(classes: np.ndarray | None) -> list[tuple[int, str, tuple]]:
    """Legend rows for the ASPRS classes present: ``(code, name, rgb)``.

    Pure helper (unit-tested): unknown codes fall back to ``Class {n}``
    grey so future LAS classes never break the legend.
    """
    if classes is None:
        return []
    rows = []
    for code in sorted({int(c) for c in np.unique(classes)}):
        if 0 <= code < len(CLASS_NAMES):
            name = CLASS_NAMES[code]
        else:
            name = f"Class {code}"
        safe = max(0, min(255, code))
        rgb = tuple(float(v) for v in _CLASS_COLOR_LUT[safe])
        rows.append((code, name, rgb))
    return rows


def elevation_labels(z_min: float, z_max: float) -> tuple[str, str, str, str]:
    """Legend texts for a z-range: ``(max, mid, min, range)`` (pure)."""
    mid = (z_min + z_max) / 2.0
    return (
        f"{z_max:.2f} m",
        f"{mid:.2f} m",
        f"{z_min:.2f} m",
        f"{t('Range')} {z_max - z_min:.2f} m",
    )


def classification_colors(classes: np.ndarray) -> np.ndarray:
    """Map LAS classes to the stable ASPRS colors (vectorized)."""
    codes = np.clip(np.asarray(classes).astype(np.int64), 0, 255)
    return np.array(_CLASS_COLOR_LUT[codes], dtype=np.float32, copy=True)


def class_display_name(code: int) -> str:
    """Readable ASPRS class label for a code (unknown codes stay generic)."""
    code = int(code)
    if 0 <= code < len(CLASS_NAMES):
        return CLASS_NAMES[code]
    return f"Class {code}"


def scene_stats(positions: np.ndarray, classes: np.ndarray | None = None) -> dict:
    """Summary of the loaded cloud (pure, unit-tested).

    Count always; z min/max/mean/span and XY footprint/area/density when
    there are points; dominant class, share, and per-class counts when
    classification is available. Kept independent of Qt so the chip text
    is testable without a GL context.
    """
    count = int(positions.shape[0]) if positions is not None else 0
    stats: dict = {"count": count}
    if count:
        x = np.asarray(positions[:, 0], dtype=np.float64)
        y = np.asarray(positions[:, 1], dtype=np.float64)
        z = np.asarray(positions[:, 2], dtype=np.float64)
        z_min = float(z.min())
        z_max = float(z.max())
        x_span = float(x.max() - x.min())
        y_span = float(y.max() - y.min())
        area_m2 = x_span * y_span
        stats["z_min"] = z_min
        stats["z_max"] = z_max
        stats["z_mean"] = float(z.mean())
        stats["z_span"] = z_max - z_min
        stats["x_span"] = x_span
        stats["y_span"] = y_span
        stats["area_ha"] = area_m2 / 10_000.0
        stats["density_pts_m2"] = (count / area_m2) if area_m2 > 0.0 else 0.0
    if classes is not None and count:
        codes, counts = np.unique(np.asarray(classes), return_counts=True)
        best = int(np.argmax(counts))
        stats["dominant_class"] = int(codes[best])
        stats["dominant_share"] = float(counts[best]) / count
        stats["class_counts"] = {
            int(c): int(n) for c, n in zip(codes, counts, strict=True)
        }
    return stats


def stats_chip_lines(stats: dict, class_name: str | None = None) -> list[str]:
    """Lines for the floating 3D stats chip (pure, translated labels)."""
    count = int(stats.get("count", 0))
    density = float(stats.get("density_pts_m2", 0.0))
    if density > 0.0:
        lines = [f"{count:,} pts · {density:.1f} pts/m²"]
    else:
        lines = [f"{count:,} pts"]
    if "z_min" in stats:
        dz = stats.get("z_span", stats["z_max"] - stats["z_min"])
        lines.append(
            t("z {a} – {b} m (Δ{dz} m) · mean {c} m").format(
                a=f"{stats['z_min']:.2f}",
                b=f"{stats['z_max']:.2f}",
                dz=f"{dz:.2f}",
                c=f"{stats['z_mean']:.2f}",
            )
        )
    if "dominant_class" in stats:
        name = class_name or t(class_display_name(stats["dominant_class"]))
        lines.append(
            t("Dominant: {name} ({pct}%)").format(
                name=name, pct=f"{100.0 * stats['dominant_share']:.1f}"
            )
        )
    if stats.get("x_span", 0.0) > 0.0 and stats.get("y_span", 0.0) > 0.0:
        lines.append(
            t("{dx} × {dy} m ({ha} ha)").format(
                dx=f"{stats['x_span']:.0f}",
                dy=f"{stats['y_span']:.0f}",
                ha=f"{stats.get('area_ha', 0.0):.2f}",
            )
        )
    return lines


CROSS_SECTION_DOTS_MAX = 20_000


def cross_section(
    positions: np.ndarray,
    classes: np.ndarray | None,
    axis: str,
    center: float,
    half_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Slice the cloud with a vertical band (pure).

    ``axis == "x"`` cuts at an x position and the profile runs along y;
    ``axis == "y"`` does the mirror. Returns ``(along, z, classes)`` for the
    points inside the band. Kept Qt-free so the geometry is unit-tested.
    """
    if positions is None or len(positions) == 0:
        return np.array([]), np.array([]), None
    x = positions[:, 0]
    y = positions[:, 1]
    across = x if axis == "x" else y
    along = y if axis == "x" else x
    keep = np.abs(across - center) <= half_width
    if not keep.any():
        return np.array([]), np.array([]), None
    sliced = None
    if classes is not None:
        sliced = np.asarray(classes)[keep]
    return along[keep], positions[:, 2][keep], sliced


def section_extent(positions: np.ndarray) -> tuple[float, float, float, float]:
    """Cloud bounds as ``(x_min, x_max, y_min, y_max)`` (pure)."""
    if positions is None or len(positions) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    x = positions[:, 0]
    y = positions[:, 1]
    return (float(x.min()), float(x.max()), float(y.min()), float(y.max()))


def cross_section_stats(along: np.ndarray, z: np.ndarray) -> dict:
    """Summary of a section: count, along-span and z range (pure)."""
    count = int(along.size)
    stats = {"count": count}
    if count:
        stats["span"] = float(along.max() - along.min())
        stats["z_min"] = float(z.min())
        stats["z_max"] = float(z.max())
        stats["z_mean"] = float(z.mean())
    return stats


INTEGRATED_AUTO_POINT_CAP = 6_000_000

_detected_gpu_class: str | None = None


def classify_gpu(vendor: str, renderer: str) -> str:
    """Bucket a GL renderer: discrete/integrated/software/unknown.

    Heuristic from the renderer string (documented approximation, unit
    tested): unknown renderers are never punished (treated as discrete).
    """
    text = f"{vendor or ''} {renderer or ''}".lower()
    if any(mark in text for mark in (
            "llvmpipe", "swiftshader", "softpipe", "software")):
        return "software"
    if "arc" in text:
        return "discrete"  # Intel Arc dGPUs report an Intel vendor
    if any(mark in text for mark in (
            "intel", "mali", "adreno", "videocore", "apple",
            "radeon graphics", " vega", "vega ")):
        return "integrated"
    if any(mark in text for mark in ("nvidia", "geforce", "quadro",
                                     "radeon rx", "radeon pro", "tesla")):
        return "discrete"
    return "unknown"


def note_gpu_renderer(vendor, renderer) -> None:
    """Cache the machine GPU class from a live GL context (first wins)."""
    global _detected_gpu_class
    if _pc3d_attr("_detected_gpu_class", _detected_gpu_class) is not None:
        return
    try:
        def text(value) -> str:
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
            return str(value or "")
        detected = classify_gpu(text(vendor), text(renderer))
        _detected_gpu_class = detected
        mod = sys.modules.get("lynceus.ui.viewers.point_cloud_3d")
        if mod is not None:
            mod._detected_gpu_class = detected
    except (AttributeError, TypeError, ValueError):
        pass


def _auto_point_budget(available_bytes: int, gpu_class: str | None) -> int:
    """Auto point budget: 10% of available RAM, GPU-aware (pure)."""
    try:
        adaptive = int(int(available_bytes) * 0.10 / POINT_MEMORY_ESTIMATE)
    except (TypeError, ValueError, OverflowError):
        return DISPLAY_POINT_BUDGET
    if gpu_class in ("integrated", "software"):
        adaptive = min(adaptive, INTEGRATED_AUTO_POINT_CAP)
    return max(MIN_DISPLAY_POINT_BUDGET,
               min(MAX_DISPLAY_POINT_BUDGET, adaptive))


PREVIEW_CACHE_VERSION = 1
PREVIEW_CACHE_KEEP = 5


def preview_cache_dir(root=None) -> Path:
    """Local (non-roaming) dir for decimated preview clouds."""
    from lynceus.plugins.store import local_data_root

    override = root if root is not None else os.environ.get(
        "LYNCEUS_PREVIEW_CACHE_DIR")
    base = Path(override) if override else local_data_root()
    return base / "previews"


def preview_fingerprint(path: str) -> str | None:
    """Short identity of a source file (path, size, mtime)."""
    try:
        info = Path(path).stat()
    except OSError:
        return None
    raw = f"{path}|{info.st_size}|{info.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def preview_cache_name(fingerprint: str, budget: int) -> str:
    return f"preview_{fingerprint}_{int(budget)}.npz"


def _prune_preview_cache(directory: Path, keep: int = PREVIEW_CACHE_KEEP,
                         fingerprint: str | None = None) -> None:
    """Keep the newest entries (optionally only one file's lineage)."""
    try:
        entries = sorted(directory.glob("preview_*.npz"),
                         key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    if fingerprint is not None:
        entries = [p for p in entries if f"_{fingerprint}_" not in p.name]
    for stale in entries[keep:]:
        try:
            stale.unlink()
        except OSError:
            pass


def save_preview_cache(directory: Path, fingerprint: str, budget: int,
                       positions: np.ndarray, rgb: np.ndarray | None,
                       classes: np.ndarray | None,
                       origin: np.ndarray) -> Path | None:
    """Persist a loader-result preview (atomic tmp+rename, then prune)."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / preview_cache_name(fingerprint, budget)
        tmp = target.with_suffix(".tmp")
        payload = {
            "positions": np.ascontiguousarray(positions, dtype=np.float32),
            "origin": np.ascontiguousarray(origin, dtype=np.float64),
            "budget": np.array([int(budget),
                                1 if rgb is not None else 0,
                                1 if classes is not None else 0],
                               dtype=np.int64),
        }
        if rgb is not None:
            payload["rgb"] = np.ascontiguousarray(rgb, dtype=np.float32)
        if classes is not None:
            payload["classes"] = np.ascontiguousarray(classes, dtype=np.uint8)
        with tmp.open("wb") as handle:
            np.savez(handle, **payload)
        tmp.replace(target)
        _prune_preview_cache(directory)
        return target
    except (OSError, ValueError):
        return None


def load_preview_cache(path: Path) -> tuple | None:
    """Read a cached preview; None when missing or unreadable."""
    try:
        with np.load(path, allow_pickle=False) as stored:
            positions = np.asarray(stored["positions"], dtype=np.float32)
            origin = np.asarray(stored["origin"], dtype=np.float64)
            budget, has_rgb, has_classes = (
                int(v) for v in stored["budget"])
            rgb = (np.asarray(stored["rgb"], dtype=np.float32)
                   if has_rgb and "rgb" in stored else None)
            classes = (np.asarray(stored["classes"], dtype=np.uint8)
                       if has_classes and "classes" in stored else None)
    except (OSError, ValueError, KeyError):
        return None
    if positions.ndim != 2 or positions.shape[1] != 3:
        return None
    count = positions.shape[0]
    if ((rgb is not None and rgb.shape[0] != count)
            or (classes is not None and classes.shape[0] != count)):
        return None
    return positions, rgb, classes, origin, int(budget)


def find_cached_preview(directory: Path, fingerprint: str,
                        budget: int) -> tuple[Path, int] | None:
    """Smallest cached budget of this file covering the request."""
    try:
        options = []
        for path in directory.glob(f"preview_{fingerprint}_*.npz"):
            try:
                stored = int(path.stem.rsplit("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if stored >= budget:
                options.append((stored, path))
    except OSError:
        return None
    if not options:
        return None
    options.sort()
    return options[0][1], options[0][0]


def reservoir_downsample(positions: np.ndarray, rgb: np.ndarray | None,
                         classes: np.ndarray | None, cap: int,
                         seed: int) -> tuple:
    """Uniform subsample of resident arrays (deterministic by seed)."""
    count = positions.shape[0]
    if count <= cap or cap <= 0:
        return positions, rgb, classes
    scores = np.random.default_rng(seed).random(count)
    pick = np.argpartition(scores, cap - 1)[:cap]
    return (positions[pick],
            rgb[pick] if rgb is not None else None,
            classes[pick] if classes is not None else None)


def _settings_point_budget() -> int | None:
    """Preferences point budget (explicit preset) or None for auto."""
    try:
        from PySide6.QtCore import QSettings

        from lynceus.ui.settings_keys import (
            DISPLAY_BUDGET_DEFAULT,
            DISPLAY_BUDGET_KEY,
            SETTINGS_APP,
            SETTINGS_ORG,
        )

        raw = QSettings(SETTINGS_ORG, SETTINGS_APP).value(
            DISPLAY_BUDGET_KEY, DISPLAY_BUDGET_DEFAULT
        )
        if raw is None or str(raw).strip().lower() == "auto":
            return None
        return max(
            MIN_DISPLAY_POINT_BUDGET,
            min(MAX_DISPLAY_POINT_BUDGET, int(raw)),
        )
    except (TypeError, ValueError, RuntimeError, OSError):
        return None


def safe_display_point_budget() -> int:
    """Choose a point budget from current system memory with hard safety bounds."""
    from lynceus.processing.hardware import available_memory_bytes

    try:
        settings_fn = _pc3d_attr("_settings_point_budget", _settings_point_budget)
        preset = settings_fn()
        if preset is not None:
            return preset
        override = os.environ.get("LYNCEUS_VIEWER_POINT_BUDGET", "").strip()
        if override:
            return max(
                MIN_DISPLAY_POINT_BUDGET,
                min(MAX_DISPLAY_POINT_BUDGET, int(override)),
            )
        available = available_memory_bytes()
        if not available:
            return DISPLAY_POINT_BUDGET
        gpu_class = _pc3d_attr("_detected_gpu_class", _detected_gpu_class)
        auto_fn = _pc3d_attr("_auto_point_budget", _auto_point_budget)
        return auto_fn(available, gpu_class)
    except (TypeError, ValueError, OSError):
        return DISPLAY_POINT_BUDGET


def _localize_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    origin: np.ndarray,
) -> np.ndarray:
    """Rebase projected coordinates before float32 conversion for OpenGL."""
    return np.column_stack((x - origin[0], y - origin[1], z - origin[2])).astype(
        np.float32, copy=False
    )


def _bounded_sample_merge(
    current: tuple | None,
    scores: np.ndarray,
    positions: np.ndarray,
    rgb: np.ndarray | None,
    classes: np.ndarray | None,
    limit: int,
    scalars: np.ndarray | None = None,
) -> tuple:
    """Keep only the lowest deterministic random priorities seen so far."""
    if current is not None and current[0].size >= limit:
        candidate_mask = scores < current[0].max()
        if not np.any(candidate_mask):
            return current
        scores = scores[candidate_mask]
        positions = positions[candidate_mask]
        if rgb is not None:
            rgb = rgb[candidate_mask]
        if classes is not None:
            classes = classes[candidate_mask]
        if scalars is not None:
            scalars = scalars[candidate_mask]

    if current is None:
        merged = (
            (scores, positions, rgb, classes)
            if scalars is None
            else (scores, positions, rgb, classes, scalars)
        )
    else:
        old_scores, old_positions, old_rgb, old_classes = current[:4]
        old_scalars = current[4] if len(current) > 4 else None
        base = (
            np.concatenate((old_scores, scores)),
            np.concatenate((old_positions, positions)),
            np.concatenate((old_rgb, rgb)) if old_rgb is not None else None,
            np.concatenate((old_classes, classes)) if old_classes is not None else None,
        )
        if old_scalars is not None and scalars is not None:
            merged = (*base, np.concatenate((old_scalars, scalars)))
        else:
            merged = base

    if merged[0].size <= limit:
        return merged
    selected = np.argpartition(merged[0], limit - 1)[:limit]
    return tuple(values[selected] if values is not None else None for values in merged)


_SCALAR_RAMP_ALIASES = {
    "evi": "ndvi",
    "savi": "ndvi",
    "gndvi": "ndvi",
    "vari": "ndvi",
    "gli": "ndvi",
    "msavi": "ndvi",
    "osavi": "ndvi",
    "tgi": "ndvi",
    "cire": "ndre",
    "dnbr": "nbr",
    "rbr": "nbr",
    "mndwi": "ndwi",
    "ndwi_mcfeeters": "ndwi",
    "cig": "ndvi",
    "sipi": "ndvi",
    "ari": "ndre",
    "cri": "ndre",
    "psri": "ndre",
    "ndvi_re": "ndre",
    "bi": "bsi",
    "ferrous": "iron_oxide",
    "clay_minerals": "clay",
    "pattern_prob": "probability",
    "class_prob": "probability",
}


def resolve_scalar_ramp_key(name: str) -> str:
    """Resolve a scalar attribute name to the closest QML ramp key."""
    from lynceus.processing.qml_style import DEFAULT_RAMP, RAMPS

    clean = str(name or "").strip().lower()
    if not clean:
        return DEFAULT_RAMP
    # Strip trailing deduplication suffixes like _2, _3
    parts = clean.rsplit("_", 1)
    base = parts[0] if len(parts) == 2 and parts[1].isdigit() else clean
    for cand in (clean, base):
        if cand in RAMPS:
            return cand
        if cand in _SCALAR_RAMP_ALIASES:
            return _SCALAR_RAMP_ALIASES[cand]
    for key in RAMPS:
        if key != "generic" and (key in base or base in key):
            return key
    return DEFAULT_RAMP


def ramp_stops_for_scalar(name: str) -> list[tuple[float, str]]:
    """Return `[(pos_0_to_1, '#rrggbb'), ...]` from the matching QML ramp."""
    from lynceus.processing.qml_style import RAMPS

    key = resolve_scalar_ramp_key(name)
    stops = RAMPS.get(key, RAMPS["generic"])["stops"]
    return [(float(pos), str(hx)) for pos, hx, _lbl in stops]


def scalar_colors(values: np.ndarray, scalar_name: str = "") -> np.ndarray:
    """Map float32 scalar attributes to QML ramp RGB, rendering -9999/NaN in grey."""
    count = values.shape[0]
    out = np.full((count, 3), (0.28, 0.30, 0.34), dtype=np.float32)
    valid = np.isfinite(values) & (values != np.float32(-9999.0))
    if not np.any(valid):
        return out

    v = values[valid].astype(np.float64)
    vmin = float(v.min())
    vmax = float(v.max())
    if vmax <= vmin:
        norm = np.full(v.shape, 0.5, dtype=np.float64)
    else:
        norm = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)

    stops = ramp_stops_for_scalar(scalar_name)
    xp = np.array([s[0] for s in stops], dtype=np.float64)
    rgbs = np.array(
        [
            (
                int(hx.lstrip("#")[0:2], 16) / 255.0,
                int(hx.lstrip("#")[2:4], 16) / 255.0,
                int(hx.lstrip("#")[4:6], 16) / 255.0,
            )
            for _pos, hx in stops
        ],
        dtype=np.float64,
    )
    mapped = np.empty((v.shape[0], 3), dtype=np.float32)
    for ch in range(3):
        mapped[:, ch] = np.interp(norm, xp, rgbs[:, ch]).astype(np.float32)
    out[valid] = mapped
    return out


def _interleaved_points(
    positions: np.ndarray,
    rgb: np.ndarray | None,
    classes: np.ndarray | None,
    color_mode: str,
    scalar_values: np.ndarray | None = None,
) -> np.ndarray:
    """Pack positions + colors for one VBO upload (single allocation).

    Every color source is float32, so filling the halves in place is
    value-identical to the old hstack-then-astype while skipping a full
    extra buffer and pass (2.4 GB at 100M points).
    """
    count = positions.shape[0]
    out = np.empty((count, 6), dtype=np.float32)
    out[:, :3] = positions
    if color_mode == "rgb" and rgb is not None:
        out[:, 3:] = rgb
    elif color_mode == "classification" and classes is not None:
        out[:, 3:] = classification_colors(classes)
    elif color_mode == "elevation":
        out[:, 3:] = elevation_colors(positions[:, 2])
    elif color_mode.startswith("scalar:") and scalar_values is not None:
        out[:, 3:] = scalar_colors(scalar_values, color_mode[len("scalar:") :])
    else:
        out[:, 3:] = np.asarray(SINGLE_COLOR, dtype=np.float32)
    return out


VERTEX_RGBA8_DTYPE = np.dtype([("pos", "<f4", 3), ("color", "u1", 4)])


def _pack_vertices_rgba8(
    positions: np.ndarray,
    rgb: np.ndarray | None,
    classes: np.ndarray | None,
    color_mode: str,
    scalar_values: np.ndarray | None = None,
) -> np.ndarray:
    """Pack positions (float32×3) + RGB (uint8×3) + class code (uint8) = 16 B/pt.

    33% smaller than the legacy 24 B/pt float32×6 format, and carries the LAS
    class code inside the alpha byte so the vertex shader can filter classes
    in 0 ms without re-uploading VBOs.
    """
    count = positions.shape[0]
    out = np.empty(count, dtype=VERTEX_RGBA8_DTYPE)
    out["pos"] = positions
    if color_mode == "rgb" and rgb is not None:
        colors_f = rgb
    elif color_mode == "classification" and classes is not None:
        colors_f = classification_colors(classes)
    elif color_mode == "elevation":
        colors_f = elevation_colors(positions[:, 2])
    elif color_mode.startswith("scalar:") and scalar_values is not None:
        colors_f = scalar_colors(scalar_values, color_mode[len("scalar:") :])
    else:
        colors_f = np.asarray(SINGLE_COLOR, dtype=np.float32)
    out["color"][:, :3] = np.clip(colors_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if classes is not None:
        out["color"][:, 3] = np.asarray(classes, dtype=np.uint8)
    else:
        out["color"][:, 3] = 0
    return out


def filter_points_by_class(
    positions: np.ndarray,
    rgb: np.ndarray | None,
    classes: np.ndarray | None,
    active_codes: frozenset[int] | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Keep only points whose LAS class is in ``active_codes`` (pure).

    ``None`` means no filter. The returned arrays are boolean-mask copies,
    so callers can re-upload a smaller VBO without touching the source.
    """
    if active_codes is None or classes is None:
        return positions, rgb, classes
    codes = np.fromiter(active_codes, dtype=np.int64)
    mask = np.isin(classes, codes) if codes.size else np.zeros(
        classes.shape[0], dtype=bool
    )
    if mask.all():
        return positions, rgb, classes
    return (
        positions[mask],
        None if rgb is None else rgb[mask],
        classes[mask],
    )


def _shuffled_order(count: int) -> np.ndarray:
    """Deterministic draw order for density subsampling (built lazily).

    The eager arange+shuffle cost ~400 MB + seconds at 100M points, yet
    density 100 (the default) never reads it.
    """
    order = np.arange(count, dtype=np.int32)
    np.random.default_rng(0).shuffle(order)
    return order


class _PointCloudLoader:
    def __init__(self, tiles: list[dict], on_progress=None):
        self._tiles = tiles
        self._on_progress = on_progress
        self._progress_done = 0
        self._progress_total = 0
        self.extra_scalars: dict[str, np.ndarray] = {}
        self._scalar_parts: list[tuple[list[str], np.ndarray] | None] = []

    def _account(self, count: int) -> None:
        """Determinate progress: decoded points vs header total."""
        callback = self._on_progress
        if callback is None or self._progress_total <= 0:
            return
        self._progress_done += max(0, int(count))
        try:
            callback(min(self._progress_done, self._progress_total),
                     self._progress_total)
        except Exception:
            pass

    def run(self, cancelled):
        try:
            budget_fn = _pc3d_attr(
                "safe_display_point_budget", safe_display_point_budget
            )
            laspy_mod = _pc3d_attr("laspy", laspy)
            point_budget = budget_fn()
            tile_cap = max(1, point_budget // max(1, len(self._tiles)))
            normalized_tiles = [
                tile if isinstance(tile, dict) else {"file": tile}
                for tile in self._tiles
            ]
            bounds = []
            totals = []
            has_extra_dims = False
            for idx, tile in enumerate(normalized_tiles):
                if cancelled.is_set():
                    return None
                path = tile.get("file")
                if not path:
                    continue
                with laspy_mod.open(path) as reader:
                    bounds.append(
                        (
                            np.asarray(reader.header.mins, dtype=np.float64),
                            np.asarray(reader.header.maxs, dtype=np.float64),
                        )
                    )
                    totals.append(
                        int(getattr(reader.header, "point_count", 0) or 0))
                    if idx == 0:
                        has_extra_dims = bool(
                            list(reader.header.point_format.extra_dimensions)
                        )
            if not bounds:
                return None
            self._progress_total = sum(totals)
            self._progress_done = 0
            origin = (
                np.min([item[0] for item in bounds], axis=0)
                + np.max([item[1] for item in bounds], axis=0)
            ) / 2.0
            self.origin = origin
            cached = self._try_preview_cache(
                normalized_tiles,
                point_budget,
                origin,
                cancelled,
                expect_scalars=has_extra_dims,
            )
            if cached is not None:
                return cached

            pos_parts: list[np.ndarray] = []
            rgb_parts: list[np.ndarray | None] = []
            class_parts: list[np.ndarray | None] = []
            has_rgb = False
            has_classes = False
            if len(normalized_tiles) > 1:
                from concurrent.futures import ThreadPoolExecutor

                scalar_slots: list[object] = [None] * len(normalized_tiles)
                results: list[tuple] = [None] * len(normalized_tiles)  # type: ignore[list-item]

                def _read_one(idx: int, tile_obj: dict):
                    local_scalars: list = []
                    res = self._load_tile(
                        tile_obj, tile_cap, origin, cancelled, scalar_out=local_scalars
                    )
                    return idx, res, (local_scalars[0] if local_scalars else None)

                import os

                with ThreadPoolExecutor(
                    max_workers=min(8, os.cpu_count() or 4, len(normalized_tiles))
                ) as pool:
                    for idx, res, sc in pool.map(
                        lambda pair: _read_one(pair[0], pair[1]),
                        enumerate(normalized_tiles),
                    ):
                        results[idx] = res
                        scalar_slots[idx] = sc

                self._scalar_parts = []
                for idx, (tile_pos, tile_rgb, tile_classes, tile_has_rgb, tile_has_classes) in enumerate(results):
                    if tile_pos is not None:
                        pos_parts.append(tile_pos)
                        rgb_parts.append(tile_rgb)
                        class_parts.append(tile_classes)
                        self._scalar_parts.append(scalar_slots[idx])
                        has_rgb |= tile_has_rgb
                        has_classes |= tile_has_classes
            else:
                self._scalar_parts = []
                for tile in normalized_tiles:
                    if cancelled.is_set():
                        return None
                    tile_pos, tile_rgb, tile_classes, tile_has_rgb, tile_has_classes = (
                        self._load_tile(tile, tile_cap, origin, cancelled)
                    )
                    if tile_pos is not None:
                        pos_parts.append(tile_pos)
                        rgb_parts.append(tile_rgb)
                        class_parts.append(tile_classes)
                        has_rgb |= tile_has_rgb
                        has_classes |= tile_has_classes

            if not pos_parts:
                return None

            positions = np.concatenate(pos_parts)
            self._finalize_extra_scalars(pos_parts)
            rgb = (
                np.concatenate(
                    [
                        part
                        if part is not None
                        else np.tile(
                            np.array(SINGLE_COLOR, dtype=np.float32),
                            (pos_parts[index].shape[0], 1),
                        )
                        for index, part in enumerate(rgb_parts)
                    ]
                )
                if has_rgb
                else None
            )
            classes = (
                np.concatenate(
                    [
                        part
                        if part is not None
                        else np.full(pos_parts[index].shape[0], 255, dtype=np.uint8)
                        for index, part in enumerate(class_parts)
                    ]
                )
                if has_classes
                else None
            )
            self._save_preview_cache(
                normalized_tiles, point_budget, origin, cancelled,
                positions, rgb, classes)
            return positions, rgb, classes, None
        except MemoryError as exc:
            raise RuntimeError("Not enough memory to load the point cloud") from exc
        except Exception as exc:
            raise RuntimeError(f"Error loading point cloud: {exc}") from exc

    @staticmethod
    def _has_extra_dimensions(tiles: list[dict]) -> bool:
        """True if the first tile carries ExtraBytes scalar dimensions."""
        if not tiles:
            return False
        path = tiles[0].get("file")
        if not path or not Path(path).is_file():
            return False
        try:
            laspy_mod = _pc3d_attr("laspy", laspy)
            with laspy_mod.open(path) as reader:
                return bool(list(reader.header.point_format.extra_dimensions))
        except Exception:
            return False

    def _finalize_extra_scalars(self, pos_parts: list[np.ndarray]) -> None:
        """Assemble `self.extra_scalars` aligned with concatenated `pos_parts`."""
        self.extra_scalars = {}
        if len(self._scalar_parts) != len(pos_parts):
            return
        names_order: list[str] = []
        seen: set[str] = set()
        for entry in self._scalar_parts:
            if entry is None:
                continue
            for name in entry[0]:
                if name not in seen:
                    seen.add(name)
                    names_order.append(name)
        if not names_order:
            return
        total = sum(p.shape[0] for p in pos_parts)
        for name in names_order:
            out_col = np.full(total, -9999.0, dtype=np.float32)
            cursor = 0
            for idx, part_pos in enumerate(pos_parts):
                n = part_pos.shape[0]
                entry = self._scalar_parts[idx]
                if entry is not None and name in entry[0]:
                    col_idx = entry[0].index(name)
                    out_col[cursor : cursor + n] = entry[1][:, col_idx]
                cursor += n
            self.extra_scalars[name] = out_col

    @staticmethod
    def _cacheable_single_file(tiles) -> str | None:
        """Source path when the payload is one plain file (else None)."""
        if len(tiles) != 1:
            return None
        tile = tiles[0]
        if not isinstance(tile, dict):
            return None
        if tile.get("crop_core", False):
            return None
        path = tile.get("file")
        return path if path else None

    def _try_preview_cache(self, tiles, budget: int, origin,
                           cancelled, *, expect_scalars: bool = False):
        """Instant uniform sample: exact hit, or downsample of a larger one.

        Supports ExtraBytes scalars via a sibling ``.scalars.npz`` file so
        enriched clouds (and SegmentedForests plots) reopen instantaneously.
        """
        path = self._cacheable_single_file(tiles)
        if path is None or cancelled.is_set():
            return None
        fp_fn = _pc3d_attr("preview_fingerprint", preview_fingerprint)
        dir_fn = _pc3d_attr("preview_cache_dir", preview_cache_dir)
        find_fn = _pc3d_attr("find_cached_preview", find_cached_preview)
        load_fn = _pc3d_attr("load_preview_cache", load_preview_cache)
        downsample_fn = _pc3d_attr("reservoir_downsample", reservoir_downsample)

        fingerprint = fp_fn(path)
        if fingerprint is None:
            return None
        try:
            directory = dir_fn()
        except (OSError, RuntimeError, TypeError, ValueError):
            return None
        found = find_fn(directory, fingerprint, budget)
        if found is None:
            return None
        cached_path, _stored_budget = found
        scalars_path = Path(str(cached_path) + ".scalars.npz")
        loaded_scalars: dict[str, np.ndarray] = {}
        if expect_scalars:
            if not scalars_path.is_file():
                return None
            try:
                with np.load(scalars_path, allow_pickle=False) as sdata:
                    names = [str(n) for n in sdata["__names__"].tolist()]
                    for i, name in enumerate(names):
                        loaded_scalars[name] = np.asarray(
                            sdata[f"s_{i}"], dtype=np.float32
                        )
            except Exception:
                return None
        stored = load_fn(cached_path)
        if stored is None:
            return None
        positions, rgb, classes, _origin, _stored = stored
        if positions.shape[0] > budget:
            if expect_scalars and loaded_scalars:
                # Re-read only when a larger scalar cache would need aligned downsampling.
                return None
            seed = int.from_bytes(
                bytes.fromhex(fingerprint), "little") % (2 ** 31)
            positions, rgb, classes = downsample_fn(
                positions, rgb, classes, budget, seed)
        self.extra_scalars = loaded_scalars
        self._progress_done = self._progress_total
        if self._on_progress is not None and self._progress_total > 0:
            try:
                self._on_progress(self._progress_total, self._progress_total)
            except Exception:
                pass
        return positions, rgb, classes, None

    def _save_preview_cache(self, tiles, budget: int, origin,
                            cancelled, positions, rgb, classes) -> None:
        """Persist this uniform sample (+ optional ExtraBytes scalars) for instant future loads."""
        if cancelled.is_set():
            return
        path = self._cacheable_single_file(tiles)
        if path is None:
            return
        fp_fn = _pc3d_attr("preview_fingerprint", preview_fingerprint)
        dir_fn = _pc3d_attr("preview_cache_dir", preview_cache_dir)
        save_fn = _pc3d_attr("save_preview_cache", save_preview_cache)

        fingerprint = fp_fn(path)
        if fingerprint is None:
            return
        try:
            directory = dir_fn()
        except (OSError, RuntimeError, TypeError, ValueError):
            return
        saved = save_fn(directory, fingerprint, budget, positions, rgb,
                        classes, origin)
        if saved is not None and getattr(self, "extra_scalars", None):
            try:
                names = list(self.extra_scalars.keys())
                payload = {"__names__": np.asarray(names, dtype=str)}
                for i, name in enumerate(names):
                    payload[f"s_{i}"] = np.ascontiguousarray(
                        self.extra_scalars[name], dtype=np.float32
                    )
                scalars_path = Path(str(saved) + ".scalars.npz")
                tmp_path = scalars_path.with_name(scalars_path.name + ".tmp.npz")
                np.savez(tmp_path, **payload)
                tmp_path.replace(scalars_path)
            except Exception:
                pass

    def _load_tile(
        self,
        tile: dict,
        tile_cap: int,
        origin: np.ndarray,
        cancelled,
        *,
        scalar_out: list | None = None,
    ):
        path = tile.get("file")
        if not path:
            return None, None, None, False, False
        has_core = tile.get("crop_core", False) and all(
            key in tile
            for key in ("core_x_min", "core_y_min", "core_x_max", "core_y_max")
        )
        laspy_mod = _pc3d_attr("laspy", laspy)
        with laspy_mod.open(
            path, laz_backend=laspy_mod.LazBackend.LazrsParallel
        ) as reader:
            header = reader.header
            dimensions = set(header.point_format.dimension_names)
            has_rgb = {"red", "green", "blue"}.issubset(dimensions)
            has_classes = "classification" in dimensions
            file_mins = np.asarray(header.mins, dtype=np.float64)
            file_maxs = np.asarray(header.maxs, dtype=np.float64)
            is_copc = any(
                str(getattr(vlr, "user_id", "")).strip("\x00").lower() == "copc"
                and getattr(vlr, "record_id", None) == 1
                for vlr in (*(header.vlrs or ()), *(header.evlrs or ()))
            )
            total = int(getattr(header, "point_count", 0) or 0)
            if is_copc:
                return self._load_copc_tile(
                    tile, tile_cap, origin, cancelled, header, file_mins,
                    file_maxs, has_rgb, has_classes, has_core,
                )
            return self._load_plain_tile(
                reader, tile, tile_cap, total, origin, cancelled,
                has_rgb, has_classes, has_core, scalar_out=scalar_out,
            )

    def _load_copc_tile(
        self, tile, tile_cap, origin, cancelled, header, file_mins,
        file_maxs, has_rgb, has_classes, has_core,
    ):
        """COPC resolution query (own reader); falls back to plain scan."""
        path = tile.get("file")
        seed = int.from_bytes(
            hashlib.sha1(path.encode("utf-8")).digest()[:8], "little"
        )
        rng = np.random.default_rng(seed)
        sample = None

        def consume(points) -> None:
            nonlocal sample
            if cancelled.is_set():
                return
            x = np.asarray(points.x)
            y = np.asarray(points.y)
            z = np.asarray(points.z)
            self._account(int(x.size))
            if has_core:
                mask = (
                    (x >= tile["core_x_min"])
                    & (x < tile["core_x_max"])
                    & (y >= tile["core_y_min"])
                    & (y < tile["core_y_max"])
                )
                x, y, z = x[mask], y[mask], z[mask]
            if not x.size:
                return
            positions = _localize_coordinates(x, y, z, origin)
            rgb = None
            if has_rgb:
                channels = [
                    np.asarray(getattr(points, channel), dtype=np.float32)
                    for channel in ("red", "green", "blue")
                ]
                if has_core:
                    channels = [channel[mask] for channel in channels]
                scale = (
                    255.0
                    if max(float(channel.max()) for channel in channels) <= 255
                    else 65535.0
                )
                rgb = np.column_stack(channels).astype(np.float32, copy=False) / scale
            classes = (
                np.asarray(points.classification, dtype=np.uint8)
                if has_classes
                else None
            )
            if has_core and classes is not None:
                classes = classes[mask]
            scores = rng.random(positions.shape[0])
            sample = _bounded_sample_merge(
                sample, scores, positions, rgb, classes, tile_cap
            )

        laspy_mod = _pc3d_attr("laspy", laspy)
        queried = False
        try:
            copc = getattr(laspy_mod, "copc", None)
            if copc is None:
                from laspy import copc

            query_mins = file_mins.copy()
            query_maxs = file_maxs.copy()
            if has_core:
                query_mins[:2] = (tile["core_x_min"], tile["core_y_min"])
                query_maxs[:2] = (tile["core_x_max"], tile["core_y_max"])
            extent = np.maximum(query_maxs - query_mins, 1e-6)
            resolution = max(
                float(np.cbrt(np.prod(extent) / tile_cap)), 1e-3
            )
            copc_reader = getattr(copc, "CopcReader", None)
            open_reader = getattr(copc_reader, "open", None)
            bounds_type = getattr(copc, "Bounds", None)
            if callable(open_reader) and bounds_type is not None:
                with open_reader(path) as copc_reader:
                    query = getattr(copc_reader, "query", None)
                    if callable(query):
                        points = query(
                            bounds=bounds_type(query_mins, query_maxs),
                            resolution=resolution,
                        )
                        consume(points)
                        queried = True
        except MemoryError:
            raise
        except Exception:
            queried = False

        if not queried:
            with laspy_mod.open(
                path, laz_backend=laspy_mod.LazBackend.LazrsParallel
            ) as reader:
                total = int(getattr(reader.header, "point_count", 0) or 0)
                self._consume_chunks(
                    reader, tile, tile_cap, total,
                    origin, cancelled, has_rgb, has_classes, has_core,
                    consume,
                )
        if sample is None:
            return None, None, None, has_rgb, has_classes
        _, positions, rgb, classes = sample
        return positions, rgb, classes, has_rgb, has_classes

    def _load_plain_tile(
        self, reader, tile, tile_cap, total, origin, cancelled,
        has_rgb, has_classes, has_core, *, scalar_out=None,
    ):
        """Single-open chunk scan with a uniform reservoir past the cap."""
        seed = int.from_bytes(
            hashlib.sha1(tile.get("file", "").encode("utf-8")).digest()[:8],
            "little",
        )
        rng = np.random.default_rng(seed)
        sample = None
        # Fast path: the header count fits the cap, so every point is kept
        # and the reservoir (scores + repeated argpartition/concatenates,
        # quadratic over chunks) is pure overhead.
        exact = 0 < total <= tile_cap
        pos_list: list[np.ndarray] = []
        rgb_list: list[np.ndarray] = []
        cls_list: list[np.ndarray] = []
        extra_names = [
            e.name
            for e in reader.header.point_format.extra_dimensions
            if getattr(e, "num_elements", 1) == 1
        ]
        scalar_list: list[np.ndarray] = []

        use_stride = (
            not exact and not has_core and total > tile_cap * 3
        )
        stride_step = max(1, int(total // max(1, int(tile_cap * 1.25)))) if use_stride else 1
        stride_cursor = 0
        keep_prob = (
            min(1.0, (tile_cap * 1.25) / float(total))
            if (not exact and not has_core and not use_stride and total > tile_cap * 1.2)
            else 1.0
        )

        def consume(points) -> None:
            nonlocal sample, stride_cursor
            if cancelled.is_set():
                return
            n_raw = len(points)
            self._account(int(n_raw))
            if stride_step > 1:
                offset = (-stride_cursor) % stride_step
                stride_cursor += n_raw
                if offset >= n_raw:
                    return
                points = points[offset::stride_step]
            elif keep_prob < 1.0:
                pre_keep = rng.random(n_raw) < keep_prob
                if not np.any(pre_keep):
                    return
                points = points[pre_keep]
            x = np.asarray(points.x)
            y = np.asarray(points.y)
            z = np.asarray(points.z)
            if has_core:
                mask = (
                    (x >= tile["core_x_min"])
                    & (x < tile["core_x_max"])
                    & (y >= tile["core_y_min"])
                    & (y < tile["core_y_max"])
                )
                x, y, z = x[mask], y[mask], z[mask]
            if not x.size:
                return
            positions = _localize_coordinates(x, y, z, origin)
            rgb = None
            if has_rgb:
                channels = [
                    np.asarray(getattr(points, channel), dtype=np.float32)
                    for channel in ("red", "green", "blue")
                ]
                if has_core:
                    channels = [channel[mask] for channel in channels]
                scale = (
                    255.0
                    if max(float(channel.max()) for channel in channels) <= 255
                    else 65535.0
                )
                rgb = np.column_stack(channels).astype(np.float32, copy=False) / scale
            classes = (
                np.asarray(points.classification, dtype=np.uint8)
                if has_classes
                else None
            )
            if has_core and classes is not None:
                classes = classes[mask]
            scalars = None
            if extra_names:
                s_cols = [
                    np.asarray(points[name], dtype=np.float32)
                    for name in extra_names
                ]
                if has_core:
                    s_cols = [col[mask] for col in s_cols]
                scalars = np.column_stack(s_cols).astype(np.float32, copy=False)
            if exact:
                pos_list.append(positions)
                if rgb is not None:
                    rgb_list.append(rgb)
                if classes is not None:
                    cls_list.append(classes)
                if scalars is not None:
                    scalar_list.append(scalars)
                return
            scores = rng.random(positions.shape[0])
            sample = _bounded_sample_merge(
                sample, scores, positions, rgb, classes, tile_cap, scalars=scalars
            )

        self._consume_chunks(
            reader, tile, tile_cap, total, origin, cancelled, has_rgb,
            has_classes, has_core, consume,
        )
        target_scalars = scalar_out if scalar_out is not None else self._scalar_parts
        if exact:
            if not pos_list:
                return None, None, None, has_rgb, has_classes
            if extra_names and scalar_list:
                target_scalars.append((extra_names, np.concatenate(scalar_list)))
            else:
                target_scalars.append(None)
            return (
                np.concatenate(pos_list),
                np.concatenate(rgb_list) if has_rgb else None,
                np.concatenate(cls_list) if has_classes else None,
                has_rgb,
                has_classes,
            )
        if sample is None:
            return None, None, None, has_rgb, has_classes
        if extra_names and len(sample) > 4 and sample[4] is not None:
            target_scalars.append((extra_names, sample[4]))
        else:
            target_scalars.append(None)
        _, positions, rgb, classes = sample[:4]
        return positions, rgb, classes, has_rgb, has_classes

    @staticmethod
    def _consume_chunks(reader, tile, tile_cap, total, origin, cancelled,
                        has_rgb, has_classes, has_core, consume) -> None:
        """Plain sequential scan (single open, shared by all paths)."""
        chunk_size = _pc3d_attr("VIEWER_CHUNK", VIEWER_CHUNK)
        for chunk in reader.chunk_iterator(chunk_size):
            if cancelled.is_set():
                return
            consume(chunk)
