# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Generate QGIS (.qml) styles for pipeline products.

Each node declares its own style through ``PROCESSING_SPECS["qml"]``. A spec
may reference a core raster ramp or vector field, define an inline palette,
or use ``{"self_styled": True}`` when the node writes dynamic classes itself.
Missing specs use filename conventions and generic continuous or categorical
fallbacks. Valid raster/vector products receive a sidecar whenever styling is
possible.

Styles belong to their producing node. Extensions declare inline ramps/classes
in their own module and are read when the node runs. ``RAMPS`` is the standard
core catalog; ``generic`` and ``classes`` are generic fallbacks.

The controller invokes ``style_outputs(outputs, specs)`` once per run. Sidecars
are written next to products, so QGIS loads them automatically; the 2D viewer
reads the same sidecar through ``read_palette_entries``. This module remains
Qt-free and safe to call from the worker thread.

Products without valid raster/vector data are skipped silently; styling is an
optional enhancement and never fails the run.
"""

from __future__ import annotations

import logging
import math
import os
import xml.sax.saxutils as saxutils
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)

# Repository NODATA convention for vector products.
VECTOR_NODATA = -9999.0

# Default ramp for rasters without a known style.
DEFAULT_RAMP = "generic"

# Generic bookkeeping columns that are never styled as metrics. Product-specific
# columns belong to the producing node and are declared in its sidecar.
BOOKKEEPING_COLS = {"gid", "fid", "ogc_fid"}

_RASTER_EXT = {".tif", ".tiff", ".vrt"}
# No SHP: reading it would pull geopandas/pyogrio (a second PROJ build)
# into the GUI process, which crashes natively next to rasterio's PROJ.
_VECTOR_EXT = {".gpkg", ".geojson"}

RAMPS: dict[str, dict] = {
    "dtm": {
        "name": "Hypsometric Relief (DTM)",
        "stops": [
            (0.00, "#3d7042", "Low / Valley"),
            (0.25, "#859e57", ""),
            (0.55, "#b89e70", ""),
            (0.80, "#948070", ""),
            (1.00, "#e6e6eb", "High / Ridge"),
        ],
    },
    "probability": {
        "name": "Detection Confidence (0-1)",
        "stops": [
            (0.00, "#1e293b", "0% (Background)"),
            (0.35, "#3b82f6", "35%"),
            (0.60, "#facc15", "60%"),
            (0.80, "#f97316", "80%"),
            (1.00, "#ef4444", "100% (Match)"),
        ],
    },
    "dsm": {
        "name": "Viridis (DSM)",
        "stops": [
            (0.00, "#440154", "Low"),
            (0.20, "#3b528b", ""),
            (0.40, "#21918c", ""),
            (0.60, "#5ec962", ""),
            (0.80, "#b8de29", ""),
            (1.00, "#fde725", "High"),
        ],
    },
    "chm": {
        "name": "Forest Canopy (CHM)",
        "stops": [
            (0.00, "#f2efe4", "Ground"),
            (0.20, "#d9f0a3", ""),
            (0.40, "#addd8e", ""),
            (0.60, "#41ab5d", ""),
            (0.80, "#1b7837", ""),
            (1.00, "#00441b", "Tall canopy"),
        ],
    },
    "hillshade": {
        "name": "Grayscale (Hillshade)",
        "stops": [
            (0.00, "#141414", "Shadow"),
            (0.25, "#4d4d4d", ""),
            (0.50, "#888888", ""),
            (0.75, "#c4c4c4", ""),
            (1.00, "#f7f7f7", "Illuminated"),
        ],
    },
    "penetration": {
        "name": "Canopy Penetration",
        "stops": [
            (0.00, "#313695", "Low"),
            (0.20, "#4575b4", ""),
            (0.40, "#74add1", ""),
            (0.60, "#fee090", ""),
            (0.80, "#f46d43", ""),
            (1.00, "#a50026", "High"),
        ],
    },
    "intensity": {
        "name": "Greys (Intensity)",
        "stops": [
            (0.00, "#000000", "Low"),
            (0.25, "#404040", ""),
            (0.50, "#808080", ""),
            (0.75, "#bfbfbf", ""),
            (1.00, "#ffffff", "High"),
        ],
    },
    "coverage": {
        "name": "Blues (Coverage)",
        "stops": [
            (0.00, "#f7fbff", "Low"),
            (0.20, "#cfe1f2", ""),
            (0.40, "#93c4de", ""),
            (0.60, "#4a97c9", ""),
            (0.80, "#1764ab", ""),
            (1.00, "#08306b", "High"),
        ],
    },
    "slope": {
        "name": "YlOrRd (Slope)",
        "stops": [
            (0.00, "#ffffd4", "Flat"),
            (0.20, "#fed976", ""),
            (0.40, "#feb24c", ""),
            (0.60, "#fd8d3c", ""),
            (0.80, "#e31a1c", ""),
            (1.00, "#800026", "Steep"),
        ],
    },
    "aspect": {
        "name": "Compass (Aspect)",
        "stops": [
            (0.00, "#3182bd", "N (0°)"),
            (0.125, "#31a354", "NE (45°)"),
            (0.25, "#a1d99b", "E (90°)"),
            (0.375, "#fee08b", "SE (135°)"),
            (0.50, "#f46d43", "S (180°)"),
            (0.625, "#d73027", "SW (225°)"),
            (0.75, "#9e9ac8", "W (270°)"),
            (0.875, "#6baed6", "NW (315°)"),
            (1.00, "#3182bd", "N (360°)"),
        ],
    },
    "tri": {
        "name": "Oranges",
        "stretch": (0.0, 98.0),
        "stops": [
            (0.00, "#fff5eb", "Min"),
            (0.20, "#fdd8b3", ""),
            (0.40, "#fda761", ""),
            (0.60, "#f3701b", ""),
            (0.80, "#c44001", ""),
            (1.00, "#7f2704", "Max"),
        ],
    },
    "twi": {
        "name": "RdBu",
        "stops": [
            (0.00, "#67001f", "Dry"),
            (0.20, "#d7191c", ""),
            (0.40, "#fdae61", ""),
            (0.60, "#abd9e9", ""),
            (0.80, "#2166ac", ""),
            (1.00, "#053061", "Wet"),
        ],
    },
    "diverging": {
        "name": "RdBu (Diverging)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#2166ac", "Min"),
            (0.25, "#67a9cf", ""),
            (0.50, "#f7f7f7", "0"),
            (0.75, "#ef8a62", ""),
            (1.00, "#b2182b", "Max"),
        ],
    },
    "vertical": {
        "name": "Viridis",
        "stops": [
            (0.00, "#440154", "Low"),
            (0.20, "#3b528b", ""),
            (0.40, "#21918c", ""),
            (0.60, "#5ec962", ""),
            (0.80, "#b8de29", ""),
            (1.00, "#fde725", "High"),
        ],
    },
    "gaps": {
        # Explicit-spec only: no filename pattern selects it (see PATTERNS).
        "name": "Greens",
        "stops": [
            (0.00, "#f7fcf5", "Min"),
            (0.20, "#d9f0d3", ""),
            (0.40, "#addd8e", ""),
            (0.60, "#78c679", ""),
            (0.80, "#31a354", ""),
            (1.00, "#006d2c", "Max"),
        ],
    },
    "echo_ratio": {
        "name": "YlGnBu (Echo Ratio)",
        "stops": [
            (0.00, "#ffffcc", "Hard surface"),
            (0.20, "#a1dab4", ""),
            (0.40, "#41b6c4", ""),
            (0.60, "#2c7fb8", ""),
            (0.80, "#253494", ""),
            (1.00, "#081d58", "Complex canopy"),
        ],
    },
    "density": {
        "name": "Blues (Density)",
        "stretch": (0.0, 98.0),
        "stops": [
            (0.00, "#f7fbff", "Sparse"),
            (0.20, "#c6dbef", ""),
            (0.40, "#6baed6", ""),
            (0.60, "#3182bd", ""),
            (0.80, "#08519c", ""),
            (1.00, "#08306b", "Dense"),
        ],
    },
    "ground_density": {
        "name": "Greens (Ground)",
        "stops": [
            (0.00, "#f7fcf5", "Few points"),
            (0.20, "#d9f0d3", ""),
            (0.40, "#addd8e", ""),
            (0.60, "#78c679", ""),
            (0.80, "#31a354", ""),
            (1.00, "#006d2c", "Many points"),
        ],
    },
    "ground_std": {
        "name": "OrRd (Z Std)",
        "stops": [
            (0.00, "#fff5eb", "Flat"),
            (0.20, "#fdd8b3", ""),
            (0.40, "#fda761", ""),
            (0.60, "#f3701b", ""),
            (0.80, "#c44001", ""),
            (1.00, "#7f2704", "Rough"),
        ],
    },
    "ndvi": {
        "name": "Vegetation Vigor (NDVI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#a50026", "Bare / Water"),
            (0.18, "#d73027", ""),
            (0.36, "#fdae61", ""),
            (0.52, "#ffffbf", "Sparse"),
            (0.68, "#a6d96a", ""),
            (0.84, "#1a9850", ""),
            (1.00, "#005a32", "Dense vegetation"),
        ],
    },
    "ndmi": {
        "name": "Vegetation Moisture (NDMI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#a63603", "Dry / Stressed"),
            (0.18, "#e6550d", ""),
            (0.36, "#fdae6b", ""),
            (0.50, "#ffffcc", "Moderate"),
            (0.66, "#74c4e8", ""),
            (0.83, "#2171b5", ""),
            (1.00, "#08306b", "High moisture"),
        ],
    },
    "ndre": {
        "name": "Chlorophyll (NDRE / CIre)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#d9b99b", "Low chlorophyll"),
            (0.22, "#f7fcb9", ""),
            (0.45, "#addd8e", ""),
            (0.70, "#41ab5d", ""),
            (0.88, "#1a9850", ""),
            (1.00, "#005a32", "High chlorophyll"),
        ],
    },
    "ndwi": {
        "name": "Open Water (NDWI / MNDWI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#8c510a", "Land"),
            (0.20, "#d8b365", ""),
            (0.40, "#f6e8c3", ""),
            (0.55, "#c7eae5", "Shore / Wet"),
            (0.75, "#41b6c4", ""),
            (0.90, "#1d91c0", ""),
            (1.00, "#081d58", "Open water"),
        ],
    },
    "nbr": {
        "name": "Burn Ratio (NBR / NBR2)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#67001f", "Severe burn"),
            (0.20, "#d73027", ""),
            (0.40, "#fc8d59", ""),
            (0.55, "#fee08b", "Unburned / Bare"),
            (0.75, "#a6d96a", ""),
            (0.90, "#1a9850", ""),
            (1.00, "#006837", "Healthy vegetation"),
        ],
    },
    "bai": {
        "name": "Burned Area (BAI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#f0f0f0", "Unburned"),
            (0.25, "#fed976", ""),
            (0.50, "#fd8d3c", ""),
            (0.75, "#e31a1c", ""),
            (1.00, "#4a0010", "Fresh burn / Ash"),
        ],
    },
    "fwi": {
        "name": "Fire Weather Index (FWI — EFFIS)",
        "stops": [
            (0.000, "#2b83ba", "Very Low (< 5.2)"),
            (0.104, "#abdda4", "Low (5.2 - 11.2)"),
            (0.224, "#ffffbf", "Moderate (11.2 - 21.3)"),
            (0.426, "#fdae61", "High (21.3 - 38.0)"),
            (0.760, "#d7191c", "Very High (38.0 - 50.0)"),
            (1.000, "#67001f", "Extreme (>= 50.0)"),
        ],
    },
    "ndbi": {
        "name": "Built-Up (NDBI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#1b7837", "Vegetation"),
            (0.22, "#a6d96a", ""),
            (0.48, "#f7f7f7", "Neutral"),
            (0.68, "#fdae61", ""),
            (0.86, "#d73027", ""),
            (1.00, "#7f0000", "Built-up / Urban"),
        ],
    },
    "ndsi": {
        "name": "Snow & Ice (NDSI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#7f6346", "No snow"),
            (0.30, "#bdbdbd", ""),
            (0.55, "#9ecae1", ""),
            (0.78, "#4292c6", ""),
            (1.00, "#f0f9ff", "Snow / Ice"),
        ],
    },
    "ndti": {
        "name": "Water Turbidity (NDTI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#08519c", "Clear water"),
            (0.25, "#41b6c4", ""),
            (0.50, "#fed976", ""),
            (0.75, "#d95f0e", ""),
            (1.00, "#7f2704", "High sediment"),
        ],
    },
    "bsi": {
        "name": "Bare Soil (BSI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#1a9850", "Vegetated"),
            (0.25, "#a6d96a", ""),
            (0.50, "#f7f4e8", "Mixed"),
            (0.75, "#dfc27d", ""),
            (1.00, "#7f4311", "Bare soil"),
        ],
    },
    "si": {
        "name": "Salinity / Salt Flats (SI)",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#3b2f2f", "Low salinity"),
            (0.28, "#8c7a6b", ""),
            (0.58, "#d9cbb8", ""),
            (0.82, "#f0ece1", ""),
            (1.00, "#ffffff", "Salt crust"),
        ],
    },
    "clay": {
        "name": "Clay Minerals",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#2b3d54", "Low clay"),
            (0.28, "#6baed6", ""),
            (0.55, "#ffffbf", ""),
            (0.78, "#fdae61", ""),
            (1.00, "#d73027", "High clay"),
        ],
    },
    "iron_oxide": {
        "name": "Iron Oxide / Lithology",
        "stretch": (2.0, 98.0),
        "stops": [
            (0.00, "#37474f", "Low iron"),
            (0.28, "#90a4ae", ""),
            (0.55, "#f4d06f", ""),
            (0.78, "#e67e22", ""),
            (1.00, "#8b1e00", "Iron oxide rich"),
        ],
    },
    "ndgi": {
        "name": "RdYlGn (NDGI)",
        "stops": [
            (0.00, "#d73027", "No vegetation (-0.5)"),
            (0.15, "#fc8d59", ""),
            (0.35, "#fee08b", ""),
            (0.50, "#ffffbf", "Neutral (0.0)"),
            (0.65, "#a6d96a", ""),
            (0.85, "#1a9850", ""),
            (1.00, "#006837", "Vegetation (+0.5)"),
        ],
    },
    "classes": {
        "name": "Classes",
        "discrete": True,
        "stops": [
            (0, "#d7191c", "Class 0"),
            (1, "#fdae61", "Class 1"),
            (2, "#ffffbf", "Class 2"),
            (3, "#a6d96a", "Class 3"),
            (4, "#1a9641", "Class 4"),
            (5, "#4575b4", "Class 5"),
            (6, "#f46d43", "Class 6"),
            (7, "#74add1", "Class 7"),
        ],
    },
    "generic": {
        "name": "Turbo",
        "stops": [
            (0.00, "#30123b", "Min"),
            (0.20, "#4675ed", ""),
            (0.40, "#1bcfd4", ""),
            (0.60, "#61fc6c", ""),
            (0.80, "#d1e834", ""),
            (1.00, "#fda01f", "Max"),
        ],
    },
}

PATTERNS: list[tuple[str, str]] = [
    ("dtm", "dtm"),
    ("dsm", "dsm"),
    ("chm", "chm"),
    ("hillshade", "hillshade"),
    ("canopy_penetration", "penetration"),
    ("intensity", "intensity"),
    ("coverage", "coverage"),
    ("slope", "slope"),
    ("aspect", "aspect"),
    ("tri.tif", "tri"),
    ("roughness.tif", "tri"),
    ("tpi.tif", "diverging"),
    ("curvature.tif", "diverging"),
    ("raster_difference.tif", "diverging"),
    ("point_density", "density"),
    ("twi.tif", "twi"),
    ("vertical_profile", "vertical"),
    ("ndgi", "ndgi"),
    ("echo_ratio", "echo_ratio"),
    ("density.tif", "density"),
    ("ground_density", "ground_density"),
    ("ground_std", "ground_std"),
]


# ---------------------------------------------------------------------------
# Rasters
# ---------------------------------------------------------------------------

def detect_ramp(filename: str) -> str | None:
    name_lower = filename.lower()
    for pattern, ramp_key in PATTERNS:
        if pattern in name_lower:
            return ramp_key
    return None


# Ramps whose min/max are completely fixed by _apply_ramp_clamps, so full-raster
# statistics scanning is unnecessary once a valid pixel is confirmed.
_FIXED_RANGE_RAMPS = frozenset({
    "penetration",
    "hillshade",
    "aspect",
    "echo_ratio",
    "ndgi",
    "fwi",
})


_MIN_RANGE_SPAN = 1e-4


def _format_range_val(val: float, span: float) -> str:
    """Format numeric ramp labels/logs without collapsing small spans or emitting -0.0."""
    clean = 0.0 if abs(val) < 1e-9 else float(val)
    abs_span = abs(span)
    if abs_span < 0.2:
        text = f"{clean:.4f}"
    elif abs_span < 2.0:
        text = f"{clean:.3f}"
    elif abs_span < 10.0:
        text = f"{clean:.2f}"
    else:
        text = f"{clean:.1f}"
    return "0." + text.split(".", 1)[1] if text.startswith("-0.") and float(text) == 0.0 else text


def _valid_band_mask(band, nodata):
    """Boolean mask of finite non-NODATA pixels, resilient to float32 nodata casts."""
    import numpy as np

    finite = np.isfinite(band)
    if nodata is None:
        return finite
    try:
        nodata_f = float(nodata)
    except (TypeError, ValueError):
        return finite
    if not math.isfinite(nodata_f):
        return finite
    mask = finite & (band != nodata_f)
    if np.issubdtype(band.dtype, np.floating):
        nd_cast = band.dtype.type(nodata_f)
        if math.isfinite(float(nd_cast)):
            mask &= band != nd_cast
    elif np.issubdtype(band.dtype, np.integer):
        if nodata_f.is_integer():
            info = np.iinfo(band.dtype)
            nd_int = int(nodata_f)
            if info.min <= nd_int <= info.max:
                mask &= band != nd_int
    return mask


def _has_any_valid_pixel(raster_path: Path, band_index: int = 1) -> bool:
    """Return True as soon as any strip contains a finite non-NODATA pixel."""
    try:
        import numpy as np
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(str(raster_path)) as src:
            if band_index < 1 or band_index > int(src.count):
                return False
            nodata = src.nodata
            nodata_f = None
            if nodata is not None:
                try:
                    nodata_f = float(nodata)
                except (TypeError, ValueError):
                    nodata_f = None
            width, height = int(src.width), int(src.height)
            for start in range(0, height, 1024):
                rows = min(1024, height - start)
                band = src.read(band_index, window=Window(0, start, width, rows))
                if band.size == 0:
                    continue
                raw_lo = float(band.min())
                raw_hi = float(band.max())
                if np.isfinite(raw_lo) and np.isfinite(raw_hi) and (
                    nodata_f is None
                    or not math.isfinite(nodata_f)
                    or raw_lo != nodata_f
                    or raw_hi != nodata_f
                ):
                    if nodata_f is None or not math.isfinite(nodata_f) or (
                        not math.isclose(raw_lo, nodata_f, rel_tol=1e-6, abs_tol=1e-6)
                        and not math.isclose(raw_hi, nodata_f, rel_tol=1e-6, abs_tol=1e-6)
                    ):
                        return True
                if _valid_band_mask(band, nodata).any():
                    return True
        logger.warning(f"No valid data in: {raster_path.name}")
        return False
    except Exception as e:
        logger.error(f"Error reading raster {raster_path.name}: {e}")
        return False


def _read_raster_stats(
    raster_path: Path,
    band_index: int = 1,
) -> tuple[float, float, float | None] | None:
    try:
        import numpy as np
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(str(raster_path)) as src:
            if band_index < 1 or band_index > int(src.count):
                return None
            nodata = src.nodata
            nodata_f = None
            if nodata is not None:
                try:
                    nodata_f = float(nodata)
                except (TypeError, ValueError):
                    nodata_f = None
            width, height = int(src.width), int(src.height)
            lo, hi = np.inf, -np.inf
            for start in range(0, height, 1024):
                rows = min(1024, height - start)
                band = src.read(band_index, window=Window(0, start, width, rows))
                if band.size == 0:
                    continue
                raw_lo = float(band.min())
                raw_hi = float(band.max())
                nd_cast = float(band.dtype.type(nodata_f)) if (
                    nodata_f is not None
                    and math.isfinite(nodata_f)
                    and np.issubdtype(band.dtype, np.floating)
                ) else nodata_f
                no_nodata = (
                    nodata_f is None
                    or not math.isfinite(nodata_f)
                    or (raw_lo > max(nodata_f, nd_cast) or raw_hi < min(nodata_f, nd_cast))
                )
                if np.isfinite(raw_lo) and np.isfinite(raw_hi) and no_nodata:
                    lo = min(lo, raw_lo)
                    hi = max(hi, raw_hi)
                    continue
                valid = band[_valid_band_mask(band, nodata)]
                if valid.size == 0:
                    continue
                lo = min(lo, float(valid.min()))
                hi = max(hi, float(valid.max()))
            if not (np.isfinite(lo) and np.isfinite(hi)):
                logger.warning(f"No valid data in: {raster_path.name}")
                return None
            return float(lo), float(hi), nodata
    except Exception as e:
        logger.error(f"Error reading raster {raster_path.name}: {e}")
        return None


def _read_raster_percentiles(
    raster_path: Path,
    p_lo: float,
    p_hi: float,
    band_index: int = 1,
) -> tuple[float, float, float | None] | None:
    """Bounded-memory robust percentile range for heavy-tailed rasters."""
    try:
        import numpy as np
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(str(raster_path)) as src:
            if band_index < 1 or band_index > int(src.count):
                return None
            nodata = src.nodata
            width, height = int(src.width), int(src.height)
            chunks: list[np.ndarray] = []
            if width * height <= 2_000_000:
                for start in range(0, height, 1024):
                    rows = min(1024, height - start)
                    band = src.read(band_index, window=Window(0, start, width, rows))
                    valid = band[_valid_band_mask(band, nodata)]
                    if valid.size:
                        chunks.append(valid)
            else:
                col_stride = max(1, (width + 65535) // 65536)
                eff_w = max(1, (width + col_stride - 1) // col_stride)
                target_rows = max(32, min(128, 1_000_000 // eff_w))
                rows = np.unique(
                    np.linspace(0, height - 1, min(height, target_rows), dtype=int)
                )
                for r in rows:
                    band = src.read(band_index, window=Window(0, int(r), width, 1))
                    if col_stride > 1:
                        band = band[:, ::col_stride]
                    valid = band[_valid_band_mask(band, nodata)]
                    if valid.size:
                        chunks.append(valid)

        if not chunks:
            return _read_raster_stats(raster_path, band_index=band_index)

        sample = np.concatenate(chunks)
        lo, hi = (float(v) for v in np.percentile(sample, (p_lo, p_hi)))
        if hi - lo < _MIN_RANGE_SPAN:
            for alt_lo, alt_hi in ((0.5, 99.5), (0.1, 99.9)):
                lo, hi = (float(v) for v in np.percentile(sample, (alt_lo, alt_hi)))
                if hi - lo >= _MIN_RANGE_SPAN:
                    break
        if hi - lo < _MIN_RANGE_SPAN:
            lo, hi = float(sample.min()), float(sample.max())
        return lo, hi, nodata
    except Exception as e:
        logger.error(f"Error sampling percentiles for {raster_path.name}: {e}")
        return _read_raster_stats(raster_path, band_index=band_index)


def _sanitize_continuous_range(
    raster_path: Path,
    min_val: float,
    max_val: float,
    *,
    cumulative_cut: bool = False,
    band_index: int = 1,
) -> tuple[float, float] | None:
    """Guard against degenerate, inverted, or near-constant continuous QML ranges."""
    if not (math.isfinite(min_val) and math.isfinite(max_val)):
        full = _read_raster_stats(raster_path, band_index=band_index)
        if full is None:
            return None
        min_val, max_val, _ = full
    if max_val < min_val:
        min_val, max_val = max_val, min_val
    span = max_val - min_val
    min_span = max(_MIN_RANGE_SPAN, 1e-6 * max(abs(min_val), abs(max_val)))
    if span < min_span and cumulative_cut:
        full = _read_raster_stats(raster_path, band_index=band_index)
        if full is not None:
            f_lo, f_hi, _ = full
            if math.isfinite(f_lo) and math.isfinite(f_hi) and (f_hi - f_lo) >= min_span:
                min_val, max_val = f_lo, f_hi
                span = max_val - min_val
    if span < min_span:
        logger.warning(
            "Degenerate raster range in %s (band %d: %.6g..%.6g); "
            "widening symmetrically instead of writing a zero-span ramp.",
            raster_path.name,
            band_index,
            min_val,
            max_val,
        )
        mid = 0.5 * (min_val + max_val)
        pad = 1.0 if min_val == max_val and abs(mid) < 10.0 else max(0.5, 0.05 * abs(mid))
        min_val, max_val = mid - pad, mid + pad
    return min_val, max_val


def _looks_discrete(raster_path: Path) -> bool:
    """Return whether a raster looks categorical: few integer classes in 0..9.

    Used only for generic fallback styling: a small integer set is likely a
    mask or class raster rather than a continuous surface. Streaming with
    early exit: a continuous surface trips the >8-uniques or non-integer
    guard within the first strips (the unique set never grows), so peak
    stays at one strip with the exact same verdict as a full read.
    """
    try:
        import numpy as np
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(str(raster_path)) as src:
            nodata = src.nodata
            width, height = int(src.width), int(src.height)
            seen: set = set()
            for start in range(0, height, 1024):
                rows = min(1024, height - start)
                band = src.read(1, window=Window(0, start, width, rows))
                if nodata is not None:
                    valid = band[(band != nodata) & np.isfinite(band)]
                else:
                    valid = band[np.isfinite(band)]
                if valid.size == 0:
                    continue
                values = np.unique(valid)
                if not np.allclose(values, values.astype(int)):
                    return False
                seen.update(int(v) for v in values.tolist())
                if len(seen) > 8:
                    return False
        if not seen:
            return False
        classes = sorted(seen)
        return 2 <= len(classes) <= 8 and classes[0] >= 0 and classes[-1] < 10
    except Exception:
        return False


def _build_qml(
    raster_path: Path,
    entry: dict,
    min_val: float,
    max_val: float,
    reversed_: bool = False,
    cumulative_cut: bool = False,
) -> str:
    stops = entry["stops"]
    if reversed_:
        stops = [(1.0 - pos, color, label) for pos, color, label in reversed(stops)]
    stops_list = [f"{norm};{color}" for norm, color, _ in stops]
    stops_str = ";".join(stops_list)
    color1 = stops[0][1]
    color2 = stops[-1][1]
    limits_tag = "CumulativeCut" if cumulative_cut else "MinMax"

    span = max_val - min_val
    items_xml = []
    for norm_pos, hex_color, label in stops:
        val = min_val + norm_pos * span
        display = label if label else _format_range_val(val, span)
        items_xml.append(
            f'<item value="{val:.6f}" label="{saxutils.escape(display)}" '
            f'color="{hex_color}" alpha="255"/>'
        )
    items_str = "\n          ".join(items_xml)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Rendering|LayerConfiguration" minScale="1e+08" maxScale="0">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1" classificationMax="{max_val:.6f}" classificationMin="{min_val:.6f}" nodataColor="" useContinuousLegend="1">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>{limits_tag}</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Exact</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <rastershader>
        <colorrampshader minimumValue="{min_val:.6f}" maximumValue="{max_val:.6f}" classificationMode="2" clip="0" colorRampType="INTERPOLATED" labelPrecision="4">
          <colorramp type="gradient" name="{saxutils.escape(entry['name'])}">
            <Option type="Map">
              <Option type="QString" name="color1" value="{color1}"/>
              <Option type="QString" name="color2" value="{color2}"/>
              <Option type="QString" name="stops" value="{stops_str}"/>
            </Option>
            <prop k="color1" v="{color1}"/>
            <prop k="color2" v="{color2}"/>
            <prop k="discrete" v="0"/>
            <prop k="rampType" v="gradient"/>
            <prop k="stops" v="{stops_str}"/>
          </colorramp>
          {items_str}
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
  </pipe>
</qgis>"""


def _build_discrete_qml(raster_path: Path, entry: dict) -> str:
    """Build a paletted QML with one named entry per class.

    QGIS displays the resulting class labels in the layer tree.
    """
    entries_xml = []
    for value, hex_color, label in entry["stops"]:
        entries_xml.append(
            f'      <paletteEntry alpha="255" color="{hex_color}" '
            f'label="{saxutils.escape(label)}" value="{int(value)}"/>'
        )
    entries_str = "\n".join(entries_xml)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Rendering|LayerConfiguration" minScale="1e+08" maxScale="0">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>MinMax</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Exact</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <colorPalette>
{entries_str}
      </colorPalette>
    </rasterrenderer>
  </pipe>
</qgis>"""


def generate_discrete_qml(
    raster_path: str,
    entries,
    name: str,
) -> bool:
    """Write a paletted ``.qml`` with one named entry per class.

    This public helper lets a barrier style dynamic run classes. The node
    declares ``{"self_styled": True}`` so the controller does not overwrite it.
    Return True only when the sidecar is written.
    """
    rpath = Path(raster_path).resolve()
    if not rpath.exists():
        logger.warning(f"Raster not found: {rpath}")
        return False
    if rpath.suffix.lower() not in _RASTER_EXT:
        return False
    entry = {"name": name, "discrete": True, "stops": list(entries)}
    try:
        qml_content = _build_discrete_qml(rpath, entry)
    except Exception as e:  # Styling must never fail the pipeline.
        logger.error(f"Error generating QML for {rpath.name}: {e}")
        return False
    qml_path = rpath.with_suffix(".qml")
    qml_path.write_text(qml_content, encoding="utf-8")
    logger.info(f"QML style: {qml_path.name} ({name}, {len(entry['stops'])} classes)")
    return True


def _apply_ramp_clamps(ramp_key: str | None, min_val: float,
                       max_val: float) -> tuple[float, float]:
    """Catalog-ramp range clamps shared by pixel and VRT styling.

    Custom entries bring their own min/max (applied by the caller, winning).
    """
    if ramp_key == "chm":
        min_val = 0.0
    elif ramp_key == "penetration":
        min_val = 0.0
        max_val = 1.0
    elif ramp_key == "hillshade":
        min_val = 0.0
        max_val = 255.0
    elif ramp_key == "coverage":
        min_val = 0.0
        max_val = max(max_val, 5.0)
    elif ramp_key == "aspect":
        min_val = 0.0
        max_val = 360.0
    elif ramp_key == "vertical":
        min_val = 0.0
    elif ramp_key == "echo_ratio":
        min_val = 0.0
        max_val = 1.0
    elif ramp_key == "fwi":
        min_val = 0.0
        max_val = 50.0
    elif ramp_key == "density":
        min_val = 0.0
        max_val = max(max_val, 1.0)
    elif ramp_key == "ground_density":
        min_val = 0.0
        max_val = max(max_val, 1.0)
    elif ramp_key == "ground_std":
        min_val = 0.0
        max_val = max(max_val, 1.0)
    elif ramp_key == "ndgi":
        min_val = -0.5
        max_val = 0.5
    elif ramp_key == "tri":
        min_val = 0.0
    elif ramp_key == "diverging":
        bound = max(abs(min_val), abs(max_val), 1e-6)
        min_val = -bound
        max_val = bound
    return min_val, max_val


def generate_vrt_qml(vrt_path: str, source_qml_paths: list,
                     ramp_hint: str | None = None) -> bool:
    """Write the ``<vrt>.qml`` of a mosaic VRT from its sources' styles.

    No pixel is read: continuous ramps reuse the catalog entry stretched
    over the UNION of the sources' classification ranges (one scale for the
    whole mosaic, no per-segment cuts), and unanimous palettes are copied
    byte for byte (class semantics are identical by construction). Anything
    heterogeneous returns False so the caller warns instead of styling
    wrong. Return True only when the sidecar is written.
    """
    vpath = Path(vrt_path)
    if vpath.suffix.lower() != ".vrt":
        return False
    qmls = [str(p) for p in source_qml_paths or []]
    if not qmls:
        return False
    palettes = [read_palette_entries(q) for q in qmls]
    if all(p is not None for p in palettes):
        if all(p == palettes[0] for p in palettes[1:]):
            try:
                raw = Path(qmls[0]).read_bytes()
            except OSError:
                return False
            try:
                vpath.with_suffix(".qml").write_bytes(raw)
            except OSError:
                return False
            logger.info(f"QML style: {vpath.name} (shared palette)")
            return True
        return False
    ranges = []
    for qml in qmls:
        parsed = read_ramp_stops(qml)
        if parsed is None:
            return False
        lo, hi, stops = parsed
        colors = tuple(c for _, c, _ in stops)
        values = [v for v, _, _ in stops]
        if values != sorted(values):
            values = sorted(values)
            reversed_ = True
        else:
            reversed_ = False
        ranges.append((lo, hi, colors, reversed_))
    first_colors = ranges[0][2]
    if any(r[2] != first_colors or r[3] != ranges[0][3] for r in ranges[1:]):
        return False
    lo = min(r[0] for r in ranges)
    hi = max(r[1] for r in ranges)
    ramp_key = ramp_hint if ramp_hint in RAMPS else None
    if ramp_key is None:
        ramp_key = detect_ramp(vpath.stem) or DEFAULT_RAMP
    if ramp_key not in RAMPS:
        ramp_key = DEFAULT_RAMP
    entry = RAMPS[ramp_key]
    if lo == hi:
        lo -= 1.0
        hi += 1.0
    lo, hi = _apply_ramp_clamps(ramp_key, lo, hi)
    try:
        content = _build_qml(
            vpath, entry, lo, hi, ranges[0][3])
    except Exception as e:
        logger.error(f"Error generating QML for {vpath.name}: {e}")
        return False
    try:
        vpath.with_suffix(".qml").write_text(content, encoding="utf-8")
    except OSError:
        return False
    logger.info(f"QML style: {vpath.name} ({entry.get('name')}, {lo:.1f}–{hi:.1f})")
    return True


def _build_multiband_qml(
    rgb_bands: tuple[int, int, int],
    band_limits: dict[int, tuple[float, float]],
) -> str:
    """Build a QGIS ``multibandcolor`` QML renderer for RGB/multispectral imagery."""
    r_idx, g_idx, b_idx = rgb_bands

    def _enhance_xml(tag: str, band_idx: int) -> str:
        lo, hi = band_limits[band_idx]
        return (
            f"      <{tag}>\n"
            f"        <minValue>{lo:.6f}</minValue>\n"
            f"        <maxValue>{hi:.6f}</maxValue>\n"
            f"        <algorithm>StretchToMinimumMaximum</algorithm>\n"
            f"      </{tag}>"
        )

    enhancements = "\n".join(
        [
            _enhance_xml("redContrastEnhancement", r_idx),
            _enhance_xml("greenContrastEnhancement", g_idx),
            _enhance_xml("blueContrastEnhancement", b_idx),
        ]
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Rendering|LayerConfiguration" minScale="1e+08" maxScale="0">
  <pipe>
    <rasterrenderer type="multibandcolor" redBand="{r_idx}" greenBand="{g_idx}" blueBand="{b_idx}" opacity="1" alphaBand="-1" nodataColor="">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>CumulativeCut</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Exact</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
{enhancements}
    </rasterrenderer>
  </pipe>
</qgis>"""


def _resolve_rgb_bands(raster_path: Path, count: int) -> tuple[int, int, int]:
    """Resolve 1-based (red, green, blue) indices from imagery metadata or 1/2/3."""
    try:
        from lynceus.processing.imagery import band_map_for_raster

        bmap = band_map_for_raster(raster_path)
        r, g, b = bmap.get("red"), bmap.get("green"), bmap.get("blue")
        if (
            r is not None
            and g is not None
            and b is not None
            and 1 <= r <= count
            and 1 <= g <= count
            and 1 <= b <= count
        ):
            return int(r), int(g), int(b)
    except Exception:
        pass
    return (1, 2, 3)


def generate_multiband_qml(raster_path: str) -> bool:
    """Write a QGIS ``multibandcolor`` ``.qml`` sidecar for >=3-band imagery."""
    import rasterio

    rpath = Path(raster_path).resolve()
    if not rpath.exists() or rpath.suffix.lower() not in _RASTER_EXT:
        return False
    try:
        with rasterio.open(str(rpath)) as src:
            count = int(src.count)
            scales = tuple(src.scales or ())
            offsets = tuple(src.offsets or ())
    except Exception:
        return False
    if count < 3:
        return False

    rgb_bands = _resolve_rgb_bands(rpath, count)
    band_limits: dict[int, tuple[float, float]] = {}
    for band_idx in set(rgb_bands):
        stats = _read_raster_percentiles(rpath, 2.0, 98.0, band_index=band_idx)
        if stats is None:
            return False
        sanitized = _sanitize_continuous_range(
            rpath,
            stats[0],
            stats[1],
            cumulative_cut=True,
            band_index=band_idx,
        )
        if sanitized is None:
            return False
        sc = float(scales[band_idx - 1]) if 1 <= band_idx <= len(scales) else 1.0
        off = float(offsets[band_idx - 1]) if 1 <= band_idx <= len(offsets) else 0.0
        if not math.isfinite(sc) or sc == 0.0:
            sc = 1.0
        if not math.isfinite(off):
            off = 0.0
        s_lo = sanitized[0] * sc + off
        s_hi = sanitized[1] * sc + off
        if s_lo > s_hi:
            s_lo, s_hi = s_hi, s_lo
        band_limits[band_idx] = (s_lo, s_hi)

    qml_content = _build_multiband_qml(rgb_bands, band_limits)
    qml_path = rpath.with_suffix(".qml")
    qml_path.write_text(qml_content, encoding="utf-8")
    r_lo, r_hi = band_limits[rgb_bands[0]]
    g_lo, g_hi = band_limits[rgb_bands[1]]
    b_lo, b_hi = band_limits[rgb_bands[2]]
    logger.info(
        "QML style: %s (RGB bands %d/%d/%d, R=%s..%s G=%s..%s B=%s..%s)",
        qml_path.name,
        rgb_bands[0],
        rgb_bands[1],
        rgb_bands[2],
        _format_range_val(r_lo, r_hi - r_lo),
        _format_range_val(r_hi, r_hi - r_lo),
        _format_range_val(g_lo, g_hi - g_lo),
        _format_range_val(g_hi, g_hi - g_lo),
        _format_range_val(b_lo, b_hi - b_lo),
        _format_range_val(b_hi, b_hi - b_lo),
    )
    return True


def generate_qml(
    raster_path: str,
    ramp_key: str | None = None,
    reversed_: bool = False,
    entry: dict | None = None,
) -> bool:
    """Generate a raster ``<file>.qml`` sidecar.

    ``entry`` is the node-normalized style (``name``/``stops``/``discrete``
    optional) declared by the node; ``ramp_key`` references the core
    catalog (or ``"rgb"`` for multiband true-color styling). Missing styles
    use filename conventions, auto-detect multiband RGB rasters (>=3 bands),
    and fall back to generic continuous or discrete ramps. Return True only
    if written.
    """
    rpath = Path(raster_path).resolve()
    if not rpath.exists():
        logger.warning(f"Raster not found: {rpath}")
        return False
    if rpath.suffix.lower() not in _RASTER_EXT:
        return False

    if (entry is None or not entry) and ramp_key in ("rgb", "generic"):
        if generate_multiband_qml(str(rpath)):
            return True
        if ramp_key == "rgb":
            ramp_key = DEFAULT_RAMP

    if entry is None or not entry:
        if ramp_key is None:
            ramp_key = detect_ramp(rpath.name)
            if not ramp_key and generate_multiband_qml(str(rpath)):
                return True
        if not ramp_key or ramp_key not in RAMPS:
            ramp_key = DEFAULT_RAMP
            if _looks_discrete(rpath):
                ramp_key = "classes"
            logger.info(f"Generic style for: {rpath.name} ({ramp_key})")
        entry = RAMPS[ramp_key]
    else:
        ramp_key = None

    stretch = entry.get("stretch")
    is_discrete = bool(entry.get("discrete"))
    has_explicit_bounds = entry.get("min") is not None and entry.get("max") is not None
    cumulative_cut = isinstance(stretch, (tuple, list)) and len(stretch) == 2

    if is_discrete:
        if not _has_any_valid_pixel(rpath):
            return False
        try:
            qml_content = _build_discrete_qml(rpath, entry)
        except Exception as e:
            logger.error(f"Error generating QML for {rpath.name}: {e}")
            return False
        qml_path = rpath.with_suffix(".qml")
        qml_path.write_text(qml_content, encoding="utf-8")
        logger.info(f"QML style: {qml_path.name} ({entry.get('name', 'discrete')})")
        return True

    if ramp_key in _FIXED_RANGE_RAMPS or has_explicit_bounds:
        if not _has_any_valid_pixel(rpath):
            return False
        min_val, max_val = 0.0, 1.0
    else:
        if cumulative_cut:
            stats = _read_raster_percentiles(rpath, float(stretch[0]), float(stretch[1]))
        else:
            stats = _read_raster_stats(rpath)
        if stats is None:
            return False
        min_val, max_val, _ = stats
        sanitized = _sanitize_continuous_range(
            rpath, min_val, max_val, cumulative_cut=cumulative_cut
        )
        if sanitized is None:
            return False
        min_val, max_val = sanitized

    # The catalog-ramp clamps below apply only to catalog ramps (custom
    # entries bring their own min/max, applied right after and winning).

    min_val, max_val = _apply_ramp_clamps(ramp_key, min_val, max_val)

    if entry.get("min") is not None:
        min_val = float(entry["min"])
    if entry.get("max") is not None:
        max_val = float(entry["max"])

    if not (math.isfinite(min_val) and math.isfinite(max_val)):
        return False
    if max_val <= min_val:
        mid = 0.5 * (min_val + max_val)
        min_val, max_val = mid - 1.0, mid + 1.0

    try:
        qml_content = _build_qml(
            rpath,
            entry,
            min_val,
            max_val,
            reversed_,
            cumulative_cut=cumulative_cut,
        )
    except Exception as e:
        logger.error(f"Error generating QML for {rpath.name}: {e}")
        return False

    qml_path = rpath.with_suffix(".qml")
    qml_path.write_text(qml_content, encoding="utf-8")
    span = max_val - min_val
    logger.info(
        f"QML style: {qml_path.name} ({entry.get('name', ramp_key)}, "
        f"{_format_range_val(min_val, span)}–{_format_range_val(max_val, span)})"
    )
    return True


_PORT_TYPE_RAMPS: dict[str, str] = {"imagery": "rgb"}

_FILENAME_RAMPS: dict[str, str] = {
    "dtm_mosaic.tif": "dtm",
    "dsm_mosaic.tif": "dsm",
    "chm_mosaic.tif": "chm",
    "slope.tif": "slope",
    "aspect.tif": "aspect",
    "hillshade.tif": "hillshade",
    "multidirectional_hillshade.tif": "hillshade",
    "tpi.tif": "diverging",
    "tri.tif": "slope",
    "roughness.tif": "slope",
    "curvature.tif": "diverging",
    "canopy_penetration_mosaic.tif": "penetration",
    "coverage_mosaic.tif": "coverage",
    "intensity_mosaic.tif": "intensity",
}


def ramp_for_port_type(port_type_id: str | None) -> str:
    """Return catalog ramp id matching a typed raster port, or ``generic``."""
    return _PORT_TYPE_RAMPS.get(str(port_type_id or "").strip().lower(), DEFAULT_RAMP)


def style_passthrough_raster(
    out_path: Path,
    *,
    in_path: Path | None = None,
    in_type: str | None = None,
) -> bool:
    """Write or inherit an appropriate ``.qml`` sidecar for a pass-through raster."""
    if in_path is not None:
        ramp = _FILENAME_RAMPS.get(in_path.name.lower())
        if ramp:
            return generate_qml(str(out_path), ramp_key=ramp)
    norm = str(in_type or "").strip().lower()
    if norm in _PORT_TYPE_RAMPS:
        return generate_qml(str(out_path), ramp_key=_PORT_TYPE_RAMPS[norm])
    if in_path is not None:
        src_qml = in_path.with_suffix(".qml")
        if src_qml.is_file():
            try:
                out_path.with_suffix(".qml").write_bytes(src_qml.read_bytes())
                return True
            except OSError:
                pass
    return generate_qml(str(out_path), ramp_key=DEFAULT_RAMP)


# ---------------------------------------------------------------------------
# Vector products.
# ---------------------------------------------------------------------------

def _read_vector_table(path: Path):
    """Read a complete GeoPackage/GeoJSON attribute table without PROJ."""
    from lynceus.processing.vector_table import read_vector_features

    return read_vector_features(path, with_geometry=False)


def _column_stats(features, field: str) -> tuple[float, float, int] | None:
    """Return finite column min/max/count excluding NODATA."""
    import numpy as np

    values = features.columns.get(field)
    if values is None:
        return None
    try:
        vals = values.astype(float)
    except (TypeError, ValueError):
        try:
            vals = np.array([float(v) for v in values], dtype=float)
        except (TypeError, ValueError):
            return None
    valid = vals[np.isfinite(vals) & (vals != VECTOR_NODATA)]
    if valid.size == 0:
        return None
    return float(valid.min()), float(valid.max()), int(valid.size)


def _meta_sidecar(path: Path) -> dict:
    """Read a product's ``<file>.meta.json`` sidecar.

    The producing node declares computed metrics and bookkeeping columns; the
    core consumes them generically without domain-specific column names.
    """
    try:
        import json

        return json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _default_vector_field(
    features,
    planned: list | None = None,
    bk_cols: list | None = None,
) -> str | None:
    """Return the first useful numeric column for generic styling.

    Prefer node-declared metrics, exclude bookkeeping columns and geometry,
    then fall back to the first remaining numeric column.
    """
    excluded = set(BOOKKEEPING_COLS) | set(bk_cols or ())
    numeric_cols = [
        c for c in features.fields
        if c not in excluded and c in features.numeric
    ]
    if planned:
        for c in planned:
            if c in numeric_cols:
                return c
    return numeric_cols[0] if numeric_cols else None


def _generic_classes(features, field: str):
    """5 graduated classes from the real range of the column."""
    stats = _column_stats(features, field)
    if stats is None:
        return None
    vmin, vmax, _ = stats
    if vmax <= vmin:
        vmax = vmin + 1.0
    colors = ["#d73027", "#fc8d59", "#ffffbf", "#a6d96a", "#1a9641"]
    classes = []
    for i in range(5):
        lo = vmin + i * (vmax - vmin) / 5.0
        hi = vmin + (i + 1) * (vmax - vmin) / 5.0
        classes.append((lo, hi, colors[i], f"{lo:.1f} \u2013 {hi:.1f}"))
    return classes


def _vector_geometry_kind(vector_path: str) -> str | None:
    """Layer geometry kind from metadata, without scanning features.

    Returns ``"point"``, ``"line"`` or ``"polygon"`` (None when unknown):
    GPKG declares one type per layer in ``gpkg_geometry_columns``;
    GeoJSON takes the first feature geometry from a bounded head read.
    Unknown kinds keep the legacy fill symbols.
    """
    suffix = Path(vector_path).suffix.lower()
    type_name: str | None = None
    if suffix == ".gpkg":
        from lynceus.processing.gpkg_sqlite import gpkg_geometry_type

        type_name = gpkg_geometry_type(vector_path)
    elif suffix == ".geojson":
        import re

        try:
            with Path(vector_path).open(encoding="utf-8") as handle:
                head = handle.read(131072)
        except OSError:
            return None
        match = re.search(
            r'"geometry"\s*:\s*\{\s*"type"\s*:\s*"(\w+)"', head)
        if match:
            type_name = match.group(1)
    if not type_name:
        return None
    name = type_name.upper()
    if "POINT" in name:
        return "point"
    if "LINE" in name or "CURVE" in name or "STRING" in name:
        return "line"
    if "POLYGON" in name or "SURFACE" in name:
        return "polygon"
    return None


def _symbol_xml(
    index: int,
    color: str,
    geom_kind: str,
    *,
    line_width: float = 0.6,
    marker_size: float = 2.5,
) -> str:
    """One vector symbol for the layer geometry kind."""
    if geom_kind == "point":
        return (
            f'      <symbol alpha="1" force_rhr="0" type="marker" name="{index}">'
            f'<layer pass="0" class="SimpleMarker" locked="0">'
            f'<prop k="color" v="{color}"/>'
            f'<prop k="name" v="circle"/>'
            f'<prop k="size" v="{marker_size:g}"/>'
            f'<prop k="size_unit" v="MM"/>'
            f'<prop k="outline_style" v="no"/>'
            f'<prop k="outline_color" v="#000000"/>'
            f'<prop k="outline_width" v="0"/>'
            f'</layer></symbol>'
        )
    if geom_kind == "line":
        return (
            f'      <symbol alpha="1" force_rhr="0" type="line" name="{index}">'
            f'<layer pass="0" class="SimpleLine" locked="0">'
            f'<prop k="line_color" v="{color}"/>'
            f'<prop k="line_width" v="{line_width:g}"/>'
            f'<prop k="line_width_unit" v="MM"/>'
            f'</layer></symbol>'
        )
    return (
        f'      <symbol alpha="1" force_rhr="0" type="fill" name="{index}">'
        f'<layer pass="0" class="SimpleFill" locked="0">'
        f'<prop k="color" v="{color}"/>'
        # No outline: dense grids moiré in QGIS with thousands of
        # stroked cells (same reason the 2D viewer paints fill-only).
        f'<prop k="outline_style" v="no"/>'
        f'<prop k="outline_color" v="#000000"/>'
        f'<prop k="outline_width" v="0"/>'
        f'</layer></symbol>'
    )


def _hex_to_qgis_rgba(color: str, alpha: int = 255) -> str:
    """Convert ``#RRGGBB`` (or existing ``r,g,b,a``) to QGIS RGBA text."""
    raw = str(color or "").strip()
    if "," in raw:
        return raw
    hex_str = raw.lstrip("#")
    if len(hex_str) == 6:
        try:
            r = int(hex_str[0:2], 16)
            g = int(hex_str[2:4], 16)
            b = int(hex_str[4:6], 16)
            return f"{r},{g},{b},{alpha}"
        except ValueError:
            pass
    return f"51,51,51,{alpha}"


def _build_labeling_xml(labeling: dict | None, geom_kind: str = "line") -> str:
    """Build an optional QGIS ``<labeling>`` block for vector layers."""
    if not isinstance(labeling, dict):
        return ""
    field = str(labeling.get("field") or "").strip()
    if not field:
        return ""
    is_expr = "1" if labeling.get("is_expression") else "0"
    font_family = saxutils.escape(str(labeling.get("font_family") or "Sans Serif"))
    try:
        font_size = float(labeling.get("font_size", 8.0))
    except (TypeError, ValueError):
        font_size = 8.0
    text_color = _hex_to_qgis_rgba(str(labeling.get("color") or "#333333"))
    buffer_draw = "1" if labeling.get("buffer", True) else "0"
    buffer_color = _hex_to_qgis_rgba(str(labeling.get("buffer_color") or "#ffffff"))
    try:
        buffer_size = float(labeling.get("buffer_size", 1.0))
    except (TypeError, ValueError):
        buffer_size = 1.0
    placement_map = {"point": "0", "line": "3", "polygon": "1"}
    placement = str(
        labeling.get("placement_code") or placement_map.get(geom_kind, "2")
    )
    settings_xml = (
        '    <settings calloutType="simple">\n'
        f'      <text-style fieldName="{saxutils.escape(field)}" '
        f'isExpression="{is_expr}" fontFamily="{font_family}" '
        f'fontSize="{font_size:g}" fontSizeUnit="Point" '
        f'textColor="{text_color}" textOpacity="1" namedStyle="Regular">\n'
        f'        <text-buffer bufferDraw="{buffer_draw}" '
        f'bufferSize="{buffer_size:g}" bufferSizeUnits="MM" '
        f'bufferColor="{buffer_color}" bufferOpacity="0.85"/>\n'
        "      </text-style>\n"
        f'      <placement placement="{placement}" lineAnchorPercent="0.5" '
        'repeatDistance="0" repeatDistanceUnits="MM" priority="5" dist="0"/>\n'
        '      <rendering drawLabels="1" obstacle="1" obstacleFactor="1" '
        'scaleVisibility="0"/>\n'
        "    </settings>"
    )
    rule_filter = str(labeling.get("filter") or "").strip()
    if rule_filter:
        desc = saxutils.escape(str(labeling.get("description") or field))
        flt = saxutils.escape(rule_filter, {'"': "&quot;"})
        indented = "\n".join("    " + line for line in settings_xml.splitlines())
        return (
            '  <labeling type="rule-based">\n'
            '    <rules key="{lynceus-rules}">\n'
            f'      <rule description="{desc}" filter="{flt}">\n'
            f"{indented}\n"
            "      </rule>\n"
            "    </rules>\n"
            "  </labeling>"
        )
    return f'  <labeling type="simple">\n{settings_xml}\n  </labeling>'


def _build_vector_qml(
    field: str,
    classes,
    name: str,
    geom_kind: str = "polygon",
    labeling: dict | None = None,
) -> str:
    ranges_xml = []
    symbols_xml = []
    last_idx = len(classes) - 1
    for i, (_lo, _hi, color, label) in enumerate(classes):
        lo_out = math.floor(float(_lo) * 1e6) / 1e6 if i == 0 else float(_lo)
        hi_out = math.ceil(float(_hi) * 1e6) / 1e6 if i == last_idx else float(_hi)
        ranges_xml.append(
            f'        <range symbol="{i}" lower="{lo_out:.6f}" '
            f'upper="{hi_out:.6f}" label="{saxutils.escape(label)}"/>'
        )
        symbols_xml.append(_symbol_xml(i, color, geom_kind))
    ranges_str = "\n".join(ranges_xml)
    symbols_str = "\n".join(symbols_xml)
    color1 = classes[0][2]
    color2 = classes[-1][2]
    labeling_xml = _build_labeling_xml(labeling, geom_kind)
    categories_attr = "Symbology|Labeling" if labeling_xml else "Symbology"
    labeling_block = f"\n{labeling_xml}" if labeling_xml else ""

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<qgis version="3.34.0" styleCategories="{categories_attr}">
  <renderer-v2 type="graduatedSymbol" attr="{saxutils.escape(field)}" graduatedMethod="GraduatedColor">
    <ranges>
{ranges_str}
    </ranges>
    <symbols>
{symbols_str}
    </symbols>
    <colorramp type="gradient" name="{saxutils.escape(name)}">
      <prop k="color1" v="{color1}"/>
      <prop k="color2" v="{color2}"/>
      <prop k="discrete" v="0"/>
      <prop k="rampType" v="gradient"/>
    </colorramp>
    <rotation/>
    <sizescale/>
  </renderer-v2>{labeling_block}
</qgis>"""


def _normalize_category_entry(entry) -> dict | None:
    if isinstance(entry, dict):
        if "value" not in entry or "color" not in entry:
            return None
        return {
            "value": entry["value"],
            "color": str(entry["color"]),
            "label": str(entry.get("label") or entry["value"]),
            "line_width": float(entry.get("line_width", 0.6)),
            "marker_size": float(entry.get("marker_size", 2.5)),
        }
    if isinstance(entry, (tuple, list)) and len(entry) >= 3:
        width = float(entry[3]) if len(entry) >= 4 else 0.6
        return {
            "value": entry[0],
            "color": str(entry[1]),
            "label": str(entry[2]),
            "line_width": width,
            "marker_size": 2.5,
        }
    return None


def _build_categorized_vector_qml(
    field: str,
    categories: list,
    name: str,
    geom_kind: str = "polygon",
    labeling: dict | None = None,
) -> str:
    """Build a QGIS ``categorizedSymbol`` QML with optional ``<labeling>``."""
    cats_xml: list[str] = []
    symbols_xml: list[str] = []
    for raw in categories:
        item = _normalize_category_entry(raw)
        if item is None:
            continue
        idx = len(cats_xml)
        val_str = saxutils.escape(str(item["value"]))
        lbl_str = saxutils.escape(item["label"])
        cats_xml.append(
            f'      <category symbol="{idx}" value="{val_str}" '
            f'label="{lbl_str}" render="true"/>'
        )
        symbols_xml.append(
            _symbol_xml(
                idx,
                item["color"],
                geom_kind,
                line_width=item["line_width"],
                marker_size=item["marker_size"],
            )
        )
    if not cats_xml:
        raise ValueError(f"Categorized QML '{name}' has no valid categories")
    cats_str = "\n".join(cats_xml)
    symbols_str = "\n".join(symbols_xml)
    labeling_xml = _build_labeling_xml(labeling, geom_kind)
    categories_attr = "Symbology|Labeling" if labeling_xml else "Symbology"
    labeling_block = f"\n{labeling_xml}" if labeling_xml else ""

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<qgis version="3.34.0" styleCategories="{categories_attr}">
  <renderer-v2 type="categorizedSymbol" attr="{saxutils.escape(field)}" symbollevels="0" enableorderby="0">
    <categories>
{cats_str}
    </categories>
    <symbols>
{symbols_str}
    </symbols>
    <rotation/>
    <sizescale/>
  </renderer-v2>{labeling_block}
</qgis>"""


def style_categorized_vector_file(
    vector_path: str,
    field: str,
    categories: list,
    name: str | None = None,
    *,
    labeling: dict | None = None,
) -> bool:
    """Generate a categorized vector ``.qml`` with optional labeling."""
    vpath = Path(vector_path).resolve()
    if not vpath.exists():
        logger.warning(f"Vector file not found: {vpath}")
        return False
    if vpath.suffix.lower() not in _VECTOR_EXT:
        return False
    if not field or not categories:
        return False
    geom_kind = _vector_geometry_kind(str(vpath)) or "polygon"
    style_name = name or f"{vpath.stem} \u2014 {field}"
    try:
        qml_content = _build_categorized_vector_qml(
            field, categories, style_name, geom_kind, labeling=labeling
        )
    except Exception as exc:
        logger.error(f"Error generating categorized QML for {vpath.name}: {exc}")
        return False
    qml_path = vpath.with_suffix(".qml")
    qml_path.write_text(qml_content, encoding="utf-8")
    logger.info(f"Categorized vector QML style: {qml_path.name} (field={field})")
    return True


def style_vector_file(
    vector_path: str,
    field: str | None = None,
    classes: list | None = None,
    name: str | None = None,
    *,
    labeling: dict | None = None,
) -> bool:
    """Generate a node-curated or generic graduated vector ``.qml``.

    ``field``, ``classes``, and ``name`` may come from the node. Missing
    classes are computed from the selected field's real range. ``field``
    is required when ``classes`` is given (caught early instead of
    failing inside the XML builder). Symbol types follow the layer
    geometry (marker/line/fill); unknown kinds keep legacy fills.
    """
    vpath = Path(vector_path).resolve()
    if not vpath.exists():
        logger.warning(f"Vector file not found: {vpath}")
        return False
    if vpath.suffix.lower() not in _VECTOR_EXT:
        return False
    if classes is not None and field is None:
        logger.warning(f"Vector style for {vpath.name} needs a field with classes")
        return False
    geom_kind = _vector_geometry_kind(str(vpath)) or "polygon"

    stem = vpath.stem
    style_name = (name or f"{stem} \u2014 {field}") if field else stem

    if classes is None:
        try:
            features = _read_vector_table(vpath)
        except Exception as exc:
            logger.warning(f"Cannot read {vpath.name}: {exc}")
            return False
        if field is None:
            meta = _meta_sidecar(vpath)
            field = _default_vector_field(
                features,
                planned=meta.get("metrics_computed"),
                bk_cols=meta.get("bookkeeping_cols"),
            )
            if field is None:
                return False
        classes = _generic_classes(features, field)
        if classes is None:
            return False
        style_name = (name or f"{stem} \u2014 {field}") if field else stem

    try:
        qml_content = _build_vector_qml(
            field, classes, style_name, geom_kind, labeling=labeling
        )
    except Exception as e:
        logger.error(f"Error generating vector QML for {vpath.name}: {e}")
        return False

    qml_path = vpath.with_suffix(".qml")
    qml_path.write_text(qml_content, encoding="utf-8")
    logger.info(f"Vector QML style: {qml_path.name} (field={field})")
    return True


# ---------------------------------------------------------------------------
# Per-run orchestration
# ---------------------------------------------------------------------------

# Public alias of the private extension set (used by viewers/tests).
VECTOR_EXT = _VECTOR_EXT


def generate_for_file(path: str, spec=None) -> bool:
    """Generates the ``.qml`` of a product according to its type.

    ``spec`` is what the node declares: a core catalog ramp id (raster), a
    field name (vector) or a self-contained ``dict``:
    ``{"ramp": <id>, "reversed": bool}`` / ``{"stops": [...], "discrete":
    bool, "name": ..., "min": ..., "max": ...}`` for rasters and
    ``{"field": ..., "classes": [...], "name": ...}`` for vectors. Without a
    spec it resolves by convention from the file name and, for rasters without
    a known ramp, falls back to the generic one.
    """
    ext = Path(path).suffix.lower()

    if isinstance(spec, dict) and spec.get("self_styled"):
        # The node writes its own .qml in its barrier (run-dependent classes,
        # e.g. Height Strata): the engine neither generates nor overwrites.
        return False

    if isinstance(spec, dict):
        if "ramp" in spec:
            ramp_raw = spec["ramp"]
            ramp_key = (
                ramp_raw if (ramp_raw in RAMPS or ramp_raw == "rgb") else None
            )
            return generate_qml(
                path,
                ramp_key=ramp_key,
                reversed_=bool(spec.get("reversed")),
            )
        if "stops" in spec or "discrete" in spec:
            entry = {
                "name": str(spec.get("name") or Path(path).stem),
                "stops": spec["stops"],
                "discrete": bool(spec.get("discrete", False)),
            }
            if spec.get("min") is not None:
                entry["min"] = spec["min"]
            if spec.get("max") is not None:
                entry["max"] = spec["max"]
            return generate_qml(path, entry=entry)
        if "field" in spec:
            if "categories" in spec or spec.get("type") == "categorized":
                return style_categorized_vector_file(
                    path,
                    field=spec["field"],
                    categories=spec.get("categories") or [],
                    name=spec.get("name"),
                    labeling=spec.get("labeling"),
                )
            return style_vector_file(
                path,
                field=spec["field"],
                classes=spec.get("classes"),
                name=spec.get("name"),
                labeling=spec.get("labeling"),
            )
        return False

    if ext in _RASTER_EXT:
        ramp = (
            spec
            if isinstance(spec, str) and (spec in RAMPS or spec == "rgb")
            else None
        )
        return generate_qml(path, ramp_key=ramp)
    if ext in _VECTOR_EXT:
        field = spec if isinstance(spec, str) else None
        return style_vector_file(path, field=field)
    return False


def read_ramp_stops(qml_path: str) -> tuple[float, float, list] | None:
    """Reads a continuous ``singlebandpseudocolor`` ramp from a ``.qml``.

    Returns ``(minimum, maximum, [(value, color, label), ...])`` — the same
    mapping QGIS renders (linear interpolation between item values, edge
    colors outside, per ``clip="0"``). None if the qml does not exist, is
    not continuous or cannot be parsed (pure domain, no Qt). This is the
    base the 2D viewer shares with QGIS so previews stop looking like a
    different product.
    """
    try:
        import xml.etree.ElementTree as ET

        root = ET.parse(qml_path).getroot()
    except (ET.ParseError, OSError, ValueError):
        return None
    renderer = root.find(".//rasterrenderer[@type='singlebandpseudocolor']")
    if renderer is None:
        return None
    try:
        minimum = float(renderer.get("classificationMin"))
        maximum = float(renderer.get("classificationMax"))
    except (TypeError, ValueError):
        return None
    stops = []
    for el in root.iter("item"):
        try:
            stops.append(
                (float(el.get("value")), str(el.get("color")),
                 str(el.get("label") or ""))
            )
        except (TypeError, ValueError):
            continue
    if not stops or not all(
        stops[i][0] <= stops[i + 1][0] for i in range(len(stops) - 1)
    ):
        return None
    return minimum, maximum, stops


def read_palette_entries(qml_path: str) -> list[tuple[int, str, str]] | None:
    """Reads the ``<paletteEntry>`` entries of a generated paletted ``.qml``.

    Returns ``(value, color, label)`` per class — the same source of truth as
    QGIS and the app 2D viewer, with the styles each node declared. None if the
    qml does not exist, is not paletted or cannot be parsed (pure domain,
    no Qt).
    """
    try:
        import xml.etree.ElementTree as ET

        root = ET.parse(qml_path).getroot()
    except (ET.ParseError, OSError, ValueError):
        return None
    if root.find(".//renderer-paletted") is None and root.find(
        ".//rasterrenderer[@type='paletted']"
    ) is None:
        # The hyphenated tag only exists in foreign QMLs; ours uses
        # rasterrenderer type='paletted'. Both accepted here.
        return None
    entries = []
    for el in root.iter("paletteEntry"):
        try:
            entries.append(
                (int(el.get("value")), str(el.get("color")), str(el.get("label") or ""))
            )
        except (TypeError, ValueError):
            continue
    return entries or None


def read_multiband_stretch(
    qml_path: str,
) -> tuple[tuple[int, int, int], dict[int, tuple[float, float]]] | None:
    """Read RGB band indices and contrast limits from a ``multibandcolor`` ``.qml``.

    Returns ``((r_band, g_band, b_band), {band_idx: (min_val, max_val)})``
    or ``None`` if the file is missing, invalid, or not multiband.
    """
    try:
        import xml.etree.ElementTree as ET

        root = ET.parse(qml_path).getroot()
    except (ET.ParseError, OSError, ValueError):
        return None
    renderer = root.find(".//rasterrenderer[@type='multibandcolor']")
    if renderer is None:
        return None
    try:
        r_band = int(renderer.get("redBand") or 1)
        g_band = int(renderer.get("greenBand") or 2)
        b_band = int(renderer.get("blueBand") or 3)
    except (TypeError, ValueError):
        return None
    limits: dict[int, tuple[float, float]] = {}
    for tag, band_idx in (
        ("redContrastEnhancement", r_band),
        ("greenContrastEnhancement", g_band),
        ("blueContrastEnhancement", b_band),
    ):
        el = renderer.find(tag)
        if el is None:
            return None
        try:
            lo = float(el.findtext("minValue") or "")
            hi = float(el.findtext("maxValue") or "")
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        limits[band_idx] = (lo, hi)
    return (r_band, g_band, b_band), limits


def _style_one_target(value: str, spec) -> bool:
    try:
        return bool(generate_for_file(value, spec))
    except Exception as exc:  # styling never breaks the run
        logger.warning("QML skip %s: %s", Path(value).name, exc)
        return False


_NON_PATH_PAYLOAD_KEYS = frozenset({
    "display_name",
    "kind",
    "node",
    "index",
    "label",
    "name",
    "title",
    "description",
})


def style_outputs(outputs: dict, qml_specs: dict[str, dict]) -> int:
    """Generates the ``.qml`` files for the primary products of a run.

    ``outputs`` is the payload dict {iid: payload}; ``qml_specs`` is
    {iid: PROCESSING_SPECS["qml"]} (basename -> spec mapping) resolved with
    ``discover_node_capabilities``. Only string-valued payload entries with
    a raster/vector extension are considered (one primary ``.qml`` per
    product; tile lists and metadata never styled). Duplicate output paths
    are deduplicated and styled in parallel across multiple products. Returns
    how many ``.qml`` files were written. Best-effort: never raises.
    """
    targets: list[tuple[str, object]] = []
    seen: set[str] = set()
    for iid, payload in outputs.items():
        if not isinstance(payload, dict):
            continue
        spec_table = qml_specs.get(iid) or {}
        for attr, value in payload.items():
            if attr in _NON_PATH_PAYLOAD_KEYS:
                continue
            if not isinstance(value, str) or not value:
                continue
            ext = Path(value).suffix.lower()
            if ext not in _RASTER_EXT and ext not in _VECTOR_EXT:
                continue
            try:
                key = str(Path(value).resolve())
            except OSError:
                key = value
            if key in seen:
                continue
            seen.add(key)
            spec = spec_table.get(Path(value).name)
            targets.append((value, spec))

    if not targets:
        return 0
    if len(targets) == 1:
        val, spec = targets[0]
        return 1 if _style_one_target(val, spec) else 0

    workers = min(4, len(targets), os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda item: _style_one_target(*item), targets))
    return sum(1 for ok in results if ok)