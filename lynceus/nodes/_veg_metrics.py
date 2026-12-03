# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Vegetation-specific metric adapters over ``lynceus.processing.spatial_stats``.

Generic spatial, datum, and histogram primitives live in
``lynceus.processing.spatial_stats`` and are re-exported here for backward
compatibility with vegetation and forestry callers. Only canopy-specific
formulas (``canopy_bin``, ``effective_lai``) are defined in this module.
"""

from __future__ import annotations

import numpy as np

from lynceus.processing.spatial_stats import (
    DEFAULT_IDW_NEIGHBORS as GROUND_IDW_NEIGHBORS,
    DEFAULT_IDW_RADIUS_M as DEFAULT_GROUND_RADIUS_M,
    DEFAULT_IDW_SAMPLE_MAX as GROUND_SAMPLE_MAX,
    bin_values as height_bins,
    grid_alignment as chm_grid_alignment,
    ground_reference_label as ground_reference_label,
    hist_bins as hist_bins,
    interpolate_idw_2d as interpolate_ground_reference,
    percentile_from_hist as percentile_from_hist,
    quantile_skewness as quantile_skewness,
    require_projected_crs as require_projected_crs,
    resolve_ground_datum as ground_reference,
    shannon_entropy as fhd_from_hist,
    strata_entropy as shannon_strata,
)

DEFAULT_MAX_HEIGHT_M = 60
DEFAULT_LAI_MAX = 8.0
HIST_MAX_M = float(DEFAULT_MAX_HEIGHT_M)

__all__ = [
    "DEFAULT_GROUND_RADIUS_M",
    "DEFAULT_LAI_MAX",
    "DEFAULT_MAX_HEIGHT_M",
    "GROUND_IDW_NEIGHBORS",
    "GROUND_SAMPLE_MAX",
    "HIST_MAX_M",
    "canopy_bin",
    "chm_grid_alignment",
    "effective_lai",
    "fhd_from_hist",
    "ground_reference",
    "ground_reference_label",
    "height_bins",
    "hist_bins",
    "interpolate_ground_reference",
    "percentile_from_hist",
    "quantile_skewness",
    "require_projected_crs",
    "shannon_strata",
]


def canopy_bin(canopy_threshold_m: float, max_height_m: float) -> int:
    """Histogram bin used by point canopy cover."""
    last = hist_bins(max_height_m) - 1
    return min(max(int(np.floor(float(canopy_threshold_m))), 0), last)


def effective_lai(cover, k: float, lai_max: float):
    """Effective LAI from canopy cover plus a saturation mask."""
    cover = np.asarray(cover, dtype=np.float64)
    gap = np.clip(1.0 - cover, 1e-12, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = -np.log(gap) / max(float(k), 1e-12)
    lai = np.minimum(raw, float(lai_max))
    saturated = raw > float(lai_max)
    closed = cover <= 0.0
    lai = np.where(closed, 0.0, lai)
    saturated = np.where(closed, False, saturated)
    return lai, saturated
