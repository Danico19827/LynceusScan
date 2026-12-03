# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Classify Noise (SOR / ROR outlier detection).

Statistical outlier detection on the local neighborhood:

- ``sor`` (Statistical Outlier Removal): points whose mean distance to their
  k nearest neighbors exceeds ``mean + multiplier * std`` are flagged.
  Isolated clouds far from the surface (birds, sensor artifacts) are the
  classic case -> tag class 18 (high noise).
- ``ror`` (Radius Outlier Removal): points with fewer than ``min_points``
  neighbors within ``radius`` meters are flagged -> isolated low points
  under the terrain (drop artifacts) -> tag class 7 (low point).
"""

from __future__ import annotations

from lynceus.nodes._point_source import NOISE_HIGH_CLASS, NOISE_LOW_CLASS, run_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.class_noise"
NODE_NAME = "Classify Noise"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Classify Noise</b> -- Remove or Tag Stray Points<br><br>"
    "Detects isolated outlier points floating above or below real surfaces "
    "(birds, clouds, water reflections, or sensor glitches) using local "
    "3D point spacing.<br><br>"
    "<b>How it works:</b> Pick <i>Statistical Outlier Removal (SOR)</i> to "
    "catch scattered high noise using average neighbor distance, or <i>Radius "
    "Outlier Removal (ROR)</i> to catch lonely isolated points with too few "
    "neighbors nearby. By default, outliers are safely tagged rather than "
    "deleted.<br><br>"
    "<b>Tips:</b> Run SOR before <i>Classify Ground</i> so stray low points "
    "do not distort the terrain surface. Inspect tagged noise in the 3D viewer "
    "before switching Action to delete or wiring into <i>Filter by "
    "Classification</i>."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_class_noise",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_noise",
    "output_globs": ("clean_noise/**/*.laz",),
    # k-NN builds a cKDTree + a full n×(k+1) distance matrix over the whole
    # tile: several full-size temporaries beyond the base record array.
    "tile_weight_factor": 3.0,
    "config_schema": {
        "method": {
            "type": "str",
            "default": "sor",
            "label": "Detection method",
            "options": [
                ("Statistical outlier removal (SOR)", "sor"),
                ("Radius outlier removal (ROR)", "ror"),
            ],
            "option_hints": {
                "sor": "Flags points much farther from their nearest neighbors than the block average -- great general denoiser for birds and scattered air noise.",
                "ror": "Flags isolated points that have fewer than the required neighbors inside a fixed sphere -- ideal for sparse deep low-point spikes.",
            },
            "description": "Algorithm used to identify isolated points that do not belong to any surface.",
            "impact": "Use SOR as your everyday noise detector; chain a second Classify Noise node with ROR if isolated under-ground spikes remain.",
            "group": "Algorithm",
        },
        "sor_points": {
            "type": "int",
            "default": 6,
            "minimum": 2,
            "maximum": 100,
            "label": "Neighbors to inspect (k)",
            "description": "Number of nearest neighbor points checked around every point.",
            "impact": "Higher counts (8-15) resist uneven point spacing better, while lower counts (4-6) catch small floating clusters.",
            "group": "SOR Settings",
            "visible_when": {"method": "sor"},
        },
        "sor_multiplier": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.1,
            "maximum": 20.0,
            "label": "Deviation threshold (sigma)",
            "description": "Strictness multiplier controlling how far a point can sit from its neighbors before being flagged.",
            "impact": "Lower values (1.5-2.5) clean more aggressively; higher values (3.0-4.0) flag only extreme clear outliers without touching sparse treetops.",
            "group": "SOR Settings",
            "visible_when": {"method": "sor"},
        },
        "ror_radius_m": {
            "type": "float",
            "default": 5.0,
            "minimum": 0.1,
            "maximum": 100.0,
            "label": "Search radius (m)",
            "description": "3D sphere radius in meters within which neighbors must exist.",
            "impact": "Scale to roughly 3-5 times your typical point spacing; too small flags real sparse foliage, too large misses clustered outliers.",
            "group": "ROR Settings",
            "visible_when": {"method": "ror"},
        },
        "ror_min_points": {
            "type": "int",
            "default": 3,
            "minimum": 1,
            "maximum": 100,
            "label": "Minimum neighbors inside radius",
            "description": "Minimum nearby points required inside the sphere for a point to stay clean.",
            "impact": "Raise to 4-8 to clean small tight noise clumps floating beneath the terrain.",
            "group": "ROR Settings",
            "visible_when": {"method": "ror"},
        },
        "action": {
            "type": "str",
            "default": "classify",
            "label": "Action on detected noise",
            "options": [
                ("Tag with noise class (safe, reversible)", "classify"),
                ("Delete detected points permanently", "remove"),
            ],
            "option_hints": {
                "classify": "Assigns a noise classification ID while keeping every point in the file so you can inspect results safely.",
                "remove": "Deletes detected outlier points immediately from the output stream to shrink downstream work.",
            },
            "description": "Whether detected noise points are only tagged or removed right away.",
            "impact": "Keeping points tagged lets you review in the 3D viewer first and remove them later with Filter by Classification.",
            "group": "Behavior",
        },
        "protect_ground": {
            "type": "bool",
            "default": True,
            "label": "Protect existing ground (class 2)",
            "description": "Prevents already-classified ground points (class 2) from being retagged as noise.",
            "impact": "Leave enabled when cleaning classified clouds so steep sparse banks or road edges are not accidentally flagged as noise.",
            "group": "Behavior",
            "visible_when": {"action": "classify"},
        },
        "noise_class": {
            "type": "int",
            "default": 18,
            "minimum": 0,
            "maximum": 31,
            "label": "Assigned noise class ID",
            "description": "ASPRS classification number written onto flagged outlier points.",
            "impact": "ASPRS standard uses class 18 for high noise (typical SOR) and class 7 for low isolated noise (typical ROR).",
            "group": "Output",
            "advanced": True,
            "visible_when": {"action": "classify"},
        },
    },
}




def tile_class_noise(tile: dict, ctx: dict) -> dict:
    """Flag statistical/radius outliers on the local neighborhood."""
    import numpy as np
    from scipy.spatial import cKDTree

    def mask_fn(record) -> np.ndarray:
        # Rebase to the local centroid before the float32 cast: raw UTM
        # coordinates in the millions quantize to ~0.5 m in float32, which
        # collapses real point spacing. The offset keeps sub-millimeter
        # precision at half the tree bandwidth. Workers stay
        # single-threaded on purpose (the pool already sizes processes
        # to CPUs; inner threads would oversubscribe).
        coords = np.column_stack(
            (
                np.asarray(record.x, dtype=np.float64),
                np.asarray(record.y, dtype=np.float64),
                np.asarray(record.z, dtype=np.float64),
            )
        )
        n = len(coords)
        if n <= 1:
            # Neighborhood statistics are undefined for a lone point;
            # keep it conservatively instead of flagging on self-count.
            return np.ones(n, dtype=bool)
        points = (coords - coords.mean(axis=0)).astype(np.float32)
        method = ctx.get("method", "sor")
        if method == "sor":
            k = min(int(ctx.get("sor_points", 6)), max(n - 1, 1))
            neighbors = cKDTree(points, leafsize=32).query(points, k=k + 1)[0]
            mean = neighbors[:, 1:].mean(axis=1)
            multiplier = float(ctx.get("sor_multiplier", 3.0))
            threshold = mean.mean() + multiplier * mean.std()
            return mean <= threshold
        radius = float(ctx.get("ror_radius_m", 5.0))
        min_k = int(ctx.get("ror_min_points", 3))
        # A point has >= min_k neighbors within the radius iff its
        # (min_k-1)-th nearest distance (self included at 0) is within
        # it: an early-exit kNN threshold, equivalent to counting every
        # neighbor in the radius. Radius counting explodes at modern
        # densities (~21k neighbors per point at 278 pts/m2 with r=5 m).
        if min_k <= 1:
            return np.ones(n, dtype=bool)
        if min_k > n:
            return np.zeros(n, dtype=bool)
        dists = cKDTree(points, leafsize=32).query(points, k=min_k)[0]
        return dists[:, min_k - 1] <= radius

    default_class = (
        NOISE_HIGH_CLASS if ctx.get("method", "sor") == "sor" else NOISE_LOW_CLASS
    )
    return run_clean(
        tile, ctx, NODE_ID, "clean_noise", mask_fn,
        cls_value=int(ctx.get("noise_class", default_class)),
        protect_ground=bool(ctx.get("protect_ground", True)),
    )