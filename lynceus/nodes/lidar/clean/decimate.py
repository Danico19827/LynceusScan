# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Decimate point cloud.

Reduces the point density of every tile, pruning datasets for a first
exploration or for grids coarser than the source density. Output is a
thinned stream (points are physically removed): downstream nodes
(DTM/DSM/...) keep working on the decimated cloud.

Modes: ``ratio`` keeps roughly the requested percentage (quantized to a
1-in-k stride, so 30% keeps 1/3); ``adaptive`` picks k per tile to land
near ``target_points``. Tiles already at or below target pass through; a
single point is always kept so the stream never empties.

The decimation is deterministic: ``nth`` keeps every k-th point in file
order and ``random`` samples a seed-per-tile subset with the same count,
so re-runs replicate the exact same output on every machine.
"""

from __future__ import annotations

from lynceus.nodes._point_source import run_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.decimate"
NODE_NAME = "Decimate"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Decimate</b> -- Point Cloud Thinning<br><br>"
    "Reduces point density cleanly to speed up testing or match the needs of "
    "ultra-dense surveys (such as drone LiDAR) without altering coordinates.<br><br>"
    "<b>How it works:</b> Keeps either a fixed percentage of points (<i>Fixed "
    "percentage</i> mode) or caps very dense blocks at a target point count "
    "(<i>Cap points per block</i> mode), leaving sparser blocks untouched.<br><br>"
    "<b>Tips:</b> Great for quickly prototyping long pipelines at 10-25%, then "
    "bypassing or raising back to 100% for final production exports. Key points "
    "remain deterministic across re-runs."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_decimate",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "decimated",
    "output_globs": ("decimated/**/*.laz",),
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "ratio",
            "label": "Thinning mode",
            "options": [
                ("Keep fixed percentage (%)", "ratio"),
                ("Cap max points per block (adaptive)", "adaptive"),
            ],
            "option_hints": {
                "ratio": "Keeps roughly the chosen percentage across the whole cloud -- predictable and straightforward.",
                "adaptive": "Thins only dense areas above the cap while leaving sparse blocks untouched -- great when flight overlap doubles point density.",
            },
            "description": "Rule used to decide how many points to retain in each block.",
            "impact": "Percentage thins uniformly everywhere; Adaptive evens out overly dense UAV or overlap hotspots.",
            "group": "Sampling",
        },
        "sampling_ratio": {
            "type": "float",
            "default": 25.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Points to keep (%)",
            "description": "Approximate percentage of points retained in percentage mode.",
            "impact": "50% halves the dataset; 25% keeps 1 in 4 points; 10% keeps 1 in 10. Higher values keep more surface detail.",
            "group": "Sampling",
            "visible_when": {"mode": "ratio"},
        },
        "target_points": {
            "type": "int",
            "default": 500000,
            "minimum": 1,
            "maximum": 100000000,
            "label": "Target points per block",
            "description": "Desired point limit per block when using adaptive thinning.",
            "impact": "Blocks with fewer points keep 100% of their data; denser blocks trim down smoothly toward this ceiling.",
            "group": "Sampling",
            "visible_when": {"mode": "adaptive"},
        },
        "strategy": {
            "type": "str",
            "default": "nth",
            "label": "Point picking pattern",
            "options": [
                ("Every Nth point in file order (fast)", "nth"),
                ("Uniform random sample per block", "random"),
            ],
            "option_hints": {
                "nth": "Fastest and uses minimal memory; keeps every Nth point in scan order.",
                "random": "Picks a reproducible random subset per block to eliminate regular scan-line stripes.",
            },
            "description": "How individual points are chosen when reducing density.",
            "impact": "Switch to Random if Every Nth point leaves subtle striped moire patterns in regularly gridded point clouds.",
            "group": "Strategy",
            "advanced": True,
        },
    },
}




_SEED_CACHE: dict[str, int] = {}


def _stable_seed(tile_id: str) -> int:
    import hashlib

    key = str(tile_id)
    seed = _SEED_CACHE.get(key)
    if seed is None:
        seed = int(hashlib.sha1(key.encode()).hexdigest()[:12], 16)
        if len(_SEED_CACHE) < 4096:
            _SEED_CACHE[key] = seed
    return seed


def _keep_mask(record, ctx: dict):
    """Boolean keep mask (True = point is retained)."""
    import numpy as np

    n = len(record)
    if n <= 1:
        return np.ones(n, dtype=bool)

    mode = ctx.get("mode", "ratio")
    if mode == "adaptive":
        target = int(ctx.get("target_points", 0) or 0)
        step = 1 if target <= 0 else max(1, -(-n // target))
    else:
        ratio = float(ctx.get("sampling_ratio", 25.0) or 0.0)
        ratio = max(0.0, min(ratio, 100.0))
        if ratio >= 100.0:
            return np.ones(n, dtype=bool)
        step = max(2, int(round(100.0 / ratio))) if ratio > 0 else n + 1

    if step <= 1:
        return np.ones(n, dtype=bool)

    keep = np.zeros(n, dtype=bool)
    count = max(1, int(np.ceil(n / step)))
    if ctx.get("strategy", "nth") == "random":
        # Same point count as nth, but a seeded random subset (reproducible
        # per tile across machines), avoiding striping in structured clouds.
        rng = np.random.default_rng(_stable_seed(ctx.get("tile_id", "")))
        keep[rng.choice(n, size=count, replace=False)] = True
    else:
        keep[::step] = True
    if "key_point" in set(record.point_format.dimension_names):
        # Model key points are never decimated (ASPRS 1.4): they ride
        # along on top of the sampled count.
        keep = keep | np.asarray(record.key_point, dtype=bool)
    return keep


def tile_decimate(tile: dict, ctx: dict) -> dict:
    """Thin each tile's points (deterministic, non-destructive removal)."""
    import numpy as np

    def mask_fn(record) -> np.ndarray:
        return _keep_mask(record, ctx)

    return run_clean(
        tile, ctx, NODE_ID, "decimated", mask_fn,
        force_remove=True,
    )