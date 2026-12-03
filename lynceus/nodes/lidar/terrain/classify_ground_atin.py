# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant ATIN of the Classify Ground strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType

VARIANT_OF = "lynceus.nodes.lidar.terrain.classify_ground"
VARIANT_KEY = "atin"
VARIANT_LABEL = "ATIN"

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_classify_ground_atin",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "classified",
    "provides": {"classified": True},
    "output_globs": ("classified/**/*.laz",),
    # Full-cloud decode retained as x/y/z (~24 B/pt) plus mask; TIN grid billed separately.
    "tile_weight_factor": 0.75,
    # Point-grid working set (POINT_GRID_BYTES_PER_CELL): the seed grid
    # scales with tile AREA at atin_cell_size, not with points.
    "grid_bytes_per_cell": 96,
    "grid_resolution_keys": ("atin_cell_size", "cell_size"),
    "config_schema": {
        "atin_seed_m": {
            "type": "float",
            "default": 20.0,
            "minimum": 5.0,
            "maximum": 50.0,
            "label": "Initial seed spacing (m)",
            "description": "Cell width in meters used to pick the lowest starting ground seed in each patch.",
            "impact": "Set larger than the widest building roof in your area (e.g. 25-40 m in cities); otherwise a flat roof can accidentally be picked as a starting ground seed.",
            "group": "ATIN Algorithm",
        },
        "atin_max_angle": {
            "type": "float",
            "default": 6.0,
            "minimum": 1.0,
            "maximum": 30.0,
            "label": "Max triangle angle (deg)",
            "description": "Maximum angle in degrees from existing ground triangles to add a candidate point.",
            "impact": "Raise to 10-20 deg on steep mountain ridges and road cuts; keep lower (4-8 deg) on gentle terrain to avoid picking up low shrubs or walls.",
            "group": "ATIN Algorithm",
        },
        "atin_max_dist": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.2,
            "maximum": 5.0,
            "label": "Max plane distance (m)",
            "description": "Maximum perpendicular distance in meters above a triangle plane to accept a ground point.",
            "impact": "Tighter values (0.3-0.6 m) keep flat terrain crisp; larger values (1.0-1.5 m) allow natural rock roughness and noisy scans.",
            "group": "ATIN Algorithm",
        },
        "atin_iterations": {
            "type": "int",
            "default": 10,
            "minimum": 1,
            "maximum": 50,
            "label": "Max densification passes",
            "description": "Maximum mesh refinement passes (stops automatically once no new points qualify).",
            "impact": "Higher limits only help on complex rocky slopes that need extra refinement steps.",
            "group": "ATIN Algorithm",
            "advanced": True,
        },
        "atin_cell_size": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.5,
            "maximum": 5.0,
            "label": "Internal grid size (m)",
            "description": "Grid spacing in meters used to organize candidate ground points.",
            "impact": "Finer cells improve detail along breaklines at extra memory and runtime cost.",
            "group": "Grid",
            "advanced": True,
        },
        "output_class": {
            "type": "int",
            "default": 2,
            "minimum": 1,
            "maximum": 32,
            "label": "Output ground class ID",
            "description": "ASPRS classification number assigned to detected ground points.",
            "impact": "Standard ASPRS ground is class 2 (expected by DTM and vegetation nodes). Change only for specialized custom workflows.",
            "group": "Output",
            "advanced": True,
        },
    },
}

_FAMILY_ID = "lynceus.nodes.lidar.terrain.classify_ground"




def tile_classify_ground_atin(tile: dict, ctx: dict) -> dict:
    """Process one tile: classify ground with ATIN and write classified LAZ."""
    from lynceus.nodes.lidar.terrain._classify_base import (
        run_ground_classification,
    )
    from lynceus.processing.raster import (
        adaptive_tin_filter,
        run_ground_filter_chunked,
    )

    cell_size = float(ctx.get("atin_cell_size", ctx.get("cell_size", 1.0)))
    seed_m = float(ctx.get("atin_seed_m", 20.0))
    max_angle = float(ctx.get("atin_max_angle", 6.0))
    max_dist = float(ctx.get("atin_max_dist", 1.0))
    max_iters = int(ctx.get("atin_iterations", 10))
    budget = ctx.get("_raster_grid_memory_budget_bytes")
    tid = tile.get("tile_id")

    def _run_block(bx, by, bz):
        return adaptive_tin_filter(
            bx,
            by,
            bz,
            cell_size=cell_size,
            seed_m=seed_m,
            max_angle_deg=max_angle,
            max_dist_m=max_dist,
            max_iterations=max_iters,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    def mask(x, y, z):
        return run_ground_filter_chunked(
            x,
            y,
            z,
            cell_size=cell_size,
            halo_m=max(20.0, seed_m * 1.5),
            filter_fn=_run_block,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    return run_ground_classification(tile, ctx, mask, node_id=_FAMILY_ID)
