# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant MCC of the Classify Ground strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType

VARIANT_OF = "lynceus.nodes.lidar.terrain.classify_ground"
VARIANT_KEY = "mcc"
VARIANT_LABEL = "MCC"

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_classify_ground_mcc",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "classified",
    "provides": {"classified": True},
    "output_globs": ("classified/**/*.laz",),
    # Full-cloud decode retained as x/y/z (~24 B/pt) plus mask; surface grid billed separately.
    "tile_weight_factor": 0.75,
    # Point-grid working set (POINT_GRID_BYTES_PER_CELL): the surface grid
    # scales with tile AREA at mcc_cell_size, not with points.
    "grid_bytes_per_cell": 96,
    "grid_resolution_keys": ("mcc_cell_size", "cell_size"),
    "config_schema": {
        "mcc_scale": {
            "type": "float",
            "default": 1.5,
            "minimum": 0.5,
            "maximum": 5.0,
            "label": "Base surface scale (m)",
            "description": "Nominal spacing in meters controlling how smoothly the curved surface spans gaps.",
            "impact": "Increase (2.0-3.5 m) when dense canopy leaves wide ground gaps or large shrubs; decrease (0.8-1.5 m) to hug narrow gullies and steep banks.",
            "group": "MCC Algorithm",
        },
        "mcc_threshold": {
            "type": "float",
            "default": 0.3,
            "minimum": 0.1,
            "maximum": 1.0,
            "label": "Curvature height threshold (m)",
            "description": "Maximum height in meters a point may sit above the fitted surface and still count as ground.",
            "impact": "Lower values (0.2-0.3 m) exclude low understory stems effectively; higher values keep rough forest floor and steep micro-relief.",
            "group": "MCC Algorithm",
        },
        "mcc_domains": {
            "type": "int",
            "default": 3,
            "minimum": 1,
            "maximum": 5,
            "label": "Scale passes (domains)",
            "description": "Number of progressive surface scales fitted from fine to coarse.",
            "impact": "Three passes (the standard MCC design) balance fine ground detail with bridging larger vegetation clumps.",
            "group": "MCC Algorithm",
            "advanced": True,
        },
        "mcc_iterations": {
            "type": "int",
            "default": 10,
            "minimum": 1,
            "maximum": 50,
            "label": "Max iterations per pass",
            "description": "Maximum surface-refitting cycles within each scale pass (stops early once converged).",
            "impact": "Raising this limit only matters on complex wooded slopes where the surface takes extra cycles to settle.",
            "group": "MCC Algorithm",
            "advanced": True,
        },
        "mcc_cell_size": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.5,
            "maximum": 5.0,
            "label": "Internal grid size (m)",
            "description": "Cell size in meters for the intermediate surface grid.",
            "impact": "Smaller cells preserve finer terrain curvature but require more memory and processing time.",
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




def tile_classify_ground_mcc(tile: dict, ctx: dict) -> dict:
    """Process one tile: classify ground with MCC and write a classified LAZ."""
    from lynceus.nodes.lidar.terrain._classify_base import (
        run_ground_classification,
    )
    from lynceus.processing.raster import (
        multiscale_curvature_filter,
        run_ground_filter_chunked,
    )

    cell_size = float(ctx.get("mcc_cell_size", ctx.get("cell_size", 1.0)))
    scale = float(ctx.get("mcc_scale", 1.5))
    thresh = float(ctx.get("mcc_threshold", 0.3))
    domains = int(ctx.get("mcc_domains", 3))
    iters = int(ctx.get("mcc_iterations", 10))
    budget = ctx.get("_raster_grid_memory_budget_bytes")
    tid = tile.get("tile_id")

    def _run_block(bx, by, bz):
        return multiscale_curvature_filter(
            bx,
            by,
            bz,
            cell_size=cell_size,
            scale=scale,
            threshold=thresh,
            domains=domains,
            max_iterations=iters,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    def mask(x, y, z):
        return run_ground_filter_chunked(
            x,
            y,
            z,
            cell_size=cell_size,
            halo_m=max(15.0, scale * 6.0),
            filter_fn=_run_block,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    return run_ground_classification(tile, ctx, mask, node_id=_FAMILY_ID)
