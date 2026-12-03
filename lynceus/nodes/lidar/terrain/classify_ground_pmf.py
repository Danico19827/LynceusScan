# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant PMF of the Classify Ground strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType

VARIANT_OF = "lynceus.nodes.lidar.terrain.classify_ground"
VARIANT_KEY = "pmf"
VARIANT_LABEL = "PMF"

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_classify_ground_pmf",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "classified",
    "provides": {"classified": True},
    "output_globs": ("classified/**/*.laz",),
    # Full-cloud decode retained as x/y/z (~24 B/pt) plus mask; progressive grid billed separately.
    "tile_weight_factor": 0.75,
    # Point-grid working set (POINT_GRID_BYTES_PER_CELL): the filter grid
    # scales with tile AREA at pmf_cell_size, not with points.
    "grid_bytes_per_cell": 96,
    "grid_resolution_keys": ("pmf_cell_size", "cell_size"),
    "config_schema": {
        "pmf_slope": {
            "type": "float",
            "default": 0.3,
            "minimum": 0.1,
            "maximum": 1.0,
            "label": "Terrain slope tolerance",
            "description": "Expected ground steepness controlling how the elevation threshold grows with window size.",
            "impact": "Increase on steeper hillsides (0.4-0.8) so real slopes are kept as ground; lower on gentle terrain (0.15-0.3) to keep low brush out.",
            "group": "PMF Algorithm",
        },
        "pmf_intercept": {
            "type": "float",
            "default": 0.3,
            "minimum": 0.1,
            "maximum": 1.0,
            "label": "Base height tolerance (m)",
            "description": "Allowed local elevation variation in meters at the smallest filter scale.",
            "impact": "Accommodates sensor noise and rough bare soil. Lower values clean flat pavement strictly; higher values retain rough or rocky terrain.",
            "group": "PMF Algorithm",
        },
        "pmf_max_window_m": {
            "type": "float",
            "default": 8.0,
            "minimum": 4,
            "maximum": 20,
            "label": "Max object width (m)",
            "description": "Largest filter window size in meters used to remove above-ground structures.",
            "impact": "Must be at least as wide as half the largest building or dense tree crown you want to exclude. Larger values filter bigger roofs but can round off sharp hilltops.",
            "group": "PMF Algorithm",
        },
        "pmf_initial_window_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 1,
            "maximum": 5,
            "label": "Starting window size (m)",
            "description": "Smallest search window width in meters for the first filtering pass.",
            "impact": "Smaller values (1-2 m) remove small shrubs and vehicles early; larger values preserve subtle ground bumps but skip fine ground clutter.",
            "group": "PMF Algorithm",
            "advanced": True,
        },
        "pmf_cell_size": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.5,
            "maximum": 5.0,
            "label": "Internal grid size (m)",
            "description": "Cell size in meters of the temporary surface grid used during filtering.",
            "impact": "Finer cells trace smaller terrain breaks cleanly at higher memory and runtime cost. Match or halve your average point spacing.",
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




def tile_classify_ground_pmf(tile: dict, ctx: dict) -> dict:
    """Process one tile: classify ground with PMF and write a classified LAZ."""
    from lynceus.nodes.lidar.terrain._classify_base import (
        run_ground_classification,
    )
    from lynceus.processing.raster import (
        progressive_morphological_filter,
        run_ground_filter_chunked,
    )

    cell_size = float(ctx.get("pmf_cell_size", ctx.get("cell_size", 1.0)))
    slope = float(ctx.get("pmf_slope", 0.3))
    intercept = float(ctx.get("pmf_intercept", 0.3))
    initial_win = float(ctx.get("pmf_initial_window_m", 2))
    max_win = float(ctx.get("pmf_max_window_m", 8))
    budget = ctx.get("_raster_grid_memory_budget_bytes")
    tid = tile.get("tile_id")

    def _run_block(bx, by, bz):
        return progressive_morphological_filter(
            bx,
            by,
            bz,
            cell_size=cell_size,
            slope=slope,
            intercept=intercept,
            initial_window_m=initial_win,
            max_window_m=max_win,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    def mask(x, y, z):
        return run_ground_filter_chunked(
            x,
            y,
            z,
            cell_size=cell_size,
            halo_m=max(10.0, max_win),
            filter_fn=_run_block,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    return run_ground_classification(tile, ctx, mask, node_id=_FAMILY_ID)
