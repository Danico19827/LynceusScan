# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant SMRF of the Classify Ground strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType

VARIANT_OF = "lynceus.nodes.lidar.terrain.classify_ground"
VARIANT_KEY = "smrf"
VARIANT_LABEL = "SMRF"

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_classify_ground_smrf",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "classified",
    "provides": {"classified": True},
    "output_globs": ("classified/**/*.laz",),
    # Full-cloud decode retained as x/y/z (~24 B/pt) plus mask; surface grid billed separately.
    "tile_weight_factor": 0.75,
    # Point-grid working set (POINT_GRID_BYTES_PER_CELL): the surface grid
    # scales with tile AREA at smrf_cell_size, not with points.
    "grid_bytes_per_cell": 96,
    "grid_resolution_keys": ("smrf_cell_size", "cell_size"),
    "config_schema": {
        "smrf_cell_size": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.5,
            "maximum": 5.0,
            "label": "Internal grid size (m)",
            "description": "Cell size in meters of the temporary elevation surface.",
            "impact": "Smaller cells resolve narrower features (ditches, curbs) but increase memory use and runtime.",
            "group": "Grid",
        },
        "smrf_slope": {
            "type": "float",
            "default": 0.2,
            "minimum": 0.05,
            "maximum": 1.0,
            "label": "Terrain slope tolerance",
            "description": "Slope factor guiding how objects separate from slanted ground.",
            "impact": "Best suited to flat or gently rolling land (0.1-0.3). For steep mountains, switch to CSF or ATIN so ridges are not removed.",
            "group": "SMRF Algorithm",
        },
        "smrf_window_m": {
            "type": "float",
            "default": 18.0,
            "minimum": 4,
            "maximum": 40,
            "label": "Max object width (m)",
            "description": "Largest search window radius in meters for removing buildings and tree groups.",
            "impact": "Increase when large barns or warehouses sit on flat land; reduce to speed up runs over open fields.",
            "group": "SMRF Algorithm",
        },
        "smrf_threshold": {
            "type": "float",
            "default": 0.4,
            "minimum": 0.1,
            "maximum": 2.0,
            "label": "Elevation threshold (m)",
            "description": "Fixed height tolerance in meters above the bare-earth surface.",
            "impact": "Lower values (0.15-0.3 m) strip low crops cleanly; higher values retain slightly rougher bare ground.",
            "group": "SMRF Algorithm",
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




def tile_classify_ground_smrf(tile: dict, ctx: dict) -> dict:
    """Process one tile: classify ground with SMRF and write a classified LAZ."""
    from lynceus.nodes.lidar.terrain._classify_base import (
        run_ground_classification,
    )
    from lynceus.processing.raster import (
        run_ground_filter_chunked,
        simple_morphological_filter,
    )

    cell_size = float(ctx.get("smrf_cell_size", ctx.get("cell_size", 1.0)))
    slope = float(ctx.get("smrf_slope", 0.2))
    max_win = float(ctx.get("smrf_window_m", 18))
    thresh = float(ctx.get("smrf_threshold", 0.4))
    budget = ctx.get("_raster_grid_memory_budget_bytes")
    tid = tile.get("tile_id")

    def _run_block(bx, by, bz):
        return simple_morphological_filter(
            bx,
            by,
            bz,
            cell_size=cell_size,
            slope=slope,
            max_window_m=max_win,
            threshold=thresh,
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
