# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant CSF of the Classify Ground strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType

VARIANT_OF = "lynceus.nodes.lidar.terrain.classify_ground"
VARIANT_KEY = "csf"
VARIANT_LABEL = "CSF"

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_classify_ground_csf",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "classified",
    "provides": {"classified": True},
    "output_globs": ("classified/**/*.laz",),
    # Full-cloud decode retained as x/y/z (~24 B/pt) plus mask; cloth grid billed separately.
    "tile_weight_factor": 0.75,
    # Point-grid working set (POINT_GRID_BYTES_PER_CELL): the cloth grid
    # scales with tile AREA at csf_resolution, not with points.
    "grid_bytes_per_cell": 96,
    "grid_resolution_keys": ("csf_resolution",),
    "config_schema": {
        "csf_resolution": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.2,
            "maximum": 2.0,
            "label": "Cloth grid spacing (m)",
            "description": "Spacing in meters between nodes in the simulated cloth mesh.",
            "impact": "Smaller values (0.2-0.5 m) follow fine ditches and ridges but take longer and use more memory. Match or halve your typical ground point spacing.",
            "group": "CSF Algorithm",
        },
        "csf_threshold": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.1,
            "maximum": 2.0,
            "label": "Ground distance threshold (m)",
            "description": "Maximum vertical distance from a point to the settled cloth to count as ground.",
            "impact": "Lower values (0.2-0.3 m) keep a very clean ground free of low shrubs, while higher values (0.5-1.0 m) preserve micro-relief and noisy drone ground returns.",
            "group": "CSF Algorithm",
        },
        "csf_rigidness": {
            "type": "int",
            "default": 3,
            "minimum": 1,
            "maximum": 3,
            "label": "Cloth rigidness (1 flat - 3 steep)",
            "description": "How stiff the simulated cloth is when wrapping over terrain relief.",
            "impact": "Use 1 on flat plains to bridge across buildings cleanly, 2 on rolling hills, and 3 (most flexible) on steep slopes and ravines so terrain ridges are not shaved off.",
            "group": "CSF Algorithm",
        },
        "csf_iterations": {
            "type": "int",
            "default": 1000,
            "minimum": 50,
            "maximum": 3000,
            "label": "Simulation iterations",
            "description": "Maximum physics settling steps before extracting the ground surface.",
            "impact": "More iterations help the cloth settle on complex mountain relief at proportional extra runtime. Rarely needs changing from 500-1000.",
            "group": "CSF Algorithm",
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




def tile_classify_ground_csf(tile: dict, ctx: dict) -> dict:
    """Process one tile: classify ground with CSF and write a classified LAZ."""
    from lynceus.nodes.lidar.terrain._classify_base import (
        run_ground_classification,
    )
    from lynceus.processing.raster import (
        cloth_simulation_filter,
        run_ground_filter_chunked,
    )

    cell_size = float(ctx.get("csf_resolution", 0.5))
    thresh = float(ctx.get("csf_threshold", 0.5))
    rigid = int(ctx.get("csf_rigidness", 3))
    iters = int(ctx.get("csf_iterations", 1000))
    budget = ctx.get("_raster_grid_memory_budget_bytes")
    tid = tile.get("tile_id")

    def _run_block(bx, by, bz):
        return cloth_simulation_filter(
            bx,
            by,
            bz,
            cell_size=cell_size,
            class_threshold=thresh,
            rigidness=rigid,
            iterations=iters,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    def mask(x, y, z):
        return run_ground_filter_chunked(
            x,
            y,
            z,
            cell_size=cell_size,
            halo_m=max(10.0, 20.0 * cell_size),
            filter_fn=_run_block,
            memory_budget_bytes=budget,
            tile_id=tid,
        )

    return run_ground_classification(tile, ctx, mask, node_id=_FAMILY_ID)
