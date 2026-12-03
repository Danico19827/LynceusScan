# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant Slope of the Terrain Derivatives strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    TERRAIN_BASE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "slope"
VARIANT_LABEL = "Slope"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_slope",
    "input_ports": ("raster",),
    "output_files": {"raster": "slope.tif"},
    "output_port": "raster",
    "output_globs": ("slope.tif",),
    "qml": {"slope.tif": "slope"},
    "config_schema": TERRAIN_BASE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID




def barrier_terrain_slope(ctx: dict) -> dict:
    """Compute Horn-1981 slope in degrees from the wired DTM mosaic."""
    from lynceus.processing.raster import slope_from_dem

    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="slope.tif",
        kind_label="Slope",
        dem_fn=lambda arr, cx, cy: slope_from_dem(
            arr, cx, cy, nodata=nodata, z_factor=z_factor
        ),
    )
