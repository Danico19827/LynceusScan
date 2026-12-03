# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant Aspect of the Terrain Derivatives strategy family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    TERRAIN_BASE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "aspect"
VARIANT_LABEL = "Aspect"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_aspect",
    "input_ports": ("raster",),
    "output_files": {"raster": "aspect.tif"},
    "output_port": "raster",
    "output_globs": ("aspect.tif",),
    "qml": {"aspect.tif": "aspect"},
    "config_schema": TERRAIN_BASE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID




def barrier_terrain_aspect(ctx: dict) -> dict:
    """Compute Horn-1981 aspect (descent, clockwise from north)."""
    from lynceus.processing.raster import aspect_from_dem

    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="aspect.tif",
        kind_label="Aspect",
        dem_fn=lambda arr, cx, cy: aspect_from_dem(
            arr, cx, cy, nodata=nodata, z_factor=z_factor
        ),
    )
