# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant Hillshade of the Terrain Derivatives family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    HILLSHADE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "hillshade"
VARIANT_LABEL = "Hillshade"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_hillshade",
    "input_ports": ("raster",),
    "output_files": {"raster": "hillshade.tif"},
    "output_port": "raster",
    "output_globs": ("hillshade.tif",),
    "qml": {"hillshade.tif": "hillshade"},
    "config_schema": HILLSHADE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID




def barrier_terrain_hillshade(ctx: dict) -> dict:
    """Compute Horn-1981 hillshade 0-255 for the configured sun position."""
    from lynceus.processing.raster import hillshade_from_dem

    azimuth = float(ctx.get("azimuth_deg", 315.0))
    altitude = float(ctx.get("altitude_deg", 45.0))
    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="hillshade.tif",
        kind_label="Hillshade",
        dem_fn=lambda arr, cx, cy: hillshade_from_dem(
            arr,
            cx,
            cy,
            nodata=nodata,
            azimuth_deg=azimuth,
            altitude_deg=altitude,
            z_factor=z_factor,
        ),
    )
