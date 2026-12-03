# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant Multidirectional Hillshade of the Terrain Derivatives family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    MULTIHILLSHADE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "multidirectional_hillshade"
VARIANT_LABEL = "Multidirectional Hillshade"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_multidirectional_hillshade",
    "input_ports": ("raster",),
    "output_files": {"raster": "multidirectional_hillshade.tif"},
    "output_port": "raster",
    "output_globs": ("multidirectional_hillshade.tif",),
    "qml": {"multidirectional_hillshade.tif": "hillshade"},
    "config_schema": MULTIHILLSHADE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID


def barrier_terrain_multidirectional_hillshade(ctx: dict) -> dict:
    """Compute Mark-1992 weighted 4-azimuth hillshade 0-255."""
    from lynceus.processing.raster import multidirectional_hillshade_from_dem

    altitude = float(ctx.get("altitude_deg", 30.0))
    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="multidirectional_hillshade.tif",
        kind_label="Multidirectional Hillshade",
        dem_fn=lambda arr, cx, cy: multidirectional_hillshade_from_dem(
            arr,
            cx,
            cy,
            nodata=nodata,
            altitude_deg=altitude,
            z_factor=z_factor,
        ),
    )
