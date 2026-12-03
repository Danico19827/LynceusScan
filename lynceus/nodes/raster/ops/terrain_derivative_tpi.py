# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant TPI (Position Index) of the Terrain Derivatives family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    TERRAIN_BASE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "tpi"
VARIANT_LABEL = "TPI (Position Index)"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_tpi",
    "input_ports": ("raster",),
    "output_files": {"raster": "tpi.tif"},
    "output_port": "raster",
    "output_globs": ("tpi.tif",),
    "qml": {"tpi.tif": "diverging"},
    "config_schema": TERRAIN_BASE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID


def barrier_terrain_tpi(ctx: dict) -> dict:
    """Compute Weiss (2001) Topographic Position Index."""
    from lynceus.processing.raster import tpi_from_dem

    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="tpi.tif",
        kind_label="TPI",
        dem_fn=lambda arr, cx, cy: tpi_from_dem(
            arr, cx, cy, nodata=nodata, z_factor=z_factor
        ),
    )
