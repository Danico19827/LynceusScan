# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant Roughness of the Terrain Derivatives family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    TERRAIN_BASE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "roughness"
VARIANT_LABEL = "Roughness"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_roughness",
    "input_ports": ("raster",),
    "output_files": {"raster": "roughness.tif"},
    "output_port": "raster",
    "output_globs": ("roughness.tif",),
    "qml": {"roughness.tif": "tri"},
    "config_schema": TERRAIN_BASE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID


def barrier_terrain_roughness(ctx: dict) -> dict:
    """Compute Wilson et al. (2007) 3x3 elevation roughness (max - min)."""
    from lynceus.processing.raster import roughness_from_dem

    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="roughness.tif",
        kind_label="Roughness",
        dem_fn=lambda arr, cx, cy: roughness_from_dem(
            arr, cx, cy, nodata=nodata, z_factor=z_factor
        ),
    )
