# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Variant Curvature of the Terrain Derivatives family (no NODE_ID)."""

from __future__ import annotations

from lynceus.nodes.ports import PortType
from lynceus.nodes.raster.ops._terrain_derivative_base import (
    CURVATURE_SCHEMA,
    TERRAIN_FAMILY_ID,
    run_terrain_derivative,
)

VARIANT_OF = "lynceus.nodes.raster.ops.terrain_derivatives"
VARIANT_KEY = "curvature"
VARIANT_LABEL = "Curvature"

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_curvature",
    "input_ports": ("raster",),
    "output_files": {"raster": "curvature.tif"},
    "output_port": "raster",
    "output_globs": ("curvature.tif",),
    "qml": {"curvature.tif": "diverging"},
    "config_schema": CURVATURE_SCHEMA,
}

_FAMILY_ID = TERRAIN_FAMILY_ID


def barrier_terrain_curvature(ctx: dict) -> dict:
    """Compute Zevenbergen & Thorne (1987) curvature (total, profile, or plan)."""
    from lynceus.processing.raster import curvature_from_dem

    curvature_type = str(ctx.get("curvature_type", "total") or "total")
    z_factor = float(ctx.get("z_factor", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    return run_terrain_derivative(
        ctx,
        session_file="curvature.tif",
        kind_label="Curvature",
        dem_fn=lambda arr, cx, cy: curvature_from_dem(
            arr,
            cx,
            cy,
            nodata=nodata,
            curvature_type=curvature_type,
            z_factor=z_factor,
        ),
    )
