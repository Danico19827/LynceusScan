# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Reproject / Resample Raster (generic windowed WarpedVRT).

Uses ``type_var="T"`` on its primary raster input and output ports so connecting
any raster or satellite image specializes the output type automatically without
requiring per-type Strategy variants.
"""

from __future__ import annotations

from lynceus.nodes.ports import PortDef, PortType, get_display_name
from lynceus.nodes.raster.ops._reproject_base import (
    REPROJECT_CONFIG_SCHEMA,
    run_reproject_raster,
)

NODE_ID = "lynceus.nodes.raster.ops.reproject_raster"
NODE_NAME = "Reproject / Resample Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Reproject / Resample Raster</b> -- Change CRS or Pixel Grid<br><br>"
    "Converts any raster or satellite image to a new Coordinate Reference System "
    "(CRS), changes its pixel resolution, or snaps it pixel-for-pixel onto an "
    "optional <b>Reference Raster</b>.<br><br>"
    "<b>How it works:</b> Enter a target CRS (such as <code>EPSG:32719</code>) "
    "and/or desired pixel spacing, or connect a <b>Reference Raster</b> so both "
    "layers share the exact same extent, pixel size, and grid alignment. Preserves "
    "all bands, colors, and imagery metadata.<br><br>"
    "<b>Tips:</b> Snap both inputs to the same grid before running Raster "
    "Difference or combining satellite imagery with LiDAR rasters."
)

INPUTS = (
    PortDef(PortType.RASTER, type_var="T"),
    PortDef(PortType.RASTER, name="Reference Raster", required=False),
)
OUTPUTS = (PortDef(PortType.RASTER, type_var="T"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_reproject_raster",
    "output_files": {"*": "reprojected_raster.tif"},
    "output_port": "raster",
    "output_globs": ("reprojected_raster.tif",),
    "qml": {"reprojected_raster.tif": {"self_styled": True}},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": REPROJECT_CONFIG_SCHEMA,
}


def barrier_reproject_raster(ctx: dict) -> dict:
    """Reproject/resample the wired raster or imagery into reprojected_raster.tif."""
    in_type = str(ctx.get("in0_type") or "raster").strip() or "raster"
    display = get_display_name(in_type)
    return run_reproject_raster(
        ctx,
        input_port=in_type,
        session_file="reprojected_raster.tif",
        kind_label=f"Reprojected {display}",
        display_label=display,
        module_id=NODE_ID,
    )
