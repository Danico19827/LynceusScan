# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Merge Rasters (generic dynamic multi-input raster/imagery fuse).

Uses ``type_var="T"`` and ``dynamic=True`` slots so the node starts with two
generic raster inputs and grows automatically as additional wires are attached,
specializing its output port and unified `.qml` ramp to the common supertype
of the connected inputs (including multiband ``Imagery``).
"""

from __future__ import annotations

from lynceus.nodes.ports import (
    PortDef,
    PortType,
    get_display_name,
    lowest_common_supertype,
)
from lynceus.nodes.raster.ops._merge_base import (
    MAX_MERGE_INPUTS,
    MERGE_CONFIG_SCHEMA,
    merge_rasters,
)

NODE_ID = "lynceus.nodes.raster.ops.merge_rasters"
NODE_NAME = "Merge Rasters"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Merge Rasters</b> -- Combine Rasters into One Seamless Mosaic<br><br>"
    "Stitches multiple compatible rasters or satellite images into a single "
    "continuous raster with one shared color scale so adjacent tiles show no "
    "color seams. Extra input ports appear automatically as you connect layers "
    "(up to 8 per node).<br><br>"
    "<b>How it works:</b> Combines rasters sharing the same band count and "
    "coordinate system; inputs with different pixel sizes resample to match the "
    "first raster, and overlapping areas follow your chosen <b>Overlap rule</b>.<br><br>"
    "<b>Tips:</b> Chain multiple Merge Rasters nodes if you need to combine more "
    "than 8 tiles into one mosaic."
)

INPUTS = (
    PortDef(PortType.RASTER, "Raster 1", type_var="T", dynamic=True),
    PortDef(PortType.RASTER, "Raster 2", required=False, type_var="T", dynamic=True),
)
OUTPUTS = (PortDef(PortType.RASTER, type_var="T"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_merge_rasters",
    "output_files": {"*": "merged_raster.tif"},
    "output_port": "raster",
    "output_globs": ("merged_raster.tif",),
    "qml": {"merged_raster.tif": {"self_styled": True}},
    "merge_copies": 3.0,
    "config_schema": MERGE_CONFIG_SCHEMA,
}


def barrier_merge_rasters(ctx: dict) -> dict:
    """Fuse wired rasters or imagery into one shared-scale merged_raster.tif."""
    in_types = [
        str(ctx[f"in{pos}_type"]).strip()
        for pos in range(MAX_MERGE_INPUTS)
        if ctx.get(f"in{pos}_type")
    ]
    in_type = lowest_common_supertype(in_types) if in_types else "raster"
    display = get_display_name(in_type)
    payload = merge_rasters(
        ctx,
        session_file="merged_raster.tif",
        kind_label=f"Merged {display}",
        display_label=display,
        module_id=NODE_ID,
    )
    if not any("all-NODATA" in w for w in (payload.get("warnings") or ())):
        from lynceus.processing.qml_style import generate_qml, ramp_for_port_type

        generate_qml(payload["file"], ramp_key=ramp_for_port_type(in_type))
    return payload
