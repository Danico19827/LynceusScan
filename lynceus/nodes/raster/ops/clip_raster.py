# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Clip / Mask Raster (generic windowed polygon clip/mask).

Uses ``type_var="T"`` on its raster input and output ports so connecting any
raster product (``DTM Mosaic``, ``Imagery``, ``CHM Mosaic``, etc.) propagates the
exact type and QML style downstream without per-type strategy variants.
"""

from __future__ import annotations

from lynceus.nodes.ports import PortDef, PortType, get_display_name
from lynceus.nodes.raster.ops._clip_base import CLIP_CONFIG_SCHEMA, run_clip_raster

NODE_ID = "lynceus.nodes.raster.ops.clip_raster"
NODE_NAME = "Clip / Mask Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Clip / Mask Raster</b> -- Trim or Exclude by Polygon Area<br><br>"
    "Cuts any raster or satellite image to the shape of a connected vector "
    "polygon layer (or a manually pasted WKT polygon), keeping all bands, colors, "
    "and imagery metadata intact.<br><br>"
    "<b>How it works:</b> Automatically reprojects the polygon if it uses a "
    "different coordinate system, shrinks the image extent to your area of "
    "interest by default, or punches out exclusion zones when <b>Invert</b> is on.<br><br>"
    "<b>Tips:</b> Connect a <i>Scan Area &amp; Perimeter</i> or parcel polygon layer "
    "to trim edges cleanly before calculating statistics or sharing files."
)

INPUTS = (
    PortDef(PortType.RASTER, type_var="T"),
    PortDef(PortType.VECTOR, required=False),
)
OUTPUTS = (PortDef(PortType.RASTER, type_var="T"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_clip_raster",
    "output_files": {"*": "clipped_raster.tif"},
    "output_port": "raster",
    "output_globs": ("clipped_raster.tif",),
    "qml": {"clipped_raster.tif": {"self_styled": True}},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": CLIP_CONFIG_SCHEMA,
}


def barrier_clip_raster(ctx: dict) -> dict:
    """Clip/mask the wired raster or imagery into clipped_raster.tif."""
    in_type = str(ctx.get("in0_type") or "raster").strip() or "raster"
    display = get_display_name(in_type)
    return run_clip_raster(
        ctx,
        input_port=in_type,
        session_file="clipped_raster.tif",
        kind_label=f"Clipped {display}",
        display_label=display,
        module_id=NODE_ID,
    )
