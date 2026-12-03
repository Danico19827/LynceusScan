# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node - Input GeoPackage (import an existing GeoPackage table)."""

from __future__ import annotations

from lynceus.nodes._product_input import barrier_input_file
from lynceus.nodes.ports import PortType
from lynceus.nodes.table._input_targets import INPUT_TARGETS

NODE_ID = "lynceus.nodes.table.input_gpkg"
NODE_NAME = "Input GeoPackage"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>Input GeoPackage</b> -- Import an Attribute Table from a GeoPackage<br><br>"
    "Loads an attribute table stored inside an existing GeoPackage "
    "(<code>.gpkg</code>) file so you can filter, join, or combine it with other "
    "workflow tables.<br><br>"
    "<b>How it works:</b> Reads the attribute rows from the selected GeoPackage "
    "table ready for downstream tabular analysis.<br><br>"
    "<b>Tips:</b> Handy when field inventories or GIS records live inside a "
    "<code>.gpkg</code>. Use <i>Input Vector</i> instead if you want to use "
    "polygons or points spatially."
)

INPUTS = ()
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_input_gpkg",
    "output_port": "table",
    "output_globs": ("*/rows.gpkg",),
    "input_file_key": "file_path",
    "session_file": "rows.gpkg",
}




def barrier_input_gpkg(ctx: dict) -> dict:
    """Import an existing GeoPackage table as the session's table product."""
    return barrier_input_file(ctx, INPUT_TARGETS[NODE_ID])