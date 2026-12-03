# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Input Raster (import any existing single- or multi-band GeoTIFF)."""

from __future__ import annotations

from lynceus.nodes._product_input import barrier_input_file
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.raster.input_raster"
NODE_NAME = "Input Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>Input Raster</b> -- Import an Existing GeoTIFF or Raster<br><br>"
    "Loads an existing terrain, canopy, or multiband GeoTIFF from disk (DTM, DSM, "
    "CHM, slope, or satellite raster) so downstream analysis and export nodes can "
    "use it right away.<br><br>"
    "<b>How it works:</b> Pick a file on the node. LynceusScan checks its coordinate "
    "system, optionally cleans up empty zero-value margins, applies a fitting QGIS "
    "color palette, and outputs it on the Raster port.<br><br>"
    "<b>Tips:</b> Leave <b>Color palette style</b> on <i>Auto</i> to keep any "
    "existing <code>.qml</code> style next to the file, or pick DTM/DSM/CHM for "
    "instant color styling."
)

_INPUT_TARGET = {
    "node_id": NODE_ID,
    "node_name": NODE_NAME,
    "output_port": "raster",
    "session_file": "raster.tif",
    "kind_label": "Raster",
    "kind_group": "raster",
    "allow_multiband": True,
    "self_styled": True,
    "file_filters": "Raster files (*.tif *.tiff *.vrt *.img *.jp2)",
}

INPUTS = ()
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_input_raster",
    "output_port": "raster",
    "output_globs": ("*/raster.tif",),
    "input_file_key": "file_path",
    "session_file": "raster.tif",
    "file_filters": "Raster files (*.tif *.tiff *.vrt *.img *.jp2)",
    "qml": {"raster.tif": {"self_styled": True}},
    "config_schema": {
        "style_preset": {
            "type": "str",
            "default": "auto",
            "label": "Color palette style",
            "options": [
                ("Auto-detect from file / QML (recommended)", "auto"),
                ("DTM (Bare-Earth Terrain)", "dtm"),
                ("DSM (Surface Elevation)", "dsm"),
                ("CHM (Canopy Height)", "chm"),
                ("Generic raster ramp", "generic"),
            ],
            "option_hints": {
                "auto": "Copies an accompanying .qml file if found next to the GeoTIFF, or picks a palette from the filename.",
                "dtm": "Applies the bare-earth terrain color palette.",
                "dsm": "Applies the full-surface elevation color palette.",
                "chm": "Applies the vegetation canopy-height palette and keeps exact 0.0 bare-ground values intact.",
                "generic": "Uses a neutral single-band stretch suited for arbitrary measurements.",
            },
            "description": "Visual color style created alongside the imported raster for QGIS and the 2D viewer.",
            "impact": "Affects colors only (and tells Auto collar cleanup to keep 0.0 ground height on CHMs).",
            "group": "Style",
        },
        "mask_zero_collars": {
            "type": "str",
            "default": "auto",
            "label": "Empty zero borders",
            "options": [
                ("Auto-detect void zero borders (recommended)", "auto"),
                ("Always treat 0 as empty (no data)", "always"),
                ("Off (keep all 0.0 pixels)", "off"),
            ],
            "option_hints": {
                "auto": "Hides flat 0.0 outer margins on elevation DEMs while preserving 0.0 on coastal terrain and CHMs.",
                "always": "Treats every exact 0.0 pixel as empty background/no-data.",
                "off": "Keeps all 0.0 pixel values as real measurements.",
            },
            "description": "How outer or untagged 0.0 values should be treated on import.",
            "impact": "Removes black/solid square collars around external GeoTIFF tiles so they overlay cleanly.",
            "group": "Data",
        },
        "nodata_override": {
            "type": "str",
            "default": "",
            "label": "Extra no-data values",
            "description": "Optional comma-separated values to treat as empty/no-data on import (for example: 0, -32768).",
            "impact": "Use when an external GeoTIFF has empty border pixels filled with a custom number that is not declared in its header.",
            "group": "Data",
            "advanced": True,
        },
    },
}


def barrier_input_raster(ctx: dict) -> dict:
    """Import an existing GeoTIFF raster into the session."""
    return barrier_input_file(ctx, _INPUT_TARGET)
