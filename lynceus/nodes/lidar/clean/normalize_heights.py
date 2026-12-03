# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Normalize Heights (height above ground).

Replaces Z with height above the wired DTM (bilinear sampling, exact on
slopes): vegetation and buildings read as height over ground. Points
without a ground datum follow an explicit policy: dropped by default
(absolute elevations must never travel as heights) or kept as an
opt-in. The classified stream is deliberately NOT re-emitted (a DTM over
normalized heights would surface heights as elevation): downstream
terrain products must use the pre-normalize stream.
"""

from __future__ import annotations

from lynceus.nodes._point_source import run_height_datum
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.clean.normalize_heights"
NODE_NAME = "Normalize Heights"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Normalize Heights</b> -- Convert Elevation to Height Above Ground<br><br>"
    "Subtracts terrain elevation (from a wired <i>DTM</i>) at every point so Z "
    "becomes true height above bare earth (ground sits near 0 m, a 15 m tree "
    "reads 15 m), preparing the cloud for forestry and building-height "
    "measurements.<br><br>"
    "<b>How it works:</b> Samples the connected <i>DTM</i> raster smoothly at "
    "each point's XY location and subtracts it from Z. Points outside DTM "
    "coverage are dropped by default so un-normalized elevations never mix "
    "with heights.<br><br>"
    "<b>Tips:</b> Keep a separate branch from before normalization for "
    "<i>Generate DTM</i> or elevation products -- downstream terrain models "
    "need real elevations, not height above ground."
)

INPUTS = (PortType.POINT_CLOUD, PortDef(PortType.RASTER, "DTM"))
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_normalize_heights",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "normalized",
    "output_globs": ("normalized/**/*.laz",),
    "config_schema": {
        "datum_policy": {
            "type": "str",
            "default": "drop",
            "label": "Points outside DTM coverage",
            "options": [
                ("Drop points without ground reference (safe)", "drop"),
                ("Keep un-normalized points with original Z", "keep"),
            ],
            "option_hints": {
                "drop": "Safest option: excludes edge points lacking a DTM height so absolute meters never disguise themselves as height above ground.",
                "keep": "Keeps every point in the file; points missing DTM coverage remain in raw elevation with a warning.",
            },
            "description": "What happens to points falling on empty (NoData) pixels or outside the wired DTM.",
            "impact": "Keep set to Drop when computing forestry metrics or canopy heights so un-normalized points do not skew percentiles.",
            "group": "Missing Ground Reference",
        },
        "datum_fill_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "label": "DTM edge tolerance (m)",
            "description": "Distance in meters to borrow ground height from the nearest valid DTM cell across tiny raster holes.",
            "impact": "Setting 0.5-1.5 m helps recover points along diagonal edges; large values invent flat ground inside real voids and flatten hillside heights.",
            "group": "Missing Ground Reference",
            "advanced": True,
        },
    },
}




def tile_normalize_heights(tile: dict, ctx: dict) -> dict:
    """Replace Z with height above the wired DTM (bilinear, exact)."""
    return run_height_datum(
        tile,
        ctx,
        node_id=NODE_ID,
        folder="normalized",
        mode="normalize",
        missing_dtm_hint="wire a DTM mosaic to normalize against",
    )
