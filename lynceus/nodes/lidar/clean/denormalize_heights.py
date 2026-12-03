# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Denormalize Heights (restore absolute elevation).

Inverse of Normalize Heights for clouds that arrive already normalized
(vendor deliveries, inherited projects): adds the wired DTM back
(``Z_abs = Z_norm + DTM``, same bilinear sampling), restoring absolute
elevation. Points without a ground datum follow an explicit policy:
dropped by default (a normalized height must never travel among absolute
ones) or kept as an opt-in. Like its sibling it does NOT re-emit the
classified stream: classes may exist in the file, but their provenance is
unknown.
"""

from __future__ import annotations

from lynceus.nodes._point_source import run_height_datum
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.clean.denormalize_heights"
NODE_NAME = "Denormalize Heights"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Denormalize Heights</b> -- Restore True Elevation<br><br>"
    "Reverses height normalization by adding the connected <i>DTM</i> elevation "
    "back onto each point's height (<code>Z = height + DTM</code>), restoring "
    "real elevations above sea level.<br><br>"
    "<b>How it works:</b> Samples the wired <i>DTM</i> at each point's XY "
    "location and adds it to Z. Useful when a dataset was delivered already "
    "height-normalized and you need absolute coordinates again.<br><br>"
    "<b>Tips:</b> Always wire the exact same DTM (same surface and resolution) "
    "that was used to normalize originally, or vertical offsets will be "
    "introduced."
)

INPUTS = (PortType.POINT_CLOUD, PortDef(PortType.RASTER, "DTM"))
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_denormalize_heights",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_dir": "denormalized",
    "output_globs": ("denormalized/**/*.laz",),
    "config_schema": {
        "datum_policy": {
            "type": "str",
            "default": "drop",
            "label": "Points outside DTM coverage",
            "options": [
                ("Drop points without ground reference (safe)", "drop"),
                ("Keep points with missing DTM unchanged", "keep"),
            ],
            "option_hints": {
                "drop": "Safest option: discards points outside the DTM so ground-relative values never mix with restored absolute elevations.",
                "keep": "Keeps all points and logs a warning where the DTM has no elevation value.",
            },
            "description": "What happens to points falling outside valid DTM pixels.",
            "impact": "Keep set to Drop when merging back into real-elevation terrain workflows.",
            "group": "Missing Ground Reference",
        },
        "datum_fill_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "label": "DTM edge tolerance (m)",
            "description": "Distance in meters to extend nearest valid DTM height across small internal holes before giving up.",
            "impact": "Small values (0.5-1.5 m) recover slight edge mismatches; keep at 0 unless minor voids are dropping valid points.",
            "group": "Missing Ground Reference",
            "advanced": True,
        },
    },
}




def tile_denormalize_heights(tile: dict, ctx: dict) -> dict:
    """Add the wired DTM back (Z_abs = Z_norm + DTM, bilinear)."""
    return run_height_datum(
        tile,
        ctx,
        node_id=NODE_ID,
        folder="denormalized",
        mode="denormalize",
        missing_dtm_hint="wire the DTM used to normalize (same resolution, same surface)",
    )
