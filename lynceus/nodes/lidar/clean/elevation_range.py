# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Elevation Range filter.

Keeps points whose Z falls inside [min_elevation, max_elevation]. Outliers
below the terrain (e.g. birds flying low, dropdown artifacts) and above the
survey (isolated wires/signals) are either tagged as noise (class 7,
non-destructive) or physically removed depending on ``action``.
"""

from __future__ import annotations

from lynceus.nodes._point_source import run_range_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.elevation_range"
NODE_NAME = "Elevation Range"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Elevation Range</b> -- Altitude Window Filter<br><br>"
    "Finds points outside an expected minimum-to-maximum elevation band -- "
    "catching impossible low spikes underground or high aerial returns from "
    "clouds, birds, or aircraft noise -- and tags or removes them.<br><br>"
    "<b>How it works:</b> Checks every point's Z elevation against your "
    "limits and either labels outliers safely as noise or deletes them right "
    "away.<br><br>"
    "<b>Tips:</b> Check your file's real min/max elevation first with <i>File "
    "Info</i> or the 3D viewer, then set bounds slightly wider than the lowest "
    "valley and highest treetop or antenna."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_elevation_range",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_elevation",
    "output_globs": ("clean_elevation/**/*.laz",),
    "config_schema": {
        "min_elevation": {
            "type": "float",
            "default": -100.0,
            "minimum": -100000.0,
            "maximum": 100000.0,
            "label": "Minimum elevation (m)",
            "description": "Lowest valid elevation in meters; points below are treated as outliers.",
            "impact": "Raise closer to your lowest valley floor to isolate deep underground glitch points; be careful not to cut deep river gorges.",
            "group": "Elevation Range",
        },
        "max_elevation": {
            "type": "float",
            "default": 100000.0,
            "minimum": -100000.0,
            "maximum": 100000.0,
            "label": "Maximum elevation (m)",
            "description": "Highest valid elevation in meters; points above are treated as outliers.",
            "impact": "Lower to catch high birds, clouds, or sensor ghosts above the tallest hilltop, tree crown, or building.",
            "group": "Elevation Range",
        },
        "action": {
            "type": "str",
            "default": "classify",
            "label": "Action on out-of-range points",
            "options": [
                ("Tag as noise class (keep points)", "classify"),
                ("Delete out-of-range points permanently", "remove"),
            ],
            "option_hints": {
                "classify": "Labels out-of-range points safely without deleting anything -- ideal while tuning thresholds.",
                "remove": "Deletes out-of-range points immediately from the point cloud.",
            },
            "description": "Whether out-of-range points are tagged or removed permanently.",
            "impact": "Tagging lets you verify cuts visually before culling; Deleting removes them immediately.",
            "group": "Behavior",
        },
        "protect_ground": {
            "type": "bool",
            "default": True,
            "label": "Protect existing ground (class 2)",
            "description": "Keeps previously classified ground points (class 2) untouched even if outside limits.",
            "impact": "Turn off if ground classification wrongly tagged an underground artifact as class 2 and you want to retag it.",
            "group": "Behavior",
            "visible_when": {"action": "classify"},
        },
        "target_class": {
            "type": "int",
            "default": 7,
            "minimum": 0,
            "maximum": 31,
            "label": "Assigned class ID",
            "description": "ASPRS classification number written onto out-of-range points.",
            "impact": "Standard ASPRS codes are 7 for low noise and 18 for high noise.",
            "group": "Output",
            "advanced": True,
            "visible_when": {"action": "classify"},
        },
    },
}




def tile_elevation_range(tile: dict, ctx: dict) -> dict:
    """Filter points by elevation (Z outlier removal or tagging)."""
    return run_range_clean(
        tile,
        ctx,
        NODE_ID,
        "clean_elevation",
        "z",
        "min_elevation",
        "max_elevation",
        -100.0,
        100000.0,
    )