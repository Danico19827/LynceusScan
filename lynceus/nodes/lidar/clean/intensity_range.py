# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Intensity Range filter.

Keeps points whose intensity falls inside [min_intensity, max_intensity].
Very low returns (weak backscatter, mostly noise far from the sensor) and
very high saturated returns can be tagged as noise or removed.
"""

from __future__ import annotations

from lynceus.nodes._point_source import run_range_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.intensity_range"
NODE_NAME = "Intensity Range"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Intensity Range</b> -- Return Strength Filter<br><br>"
    "Filters points by returned laser signal strength (intensity), tagging or "
    "removing extremely faint atmospheric noise or saturated bright glints.<br><br>"
    "<b>How it works:</b> Compares each point's intensity value against your "
    "minimum and maximum bounds and tags or deletes points outside that "
    "window.<br><br>"
    "<b>Tips:</b> Intensity units depend on your LiDAR sensor (often 0-255 or "
    "0-65535). Preview an <i>Intensity Orthophoto</i> or check <i>File Info</i> "
    "before raising the minimum so dark water or asphalt roads are not removed."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_intensity_range",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_intensity",
    "output_globs": ("clean_intensity/**/*.laz",),
    "config_schema": {
        "min_intensity": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 65535,
            "label": "Minimum intensity",
            "description": "Lowest valid signal intensity; fainter points are marked as outliers.",
            "impact": "Raises the floor to catch faint mist/edge noise, though cutting too aggressively can drop dark asphalt, wet soil, or calm water.",
            "group": "Intensity Range",
        },
        "max_intensity": {
            "type": "int",
            "default": 65535,
            "minimum": 0,
            "maximum": 65535,
            "label": "Maximum intensity",
            "description": "Highest valid signal intensity; brighter saturated returns are marked as outliers.",
            "impact": "Lower slightly if shiny roofs, traffic signs, or solar panels saturate the receiver and skew intensity maps.",
            "group": "Intensity Range",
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
                "classify": "Assigns a classification tag safely without losing any points.",
                "remove": "Deletes out-of-range points permanently from the stream.",
            },
            "description": "Whether weak or saturated returns are only tagged or removed permanently.",
            "impact": "Tagging lets you check affected points visually before deciding whether to delete them.",
            "group": "Behavior",
        },
        "protect_ground": {
            "type": "bool",
            "default": True,
            "label": "Protect existing ground (class 2)",
            "description": "Keeps previously classified ground points (class 2) untouched even if dark or bright.",
            "impact": "Recommended whenever filtering intensity on ground-classified data so dark asphalt roads are preserved.",
            "group": "Behavior",
            "visible_when": {"action": "classify"},
        },
        "target_class": {
            "type": "int",
            "default": 7,
            "minimum": 0,
            "maximum": 31,
            "label": "Assigned class ID",
            "description": "ASPRS classification number assigned to out-of-range points.",
            "impact": "Class 7 (low point / noise) is the standard ASPRS tag for weak intensity outliers.",
            "group": "Output",
            "advanced": True,
            "visible_when": {"action": "classify"},
        },
    },
}




def tile_intensity_range(tile: dict, ctx: dict) -> dict:
    """Filter points by intensity (weak/saturated return tagging or removal)."""
    return run_range_clean(
        tile,
        ctx,
        NODE_ID,
        "clean_intensity",
        "intensity",
        "min_intensity",
        "max_intensity",
        0,
        65535,
        clamp_bounds=(0, 65535),
    )