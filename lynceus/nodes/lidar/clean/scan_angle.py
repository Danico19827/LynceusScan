# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Scan Angle filter.

Keeps points whose scan angle (off-nadir degrees) falls inside the
configured range. High scan angles produce stretched, low-signal returns
with poor vertical accuracy at the tile edges and are prime terrain-noise
candidates when the flight was acquired with a wide field of view.
"""

from __future__ import annotations

from lynceus.nodes._point_source import MissingDimension, run_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.scan_angle"
NODE_NAME = "Scan Angle"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Scan Angle</b> -- Wide-Angle Swath Trimming<br><br>"
    "Filters points acquired far off to the side of the flight line (wide scan "
    "angles), where laser beams hit at oblique angles with lower accuracy and "
    "weaker ground penetration.<br><br>"
    "<b>How it works:</b> Reads the off-nadir angle in degrees for each point "
    "(supporting both LAS 1.4 and legacy formats) and tags or deletes points "
    "outside your angular window.<br><br>"
    "<b>Tips:</b> Narrowing to between -25 and +25 deg (when multiple flight "
    "lines overlap well) gives cleaner terrain accuracy, though trimming too "
    "tightly can open gaps along outer swath edges."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_scan_angle",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_scan",
    "output_globs": ("clean_scan/**/*.laz",),
    "config_schema": {
        "min_angle": {
            "type": "float",
            "default": -90.0,
            "minimum": -180.0,
            "maximum": 180.0,
            "label": "Minimum scan angle (deg)",
            "description": "Lowest accepted angle in degrees from straight down (nadir = 0 deg).",
            "impact": "Move closer to 0 (e.g. -30 deg) to discard noisy outer left swath edges when nearby flight lines still cover the ground.",
            "group": "Angle Range",
        },
        "max_angle": {
            "type": "float",
            "default": 90.0,
            "minimum": -180.0,
            "maximum": 180.0,
            "label": "Maximum scan angle (deg)",
            "description": "Highest accepted angle in degrees from straight down (nadir = 0 deg).",
            "impact": "Move closer to 0 (e.g. +30 deg) to drop stretched right-edge returns and improve bare-earth precision.",
            "group": "Angle Range",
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
                "classify": "Tags wide-angle points without deleting them so you can verify swath coverage first.",
                "remove": "Removes wide-angle returns immediately from downstream processing.",
            },
            "description": "Whether extreme-angle returns are tagged or deleted permanently.",
            "impact": "Tagging lets you inspect swath coverage in the 2D/3D viewers before discarding outer edges.",
            "group": "Behavior",
        },
        "protect_ground": {
            "type": "bool",
            "default": True,
            "label": "Protect existing ground (class 2)",
            "description": "Keeps previously classified ground points (class 2) untouched regardless of scan angle.",
            "impact": "Leave enabled unless you intentionally want wide-angle ground returns reclassified.",
            "group": "Behavior",
            "visible_when": {"action": "classify"},
        },
        "target_class": {
            "type": "int",
            "default": 7,
            "minimum": 0,
            "maximum": 31,
            "label": "Assigned class ID",
            "description": "ASPRS classification number written onto trimmed wide-angle points.",
            "impact": "Class 7 is the common ASPRS noise/excluded class tag.",
            "group": "Output",
            "advanced": True,
            "visible_when": {"action": "classify"},
        },
    },
}




def tile_scan_angle(tile: dict, ctx: dict) -> dict:
    """Filter points by scan angle (off-nadir trimming or tagging)."""
    import numpy as np

    def mask_fn(record) -> np.ndarray:
        dims = set(record.point_format.dimension_names)
        if "scan_angle" in dims:
            raw = np.asarray(record.scan_angle, dtype=np.float32)
            if raw.size == 0:
                return np.zeros(0, dtype=bool)
            # Scale decision on a sample: a full-tile nanmax costs extra
            # passes, and a single wild value must not rescale the tile.
            # (A wild value outside the sample is treated as degrees and
            # may be tagged — conservative and documented.)
            sample = raw[:min(raw.size, 1 << 16)]
            if np.nanmax(np.abs(sample)) <= 90.0:
                angle = raw
            else:
                angle = raw * np.float32(0.006)
        elif "scan_angle_rank" in dims:
            angle = np.asarray(record.scan_angle_rank, dtype=np.float32)
        else:
            raise MissingDimension(
                "source has no scan_angle/scan_angle_rank dimension; "
                "points passed through unchanged"
            )
        lo = ctx.get("min_angle", -90.0)
        hi = ctx.get("max_angle", 90.0)
        return (angle >= lo) & (angle <= hi)

    return run_clean(
        tile, ctx, NODE_ID, "clean_scan", mask_fn,
        cls_value=int(ctx.get("target_class", 7)),
        protect_ground=bool(ctx.get("protect_ground", True)),
    )