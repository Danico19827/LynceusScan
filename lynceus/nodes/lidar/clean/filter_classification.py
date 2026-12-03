# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Filter by Classification.

Finisher of the cleaning chain: keeps (or removes) only the points whose
LAS class is listed in ``classes``. Placed at the end of a tagging chain it
turns the tags produced by the range/noise nodes into actual deletion.
"""

from __future__ import annotations

from lynceus.nodes._point_source import run_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.filter_classification"
NODE_NAME = "Filter by Classification"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Filter by Classification</b> -- Keep or Delete Classes<br><br>"
    "Extracts specific ASPRS point classes (such as keeping only ground class "
    "2) or removes unwanted classes (such as deleting noise tagged as 7 or "
    "18).<br><br>"
    "<b>How it works:</b> Reads each point's ASPRS class ID and permanently "
    "keeps or deletes matching classes from the point stream.<br><br>"
    "<b>Tips:</b> Common ASPRS codes: <b>1</b> = Unclassified, <b>2</b> = "
    "Ground, <b>3-5</b> = Low/Medium/High Vegetation, <b>6</b> = Building, "
    "<b>7</b> = Low Noise, <b>9</b> = Water, <b>18</b> = High Noise. Pair with "
    "<i>Classify Noise</i> using <i>Remove</i> mode on classes <code>7,18</code>."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_filter_classification",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_class",
    "output_globs": ("clean_class/**/*.laz",),
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "keep",
            "label": "Filter action",
            "options": [
                ("Keep only listed classes", "keep"),
                ("Remove listed classes", "remove"),
            ],
            "option_hints": {
                "keep": "Drops everything except the classes listed below -- ideal for isolating pure ground (2) or buildings (6).",
                "remove": "Deletes the classes listed below while preserving all remaining points -- ideal for cleaning tagged noise (7,18).",
            },
            "description": "Whether the class list selects what stays or what gets deleted.",
            "impact": "Note that matching points are filtered permanently; keep an export branch earlier if you still need the full cloud.",
            "group": "Selection",
        },
        "classes": {
            "type": "str",
            "default": "2",
            "label": "Class IDs (comma-separated)",
            "description": "ASPRS classification numbers separated by commas (for example 2 or 7,18).",
            "impact": "Use 2 to isolate bare earth, 3,4,5 for vegetation only, or 7,18 (with Remove) to strip noise.",
            "group": "Selection",
        },
    },
}




def tile_filter_classification(tile: dict, ctx: dict) -> dict:
    """Cull points by their LAS class (this node never just tags)."""
    import numpy as np

    def mask_fn(record) -> np.ndarray:
        raw = str(ctx.get("classes", "2"))
        try:
            selected = {int(c) for c in raw.split(",") if c.strip()}
        except ValueError:
            raise ValueError(
                f"Filter by Classification: invalid classes {raw!r} "
                "(expected comma-separated integers, e.g. '2' or '7,18')"
            )
        # 256-entry LUT: classification is uint8, so one fancy-index lookup
        # replaces np.isin (sort/search) entirely.
        lut = np.zeros(256, dtype=bool)
        lut[[c for c in selected if 0 <= c <= 255]] = True
        cls = np.asarray(record.classification)
        keep = lut[cls]
        if ctx.get("mode", "keep") == "remove":
            return ~keep
        return keep

    return run_clean(
        tile, ctx, NODE_ID, "clean_class", mask_fn, force_remove=True
    )