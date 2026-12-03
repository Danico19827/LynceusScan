# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Filter by Return (keep by pulse position).

Keeps only the selected returns of each pulse and physically deletes the
rest. Return counts come from the file itself (return_number /
number_of_returns on LAS 1.4, return_num / num_returns on legacy
formats, auto-detected); sources without return dimensions pass through
with a warning instead of breaking the run.
"""

from __future__ import annotations

from lynceus.nodes._point_source import MissingDimension, run_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.return_filter"
NODE_NAME = "Filter by Return"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Filter by Return</b> -- Select by Laser Pulse Echo<br><br>"
    "Keeps points based on their arrival order within each laser pulse -- "
    "such as <i>First returns</i> (treetops and roofs), <i>Last returns</i> "
    "(ground beneath leaves), <i>Single</i> (solid targets), or "
    "<i>Multiple</i> (porous foliage).<br><br>"
    "<b>How it works:</b> Reads each point's pulse return order and deletes "
    "returns that do not match your choice (supports both LAS 1.4 and older "
    "LAS formats).<br><br>"
    "<b>Tips:</b> Keep <i>First returns</i> before surface mapping when you "
    "want clean upper-canopy surfaces, or isolate <i>Last returns</i> to focus "
    "on ground-penetrating echoes under trees."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_return_filter",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_returns",
    "output_globs": ("clean_returns/**/*.laz",),
    "config_schema": {
        "return_mode": {
            "type": "str",
            "default": "first",
            "label": "Returns to keep",
            "options": [
                ("First returns (upper surface / canopy top)", "first"),
                ("Last returns (deepest / ground-reaching)", "last"),
                ("Single returns only (solid hard surfaces)", "single"),
                ("Multiple returns only (foliage / wires)", "multiple"),
            ],
            "option_hints": {
                "first": "Keeps return #1 of every laser shot -- outlines roofs, outer canopy, and exposed terrain cleanly.",
                "last": "Keeps the final echo of every laser shot -- ignores upper branches and favors echoes reaching near the ground.",
                "single": "Keeps only pulses with a single echo -- highlights solid pavement, roofs, and open bare ground.",
                "multiple": "Keeps only echoes from pulses that split two or more times -- highlights tree crowns, understory, and power lines.",
            },
            "description": "Which laser pulse return order to keep.",
            "impact": "Non-matching returns are deleted from this branch; wire an untouched branch from Load LAS/LAZ if another product needs all echoes.",
            "group": "Returns",
        },
    },
}




def tile_return_filter(tile: dict, ctx: dict) -> dict:
    """Keep selected returns per pulse; drop the rest unconditionally."""
    import numpy as np

    def mask_fn(record) -> np.ndarray:
        dims = set(record.point_format.dimension_names)
        if "return_number" in dims and "number_of_returns" in dims:
            ret = np.asarray(record.return_number, dtype=np.int64)
            num = np.asarray(record.number_of_returns, dtype=np.int64)
        elif "return_num" in dims and "num_returns" in dims:
            # Legacy PDRF 0-5 carry the same pulse position under
            # shorter dimension names (auto-detected like scan_angle).
            ret = np.asarray(record.return_num, dtype=np.int64)
            num = np.asarray(record.num_returns, dtype=np.int64)
        else:
            raise MissingDimension(
                "source has no return dimensions; return filtering skipped"
            )
        mode = str(ctx.get("return_mode", "first"))
        if mode == "first":
            return ret == 1
        if mode == "last":
            return ret == num
        if mode == "single":
            return num == 1
        if mode == "multiple":
            return num > 1
        raise ValueError(f"{NODE_ID}: unknown return_mode {mode!r}")

    return run_clean(tile, ctx, NODE_ID, "clean_returns", mask_fn,
                     force_remove=True)
