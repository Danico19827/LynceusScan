# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Filter by QA Flags (vendor overlap/synthetic culling).

Removes points carrying LAS 1.4 vendor QA flags (flight-line overlap,
synthetic) or isolates the overlap strips for separate processing. The
`withheld` flag needs no option: every cleaning node already excludes it
unconditionally. Key points are never touched (decimation protects them).
"""

from __future__ import annotations

from lynceus.nodes._point_source import MissingDimension, run_clean
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.clean.filter_qa_flags"
NODE_NAME = "Filter by QA Flags"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Filter by QA Flags</b> -- Clean Survey Overlap &amp; Flags<br><br>"
    "Removes points marked by the data provider as flight-line overlap strips "
    "or synthetic/post-processed points -- or keeps only those overlap strips "
    "so you can inspect strip alignment.<br><br>"
    "<b>How it works:</b> Filters using LAS 1.4 quality-assurance bit flags "
    "(without changing ASPRS classification IDs); withheld points are always "
    "excluded automatically.<br><br>"
    "<b>Tips:</b> Removing flight-line overlap before point-density or forestry "
    "area metrics stops double-covered strip seams from inflating counts."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_filter_qa_flags",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "clean_flags",
    "output_globs": ("clean_flags/**/*.laz",),
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "remove_overlap",
            "label": "Quality flag filter",
            "options": [
                ("Remove flight-line overlap points", "remove_overlap"),
                ("Remove synthetic / modeled points", "remove_synthetic"),
                ("Remove both overlap and synthetic points", "remove_all_qa"),
                ("Keep ONLY overlap strips (strip audit)", "only_overlap"),
            ],
            "option_hints": {
                "remove_overlap": "Drops redundant points along adjacent flight seams so point density stays uniform for area metrics.",
                "remove_synthetic": "Drops synthetic filler points inserted artificially during post-processing.",
                "remove_all_qa": "Drops both overlap and synthetic flagged points, leaving only clean single-pass laser hits.",
                "only_overlap": "Keeps solely overlap zone points on a separate branch to compare elevation agreement between flight lines.",
            },
            "description": "Which LAS quality-assurance flags to filter.",
            "impact": "Matching points are dropped permanently. If a file has no overlap or synthetic flags, points pass through unchanged with a notice.",
            "group": "Flags",
        },
    },
}




def tile_filter_qa_flags(tile: dict, ctx: dict) -> dict:
    """Cull vendor-flagged points; drop them unconditionally."""
    import numpy as np

    def mask_fn(record) -> np.ndarray:
        dims = set(record.point_format.dimension_names)
        has_overlap = "overlap" in dims
        has_synthetic = "synthetic" in dims
        if not has_overlap and not has_synthetic:
            raise MissingDimension(
                "source has no overlap/synthetic dimensions; "
                "QA flag filtering skipped"
            )
        overlap = (np.asarray(record.overlap, dtype=bool) if has_overlap
                   else np.zeros(len(np.asarray(record.x)), dtype=bool))
        synthetic = (np.asarray(record.synthetic, dtype=bool) if has_synthetic
                     else np.zeros(len(np.asarray(record.x)), dtype=bool))
        mode = str(ctx.get("mode", "remove_overlap"))
        if mode == "remove_overlap":
            if not has_overlap:
                raise MissingDimension(
                    "source has no overlap dimension; QA flag filtering skipped"
                )
            return ~overlap
        if mode == "remove_synthetic":
            if not has_synthetic:
                raise MissingDimension(
                    "source has no synthetic dimension; QA flag filtering skipped"
                )
            return ~synthetic
        if mode == "remove_all_qa":
            return ~(overlap | synthetic)
        if mode == "only_overlap":
            if not has_overlap:
                raise MissingDimension(
                    "source has no overlap dimension; QA flag filtering skipped"
                )
            return overlap
        raise ValueError(f"{NODE_ID}: unknown mode {mode!r}")

    return run_clean(tile, ctx, NODE_ID, "clean_flags", mask_fn,
                     force_remove=True)
