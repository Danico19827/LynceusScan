# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node - Load LAS/LAZ file.

Source node: no inputs, produces a POINT_CLOUD stream (the file is split
into tiles internally for parallel processing). The tiling and segmentation
parameters live in this node's configuration: tiling shapes the single
per-source pass, segmentation runs the pipeline as sequential batches.
"""

from __future__ import annotations

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.source.load_las_laz"
NODE_NAME = "Load LAS/LAZ"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Load LAS/LAZ</b> -- Point Cloud Input<br><br>"
    "Loads one or more LAS/LAZ point cloud files and prepares them so the "
    "rest of the workflow can process even very large surveys reliably.<br><br>"
    "<b>How it works:</b> Reads points from disk, converts geographic or "
    "Web Mercator coordinates into metric coordinates (UTM) when needed, and "
    "divides the area into spatial blocks with a small overlap margin so "
    "trees and slopes along edges are processed cleanly.<br><br>"
    "<b>Tips:</b> Leave the default settings as they are to get started. For "
    "tall forests (over 25 m), raise the <i>Overlap margin</i> slightly. For "
    "massive surveys with limited RAM, open <i>Advanced options</i> to limit "
    "points per block or run in memory-safe batches."
)

INPUTS = ()
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "triggers_tiling": True,
    "output_port": "point_cloud",
    "config_schema": {
        "tile_size_m": {
            "type": "float",
            "default": 100.0,
            "minimum": 10.0,
            "maximum": 10000.0,
            "label": "Block size (m)",
            "description": "Width and height in meters of each processing block.",
            "impact": "Smaller blocks (50-100 m) distribute work well across CPU cores. Larger blocks reduce overlap redundancy on fast machines with plenty of RAM.",
            "group": "Tiling",
        },
        "buffer_m": {
            "type": "float",
            "default": 10.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Overlap margin (m)",
            "description": "Extra border added around each block so neighbor context is available.",
            "impact": "Prevents seams or cut-off crowns and hills at block borders. Raise to 15-20 m for tall canopy; set to 0 only for quick point counts.",
            "group": "Tiling",
        },
        "reproject_mode": {
            "type": "str",
            "default": "auto_utm",
            "label": "Coordinate system (CRS)",
            "options": [
                ("Automatic UTM (meters, recommended)", "auto_utm"),
                ("Keep original file coordinates", "source"),
                ("Force a specific EPSG / CRS", "custom"),
            ],
            "option_hints": {
                "auto_utm": "Converts geographic (lat/lon) or Web Mercator files into a local UTM metric system automatically; already-metric surveys stay untouched.",
                "source": "Keeps the exact coordinates stored in the file header with no reprojection.",
                "custom": "Reprojects all points into the EPSG or CRS code you type below (for example EPSG:32619).",
            },
            "description": "How coordinates are handled before metric measurements and grids run.",
            "impact": "Metric algorithms (resolutions, heights, search radii in meters) require a projected metric CRS. Leave on Automatic UTM unless you need a specific national grid.",
            "group": "Projection",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target EPSG / CRS code",
            "description": "Output coordinate reference system when forcing a custom CRS (for example EPSG:32719).",
            "impact": "Requires a valid CRS in the input file header; otherwise the run stops with an error rather than guessing coordinates.",
            "group": "Projection",
            "visible_when": {"reproject_mode": "custom"},
        },
        "max_points_per_tile": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 100_000_000,
            "label": "Max points per block",
            "description": "Upper limit of points in a single block (0 = no limit).",
            "impact": "Automatically subdivides ultra-dense blocks (for example UAV scans) so individual workers stay within memory limits. Try 3,000,000-5,000,000 on very dense clouds.",
            "group": "Tiling",
            "advanced": True,
        },
        "merge_sparse_below": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 10_000_000,
            "label": "Group sparse blocks below (pts)",
            "description": "Combines nearly empty edge blocks containing fewer than this many points (0 = off).",
            "impact": "Reduces file and task overhead on corridors or narrow flight strips. Dense areas remain split normally.",
            "group": "Tiling",
            "advanced": True,
        },
        "max_points_per_part": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 1_000_000_000,
            "label": "Max points per batch",
            "description": "Processes huge clouds in sequential batches capped at this point count (0 = all at once).",
            "impact": "Lowers peak RAM usage on massive multi-gigabyte projects by running one batch after another. Leave at 0 unless memory is tight.",
            "group": "Segmentation",
            "advanced": True,
        },
        "merge_segments": {
            "type": "bool",
            "default": True,
            "label": "Merge batches into one output",
            "description": "Combines results from all sequential batches into a single final map or point cloud.",
            "impact": "Keep enabled for one unified product. Disable only if your final mosaic would be too large for memory and you prefer separate per-batch files.",
            "group": "Segmentation",
            "advanced": True,
        },
    },
}

