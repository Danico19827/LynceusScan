# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Terrain Derivatives (strategy family: Horn 1981 operators).

This is a *strategy node*: its ports/capabilities come from the derivative
variant selected in the config (`strategy` key). With no derivative the
node is inert (no ports). Variants are the `terrain_derivative_*` modules
whose ``VARIANT_OF`` points back to this node id; each reads one wired DTM
mosaic and writes one raster product (slope/aspect/hillshade) as a
barrier task. Fingerprints (strategy included) keep derivatives from ever
sharing reuse.
"""

from __future__ import annotations

from lynceus.nodes._variants import STRATEGY_FIELD

NODE_ID = "lynceus.nodes.raster.ops.terrain_derivatives"
NODE_NAME = "Terrain Derivatives"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Terrain Derivatives</b> -- Slope, Aspect, Shading &amp; Relief"
    "<br><br>Derives terrain shape and lighting surfaces from a Digital Terrain "
    "Model (DTM): slope steepness, compass direction (aspect), single-sun and "
    "multi-directional hillshade, ruggedness (TRI), topographic position (TPI), "
    "roughness, and curvature.<br><br>"
    "<b>How it works:</b> Choose the surface you want from the selector on the "
    "node or in <b>Method</b> below. Each pixel is computed from its immediate "
    "3x3 neighborhood, leaving the outer 1-pixel rim and empty neighbors blank."
    "<br><br><b>Tips:</b> Connect a bare-earth DTM rather than a DSM for clean "
    "landform metrics. <i>Multidirectional Hillshade</i> reveals subtle gullies and "
    "terraces without dark shadow blind spots, while <i>TPI</i> and "
    "<i>Curvature</i> highlight ridges, channels, and breaks in slope."
)

INPUTS = ()
OUTPUTS = ()

PROCESSING_SPECS = {
    # Working-set estimate for the dispatch gate (executor): Horn holds the
    # input plus ~4 float64 arrays of raster size (output + 2 gradients +
    # temporaries), so peak is ~10x the on-disk float32 bytes. Declared once
    # on the inert base; every variant inherits it through the spec overlay.
    "memory_factor": 10.0,
    # Mode-aware dispatch in float64 DEM cells (5 copies direct, window
    # peak when streaming): the gate budgets the peak of the mode that
    # runs instead of serializing every derivative. Inherited likewise.
    "merge_copies": 5.0,
    "merge_cell_bytes": 8,
    "config_schema": {
        STRATEGY_FIELD: {
            "type": "str",
            "default": "slope",
            "label": "Terrain derivative",
            "option_hints": {
                "slope": "Steepness in degrees (0 = flat, 90 = vertical). Useful for erosion risk, drainage, and access planning.",
                "aspect": "Compass direction slopes face clockwise from north (0 = N, 90 = E, 180 = S, 270 = W). Useful for sunlight and microclimate analysis.",
                "hillshade": "Shaded 3D relief lit from one sun angle and direction (0-255 brightness). Classic background layer for cartography.",
                "multidirectional_hillshade": "Shaded relief lit from four directions at once so gullies and slopes stay readable without harsh dark shadows.",
                "curvature": "Measures how slope bends: positive on convex ridges, negative in concave valleys and gullies, zero on flat ramps.",
                "tri": "Terrain Ruggedness Index: average height difference around each pixel. Highlights cliffs, rocks, and rough terrain.",
                "tpi": "Topographic Position Index: elevation compared to surrounding neighbors (positive on ridges/peaks, negative in valleys).",
                "roughness": "Local height range (max minus min across neighbors) showing surface unevenness in meters.",
            },
            "description": (
                "Selects which terrain surface this node computes and updates its "
                "ports and available settings accordingly."
            ),
            "impact": (
                "Changing the derivative updates the node's ports and parameters, "
                "which resets existing wire connections on this node."
            ),
            "group": "Method",
        }
    },
}


