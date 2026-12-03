# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Classify Ground (strategy family: ground filtering algorithms).

This is a *strategy node*: its ports/capabilities come from the method
variant selected in the config (`strategy` key). With no method the node
is inert (no ports). Variants are the `classify_ground_*` modules whose
``VARIANT_OF`` points back to this node id; each declares the same
POINT_CLOUD in/out contract with its own algorithm, tile task and
parameters. All variants write the shared `classified/` stream, so
downstream nodes read it identically; fingerprints (strategy included)
keep methods from ever sharing reuse.
"""

from __future__ import annotations

from lynceus.nodes._variants import STRATEGY_FIELD

NODE_ID = "lynceus.nodes.lidar.terrain.classify_ground"
NODE_NAME = "Classify Ground"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Classify Ground</b> -- Bare-Earth Identification<br><br>"
    "Finds which LiDAR points hit the true terrain surface and marks them "
    "as ground (ASPRS class 2), separating bare earth from trees, shrubs, "
    "and buildings.<br><br>"
    "<b>How it works:</b> Pick a classification algorithm below (or right on "
    "the node card) to unlock the node ports and parameters:<br>"
    "&bull; <b>CSF</b> -- Best everyday starting point; works well on forests, slopes, and drone/photogrammetric clouds.<br>"
    "&bull; <b>PMF</b> -- Classic morphological filter for general terrain and mixed urban/vegetation scenes.<br>"
    "&bull; <b>SMRF</b> -- Fast, strict filter tailored to flat land, plains, and agricultural fields.<br>"
    "&bull; <b>MCC</b> -- Smooth curved surface fit designed for dense forest with sparse ground returns.<br>"
    "&bull; <b>ATIN</b> -- Progressive triangle mesh built from low seed points; excels on steep mountain terrain and big buildings.<br><br>"
    "<b>Tips:</b> Clean extreme noise spikes first with <i>Classify Noise</i>. "
    "Changing the algorithm updates this node's settings and resets its cable "
    "connections."
)

INPUTS = ()
OUTPUTS = ()

PROCESSING_SPECS = {
    "config_schema": {
        STRATEGY_FIELD: {
            "type": "str",
            "default": "csf",
            "label": "Ground filtering algorithm",
            "option_hints": {
                "": "Select a ground classification method to activate inputs, outputs, and algorithm controls.",
                "csf": "Cloth Simulation Filter: simulates an inverted cloth draped beneath the cloud. Great all-round default for forests, mixed slopes, and noisy scans.",
                "pmf": "Progressive Morphological Filter: removes above-ground objects step by step using growing windows. Reliable on mixed buildings and vegetation.",
                "smrf": "Simple Morphological Filter: uses a fixed height threshold across window sizes. Fast and clean on flat or gently rolling agricultural land.",
                "mcc": "Multiscale Curvature Classification: fits smooth thin-plate surfaces across three scales. Works well under dense tree canopy where ground points are scarce.",
                "atin": "Adaptive TIN Densification: grows a triangle mesh upward from the lowest seed points. Strong on rugged terrain and large flat-roofed buildings.",
            },
            "description": "Algorithm used to distinguish bare earth from trees, buildings, and objects.",
            "impact": "Each algorithm reveals its own tuning parameters and activates this node's ports. Switching algorithms clears existing connections on this node.",
            "group": "Method",
        }
    },
}


