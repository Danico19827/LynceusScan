# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Detect Patterns (classify Point Cloud & vectorize matching objects)."""

from __future__ import annotations

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.ml.detect_patterns"
NODE_NAME = "Detect Patterns"
NODE_CATEGORY = "Geospatial/ML"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Detect Patterns</b> -- Find Matching Objects &amp; Classify Cloud<br><br>"
    "Applies a trained <code>.lxm</code> pattern model across a <b>Point Cloud</b> "
    "and/or <b>Raster / Imagery</b> stack to detect all matching objects, split "
    "touching instances using the learned object size, and classify matching "
    "points in the output <code>.laz</code>.<br><br>"
    "<b>How it works:</b> Computes match probability (<code>0-1</code>) per "
    "point/pixel, writes <b>Target Class Code</b> into LAS <code>Classification</code> "
    "plus <code>pattern_prob</code> as an <code>ExtraBytes</code> scalar, and "
    "exports separated polygons with confidence, area, and elevation stats.<br><br>"
    "<b>Tips:</b> You can also load a previously saved <code>.lxm</code> file via "
    "<b>Saved model file</b> without re-running training."
)

INPUTS = (
    PortDef("ml_model", "Trained Model", required=False),
    PortDef(PortType.POINT_CLOUD, "Point Cloud", required=False),
    PortDef(
        PortType.DATA,
        accepts=(PortType.RASTER, PortType.IMAGERY),
        name="Raster 1",
        required=False,
        dynamic=True,
    ),
)
OUTPUTS = (
    PortDef(PortType.VECTOR, "Detected Polygons"),
    PortDef(PortType.POINT_CLOUD, "Classified Cloud"),
    PortDef(PortType.RASTER, "Probability Map"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_detect_patterns",
    "point_cloud_export": True,
    "output_files": {
        "vector": "detected_patterns.gpkg",
        "point_cloud": "detected_cloud.laz",
        "raster": "pattern_probability.tif",
    },
    "output_globs": (
        "detected_patterns.gpkg",
        "detected_cloud.laz",
        "pattern_probability.tif",
    ),
    "qml": {
        "pattern_probability.tif": {"ramp": "probability"},
        "detected_patterns.gpkg": {"field": "confidence"},
    },
    "config_schema": {
        "target_class_code": {
            "type": "int",
            "default": 20,
            "minimum": 0,
            "maximum": 255,
            "label": "Target LAS class code (0-255)",
            "description": "ASPRS classification number assigned to detected points in the output point cloud.",
            "group": "Classification",
        },
        "protect_classes": {
            "type": "str",
            "default": "2",
            "label": "Protected classes",
            "description": "Comma-separated ASPRS class codes that will NEVER be overwritten or polygonized (e.g. 2 = Ground).",
            "group": "Classification",
        },
        "min_confidence": {
            "type": "float",
            "default": 0.55,
            "minimum": 0.05,
            "maximum": 0.99,
            "label": "Minimum confidence (0.05-0.99)",
            "description": "Minimum match probability required to classify points and generate polygons.",
            "group": "Detection",
        },
        "split_touching": {
            "type": "bool",
            "default": True,
            "label": "Split touching objects (learned size)",
            "description": "Separate adjacent/touching objects into individual polygons using the median diameter learned from training examples.",
            "group": "Detection",
        },
        "model_file": {
            "type": "file",
            "default": "",
            "label": "Saved model file (.lxm, optional)",
            "file_filter": "Lynceus Pattern Model (*.lxm);;All Files (*)",
            "description": "Optional path to a saved .lxm model when no Trained Model node is connected.",
            "group": "Model",
        },
    },
}


def barrier_detect_patterns(ctx: dict) -> dict:
    """Run pattern detection on Point Cloud and/or Rasters."""
    from lynceus.processing.pattern_ml import detect_patterns

    return detect_patterns(ctx)
