# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Train Pattern Model (few-shot learning from positive/negative polygons)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.ml.train_pattern_model"
NODE_NAME = "Train Pattern Model"
NODE_CATEGORY = "Geospatial/ML"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Train Pattern Model</b> -- Learn Patterns from Example Polygons<br><br>"
    "Trains a reusable <code>.lxm</code> pattern-detection model from user-drawn "
    "example polygons (e.g. 20 crops, weeds, buildings, or burn patches) over a "
    "<b>Point Cloud</b> and/or <b>Raster / Imagery</b> stack.<br><br>"
    "<b>How it works:</b> Extracts vertical/LiDAR features (height, local "
    "elevation, intensity, RGB, injected <code>ExtraBytes</code> indices) and "
    "raster bands, plus the geometric scale and shape of your polygons. Connect "
    "<b>Negative Polygons</b> when you want explicit contrast against lookalikes, "
    "or leave it unconnected to sample the background automatically.<br><br>"
    "<b>Tips:</b> Wire the output into <b>Detect Patterns</b> to classify the "
    "remaining objects and label the point cloud."
)

INPUTS = (
    PortDef(PortType.VECTOR, "Positive Polygons"),
    PortDef(PortType.VECTOR, "Negative Polygons", required=False),
    PortDef(PortType.VECTOR, "Extra Positive Polygons", required=False),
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
    PortDef("ml_model", "Trained Model"),
    PortDef(PortType.TABLE, "Metrics Table"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_train_pattern_model",
    "point_cloud_export": True,
    "output_files": {
        "ml_model": "pattern_model.lxm",
        "table": "training_metrics.csv",
    },
    "output_globs": ("pattern_model.lxm", "training_metrics.csv"),
    "config_schema": {
        "label_field": {
            "type": "str",
            "default": "",
            "label": "Label column (optional, single-layer mode)",
            "description": "Optional attribute column in Positive Polygons where values like 0/neg/false mark negative samples in the same file.",
            "group": "Training",
        },
        "ignore_classes": {
            "type": "str",
            "default": "7, 18",
            "label": "Ignore LAS classes",
            "description": "Comma-separated ASPRS classes excluded from training polygons and background (e.g. '2, 7, 18' to ignore Ground and noise).",
            "group": "Training",
        },
        "use_geometric_features": {
            "type": "bool",
            "default": False,
            "label": "Use multi-scale 3D geometry (covariance)",
            "description": "Adds density-invariant 3D shape features (verticality, linearity, planarity, sphericity) from point_features.py.",
            "group": "Features",
            "advanced": True,
        },
        "feature_radii": {
            "type": "str",
            "default": "0.5, 1, 2",
            "label": "Geometry radii (m)",
            "description": "Comma-separated neighborhood radii for 3D geometric features.",
            "group": "Features",
            "advanced": True,
        },
    },
}


_VEC_EXTS = (".gpkg", ".geojson", ".shp", ".fgb")


def barrier_train_pattern_model(ctx: dict) -> dict:
    """Train pattern_model.lxm + training_metrics.csv from wired inputs."""
    from lynceus.processing.pattern_ml import train_pattern_model

    in1 = str(ctx.get("in1_path") or "").strip()
    in2 = str(ctx.get("in2_path") or "").strip()
    updated = dict(ctx)
    if in1 and Path(in1).suffix.lower() in _VEC_EXTS:
        updated["neg_vector_path"] = in1
    if in2 and Path(in2).suffix.lower() in _VEC_EXTS:
        updated["extra_pos_vector_path"] = in2
    return train_pattern_model(updated)
