# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Train Point Classifier (learn ONE LAS class from a classified cloud)."""

from __future__ import annotations

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.ml.train_point_classifier"
NODE_NAME = "Train Point Classifier"
NODE_CATEGORY = "Geospatial/ML"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Train Point Classifier</b> -- Learn One LAS Class from a Classified Cloud<br><br>"
    "Trains a gradient-boosted model that recognises a single class (for example "
    "<code>6</code> = Building) from an already-classified point cloud. Points of "
    "the <b>Target class</b> are positives; every other point is a negative, so "
    "<b>keep the other classes in the cloud</b>.<br><br>"
    "<b>How it works:</b> Describes every point by its 3D neighbourhood at several "
    "metric radii (linearity, planarity, verticality, height statistics, height "
    "above local ground) on a density-normalised copy of the cloud, so the model "
    "transfers between sparse and very dense clouds. Quality is measured on "
    "spatially separated blocks the model never saw during training.<br><br>"
    "<b>Tips:</b> Wire the output into <b>Apply Point Classifier</b> to classify "
    "another cloud, including unclassified ones."
)

INPUTS = (PortDef(PortType.POINT_CLOUD, "Classified Point Cloud", required=False),)
OUTPUTS = (
    PortDef("ml_model", "Trained Model"),
    PortDef(PortType.TABLE, "Metrics Table"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_train_point_classifier",
    "point_cloud_export": True,
    "output_files": {
        "ml_model": "point_classifier.lxm",
        "table": "point_classifier_metrics.csv",
    },
    "output_globs": ("point_classifier.lxm", "point_classifier_metrics.csv"),
    "config_schema": {
        "training_folder": {
            "type": "dir",
            "default": "",
            "label": "Training folder (multi-cloud LAS/LAZ, optional)",
            "description": "Folder containing multiple classified .las/.laz files. When set, trains on all clouds in the folder without wiring 14 loaders.",
            "group": "Training",
        },
        "target_classes": {
            "type": "str",
            "default": "",
            "label": "Target classes ('all', '2,5,6', or blank = single)",
            "description": "Leave blank to train a single class (Target class below). Enter 'all' or comma-separated codes (2+ classes) for multi-class training.",
            "group": "Training",
        },
        "class_remap": {
            "type": "str",
            "default": "",
            "label": "Class remap (optional, e.g. 64->20, 73->6)",
            "description": "Remap source class codes before training (useful when transferring LAS 1.4 classes >31 to legacy PDRF 0-5 clouds).",
            "group": "Training",
            "advanced": True,
        },
        "target_class": {
            "type": "int",
            "default": 6,
            "minimum": 0,
            "maximum": 255,
            "label": "Target class (LAS code, single mode)",
            "description": "ASPRS class code the model must learn when Target classes is blank.",
            "group": "Training",
        },
        "ignore_classes": {
            "type": "str",
            "default": "7, 18",
            "label": "Ignore classes (comma-separated)",
            "description": "Class codes excluded from training, usually noise (7 = Low point, 18 = High noise).",
            "group": "Training",
        },
        "feature_radii": {
            "type": "str",
            "default": "0.5, 1, 2, 4",
            "label": "Neighbourhood radii (m)",
            "description": "Metric radii used to describe each point's surroundings. Keep a fine radius (0.5 m) for thin stems and larger ones for context.",
            "group": "Features",
        },
        "use_intensity": {
            "type": "bool",
            "default": False,
            "label": "Use intensity",
            "description": "Adds normalised intensity as a feature. Leave off when the clouds come from different sensors.",
            "group": "Features",
            "advanced": True,
        },
        "use_returns": {
            "type": "bool",
            "default": False,
            "label": "Use return ratio",
            "description": "Adds return_number / number_of_returns. Not available in photogrammetric clouds.",
            "group": "Features",
            "advanced": True,
        },
        "use_rgb": {
            "type": "bool",
            "default": False,
            "label": "Use RGB color",
            "description": "Adds normalized RGB and Excess Green (ExG). Only enable for true color clouds (never pseudo-color labels).",
            "group": "Features",
            "advanced": True,
        },
        "max_samples_per_class": {
            "type": "int",
            "default": 200000,
            "minimum": 5000,
            "maximum": 2000000,
            "label": "Max samples per class",
            "description": "Upper bound of positive and of negative training points.",
            "group": "Training",
            "advanced": True,
        },
        "n_trees": {
            "type": "int",
            "default": 200,
            "minimum": 20,
            "maximum": 1000,
            "label": "Boosting iterations",
            "description": "Number of boosting rounds. More rounds fit finer detail but train slower.",
            "group": "Training",
            "advanced": True,
        },
        "validation_block_m": {
            "type": "float",
            "default": 50.0,
            "minimum": 5.0,
            "maximum": 1000.0,
            "label": "Validation block size (m)",
            "description": "Side of the square blocks used to split training and validation areas.",
            "group": "Validation",
            "advanced": True,
        },
        "validation_fraction": {
            "type": "float",
            "default": 0.25,
            "minimum": 0.1,
            "maximum": 0.5,
            "label": "Validation fraction",
            "description": "Share of blocks held out to measure precision, recall, F1 and IoU.",
            "group": "Validation",
            "advanced": True,
        },
        "min_class_f1": {
            "type": "float",
            "default": 0.10,
            "minimum": 0.0,
            "maximum": 0.9,
            "label": "Min class F1 to keep (multiclass)",
            "description": "In multiclass mode, classes with validation F1 below this threshold (or 0 validation support) are dropped before refitting the final model.",
            "group": "Validation",
        },
    },
}


def barrier_train_point_classifier(ctx: dict) -> dict:
    """Train point_classifier.lxm + point_classifier_metrics.csv."""
    from lynceus.processing.point_classifier import train_point_classifier

    return train_point_classifier(ctx)
