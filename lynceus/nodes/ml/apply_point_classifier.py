# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Apply Point Classifier (label points of one learned class)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import clean_out_path, point_src, read_cloud
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.ml.apply_point_classifier"
NODE_NAME = "Apply Point Classifier"
NODE_CATEGORY = "Geospatial/ML"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Apply Point Classifier</b> -- Label the Learned Class in Any Cloud<br><br>"
    "Applies a model from <b>Train Point Classifier</b> to a point cloud, "
    "classified or not, and assigns the learned class code to every point whose "
    "probability reaches <b>Minimum confidence</b>.<br><br>"
    "<b>How it works:</b> Computes the same density-normalised 3D neighbourhood "
    "features used in training, predicts a probability per point and stores it as "
    "the <code>class_prob</code> scalar so you can colour the cloud by confidence "
    "in the 3D viewer. Points below the threshold keep their original class.<br><br>"
    "<b>Tips:</b> Raise the confidence to remove false positives, or lower it to "
    "recover missed points."
)

INPUTS = (
    PortDef(PortType.POINT_CLOUD, "Point Cloud"),
    PortDef("ml_model", "Trained Model", required=False),
)
OUTPUTS = (PortDef(PortType.POINT_CLOUD, "Classified Cloud"),)

PROCESSING_SPECS = {
    "tile_task": "tile_apply_point_classifier",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "ml_classified",
    "output_globs": ("ml_classified/**/*.laz",),
    "tile_weight_factor": 3.0,
    "config_schema": {
        "min_confidence": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.05,
            "maximum": 0.99,
            "label": "Minimum confidence",
            "description": "Probability a point needs to receive the learned class.",
            "group": "Detection",
        },
        "output_class_code": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 255,
            "label": "Output class code (0 = same as trained)",
            "description": "LAS class written to detected points. 0 keeps the class the model was trained on. LAS 1.2/1.3 (formats 0-5) support 0-31; LAS 1.4 (formats 6-10) supports 0-255.",
            "group": "Detection",
        },
        "protect_classes": {
            "type": "str",
            "default": "2",
            "label": "Protect classes (comma-separated)",
            "description": "Existing LAS class codes never overwritten by this classifier (e.g. '2' keeps Ground untouched).",
            "group": "Detection",
        },
        "voxel_predict": {
            "type": "bool",
            "default": True,
            "label": "Predict once per fine voxel (faster)",
            "description": "Scores each occupied finest voxel once and broadcasts the probability to points in that voxel. Disable for exact per-point scoring.",
            "group": "Detection",
        },
        "upgrade_to_las14": {
            "type": "bool",
            "default": True,
            "label": "Upgrade legacy LAS to 1.4 if needed",
            "description": "Automatically upgrades LAS 1.2/1.3 (formats 0-5) to LAS 1.4 (format 6 or 7 with RGB) when the model writes classes > 31.",
            "group": "Detection",
        },
        "model_file": {
            "type": "file",
            "default": "",
            "label": "Saved model file (.lxm, optional)",
            "file_filter": "Lynceus Model (*.lxm);;All Files (*)",
            "description": "Used when no Trained Model node is connected.",
            "group": "Model",
        },
    },
}


def tile_apply_point_classifier(tile: dict, ctx: dict) -> dict:
    """Classify one tile and write it with ``class_prob`` as an extra dimension."""
    import laspy
    import numpy as np

    from lynceus.processing import point_classifier, provenance
    from lynceus.processing.point_features import copy_dimensions, parse_int_list, wrap_record
    from lynceus.processing.tiler import _laz_backend

    out_path = clean_out_path(tile, ctx, "ml_classified")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    model_path = str(ctx.get("in1_path") or ctx.get("model_file") or "").strip()
    estimator, meta = point_classifier.load_model(model_path)
    min_conf = float(ctx.get("min_confidence", 0.5) or 0.5)
    out_class = int(ctx.get("output_class_code", 0) or 0) or int(meta["target_class"])
    protected = list(parse_int_list(ctx.get("protect_classes", "2")))

    cloud, header, scales, offsets = read_cloud(point_src(tile, ctx))
    fmt_id = int(header.point_format.id)
    out_version = str(header.version)
    out_fmt_id = fmt_id
    warnings: list[str] = []
    upgrade = bool(ctx.get("upgrade_to_las14", True))
    is_multiclass = meta.get("mode") == "multiclass"
    needs_las14 = (
        (not is_multiclass and out_class > 31)
        or (
            is_multiclass
            and any(int(c) > 31 for c in (meta.get("classes") or []))
        )
    )
    if fmt_id <= 5 and needs_las14:
        if not upgrade:
            raise RuntimeError(
                f"{NODE_ID}: target cloud is LAS format {fmt_id} (max class 31) "
                "but model writes classes > 31. Enable 'Upgrade legacy LAS to 1.4 if needed' "
                "or remap classes during training."
            )
        has_rgb = {"red", "green", "blue"} <= set(header.point_format.dimension_names)
        out_version = "1.4"
        out_fmt_id = 7 if has_rgb else 6
        warnings.append(
            f"{tile['tile_id']}: upgraded LAS {header.version} (PDRF {fmt_id}) "
            f"to LAS 1.4 (PDRF {out_fmt_id}) to preserve classes > 31."
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)

    new_header = laspy.LasHeader(version=out_version, point_format=out_fmt_id)
    new_header.offsets = np.asarray(offsets).copy()
    new_header.scales = np.asarray(scales).copy()
    has_prob = False
    for extra in list(header.point_format.extra_dimensions):
        has_prob |= extra.name == "class_prob"
        new_header.add_extra_dim(
            laspy.ExtraBytesParams(
                name=extra.name,
                type=extra.dtype,
                description=getattr(extra, "description", "") or "",
            )
        )
    if not has_prob:
        new_header.add_extra_dim(
            laspy.ExtraBytesParams(
                name="class_prob", type=np.float32, description="Point classifier probability"
            )
        )
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    provenance.fill_las_header(new_header, prov_doc)

    n_pts = int(cloud.shape[0])
    out_rec = laspy.ScaleAwarePointRecord.zeros(
        n_pts,
        point_format=new_header.point_format,
        scales=new_header.scales,
        offsets=new_header.offsets,
    )
    matched = 0
    if n_pts:
        src_rec = wrap_record(cloud, header, scales, offsets)
        copy_dimensions(src_rec, out_rec)
        classes = np.asarray(out_rec["classification"]).copy()
        elig_mask = ~np.isin(classes, protected) if protected else None
        pred_codes, proba = point_classifier.predict_classes(
            estimator,
            meta,
            src_rec,
            workers=1,
            mask=elig_mask,
            voxel_predict=bool(ctx.get("voxel_predict", True)),
            single_thread=True,
        )
        del src_rec, cloud
        hit = proba >= min_conf
        if elig_mask is not None:
            hit &= elig_mask
        matched = int(hit.sum())
        if is_multiclass:
            classes[hit] = pred_codes[hit]
        else:
            classes[hit] = out_class
        out_rec["classification"] = classes
        out_rec["class_prob"] = proba

    with laspy.open(
        str(out_path), mode="w", header=new_header, laz_backend=_laz_backend()
    ) as writer:
        writer.write_points(out_rec)
    res_payload: dict = {
        "tile_id": tile["tile_id"],
        "node": NODE_ID,
        "output": out_path,
        "classified": matched,
    }
    if warnings:
        res_payload["warnings"] = warnings
    return res_payload
