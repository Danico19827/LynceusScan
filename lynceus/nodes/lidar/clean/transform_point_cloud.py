# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Transform Point Cloud (translation, Z-rotation, scaling, LAS offsets)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes._point_source import clean_out_path, point_src, read_cloud
from lynceus.nodes.ports import PortType
from lynceus.processing import provenance
from lynceus.processing.tiler import _laz_backend

NODE_ID = "lynceus.nodes.lidar.clean.transform_point_cloud"
NODE_NAME = "Transform Point Cloud"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Transform Point Cloud</b> -- Shift, Rotate &amp; Scale 3D Coordinates<br><br>"
    "Applies deterministic 3D coordinate transformations per tile: translation "
    "(<code>dx</code>, <code>dy</code>, <code>dz</code>), horizontal rotation around "
    "the Z axis (degrees), and axis scaling (e.g. feet to meters conversion or "
    "vertical datum shift).<br><br>"
    "<b>How it works:</b> Updates LAS header offsets cleanly to prevent integer "
    "precision overflow and copies all ASPRS attributes intact.<br><br>"
    "<b>Tips:</b> Use <code>dz</code> for simple geoid/elevation offset shifts or "
    "<code>scale_xy/z = 0.3048</code> to convert survey feet into meters."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_transform_point_cloud",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "transformed",
    "output_globs": ("transformed/**/*.laz",),
    "config_schema": {
        "dx": {"type": "float", "default": 0.0, "minimum": -10000000.0, "maximum": 10000000.0, "label": "Shift X (dx)", "group": "Translation"},
        "dy": {"type": "float", "default": 0.0, "minimum": -10000000.0, "maximum": 10000000.0, "label": "Shift Y (dy)", "group": "Translation"},
        "dz": {"type": "float", "default": 0.0, "minimum": -100000.0, "maximum": 100000.0, "label": "Shift Z (dz, elevation offset)", "group": "Translation"},
        "rot_z_deg": {"type": "float", "default": 0.0, "minimum": -360.0, "maximum": 360.0, "label": "Rotation around Z (degrees, CCW)", "group": "Rotation & Scale"},
        "pivot_x": {"type": "float", "default": 0.0, "minimum": -100000000.0, "maximum": 100000000.0, "label": "Pivot X (for rotation)", "group": "Rotation & Scale", "advanced": True},
        "pivot_y": {"type": "float", "default": 0.0, "minimum": -100000000.0, "maximum": 100000000.0, "label": "Pivot Y (for rotation)", "group": "Rotation & Scale", "advanced": True},
        "scale_x": {"type": "float", "default": 1.0, "minimum": 0.0001, "maximum": 10000.0, "label": "Scale factor X", "group": "Rotation & Scale", "advanced": True},
        "scale_y": {"type": "float", "default": 1.0, "minimum": 0.0001, "maximum": 10000.0, "label": "Scale factor Y", "group": "Rotation & Scale", "advanced": True},
        "scale_z": {"type": "float", "default": 1.0, "minimum": 0.0001, "maximum": 10000.0, "label": "Scale factor Z", "group": "Rotation & Scale", "advanced": True},
    },
}


def tile_transform_point_cloud(tile: dict, ctx: dict) -> dict:
    """Apply 3D translation, Z-rotation, and scaling to a point cloud tile."""
    import laspy
    import numpy as np

    src = point_src(tile, ctx)
    out = clean_out_path(tile, ctx, "transformed")
    dx = float(ctx.get("dx", 0.0) or 0.0)
    dy = float(ctx.get("dy", 0.0) or 0.0)
    dz = float(ctx.get("dz", 0.0) or 0.0)
    rot_deg = float(ctx.get("rot_z_deg", 0.0) or 0.0)
    px = float(ctx.get("pivot_x", 0.0) or 0.0)
    py = float(ctx.get("pivot_y", 0.0) or 0.0)
    sx = float(ctx.get("scale_x", 1.0) or 1.0)
    sy = float(ctx.get("scale_y", 1.0) or 1.0)
    sz = float(ctx.get("scale_z", 1.0) or 1.0)

    cloud, header, scales, offsets = read_cloud(src)
    n_pts = len(cloud)
    prov_doc = provenance.build_provenance(ctx, Path(out).name)

    if n_pts == 0:
        from lynceus.nodes._point_source import write_clean_laz

        write_clean_laz(out, cloud, header, scales, offsets, metadata=prov_doc)
        provenance.write_sidecar(out, prov_doc, {"tile_id": tile["tile_id"], "points": 0})
        return {"tile_id": tile["tile_id"], "file": out, "points": 0}

    rec = laspy.ScaleAwarePointRecord(cloud, header.point_format, scales=scales, offsets=offsets)
    x = np.asarray(rec.x, dtype=np.float64) * sx
    y = np.asarray(rec.y, dtype=np.float64) * sy
    z = np.asarray(rec.z, dtype=np.float64) * sz

    if rot_deg != 0.0:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx = x - px
        ry = y - py
        x = px + (c * rx - s * ry)
        y = py + (s * rx + c * ry)

    x = x + dx
    y = y + dy
    z = z + dz

    new_offsets = np.array([math.floor(float(x.min())), math.floor(float(y.min())), math.floor(float(z.min()))], dtype=np.float64)
    new_header = laspy.LasHeader(version=header.version, point_format=header.point_format)
    new_header.offsets = new_offsets
    new_header.scales = scales
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    provenance.fill_las_header(new_header, prov_doc)

    out_rec = laspy.ScaleAwarePointRecord.zeros(n_pts, point_format=header.point_format, scales=scales, offsets=new_offsets)
    for dim in header.point_format.dimension_names:
        if dim not in {"X", "Y", "Z"}:
            out_rec[dim] = rec[dim]
    out_rec.x = x
    out_rec.y = y
    out_rec.z = z

    with laspy.open(str(out), mode="w", header=new_header, laz_backend=_laz_backend()) as writer:
        writer.write_points(out_rec)

    provenance.write_sidecar(
        out,
        prov_doc,
        {"tile_id": tile["tile_id"], "points": n_pts, "dx": dx, "dy": dy, "dz": dz, "rot_z_deg": rot_deg},
    )
    return {"tile_id": tile["tile_id"], "file": out, "points": n_pts}
