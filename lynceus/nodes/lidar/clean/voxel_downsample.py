# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Voxel Grid Downsampling (3D spatial uniform thinning per voxel)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import clean_out_path, point_src, read_cloud, write_clean_laz
from lynceus.nodes.ports import PortType
from lynceus.processing import provenance

NODE_ID = "lynceus.nodes.lidar.clean.voxel_downsample"
NODE_NAME = "Voxel Grid Downsampling"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Voxel Grid Downsampling</b> -- Uniform 3D Point Spacing<br><br>"
    "Partitions 3D space into cubic voxels of size <code>voxel_size_m</code> and "
    "keeps one representative point per occupied voxel, normalizing extreme "
    "density variations from terrestrial scans (TLS), overlapping UAV strips, or "
    "mobile mapping without wiping out sparse vertical structure.<br><br>"
    "<b>How it works:</b> Keeps either the point closest to each voxel center "
    "(preserving exact real point attributes), the first point, or the voxel centroid.<br><br>"
    "<b>Tips:</b> Set <b>Voxel size</b> to <code>0.05</code>–<code>0.25 m</code> before "
    "3D metrics or meshing ultra-dense TLS/drone surveys."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_voxel_downsample",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "voxelized",
    "output_globs": ("voxelized/**/*.laz",),
    "config_schema": {
        "voxel_size_m": {
            "type": "float",
            "default": 0.25,
            "minimum": 0.01,
            "maximum": 50.0,
            "label": "Voxel cube size (m)",
            "description": "Edge length of each 3D spatial voxel cube in meters.",
            "impact": "Guarantees at most one output point per cubic voxel cell.",
            "group": "Voxel",
        },
        "representative": {
            "type": "str",
            "default": "nearest_to_center",
            "label": "Representative point per voxel",
            "options": [
                ("Closest real point to voxel center (preserves all attributes)", "nearest_to_center"),
                ("First point in voxel (fastest)", "first"),
                ("3D Centroid XYZ of points in voxel", "centroid"),
            ],
            "description": "How one point is selected inside each occupied 3D voxel.",
            "impact": "Closest-to-center and First keep exact LAS coordinates and attributes; Centroid averages XYZ.",
            "group": "Voxel",
        },
    },
}


def tile_voxel_downsample(tile: dict, ctx: dict) -> dict:
    """Downsample a point cloud tile to at most one point per 3D voxel."""
    import laspy
    import numpy as np

    src = point_src(tile, ctx)
    out = clean_out_path(tile, ctx, "voxelized")
    voxel = max(0.01, float(ctx.get("voxel_size_m", 0.25) or 0.25))
    mode = str(ctx.get("representative", "nearest_to_center") or "nearest_to_center").strip().lower()

    cloud, header, scales, offsets = read_cloud(src)
    n_pts = len(cloud)
    prov_doc = provenance.build_provenance(ctx, Path(out).name)

    if n_pts <= 1:
        write_clean_laz(out, cloud, header, scales, offsets, metadata=prov_doc)
        provenance.write_sidecar(out, prov_doc, {"tile_id": tile["tile_id"], "before": n_pts, "after": n_pts})
        return {"tile_id": tile["tile_id"], "file": out, "points": n_pts}

    rec = laspy.ScaleAwarePointRecord(cloud, header.point_format, scales=scales, offsets=offsets)
    x = np.asarray(rec.x, dtype=np.float64)
    y = np.asarray(rec.y, dtype=np.float64)
    z = np.asarray(rec.z, dtype=np.float64)

    ix = np.floor((x - float(x.min())) / voxel).astype(np.int64)
    iy = np.floor((y - float(y.min())) / voxel).astype(np.int64)
    iz = np.floor((z - float(z.min())) / voxel).astype(np.int64)

    coords_i = np.column_stack((ix, iy, iz))
    _uniq, first_idx, inv, counts = np.unique(
        coords_i,
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )

    if mode == "first":
        out_cloud = cloud[np.sort(first_idx)]
    elif mode == "nearest_to_center":
        cx = (ix.astype(np.float64) + 0.5) * voxel + float(x.min())
        cy = (iy.astype(np.float64) + 0.5) * voxel + float(y.min())
        cz = (iz.astype(np.float64) + 0.5) * voxel + float(z.min())
        dist2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
        order = np.argsort(inv, kind="mergesort")
        s_inv = inv[order]
        s_dist2 = dist2[order]
        diff = np.ones(n_pts, dtype=bool)
        diff[1:] = s_inv[1:] != s_inv[:-1]
        group_starts = np.flatnonzero(diff)
        ends = np.append(group_starts[1:], n_pts)
        best_pos = np.empty(len(group_starts), dtype=np.int64)
        for g_i, (s, e) in enumerate(zip(group_starts, ends, strict=True)):
            best_pos[g_i] = order[s + int(np.argmin(s_dist2[s:e]))]
        out_cloud = cloud[best_pos]
    else:
        n_vox = len(first_idx)
        mx = np.bincount(inv, weights=x, minlength=n_vox) / counts
        my = np.bincount(inv, weights=y, minlength=n_vox) / counts
        mz = np.bincount(inv, weights=z, minlength=n_vox) / counts
        out_cloud = cloud[first_idx].copy()
        out_rec = laspy.ScaleAwarePointRecord(out_cloud, header.point_format, scales=scales, offsets=offsets)
        out_rec.x = mx
        out_rec.y = my
        out_rec.z = mz
        out_cloud = out_rec.array

    write_clean_laz(out, out_cloud, header, scales, offsets, metadata=prov_doc)
    provenance.write_sidecar(
        out,
        prov_doc,
        {
            "tile_id": tile["tile_id"],
            "voxel_size_m": voxel,
            "before": n_pts,
            "after": len(out_cloud),
        },
    )
    return {"tile_id": tile["tile_id"], "file": out, "points": len(out_cloud)}
