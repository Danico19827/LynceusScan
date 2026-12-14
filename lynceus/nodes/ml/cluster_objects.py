# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Cluster Objects (DBSCAN) -> Polygons + Metrics Table."""

from __future__ import annotations

import csv
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.ml.cluster_objects"
NODE_NAME = "Cluster Objects (DBSCAN)"
NODE_CATEGORY = "Geospatial/ML"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Cluster Objects (DBSCAN)</b> -- Group Classified Points into Individual Objects<br><br>"
    "Clusters spatially close points (for example detected buildings, trunks, trees, "
    "poles, or weed patches) into individual object instances using <b>DBSCAN</b>.<br><br>"
    "<b>Outputs:</b><ul>"
    "<li><b>Object Polygons (.gpkg):</b> One footprint polygon per object with height, "
    "area, centroid, point count, and dominant class attributes.</li>"
    "<li><b>Object Metrics (.csv):</b> Tabular summary ready for spreadsheets or reports.</li>"
    "</ul>"
    "<b>Tips:</b> Set <i>Source classes</i> (e.g. <code>6</code> for buildings or <code>64</code> "
    "for trunks) and keep <i>Voxel thinning</i> &gt; 0 on dense clouds so clustering stays fast."
)

INPUTS = (PortDef(PortType.POINT_CLOUD, "Point Cloud"),)
OUTPUTS = (
    PortDef(PortType.VECTOR, "Object Polygons"),
    PortDef(PortType.TABLE, "Object Metrics"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_cluster_objects",
    "point_cloud_export": True,
    "output_files": {
        "vector": "objects.gpkg",
        "table": "objects_metrics.csv",
    },
    "output_globs": ("objects.gpkg", "objects_metrics.csv"),
    "config_schema": {
        "source_classes": {
            "type": "str",
            "default": "",
            "label": "Source classes (blank = all)",
            "description": "Comma-separated LAS class codes to cluster (e.g. '6' for buildings, '64' for trunks).",
            "group": "Clustering",
        },
        "mode": {
            "type": "select",
            "options": ("2d", "3d"),
            "default": "2d",
            "label": "Clustering dimensions",
            "description": "2D clusters by XY footprint; 3D clusters by XYZ (useful for stacked roofs, cables, or trunks under canopy).",
            "group": "Clustering",
        },
        "eps_m": {
            "type": "float",
            "default": 1.5,
            "minimum": 0.05,
            "maximum": 50.0,
            "label": "Neighborhood radius eps (m)",
            "description": "Maximum distance in meters between two points in the same object.",
            "group": "Clustering",
        },
        "min_points": {
            "type": "int",
            "default": 20,
            "minimum": 3,
            "maximum": 5000,
            "label": "Min points per object",
            "description": "Minimum number of (thinned) points required to form a cluster.",
            "group": "Clustering",
        },
        "voxel_m": {
            "type": "float",
            "default": 0.25,
            "minimum": 0.0,
            "maximum": 5.0,
            "label": "Pre-clustering voxel size (m, 0 = off)",
            "description": "Optional voxel thinning before DBSCAN to keep dense clouds fast and low-RAM.",
            "group": "Performance",
        },
        "min_height_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 200.0,
            "label": "Min object height (m)",
            "description": "Drop clusters whose Z span (z_max - z_min) is below this value.",
            "group": "Filtering",
            "advanced": True,
        },
        "min_area_m2": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 10000.0,
            "label": "Min footprint area (m²)",
            "description": "Drop clusters whose 2D convex hull area is below this value.",
            "group": "Filtering",
            "advanced": True,
        },
    },
}


def _voxel_thin(xyz, cls, voxel_m: float):
    import numpy as np

    if voxel_m <= 0.0 or xyz.shape[0] == 0:
        return xyz, cls
    origin = xyz.min(axis=0)
    ijk = np.floor((xyz - origin) / voxel_m).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) >= 4.0e18:
        return xyz, cls
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    _, uniq_idx = np.unique(key, return_index=True)
    return xyz[uniq_idx], cls[uniq_idx]


def barrier_cluster_objects(ctx: dict) -> dict:
    """Run DBSCAN over collected point-cloud tiles and export polygons + CSV."""
    import geopandas as gpd
    import laspy
    import numpy as np
    import shapely
    from sklearn.cluster import DBSCAN

    from lynceus.nodes._paths import scoped_file
    from lynceus.nodes._point_source import clean_crs
    from lynceus.processing.pattern_ml import _collect_cloud_tiles
    from lynceus.processing.point_features import parse_int_list, tile_core, wrap_record
    from lynceus.processing.tiler import _laz_backend

    tiles = _collect_cloud_tiles(ctx)
    if not tiles:
        raise RuntimeError("Cluster Objects (DBSCAN): connect a Point Cloud")

    src_classes = list(parse_int_list(ctx.get("source_classes", "")))
    mode = str(ctx.get("mode") or "2d").strip().lower()
    eps_m = max(0.05, float(ctx.get("eps_m", 1.5) or 1.5))
    min_points = max(3, int(ctx.get("min_points", 20) or 20))
    voxel_m = max(0.0, float(ctx.get("voxel_m", 0.25) if ctx.get("voxel_m") is not None else 0.25))
    min_height_m = max(0.0, float(ctx.get("min_height_m", 0.0) or 0.0))
    min_area_m2 = max(0.0, float(ctx.get("min_area_m2", 0.0) or 0.0))

    xyz_parts: list[np.ndarray] = []
    cls_parts: list[np.ndarray] = []
    crs_str: str | None = clean_crs(ctx.get("crs"))

    for tile in tiles:
        with laspy.open(tile["file"], laz_backend=_laz_backend()) as reader:
            hdr = reader.header
            if hdr.point_count == 0:
                continue
            if crs_str is None:
                try:
                    parsed = hdr.parse_crs()
                    if parsed is not None:
                        crs_str = str(parsed)
                except Exception:
                    pass
            cloud = reader.read().points.array
        rec = wrap_record(cloud, hdr, hdr.scales, hdr.offsets)
        px = np.asarray(rec.x, dtype=np.float64)
        py = np.asarray(rec.y, dtype=np.float64)
        pz = np.asarray(rec.z, dtype=np.float64)
        dims = set(rec.point_format.dimension_names)
        cls = (
            np.asarray(rec.classification, dtype=np.uint8)
            if "classification" in dims
            else np.zeros(px.shape[0], dtype=np.uint8)
        )
        keep = np.ones(px.shape[0], dtype=bool)
        core = tile_core(tile)
        if core is not None:
            keep &= (px >= core[0]) & (px < core[2]) & (py >= core[1]) & (py < core[3])
        if src_classes:
            keep &= np.isin(cls, src_classes)
        if not np.any(keep):
            continue
        xyz = np.column_stack([px[keep], py[keep], pz[keep]])
        cls_k = cls[keep]
        if voxel_m > 0.0:
            xyz, cls_k = _voxel_thin(xyz, cls_k, voxel_m)
        xyz_parts.append(xyz)
        cls_parts.append(cls_k)

    rows: list[dict] = []
    geoms: list = []

    if xyz_parts:
        xyz_all = np.vstack(xyz_parts)
        cls_all = np.concatenate(cls_parts)
        if voxel_m > 0.0:
            xyz_all, cls_all = _voxel_thin(xyz_all, cls_all, voxel_m)
        coords = xyz_all[:, :2] if mode == "2d" else xyz_all
        if coords.shape[0] >= min_points:
            labels = DBSCAN(eps=eps_m, min_samples=min_points, n_jobs=-1).fit_predict(coords)
            obj_id = 0
            for lbl in np.unique(labels):
                if lbl < 0:
                    continue
                mask = labels == lbl
                pts = xyz_all[mask]
                c_vals = cls_all[mask]
                z_min = float(pts[:, 2].min())
                z_max = float(pts[:, 2].max())
                height_m = z_max - z_min
                if height_m < min_height_m:
                    continue
                hull = shapely.convex_hull(shapely.multipoints(pts[:, :2]))
                if hull.is_empty:
                    continue
                if hull.geom_type != "Polygon":
                    hull = hull.buffer(max(voxel_m, 0.25))
                area_m2 = float(hull.area)
                if area_m2 < min_area_m2:
                    continue
                u_c, u_n = np.unique(c_vals, return_counts=True)
                dom_class = int(u_c[int(np.argmax(u_n))])
                obj_id += 1
                rows.append(
                    {
                        "object_id": obj_id,
                        "class_code": dom_class,
                        "n_points": int(pts.shape[0]),
                        "centroid_x": round(float(pts[:, 0].mean()), 3),
                        "centroid_y": round(float(pts[:, 1].mean()), 3),
                        "z_min": round(z_min, 3),
                        "z_max": round(z_max, 3),
                        "height_m": round(height_m, 3),
                        "area_m2": round(area_m2, 3),
                        "bbox_w": round(float(pts[:, 0].max() - pts[:, 0].min()), 3),
                        "bbox_d": round(float(pts[:, 1].max() - pts[:, 1].min()), 3),
                    }
                )
                geoms.append(hull)

    vec_path = Path(scoped_file(ctx, "objects.gpkg"))
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    if geoms:
        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs_str)
    else:
        gdf = gpd.GeoDataFrame(
            columns=[
                "object_id", "class_code", "n_points", "centroid_x", "centroid_y",
                "z_min", "z_max", "height_m", "area_m2", "bbox_w", "bbox_d",
            ],
            geometry=[],
            crs=crs_str,
        )
    gdf.to_file(str(vec_path), driver="GPKG")

    csv_path = Path(scoped_file(ctx, "objects_metrics.csv"))
    fieldnames = [
        "object_id", "class_code", "n_points", "centroid_x", "centroid_y",
        "z_min", "z_max", "height_m", "area_m2", "bbox_w", "bbox_d",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fieldnames)
        wr.writeheader()
        wr.writerows(rows)

    return {
        "vector": str(vec_path),
        "table": str(csv_path),
        "file": str(vec_path),
        "kind": "Vector",
        "objects": len(rows),
    }
