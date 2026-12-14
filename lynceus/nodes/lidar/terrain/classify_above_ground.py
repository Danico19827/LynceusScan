# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Classify Above-Ground (ASPRS classes 3, 4, 5, and 6).

Tile task: computes height above ground (HAG) from an optional wired DTM
mosaic or local k-NN IDW over class 2 ground returns in the tile, labels
low/medium/high vegetation (ASPRS classes 3/4/5) by configurable height
bands, and detects building roofs (ASPRS class 6) via local 3D k-NN
covariance planarity and normal inclination. Ground (class 2), noise
(classes 7 and 18), and vendor-withheld points are always protected.
"""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes._point_source import (
    GROUND_CLASS,
    NOISE_HIGH_CLASS,
    NOISE_LOW_CLASS,
    _copy_with_sidecar,
    clean_out_path,
    dtm_datum_reference,
    point_src,
    quality_mask,
    read_cloud,
    write_clean_laz,
)
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.terrain.classify_above_ground"
NODE_NAME = "Classify Above-Ground (ASPRS)"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Classify Above-Ground (ASPRS)</b> -- Vegetation & Buildings<br><br>"
    "Classifies non-ground LiDAR points into standard ASPRS classes: low "
    "vegetation (3), medium vegetation (4), high vegetation (5), and building "
    "roofs (6), while leaving bare-earth ground (2) and noise (7/18) untouched."
    "<br><br>"
    "<b>How it works:</b> Computes height above ground (HAG) using a wired "
    "<i>DTM</i> raster or local IDW interpolation from class 2 ground points "
    "in each tile. Points are segmented into vegetation height strata, and "
    "elevated planar surfaces (evaluated via local 3D k-NN planarity, surface "
    "roughness, single-return dominance, and minimum roof footprint area) are "
    "tagged as buildings (class 6).<br><br>"
    "<b>Tips:</b> Run <i>Classify Ground</i> before this node. Connecting a "
    "<i>DTM</i> is optional but recommended on steep slopes or under large "
    "buildings where ground points are sparse."
)

INPUTS = (
    PortType.POINT_CLOUD,
    PortDef(PortType.RASTER, name="DTM", required=False),
)
OUTPUTS = (PortType.POINT_CLOUD,)

LOW_VEG_CLASS = 3
MED_VEG_CLASS = 4
HIGH_VEG_CLASS = 5
BUILDING_CLASS = 6

PROCESSING_SPECS = {
    "tile_task": "tile_classify_above_ground",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "requires": {"classified": True},
    "passes_flags": ("classified",),
    "point_cloud_dir": "classified_above_ground",
    "output_globs": ("classified_above_ground/**/*.laz",),
    "config_schema": {
        "min_height_m": {
            "type": "float",
            "default": 0.15,
            "minimum": 0.0,
            "maximum": 5.0,
            "label": "Min above-ground height (m)",
            "description": "Minimum height above ground in meters for a point to be classified as vegetation.",
            "impact": "Points below this threshold keep their existing class so micro-relief near bare earth is not mislabeled as vegetation.",
            "group": "Vegetation",
        },
        "low_veg_max_m": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.05,
            "maximum": 10.0,
            "label": "Low vegetation max height (m)",
            "description": "Upper height bound in meters for ASPRS class 3 (low vegetation).",
            "impact": "Points between Min height and this limit become class 3 (grass, crops, low shrubs).",
            "group": "Vegetation",
        },
        "med_veg_max_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.1,
            "maximum": 30.0,
            "label": "Medium vegetation max height (m)",
            "description": "Upper height bound in meters for ASPRS class 4 (medium vegetation); taller vegetation becomes class 5.",
            "impact": "Separates understory bushes (class 4) from tall trees and canopy (class 5).",
            "group": "Vegetation",
        },
        "detect_buildings": {
            "type": "bool",
            "default": True,
            "label": "Detect buildings / roofs (class 6)",
            "description": "Identifies planar elevated structures as ASPRS class 6 using local 3D neighborhood geometry.",
            "impact": "Disable on purely forested surveys to save compute time when no buildings are present.",
            "group": "Buildings",
        },
        "min_building_height_m": {
            "type": "float",
            "default": 2.5,
            "minimum": 0.5,
            "maximum": 50.0,
            "label": "Min building height (m)",
            "description": "Minimum height above ground in meters required for a planar surface to be classified as a building.",
            "impact": "Filters out low flat objects such as cars, decks, or flatbed trailers.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
        },
        "knn_neighbors": {
            "type": "int",
            "default": 12,
            "minimum": 5,
            "maximum": 50,
            "label": "Neighborhood size (k-NN)",
            "description": "Number of nearest 3D neighbors used to compute local planarity and surface normal.",
            "impact": "Higher values (12-20) suppress noisy roof false positives inside dense canopy; lower values preserve small roof dormers.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
        },
        "planarity_threshold": {
            "type": "float",
            "default": 0.65,
            "minimum": 0.1,
            "maximum": 0.99,
            "label": "Min planarity threshold",
            "description": "Eigenvalue planarity index ((l2 - l1) / l3) above which a local patch is treated as a roof plane.",
            "impact": "Raise toward 0.75-0.85 to be stricter against flat tree crowns; lower toward 0.55 for noisy photogrammetric roofs.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
        },
        "max_roof_slope_deg": {
            "type": "float",
            "default": 55.0,
            "minimum": 5.0,
            "maximum": 85.0,
            "label": "Max roof slope (deg)",
            "description": "Maximum local surface inclination in degrees accepted as a building roof.",
            "impact": "Rejects vertical walls and tree trunks while accepting flat and pitched gables.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
            "advanced": True,
        },
        "max_neighbor_radius_m": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.5,
            "maximum": 20.0,
            "label": "Max k-NN search radius (m)",
            "description": "Maximum 3D distance in meters for neighbors contributing to local planarity.",
            "impact": "Prevents isolated points from forming fake planes across large empty gaps.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
            "advanced": True,
        },
        "require_single_returns": {
            "type": "bool",
            "default": True,
            "label": "Require single-return roofs",
            "description": "Use LiDAR return counts to reject multi-return vegetation canopy when the cloud contains multi-return pulses.",
            "impact": "Solid roofs produce mostly single returns; trees produce multiple returns. Automatically bypassed on single-return or photogrammetric clouds.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
        },
        "min_single_return_ratio": {
            "type": "float",
            "default": 0.75,
            "minimum": 0.0,
            "maximum": 1.0,
            "label": "Min local single-return ratio",
            "description": "Minimum fraction of single-return points in the local k-NN neighborhood required for a roof seed.",
            "impact": "Raise toward 0.85-0.95 for dense forests; lower toward 0.50 if overhanging branches touch roof edges.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
            "advanced": True,
        },
        "max_plane_roughness_m": {
            "type": "float",
            "default": 0.15,
            "minimum": 0.01,
            "maximum": 1.0,
            "label": "Max plane roughness (m)",
            "description": "Maximum local surface standard deviation perpendicular to the fitted plane (sqrt(lambda_0)) in meters.",
            "impact": "Rigid roofs typically have 0.02-0.10 m roughness; porous tree crowns exceed 0.20 m even when roughly planar.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
            "advanced": True,
        },
        "min_building_area_m2": {
            "type": "float",
            "default": 12.0,
            "minimum": 0.0,
            "maximum": 500.0,
            "label": "Min building area (m²)",
            "description": "Minimum connected horizontal footprint area in square meters required to keep a detected building cluster.",
            "impact": "Eliminates isolated planar false positives inside tree canopies; set to 0 to disable spatial cluster filtering.",
            "group": "Buildings",
            "visible_when": {"detect_buildings": True},
        },
        "dtm_fill_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "label": "DTM edge fill tolerance (m)",
            "description": "Optional gap-fill radius in meters when sampling a wired DTM near voids or tile edges.",
            "impact": "Helps provide ground reference underneath wide building footprints if the DTM still contains small holes.",
            "group": "Ground Reference",
            "advanced": True,
        },
        "protect_classes": {
            "type": "str",
            "default": "",
            "label": "Protect classes (comma-separated)",
            "description": "Additional LAS class codes never overwritten (e.g. '6, 9' to keep existing Buildings/Water untouched). Ground (2) and noise (7, 18) are always protected.",
            "group": "Ground Reference",
        },
    },
}

_EIG_BATCH = 32_768


def _idw_ground_z(gx, gy, gz, qx, qy, k: int = 8):
    """Interpolate ground Z at ``(qx, qy)`` by 2D inverse-distance weighting."""
    import numpy as np
    from scipy.spatial import cKDTree

    if gx.size == 0 or qx.size == 0:
        return np.full(qx.shape, np.nan, dtype=np.float64)
    tree = cKDTree(np.column_stack((gx, gy)))
    k_eff = min(max(1, k), int(gx.size))
    dists, idxs = tree.query(np.column_stack((qx, qy)), k=k_eff)
    if k_eff == 1:
        return gz[idxs].astype(np.float64, copy=False)
    w = 1.0 / np.maximum(dists, 1e-6) ** 2
    return np.sum(w * gz[idxs], axis=1) / np.sum(w, axis=1)


def _detect_planar_buildings(
    pts_xyz,
    *,
    knn: int,
    planarity_threshold: float,
    max_roof_slope_deg: float,
    max_radius_m: float,
    is_single_return=None,
    min_single_return_ratio: float = 0.75,
    max_plane_roughness_m: float = 0.15,
    min_building_area_m2: float = 12.0,
):
    """Return boolean mask of points lying on elevated planar roof patches."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree

    n = int(pts_xyz.shape[0])
    seed_mask = np.zeros(n, dtype=bool)
    if n < 4:
        return seed_mask

    k_eff = min(max(4, int(knn)), n)
    tree = cKDTree(pts_xyz)
    min_nz = math.cos(math.radians(float(max_roof_slope_deg)))
    max_l0 = float(max_plane_roughness_m) ** 2

    for lo in range(0, n, _EIG_BATCH):
        hi = min(n, lo + _EIG_BATCH)
        dists, idxs = tree.query(pts_xyz[lo:hi], k=k_eff)
        if k_eff == 1:
            continue
        # Reject points whose neighborhood spans farther than max_radius_m.
        within = np.isfinite(dists[:, -1]) & (dists[:, -1] <= max_radius_m)
        if not within.any():
            continue
        hit = np.flatnonzero(within)
        nbr_idx = idxs[hit]
        nbrs = pts_xyz[nbr_idx]  # (M, k, 3)
        centered = nbrs - nbrs.mean(axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", centered, centered) / float(k_eff)
        evals, evecs = np.linalg.eigh(cov)  # ascending: l0 <= l1 <= l2
        l0 = np.maximum(evals[:, 0], 0.0)
        l1 = np.maximum(evals[:, 1], 0.0)
        l2 = evals[:, 2]
        valid_l2 = l2 > 1e-6
        l_sum = np.maximum(l0 + l1 + l2, 1e-12)
        planarity = np.where(valid_l2, (l1 - l0) / np.maximum(l2, 1e-12), 0.0)
        # Roof edges/eaves have one-sided neighborhoods where l1 < l2 even on a
        # razor-flat plane (l0 ~= 0). Accept them when the patch is genuinely
        # 2D (l1/l2 >= 0.20, rejecting 1D wires) and tightly planar (surface
        # variation l0/(l0+l1+l2) <= 0.03 and (l1-l0)/l1 >= planarity_threshold).
        flat_2d = (
            (l1 / np.maximum(l2, 1e-12) >= 0.20)
            & ((l0 / l_sum) <= 0.03)
            & (((l1 - l0) / np.maximum(l1, 1e-12)) >= planarity_threshold)
        )
        nz = np.abs(evecs[:, 2, 0])  # z component of normal (smallest eval)
        good = (
            valid_l2
            & ((planarity >= planarity_threshold) | flat_2d)
            & (nz >= min_nz)
            & (l0 <= max_l0)
        )
        if is_single_return is not None:
            sr_hit = is_single_return[lo + hit] & (
                is_single_return[nbr_idx].mean(axis=1)
                >= float(min_single_return_ratio)
            )
            good &= sr_hit
        if good.any():
            seed_mask[lo + hit[good]] = True

    if float(min_building_area_m2) <= 0.0 or not seed_mask.any():
        return seed_mask

    # Filter isolated planar false positives inside tree canopies by 2D
    # connected-component footprint area, then close small ridge/eave gaps
    # inside confirmed building footprints.
    seed_idx = np.flatnonzero(seed_mask)
    sx0 = float(pts_xyz[seed_idx, 0].min())
    sy0 = float(pts_xyz[seed_idx, 1].min())
    sx1 = float(pts_xyz[seed_idx, 0].max())
    sy1 = float(pts_xyz[seed_idx, 1].max())
    cell_m = max(
        0.75, math.sqrt(max((sx1 - sx0) * (sy1 - sy0), 1.0) / 4_000_000.0)
    )
    ncols = int(math.floor((sx1 - sx0) / cell_m)) + 1
    nrows = int(math.floor((sy1 - sy0) / cell_m)) + 1
    s_cols = np.clip(
        np.floor((pts_xyz[seed_idx, 0] - sx0) / cell_m).astype(np.intp),
        0,
        ncols - 1,
    )
    s_rows = np.clip(
        np.floor((pts_xyz[seed_idx, 1] - sy0) / cell_m).astype(np.intp),
        0,
        nrows - 1,
    )
    seed_grid = np.zeros((nrows, ncols), dtype=bool)
    seed_grid[s_rows, s_cols] = True

    labels, num_labels = ndimage.label(
        seed_grid, structure=np.ones((3, 3), dtype=np.int8)
    )
    counts = np.bincount(labels.ravel(), minlength=num_labels + 1)
    keep_label = np.zeros(num_labels + 1, dtype=bool)
    if num_labels > 0:
        keep_label[1:] = (counts[1:] * (cell_m * cell_m)) >= float(
            min_building_area_m2
        )
    valid_footprint = keep_label[labels]

    is_bldg = np.zeros(n, dtype=bool)
    is_bldg[seed_idx] = valid_footprint[s_rows, s_cols]
    if not is_bldg.any():
        return is_bldg

    closed_fp = ndimage.binary_closing(
        valid_footprint, structure=np.ones((3, 3), dtype=bool)
    )
    in_box = (
        (~is_bldg)
        & (pts_xyz[:, 0] >= sx0)
        & (pts_xyz[:, 0] <= sx1)
        & (pts_xyz[:, 1] >= sy0)
        & (pts_xyz[:, 1] <= sy1)
    )
    if is_single_return is not None:
        in_box &= is_single_return
    cand_gap = np.flatnonzero(in_box)
    if cand_gap.size > 0:
        g_cols = np.clip(
            np.floor((pts_xyz[cand_gap, 0] - sx0) / cell_m).astype(np.intp),
            0,
            ncols - 1,
        )
        g_rows = np.clip(
            np.floor((pts_xyz[cand_gap, 1] - sy0) / cell_m).astype(np.intp),
            0,
            nrows - 1,
        )
        in_closed = cand_gap[closed_fp[g_rows, g_cols]]
        if in_closed.size > 0:
            b_tree = cKDTree(pts_xyz[is_bldg, :2])
            b_z = pts_xyz[is_bldg, 2]
            gdists, gidxs = b_tree.query(
                pts_xyz[in_closed, :2], distance_upper_bound=2.0 * cell_m
            )
            z_ok = (gdists < np.inf) & (
                np.abs(pts_xyz[in_closed, 2] - b_z[np.minimum(gidxs, b_z.size - 1)])
                <= 0.60
            )
            if z_ok.any():
                is_bldg[in_closed[z_ok]] = True
    return is_bldg


def tile_classify_above_ground(tile: dict, ctx: dict) -> dict:
    """Classify non-ground points into ASPRS vegetation (3/4/5) and buildings (6)."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.point_features import parse_int_list

    out_path = clean_out_path(tile, ctx, "classified_above_ground")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    src = point_src(tile, ctx)

    cloud, header, scales, offsets = read_cloud(src)
    if cloud.shape[0] == 0:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": NODE_ID,
            "output": out_path,
            "warnings": [
                f"{tile['tile_id']}: no points in source; empty tile written"
            ],
        }

    dims = set(header.point_format.dimension_names)
    if "classification" not in dims:
        raise RuntimeError(
            f"{tile['tile_id']}: source has no classification dimension"
        )

    record = laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )
    x = np.asarray(record.x, dtype=np.float64)
    y = np.asarray(record.y, dtype=np.float64)
    z = np.asarray(record.z, dtype=np.float64)
    cls = np.asarray(record.classification, dtype=np.uint8).copy()

    vendor = quality_mask(record)
    ok_qa = np.ones(x.size, dtype=bool) if vendor is None else vendor
    protected = (
        (cls == GROUND_CLASS)
        | (cls == NOISE_LOW_CLASS)
        | (cls == NOISE_HIGH_CLASS)
        | ~ok_qa
    )
    extra_protected = list(parse_int_list(ctx.get("protect_classes", "")))
    if extra_protected:
        protected |= np.isin(cls, extra_protected)
    cand = ~protected
    if not cand.any():
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": NODE_ID,
            "output": out_path,
            "low_veg": 0,
            "med_veg": 0,
            "high_veg": 0,
            "buildings": 0,
        }

    dtm_path = str(
        ctx.get("dtm_mosaic_path")
        or ctx.get("in1_path")
        or ctx.get("raster_path")
        or ""
    ).strip()
    dtm_fill_m = float(ctx.get("dtm_fill_m", 2.0) or 0.0)
    gmask = (cls == GROUND_CLASS) & ok_qa

    z_ground = np.full(x.size, np.nan, dtype=np.float64)
    warnings: list[str] = []
    cand_idx = np.flatnonzero(cand)

    if dtm_path and Path(dtm_path).is_file():
        ref, _ = dtm_datum_reference(
            x[cand_idx], y[cand_idx], dtm_path, owner=NODE_ID, fill_m=dtm_fill_m
        )
        z_ground[cand_idx] = ref
        still_nan = cand_idx[~np.isfinite(ref)]
        if still_nan.size > 0 and gmask.any():
            z_ground[still_nan] = _idw_ground_z(
                x[gmask], y[gmask], z[gmask], x[still_nan], y[still_nan]
            )
    elif gmask.any():
        z_ground[cand_idx] = _idw_ground_z(
            x[gmask], y[gmask], z[gmask], x[cand_idx], y[cand_idx]
        )
    else:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": NODE_ID,
            "output": out_path,
            "low_veg": 0,
            "med_veg": 0,
            "high_veg": 0,
            "buildings": 0,
            "warnings": [
                f"{tile['tile_id']}: no wired DTM and no ground (class 2) points "
                "found; above-ground classification skipped."
            ],
        }

    hag = z - z_ground
    valid_hag = cand & np.isfinite(hag)

    min_h = float(ctx.get("min_height_m", 0.15) or 0.0)
    low_max = max(min_h, float(ctx.get("low_veg_max_m", 0.5) or 0.5))
    med_max = max(low_max, float(ctx.get("med_veg_max_m", 2.0) or 2.0))

    low_mask = valid_hag & (hag >= min_h) & (hag < low_max)
    med_mask = valid_hag & (hag >= low_max) & (hag < med_max)
    high_mask = valid_hag & (hag >= med_max)

    cls[low_mask] = LOW_VEG_CLASS
    cls[med_mask] = MED_VEG_CLASS
    cls[high_mask] = HIGH_VEG_CLASS

    bldg_count = 0
    if bool(ctx.get("detect_buildings", True)):
        def _fval(key: str, default: float) -> float:
            val = ctx.get(key)
            return float(default) if val is None else float(val)

        min_bldg_h = _fval("min_building_height_m", 2.5)
        knn = int(ctx.get("knn_neighbors", 12) or 12)
        planarity_thr = _fval("planarity_threshold", 0.65)
        max_slope_deg = _fval("max_roof_slope_deg", 55.0)
        max_rad = _fval("max_neighbor_radius_m", 3.0)
        require_sr = bool(ctx.get("require_single_returns", True))
        min_sr_ratio = _fval("min_single_return_ratio", 0.75)
        max_rough = _fval("max_plane_roughness_m", 0.15)
        min_area = _fval("min_building_area_m2", 12.0)

        b_cand = valid_hag & (hag >= min_bldg_h)
        b_idx = np.flatnonzero(b_cand)
        if b_idx.size >= 4:
            sr_mask = None
            if require_sr and "number_of_returns" in dims:
                nret = np.asarray(record.number_of_returns, dtype=np.uint8)
                # Auto-bypass on single-return / photogrammetric clouds.
                if np.any(nret > 1):
                    sr_mask = nret[b_idx] <= 1

            pts_b = np.column_stack((x[b_idx], y[b_idx], z[b_idx]))
            is_bldg = _detect_planar_buildings(
                pts_b,
                knn=knn,
                planarity_threshold=planarity_thr,
                max_roof_slope_deg=max_slope_deg,
                max_radius_m=max_rad,
                is_single_return=sr_mask,
                min_single_return_ratio=min_sr_ratio,
                max_plane_roughness_m=max_rough,
                min_building_area_m2=min_area,
            )
            if is_bldg.any():
                cls[b_idx[is_bldg]] = BUILDING_CLASS
                bldg_count = int(is_bldg.sum())

    # Guarantee protected points never changed.
    record.classification = cls
    write_clean_laz(out_path, cloud, header, scales, offsets, metadata=prov_doc)

    result: dict = {
        "tile_id": tile["tile_id"],
        "node": NODE_ID,
        "output": out_path,
        "low_veg": int((cls[cand] == LOW_VEG_CLASS).sum()),
        "med_veg": int((cls[cand] == MED_VEG_CLASS).sum()),
        "high_veg": int((cls[cand] == HIGH_VEG_CLASS).sum()),
        "buildings": bldg_count,
    }
    if warnings:
        result["warnings"] = warnings
    return result
