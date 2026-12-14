# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Few-shot pattern learning & detection engine (NumPy/SciPy, Qt-free).

Learns spectral, vertical/LiDAR, and geometric object signatures from user-drawn
positive polygons (with optional negative polygons or automatic background
sampling), saves a portable ``.lxm`` JSON model, and detects matching objects
into both classified LAZ point clouds and separated GeoPackage polygons.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from lynceus.processing.stream_format import provider_tile_file


def _safe_crs_str(crs_obj) -> str:
    if crs_obj is None:
        return ""
    s = str(crs_obj).strip()
    return "" if s.lower() in ("", "unknown", "none") else s


def _reproject_geoms_to_crs(geoms: list, src_crs, dst_crs) -> list:
    import pyproj
    import shapely
    from shapely.ops import transform as shapely_transform

    if not geoms or not src_crs or not dst_crs:
        return list(geoms)
    try:
        c1 = pyproj.CRS.from_user_input(src_crs)
        c2 = pyproj.CRS.from_user_input(dst_crs)
        if c1 == c2:
            return list(geoms)
        tr = pyproj.Transformer.from_crs(c1, c2, always_xy=True)
    except Exception:
        return list(geoms)
    out = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        tg = shapely_transform(tr.transform, g)
        if tg is not None and not tg.is_empty:
            if not tg.is_valid:
                tg = shapely.make_valid(tg)
            out.append(tg)
    return out


def _read_polygon_geoms(vector_path: str, label_field: str = "") -> tuple[list, list, str]:
    """Return `(pos_geoms, neg_geoms, crs_str)` from a GeoPackage/GeoJSON."""
    import pyogrio
    import shapely

    gdf = pyogrio.read_dataframe(vector_path)
    crs_str = _safe_crs_str(getattr(gdf, "crs", None))
    pos: list = []
    neg: list = []
    lf = label_field.strip() if label_field else ""
    has_lf = bool(lf and lf in gdf.columns)

    for idx, geom in enumerate(gdf.geometry):
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        if geom.area <= 0.0:
            continue
        is_neg = False
        if has_lf:
            raw_val = str(gdf.iloc[idx][lf] or "").strip().lower()
            if raw_val in ("0", "neg", "negative", "false", "no", "background", "bg"):
                is_neg = True
        if is_neg:
            neg.append(geom)
        else:
            pos.append(geom)
    return pos, neg, crs_str


def _polygon_geometry_stats(geoms: list) -> dict:
    """Compute area, equivalent diameter, and compactness signature of polygons."""
    areas = np.array([float(g.area) for g in geoms if g is not None and g.area > 0], dtype=np.float64)
    if areas.size == 0:
        return {
            "count": 0,
            "area_min": 1.0,
            "area_p10": 1.0,
            "area_p50": 10.0,
            "area_p90": 100.0,
            "area_max": 100.0,
            "equiv_diam_p50": 3.5,
            "compactness_p50": 0.7,
        }
    diams = 2.0 * np.sqrt(areas / math.pi)
    comps = []
    for g in geoms:
        if g is not None and g.area > 0 and g.length > 0:
            comps.append(min(1.0, 4.0 * math.pi * float(g.area) / (float(g.length) ** 2)))
    return {
        "count": int(areas.size),
        "area_min": float(np.min(areas)),
        "area_p10": float(np.percentile(areas, 10)),
        "area_p50": float(np.median(areas)),
        "area_p90": float(np.percentile(areas, 90)),
        "area_max": float(np.max(areas)),
        "equiv_diam_p50": float(np.median(diams)),
        "compactness_p50": float(np.median(comps)) if comps else 0.7,
    }


def _points_in_polygons_mask(xs: np.ndarray, ys: np.ndarray, geoms: list) -> np.ndarray:
    """Fast vectorized containment mask using Shapely 2.x STRtree/prepared geoms."""
    import shapely

    n = xs.shape[0]
    mask = np.zeros(n, dtype=bool)
    if not geoms or n == 0:
        return mask
    union = shapely.unary_union(geoms)
    if union.is_empty:
        return mask
    bx0, by0, bx1, by1 = union.bounds
    bbox_mask = (xs >= bx0) & (xs <= bx1) & (ys >= by0) & (ys <= by1)
    idxs = np.where(bbox_mask)[0]
    if idxs.size == 0:
        return mask
    shapely.prepare(union)
    pts = shapely.points(xs[idxs], ys[idxs])
    hits = shapely.contains(union, pts)
    mask[idxs[hits]] = True
    return mask


def _local_height_feature(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, cell_m: float = 2.5) -> np.ndarray:
    """Fast O(N) height above local 2.5 m cell minimum (approximates AGL even unnormalized)."""
    if xs.size == 0:
        return np.zeros(0, dtype=np.float32)
    gx = np.floor((xs - float(xs.min())) / cell_m).astype(np.int64)
    gy = np.floor((ys - float(ys.min())) / cell_m).astype(np.int64)
    keys = (gx << 32) | (gy & 0xFFFFFFFF)
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_z = zs[order]
    uniq_idx = np.flatnonzero(np.concatenate(([True], sorted_keys[1:] != sorted_keys[:-1])))
    cell_mins = np.minimum.reduceat(sorted_z, uniq_idx)
    counts = np.diff(np.append(uniq_idx, sorted_keys.size))
    z_min_sorted = np.repeat(cell_mins, counts)
    z_local = np.empty(xs.size, dtype=np.float32)
    z_local[order] = (sorted_z - z_min_sorted).astype(np.float32)
    return z_local


def _sample_rasters_at_xy(
    raster_paths: list[str],
    xs: np.ndarray,
    ys: np.ndarray,
    target_crs: str,
) -> tuple[list[str], list[np.ndarray]]:
    """Sample all bands of `raster_paths` at `(xs, ys)` with CRS reprojection & grid cache."""
    import rasterio
    from rasterio.vrt import WarpedVRT

    names: list[str] = []
    cols_out: list[np.ndarray] = []
    grid_cache: dict = {}
    used_names: set[str] = set()

    for r_path in raster_paths:
        if not r_path or not Path(r_path).is_file():
            continue
        meta_label = ""
        meta_p = Path(r_path).with_suffix(".meta.json")
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                meta_label = str(m.get("index") or m.get("preset") or "").strip()
            except Exception:
                pass
        base_lbl = meta_label or Path(r_path).stem

        with rasterio.open(r_path) as raw_ds:
            r_crs = _safe_crs_str(raw_ds.crs)
            need_warp = bool(target_crs and r_crs and target_crs != r_crs)
            vrt = WarpedVRT(raw_ds, crs=target_crs) if need_warp else None
            ds = vrt if vrt is not None else raw_ds
            try:
                gkey = (
                    _safe_crs_str(ds.crs),
                    tuple(round(float(v), 9) for v in ds.transform[:6]),
                    int(ds.width),
                    int(ds.height),
                )
                cached = grid_cache.get(gkey)
                if cached is None:
                    inv = ~ds.transform
                    cf, rf = inv * (xs, ys)
                    c_i = np.floor(cf).astype(np.int64)
                    r_i = np.floor(rf).astype(np.int64)
                    inside = (r_i >= 0) & (r_i < ds.height) & (c_i >= 0) & (c_i < ds.width)
                    if np.any(inside):
                        r0, r1 = int(r_i[inside].min()), int(r_i[inside].max()) + 1
                        c0, c1 = int(c_i[inside].min()), int(c_i[inside].max()) + 1
                        cached = (True, inside, r0, r1, c0, c1, r_i[inside] - r0, c_i[inside] - c0)
                    else:
                        cached = (False, inside, 0, 0, 0, 0, None, None)
                    grid_cache[gkey] = cached

                has_in, inside, r0, r1, c0, c1, rr, cc = cached
                nd = ds.nodata
                band_ids = list(range(1, ds.count + 1))
                if has_in:
                    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                    arr = ds.read(band_ids, window=win).astype(np.float32, copy=False)
                for b_idx, b_num in enumerate(band_ids):
                    raw_name = f"ras_{base_lbl}_b{b_num}" if ds.count > 1 else f"ras_{base_lbl}"
                    cand = raw_name
                    sfx = 2
                    while cand.lower() in used_names:
                        cand = f"{raw_name}_{sfx}"
                        sfx += 1
                    used_names.add(cand.lower())
                    col = np.full(xs.shape[0], np.nan, dtype=np.float32)
                    if has_in:
                        vals = arr[b_idx, rr, cc]
                        ok = np.isfinite(vals)
                        if nd is not None and math.isfinite(float(nd)):
                            ok &= vals != np.float32(float(nd))
                        col[inside] = np.where(ok, vals, np.nan)
                    names.append(cand)
                    cols_out.append(col)
            finally:
                if vrt is not None:
                    vrt.close()
    return names, cols_out


def _extract_cloud_features(
    cloud,
    header,
    scales: np.ndarray,
    offsets: np.ndarray,
    raster_paths: list[str],
    cloud_crs: str,
    *,
    expected_names: list[str] | None = None,
    use_geometric_features: bool = False,
    feature_radii: str = "0.5, 1, 2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Extract `(xs, ys, feature_matrix_float32, feature_names)` from a LAS array."""
    xs = cloud["X"].astype(np.float64) * scales[0] + offsets[0]
    ys = cloud["Y"].astype(np.float64) * scales[1] + offsets[1]
    zs = cloud["Z"].astype(np.float64) * scales[2] + offsets[2]

    feat_map: dict[str, np.ndarray] = {}
    order: list[str] = []

    def _add(name: str, arr: np.ndarray) -> None:
        feat_map[name] = arr.astype(np.float32, copy=False)
        order.append(name)

    _add("pc_z", zs.astype(np.float32))
    _add("pc_z_local", _local_height_feature(xs, ys, zs))

    fields = set(cloud.dtype.names or ())
    if "intensity" in fields:
        _add("pc_intensity", cloud["intensity"].astype(np.float32))
    if "return_number" in fields:
        _add("pc_return_number", cloud["return_number"].astype(np.float32))
    if "number_of_returns" in fields:
        _add("pc_num_returns", cloud["number_of_returns"].astype(np.float32))
    if {"red", "green", "blue"}.issubset(fields):
        r = cloud["red"].astype(np.float32)
        g = cloud["green"].astype(np.float32)
        b = cloud["blue"].astype(np.float32)
        scale = 255.0 if max(float(r.max()), float(g.max()), float(b.max())) <= 255.0 else 65535.0
        rn, gn, bn = r / scale, g / scale, b / scale
        _add("pc_red", rn)
        _add("pc_green", gn)
        _add("pc_blue", bn)
        _add("pc_exg", (2.0 * gn - rn - bn).astype(np.float32))

    if use_geometric_features and xs.shape[0] >= 3:
        from lynceus.processing.point_features import (
            compute_point_features,
            parse_radii,
        )

        radii = parse_radii(feature_radii or "0.5, 1, 2")
        fs = compute_point_features(xs, ys, zs, radii=radii)
        geom_mat = fs.take()
        for j, gname in enumerate(fs.names):
            if gname.startswith("h_local_"):
                continue
            _add(f"geom_{gname}", geom_mat[:, j])

    for extra in header.point_format.extra_dimensions:
        if getattr(extra, "num_elements", 1) == 1 and extra.name in fields:
            if extra.name == "pattern_prob":
                continue
            vals = cloud[extra.name].astype(np.float32)
            vals = np.where(vals == np.float32(-9999.0), np.nan, vals)
            _add(f"pc_{extra.name}", vals)

    if raster_paths:
        r_names, r_cols = _sample_rasters_at_xy(raster_paths, xs, ys, cloud_crs)
        for rn, rc in zip(r_names, r_cols, strict=True):
            _add(rn, rc)

    use_names = list(expected_names) if expected_names is not None else order
    mat = np.empty((xs.shape[0], len(use_names)), dtype=np.float32)
    for j, name in enumerate(use_names):
        if name in feat_map:
            mat[:, j] = feat_map[name]
        else:
            mat[:, j] = np.nan
    return xs, ys, mat, use_names


def _build_raster_grid_features(
    raster_paths: list[str],
    *,
    expected_names: list[str] | None = None,
    max_dim: int = 2048,
) -> tuple[object, str, int, int, np.ndarray, np.ndarray, list[str]]:
    """Build `(transform, crs_str, height, width, feature_matrix_NxF, valid_mask_HW, names)`."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    ref_path = raster_paths[0]
    with rasterio.open(ref_path) as ref:
        ref_crs = _safe_crs_str(ref.crs)
        scale = max(ref.width / max_dim, ref.height / max_dim, 1.0)
        w = max(1, int(round(ref.width / scale)))
        h = max(1, int(round(ref.height / scale)))
        tr = ref.transform * ref.transform.scale(ref.width / w, ref.height / h)

    feat_map: dict[str, np.ndarray] = {}
    order: list[str] = []
    valid_hw = np.ones((h, w), dtype=bool)
    used_names: set[str] = set()

    for r_path in raster_paths:
        if not r_path or not Path(r_path).is_file():
            continue
        meta_label = ""
        meta_p = Path(r_path).with_suffix(".meta.json")
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                meta_label = str(m.get("index") or m.get("preset") or "").strip()
            except Exception:
                pass
        base_lbl = meta_label or Path(r_path).stem

        with rasterio.open(r_path) as raw_ds:
            r_crs = _safe_crs_str(raw_ds.crs)
            need_warp = bool(ref_crs and r_crs and ref_crs != r_crs)
            vrt = (
                WarpedVRT(raw_ds, crs=ref_crs, transform=tr, width=w, height=h, resampling=Resampling.bilinear)
                if (need_warp or raw_ds.width != w or raw_ds.height != h or raw_ds.transform != tr)
                else None
            )
            ds = vrt if vrt is not None else raw_ds
            try:
                arr = ds.read().astype(np.float32, copy=False)
                nd = ds.nodata
                for b_idx in range(ds.count):
                    b_num = b_idx + 1
                    raw_name = f"ras_{base_lbl}_b{b_num}" if ds.count > 1 else f"ras_{base_lbl}"
                    cand = raw_name
                    sfx = 2
                    while cand.lower() in used_names:
                        cand = f"{raw_name}_{sfx}"
                        sfx += 1
                    used_names.add(cand.lower())
                    band = arr[b_idx].copy()
                    ok = np.isfinite(band)
                    if nd is not None and math.isfinite(float(nd)):
                        ok &= band != np.float32(float(nd))
                    band[~ok] = np.nan
                    valid_hw &= ok
                    feat_map[cand] = band.ravel()
                    order.append(cand)
            finally:
                if vrt is not None:
                    vrt.close()

    use_names = list(expected_names) if expected_names is not None else order
    n_pix = h * w
    mat = np.empty((n_pix, len(use_names)), dtype=np.float32)
    for j, name in enumerate(use_names):
        mat[:, j] = feat_map[name] if name in feat_map else np.nan
    return tr, ref_crs, h, w, mat, valid_hw, use_names


def _evaluate_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict:
    """Compute accuracy, precision, recall, and F1 at threshold 0.5."""
    preds = (probs >= 0.5).astype(np.float64)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
    }


def _fit_pattern_classifier(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    feature_names: list[str],
    one_class_mode: bool,
) -> tuple[dict, dict]:
    """Fit standardized L2 logistic + positive Gaussian envelope model."""
    from scipy.optimize import minimize

    x_all = np.vstack([x_pos, x_neg]).astype(np.float64)
    y_all = np.concatenate([
        np.ones(x_pos.shape[0], dtype=np.float64),
        np.zeros(x_neg.shape[0], dtype=np.float64),
    ])

    # Impute NaNs with global column median
    col_med = np.nanmedian(x_all, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    for j in range(x_all.shape[1]):
        bad = ~np.isfinite(x_all[:, j])
        if np.any(bad):
            x_all[bad, j] = col_med[j]

    mean = np.mean(x_all, axis=0)
    std = np.std(x_all, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    xz = (x_all - mean) / std

    n_pos = x_pos.shape[0]
    xz_pos = xz[:n_pos]
    pos_mean_z = np.mean(xz_pos, axis=0)
    pos_std_z = np.maximum(np.std(xz_pos, axis=0), 0.25)

    # Class-balanced L2 logistic regression via L-BFGS-B
    n_neg = max(1, x_neg.shape[0])
    sample_w = np.where(y_all > 0.5, 0.5 / max(1, n_pos), 0.5 / n_neg)
    reg = 0.05

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        z = np.clip(xz @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.sum(
            sample_w * (y_all * np.log(p + 1e-12) + (1.0 - y_all) * np.log(1.0 - p + 1e-12))
        ) + 0.5 * reg * float(np.sum(w * w))
        err = sample_w * (p - y_all)
        gw = xz.T @ err + reg * w
        gb = float(np.sum(err))
        return float(loss), np.append(gw, gb)

    init = np.zeros(xz.shape[1] + 1, dtype=np.float64)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B")
    w = res.x[:-1]
    b = float(res.x[-1])

    # Positive Mahalanobis-diagonal distance scale for one-class gating
    d2_pos = np.mean(((xz_pos - pos_mean_z) / pos_std_z) ** 2, axis=1)
    d2_thresh = float(max(1.5, np.percentile(d2_pos, 95)))

    model = {
        "schema": "lynceus-pattern-model",
        "version": 1,
        "one_class_mode": bool(one_class_mode),
        "feature_names": list(feature_names),
        "impute_median": [float(v) for v in col_med],
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "weights": [float(v) for v in w],
        "bias": float(b),
        "pos_mean_z": [float(v) for v in pos_mean_z],
        "pos_std_z": [float(v) for v in pos_std_z],
        "d2_thresh": d2_thresh,
    }

    probs = _predict_probs(model, x_all)
    eval_metrics = _evaluate_binary_metrics(y_all, probs)

    xz_neg = xz[n_pos:]
    neg_mean_z = np.mean(xz_neg, axis=0)
    neg_std_z = np.std(xz_neg, axis=0)
    pooled = np.sqrt(0.5 * (pos_std_z**2 + neg_std_z**2) + 1e-6)
    fisher = np.abs(pos_mean_z - neg_mean_z) / pooled
    raw_imp = np.abs(w) + 0.5 * fisher
    tot_imp = float(np.sum(raw_imp)) or 1.0
    importances = {
        feature_names[j]: round(float(raw_imp[j] / tot_imp), 4)
        for j in range(len(feature_names))
    }

    metrics = {
        "evaluation_mode": "in_sample",
        "positive_samples": n_pos,
        "negative_samples": int(x_neg.shape[0]),
        **eval_metrics,
        "importances": importances,
    }
    return model, metrics


def _predict_probs(model: dict, x_mat: np.ndarray) -> np.ndarray:
    """Predict `[0..1]` match probability for `(N, F)` matrix."""
    x = x_mat.astype(np.float64, copy=True)
    med = np.asarray(model["impute_median"], dtype=np.float64)
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        if np.any(bad):
            x[bad, j] = med[j]

    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    xz = (x - mean) / std

    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    logits = np.clip(xz @ w + b, -30.0, 30.0)
    p_log = 1.0 / (1.0 + np.exp(-logits))

    pos_mean = np.asarray(model["pos_mean_z"], dtype=np.float64)
    pos_std = np.asarray(model["pos_std_z"], dtype=np.float64)
    d2 = np.mean(((xz - pos_mean) / pos_std) ** 2, axis=1)
    d2_thresh = float(model.get("d2_thresh", 4.0))
    p_env = np.exp(-0.5 * np.maximum(0.0, d2 - 0.5) / max(0.5, d2_thresh))

    if model.get("one_class_mode"):
        prob = np.sqrt(np.clip(p_log * p_env, 0.0, 1.0))
    else:
        # Blend discriminative logistic with mild envelope safety against extreme outliers
        prob = p_log * (0.35 + 0.65 * p_env)
    return np.clip(prob, 0.0, 1.0).astype(np.float32)


def _collect_cloud_tiles(ctx: dict) -> list[dict]:
    """Collect tiled or single LAZ inputs from ctx."""
    tiles: list[dict] = []
    seen: set[str] = set()
    session_dir = Path(str(ctx.get("session_dir") or "."))

    for src in ctx.get("_point_cloud_sources") or []:
        pc_dir = str(src.get("point_cloud_dir") or "").strip()
        for tile in src.get("tiles") or []:
            tid = str(tile.get("tile_id") or "")
            p = provider_tile_file(
                session_dir, pc_dir, tid, ctx.get("intermediate_ext")
            )
            if p is None and not pc_dir:
                p = Path(str(tile.get("file") or ""))
            if p is None or not p.is_file():
                continue
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            t_copy = dict(tile)
            t_copy["file"] = str(p)
            tiles.append(t_copy)

    for key in ("point_cloud_path", "in0_path", "in1_path", "in2_path"):
        raw = str(ctx.get(key) or "").strip()
        if raw and raw.lower().endswith((".laz", ".las")) and Path(raw).is_file():
            rp = str(Path(raw).resolve())
            if rp not in seen:
                seen.add(rp)
                tiles.append({"tile_id": Path(raw).stem, "file": raw})
    return tiles


def _collect_raster_inputs(ctx: dict) -> list[str]:
    """Collect wired raster/imagery paths from ctx."""
    out: list[str] = []
    seen: set[str] = set()
    for k, v in sorted(ctx.items()):
        if not (k.startswith("in") and k.endswith("_path")):
            continue
        val = str(v or "").strip()
        if not val or not Path(val).is_file():
            continue
        if Path(val).suffix.lower() in (".tif", ".tiff", ".vrt", ".jp2"):
            rp = str(Path(val).resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(val)
    return out


def _clean_crs_from_header(header) -> str:
    try:
        crs = header.parse_crs()
        return _safe_crs_str(crs)
    except Exception:
        return ""


def _sample_training_from_cloud(
    tiles: list[dict],
    raster_paths: list[str],
    pos_geoms_raw: list,
    neg_geoms_raw: list,
    vec_crs: str,
    max_samples: int = 40_000,
    *,
    use_geometric_features: bool = False,
    feature_radii: str = "0.5, 1, 2",
    ignore_classes: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """Extract balanced `(X_pos, X_neg, feature_names, work_crs)` from cloud tiles."""
    import laspy
    import shapely
    from lynceus.processing.tiler import _laz_backend

    pos_parts: list[np.ndarray] = []
    neg_parts: list[np.ndarray] = []
    bg_parts: list[np.ndarray] = []
    feature_names: list[str] | None = None
    work_crs = vec_crs

    pos_reproj = None
    neg_reproj = None
    buf_reproj = None
    pos_bounds = None
    neg_bounds = None
    bg_count = 0
    rng = np.random.default_rng(42)

    for tile in tiles:
        with laspy.open(tile["file"], laz_backend=_laz_backend()) as reader:
            hdr = reader.header
            if hdr.point_count == 0:
                continue
            c_crs = _clean_crs_from_header(hdr) or work_crs
            if c_crs:
                work_crs = c_crs
            if pos_reproj is None:
                pos_reproj = _reproject_geoms_to_crs(pos_geoms_raw, vec_crs, work_crs)
                neg_reproj = _reproject_geoms_to_crs(neg_geoms_raw, vec_crs, work_crs)
                pos_u = shapely.unary_union(pos_reproj)
                pos_bounds = pos_u.bounds if not pos_u.is_empty else None
                buf_reproj = [pos_u.buffer(0.5)] if not pos_u.is_empty else []
                if neg_reproj:
                    neg_u = shapely.unary_union(neg_reproj)
                    neg_bounds = neg_u.bounds if not neg_u.is_empty else None

            tx0, ty0 = float(hdr.mins[0]), float(hdr.mins[1])
            tx1, ty1 = float(hdr.maxs[0]), float(hdr.maxs[1])
            hits_pos = (
                pos_bounds is not None
                and not (tx1 < pos_bounds[0] or tx0 > pos_bounds[2] or ty1 < pos_bounds[1] or ty0 > pos_bounds[3])
            )
            hits_neg = (
                neg_bounds is not None
                and not (tx1 < neg_bounds[0] or tx0 > neg_bounds[2] or ty1 < neg_bounds[1] or ty0 > neg_bounds[3])
            )
            need_bg = (not neg_reproj) and (bg_count < 15_000)
            if not hits_pos and not hits_neg and not need_bg:
                continue

            las = reader.read()
            cloud = las.points.array
            if cloud.shape[0] == 0:
                continue
            xs = cloud["X"].astype(np.float64) * hdr.scales[0] + hdr.offsets[0]
            ys = cloud["Y"].astype(np.float64) * hdr.scales[1] + hdr.offsets[1]

            pos_m = _points_in_polygons_mask(xs, ys, pos_reproj) if hits_pos else np.zeros(xs.shape[0], dtype=bool)
            if ignore_classes and "classification" in (cloud.dtype.names or ()):
                allowed_m = ~np.isin(
                    np.asarray(cloud["classification"], dtype=np.uint8),
                    list(ignore_classes),
                )
            else:
                allowed_m = None
            if allowed_m is not None:
                pos_m &= allowed_m
            if neg_reproj:
                neg_m = (_points_in_polygons_mask(xs, ys, neg_reproj) & (~pos_m)) if hits_neg else np.zeros(xs.shape[0], dtype=bool)
                if allowed_m is not None:
                    neg_m &= allowed_m
                bg_m = np.zeros(xs.shape[0], dtype=bool)
            else:
                neg_m = np.zeros(xs.shape[0], dtype=bool)
                if need_bg:
                    out_m = ~_points_in_polygons_mask(xs, ys, buf_reproj)
                    if allowed_m is not None:
                        out_m &= allowed_m
                    out_idxs = np.where(out_m)[0]
                    if out_idxs.size > 3000:
                        out_idxs = rng.choice(out_idxs, 3000, replace=False)
                    bg_m = np.zeros(xs.shape[0], dtype=bool)
                    bg_m[out_idxs] = True
                else:
                    bg_m = np.zeros(xs.shape[0], dtype=bool)

            keep_m = pos_m | neg_m | bg_m
            if not np.any(keep_m):
                continue

            # Extract features (and sample rasters) ONLY on the kept training subset!
            sub_cloud = cloud[keep_m]
            sub_pos = pos_m[keep_m]
            sub_neg = neg_m[keep_m]
            sub_bg = bg_m[keep_m]
            _sxs, _sys, mat, names = _extract_cloud_features(
                sub_cloud, hdr, hdr.scales, hdr.offsets, raster_paths, work_crs,
                expected_names=feature_names,
                use_geometric_features=use_geometric_features,
                feature_radii=feature_radii,
            )
            if feature_names is None:
                feature_names = names

            if np.any(sub_pos):
                pos_parts.append(mat[sub_pos])
            if np.any(sub_neg):
                neg_parts.append(mat[sub_neg])
            if np.any(sub_bg):
                bg_parts.append(mat[sub_bg])
                bg_count += int(np.sum(sub_bg))

    if not pos_parts:
        raise RuntimeError("Train Pattern Model: no LiDAR points fell inside the Positive Polygons")
    x_pos = np.vstack(pos_parts)
    if x_pos.shape[0] > max_samples:
        pick = rng.choice(x_pos.shape[0], max_samples, replace=False)
        x_pos = x_pos[pick]

    if neg_reproj and neg_parts:
        x_neg = np.vstack(neg_parts)
    elif bg_parts:
        x_neg = np.vstack(bg_parts)
    else:
        raise RuntimeError("Train Pattern Model: no Negative or background points available")

    cap_neg = min(max_samples, max(x_pos.shape[0] * 3, 2000))
    if x_neg.shape[0] > cap_neg:
        pick = np.random.default_rng(43).choice(x_neg.shape[0], cap_neg, replace=False)
        x_neg = x_neg[pick]

    return x_pos, x_neg, feature_names or [], work_crs


def _resolve_existing_path(ctx: dict, raw_path: str) -> str:
    """Return `raw_path` if present, or fall back to matching reused leaf-IID scope."""
    raw = str(raw_path or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    if p.is_file():
        return str(p)
    # When a grouped node is reused from cache after a group IID change,
    # its hardlinked artifact keeps the old `<old_grp>__<leaf_iid>/<file>` path.
    parent_name = p.parent.name
    if "__" in parent_name:
        leaf_suffix = f"*__{parent_name.rsplit('__', 1)[-1]}"
        sess_dir = Path(str(ctx.get("session_dir") or "."))
        for match in sorted(sess_dir.glob(f"{leaf_suffix}/{p.name}")):
            if match.is_file():
                return str(match)
    return raw


def train_pattern_model(ctx: dict) -> dict:
    """Train a portable `.lxm` pattern model from polygons + cloud/rasters."""
    import shapely

    pos_path = _resolve_existing_path(ctx, str(ctx.get("in0_path") or ctx.get("vector_path") or ""))
    if not pos_path or not Path(pos_path).is_file():
        raise RuntimeError("Train Pattern Model: connect Positive Polygons (Vector)")

    neg_path = _resolve_existing_path(ctx, str(ctx.get("neg_vector_path") or ""))
    extra_pos_path = _resolve_existing_path(ctx, str(ctx.get("extra_pos_vector_path") or ""))
    label_field = str(ctx.get("label_field") or "").strip()

    pos_geoms, neg_inline, vec_crs = _read_polygon_geoms(pos_path, label_field=label_field)
    if not pos_geoms:
        raise RuntimeError("Train Pattern Model: Positive Polygons layer contains no valid polygons")

    if extra_pos_path and Path(extra_pos_path).is_file():
        ep_pos, ep_neg, ep_crs = _read_polygon_geoms(extra_pos_path)
        extra_pos = ep_pos + ep_neg
        if ep_crs and vec_crs and ep_crs != vec_crs:
            extra_pos = _reproject_geoms_to_crs(extra_pos, ep_crs, vec_crs)
        pos_geoms.extend(extra_pos)

    neg_geoms = list(neg_inline)
    if neg_path and Path(neg_path).is_file():
        n_pos_extra, n_neg_extra, neg_crs = _read_polygon_geoms(neg_path)
        neg_extra = n_pos_extra + n_neg_extra
        if neg_crs and vec_crs and neg_crs != vec_crs:
            neg_extra = _reproject_geoms_to_crs(neg_extra, neg_crs, vec_crs)
        neg_geoms.extend(neg_extra)

    tiles = _collect_cloud_tiles(ctx)
    rasters = _collect_raster_inputs(ctx)
    if not tiles and not rasters:
        raise RuntimeError("Train Pattern Model: connect a Point Cloud and/or at least one Raster")

    use_geom = bool(ctx.get("use_geometric_features", False))
    feat_radii = str(ctx.get("feature_radii") or "0.5, 1, 2").strip()
    from lynceus.processing.point_features import parse_int_list

    ignore_set = set(parse_int_list(ctx.get("ignore_classes", "")))
    one_class = len(neg_geoms) == 0
    if tiles:
        x_pos, x_neg, feat_names, work_crs = _sample_training_from_cloud(
            tiles, rasters, pos_geoms, neg_geoms, vec_crs,
            use_geometric_features=use_geom,
            feature_radii=feat_radii,
            ignore_classes=ignore_set or None,
        )
        source_kind = "point_cloud"
    else:
        tr, ref_crs, h, w, mat, valid_hw, feat_names = _build_raster_grid_features(rasters)
        work_crs = ref_crs or vec_crs
        pos_r = _reproject_geoms_to_crs(pos_geoms, vec_crs, work_crs)
        neg_r = _reproject_geoms_to_crs(neg_geoms, vec_crs, work_crs)
        from rasterio.features import geometry_mask

        pos_mask = (~geometry_mask(pos_r, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw
        if not np.any(pos_mask):
            raise RuntimeError("Train Pattern Model: no valid raster pixels fell inside Positive Polygons")
        x_pos = mat[pos_mask.ravel()]
        if neg_r:
            neg_mask = (~geometry_mask(neg_r, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw & (~pos_mask)
            if not np.any(neg_mask):
                raise RuntimeError("Train Pattern Model: no valid raster pixels fell inside Negative Polygons")
            x_neg = mat[neg_mask.ravel()]
        else:
            pos_u = shapely.unary_union(pos_r)
            buf = [pos_u.buffer(max(abs(tr.a), abs(tr.e)))] if not pos_u.is_empty else pos_r
            buf_mask = (~geometry_mask(buf, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw
            bg_mask = valid_hw & (~buf_mask)
            if not np.any(bg_mask):
                bg_mask = valid_hw & (~pos_mask)
            x_neg = mat[bg_mask.ravel()]
            if x_neg.shape[0] > max(x_pos.shape[0] * 3, 2000):
                pick = np.random.default_rng(43).choice(x_neg.shape[0], max(x_pos.shape[0] * 3, 2000), replace=False)
                x_neg = x_neg[pick]
        source_kind = "raster"

    pos_geoms_work = _reproject_geoms_to_crs(pos_geoms, vec_crs, work_crs) if work_crs != vec_crs else pos_geoms
    geom_stats = _polygon_geometry_stats(pos_geoms_work)
    model, metrics = _fit_pattern_classifier(x_pos, x_neg, feat_names, one_class_mode=one_class)

    # Polygon-level 80/20 holdout evaluation when >= 5 positive polygons exist
    if len(pos_geoms) >= 5:
        rng_split = np.random.default_rng(42)
        p_perm = rng_split.permutation(len(pos_geoms))
        n_val_p = max(1, int(round(0.2 * len(pos_geoms))))
        val_pos_g = [pos_geoms[i] for i in p_perm[:n_val_p]]
        tr_pos_g = [pos_geoms[i] for i in p_perm[n_val_p:]]
        if len(neg_geoms) >= 5:
            n_perm = rng_split.permutation(len(neg_geoms))
            n_val_n = max(1, int(round(0.2 * len(neg_geoms))))
            val_neg_g = [neg_geoms[i] for i in n_perm[:n_val_n]]
            tr_neg_g = [neg_geoms[i] for i in n_perm[n_val_n:]]
        else:
            val_neg_g = list(neg_geoms)
            tr_neg_g = list(neg_geoms)
        try:
            if tiles:
                xp_tr, xn_tr, f_tr, _ = _sample_training_from_cloud(tiles, rasters, tr_pos_g, tr_neg_g, vec_crs, max_samples=20_000)
                xp_va, xn_va, _, _ = _sample_training_from_cloud(tiles, rasters, val_pos_g, val_neg_g, vec_crs, max_samples=10_000)
            else:
                from rasterio.features import geometry_mask
                vp_r = _reproject_geoms_to_crs(val_pos_g, vec_crs, work_crs)
                tp_r = _reproject_geoms_to_crs(tr_pos_g, vec_crs, work_crs)
                vn_r = _reproject_geoms_to_crs(val_neg_g, vec_crs, work_crs)
                tn_r = _reproject_geoms_to_crs(tr_neg_g, vec_crs, work_crs)
                m_tr_p = (~geometry_mask(tp_r, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw
                m_va_p = (~geometry_mask(vp_r, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw
                xp_tr, xp_va = mat[m_tr_p.ravel()], mat[m_va_p.ravel()]
                f_tr = feat_names
                if tn_r and vn_r:
                    m_tr_n = (~geometry_mask(tn_r, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw & (~m_tr_p)
                    m_va_n = (~geometry_mask(vn_r, out_shape=(h, w), transform=tr, all_touched=True)) & valid_hw & (~m_va_p)
                    xn_tr, xn_va = mat[m_tr_n.ravel()], mat[m_va_n.ravel()]
                else:
                    xn_tr, xn_va = x_neg, x_neg
            if xp_tr.shape[0] > 0 and xp_va.shape[0] > 0 and xn_tr.shape[0] > 0 and xn_va.shape[0] > 0:
                ho_model, _ = _fit_pattern_classifier(xp_tr, xn_tr, f_tr, one_class_mode=one_class)
                x_val = np.vstack([xp_va, xn_va])
                y_val = np.concatenate([np.ones(xp_va.shape[0]), np.zeros(xn_va.shape[0])])
                ho_metrics = _evaluate_binary_metrics(y_val, _predict_probs(ho_model, x_val))
                metrics.update(ho_metrics)
                metrics["evaluation_mode"] = "polygon_holdout_80_20"
        except Exception:
            pass
    model["source_kind"] = source_kind
    model["work_crs"] = work_crs
    model["geometry_stats"] = geom_stats
    model["metrics"] = metrics
    model["use_geometric_features"] = use_geom
    model["feature_radii"] = feat_radii

    from lynceus.nodes._paths import scoped_file

    model_path = Path(scoped_file(ctx, "pattern_model.lxm"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(model, indent=2), encoding="utf-8")

    metrics_path = Path(scoped_file(ctx, "training_metrics.csv"))
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["mode", "positive_only" if one_class else "positive_vs_negative"])
        writer.writerow(["evaluation_mode", metrics.get("evaluation_mode", "in_sample")])
        writer.writerow(["positive_polygons", geom_stats["count"]])
        writer.writerow(["positive_samples", metrics["positive_samples"]])
        writer.writerow(["negative_samples", metrics["negative_samples"]])
        writer.writerow(["accuracy", metrics["accuracy"]])
        writer.writerow(["precision", metrics["precision"]])
        writer.writerow(["recall", metrics["recall"]])
        writer.writerow(["f1", metrics["f1"]])
        writer.writerow(["median_object_area_m2", round(geom_stats["area_p50"], 3)])
        writer.writerow(["median_object_diam_m", round(geom_stats["equiv_diam_p50"], 3)])
        for fname, imp in sorted(metrics["importances"].items(), key=lambda kv: kv[1], reverse=True):
            writer.writerow([f"importance:{fname}", imp])

    return {
        "ml_model": str(model_path),
        "table": str(metrics_path),
        "file": str(model_path),
        "kind": "ML Model",
        "accuracy": metrics["accuracy"],
        "f1": metrics["f1"],
    }


def _vectorize_probability_grid(
    prob_hw: np.ndarray,
    transform,
    crs_str: str,
    geom_stats: dict,
    *,
    min_conf: float,
    split_touching: bool,
    z_grid: np.ndarray | None = None,
) -> tuple[list, list[dict]]:
    """Threshold, optionally watershed-split touching objects, and polygonize."""
    from rasterio.features import shapes as raster_shapes
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from shapely.geometry import shape as shapely_shape

    px_area = abs(float(transform.a) * float(transform.e))
    px_size = math.sqrt(max(px_area, 1e-9))
    area_min = max(px_area, 0.20 * float(geom_stats.get("area_min", 1.0)))
    area_max = max(area_min * 4.0, 3.5 * float(geom_stats.get("area_max", 1000.0)))
    equiv_diam = float(geom_stats.get("equiv_diam_p50", 3.0))

    mask = np.isfinite(prob_hw) & (prob_hw >= min_conf)
    if not np.any(mask):
        return [], []

    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    labeled, n_comp = ndimage.label(mask)
    min_pix = max(1, int(round(area_min / max(px_area, 1e-9))))
    if n_comp > 0:
        counts = np.bincount(labeled.ravel())
        keep_ids = counts >= min_pix
        keep_ids[0] = False
        mask = keep_ids[labeled]
        if not np.any(mask):
            return [], []

    if split_touching and equiv_diam > 0.0:
        dist = ndimage.distance_transform_edt(mask)
        min_dist_px = max(2, int(round(0.60 * equiv_diam / px_size)))
        local_max = (dist == ndimage.maximum_filter(dist, size=min_dist_px * 2 + 1)) & (dist >= max(1.0, 0.20 * equiv_diam / px_size))
        pk_r, pk_c = np.where(local_max)
        if pk_r.size >= 2:
            fg_r, fg_c = np.where(mask)
            tree = cKDTree(np.column_stack([pk_r, pk_c]))
            _, nearest_pk = tree.query(np.column_stack([fg_r, fg_c]))
            split_labels = np.zeros(mask.shape, dtype=np.int32)
            split_labels[fg_r, fg_c] = nearest_pk + 1
        else:
            split_labels, _ = ndimage.label(mask)
    else:
        split_labels, _ = ndimage.label(mask)

    geoms_out: list = []
    rows_out: list[dict] = []
    obj_id = 1
    for geom_dict, val in raster_shapes(split_labels.astype(np.int32), mask=(split_labels > 0), transform=transform):
        if int(val) <= 0:
            continue
        poly = shapely_shape(geom_dict)
        if poly.is_empty or poly.area < area_min or poly.area > area_max:
            continue
        # Compute mean confidence inside label pixels
        lbl_mask = split_labels == int(val)
        conf_val = float(np.mean(prob_hw[lbl_mask])) if np.any(lbl_mask) else min_conf
        row = {
            "object_id": obj_id,
            "confidence": round(conf_val, 4),
            "area_m2": round(float(poly.area), 3),
        }
        if z_grid is not None and np.any(lbl_mask):
            zv = z_grid[lbl_mask]
            zv = zv[np.isfinite(zv)]
            if zv.size > 0:
                row["z_mean"] = round(float(np.mean(zv)), 3)
                row["z_max"] = round(float(np.max(zv)), 3)
        geoms_out.append(poly)
        rows_out.append(row)
        obj_id += 1
    return geoms_out, rows_out


def detect_patterns(ctx: dict) -> dict:
    """Apply a `.lxm` model to classify Point Cloud and/or vectorize Raster/Cloud objects."""
    import geopandas as gpd
    import laspy
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_qml
    from lynceus.processing.tiler import _laz_backend

    model_path = _resolve_existing_path(
        ctx,
        str(ctx.get("in0_path") or ctx.get("ml_model_path") or ctx.get("model_file") or ""),
    )
    if not model_path or not Path(model_path).is_file():
        raise RuntimeError("Detect Patterns: connect a Trained Model (.lxm) or set Model file path")
    import zipfile

    if zipfile.is_zipfile(model_path):
        raise RuntimeError(
            "Detect Patterns: this model comes from Train Point Classifier; "
            "use Apply Point Classifier instead."
        )
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))

    target_cls = max(0, min(255, int(ctx.get("target_class_code", 20) or 20)))
    from lynceus.processing.point_features import parse_int_list

    protect_set = set(parse_int_list(ctx.get("protect_classes", "")))
    min_conf = float(ctx.get("min_confidence", 0.55) if ctx.get("min_confidence") is not None else 0.55)
    min_conf = max(0.05, min(0.99, min_conf))
    split_touching = bool(ctx.get("split_touching", True))

    tiles = _collect_cloud_tiles(ctx)
    rasters = _collect_raster_inputs(ctx)
    if not tiles and not rasters:
        raise RuntimeError("Detect Patterns: connect a Point Cloud and/or at least one Raster")

    cloud_out_path = ""
    prob_tif_path = Path(scoped_file(ctx, "pattern_probability.tif"))
    vec_out_path = Path(scoped_file(ctx, "detected_patterns.gpkg"))
    vec_out_path.parent.mkdir(parents=True, exist_ok=True)

    work_crs = str(model.get("work_crs") or "")
    prob_grid = None
    prob_tr = None
    z_grid = None

    if tiles:
        # Header pre-scan for streaming LAZ write (1 tile in RAM at a time)
        all_det_x: list[np.ndarray] = []
        all_det_y: list[np.ndarray] = []
        all_det_z: list[np.ndarray] = []
        all_det_p: list[np.ndarray] = []
        min_x, min_y, min_z = math.inf, math.inf, math.inf
        first_hdr = None
        for tile in tiles:
            with laspy.open(tile["file"], laz_backend=_laz_backend()) as reader:
                hdr = reader.header
                if first_hdr is None:
                    first_hdr = hdr
                c_crs = _clean_crs_from_header(hdr) or work_crs
                if c_crs:
                    work_crs = c_crs
                if hdr.point_count > 0:
                    min_x = min(min_x, float(hdr.mins[0]))
                    min_y = min(min_y, float(hdr.mins[1]))
                    min_z = min(min_z, float(hdr.mins[2]))

        prov_doc = ctx.get("_provenance")
        feat_names = list(model["feature_names"])
        geom_stats = dict(model.get("geometry_stats") or {})
        equiv_diam = float(geom_stats.get("equiv_diam_p50", 3.0))
        cloud_out_path = scoped_file(ctx, "detected_cloud.laz")

        if first_hdr is not None and math.isfinite(min_x):
            in_pdrf = int(first_hdr.point_format.id)
            out_pdrf = in_pdrf
            out_ver = str(first_hdr.version)
            if target_cls > 31 and in_pdrf < 6:
                out_pdrf = {0: 6, 1: 6, 2: 7, 3: 7, 4: 8, 5: 8}.get(in_pdrf, 6)
                out_ver = "1.4"
            new_hdr = laspy.LasHeader(version=out_ver, point_format=out_pdrf)
            new_hdr.scales = first_hdr.scales.copy()
            new_hdr.offsets = np.array(
                [math.floor(min_x), math.floor(min_y), math.floor(min_z)],
                dtype=np.float64,
            )
            has_prob_dim = False
            for extra in list(first_hdr.point_format.extra_dimensions):
                if extra.name == "pattern_prob":
                    has_prob_dim = True
                new_hdr.add_extra_dim(
                    laspy.ExtraBytesParams(
                        name=extra.name,
                        type=extra.dtype,
                        description=getattr(extra, "description", "") or "",
                    )
                )
            if not has_prob_dim:
                new_hdr.add_extra_dim(
                    laspy.ExtraBytesParams(name="pattern_prob", type=np.float32, description="Pattern match probability 0-1")
                )
            provenance.copy_product_vlrs(new_hdr, first_hdr)
            provenance.copy_header_identity(new_hdr, first_hdr)
            provenance.fill_las_header(new_hdr, prov_doc)

            tgt_dims = set(new_hdr.point_format.dimension_names)
            with laspy.open(cloud_out_path, mode="w", header=new_hdr, laz_backend=_laz_backend()) as writer:
                for tile in tiles:
                    bounds = tile.get("bounds")
                    if bounds and len(bounds) == 4:
                        core = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
                    elif all(k in tile for k in ("core_x_min", "core_y_min", "core_x_max", "core_y_max")):
                        core = (
                            float(tile["core_x_min"]),
                            float(tile["core_y_min"]),
                            float(tile["core_x_max"]),
                            float(tile["core_y_max"]),
                        )
                    else:
                        core = None
                    with laspy.open(tile["file"], laz_backend=_laz_backend()) as reader:
                        hdr_i = reader.header
                        las = reader.read()
                        cloud_i = las.points.array
                        if cloud_i.shape[0] == 0:
                            continue
                        xs, ys, mat, _ = _extract_cloud_features(
                            cloud_i, hdr_i, hdr_i.scales, hdr_i.offsets, rasters, work_crs,
                            expected_names=feat_names,
                            use_geometric_features=bool(model.get("use_geometric_features", False)),
                            feature_radii=str(model.get("feature_radii") or "0.5, 1, 2"),
                        )
                        if core is not None:
                            cx0, cy0, cx1, cy1 = core
                            core_m = (xs >= cx0) & (xs < cx1) & (ys >= cy0) & (ys < cy1)
                            if not np.any(core_m):
                                continue
                            cloud_i = cloud_i[core_m]
                            xs = xs[core_m]
                            ys = ys[core_m]
                            mat = mat[core_m]
                        probs_i = _predict_probs(model, mat)
                        match_i = probs_i >= min_conf
                        if protect_set and "classification" in (cloud_i.dtype.names or ()):
                            cls_raw = np.asarray(cloud_i["classification"], dtype=np.uint8)
                            match_i &= ~np.isin(cls_raw, list(protect_set))
                        if np.any(match_i):
                            zs_i = cloud_i["Z"].astype(np.float64) * hdr_i.scales[2] + hdr_i.offsets[2]
                            all_det_x.append(xs[match_i])
                            all_det_y.append(ys[match_i])
                            all_det_z.append(zs_i[match_i])
                            all_det_p.append(probs_i[match_i])

                        out_rec = laspy.ScaleAwarePointRecord.zeros(
                            cloud_i.shape[0],
                            point_format=new_hdr.point_format,
                            scales=new_hdr.scales,
                            offsets=new_hdr.offsets,
                        )
                        from lynceus.processing.point_features import (
                            copy_dimensions,
                            wrap_record,
                        )

                        copy_dimensions(
                            wrap_record(cloud_i, hdr_i, hdr_i.scales, hdr_i.offsets),
                            out_rec,
                        )
                        out_rec.x = xs
                        out_rec.y = ys
                        out_rec.z = cloud_i["Z"].astype(np.float64) * hdr_i.scales[2] + hdr_i.offsets[2]
                        if "classification" in tgt_dims:
                            cls_arr = np.asarray(out_rec["classification"], dtype=np.uint8).copy()
                            cls_arr[match_i] = target_cls
                            out_rec["classification"] = cls_arr
                        out_rec["pattern_prob"] = probs_i
                        writer.write_points(out_rec)
            provenance.write_sidecar(cloud_out_path, prov_doc)

        # Build 2D probability raster from detected points for clean object polygonization
        if all_det_x:
            dx = np.concatenate(all_det_x)
            dy = np.concatenate(all_det_y)
            dz = np.concatenate(all_det_z)
            dp = np.concatenate(all_det_p)
            res = max(0.20, min(2.0, equiv_diam / 8.0))
            x0, x1 = float(dx.min()) - res, float(dx.max()) + res
            y0, y1 = float(dy.min()) - res, float(dy.max()) + res
            w = max(2, int(math.ceil((x1 - x0) / res)))
            h = max(2, int(math.ceil((y1 - y0) / res)))
            if max(w, h) > 2048:
                scale = max(w, h) / 2048.0
                res *= scale
                w = max(2, int(math.ceil((x1 - x0) / res)))
                h = max(2, int(math.ceil((y1 - y0) / res)))
            prob_tr = from_origin(x0, y1, res, res)
            cols_i = np.clip(np.floor((dx - x0) / res).astype(np.int64), 0, w - 1)
            rows_i = np.clip(np.floor((y1 - dy) / res).astype(np.int64), 0, h - 1)
            prob_grid = np.zeros((h, w), dtype=np.float32)
            z_sum = np.zeros((h, w), dtype=np.float64)
            z_cnt = np.zeros((h, w), dtype=np.int32)
            np.maximum.at(prob_grid, (rows_i, cols_i), dp)
            np.add.at(z_sum, (rows_i, cols_i), dz)
            np.add.at(z_cnt, (rows_i, cols_i), 1)
            z_grid = np.where(z_cnt > 0, z_sum / np.maximum(1, z_cnt), np.nan)
    elif rasters:
        feat_names = list(model["feature_names"])
        geom_stats = dict(model.get("geometry_stats") or {})
        equiv_diam = float(geom_stats.get("equiv_diam_p50", 3.0))
        prob_tr, ref_crs, h, w, mat, valid_hw, _ = _build_raster_grid_features(
            rasters, expected_names=feat_names
        )
        if ref_crs:
            work_crs = ref_crs
        probs = _predict_probs(model, mat).reshape((h, w))
        prob_grid = np.where(valid_hw, probs, -9999.0).astype(np.float32)

    if prob_grid is not None and prob_tr is not None:
        with rasterio.open(
            prob_tif_path, "w", driver="GTiff",
            height=prob_grid.shape[0], width=prob_grid.shape[1], count=1,
            dtype="float32", crs=work_crs or None, transform=prob_tr, nodata=-9999.0,
        ) as ds:
            ds.write(prob_grid, 1)
        generate_qml(str(prob_tif_path), ramp_key="probability")

        geoms_out, rows_out = _vectorize_probability_grid(
            prob_grid, prob_tr, work_crs, geom_stats,
            min_conf=min_conf, split_touching=split_touching, z_grid=z_grid,
        )
    else:
        geoms_out, rows_out = [], []

    if geoms_out:
        gdf = gpd.GeoDataFrame(pd.DataFrame(rows_out), geometry=geoms_out, crs=work_crs or None)
    else:
        gdf = gpd.GeoDataFrame({"object_id": pd.Series(dtype="int64"), "confidence": pd.Series(dtype="float64"), "area_m2": pd.Series(dtype="float64")}, geometry=[], crs=work_crs or None)
    gdf.to_file(str(vec_out_path), driver="GPKG")

    out: dict = {
        "vector": str(vec_out_path),
        "detected_count": len(geoms_out),
        "kind": "Vector",
    }
    if prob_tif_path.is_file():
        out["raster"] = str(prob_tif_path)
    if cloud_out_path and Path(cloud_out_path).is_file():
        out["point_cloud"] = cloud_out_path
    return out
