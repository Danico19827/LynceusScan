# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Supervised per-point classifier for one LAS class (Qt-free).

Trains a gradient-boosted tree model on density-invariant geometric features
(see ``point_features``) from an already-classified cloud: points of the
target class are positives, all other points (minus ignored classes) are
negatives. The model is validated on spatially separated blocks and stored in
a ``.lxm`` container (zip: ``meta.json`` + ``model.skops``). Models are
serialised with ``skops`` and loaded with a type allow-list, never with raw
``pickle``.
"""

from __future__ import annotations

import csv
import functools
import json
import zipfile
from pathlib import Path

import numpy as np

from lynceus.processing.point_features import (
    DEFAULT_HEIGHT_CELLS,
    compute_point_features,
    parse_int_list,
    parse_radii,
    tile_core,
    wrap_record,
)

SCHEMA = "lynceus-point-classifier"
_TRUSTED_PREFIXES = ("sklearn.", "numpy.", "scipy.", "builtins.")


def _cloud_columns(rec) -> dict:
    dims = set(rec.point_format.dimension_names)
    return {
        "intensity": np.asarray(rec.intensity) if "intensity" in dims else None,
        "return_number": np.asarray(rec.return_number) if "return_number" in dims else None,
        "number_of_returns": np.asarray(rec.number_of_returns) if "number_of_returns" in dims else None,
        "red": np.asarray(rec.red) if "red" in dims else None,
        "green": np.asarray(rec.green) if "green" in dims else None,
        "blue": np.asarray(rec.blue) if "blue" in dims else None,
    }


def features_for_record(rec, spec: dict, workers: int = -1):
    """Compute the feature set described by ``spec`` for a point record."""
    cols = _cloud_columns(rec)
    return compute_point_features(
        np.asarray(rec.x),
        np.asarray(rec.y),
        np.asarray(rec.z),
        radii=tuple(spec["radii"]),
        height_cells=tuple(spec.get("height_cells", DEFAULT_HEIGHT_CELLS)),
        use_intensity=bool(spec.get("use_intensity", False)),
        intensity=cols["intensity"],
        use_returns=bool(spec.get("use_returns", False)),
        return_number=cols["return_number"],
        number_of_returns=cols["number_of_returns"],
        use_rgb=bool(spec.get("use_rgb", False)),
        red=cols["red"],
        green=cols["green"],
        blue=cols["blue"],
        workers=workers,
    )


def _make_estimator(max_iter: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=int(max_iter),
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=42,
    )


def _binary_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    pred = proba >= 0.5
    truth = y_true.astype(bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    iou = tp / max(1, tp + fp + fn)
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "iou": round(float(iou), 4),
    }


def _block_split(xy: np.ndarray, y: np.ndarray, block_m: float, frac: float):
    """Spatial-block holdout mask, or ``None`` when it cannot be done soundly."""
    bx = np.floor(xy[:, 0] / block_m).astype(np.int64)
    by = np.floor(xy[:, 1] / block_m).astype(np.int64)
    uniq, inv = np.unique(bx * 1_000_003 + by, return_inverse=True)
    if uniq.size < 4:
        return None
    rng = np.random.default_rng(42)
    n_val = max(1, int(round(frac * uniq.size)))
    is_val = np.isin(inv, rng.choice(uniq.size, n_val, replace=False))
    for mask in (is_val, ~is_val):
        if np.unique(y[mask]).size < 2 or min(np.sum(y[mask] == 1), np.sum(y[mask] == 0)) < 20:
            return None
    return is_val


def save_model(path: Path, estimator, meta: dict) -> None:
    import skops.io as sio

    blob = sio.dumps(estimator)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta.json", json.dumps(meta, indent=2))
        zf.writestr("model.skops", blob)


@functools.lru_cache(maxsize=4)
def _load_model_cached(path_str: str, mtime_ns: int):
    import skops.io as sio

    del mtime_ns  # Cache invalidation key only.
    p = Path(path_str)
    if not zipfile.is_zipfile(p):
        raise RuntimeError(
            "This .lxm file is not a Point Classifier model "
            "(it looks like a Pattern Model from Train Pattern Model)."
        )
    with zipfile.ZipFile(p) as zf:
        meta = json.loads(zf.read("meta.json").decode("utf-8"))
        blob = zf.read("model.skops")
    if meta.get("schema") != SCHEMA:
        raise RuntimeError("This .lxm file is not a Point Classifier model.")
    untrusted = sio.get_untrusted_types(data=blob)
    bad = [t for t in untrusted if not str(t).startswith(_TRUSTED_PREFIXES)]
    if bad:
        raise RuntimeError(f"Refusing to load model with unexpected types: {bad[:3]}")
    return sio.loads(blob, trusted=untrusted), meta


def load_model(path: str):
    """Load ``(estimator, meta)`` from a ``.lxm`` point-classifier container."""
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"Point classifier model not found: {path}")
    return _load_model_cached(str(p.resolve()), p.stat().st_mtime_ns)


def predict_proba(
    estimator,
    meta: dict,
    rec,
    chunk: int = 250_000,
    workers: int = -1,
    *,
    mask: np.ndarray | None = None,
    voxel_predict: bool = True,
    single_thread: bool = False,
) -> np.ndarray:
    """Positive-class probability for every point of ``rec``.

    When ``mask`` is given, only ``mask == True`` points are scored (others get
    ``0.0``). When ``voxel_predict`` is True, each occupied finest voxel is
    scored once and broadcast to its points. When ``single_thread`` is True,
    OpenMP/BLAS threads are capped to 1 so parallel tile workers do not thrash.
    """
    import contextlib

    fs = features_for_record(rec, meta["feature_spec"], workers=workers)
    if fs.n == 0:
        return np.zeros(0, dtype=np.float32)
    if list(fs.names) != list(meta["feature_names"]):
        raise RuntimeError(
            "Point classifier: feature layout does not match the trained model; retrain it"
        )
    proba = np.zeros(fs.n, dtype=np.float32)
    if mask is not None:
        elig_idx = np.flatnonzero(mask)
        if elig_idx.size == 0:
            return proba
    else:
        elig_idx = np.arange(fs.n, dtype=np.int64)

    rep_inv: np.ndarray | None = None
    if voxel_predict and fs._blocks:
        inv0 = fs._blocks[0][1]
        _, rep_pos, rep_inv = np.unique(
            inv0[elig_idx], return_index=True, return_inverse=True
        )
        pred_idx = elig_idx[rep_pos]
    else:
        pred_idx = elig_idx

    pos_col = int(list(estimator.classes_).index(1))
    pred_out = np.empty(pred_idx.size, dtype=np.float32)
    limit_ctx = contextlib.nullcontext()
    if single_thread:
        try:
            from threadpoolctl import threadpool_limits

            limit_ctx = threadpool_limits(limits=1)
        except Exception:
            limit_ctx = contextlib.nullcontext()
    with limit_ctx:
        for start in range(0, pred_idx.size, chunk):
            end = min(pred_idx.size, start + chunk)
            pred_out[start:end] = estimator.predict_proba(
                fs.take(pred_idx[start:end])
            )[:, pos_col]

    if rep_inv is not None:
        proba[elig_idx] = pred_out[rep_inv]
    else:
        proba[elig_idx] = pred_out
    return proba


def _parse_target_classes(ctx: dict) -> tuple[int, ...] | None | str:
    """Resolve target class setting: ``"all"``, tuple of >=2 ints (multiclass), or 1 int (binary)."""
    raw = str(ctx.get("target_classes") or "").strip().lower()
    if raw in ("all", "auto", "*"):
        return "all"
    if raw:
        vals = list(dict.fromkeys(parse_int_list(raw)))
        if vals:
            return tuple(vals)
    target = int(ctx.get("target_class", 6) if ctx.get("target_class") is not None else 6)
    return (target,)


def _multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]) -> dict:
    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for c in classes:
        truth = y_true == c
        pred = y_pred == c
        tp = int(np.sum(truth & pred))
        fp = int(np.sum(~truth & pred))
        fn = int(np.sum(truth & ~pred))
        support = int(np.sum(truth))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if support > 0:
            f1s.append(f1)
        per_class[str(c)] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": support,
        }
    return {
        "accuracy": round(float(np.mean(y_true == y_pred)), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
    }


def _discover_training_tiles(ctx: dict) -> list[dict]:
    from lynceus.processing.pattern_ml import _collect_cloud_tiles

    folder_raw = str(ctx.get("training_folder") or "").strip()
    if folder_raw:
        folder = Path(folder_raw)
        if not folder.is_dir():
            raise RuntimeError(f"Train Point Classifier: training folder not found: {folder}")
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in (".las", ".laz")
        )
        if not files:
            raise RuntimeError(f"Train Point Classifier: no .las/.laz files found in {folder}")
        return [{"tile_id": p.stem, "file": str(p)} for p in files]
    return _collect_cloud_tiles(ctx)


def _read_training_cloud(path: str, *, max_points: int = 8_000_000, rng=None):
    """Read a LAS/LAZ file, streaming-subsampling huge clouds (>max_points)."""
    import laspy

    from lynceus.processing.tiler import _laz_backend

    with laspy.open(path, laz_backend=_laz_backend()) as reader:
        hdr = reader.header
        total = int(hdr.point_count)
        if total == 0:
            return None, hdr
        if total <= max_points:
            return reader.read().points.array, hdr
        rng = rng or np.random.default_rng(42)
        keep_prob = float(max_points) / float(total)
        parts = []
        for chunk in reader.chunk_iterator(2_000_000):
            arr = np.asanyarray(chunk.array)
            mask = rng.random(arr.shape[0]) < keep_prob
            if np.any(mask):
                parts.append(arr[mask].copy())
        if not parts:
            return None, hdr
        return np.concatenate(parts), hdr


def predict_classes(
    estimator,
    meta: dict,
    rec,
    chunk: int = 250_000,
    workers: int = -1,
    *,
    mask: np.ndarray | None = None,
    voxel_predict: bool = True,
    single_thread: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict ``(class_codes, max_proba)`` for both binary and multiclass models."""
    import contextlib

    is_multiclass = meta.get("mode") == "multiclass"
    if not is_multiclass:
        proba = predict_proba(
            estimator, meta, rec, chunk=chunk, workers=workers,
            mask=mask, voxel_predict=voxel_predict, single_thread=single_thread,
        )
        codes = np.full(proba.shape[0], int(meta["target_class"]), dtype=np.uint8)
        return codes, proba

    fs = features_for_record(rec, meta["feature_spec"], workers=workers)
    if fs.n == 0:
        return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.float32)
    if list(fs.names) != list(meta["feature_names"]):
        raise RuntimeError(
            "Point classifier: feature layout does not match the trained model; retrain it"
        )
    out_codes = np.zeros(fs.n, dtype=np.uint8)
    out_proba = np.zeros(fs.n, dtype=np.float32)
    if mask is not None:
        elig_idx = np.flatnonzero(mask)
        if elig_idx.size == 0:
            return out_codes, out_proba
    else:
        elig_idx = np.arange(fs.n, dtype=np.int64)

    rep_inv: np.ndarray | None = None
    if voxel_predict and fs._blocks:
        inv0 = fs._blocks[0][1]
        _, rep_pos, rep_inv = np.unique(
            inv0[elig_idx], return_index=True, return_inverse=True
        )
        pred_idx = elig_idx[rep_pos]
    else:
        pred_idx = elig_idx

    classes_arr = np.asarray(estimator.classes_, dtype=np.uint8)
    pred_codes = np.empty(pred_idx.size, dtype=np.uint8)
    pred_prob = np.empty(pred_idx.size, dtype=np.float32)
    limit_ctx = contextlib.nullcontext()
    if single_thread:
        try:
            from threadpoolctl import threadpool_limits

            limit_ctx = threadpool_limits(limits=1)
        except Exception:
            limit_ctx = contextlib.nullcontext()
    with limit_ctx:
        for start in range(0, pred_idx.size, chunk):
            end = min(pred_idx.size, start + chunk)
            probs = estimator.predict_proba(fs.take(pred_idx[start:end]))
            best = np.argmax(probs, axis=1)
            pred_codes[start:end] = classes_arr[best]
            pred_prob[start:end] = probs[np.arange(best.size), best]

    if rep_inv is not None:
        out_codes[elig_idx] = pred_codes[rep_inv]
        out_proba[elig_idx] = pred_prob[rep_inv]
    else:
        out_codes[elig_idx] = pred_codes
        out_proba[elig_idx] = pred_prob
    return out_codes, out_proba


def _extract_cloud_samples(
    src_idx: int,
    tile: dict,
    spec: dict,
    *,
    is_multiclass: bool,
    target: int,
    target_set: set[int] | None,
    ignore: set[int],
    remap_lut: np.ndarray | None,
    per_tile: int,
    tree_workers: int,
):
    """Extract density-normalised, voxel-deduplicated samples from one cloud."""
    rng = np.random.default_rng(42 + src_idx)
    cloud, hdr = _read_training_cloud(tile["file"], rng=rng)
    if cloud is None:
        return None
    rec = wrap_record(cloud, hdr, hdr.scales, hdr.offsets)
    cls = np.asarray(rec.classification).copy()
    if remap_lut is not None:
        cls = remap_lut[cls]
    px = np.asarray(rec.x)
    py = np.asarray(rec.y)
    cand = np.ones(px.shape[0], dtype=bool)
    core = tile_core(tile)
    if core is not None:
        cand &= (px >= core[0]) & (px < core[2]) & (py >= core[1]) & (py < core[3])
    if ignore:
        cand &= ~np.isin(cls, list(ignore))

    if is_multiclass:
        if target_set is not None:
            cand &= np.isin(cls, list(target_set))
        cand_idx = np.flatnonzero(cand)
        if cand_idx.size == 0:
            return None
        fs = features_for_record(rec, spec, workers=tree_workers)
        inv0 = fs._blocks[0][1] if fs._blocks else None
        picked = []
        picked_y = []
        for c in np.unique(cls[cand_idx]):
            c_idx = cand_idx[cls[cand_idx] == c]
            if inv0 is not None and c_idx.size > 0:
                _, u_pos = np.unique(inv0[c_idx], return_index=True)
                c_idx = c_idx[u_pos]
            if c_idx.size > per_tile:
                c_idx = rng.choice(c_idx, per_tile, replace=False)
            picked.append(c_idx)
            picked_y.append(np.full(c_idx.size, int(c), dtype=np.uint8))
        if not picked:
            return None
        idx = np.concatenate(picked)
        return (
            src_idx,
            fs.names,
            fs.take(idx),
            np.concatenate(picked_y),
            np.column_stack([px[idx], py[idx]]),
            True,
        )

    pos_all = np.flatnonzero(cand & (cls == target))
    neg_all = np.flatnonzero(cand & (cls != target))
    has_pos = pos_all.size > 0
    if not has_pos and neg_all.size == 0:
        return None
    fs = features_for_record(rec, spec, workers=tree_workers)
    if fs._blocks:
        inv0 = fs._blocks[0][1]
        if pos_all.size:
            _, p_uniq = np.unique(inv0[pos_all], return_index=True)
            pos_all = pos_all[p_uniq]
        if neg_all.size:
            _, n_uniq = np.unique(inv0[neg_all], return_index=True)
            neg_all = neg_all[n_uniq]
    pos_idx = rng.choice(pos_all, min(pos_all.size, per_tile), replace=False) if pos_all.size else pos_all
    neg_idx = rng.choice(neg_all, min(neg_all.size, per_tile), replace=False) if neg_all.size else neg_all
    idx = np.concatenate([pos_idx, neg_idx])
    return (
        src_idx,
        fs.names,
        fs.take(idx),
        np.concatenate([np.ones(pos_idx.size, np.int8), np.zeros(neg_idx.size, np.int8)]),
        np.column_stack([px[idx], py[idx]]),
        has_pos,
    )


def train_point_classifier(ctx: dict) -> dict:
    """Train a binary (one-vs-rest) or multiclass point classifier."""
    import concurrent.futures
    import os

    from lynceus.nodes._paths import scoped_file

    tiles = _discover_training_tiles(ctx)
    if not tiles:
        raise RuntimeError(
            "Train Point Classifier: connect a classified Point Cloud or select a Training folder"
        )

    parsed_targets = _parse_target_classes(ctx)
    is_multiclass = parsed_targets == "all" or (
        isinstance(parsed_targets, tuple) and len(parsed_targets) >= 2
    )
    target = 0 if is_multiclass else int(parsed_targets[0])  # type: ignore[index]
    target_set = (
        set(parsed_targets)
        if isinstance(parsed_targets, tuple) and len(parsed_targets) >= 2
        else None
    )
    ignore = set(parse_int_list(ctx.get("ignore_classes", "7, 18")))
    if not is_multiclass:
        ignore.discard(target)
    elif target_set is not None:
        ignore -= target_set

    remap_lut: np.ndarray | None = None
    remap_text = str(ctx.get("class_remap") or "").strip()
    if remap_text:
        from lynceus.nodes.lidar.clean.reclassify import parse_class_mapping

        remap = parse_class_mapping(remap_text)
        remap_lut = np.arange(256, dtype=np.uint8)
        for s_c, d_c in remap.items():
            remap_lut[s_c] = d_c

    spec = {
        "radii": list(parse_radii(ctx.get("feature_radii", "0.5, 1, 2, 4"))),
        "height_cells": list(DEFAULT_HEIGHT_CELLS),
        "use_intensity": bool(ctx.get("use_intensity", False)),
        "use_returns": bool(ctx.get("use_returns", False)),
        "use_rgb": bool(ctx.get("use_rgb", False)),
    }
    max_samples = max(5_000, int(ctx.get("max_samples_per_class", 200_000) or 200_000))
    block_m = max(5.0, float(ctx.get("validation_block_m", 50.0) or 50.0))
    val_frac = min(0.5, max(0.1, float(ctx.get("validation_fraction", 0.25) or 0.25)))
    max_iter = max(20, int(ctx.get("n_trees", 200) or 200))
    min_class_f1 = float(ctx.get("min_class_f1", 0.10) if ctx.get("min_class_f1") is not None else 0.10)

    rng = np.random.default_rng(42)
    per_tile = max(2_000, int(3 * max_samples / max(1, len(tiles))))
    neg_only_budget = 3
    n_threads = min(len(tiles), max(1, min(os.cpu_count() or 4, 4)))
    raw_results: list = []

    if n_threads <= 1:
        for src_idx, tile in enumerate(tiles):
            res = _extract_cloud_samples(
                src_idx,
                tile,
                spec,
                is_multiclass=is_multiclass,
                target=target,
                target_set=target_set,
                ignore=ignore,
                remap_lut=remap_lut,
                per_tile=per_tile,
                tree_workers=-1,
            )
            if res is not None:
                raw_results.append(res)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [
                pool.submit(
                    _extract_cloud_samples,
                    src_idx,
                    tile,
                    spec,
                    is_multiclass=is_multiclass,
                    target=target,
                    target_set=target_set,
                    ignore=ignore,
                    remap_lut=remap_lut,
                    per_tile=per_tile,
                    tree_workers=1,
                )
                for src_idx, tile in enumerate(tiles)
            ]
            for fut in futs:
                res = fut.result()
                if res is not None:
                    raw_results.append(res)

    raw_results.sort(key=lambda r: r[0])
    xs_parts, y_parts, xy_parts, src_parts = [], [], [], []
    names: list[str] | None = None
    for src_idx, f_names, xs_p, y_p, xy_p, has_pos in raw_results:
        if not is_multiclass and not has_pos:
            if neg_only_budget <= 0:
                continue
            neg_only_budget -= 1
        names = f_names
        xs_parts.append(xs_p)
        y_parts.append(y_p)
        xy_parts.append(xy_p)
        src_parts.append(np.full(y_p.shape[0], src_idx, dtype=np.int32))

    if not xs_parts:
        raise RuntimeError("Train Point Classifier: no usable points found in the input cloud(s)")
    x_all = np.vstack(xs_parts)
    y_all = np.concatenate(y_parts)
    xy_all = np.vstack(xy_parts)
    src_all = np.concatenate(src_parts)

    if is_multiclass:
        uniq_c, cnt_c = np.unique(y_all, return_counts=True)
        valid_classes = [int(c) for c, n in zip(uniq_c, cnt_c, strict=True) if n >= 20]
        if len(valid_classes) < 2:
            raise RuntimeError(
                f"Train Point Classifier (multiclass): need at least 2 classes with >=20 points; "
                f"found {dict(zip(uniq_c.tolist(), cnt_c.tolist(), strict=True))}"
            )
        keep = np.zeros(y_all.shape[0], dtype=bool)
        for c in valid_classes:
            sel = np.flatnonzero(y_all == c)
            if sel.size > max_samples:
                sel = rng.choice(sel, max_samples, replace=False)
            keep[sel] = True
        x_all, y_all, xy_all, src_all = x_all[keep], y_all[keep], xy_all[keep], src_all[keep]
        unique_srcs = np.unique(src_all)
        is_val = None
        eval_mode = "in_sample"
        if unique_srcs.size >= 3:
            n_val_src = max(1, int(round(val_frac * unique_srcs.size)))
            val_srcs = rng.choice(unique_srcs, n_val_src, replace=False)
            cand_val = np.isin(src_all, val_srcs)
            if np.unique(y_all[~cand_val]).size >= 2 and np.unique(y_all[cand_val]).size >= 2:
                is_val = cand_val
                eval_mode = "leave_plots_out"
        if is_val is None:
            est_val = _make_estimator(max_iter).fit(x_all, y_all)
            sel = rng.choice(y_all.size, min(y_all.size, 25_000), replace=False)
            x_eval, y_eval = x_all[sel], y_all[sel]
        else:
            est_val = _make_estimator(max_iter).fit(x_all[~is_val], y_all[~is_val])
            x_eval, y_eval = x_all[is_val], y_all[is_val]
        y_pred = est_val.predict(x_eval)
        metrics = _multiclass_metrics(y_eval, y_pred, valid_classes)
        imp_model = est_val
        score_name = "f1_macro"
        n_pos = int(y_all.size)
        n_neg = 0
    else:
        valid_classes = [target]
        n_pos = int(np.sum(y_all == 1))
        n_neg = int(np.sum(y_all == 0))
        if n_pos < 50:
            raise RuntimeError(
                f"Train Point Classifier: only {n_pos} points of class {target} found; "
                "check 'Target class' (the cloud must keep its classification)"
            )
        if n_neg < 50:
            raise RuntimeError(
                "Train Point Classifier: no negative points available. Keep the other classes "
                "in the cloud so the model can learn what the target is NOT."
            )
        keep = np.zeros(y_all.shape[0], dtype=bool)
        for label in (1, 0):
            sel = np.flatnonzero(y_all == label)
            if sel.size > max_samples:
                sel = rng.choice(sel, max_samples, replace=False)
            keep[sel] = True
        x_all, y_all, xy_all = x_all[keep], y_all[keep], xy_all[keep]
        is_val = _block_split(xy_all, y_all, block_m, val_frac)
        if is_val is not None:
            est_val = _make_estimator(max_iter).fit(x_all[~is_val], y_all[~is_val])
            x_eval, y_eval = x_all[is_val], y_all[is_val]
            proba = est_val.predict_proba(x_eval)[:, list(est_val.classes_).index(1)]
            metrics = _binary_metrics(y_eval, proba)
            eval_mode = "spatial_block_holdout"
            imp_model = est_val
        else:
            est_val = _make_estimator(max_iter).fit(x_all, y_all)
            sel = rng.choice(y_all.size, min(y_all.size, 20_000), replace=False)
            x_eval, y_eval = x_all[sel], y_all[sel]
            proba = est_val.predict_proba(x_eval)[:, list(est_val.classes_).index(1)]
            metrics = _binary_metrics(y_eval, proba)
            eval_mode = "in_sample"
            imp_model = est_val
        score_name = "f1"

    importances: dict[str, float] = {}
    try:
        from sklearn.inspection import permutation_importance

        sub = rng.choice(y_eval.size, min(y_eval.size, 8_000), replace=False)
        perm = permutation_importance(
            imp_model, x_eval[sub], y_eval[sub], scoring=score_name, n_repeats=2, random_state=42
        )
        vals = np.maximum(perm.importances_mean, 0.0)
        total = float(vals.sum()) or 1.0
        importances = {str(n): round(float(v / total), 4) for n, v in zip(names or [], vals, strict=False)}
    except Exception:
        importances = {}

    dropped_classes: list[int] = []
    if is_multiclass and min_class_f1 > 0.0 and "per_class" in metrics:
        kept = [
            c for c in valid_classes
            if metrics["per_class"][str(c)]["support"] > 0
            and metrics["per_class"][str(c)]["f1"] >= min_class_f1
        ]
        if len(kept) >= 2 and len(kept) < len(valid_classes):
            dropped_classes = [c for c in valid_classes if c not in kept]
            valid_classes = kept
            k_mask = np.isin(y_all, valid_classes)
            x_all, y_all, xy_all = x_all[k_mask], y_all[k_mask], xy_all[k_mask]

    final = _make_estimator(max_iter).fit(x_all, y_all)
    meta = {
        "schema": SCHEMA,
        "version": 2 if is_multiclass else 1,
        "mode": "multiclass" if is_multiclass else "binary",
        "target_class": target,
        "classes": valid_classes,
        "dropped_classes": dropped_classes,
        "ignore_classes": sorted(ignore),
        "training_clouds": len(tiles),
        "feature_spec": spec,
        "feature_names": list(names or []),
        "metrics": {"evaluation_mode": eval_mode, **metrics, "positive_samples": n_pos, "negative_samples": n_neg},
        "importances": importances,
    }
    model_path = Path(scoped_file(ctx, "point_classifier.lxm"))
    save_model(model_path, final, meta)
    csv_path = Path(scoped_file(ctx, "point_classifier_metrics.csv"))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["metric", "value"])
        wr.writerow(["mode", meta["mode"]])
        wr.writerow(["training_clouds", len(tiles)])
        wr.writerow(["evaluation_mode", eval_mode])
        if is_multiclass:
            wr.writerow(["classes", ",".join(str(c) for c in valid_classes)])
            if dropped_classes:
                wr.writerow(["dropped_classes", ",".join(str(c) for c in dropped_classes)])
            wr.writerow(["macro_f1", metrics["macro_f1"]])
            wr.writerow(["accuracy", metrics["accuracy"]])
            for c_str, cm in metrics["per_class"].items():
                wr.writerow([f"class_{c_str}_f1", cm["f1"]])
                wr.writerow([f"class_{c_str}_precision", cm["precision"]])
                wr.writerow([f"class_{c_str}_recall", cm["recall"]])
                wr.writerow([f"class_{c_str}_support", cm["support"]])
        else:
            wr.writerow(["target_class", target])
            wr.writerow(["positive_samples", n_pos])
            wr.writerow(["negative_samples", n_neg])
            for key in ("precision", "recall", "f1", "iou"):
                wr.writerow([key, metrics[key]])
        wr.writerow(["feature_radii_m", " ".join(f"{r:g}" for r in spec["radii"])])
        for name, imp in sorted(importances.items(), key=lambda kv: kv[1], reverse=True):
            wr.writerow([f"importance:{name}", imp])
    return {
        "ml_model": str(model_path),
        "table": str(csv_path),
        "file": str(model_path),
        "kind": "ML Model",
        "mode": meta["mode"],
        "f1": metrics["f1"],
        "iou": metrics.get("iou", metrics["f1"]),
    }
