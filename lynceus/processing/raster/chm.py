# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Windowed Canopy Height Model (CHM = DSM - DTM) computation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from affine import Affine

from lynceus.processing.raster.budget import _VOID_BLOCK, NODATA, refuse_if_unfit
from lynceus.processing.raster_io import (
    _crop_to_valid,
    _raster_shape,
    _valid_bounds,
    _valid_box_and_occ_streaming,
    align_to_grid,
    read_geotiff,
    write_geotiff,
)
from lynceus.processing.terrain_ops import smooth_nodata

logger = logging.getLogger(__name__)

def _chm_overlap_plan(dtm_path, dsm_path, nodata) -> dict:
    """Overlap sizing for the heterogeneous CHM path (streaming only).

    No full reads: per-file valid boxes stream strip by strip, shapes come
    from headers. Returns pixel windows per input (1px safety margin,
    clamped), overlap/union cell counts and emptiness flags. Reads through
    these windows are cell-identical to full reads, so every downstream
    computation (bounds, align, subtract, smooth, crop) is byte-identical
    while the peak tracks the overlap instead of the union.
    """
    from rasterio.windows import Window

    plan: dict = {
        "empty_dtm": False, "empty_dsm": False, "disjoint": False,
        "dtm_win": None, "dsm_win": None,
        "dtm_box": None, "dsm_box": None,
        "dtm_occ": None, "dsm_occ": None,
        "occ_block": _VOID_BLOCK,
        "overlap_cells": 0, "union_cells": 0,
    }
    infos = []
    occ_blocks = []
    for path in (dtm_path, dsm_path):
        width, height, transform, _crs, _nd = _raster_shape(path)
        box, occ, obs_bs, _ = _valid_box_and_occ_streaming(
            str(path), nodata, _VOID_BLOCK
        )
        infos.append((width, height, transform, box, occ))
        occ_blocks.append(obs_bs)
        plan["union_cells"] += width * height
    (w1, h1, t1, box1, occ1), (w2, h2, t2, box2, occ2) = infos
    plan["dtm_box"], plan["dsm_box"] = box1, box2
    if occ_blocks[0] == occ_blocks[1]:
        plan["dtm_occ"], plan["dsm_occ"] = occ1, occ2
        plan["occ_block"] = occ_blocks[0]
    if box1 is None:
        plan["empty_dtm"] = True
        return plan
    if box2 is None:
        plan["empty_dsm"] = True
        return plan

    def world_box(transform, box):
        c0, r0, c1, r1 = box
        corners = [transform * (c, r) for c, r in
                   ((c0, r0), (c1, r0), (c0, r1), (c1, r1))]
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        return (min(xs), min(ys), max(xs), max(ys))

    wb1 = world_box(t1, box1)
    wb2 = world_box(t2, box2)
    ox0, oy0 = max(wb1[0], wb2[0]), max(wb1[1], wb2[1])
    ox1, oy1 = min(wb1[2], wb2[2]), min(wb1[3], wb2[3])
    if ox0 >= ox1 or oy0 >= oy1:
        plan["disjoint"] = True
        return plan
    for key, (w, h, transform) in (("dtm_win", infos[0][:3]),
                                   ("dsm_win", infos[1][:3])):
        inv = ~transform
        cols, rows = [], []
        for wx, wy in ((ox0, oy0), (ox1, oy0), (ox0, oy1), (ox1, oy1)):
            c, r = inv * (wx, wy)
            cols.append(c)
            rows.append(r)
        c0 = max(0, int(np.floor(min(cols))) - 1)
        r0 = max(0, int(np.floor(min(rows))) - 1)
        c1 = min(int(w), int(np.ceil(max(cols))) + 1)
        r1 = min(int(h), int(np.ceil(max(rows))) + 1)
        if c1 <= c0 or r1 <= r0:
            plan["disjoint"] = True
            return plan
        plan[key] = Window(c0, r0, c1 - c0, r1 - r0)
    plan["overlap_cells"] = max(
        plan["dtm_win"].width * plan["dtm_win"].height,
        plan["dsm_win"].width * plan["dsm_win"].height)
    return plan


def _chm_peak_need(plan: dict, *, smooth: bool, outres: bool,
                  pit: bool) -> int:
    """Peak working bytes for the CHM legacy path (documented estimate).

    Single formula behind routing and refusal alike (they can never
    disagree again): windowed phases scale by overlap, full-read phases
    (pit) by the union. Copies count live temporaries by active option —
    reads freed after align, then the smooth phase dominates.
    """
    union = max(int(plan.get("union_cells") or 0), 1)
    overlap = max(int(plan.get("overlap_cells") or 0), 1)
    if pit:
        return int(14.0 * union * 4)
    copies = 6.0 + (5.0 if smooth else 0.0) + (3.0 if outres else 0.0)
    return int(copies * overlap * 4)


def _chm_refuse(plan: dict, sources: list, budget_bytes,
                smooth: bool, outres: bool, pit: bool) -> None:
    """Honest refusal for the CHM legacy path, sized from cell counts.

    The need is the SAME peak the router measures (overlap cells × live
    temporaries, union cells for the pit full-read path) — never a
    file-size guess, so routing and refusal cannot disagree: a legacy
    run that fits never refuses, and an oversized unstackable grid
    always refuses instead of OOMing opaquely. File sizes appear only
    as context in the message, whose shape (and catalog key) never
    changes.
    """
    try:
        budget = int(budget_bytes or 0)
    except (TypeError, ValueError):
        return
    if budget <= 0:
        return
    need = _chm_peak_need(plan, smooth=smooth, outres=outres, pit=pit)
    if need <= budget:
        return
    total = 0
    try:
        for path in sources:
            total += Path(path).stat().st_size
    except OSError:
        return
    raise ValueError(
        f"CHM mosaic would need ~{need // (1024 ** 2):,} MiB "
        f"(inputs total ~{total // (1024 ** 2):,} MiB on disk, working "
        "copies included), "
        f"above the ~{budget // (1024 ** 2):,} MiB budget. Wire same-grid "
        "inputs, raise the memory budget, or run fewer products at once."
    )


def compute_chm(
    dtm_path: str | Path,
    dsm_path: str | Path,
    out_path: str | Path,
    crs: str | None = None,
    nodata: float = NODATA,
    smooth_enabled: bool = True,
    smooth_sigma: float = 0.5,
    max_height_m: float = 60.0,
    min_height_m: float = 0.0,
    metadata: dict | None = None,
    dtm_arr: np.ndarray | None = None,
    dtm_transform=None,
    dsm_arr: np.ndarray | None = None,
    dsm_transform=None,
    memory_budget_bytes: int | None = None,
    _overlap_plan: dict | None = None,
    stats: dict | None = None,
) -> str:
    """CHM = DSM - DTM where both have valid data; NODATA elsewhere.

    The two mosaics may differ in extent: they are aligned by the
    intersection of their valid bounds before subtraction. Heights are
    clamped to [min_height_m, max_height_m] and optional Gaussian
    smoothing is applied. Pre-loaded ``dtm_arr``/``dsm_arr`` (+ transforms)
    skip the file reads when the caller already holds them. Heterogeneous
    extents read only the overlap windows (cell-identical to full reads,
    so every step below is byte-identical) while the peak tracks the
    overlap instead of the union; refusal is sized the same way, with
    temporaries counted by active option. Windowed same-grid work goes
    through ``stack_mosaic`` instead, never here.
    """
    if memory_budget_bytes:
        # Temporaries by live option (reads freed after align, then the
        # smooth phase dominates): base 6, smooth +5, pit path sizes on
        # the union below via the preloaded branch.
        if dtm_arr is None and dsm_arr is None:
            if _overlap_plan is None:
                _overlap_plan = _chm_overlap_plan(
                    dtm_path, dsm_path, nodata)
            if (_overlap_plan["empty_dtm"] or _overlap_plan["empty_dsm"]
                    or _overlap_plan["disjoint"]):
                pass  # same ValueErrors as the full-read path below
            else:
                _chm_refuse(_overlap_plan, [dtm_path, dsm_path],
                            memory_budget_bytes, smooth_enabled, False,
                            False)
        else:
            copies = 8.0 + (9.0 if smooth_enabled else 0.0)
            refuse_if_unfit(
                [dtm_path, dsm_path], copies, memory_budget_bytes,
                "CHM mosaic",
            )
    if dtm_arr is None and dsm_arr is None:
        if _overlap_plan is None:
            _overlap_plan = _chm_overlap_plan(dtm_path, dsm_path, nodata)
        if _overlap_plan["empty_dtm"] or _overlap_plan["empty_dsm"]:
            raise ValueError("compute_chm: DTM/DSM without valid data")
        if _overlap_plan["disjoint"]:
            raise ValueError("compute_chm: DTM and DSM do not overlap")
        import rasterio

        with rasterio.open(str(dtm_path)) as src:
            dtm_arr = src.read(
                1, window=_overlap_plan["dtm_win"]).astype(np.float32)
            dtm_transform = src.window_transform(_overlap_plan["dtm_win"])
            crs_a = src.crs
        with rasterio.open(str(dsm_path)) as src:
            dsm_arr = src.read(
                1, window=_overlap_plan["dsm_win"]).astype(np.float32)
            dsm_transform = src.window_transform(_overlap_plan["dsm_win"])
            crs_b = src.crs
    else:
        if dtm_arr is None:
            dtm_arr, dtm_transform, crs_a = read_geotiff(dtm_path)
        else:
            crs_a = None
        if dsm_arr is None:
            dsm_arr, dsm_transform, crs_b = read_geotiff(dsm_path)
        else:
            crs_b = None
    crs_out = crs or crs_a or crs_b

    bounds_dtm = _valid_bounds(dtm_arr, dtm_transform, nodata)
    bounds_dsm = _valid_bounds(dsm_arr, dsm_transform, nodata)
    if bounds_dtm is None or bounds_dsm is None:
        raise ValueError("compute_chm: DTM/DSM without valid data")
    common = (
        max(bounds_dtm[0], bounds_dsm[0]),
        max(bounds_dtm[1], bounds_dsm[1]),
        min(bounds_dtm[2], bounds_dsm[2]),
        min(bounds_dtm[3], bounds_dsm[3]),
    )
    if common[0] >= common[2] or common[1] >= common[3]:
        raise ValueError("compute_chm: DTM and DSM do not overlap")

    inv = ~dtm_transform
    c0f, r0f = inv * (common[0], common[3])
    c1f, r1f = inv * (common[2], common[1])
    c0, r0 = int(round(float(c0f))), int(round(float(r0f)))
    shape = (
        int(round(float(r1f))) - r0,
        int(round(float(c1f))) - c0,
    )
    if shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("compute_chm: empty overlap window")
    target_transform = dtm_transform * Affine.translation(c0, r0)

    dtm_w = align_to_grid(dtm_arr, dtm_transform, shape, target_transform, nodata)
    dsm_w = align_to_grid(dsm_arr, dsm_transform, shape, target_transform, nodata)
    del dtm_arr, dsm_arr  # the windowed reads served their purpose

    both = (dtm_w != nodata) & (dsm_w != nodata)
    chm = np.full(shape, nodata, dtype=np.float32)
    if both.any():
        vals = (dsm_w[both] - dtm_w[both]).astype(np.float32)
        if stats is not None:
            stats["valid"] = int(vals.size)
            stats["neg"] = int((vals < -0.5).sum())
            stats["mean_diff"] = float(vals.mean())
        vals = np.clip(vals, min_height_m, max_height_m)
        chm[both] = vals
        del vals
    del dtm_w, dsm_w, both

    # NODATA-aware smoothing
    if smooth_enabled and smooth_sigma > 0:
        chm = smooth_nodata(chm, smooth_sigma, nodata)

    cropped, crop_transform = _crop_to_valid(chm, target_transform, nodata)
    write_geotiff(
        out_path, cropped, crop_transform, crs=crs_out, nodata=nodata, metadata=metadata
    )
    return str(out_path)
