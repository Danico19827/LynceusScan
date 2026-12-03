# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Bounded-memory windowed rasterizer for oversized LiDAR tiles."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
import logging
import math
from pathlib import Path

import numpy as np
from rasterio.windows import Window

from lynceus.processing.raster.accumulators import (
    MAX_TILE_GRID_SIDE,
    _crs_value,
    extent_mask,
)
from lynceus.processing.raster.budget import (
    NODATA,
    RASTER_GRID_BYTES_PER_CELL,
    _stable_grid_budget,
    _window_side,
)
from lynceus.processing.raster_io import (
    _DEFAULT_OCC_BLOCK,
    _open_tiled_output,
    _record_window_valid,
    _stamp_provenance_tag,
    _stamp_valid_metadata,
)

logger = logging.getLogger(__name__)

_TILE_WINDOW_MAX_SIDE = 2048


def tile_grid_fits(
    cols: int,
    rows: int,
    bytes_per_cell: int,
    memory_budget_bytes: int | None,
) -> tuple[bool, int]:
    """Return ``(fits_in_budget, active_budget_bytes)`` for one tile grid."""
    cols_i = int(cols)
    rows_i = int(rows)
    if cols_i > MAX_TILE_GRID_SIDE or rows_i > MAX_TILE_GRID_SIDE:
        raise ValueError(
            f"Tile raster dimensions ({rows_i:,} x {cols_i:,}) exceed safe limits; "
            "increase cell size."
        )
    budget, _ = _stable_grid_budget(memory_budget_bytes)
    bpc = max(1, int(bytes_per_cell))
    est_bytes = rows_i * cols_i * bpc
    return est_bytes <= budget, budget


def _coords_to_cr(
    x: np.ndarray,
    y: np.ndarray,
    transform,
    cols: int,
    rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert world coordinates to clipped ``(col, row)`` int32 indices."""
    c = np.floor((x - transform.c) / transform.a).astype(np.int64)
    r = np.floor((transform.f - y) / (-transform.e)).astype(np.int64)
    np.clip(c, 0, cols - 1, out=c)
    np.clip(r, 0, rows - 1, out=r)
    return c.astype(np.int32, copy=False), r.astype(np.int32, copy=False)


def _reduce_window(
    local_flat: np.ndarray,
    vals: np.ndarray | None,
    wh: int,
    ww: int,
    *,
    reducer: str,
    nodata: float,
) -> np.ndarray:
    """Reduce point samples in one ``(wh, ww)`` window to float32 pixels."""
    n = wh * ww
    if local_flat.size == 0:
        return np.full((wh, ww), nodata, dtype=np.float32)

    if reducer == "min":
        grid = np.full(n, np.inf, dtype=np.float32)
        np.minimum.at(grid, local_flat, np.asarray(vals, dtype=np.float32))
        out = np.where(np.isfinite(grid), grid, nodata).astype(np.float32)
    elif reducer == "max":
        grid = np.full(n, -np.inf, dtype=np.float32)
        np.maximum.at(grid, local_flat, np.asarray(vals, dtype=np.float32))
        out = np.where(np.isfinite(grid), grid, nodata).astype(np.float32)
    elif reducer == "mean":
        cnt = np.bincount(local_flat, minlength=n)
        sums = np.bincount(
            local_flat, weights=np.asarray(vals, dtype=np.float64), minlength=n
        )
        valid = cnt > 0
        out = np.full(n, nodata, dtype=np.float32)
        out[valid] = (sums[valid] / cnt[valid]).astype(np.float32)
    elif reducer == "mean_f32":
        cnt = np.bincount(local_flat, minlength=n).astype(np.int32, copy=False)
        sums = np.bincount(
            local_flat, weights=np.asarray(vals, dtype=np.float64), minlength=n
        ).astype(np.float32, copy=False)
        valid = cnt > 0
        out = np.full(n, nodata, dtype=np.float32)
        out[valid] = (sums[valid] / cnt[valid]).astype(np.float32)
    elif reducer == "median":
        order = np.argsort(local_flat, kind="stable")
        f_sorted = local_flat[order]
        v_sorted = np.asarray(vals, dtype=np.float64)[order]
        cells, starts, counts = np.unique(
            f_sorted, return_index=True, return_counts=True
        )
        out = np.full(n, nodata, dtype=np.float32)
        for cell, s, e in zip(
            cells.tolist(), starts.tolist(), (starts + counts).tolist(), strict=False
        ):
            out[cell] = np.float32(np.median(v_sorted[s:e]))
    elif reducer == "idw":
        order = np.argsort(local_flat, kind="stable")
        f_sorted = local_flat[order]
        v_sorted = np.asarray(vals, dtype=np.float64)[order]
        is_start = np.ones(f_sorted.shape[0], dtype=bool)
        is_start[1:] = f_sorted[1:] != f_sorted[:-1]
        gid = np.cumsum(is_start, dtype=np.int64) - 1
        counts = np.bincount(gid)
        means = np.bincount(gid, weights=v_sorted) / np.maximum(counts, 1)
        weights = np.ones(v_sorted.shape[0], dtype=np.float64) / np.maximum(
            (v_sorted - means[gid]) ** 2, 1e-6
        )
        wsum = np.bincount(gid, weights=weights)
        wval = np.bincount(gid, weights=weights * v_sorted)
        cells = f_sorted[is_start]
        out = np.full(n, nodata, dtype=np.float32)
        out[cells] = (wval / np.maximum(wsum, 1e-300)).astype(np.float32)
    elif reducer == "count":
        cnt = np.bincount(local_flat, minlength=n)
        valid = cnt > 0
        out = np.full(n, nodata, dtype=np.float32)
        out[valid] = cnt[valid].astype(np.float32)
    elif reducer == "unique":
        v_arr = np.asarray(vals)
        order = np.lexsort((v_arr, local_flat))
        f_s = local_flat[order]
        v_s = v_arr[order]
        first = np.concatenate(
            (
                np.ones(1, dtype=bool),
                (f_s[1:] != f_s[:-1]) | (v_s[1:] != v_s[:-1]),
            )
        )
        cnt = np.bincount(f_s[first], minlength=n)
        valid = cnt > 0
        out = np.full(n, nodata, dtype=np.float32)
        out[valid] = cnt[valid].astype(np.float32)
    elif reducer == "ratio":
        v_arr = np.asarray(vals)
        cnt_all = np.bincount(local_flat, minlength=n)
        gnd_pos = v_arr != 0
        if gnd_pos.any():
            cnt_gnd = np.bincount(local_flat[gnd_pos], minlength=n)
        else:
            cnt_gnd = np.zeros(n, dtype=np.int64)
        valid = cnt_all > 0
        out = np.full(n, nodata, dtype=np.float32)
        out[valid] = np.clip(
            cnt_gnd[valid] / cnt_all[valid], 0.0, 1.0
        ).astype(np.float32)
    else:
        raise ValueError(f"Unknown tile raster reducer: {reducer!r}")
    return out.reshape(wh, ww)


def _write_tile_window(
    dst,
    arr: np.ndarray,
    c0: int,
    r0: int,
    occ: set[tuple[int, int]],
    box_state: list,
    nodata: float,
    post_fn: Callable[[np.ndarray], np.ndarray] | None,
) -> None:
    if post_fn is not None:
        arr = post_fn(arr)
    arr32 = np.asarray(arr, dtype=np.float32)
    wh, ww = arr32.shape
    has_valid = _record_window_valid(
        arr32, c0, r0, occ, box_state, nodata, _DEFAULT_OCC_BLOCK
    )
    if has_valid:
        dst.write(arr32, 1, window=Window(c0, r0, ww, wh))


def _write_empty_windows(
    dst,
    cols: int,
    rows: int,
    win_side: int,
    fill_value: float,
    occ: set[tuple[int, int]],
    box_state: list,
    nodata: float,
) -> None:
    for r0 in range(0, rows, win_side):
        wh = min(win_side, rows - r0)
        for c0 in range(0, cols, win_side):
            ww = min(win_side, cols - c0)
            arr = np.full((wh, ww), fill_value, dtype=np.float32)
            has_valid = _record_window_valid(
                arr, c0, r0, occ, box_state, nodata, _DEFAULT_OCC_BLOCK
            )
            if has_valid:
                dst.write(arr, 1, window=Window(c0, r0, ww, wh))


def _flush_grouped_windows(
    dst,
    c_all: np.ndarray,
    r_all: np.ndarray,
    v_all: np.ndarray | None,
    *,
    wr0: int,
    wr1: int,
    wc0: int,
    wc1: int,
    cols: int,
    rows: int,
    win_side: int,
    reducer: str,
    nodata: float,
    occ: set[tuple[int, int]],
    box_state: list,
    post_fn: Callable[[np.ndarray], np.ndarray] | None,
    empty_fill_value: float | None,
) -> None:
    """Group in-memory samples across ``[wr0..wr1) x [wc0..wc1)`` and write windows."""
    n_band_cols = wc1 - wc0
    win_lookup: dict[int, tuple[int, int]] = {}
    if c_all.size > 0:
        wr_idx = r_all.astype(np.int64) // win_side - wr0
        wc_idx = c_all.astype(np.int64) // win_side - wc0
        win_id = wr_idx * n_band_cols + wc_idx
        order = np.argsort(win_id, kind="stable")
        win_sorted = win_id[order]
        c_sorted = c_all[order]
        r_sorted = r_all[order]
        v_sorted = v_all[order] if v_all is not None else None
        uniq_wins, starts, counts = np.unique(
            win_sorted, return_index=True, return_counts=True
        )
        win_lookup = {
            int(wid): (int(s), int(s + cnt))
            for wid, s, cnt in zip(
                uniq_wins.tolist(), starts.tolist(), counts.tolist(), strict=True
            )
        }
    else:
        c_sorted = r_sorted = v_sorted = None

    for wr in range(wr0, wr1):
        r0 = wr * win_side
        wh = min(win_side, rows - r0)
        for wc in range(wc0, wc1):
            c0 = wc * win_side
            ww = min(win_side, cols - c0)
            span = win_lookup.get((wr - wr0) * n_band_cols + (wc - wc0))
            if span is None:
                if empty_fill_value is not None:
                    arr = np.full((wh, ww), empty_fill_value, dtype=np.float32)
                    has_valid = _record_window_valid(
                        arr, c0, r0, occ, box_state, nodata, _DEFAULT_OCC_BLOCK
                    )
                    if has_valid:
                        dst.write(arr, 1, window=Window(c0, r0, ww, wh))
                continue
            s, e = span
            local_flat = (
                (r_sorted[s:e] - r0).astype(np.int64) * ww
                + (c_sorted[s:e] - c0).astype(np.int64)
            )
            vals_slice = v_sorted[s:e] if v_sorted is not None else None
            arr = _reduce_window(
                local_flat, vals_slice, wh, ww, reducer=reducer, nodata=nodata
            )
            _write_tile_window(
                dst, arr, c0, r0, occ, box_state, nodata, post_fn
            )


def _collect_band_points(
    chunk_iter_fn: Callable,
    extent_fn: Callable,
    transform,
    cols: int,
    rows: int,
    *,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    cap_bytes: int,
    need_vals: bool,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray | None]:
    """Stream chunks once collecting points inside ``[c0..c1) x [r0..r1)``."""
    c_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    used_bytes = 0
    gen = chunk_iter_fn(extent_fn)
    with closing(gen) if hasattr(gen, "close") else _nullcontext():
        for x, y, vals in gen:
            if x.size == 0:
                continue
            cc, rr = _coords_to_cr(x, y, transform, cols, rows)
            sel = (cc >= c0) & (cc < c1) & (rr >= r0) & (rr < r1)
            if not sel.any():
                continue
            cs = cc[sel]
            rs = rr[sel]
            part_bytes = int(cs.nbytes + rs.nbytes)
            if need_vals and vals is not None:
                vs = np.asarray(vals)[sel]
                part_bytes += int(vs.nbytes)
                v_parts.append(vs)
            used_bytes += part_bytes
            if used_bytes > cap_bytes:
                return True, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), None
            c_parts.append(cs)
            r_parts.append(rs)
    if not c_parts:
        return False, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), None
    c_all = np.concatenate(c_parts)
    r_all = np.concatenate(r_parts)
    v_all = np.concatenate(v_parts) if (need_vals and v_parts) else None
    return False, c_all, r_all, v_all


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _stream_region_subbanded(
    dst,
    chunk_iter_fn: Callable,
    extent_fn: Callable,
    transform,
    cols: int,
    rows: int,
    *,
    wr0: int,
    wr1: int,
    wc0: int,
    wc1: int,
    win_side: int,
    point_mem_cap: int,
    need_vals: bool,
    reducer: str,
    nodata: float,
    occ: set[tuple[int, int]],
    box_state: list,
    post_fn: Callable[[np.ndarray], np.ndarray] | None,
    empty_fill_value: float | None,
) -> None:
    """Recursively stream row/col sub-bands until each batch fits ``point_mem_cap``."""
    r0 = wr0 * win_side
    r1 = min(rows, wr1 * win_side)
    c0 = wc0 * win_side
    c1 = min(cols, wc1 * win_side)
    overflow, c_all, r_all, v_all = _collect_band_points(
        chunk_iter_fn,
        extent_fn,
        transform,
        cols,
        rows,
        c0=c0,
        r0=r0,
        c1=c1,
        r1=r1,
        cap_bytes=point_mem_cap,
        need_vals=need_vals,
    )
    if not overflow:
        _flush_grouped_windows(
            dst,
            c_all,
            r_all,
            v_all,
            wr0=wr0,
            wr1=wr1,
            wc0=wc0,
            wc1=wc1,
            cols=cols,
            rows=rows,
            win_side=win_side,
            reducer=reducer,
            nodata=nodata,
            occ=occ,
            box_state=box_state,
            post_fn=post_fn,
            empty_fill_value=empty_fill_value,
        )
        return

    n_wr = wr1 - wr0
    n_wc = wc1 - wc0
    if n_wr > 1:
        mid = wr0 + n_wr // 2
        for sub_wr0, sub_wr1 in ((wr0, mid), (mid, wr1)):
            _stream_region_subbanded(
                dst, chunk_iter_fn, extent_fn, transform, cols, rows,
                wr0=sub_wr0, wr1=sub_wr1, wc0=wc0, wc1=wc1,
                win_side=win_side, point_mem_cap=point_mem_cap,
                need_vals=need_vals, reducer=reducer, nodata=nodata,
                occ=occ, box_state=box_state, post_fn=post_fn,
                empty_fill_value=empty_fill_value,
            )
    elif n_wc > 1:
        mid = wc0 + n_wc // 2
        for sub_wc0, sub_wc1 in ((wc0, mid), (mid, wc1)):
            _stream_region_subbanded(
                dst, chunk_iter_fn, extent_fn, transform, cols, rows,
                wr0=wr0, wr1=wr1, wc0=sub_wc0, wc1=sub_wc1,
                win_side=win_side, point_mem_cap=point_mem_cap,
                need_vals=need_vals, reducer=reducer, nodata=nodata,
                occ=occ, box_state=box_state, post_fn=post_fn,
                empty_fill_value=empty_fill_value,
            )
    else:
        # Even a single window holds > point_mem_cap of points: stream unbounded
        # into that one window's (<= 2048x2048) pixel array rather than failing.
        _overflow2, c_single, r_single, v_single = _collect_band_points(
            chunk_iter_fn, extent_fn, transform, cols, rows,
            c0=c0, r0=r0, c1=c1, r1=r1,
            cap_bytes=1 << 60,
            need_vals=need_vals,
        )
        _flush_grouped_windows(
            dst, c_single, r_single, v_single,
            wr0=wr0, wr1=wr1, wc0=wc0, wc1=wc1,
            cols=cols, rows=rows, win_side=win_side,
            reducer=reducer, nodata=nodata, occ=occ,
            box_state=box_state, post_fn=post_fn,
            empty_fill_value=empty_fill_value,
        )


def write_windowed_tile_raster(
    out_path: str | Path,
    transform,
    cols: int,
    rows: int,
    chunk_iter_fn: Callable[[Callable], object],
    *,
    reducer: str,
    crs: str | None = None,
    nodata: float = NODATA,
    metadata: dict | None = None,
    memory_budget_bytes: int | None = None,
    bytes_per_cell: int = RASTER_GRID_BYTES_PER_CELL,
    post_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    empty_fill_value: float | None = None,
    point_mem_cap_bytes: int | None = None,
) -> None:
    """Rasterize any arbitrarily large tile grid in bounded 256-aligned windows.

    Streams chunks once into compact point buckets when points fit under
    ``point_mem_cap_bytes`` (the common sparse-supertile case), falling back to
    bounded row/column streaming if even raw points exceed RAM. Output uses the
    house tiled sparse GeoTIFF format + valid-box/occupancy/provenance tags.
    """
    budget, _ = _stable_grid_budget(memory_budget_bytes)
    win_side = min(
        _TILE_WINDOW_MAX_SIDE,
        _window_side(budget, max(8, int(bytes_per_cell)), copies=2),
    )
    point_mem_cap = (
        max(1, int(point_mem_cap_bytes))
        if point_mem_cap_bytes is not None
        else max(32 * 1024 * 1024, budget // 3)
    )
    need_vals = reducer != "count"

    def _extent_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return extent_mask(x, y, transform, cols, rows)

    overflow, c_all, r_all, v_all = _collect_band_points(
        chunk_iter_fn,
        _extent_fn,
        transform,
        cols,
        rows,
        c0=0,
        r0=0,
        c1=cols,
        r1=rows,
        cap_bytes=point_mem_cap,
        need_vals=need_vals,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp.tif")
    n_win_rows = math.ceil(rows / win_side)
    n_win_cols = math.ceil(cols / win_side)

    occ: set[tuple[int, int]] = set()
    box_state = [cols, rows, 0, 0, True]
    try:
        with _open_tiled_output(
            tmp_p,
            cols,
            rows,
            transform,
            _crs_value(crs),
            nodata,
            1,
            "float32",
            metadata=metadata,
        ) as dst:
            if overflow:
                del c_all, r_all, v_all
                _stream_region_subbanded(
                    dst,
                    chunk_iter_fn,
                    _extent_fn,
                    transform,
                    cols,
                    rows,
                    wr0=0,
                    wr1=n_win_rows,
                    wc0=0,
                    wc1=n_win_cols,
                    win_side=win_side,
                    point_mem_cap=point_mem_cap,
                    need_vals=need_vals,
                    reducer=reducer,
                    nodata=nodata,
                    occ=occ,
                    box_state=box_state,
                    post_fn=post_fn,
                    empty_fill_value=empty_fill_value,
                )
            elif c_all.size == 0:
                if empty_fill_value is not None:
                    _write_empty_windows(
                        dst,
                        cols,
                        rows,
                        win_side,
                        float(empty_fill_value),
                        occ,
                        box_state,
                        nodata,
                    )
            else:
                _flush_grouped_windows(
                    dst,
                    c_all,
                    r_all,
                    v_all,
                    wr0=0,
                    wr1=n_win_rows,
                    wc0=0,
                    wc1=n_win_cols,
                    cols=cols,
                    rows=rows,
                    win_side=win_side,
                    reducer=reducer,
                    nodata=nodata,
                    occ=occ,
                    box_state=box_state,
                    post_fn=post_fn,
                    empty_fill_value=empty_fill_value,
                )
            valid_box = (
                (box_state[0], box_state[1], box_state[2], box_state[3])
                if box_state[2] > box_state[0] and box_state[3] > box_state[1]
                else None
            )
            _stamp_valid_metadata(
                dst,
                cols,
                rows,
                nodata,
                valid_box,
                occ,
                _DEFAULT_OCC_BLOCK,
                all_finite=box_state[4],
            )
            _stamp_provenance_tag(dst, metadata)
        tmp_p.replace(out_p)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise
