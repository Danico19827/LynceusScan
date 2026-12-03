# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Mosaic finishing, halo smoothing, and DEM/stack merging."""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import logging
import math
import os
from pathlib import Path
import threading

import numpy as np
from affine import Affine
from rasterio.merge import merge as rio_merge

from lynceus.processing.raster.budget import (
    _VOID_BLOCK,
    _WINDOW_WORKING_COPIES,
    NODATA,
    _finish_copies,
    _free_bytes_now,
    _note_bounded,
    _window_side,
    refuse_if_unfit,
)
from lynceus.processing.raster_io import (
    _box_hits,
    _crop_to_valid,
    _mosaic_plan,
    _mosaic_source_boxes,
    _open_tiled_output,
    _record_window_valid,
    _stamp_valid_metadata,
    _valid_box_and_occ_streaming,
    _valid_box_streaming,
    load_dem_masked,
    write_geotiff,
)
from lynceus.processing.terrain_ops import fill_holes, median_nodata, smooth_nodata

logger = logging.getLogger(__name__)


def _mosaic_threads(solo: bool = False) -> int:
    """Bounded worker-thread count for parallel mosaic reads and ops."""
    cores = os.cpu_count() or 4
    if solo or os.environ.get("OMP_NUM_THREADS") != "1":
        return max(2, min(8, cores - 1))
    return max(2, min(6, cores // 2))


class _ReaderCache:
    """Thread-local bounded LRU cache of open rasterio read handles."""

    def __init__(self, max_per_thread: int = 16) -> None:
        self._max = max(1, int(max_per_thread))
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._all: list = []

    def read_window(self, path: str, band_or_all, window):
        import rasterio

        cache: OrderedDict | None = getattr(self._tls, "handles", None)
        if cache is None:
            cache = OrderedDict()
            self._tls.handles = cache
        ds = cache.get(path)
        if ds is not None:
            cache.move_to_end(path)
        else:
            if len(cache) >= self._max:
                _, victim = cache.popitem(last=False)
                with self._lock:
                    try:
                        self._all.remove(victim)
                    except ValueError:
                        pass
                try:
                    victim.close()
                except Exception:
                    pass
            ds = rasterio.open(path)
            cache[path] = ds
            with self._lock:
                self._all.append(ds)
        if band_or_all is None:
            return ds.read(window=window)
        return ds.read(band_or_all, window=window)

    def close_all(self) -> None:
        with self._lock:
            handles = list(self._all)
            self._all.clear()
        for ds in handles:
            try:
                ds.close()
            except Exception:
                pass


def _finish_ops_single(
    arr: np.ndarray,
    resolution: float,
    fill_dist_m: float,
    smooth_sigma: float,
    median_size: int,
    nodata: float,
):
    """Run hole fill, Gaussian smooth, and median on a single patch."""
    if fill_dist_m > 0:
        arr = fill_holes(arr, resolution, fill_dist_m, nodata)
    if smooth_sigma > 0:
        arr = smooth_nodata(arr, smooth_sigma, nodata)
    if median_size > 1:
        arr = median_nodata(arr, size=median_size, nodata=nodata)
    return arr


def _finish_ops_region(
    arr: np.ndarray,
    r_start: int,
    r_stop: int,
    c_start: int,
    c_stop: int,
    resolution: float,
    fill_dist_m: float,
    smooth_sigma: float,
    median_size: int,
    nodata: float,
    *,
    executor: ThreadPoolExecutor | None = None,
) -> np.ndarray:
    """Apply finishing ops for ``arr[r_start:r_stop, c_start:c_stop]`` in L3 tiles."""
    reg_h = r_stop - r_start
    reg_w = c_stop - c_start
    if reg_h <= 0 or reg_w <= 0:
        return arr[r_start:r_stop, c_start:c_stop]
    if fill_dist_m <= 0 and smooth_sigma <= 0 and median_size <= 1:
        return arr[r_start:r_stop, c_start:c_stop]

    halo = _finish_halo(fill_dist_m, smooth_sigma, median_size, resolution)
    h, w = arr.shape
    if halo <= 0:
        done = _finish_ops_single(
            arr, resolution, fill_dist_m, smooth_sigma, median_size, nodata
        )
        return done[r_start:r_stop, c_start:c_stop]

    tile_sz = max(512, min(1024, ((4 * halo + 255) // 256) * 256))
    if reg_h * reg_w < 512 * 512 * 2 or halo > min(reg_h, reg_w) // 2:
        er0, er1 = max(0, r_start - halo), min(h, r_stop + halo)
        ec0, ec1 = max(0, c_start - halo), min(w, c_stop + halo)
        done = _finish_ops_single(
            arr[er0:er1, ec0:ec1],
            resolution,
            fill_dist_m,
            smooth_sigma,
            median_size,
            nodata,
        )
        return done[r_start - er0 : r_stop - er0, c_start - ec0 : c_stop - ec0]

    coords = []
    for tr0 in range(r_start, r_stop, tile_sz):
        tr1 = min(r_stop, tr0 + tile_sz)
        er0 = max(0, tr0 - halo)
        er1 = min(h, tr1 + halo)
        for tc0 in range(c_start, c_stop, tile_sz):
            tc1 = min(c_stop, tc0 + tile_sz)
            ec0 = max(0, tc0 - halo)
            ec1 = min(w, tc1 + halo)
            coords.append((tr0, tr1, tc0, tc1, er0, er1, ec0, ec1))

    out = np.full((reg_h, reg_w), nodata, dtype=arr.dtype)

    def _run_tile(box):
        tr0, tr1, tc0, tc1, er0, er1, ec0, ec1 = box
        patch = arr[er0:er1, ec0:ec1]
        if not (patch != nodata).any():
            return None
        done = _finish_ops_single(
            patch, resolution, fill_dist_m, smooth_sigma, median_size, nodata
        )
        core_patch = done[tr0 - er0 : tr1 - er0, tc0 - ec0 : tc1 - ec0]
        return tr0 - r_start, tr1 - r_start, tc0 - c_start, tc1 - c_start, core_patch

    if executor is not None:
        for item in executor.map(_run_tile, coords):
            if item is not None:
                or0, or1, oc0, oc1, core_patch = item
                out[or0:or1, oc0:oc1] = core_patch
    else:
        with ThreadPoolExecutor(max_workers=_mosaic_threads()) as ex:
            for item in ex.map(_run_tile, coords):
                if item is not None:
                    or0, or1, oc0, oc1, core_patch = item
                    out[or0:or1, oc0:oc1] = core_patch
    return out


def _finish_ops(arr: np.ndarray, resolution: float, fill_dist_m: float,
                smooth_sigma: float, median_size: int, nodata: float):
    """Post-merge finishing shared by the direct and windowed writers."""
    if arr.ndim == 2 and arr.size >= 512 * 512 * 2:
        return _finish_ops_region(
            arr, 0, arr.shape[0], 0, arr.shape[1],
            resolution, fill_dist_m, smooth_sigma, median_size, nodata,
        )
    return _finish_ops_single(
        arr, resolution, fill_dist_m, smooth_sigma, median_size, nodata
    )


def _finish_halo(fill_dist_m: float, smooth_sigma: float, median_size: int,
                 resolution: float) -> int:
    """Window halo covering the composed finishing ops (additive rule).

    The ops run in sequence (fill, then smooth, then median), so supports
    add up: the fill reaches max_dist past valid data and the smooth needs
    its 4σ neighborhood beyond that. Core cells see identical neighborhoods
    either way. Gaussian truncation is 4σ, the median pad is size//2.
    """
    halo = 0
    if fill_dist_m > 0 and resolution > 0:
        halo += int(math.ceil(fill_dist_m / resolution))
    if smooth_sigma > 0:
        halo += int(4.0 * smooth_sigma) + 1
    if median_size > 1:
        halo += int(median_size) // 2
    return halo


def finish_mosaic(
    sources: list[str | Path],
    out_path: str | Path,
    *,
    crs: str | None = None,
    nodata: float = NODATA,
    metadata: dict | None = None,
    fill_dist_m: float = 0.0,
    smooth_sigma: float = 0.0,
    median_size: int = 0,
    resolution: float = 1.0,
    crop_to_valid: bool = True,
    method: str = "first",
    memory_budget_bytes: int | None = None,
    notes: list | None = None,
) -> str:
    """Merge tile fragments into one finished mosaic, direct or windowed.

    The finishing ops (hole fill, Gaussian smooth, median, valid crop) run
    in both modes with byte-identical results: the windowed writer sizes a
    halo from each op's support, so core cells see the same neighborhoods.
    Mode selects by data — full fit inside ``memory_budget_bytes`` goes
    direct (the legacy ``merge_geotiffs`` path, heterogeneous inputs and
    non-first methods included); otherwise windows of bounded RAM stream
    the same mosaic. Unset budget keeps the legacy behavior bit for bit.
    The windowed mode appends one notice to ``notes`` (same resolution,
    slower) for the engine to forward.
    """
    from rasterio.windows import Window

    ordered = sorted({str(Path(s)) for s in sources})
    if not ordered:
        raise ValueError("No tile rasters to merge")
    crs = crs or "EPSG:4326"
    out_path = Path(out_path)
    try:
        budget = int(memory_budget_bytes or 0)
    except (TypeError, ValueError):
        budget = 0
    plan = None
    union_fits = False
    skip_reason = ""
    if budget > 0 and method == "first":
        plan = _mosaic_plan(ordered)
        if "skipped" in plan:
            skip_reason = str(plan["skipped"])
            plan = None
        elif (
            plan["width"] * plan["height"] * 4 * max(1, plan["count"])
            * _finish_copies(fill_dist_m, smooth_sigma, median_size)
            <= budget
        ):
            # Full fit: the legacy direct path (windowed mode would only
            # add file-open churn and tiled-output overhead here).
            plan = None
            union_fits = True
    if plan is None and budget > 0 and not union_fits:
        # No union plan (heterogeneous inputs or non-first method): size
        # the need from file sizes and refuse honestly instead of OOMing
        # opaquely inside the merge.
        refuse_if_unfit(
            ordered,
            _finish_copies(fill_dist_m, smooth_sigma, median_size),
            budget,
            f"Mosaic {out_path.name}"
            + (f" ({skip_reason})" if skip_reason else ""),
        )
    if plan is None:
        dest, transform = rio_merge(ordered, nodata=nodata, dtype="float32",
                                    method=method)
        arr = dest[0]
        # Legacy order (fill/smooth/median BEFORE crop): the ops run on
        # the full union so the fillable fringe survives, and the crop
        # then keeps it (it is valid data now). Crop-first would silently
        # drop the fringe and diverge from the windowed writer.
        arr = _finish_ops(arr, resolution, fill_dist_m, smooth_sigma,
                          median_size, nodata)
        if crop_to_valid:
            arr, transform = _crop_to_valid(arr, transform, nodata)
        write_geotiff(out_path, arr, transform, crs=crs, nodata=nodata,
                      metadata=metadata)
        return str(out_path)

    count = plan["count"]
    west, north = plan["west"], plan["north"]
    res_x, res_y = plan["res_x"], plan["res_y"]
    src_boxes = _mosaic_source_boxes(plan, nodata)
    if src_boxes:
        box = (
            min(b[0] for b in src_boxes), min(b[1] for b in src_boxes),
            max(b[2] for b in src_boxes), max(b[3] for b in src_boxes),
        )
    else:
        box = (0, 0, plan["width"], plan["height"])
    if fill_dist_m > 0 and resolution > 0:
        fill_cells = int(math.ceil(fill_dist_m / resolution))
        box = (
            max(0, box[0] - fill_cells), max(0, box[1] - fill_cells),
            min(plan["width"], box[2] + fill_cells),
            min(plan["height"], box[3] + fill_cells),
        )
    if not crop_to_valid:
        box = (0, 0, plan["width"], plan["height"])
    out_w, out_h = box[2] - box[0], box[3] - box[1]
    out_transform = (
        Affine(res_x, 0.0, west + box[0] * res_x,
               0.0, -res_y, north - box[1] * res_y)
    )
    halo = _finish_halo(fill_dist_m, smooth_sigma, median_size, resolution)
    side = _window_side(budget, 4 * max(1, count), _WINDOW_WORKING_COPIES)
    logger.info(
        "finish_mosaic: %d sources -> %s in windows (%d px, halo %d)",
        len(ordered), out_path.name, side, halo,
    )
    _note_bounded(
        notes,
        f"Large mosaic {out_path.name}: merged in windows "
        f"({side} px) at full resolution; slower, identical pixels.",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_buckets: dict[int, list[tuple[int, int, int, int, int, str]]] = {}
    for idx, (frag_info, (ox, oy)) in enumerate(
        zip(plan["infos"], plan["placements"], strict=False)
    ):
        fx0, fy0 = ox, oy
        fx1, fy1 = ox + frag_info["width"], oy + frag_info["height"]
        entry = (idx, fx0, fy0, fx1, fy1, frag_info["path"])
        for rb in range(fy0 // side, (fy1 - 1) // side + 1):
            row_buckets.setdefault(rb, []).append(entry)

    skipped = 0
    total_windows = 0
    n_threads = _mosaic_threads()
    readers = _ReaderCache(max_per_thread=16)
    out_occ: set[tuple[int, int]] = set()
    box_state = [out_w, out_h, -1, -1, True]
    with _open_tiled_output(
        out_path, out_w, out_h, out_transform, plan["crs"], nodata, count,
        "float32", metadata,
    ) as dst:
        pending_write = None
        try:
            with (
                ThreadPoolExecutor(max_workers=n_threads) as worker_ex,
                ThreadPoolExecutor(max_workers=1) as writer_ex,
            ):
                def _read_frag(hit):
                    _idx, fx0, fy0, ix0, iy0, ix1, iy1, fpath = hit
                    frag = readers.read_window(
                        fpath, None, Window(ix0 - fx0, iy0 - fy0, ix1 - ix0, iy1 - iy0)
                    )
                    return ix0, iy0, ix1, iy1, frag

                for r0 in range(box[1], box[3], side):
                    for c0 in range(box[0], box[2], side):
                        c1, r1 = min(box[2], c0 + side), min(box[3], r0 + side)
                        ec0, er0 = max(0, c0 - halo), max(0, r0 - halo)
                        ec1 = min(plan["width"], c1 + halo)
                        er1 = min(plan["height"], r1 + halo)
                        total_windows += 1
                        if not any(_box_hits(b, ec0, er0, ec1, er1)
                                   for b in src_boxes):
                            # Provably void: _open_tiled_output sets sparse_ok=True and
                            # nodata, so unwritten 256x256 blocks read back as nodata
                            # identically with zero allocation, compression, or disk I/O.
                            skipped += 1
                            continue
                        seen_ids: set[int] = set()
                        hits = []
                        for rb in range(er0 // side, (er1 - 1) // side + 1):
                            for entry in row_buckets.get(rb, ()):
                                f_idx, fx0, fy0, fx1, fy1, fpath = entry
                                if f_idx in seen_ids:
                                    continue
                                seen_ids.add(f_idx)
                                ix0, iy0 = max(ec0, fx0), max(er0, fy0)
                                ix1, iy1 = min(ec1, fx1), min(er1, fy1)
                                if ix1 > ix0 and iy1 > iy0:
                                    hits.append(
                                        (f_idx, fx0, fy0, ix0, iy0, ix1, iy1, fpath)
                                    )
                        if not hits:
                            skipped += 1
                            continue
                        hits.sort(key=lambda h_item: h_item[0])
                        frags = (
                            list(worker_ex.map(_read_frag, hits))
                            if len(hits) >= 2
                            else [_read_frag(hits[0])]
                        )
                        ew, eh = ec1 - ec0, er1 - er0
                        comp = np.full((count, eh, ew), nodata, dtype=np.float32)
                        filled = np.zeros((count, eh, ew), dtype=bool)
                        for ix0, iy0, ix1, iy1, frag in frags:
                            if frag.ndim == 2:
                                frag = frag[np.newaxis, :, :]
                            w_mask = frag != nodata
                            into = (
                                slice(None),
                                slice(iy0 - er0, iy1 - er0),
                                slice(ix0 - ec0, ix1 - ec0),
                            )
                            fresh = w_mask & ~filled[into]
                            if fresh.any():
                                target = comp[into]
                                target[fresh] = frag[fresh]
                                filled[into] |= fresh
                            if filled.all():
                                break
                        if not filled.any():
                            skipped += 1
                            continue

                        wc0, wr0 = c0 - box[0], r0 - box[1]
                        ww, wh = c1 - c0, r1 - r0
                        if count == 1:
                            core_out = _finish_ops_region(
                                comp[0],
                                r0 - er0, r1 - er0,
                                c0 - ec0, c1 - ec0,
                                resolution, fill_dist_m, smooth_sigma,
                                median_size, nodata,
                                executor=worker_ex,
                            ).astype(np.float32, copy=False)
                            if not _record_window_valid(
                                core_out, wc0, wr0, out_occ, box_state, nodata
                            ):
                                skipped += 1
                                continue
                            win = Window(wc0, wr0, ww, wh)
                            if pending_write is not None:
                                pending_write.result()
                            pending_write = writer_ex.submit(
                                dst.write, core_out, 1, window=win
                            )
                        else:
                            bands = np.stack([
                                _finish_ops_region(
                                    comp[b],
                                    r0 - er0, r1 - er0,
                                    c0 - ec0, c1 - ec0,
                                    resolution, fill_dist_m, smooth_sigma,
                                    median_size, nodata,
                                    executor=worker_ex,
                                )
                                for b in range(count)
                            ]).astype(np.float32, copy=False)
                            b1_valid = _record_window_valid(
                                bands[0], wc0, wr0, out_occ, box_state, nodata
                            )
                            if not b1_valid and not (bands != nodata).any():
                                skipped += 1
                                continue
                            win = Window(wc0, wr0, ww, wh)
                            if pending_write is not None:
                                pending_write.result()
                            pending_write = writer_ex.submit(
                                dst.write, bands, window=win
                            )
                if pending_write is not None:
                    pending_write.result()
                    pending_write = None
        finally:
            try:
                if pending_write is not None:
                    pending_write.result()
            finally:
                readers.close_all()
        out_box = (
            (box_state[0], box_state[1], box_state[2], box_state[3])
            if box_state[2] >= 0
            else None
        )
        _stamp_valid_metadata(
            dst, out_w, out_h, nodata, out_box, out_occ, _VOID_BLOCK,
            all_finite=box_state[4],
        )
    if skipped:
        logger.info(
            "finish_mosaic: %d/%d void windows skipped for %s",
            skipped, total_windows, out_path.name,
        )
    return str(out_path)


def _same_grid(paths: list[str | Path]):
    """Plan check across layer files (stack inputs): plan or skipped reason."""
    return _mosaic_plan(paths)


def stack_mosaic(
    layers: list[str | Path],
    out_path: str | Path,
    *,
    op,
    halo_cells: int = 0,
    extent: str = "union",
    crs=None,
    nodata: float = NODATA,
    metadata: dict | None = None,
    dtype: str = "float32",
    memory_budget_bytes: int | None = None,
    notes: list | None = None,
    valid_boxes: list[tuple[int, int, int, int] | None] | None = None,
    occ_sets: list[set[tuple[int, int]] | None] | None = None,
    occ_block: int = _VOID_BLOCK,
    skip_void: bool = False,
    parallel_op: bool = False,
) -> str:
    """Process aligned raster layers window by window into one product.

    ``op(expanded_layers, info)`` receives each layer's halo-expanded
    window and returns the FULL expanded array; the writer trims ``halo``
    cells per side, so core cells match a whole-array run exactly whenever
    the op's support fits the halo (document the support at the call site;
    shift-variant ops such as multi-resolution composites stay direct).
    ``extent`` is ``"union"`` or ``"intersection"`` of the layers' valid
    boxes on the first layer's grid. The expanded reads clamp to the
    output extent (border behavior identical to the cropped legacy arrays)
    and to each layer's footprint (outside reads as NODATA).
    Heterogeneous grids raise ValueError (the caller keeps its legacy
    full-array path for those). One notice goes to ``notes`` (same
    resolution, slower) for the engine to forward. Callers whose ``op`` is
    void-preserving pass ``skip_void=True`` to skip empty windows/writes;
    thread-safe ops may also set ``parallel_op=True``.
    """
    import rasterio
    from rasterio.windows import Window

    ordered = [str(Path(s)) for s in layers]
    if not ordered:
        raise ValueError("No layers to stack")
    out_path = Path(out_path)
    plan = _mosaic_plan(ordered)
    if "skipped" in plan:
        raise ValueError(f"stack_mosaic needs one grid: {plan['skipped']}")
    try:
        budget = int(memory_budget_bytes or 0)
    except (TypeError, ValueError):
        budget = 0
    halo = max(0, int(halo_cells))
    res_x, res_y = plan["res_x"], plan["res_y"]

    # The plan sorts for determinism, but layers are positional for the
    # op (DTM first, DSM second): resolve each input in caller order.
    by_path = {
        info["path"]: (info, place)
        for info, place in zip(plan["infos"], plan["placements"], strict=False)
    }
    layers_placed = [by_path[p] for p in ordered]
    use_pre_boxes = (
        valid_boxes is not None and len(valid_boxes) == len(layers_placed)
    )
    use_pre_occ = occ_sets is not None and len(occ_sets) == len(layers_placed)

    boxes = []
    union_boxes: list[tuple[int, int, int, int] | None] = []
    layer_occs: list[set[tuple[int, int]] | None] = []
    obs_block = int(occ_block or _VOID_BLOCK)
    for idx, (info_l, (ox, oy)) in enumerate(layers_placed):
        raw_box = valid_boxes[idx] if use_pre_boxes else None
        raw_occ = occ_sets[idx] if use_pre_occ else None
        if not use_pre_boxes:
            if skip_void and not use_pre_occ:
                raw_box, raw_occ, layer_bs, _ = _valid_box_and_occ_streaming(
                    info_l["path"], nodata, obs_block
                )
                if idx == 0:
                    obs_block = layer_bs
            else:
                raw_box = _valid_box_streaming(info_l["path"], nodata)
        if raw_box is None:
            if extent == "intersection":
                raise ValueError("stack_mosaic: a layer has no valid data")
            union_boxes.append(None)
            layer_occs.append(raw_occ)
            continue
        ub = (
            raw_box[0] + ox,
            raw_box[1] + oy,
            raw_box[2] + ox,
            raw_box[3] + oy,
        )
        boxes.append(ub)
        union_boxes.append(ub)
        layer_occs.append(raw_occ)

    if extent == "intersection":
        if len(boxes) != len(ordered):
            raise ValueError("stack_mosaic: a layer has no valid data")
        box = (
            max(b[0] for b in boxes), max(b[1] for b in boxes),
            min(b[2] for b in boxes), min(b[3] for b in boxes),
        )
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("stack_mosaic: layers do not overlap")
    else:
        if not boxes:
            box = (0, 0, plan["width"], plan["height"])
        else:
            box = (
                min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes),
            )
    out_w, out_h = box[2] - box[0], box[3] - box[1]
    out_transform = (
        Affine(res_x, 0.0, plan["west"] + box[0] * res_x,
               0.0, -res_y, plan["north"] - box[1] * res_y)
    )
    itemsize = int(np.dtype(dtype).itemsize)
    par_threads = min(6, _mosaic_threads(solo=True)) if parallel_op else 1
    side_budget = max(budget, 1) // par_threads if par_threads > 1 else max(budget, 1)
    side = _window_side(
        max(side_budget, 1), itemsize * len(ordered), _WINDOW_WORKING_COPIES
    )

    def _layer_hits_window(
        idx: int, info_l: dict, ox: int, oy: int,
        ec0: int, er0: int, ec1: int, er1: int,
    ) -> bool:
        lb = union_boxes[idx]
        if lb is None or not _box_hits(lb, ec0, er0, ec1, er1):
            return False
        ix0, iy0 = max(ec0, ox), max(er0, oy)
        ix1 = min(ec1, ox + info_l["width"])
        iy1 = min(er1, oy + info_l["height"])
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        l_occ = layer_occs[idx]
        if l_occ is not None and obs_block > 0:
            lc0, lr0 = ix0 - ox, iy0 - oy
            lc1, lr1 = ix1 - ox, iy1 - oy
            return any(
                (bc, br) in l_occ
                for br in range(lr0 // obs_block, (lr1 - 1) // obs_block + 1)
                for bc in range(lc0 // obs_block, (lc1 - 1) // obs_block + 1)
            )
        return True

    active_windows = []
    skipped = 0
    total_windows = 0
    for r0 in range(box[1], box[3], side):
        for c0 in range(box[0], box[2], side):
            c1, r1 = min(box[2], c0 + side), min(box[3], r0 + side)
            ec0 = max(box[0], max(0, c0 - halo))
            er0 = max(box[1], max(0, r0 - halo))
            ec1 = min(box[2], min(plan["width"], c1 + halo))
            er1 = min(box[3], min(plan["height"], r1 + halo))
            total_windows += 1
            if skip_void:
                hits = (
                    _layer_hits_window(i, il, ox, oy, ec0, er0, ec1, er1)
                    for i, (il, (ox, oy)) in enumerate(layers_placed)
                )
                active = all(hits) if extent == "intersection" else any(hits)
                if not active:
                    skipped += 1
                    continue
            active_windows.append((r0, r1, c0, c1, ec0, er0, ec1, er1))

    logger.info(
        "stack_mosaic: %d layers -> %s in windows (%d px, halo %d)",
        len(ordered), out_path.name, side, halo,
    )
    _note_bounded(
        notes,
        f"Large stack {out_path.name}: processed in windows "
        f"({side} px) at full resolution; slower, identical pixels.",
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info_base = {
        "nodata": nodata, "res_x": res_x, "res_y": res_y,
        "transform": out_transform,
    }
    out_occ: set[tuple[int, int]] = set()
    box_state = [out_w, out_h, -1, -1, True]
    readers = _ReaderCache(max_per_thread=max(4, len(layers_placed) + 2))
    try:
        with _open_tiled_output(
            out_path, out_w, out_h, out_transform, plan["crs"], nodata, 1,
            dtype, metadata,
        ) as dst:
            def _compute_win(w_coords, src_handles=None):
                r0, r1, c0, c1, ec0, er0, ec1, er1 = w_coords
                wins = []
                for idx, (info_l, (ox, oy)) in enumerate(layers_placed):
                    win = np.full((er1 - er0, ec1 - ec0), nodata, dtype=np.float32)
                    ix0, iy0 = max(ec0, ox), max(er0, oy)
                    ix1 = min(ec1, ox + info_l["width"])
                    iy1 = min(er1, oy + info_l["height"])
                    if ix1 > ix0 and iy1 > iy0:
                        win_spec = Window(ix0 - ox, iy0 - oy, ix1 - ix0, iy1 - iy0)
                        if src_handles is not None:
                            data_patch = src_handles[idx].read(1, window=win_spec)
                        else:
                            data_patch = readers.read_window(
                                info_l["path"], 1, win_spec
                            )
                        win[iy0 - er0 : iy1 - er0, ix0 - ec0 : ix1 - ec0] = data_patch
                    wins.append(win)
                if skip_void:
                    try:
                        nd_finite = (
                            nodata is not None and math.isfinite(float(nodata))
                        )
                    except (TypeError, ValueError):
                        nd_finite = False
                    valid_flags = [
                        (w != nodata).any() if nd_finite else np.isfinite(w).any()
                        for w in wins
                    ]
                    has_input = (
                        all(valid_flags)
                        if extent == "intersection"
                        else any(valid_flags)
                    )
                    if not has_input:
                        return None
                done = np.asarray(op(wins, dict(info_base)), dtype=dtype)
                core = done[r0 - er0 : r1 - er0, c0 - ec0 : c1 - ec0].astype(
                    dtype, copy=False
                )
                return r0, r1, c0, c1, core

            if parallel_op and len(active_windows) >= 2:
                max_workers = min(par_threads, len(active_windows))
                pending_write = None
                try:
                    with (
                        ThreadPoolExecutor(max_workers=max_workers) as worker_ex,
                        ThreadPoolExecutor(max_workers=1) as writer_ex,
                    ):
                        fifo: deque = deque()

                        def _consume(item):
                            nonlocal skipped, pending_write
                            if item is None:
                                skipped += 1
                                return
                            r0, r1, c0, c1, core = item
                            wc0, wr0 = c0 - box[0], r0 - box[1]
                            is_valid = _record_window_valid(
                                core, wc0, wr0, out_occ, box_state, nodata
                            )
                            if skip_void and not is_valid:
                                skipped += 1
                                return
                            win = Window(wc0, wr0, c1 - c0, r1 - r0)
                            if pending_write is not None:
                                pending_write.result()
                            pending_write = writer_ex.submit(
                                dst.write, core, 1, window=win
                            )

                        for w_coords in active_windows:
                            fifo.append(worker_ex.submit(_compute_win, w_coords))
                            if len(fifo) >= max_workers:
                                _consume(fifo.popleft().result())
                        while fifo:
                            _consume(fifo.popleft().result())
                        if pending_write is not None:
                            pending_write.result()
                            pending_write = None
                finally:
                    if pending_write is not None:
                        pending_write.result()
            else:
                with ExitStack() as stack:
                    handles = [
                        stack.enter_context(rasterio.open(il["path"]))
                        for il, _ in layers_placed
                    ]
                    for w_coords in active_windows:
                        item = _compute_win(w_coords, src_handles=handles)
                        if item is None:
                            skipped += 1
                            continue
                        r0, r1, c0, c1, core = item
                        wc0, wr0 = c0 - box[0], r0 - box[1]
                        is_valid = _record_window_valid(
                            core, wc0, wr0, out_occ, box_state, nodata
                        )
                        if skip_void and not is_valid:
                            skipped += 1
                            continue
                        dst.write(
                            core, 1, window=Window(wc0, wr0, c1 - c0, r1 - r0)
                        )
            out_box = (
                (box_state[0], box_state[1], box_state[2], box_state[3])
                if box_state[2] >= 0
                else None
            )
            _stamp_valid_metadata(
                dst, out_w, out_h, nodata, out_box, out_occ, _VOID_BLOCK,
                all_finite=box_state[4],
            )
    finally:
        readers.close_all()
    if skipped:
        logger.info(
            "stack_mosaic: %d/%d void windows skipped for %s",
            skipped, total_windows, out_path.name,
        )
    return str(out_path)


def dem_mosaic(
    in_path: str | Path,
    out_path: str | Path,
    *,
    dem_fn,
    halo_cells: int = 1,
    copies: float = 6.0,
    nodata: float = NODATA,
    crs_out: str | None = None,
    metadata: dict | None = None,
    memory_budget_bytes: int | None = None,
    notes: list | None = None,
) -> tuple[str, bool]:
    """Apply a local DEM op over a mosaic, direct or windowed.

    ``dem_fn(masked_f64, cell_x, cell_y)`` runs on the load_dem_masked view
    (file tag + NaN void, float64). Halo 1 covers 3x3 stencils (Horn); the
    writer trims it, so core cells match a whole-array run exactly. Mode
    selects by data like :func:`finish_mosaic`. Returns ``(path, empty)``:
    an all-NODATA input writes a same-shape NODATA grid (legacy behavior)
    with ``empty=True`` so the caller keeps its warning. The windowed mode
    appends one notice to ``notes`` (same resolution, slower).
    ``dem_fn`` must be void-preserving (all-NODATA in, all-NODATA out —
    true of the Horn operators): windows provably holding no valid data
    skip the read and the compute with byte-identical results.
    """
    import rasterio
    from rasterio.windows import Window

    in_path, out_path = Path(in_path), Path(out_path)
    try:
        budget = int(memory_budget_bytes or 0)
    except (TypeError, ValueError):
        budget = 0
    with rasterio.open(str(in_path)) as src:
        width, height = int(src.width), int(src.height)
        transform = src.transform
        tag = src.nodata
        file_crs = src.crs
        src_crs = str(file_crs) if file_crs else None
    try:
        tag_value = None if tag is None else float(tag)
    except (TypeError, ValueError):
        tag_value = None

    def masked(window_arr: np.ndarray) -> np.ndarray:
        work = np.asarray(window_arr, dtype=np.float64)
        valid = np.isfinite(work)
        if tag_value is not None:
            valid &= work != tag_value
        return np.where(valid, work, float(nodata))

    cell_x, cell_y = abs(float(transform.a)), abs(float(transform.e))
    need = width * height * 8 * float(copies)
    free_now = _free_bytes_now() or 0
    if free_now > 0 and need > free_now * 0.45:
        budget = max(
            64 * 1024 * 1024,
            min(budget or int(free_now * 0.35), int(free_now * 0.35)),
        )
    if budget <= 0 or need <= budget:
        arr = None
        grid = None
        try:
            arr, _, _, _ = load_dem_masked(in_path, float(nodata))
            if not (arr != float(nodata)).any():
                grid = np.full((height, width), nodata, dtype=np.float32)
                write_geotiff(out_path, grid, transform,
                              crs=crs_out or src_crs, nodata=nodata, metadata=metadata)
                return str(out_path), True
            grid = np.asarray(
                dem_fn(arr, cell_x, cell_y), dtype=np.float32)
            write_geotiff(out_path, grid, transform,
                          crs=crs_out or src_crs, nodata=nodata, metadata=metadata)
            return str(out_path), False
        except MemoryError:
            del arr, grid
            free_after = _free_bytes_now() or 0
            fallback_cap = (
                int(free_after * 0.35) if free_after > 0 else 128 * 1024 * 1024
            )
            budget = max(
                64 * 1024 * 1024,
                min(budget or fallback_cap, fallback_cap),
            )
            logger.warning(
                "dem_mosaic: direct path hit MemoryError; falling back to windowed mode (%s)",
                out_path.name,
            )

    box = None
    # Coarse validity occupancy (1024 px blocks holding >= 1 valid cell),
    # read from embedded tags when present or recorded during one strip scan.
    occ: set[tuple[int, int]] = set()
    used_fast = False
    if tag_value is not None and math.isfinite(tag_value):
        cand_box, cand_occ, cand_bs, all_fin = _valid_box_and_occ_streaming(
            str(in_path), tag_value, _VOID_BLOCK
        )
        if all_fin and cand_bs == _VOID_BLOCK:
            box, occ, used_fast = cand_box, cand_occ, True
    if not used_fast:
        occ = set()
        with rasterio.open(str(in_path)) as src:
            strip = _VOID_BLOCK
            ncb = (width + _VOID_BLOCK - 1) // _VOID_BLOCK
            r0, c0 = height, width
            r1, c1 = -1, -1
            for start in range(0, height, strip):
                rows = min(strip, height - start)
                raw = src.read(1, window=Window(0, start, width, rows))
                valid = np.isfinite(raw)
                if tag_value is not None:
                    valid &= raw != tag_value
                if not valid.any():
                    continue
                for bc in range(ncb):
                    if valid[:, bc * _VOID_BLOCK:min(
                            width, (bc + 1) * _VOID_BLOCK)].any():
                        occ.add((bc, start // _VOID_BLOCK))
                hit_rows = np.flatnonzero(valid.any(axis=1)) + start
                hit_cols = np.flatnonzero(valid.any(axis=0))
                r0 = min(r0, int(hit_rows[0]))
                r1 = max(r1, int(hit_rows[-1]))
                c0 = min(c0, int(hit_cols[0]))
                c1 = max(c1, int(hit_cols[-1]))
            if r1 >= 0:
                box = (c0, r0, c1 + 1, r1 + 1)
    if box is None:
        grid = np.full((height, width), nodata, dtype=np.float32)
        write_geotiff(out_path, grid, transform,
                      crs=crs_out or src_crs, nodata=nodata, metadata=metadata)
        return str(out_path), True

    halo = max(0, int(halo_cells))
    side = _window_side(budget, 8, int(math.ceil(copies)))
    logger.info(
        "dem_mosaic: %s -> %s in windows (%d px, halo %d)",
        in_path.name, out_path.name, side, halo,
    )
    _note_bounded(
        notes,
        f"Large raster {out_path.name}: processed in windows "
        f"({side} px) at full resolution; slower, identical pixels.",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skipped = 0
    total_windows = 0
    out_occ: set[tuple[int, int]] = set()
    box_state = [width, height, -1, -1, True]
    with (
        rasterio.open(str(in_path)) as src,
        _open_tiled_output(
            out_path, width, height, transform, file_crs, nodata, 1, "float32",
            metadata,
        ) as dst,
    ):
        for r0w in range(0, height, side):
            for c0w in range(0, width, side):
                c1w, r1w = min(width, c0w + side), min(height, r0w + side)
                ec0, er0 = max(0, c0w - halo), max(0, r0w - halo)
                ec1, er1 = min(width, c1w + halo), min(height, r1w + halo)
                total_windows += 1
                window = Window(c0w, r0w, c1w - c0w, r1w - r0w)
                if not any(
                    (bc, br) in occ
                    for br in range(er0 // _VOID_BLOCK,
                                    (er1 - 1) // _VOID_BLOCK + 1)
                    for bc in range(ec0 // _VOID_BLOCK,
                                    (ec1 - 1) // _VOID_BLOCK + 1)
                ):
                    # Provably void at block granularity (_open_tiled_output
                    # sets sparse_ok=True + nodata): skip write & compression.
                    skipped += 1
                    continue
                raw = src.read(
                    1, window=Window(ec0, er0, ec1 - ec0, er1 - er0))
                done = np.asarray(
                    dem_fn(masked(raw), cell_x, cell_y), dtype=np.float32)
                core = done[r0w - er0:r1w - er0, c0w - ec0:c1w - ec0].astype(
                    np.float32, copy=False
                )
                if not _record_window_valid(
                    core, c0w, r0w, out_occ, box_state, nodata
                ):
                    skipped += 1
                    continue
                dst.write(core, 1, window=window)
        out_box = (
            (box_state[0], box_state[1], box_state[2], box_state[3])
            if box_state[2] >= 0
            else None
        )
        _stamp_valid_metadata(
            dst, width, height, nodata, out_box, out_occ, _VOID_BLOCK,
            all_finite=box_state[4],
        )
    if skipped:
        logger.info(
            "dem_mosaic: %d/%d void windows skipped for %s",
            skipped, total_windows, out_path.name,
        )
    return str(out_path), False


#: CHM working copies (float32-equivalents) by phase, documented upper
#: estimates: reads(2, freed after align) + aligned(2) + mask/out(2) peek
#: at 6; the NODATA-aware smooth holds ~9 more (float64 data/weights);
#: the optional resample holds ~3; the pit-free composite on the union
#: holds ~14 (float64 grids + maxima). Phases never overlap past these.
