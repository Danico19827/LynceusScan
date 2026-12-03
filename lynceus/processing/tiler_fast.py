# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""High-throughput vectorized primitives for ``LiDARTiler``.

Keeps the core routing, QA/range census, coalesced LAZ/LAS writing, and
partitioned raw-spill helpers modular, Qt-free, and strictly byte-deterministic.
"""

from __future__ import annotations

import logging
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import psutil

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tuned throughput constants.
# ---------------------------------------------------------------------------
ROUTE_SLICE_POINTS = 125_000      # Fits L3 cache cleanly during dense slice work.
SCATTER_SLICE_POINTS = 250_000    # Slice granularity for Pass A / sparse Pass B.
DENSE_GRID_THRESHOLD = 1024       # Switch from per-slice gather to chunk scatter.

LAZ_WRITE_COALESCE_POINTS = 2_000_000  # Amortize ParLasZipCompressor startup.
LAS_DIRECT_CHUNK_POINTS = 65_536       # Large LAS chunks write zero-copy.
LAS_COALESCE_POINTS = 262_144          # Coalesce tiny LAS fragments per tile.

SPILL_MIN_WRITER_CAP = 64
SPILL_PARTITIONS_DEFAULT = 64
SPILL_PARTITIONS_MAX = 128

_BITFIELD_DIMS = frozenset({
    "return_number",
    "number_of_returns",
    "scan_direction_flag",
    "edge_of_flight_line",
    "classification",
    "synthetic",
    "key_point",
    "withheld",
    "overlap",
    "scanner_channel",
})
_PACKED_OR_XYZ_LOWER = frozenset({
    "x",
    "y",
    "z",
    "bit_fields",
    "raw_classification",
    "classification_flags",
    "classification",
})
_DENSITY_HIST_BINCOUNT_CAP = 262_144


def route_worker_count() -> int:
    """Physical core count clamped to [1, 8] for cache-friendly routing."""
    try:
        phys = psutil.cpu_count(logical=False)
    except (psutil.Error, OSError, AttributeError):
        phys = None
    cores = phys or ((os.cpu_count() or 4) // 2) or 1
    return max(1, min(int(cores), 8))


def io_thread_count(output_format: str, backend: laspy.LazBackend) -> int:
    """Bounded writer threads: avoid parallel Rayon oversubscription on LAZ."""
    if output_format == "laz" and backend == laspy.LazBackend.LazrsParallel:
        return 2
    if output_format == "las":
        return min(8, max(4, (os.cpu_count() or 4) - 2))
    return min(6, max(4, (os.cpu_count() or 4) // 2))


# ---------------------------------------------------------------------------
# Fast bit-packed QA census and dimension-range extraction.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkStatsPlan:
    pdrf: int
    has_bf: bool
    has_rc: bool
    has_cf: bool
    has_cls: bool
    collect_dim_ranges: bool
    scalar_cols: tuple[tuple[str, str], ...]
    fallback_dims: tuple[str, ...]


def build_stats_plan(
    point_format: Any,
    raw_dtype: np.dtype,
    *,
    collect_dim_ranges: bool,
) -> ChunkStatsPlan:
    """Inspect point format and raw dtype once per pass for packed scanning."""
    names = tuple(raw_dtype.names or ())
    names_set = set(names)
    fields = raw_dtype.fields or {}
    lower_to_raw = {n.lower(): n for n in names}

    pdrf = int(point_format.id)
    has_bf = "bit_fields" in names_set
    has_rc = "raw_classification" in names_set
    has_cf = "classification_flags" in names_set
    has_cls = "classification" in names_set

    scalar_cols: list[tuple[str, str]] = []
    fallback_dims: list[str] = []

    if collect_dim_ranges:
        for dim in point_format.dimensions:
            dname = dim.name
            dlow = dname.lower()
            if dname in ("X", "Y", "Z"):
                continue
            if dlow in _BITFIELD_DIMS:
                if (
                    (pdrf < 6 and has_bf and has_rc)
                    or (pdrf >= 6 and has_bf and has_cf and has_cls)
                ):
                    continue
                fallback_dims.append(dname)
                continue

            raw_field = dname if dname in names_set else lower_to_raw.get(dlow)
            if raw_field is not None and raw_field.lower() not in _PACKED_OR_XYZ_LOWER:
                fdtype = fields[raw_field][0]
                has_scale = getattr(dim, "scales", None) is not None
                has_offset = getattr(dim, "offsets", None) is not None
                if (
                    not fdtype.shape
                    and fdtype.kind in "iuf"
                    and not has_scale
                    and not has_offset
                ):
                    scalar_cols.append((dname, raw_field))
                elif not fdtype.shape and dlow != "extrabytes":
                    fallback_dims.append(dname)
            elif dlow != "extrabytes":
                fallback_dims.append(dname)

    return ChunkStatsPlan(
        pdrf=pdrf,
        has_bf=has_bf,
        has_rc=has_rc,
        has_cf=has_cf,
        has_cls=has_cls,
        collect_dim_ranges=collect_dim_ranges,
        scalar_cols=tuple(scalar_cols),
        fallback_dims=tuple(fallback_dims),
    )


def scan_slice_stats(
    r_sub: np.ndarray, plan: ChunkStatsPlan
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, tuple[float, float]] | None,
]:
    """Compute byte-histograms and scalar min/max over an L3-hot slice."""
    bf_bc = np.bincount(r_sub["bit_fields"], minlength=256) if plan.has_bf else None
    rc_bc = np.bincount(r_sub["raw_classification"], minlength=256) if plan.has_rc else None
    cf_bc = (
        np.bincount(r_sub["classification_flags"], minlength=256)
        if plan.has_cf
        else None
    )
    cls_bc = (
        np.bincount(r_sub["classification"], minlength=256)
        if plan.has_cls
        else None
    )
    scalar_mm: dict[str, tuple[float, float]] | None = None
    if plan.collect_dim_ranges and plan.scalar_cols and r_sub.size:
        scalar_mm = {}
        for dim_name, field_name in plan.scalar_cols:
            col = r_sub[field_name]
            scalar_mm[dim_name] = (float(col.min()), float(col.max()))
    return bf_bc, rc_bc, cf_bc, cls_bc, scalar_mm


def _update_range(dim_ranges: dict[str, list[float]], name: str, lo: float, hi: float) -> None:
    rng = dim_ranges.get(name)
    if rng is None:
        return
    if lo < rng[0]:
        rng[0] = lo
    if hi > rng[1]:
        rng[1] = hi


class ChunkStatsAccumulator:
    """Fold slice histograms into run-level QA counts and dimension ranges."""

    def __init__(self, pdrf: int) -> None:
        self.pdrf = int(pdrf)
        self.has_samples = False
        self.bf_hist = np.zeros(256, dtype=np.int64)
        self.rc_hist = np.zeros(256, dtype=np.int64)
        self.cf_hist = np.zeros(256, dtype=np.int64)
        self.cls_hist = np.zeros(256, dtype=np.int64)
        self.scalar_ranges: dict[str, list[float]] = {}

    def merge(
        self,
        stats_tuple: tuple[
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
            dict[str, tuple[float, float]] | None,
        ],
    ) -> None:
        bf_bc, rc_bc, cf_bc, cls_bc, scalar_mm = stats_tuple
        self.has_samples = True
        if bf_bc is not None:
            self.bf_hist += bf_bc
        if rc_bc is not None:
            self.rc_hist += rc_bc
        if cf_bc is not None:
            self.cf_hist += cf_bc
        if cls_bc is not None:
            self.cls_hist += cls_bc
        if scalar_mm:
            for dim_name, (lo, hi) in scalar_mm.items():
                rng = self.scalar_ranges.get(dim_name)
                if rng is None:
                    self.scalar_ranges[dim_name] = [lo, hi]
                else:
                    if lo < rng[0]:
                        rng[0] = lo
                    if hi > rng[1]:
                        rng[1] = hi

    def finalize(
        self,
        flag_dims: tuple[str, ...],
        density_dims: tuple[str, ...],
        dim_ranges: dict[str, list[float]],
        *,
        update_dim_ranges: bool = True,
    ) -> tuple[dict[str, int], int, dict[str, int], dict[str, int]]:
        """Derive QA counts matching laspy byte decoding and update ``dim_ranges``."""
        flag_counts: dict[str, int] = {}
        density_first = 0
        density_class: dict[str, int] = {}
        density_returns: dict[str, int] = {}

        if not self.has_samples:
            return flag_counts, density_first, density_class, density_returns

        if update_dim_ranges:
            for dim_name, (lo, hi) in self.scalar_ranges.items():
                _update_range(dim_ranges, dim_name, lo, hi)

        bf_nz = np.flatnonzero(self.bf_hist).tolist()
        rc_nz = np.flatnonzero(self.rc_hist).tolist()
        cf_nz = np.flatnonzero(self.cf_hist).tolist()
        cls_nz = np.flatnonzero(self.cls_hist).tolist()

        if self.pdrf < 6:
            return_hist: dict[int, int] = {}
            nor_vals: list[int] = []
            sdf_vals: list[int] = []
            eofl_vals: list[int] = []
            for v in bf_nz:
                cnt = int(self.bf_hist[v])
                rn = v & 0x07
                return_hist[rn] = return_hist.get(rn, 0) + cnt
                nor_vals.append((v >> 3) & 0x07)
                sdf_vals.append((v >> 6) & 0x01)
                eofl_vals.append((v >> 7) & 0x01)

            cls_map: dict[int, int] = {}
            synth_tot = 0
            key_tot = 0
            wh_tot = 0
            synth_vals: list[int] = []
            key_vals: list[int] = []
            wh_vals: list[int] = []
            for v in rc_nz:
                cnt = int(self.rc_hist[v])
                cval = v & 0x1F
                cls_map[cval] = cls_map.get(cval, 0) + cnt
                sv = (v >> 5) & 0x01
                kv = (v >> 6) & 0x01
                wv = (v >> 7) & 0x01
                synth_tot += cnt * sv
                key_tot += cnt * kv
                wh_tot += cnt * wv
                synth_vals.append(sv)
                key_vals.append(kv)
                wh_vals.append(wv)

            flag_totals = {
                "withheld": wh_tot,
                "synthetic": synth_tot,
                "key_point": key_tot,
            }
            if update_dim_ranges:
                if return_hist:
                    _update_range(
                        dim_ranges,
                        "return_number",
                        float(min(return_hist)),
                        float(max(return_hist)),
                    )
                if nor_vals:
                    _update_range(
                        dim_ranges,
                        "number_of_returns",
                        float(min(nor_vals)),
                        float(max(nor_vals)),
                    )
                if sdf_vals:
                    _update_range(
                        dim_ranges,
                        "scan_direction_flag",
                        float(min(sdf_vals)),
                        float(max(sdf_vals)),
                    )
                if eofl_vals:
                    _update_range(
                        dim_ranges,
                        "edge_of_flight_line",
                        float(min(eofl_vals)),
                        float(max(eofl_vals)),
                    )
                if cls_map:
                    _update_range(
                        dim_ranges,
                        "classification",
                        float(min(cls_map)),
                        float(max(cls_map)),
                    )
                if synth_vals:
                    _update_range(
                        dim_ranges,
                        "synthetic",
                        float(min(synth_vals)),
                        float(max(synth_vals)),
                    )
                if key_vals:
                    _update_range(
                        dim_ranges,
                        "key_point",
                        float(min(key_vals)),
                        float(max(key_vals)),
                    )
                if wh_vals:
                    _update_range(
                        dim_ranges,
                        "withheld",
                        float(min(wh_vals)),
                        float(max(wh_vals)),
                    )
        else:
            return_hist = {}
            nor_vals = []
            for v in bf_nz:
                cnt = int(self.bf_hist[v])
                rn = v & 0x0F
                return_hist[rn] = return_hist.get(rn, 0) + cnt
                nor_vals.append((v >> 4) & 0x0F)

            synth_tot = 0
            key_tot = 0
            wh_tot = 0
            ov_tot = 0
            synth_vals = []
            key_vals = []
            wh_vals = []
            ov_vals = []
            sc_vals: list[int] = []
            sdf_vals = []
            eofl_vals = []
            for v in cf_nz:
                cnt = int(self.cf_hist[v])
                sv = v & 0x01
                kv = (v >> 1) & 0x01
                wv = (v >> 2) & 0x01
                ov = (v >> 3) & 0x01
                synth_tot += cnt * sv
                key_tot += cnt * kv
                wh_tot += cnt * wv
                ov_tot += cnt * ov
                synth_vals.append(sv)
                key_vals.append(kv)
                wh_vals.append(wv)
                ov_vals.append(ov)
                sc_vals.append((v >> 4) & 0x03)
                sdf_vals.append((v >> 6) & 0x01)
                eofl_vals.append((v >> 7) & 0x01)

            cls_map = {v: int(self.cls_hist[v]) for v in cls_nz}
            flag_totals = {
                "withheld": wh_tot,
                "overlap": ov_tot,
                "synthetic": synth_tot,
                "key_point": key_tot,
            }
            if update_dim_ranges:
                if return_hist:
                    _update_range(
                        dim_ranges,
                        "return_number",
                        float(min(return_hist)),
                        float(max(return_hist)),
                    )
                if nor_vals:
                    _update_range(
                        dim_ranges,
                        "number_of_returns",
                        float(min(nor_vals)),
                        float(max(nor_vals)),
                    )
                if synth_vals:
                    _update_range(
                        dim_ranges,
                        "synthetic",
                        float(min(synth_vals)),
                        float(max(synth_vals)),
                    )
                if key_vals:
                    _update_range(
                        dim_ranges,
                        "key_point",
                        float(min(key_vals)),
                        float(max(key_vals)),
                    )
                if wh_vals:
                    _update_range(
                        dim_ranges,
                        "withheld",
                        float(min(wh_vals)),
                        float(max(wh_vals)),
                    )
                if ov_vals:
                    _update_range(
                        dim_ranges,
                        "overlap",
                        float(min(ov_vals)),
                        float(max(ov_vals)),
                    )
                if sc_vals:
                    _update_range(
                        dim_ranges,
                        "scanner_channel",
                        float(min(sc_vals)),
                        float(max(sc_vals)),
                    )
                if sdf_vals:
                    _update_range(
                        dim_ranges,
                        "scan_direction_flag",
                        float(min(sdf_vals)),
                        float(max(sdf_vals)),
                    )
                if eofl_vals:
                    _update_range(
                        dim_ranges,
                        "edge_of_flight_line",
                        float(min(eofl_vals)),
                        float(max(eofl_vals)),
                    )
                if cls_map:
                    _update_range(
                        dim_ranges,
                        "classification",
                        float(min(cls_map)),
                        float(max(cls_map)),
                    )

        for dname in flag_dims:
            flag_counts[dname] = int(flag_totals.get(dname, 0))

        if "classification" in density_dims:
            for ck, cv in cls_map.items():
                if cv > 0:
                    density_class[str(ck)] = int(cv)

        if "return_number" in density_dims:
            density_first = int(return_hist.get(1, 0))
            clamped: dict[int, int] = {}
            for rk, rv in return_hist.items():
                crk = 15 if rk > 15 else rk
                clamped[crk] = clamped.get(crk, 0) + int(rv)
            for rk, rv in clamped.items():
                if rv > 0:
                    density_returns[str(rk)] = int(rv)

        return flag_counts, density_first, density_class, density_returns


# ---------------------------------------------------------------------------
# Spatial grid indexing and L3-striped parallel chunk routing / counting.
# ---------------------------------------------------------------------------


def _slice_tile_coords(
    Xi: np.ndarray,
    Yi: np.ndarray,
    *,
    sx: float,
    sy: float,
    ox: float,
    oy: float,
    x_min: float,
    y_min: float,
    tile_size: float,
    buffer_m: float,
    cols: int,
    rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact int32 tile bounds matching ``(Xi * s + o) - min +- buffer_m``."""
    x_s = Xi * sx + ox
    y_s = Yi * sy + oy
    cl = np.floor((x_s - x_min - buffer_m) / tile_size).astype(np.int32)
    np.clip(cl, 0, cols - 1, out=cl)
    rl = np.floor((y_s - y_min - buffer_m) / tile_size).astype(np.int32)
    np.clip(rl, 0, rows - 1, out=rl)
    if buffer_m > 0.0:
        ch = np.floor((x_s - x_min + buffer_m) / tile_size).astype(np.int32)
        np.clip(ch, 0, cols - 1, out=ch)
        rh = np.floor((y_s - y_min + buffer_m) / tile_size).astype(np.int32)
        np.clip(rh, 0, rows - 1, out=rh)
    else:
        ch = cl
        rh = rl
    return cl, ch, rl, rh


def _slice_int_stats(arr: np.ndarray) -> tuple[int, int, int, int, int, int]:
    gx, gy, gz = arr["X"], arr["Y"], arr["Z"]
    return (
        int(gx.min()),
        int(gy.min()),
        int(gz.min()),
        int(gx.max()),
        int(gy.max()),
        int(gz.max()),
    )


def route_chunk_dense_slices(
    raw_array: np.ndarray,
    grid: dict,
    buffer_m: float,
    scales: tuple[float, float, float],
    offsets: tuple[float, float, float],
    stats_plan: ChunkStatsPlan | None,
    pool: ThreadPoolExecutor | None,
) -> list[tuple[tuple | None, list[tuple[int, np.ndarray, int, int, int, int, int, int]]]]:
    """Mode A: route dense grids (<= 1024 tiles) in L3-hot slices."""
    cols = grid["cols"]
    rows = grid["rows"]
    tile_size = grid["tile_size"]
    x_min, y_min = grid["x_min"], grid["y_min"]
    sx, sy = scales[0], scales[1]
    ox, oy = offsets[0], offsets[1]
    has_buffer = buffer_m > 0.0
    n = len(raw_array)
    if n == 0:
        return []

    def _route_one(r_sub: np.ndarray):
        stats_tuple = scan_slice_stats(r_sub, stats_plan) if stats_plan is not None else None
        Xi = r_sub["X"]
        Yi = r_sub["Y"]
        cl, ch, rl, rh = _slice_tile_coords(
            Xi,
            Yi,
            sx=sx,
            sy=sy,
            ox=ox,
            oy=oy,
            x_min=x_min,
            y_min=y_min,
            tile_size=tile_size,
            buffer_m=buffer_m,
            cols=cols,
            rows=rows,
        )
        cl_min, ch_max = int(cl.min()), int(ch.max())
        rl_min, rh_max = int(rl.min()), int(rh.max())
        if cl_min == ch_max and rl_min == rh_max:
            tid = rl_min * cols + cl_min
            x0, y0, z0, x1, y1, z1 = _slice_int_stats(r_sub)
            return stats_tuple, [(tid, r_sub.copy(), x0, y0, z0, x1, y1, z1)]

        base_tid = rl * cols + cl
        tids_l = [base_tid]
        pids_l = [np.arange(len(Xi), dtype=np.int32)]
        if has_buffer:
            mc = cl < ch
            mr = rl < rh
            mcr = mc & mr
            if mc.any():
                p = np.flatnonzero(mc).astype(np.int32)
                tids_l.append(base_tid[p] + 1)
                pids_l.append(p)
            if mr.any():
                p = np.flatnonzero(mr).astype(np.int32)
                tids_l.append(base_tid[p] + cols)
                pids_l.append(p)
            if mcr.any():
                p = np.flatnonzero(mcr).astype(np.int32)
                tids_l.append(base_tid[p] + cols + 1)
                pids_l.append(p)

        all_tids = tids_l[0] if len(tids_l) == 1 else np.concatenate(tids_l)
        all_pids = pids_l[0] if len(pids_l) == 1 else np.concatenate(pids_l)
        order = np.argsort(all_tids.astype(np.uint16), kind="stable")
        sorted_tids = all_tids[order]
        sorted_pids = all_pids[order]
        split_at = np.flatnonzero(sorted_tids[1:] != sorted_tids[:-1]) + 1
        groups = np.split(sorted_pids, split_at)
        u_tids = sorted_tids[np.concatenate(([0], split_at))]

        items = []
        for tid, g in zip(u_tids.tolist(), groups, strict=True):
            ga = r_sub[g]
            x0, y0, z0, x1, y1, z1 = _slice_int_stats(ga)
            items.append((tid, ga, x0, y0, z0, x1, y1, z1))
        return stats_tuple, items

    slices = [
        raw_array[i : min(i + ROUTE_SLICE_POINTS, n)]
        for i in range(0, n, ROUTE_SLICE_POINTS)
    ]
    if pool is None or len(slices) <= 2:
        return [_route_one(s) for s in slices]
    return list(pool.map(_route_one, slices))


def route_chunk_scatter_parallel(
    raw_array: np.ndarray,
    grid: dict,
    buffer_m: float,
    scales: tuple[float, float, float],
    offsets: tuple[float, float, float],
    stats_plan: ChunkStatsPlan | None,
    pool: ThreadPoolExecutor | None,
    *,
    subdivided: bool = False,
    levels_arr: np.ndarray | None = None,
    return_groups: bool = False,
    copy_views: bool = True,
) -> tuple[list, np.ndarray, list[np.ndarray], list[tuple[int, int, int, int, int, int]] | None]:
    """Mode B: parallel slice stats/coords + single chunk radix sort & gather."""
    cols = grid["cols"]
    rows = grid["rows"]
    tile_size = grid["tile_size"]
    x_min, y_min = grid["x_min"], grid["y_min"]
    sx, sy = scales[0], scales[1]
    ox, oy = offsets[0], offsets[1]
    has_buffer = buffer_m > 0.0
    n = len(raw_array)
    if n == 0:
        return [], np.empty(0, dtype=np.int32), [], ([] if not return_groups else None)

    c_lo = np.empty(n, dtype=np.int32)
    r_lo = np.empty(n, dtype=np.int32)
    c_hi = np.empty(n, dtype=np.int32) if has_buffer else c_lo
    r_hi = np.empty(n, dtype=np.int32) if has_buffer else r_lo

    def _coord_slice(span: tuple[int, int]):
        s0, s1 = span
        r_sub = raw_array[s0:s1]
        stats_tuple = scan_slice_stats(r_sub, stats_plan) if stats_plan is not None else None
        cl, ch, rl, rh = _slice_tile_coords(
            r_sub["X"],
            r_sub["Y"],
            sx=sx,
            sy=sy,
            ox=ox,
            oy=oy,
            x_min=x_min,
            y_min=y_min,
            tile_size=tile_size,
            buffer_m=buffer_m,
            cols=cols,
            rows=rows,
        )
        c_lo[s0:s1] = cl
        r_lo[s0:s1] = rl
        if has_buffer:
            c_hi[s0:s1] = ch
            r_hi[s0:s1] = rh
        return stats_tuple

    spans = [(i, min(i + SCATTER_SLICE_POINTS, n)) for i in range(0, n, SCATTER_SLICE_POINTS)]
    if pool is None or len(spans) <= 2:
        slice_stats = [_coord_slice(sp) for sp in spans]
    else:
        slice_stats = list(pool.map(_coord_slice, spans))

    if subdivided and levels_arr is not None:
        all_tids_list: list[np.ndarray] = []
        all_pids_list: list[np.ndarray] = []
        all_pids_base = np.arange(n, dtype=np.int32)
        for dc in range(2):
            for dr in range(2):
                if dc == 0 and dr == 0:
                    pids = all_pids_base
                    c_idx = c_lo
                    r_idx = r_lo
                elif not has_buffer:
                    continue
                else:
                    if dc == 1 and dr == 0:
                        mask = c_lo + 1 <= c_hi
                    elif dc == 0 and dr == 1:
                        mask = r_lo + 1 <= r_hi
                    else:
                        mask = (c_lo + 1 <= c_hi) & (r_lo + 1 <= r_hi)
                    if not mask.any():
                        continue
                    pids = np.flatnonzero(mask).astype(np.int32)
                    c_idx = c_lo[pids] + dc
                    r_idx = r_lo[pids] + dr
                base = r_idx * cols + c_idx
                lvl = levels_arr[base]
                if (lvl > 0).any():
                    step = np.left_shift(
                        np.ones_like(lvl, dtype=np.int64), lvl.astype(np.int64)
                    )
                    sub_x = raw_array["X"] if (dc == 0 and dr == 0) else raw_array["X"][pids]
                    sub_y = raw_array["Y"] if (dc == 0 and dr == 0) else raw_array["Y"][pids]
                    local_x = (sub_x * sx + ox) - (x_min + c_idx * tile_size)
                    local_y = (sub_y * sy + oy) - (y_min + r_idx * tile_size)
                    cell = tile_size / step
                    sc = np.floor((local_x + buffer_m) / cell).astype(np.int64)
                    sr = np.floor((local_y + buffer_m) / cell).astype(np.int64)
                    np.clip(sc, 0, step - 1, out=sc)
                    np.clip(sr, 0, step - 1, out=sr)
                    sub_idx = sr * step + sc
                    tids = base.astype(np.int64) * 256 + sub_idx
                else:
                    tids = base.astype(np.int64) * 256
                all_tids_list.append(tids)
                all_pids_list.append(pids)
        all_tids = (
            all_tids_list[0]
            if len(all_tids_list) == 1
            else np.concatenate(all_tids_list)
        ).astype(np.int64)
        all_pids = (
            all_pids_list[0]
            if len(all_pids_list) == 1
            else np.concatenate(all_pids_list)
        )
    else:
        base_tid = r_lo * cols + c_lo
        tids_l = [base_tid]
        pids_l = [np.arange(n, dtype=np.int32)]
        if has_buffer:
            mc = c_lo < c_hi
            mr = r_lo < r_hi
            mcr = mc & mr
            if mc.any():
                p = np.flatnonzero(mc).astype(np.int32)
                tids_l.append(base_tid[p] + 1)
                pids_l.append(p)
            if mr.any():
                p = np.flatnonzero(mr).astype(np.int32)
                tids_l.append(base_tid[p] + cols)
                pids_l.append(p)
            if mcr.any():
                p = np.flatnonzero(mcr).astype(np.int32)
                tids_l.append(base_tid[p] + cols + 1)
                pids_l.append(p)
        all_tids = (tids_l[0] if len(tids_l) == 1 else np.concatenate(tids_l)).astype(
            np.int32
        )
        all_pids = pids_l[0] if len(pids_l) == 1 else np.concatenate(pids_l)

    if not subdivided and cols * rows <= 65535:
        order = np.argsort(all_tids.astype(np.uint16), kind="stable")
    else:
        order = np.argsort(all_tids, kind="stable")

    sorted_tids = all_tids[order]
    sorted_pids = all_pids[order]
    split_at = np.flatnonzero(sorted_tids[1:] != sorted_tids[:-1]) + 1
    u_tids = sorted_tids[np.concatenate(([0], split_at))]

    if return_groups:
        return slice_stats, u_tids, np.split(sorted_pids, split_at), None

    gathered = raw_array[sorted_pids]
    starts = np.concatenate(([0], split_at))
    gx_min = np.minimum.reduceat(gathered["X"], starts)
    gy_min = np.minimum.reduceat(gathered["Y"], starts)
    gz_min = np.minimum.reduceat(gathered["Z"], starts)
    gx_max = np.maximum.reduceat(gathered["X"], starts)
    gy_max = np.maximum.reduceat(gathered["Y"], starts)
    gz_max = np.maximum.reduceat(gathered["Z"], starts)
    stats_out = list(
        zip(
            gx_min.tolist(),
            gy_min.tolist(),
            gz_min.tolist(),
            gx_max.tolist(),
            gy_max.tolist(),
            gz_max.tolist(),
            strict=True,
        )
    )
    views = np.split(gathered, split_at)
    if copy_views and len(views) > 1:
        chunks_out = [v.copy() for v in views]
    else:
        chunks_out = views
    return slice_stats, u_tids, chunks_out, stats_out


def count_chunk_density_parallel(
    raw_array: np.ndarray,
    grid: dict,
    buffer_m: float,
    scales: tuple[float, float, float],
    offsets: tuple[float, float, float],
    K: int,
    merge_on: bool,
    stats_plan: ChunkStatsPlan | None,
    pool: ThreadPoolExecutor | None,
    hist: np.ndarray,
    merge_base_counts: dict[int, int],
) -> tuple[list, tuple[int, int, int, int, int, int] | None]:
    """Parallel L3-striped Pass A density + optional sparse-merge base counting."""
    cols = grid["cols"]
    rows = grid["rows"]
    tile_size = grid["tile_size"]
    x_min, y_min = grid["x_min"], grid["y_min"]
    sx, sy = scales[0], scales[1]
    ox, oy = offsets[0], offsets[1]
    fine = 1 << K
    cell = tile_size / fine if K else tile_size
    has_buffer = buffer_m > 0.0
    n = len(raw_array)
    if n == 0:
        return [], None

    def _density_slice(r_sub: np.ndarray):
        stats_tuple = scan_slice_stats(r_sub, stats_plan) if stats_plan is not None else None
        xyz_mm = _slice_int_stats(r_sub)
        Xi = r_sub["X"]
        Yi = r_sub["Y"]
        x_s = Xi * sx + ox
        y_s = Yi * sy + oy
        cl = np.floor((x_s - x_min - buffer_m) / tile_size).astype(np.int32)
        np.clip(cl, 0, cols - 1, out=cl)
        rl = np.floor((y_s - y_min - buffer_m) / tile_size).astype(np.int32)
        np.clip(rl, 0, rows - 1, out=rl)
        if has_buffer:
            ch = np.floor((x_s - x_min + buffer_m) / tile_size).astype(np.int32)
            np.clip(ch, 0, cols - 1, out=ch)
            rh = np.floor((y_s - y_min + buffer_m) / tile_size).astype(np.int32)
            np.clip(rh, 0, rows - 1, out=rh)
        else:
            ch = cl
            rh = rl

        flat_parts: list[np.ndarray] = []
        base_parts: list[np.ndarray] = []
        for dc in range(2):
            for dr in range(2):
                if dc == 0 and dr == 0:
                    mask = None
                    c_cur = cl
                    r_cur = rl
                    sub_xs = x_s
                    sub_ys = y_s
                elif not has_buffer:
                    continue
                else:
                    mask = (cl + dc <= ch) & (rl + dr <= rh)
                    if not mask.any():
                        continue
                    c_cur = cl[mask] + dc
                    r_cur = rl[mask] + dr
                    sub_xs = x_s[mask]
                    sub_ys = y_s[mask]
                base = r_cur * cols + c_cur
                if K:
                    local_x = sub_xs - (x_min + c_cur * tile_size)
                    local_y = sub_ys - (y_min + r_cur * tile_size)
                    sc = np.floor((local_x + buffer_m) / cell).astype(np.int64)
                    sr = np.floor((local_y + buffer_m) / cell).astype(np.int64)
                    np.clip(sc, 0, fine - 1, out=sc)
                    np.clip(sr, 0, fine - 1, out=sr)
                    flat = (base.astype(np.int64) * fine + sr) * fine + sc
                else:
                    flat = base.astype(np.int64)
                flat_parts.append(flat)
                if merge_on:
                    base_parts.append(base)

        flat_all = flat_parts[0] if len(flat_parts) == 1 else np.concatenate(flat_parts)
        fvals, fcnts = np.unique(flat_all, return_counts=True)
        b_pairs = None
        if merge_on and base_parts:
            base_all = base_parts[0] if len(base_parts) == 1 else np.concatenate(base_parts)
            b_pairs = np.unique(base_all, return_counts=True)
        return stats_tuple, xyz_mm, fvals, fcnts, b_pairs

    slices = [
        raw_array[i : min(i + SCATTER_SLICE_POINTS, n)]
        for i in range(0, n, SCATTER_SLICE_POINTS)
    ]
    results = (
        [_density_slice(s) for s in slices]
        if (pool is None or len(slices) <= 2)
        else list(pool.map(_density_slice, slices))
    )

    slice_stats = []
    xmin_i = ymin_i = zmin_i = 1 << 62
    xmax_i = ymax_i = zmax_i = -(1 << 62)
    for st, xyz_mm, fvals, fcnts, b_pairs in results:
        slice_stats.append(st)
        x0, y0, z0, x1, y1, z1 = xyz_mm
        if x0 < xmin_i:
            xmin_i = x0
        if y0 < ymin_i:
            ymin_i = y0
        if z0 < zmin_i:
            zmin_i = z0
        if x1 > xmax_i:
            xmax_i = x1
        if y1 > ymax_i:
            ymax_i = y1
        if z1 > zmax_i:
            zmax_i = z1
        hist[fvals] += fcnts
        if b_pairs is not None:
            for bv, bc in zip(*b_pairs, strict=True):
                key = int(bv)
                merge_base_counts[key] = merge_base_counts.get(key, 0) + int(bc)

    return slice_stats, (xmin_i, ymin_i, zmin_i, xmax_i, ymax_i, zmax_i)


def count_chunk_bases_parallel(
    raw_array: np.ndarray,
    grid: dict,
    buffer_m: float,
    scales: tuple[float, float, float],
    offsets: tuple[float, float, float],
    pool: ThreadPoolExecutor | None,
    counts: dict[int, int],
) -> None:
    """Parallel L3-striped base tile counting for sparse-merge planning."""
    cols = grid["cols"]
    rows = grid["rows"]
    tile_size = grid["tile_size"]
    x_min, y_min = grid["x_min"], grid["y_min"]
    sx, sy = scales[0], scales[1]
    ox, oy = offsets[0], offsets[1]
    has_buffer = buffer_m > 0.0
    n = len(raw_array)
    if n == 0:
        return

    use_bincount = (cols * rows) <= _DENSITY_HIST_BINCOUNT_CAP

    def _count_slice(r_sub: np.ndarray):
        cl, ch, rl, rh = _slice_tile_coords(
            r_sub["X"],
            r_sub["Y"],
            sx=sx,
            sy=sy,
            ox=ox,
            oy=oy,
            x_min=x_min,
            y_min=y_min,
            tile_size=tile_size,
            buffer_m=buffer_m,
            cols=cols,
            rows=rows,
        )
        bt = rl * cols + cl
        parts = [bt]
        if has_buffer:
            mc = cl < ch
            mr = rl < rh
            mcr = mc & mr
            if mc.any():
                parts.append(bt[mc] + 1)
            if mr.any():
                parts.append(bt[mr] + cols)
            if mcr.any():
                parts.append(bt[mcr] + cols + 1)
        all_b = parts[0] if len(parts) == 1 else np.concatenate(parts)
        if all_b.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        if use_bincount:
            bc = np.bincount(all_b)
            nz = np.flatnonzero(bc)
            return nz, bc[nz]
        b_min = int(all_b.min())
        b_max = int(all_b.max())
        if (b_max - b_min) <= 2_000_000:
            bc = np.bincount(all_b - b_min)
            nz = np.flatnonzero(bc)
            return nz + b_min, bc[nz]
        return np.unique(all_b, return_counts=True)

    slices = [
        raw_array[i : min(i + SCATTER_SLICE_POINTS, n)]
        for i in range(0, n, SCATTER_SLICE_POINTS)
    ]
    results = (
        [_count_slice(s) for s in slices]
        if (pool is None or len(slices) <= 2)
        else list(pool.map(_count_slice, slices))
    )
    for bvals, bcnts in results:
        for bv, bc in zip(bvals.tolist(), bcnts.tolist(), strict=True):
            counts[bv] = counts.get(bv, 0) + bc


# ---------------------------------------------------------------------------
# Coalesced direct point writing (bypasses LasHeader.grow() np.unique() bottleneck).
# ---------------------------------------------------------------------------


def coalesce_chunks(
    data_chunks: list[np.ndarray], output_format: str
) -> list[np.ndarray]:
    """Merge small buffered fragments into optimal write batches."""
    batches: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    bpts = 0
    if output_format == "laz":
        for d in data_chunks:
            if d.size == 0:
                continue
            cur.append(d)
            bpts += len(d)
            if bpts >= LAZ_WRITE_COALESCE_POINTS:
                batches.append(cur[0] if len(cur) == 1 else np.concatenate(cur))
                cur.clear()
                bpts = 0
        if cur:
            batches.append(cur[0] if len(cur) == 1 else np.concatenate(cur))
    else:
        for d in data_chunks:
            if d.size == 0:
                continue
            if len(d) >= LAS_DIRECT_CHUNK_POINTS and not cur:
                batches.append(d)
            else:
                cur.append(d)
                bpts += len(d)
                if bpts >= LAS_COALESCE_POINTS:
                    batches.append(cur[0] if len(cur) == 1 else np.concatenate(cur))
                    cur.clear()
                    bpts = 0
        if cur:
            batches.append(cur[0] if len(cur) == 1 else np.concatenate(cur))
    return batches


def write_chunks_fast(
    writer: Any,
    data_chunks: list[np.ndarray],
    output_format: str,
    *,
    int_bounds: tuple[int, int, int, int, int, int] | None = None,
    scaled_bounds: tuple[float, float, float, float, float, float] | None = None,
) -> None:
    """Coalesce and write chunks, using direct ``point_writer`` when eligible."""
    batches = coalesce_chunks(data_chunks, output_format)
    if not batches:
        return

    header = writer.header
    pw = getattr(writer, "point_writer", None)
    write_fn = getattr(writer, "write_points", None)
    is_appender = write_fn is None or type(writer).__name__ == "LasAppender"
    names = set(batches[0].dtype.names or ())
    total_pts = sum(len(a) for a in batches)
    within_cap = (
        hasattr(header, "max_point_count")
        and (header.max_point_count() - header.point_count) >= total_pts
    )
    can_fast = (
        pw is not None
        and not is_appender
        and within_cap
        and hasattr(header, "number_of_points_by_return")
        and {"X", "Y", "Z", "bit_fields"} <= names
    )

    if not can_fast:
        fallback_fn = write_fn or writer.append_points
        for arr in batches:
            record = laspy.ScaleAwarePointRecord(
                arr,
                header.point_format,
                scales=header.scales,
                offsets=header.offsets,
            )
            fallback_fn(record)
        return

    sx, sy, sz = (float(s) for s in header.scales[:3])
    ox, oy, oz = (float(o) for o in header.offsets[:3])
    ret_counts = header.number_of_points_by_return
    n_ret_slots = len(ret_counts)
    ret_mask = 0x0F if int(header.point_format.id) >= 6 else 0x07
    extra_vlrs = header.vlrs.get("ExtraBytesVlr")

    xmin, ymin, zmin = header.x_min, header.y_min, header.z_min
    xmax, ymax, zmax = header.x_max, header.y_max, header.z_max
    total_written = 0
    have_bounds = int_bounds is not None or scaled_bounds is not None

    for arr in batches:
        ppr = laspy.PackedPointRecord(arr, header.point_format)
        pw.write_points(ppr)
        total_written += len(arr)

        if not have_bounds:
            X, Y, Z = arr["X"], arr["Y"], arr["Z"]
            x0, x1 = (X.min() * sx) + ox, (X.max() * sx) + ox
            y0, y1 = (Y.min() * sy) + oy, (Y.max() * sy) + oy
            z0, z1 = (Z.min() * sz) + oz, (Z.max() * sz) + oz
            if x0 < xmin:
                xmin = x0
            if y0 < ymin:
                ymin = y0
            if z0 < zmin:
                zmin = z0
            if x1 > xmax:
                xmax = x1
            if y1 > ymax:
                ymax = y1
            if z1 > zmax:
                zmax = z1

        bc = np.bincount(arr["bit_fields"], minlength=256)
        for v in np.flatnonzero(bc).tolist():
            rn = v & ret_mask
            if 1 <= rn <= n_ret_slots:
                ret_counts[rn - 1] += int(bc[v])

        if extra_vlrs:
            extra_vlrs[0].grow(ppr)

    if int_bounds is not None:
        ix0, iy0, iz0, ix1, iy1, iz1 = int_bounds
        xmin = min(xmin, (ix0 * sx) + ox)
        ymin = min(ymin, (iy0 * sy) + oy)
        zmin = min(zmin, (iz0 * sz) + oz)
        xmax = max(xmax, (ix1 * sx) + ox)
        ymax = max(ymax, (iy1 * sy) + oy)
        zmax = max(zmax, (iz1 * sz) + oz)
    elif scaled_bounds is not None:
        sx0, sy0, sz0, sx1, sy1, sz1 = scaled_bounds
        xmin = min(xmin, sx0)
        ymin = min(ymin, sy0)
        zmin = min(zmin, sz0)
        xmax = max(xmax, sx1)
        ymax = max(ymax, sy1)
        zmax = max(zmax, sz1)

    header.x_min, header.y_min, header.z_min = xmin, ymin, zmin
    header.x_max, header.y_max, header.z_max = xmax, ymax, zmax
    header.number_of_points_by_return = ret_counts
    header.point_count += total_written


# ---------------------------------------------------------------------------
# Hash-partitioned binary spill for huge sparse tile counts (zero evictions).
# ---------------------------------------------------------------------------


class RawSpillManager:
    """Spill excessive in-flight tiles to K partition files to avoid LRU thrash."""

    _HDR_STRUCT = struct.Struct("<qQ")

    def __init__(self, output_dir: Path, num_parts: int = SPILL_PARTITIONS_DEFAULT) -> None:
        self.output_dir = Path(output_dir)
        self.spill_dir = self.output_dir / "_spill_tmp"
        self.num_parts = max(1, int(num_parts))
        self._handles: dict[int, Any] = {}
        self.spilled_tids: set[int] = set()

    @staticmethod
    def can_activate(
        output_dir: Path,
        writer_cap: int,
        num_tiles: int,
        estimated_raw_bytes: int,
    ) -> bool:
        if writer_cap < SPILL_MIN_WRITER_CAP or num_tiles <= 2 * writer_cap:
            return False
        probe = Path(output_dir)
        if not probe.exists():
            probe = probe.parent
        try:
            free_bytes = shutil.disk_usage(probe).free
        except OSError:
            return False
        needed = max(2 * 1024**3, int(estimated_raw_bytes * 2.0))
        return free_bytes >= needed

    def spill_tile(self, tid: int, chunks: list[np.ndarray]) -> None:
        nonempty = [c for c in chunks if c.size > 0]
        if not nonempty:
            return
        part = abs(int(tid)) % self.num_parts
        fh = self._handles.get(part)
        if fh is None:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            fh = (self.spill_dir / f"part_{part:03d}.bin").open(
                "wb", buffering=1024 * 1024
            )
            self._handles[part] = fh
        total_b = sum(c.nbytes for c in nonempty)
        fh.write(self._HDR_STRUCT.pack(int(tid), total_b))
        for c in nonempty:
            contig = c if c.flags.c_contiguous else np.ascontiguousarray(c)
            fh.write(memoryview(contig).cast("B"))
        self.spilled_tids.add(int(tid))

    def close_handles(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except OSError:
                pass
        self._handles.clear()

    def active_partition_count(self) -> int:
        """Return how many non-empty partition files exist for this spill."""
        if self._handles:
            return len(self._handles)
        if not self.spill_dir.is_dir():
            return 0
        return sum(
            1
            for entry in os.scandir(self.spill_dir)
            if entry.name.startswith("part_") and entry.name.endswith(".bin")
        )

    def iter_partitions(
        self,
        raw_dtype: np.dtype,
        tile_mem_buffer: dict[int, list[np.ndarray]],
        cancel_flag=None,
    ):
        """Yield ``{tid: [chunks...]}`` one partition at a time, unlinking as read."""
        self.close_handles()
        hdr_size = self._HDR_STRUCT.size
        for part in range(self.num_parts):
            if cancel_flag is not None and cancel_flag():
                return
            sp_path = self.spill_dir / f"part_{part:03d}.bin"
            if not sp_path.is_file():
                continue
            try:
                data = sp_path.read_bytes()
            finally:
                try:
                    sp_path.unlink()
                except OSError:
                    pass
            if not data:
                continue
            mv = memoryview(data)
            pos = 0
            end = len(data)
            part_map: dict[int, list[np.ndarray]] = {}
            while pos < end:
                tid, nb = self._HDR_STRUCT.unpack_from(data, pos)
                pos += hdr_size
                arr = np.frombuffer(mv[pos : pos + nb], dtype=raw_dtype)
                pos += nb
                part_map.setdefault(tid, []).append(arr)
            for tid, chunks in part_map.items():
                rem = tile_mem_buffer.get(tid)
                if rem:
                    chunks.extend(rem)
                    tile_mem_buffer[tid] = []
            yield part_map

    def cleanup(self) -> None:
        self.close_handles()
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)
