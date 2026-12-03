# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tile LAS/LAZ point clouds into regular buffered tiles.

The implementation uses chunked streaming, vectorized assignment, parallel
LAZ writes, manifest caching, bounded I/O, a global memory budget, mtime-based
cache invalidation, and LAZ backend fallback.

Point-capped tiling (``max_points_per_tile``):
  When ``max_points_per_tile > 0`` the tiler performs a two-pass adaptive
  subdivision. Pass A streams the source building a per-base-tile sub-cell
  density histogram (up to ``MAX_SUB_DIV`` levels). Each base tile is assigned
  the smallest subdivision level whose sub-tiles all fit under the cap. Pass B
  streams the source again and routes every point into its final
  (possibly subdivided) tile, so no tile ever exceeds the point cap. The two
  passes share the same buffer-membership math, so the cap is a hard
  guarantee; the second decompression pass is paid once and cached by the
  manifest.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Callable

import laspy
import numpy as np
import psutil

from lynceus.processing.acceleration import AccelerationInfo, gpu_array_module
from lynceus.processing.hardware import (
    MEMORY_BUDGET_FLOOR_BYTES as MEMORY_BUDGET_FLOOR_BYTES,
    MEMORY_RAM_RATIO as MEMORY_RAM_RATIO,
    default_memory_budget_bytes as default_memory_budget_bytes,
    memory_budget_for_percent as memory_budget_for_percent,
    system_memory_bytes as system_memory_bytes,
)
from lynceus.processing import provenance
from lynceus.processing.crs_metric import (
    CRS_MODE_AUTO_UTM,
    CRS_MODE_CUSTOM,
    MetricCrsPlan,
    compute_target_scales_offsets,
    normalize_reproject_mode,
    plan_metric_crs,
    replace_header_crs_vlrs,
    reproject_raw_chunk_xy,
    resolve_source_reproject_plan,
)
from lynceus.processing.sparse_merge import plan_sparse_merge
from lynceus.processing.tiler_fast import (
    DENSE_GRID_THRESHOLD,
    SPILL_PARTITIONS_DEFAULT,
    SPILL_PARTITIONS_MAX,
    ChunkStatsAccumulator,
    ChunkStatsPlan,
    RawSpillManager,
    build_stats_plan,
    count_chunk_bases_parallel,
    count_chunk_density_parallel,
    io_thread_count,
    route_chunk_dense_slices,
    route_chunk_scatter_parallel,
    route_worker_count,
    write_chunks_fast,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default resource limits for a desktop workstation.
# ---------------------------------------------------------------------------
CHUNK_SIZE = 4_000_000         # Points per read chunk.
BUFFER_FLUSH_SIZE = 2_000_000  # Points per tile before writing to LAZ/LAS.
MAX_IO_THREADS = 4             # Concurrent writer threads.
IO_FUTURE_WINDOW = 4            # Maximum in-flight write futures.
# Phase-0b sampler: 1 in N flushes apportions writer-open vs record-write
# time, so the fixed per-flush cost can be attributed without slowing the
# pass (two monotonic reads + brief lock on sampled flushes only).
_TM_SAMPLE_EVERY = 128
# Progress legs for huge files: percent milestones alone spread apart in
# time exactly when throughput collapses, so legs also fire on a fixed
# cadence (each leg is INFO-logged and appended to tiling_telemetry.jsonl).
_TILING_LEG_SECONDS = 60.0
# Parallel decode: the two full-file passes are decompression-bound (native LAZ
# decode releases the GIL), so spans are decoded by a bounded worker pool while
# the consumer routes strictly in file order (deterministic, worker-count
# independent). DECODE_WINDOW bounds in-flight decoded spans -> peak RAM.
DECODE_MAX_WORKERS = 8         # Peak parallel decode threads.
DECODE_WINDOW = 4              # In-flight decoded spans.
CAP_WRITERS = 192              # Keep at most this many LAZ writers open.

# Adaptive subdivision of dense tiles (max_points_per_tile).
MAX_SUB_DIV = 4                # A base tile may be split into 4^4 = 256 cells.
SUB_HIST_LIMIT = 32_000_000    # Max histogram cells (int32 -> ~128 MB).
CAP_SLACK = 0.9                # Leave 10% headroom below the point cap.

# Bumped to 6 after the COPC seek fix: caches written by v5 may hold
# tiles poisoned with zero-filled records (parallel seek decode on COPC
# silently returned zeros, clipped into tile (0,0)). No migration: stale
# caches re-tile once.
MANIFEST_VERSION = 6


def backfill_grid_anchor(
    tiles: list[dict], tile_size_m: float
) -> list[dict]:
    """Ensure every tile dict carries its tiling-grid anchor (B1b).

    Fresh manifests already stamp ``grid_ox``/``grid_oy`` per tile; legacy
    cached manifests predate the keys, and without them the raster snap
    silently skips and fractional resolutions fall back to OOM-prone
    direct merges (Fairbanks 20261014). The anchor is shared by the whole
    tiling, so one derivation covers all tiles: ``ox = core_x_min -
    col * T`` from the first tile carrying (col, row, core bounds) — the
    same arithmetic the tiler ran forward, so the ~ulp reconstruction
    error is uniform and relative phases stay exact (the snap epsilon
    absorbs it with wide margin). Tiles without (col, bounds) keep
    legacy behavior. Existing anchors are never overwritten.
    """
    try:
        size = float(tile_size_m)
    except (TypeError, ValueError):
        return tiles
    if not (math.isfinite(size) and size > 0):
        return tiles
    source = None
    for tile in tiles or ():
        if not isinstance(tile, dict):
            continue
        if "grid_ox" in tile or "grid_oy" in tile:
            continue
        if source is not None:
            continue
        try:
            source = (
                int(tile["col"]),
                int(tile["row"]),
                float(tile["core_x_min"]),
                float(tile["core_y_min"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
    if source is None:
        return tiles
    col, row, cx, cy = source
    ox, oy = cx - col * size, cy - row * size
    for tile in tiles or ():
        if isinstance(tile, dict):
            tile.setdefault("grid_ox", ox)
            tile.setdefault("grid_oy", oy)
    return tiles


@dataclass(frozen=True)
class TileIndex:
    col: int
    row: int
    tag: str = ""
    sub_level: int = 0
    sub_row: int = 0
    sub_col: int = 0
    span: int = 0

    def __str__(self) -> str:
        if self.span > 1:
            # Fused sparse block: uppercase grid + span suffix, visually
            # distinct from base/sub tiles and disjoint from their names.
            base = (
                f"{self.tag}_C{self.col:04d}_R{self.row:04d}"
                if self.tag
                else f"tile_C{self.col:04d}_R{self.row:04d}"
            )
            return f"{base}_x{self.span:02d}"
        base = (
            f"{self.tag}_c{self.col:04d}_r{self.row:04d}"
            if self.tag
            else f"tile_c{self.col:04d}_r{self.row:04d}"
        )
        if self.sub_level:
            return f"{base}_s{self.sub_level}_{self.sub_row:02d}_{self.sub_col:02d}"
        return base


@dataclass
class TilingResult:
    source_file: str
    output_dir: str
    crs: str
    total_points: int
    tile_size_m: float
    buffer_m: float = 0.0
    max_points_per_tile: int = 0
    merge_sparse_below: int = 0
    max_subdivision: int = 0
    tiles_generated: list[dict] = field(default_factory=list)
    tiles_skipped_empty: int = 0
    source_meta: dict = field(default_factory=dict)
    output_format: str = "laz"
    reproject_crs: str = ""
    flag_counts: dict = field(default_factory=dict)
    """Vendor QA flag counts ({withheld, overlap, synthetic, key_point})
    over source points (each point once). Absent on cache hits from
    manifests written before this field existed; dimensions the reader
    does not surface are simply not counted."""
    density_counts: dict = field(default_factory=dict)
    """Density census for QA ({first_returns, class_histogram,
    return_histogram}, histograms keyed by str(int)). Same
    cache-absence semantics as flag_counts."""
    tiling_telemetry: dict = field(default_factory=dict)
    """Phase-0 throughput diagnostic (writer evictions/reopens, flush
    count, flush-scan size, IO stall seconds, chunk count). Diagnostic
    only: never feeds fingerprints or cache keys. Absent on cache hits
    from manifests written before this field existed."""
    cache_hit: bool = False

    def to_json(self) -> str:
        payload = asdict(self)
        payload.pop("cache_hit", None)
        return json.dumps(payload, indent=2)


def _laz_backend() -> laspy.LazBackend:
    """Return the first available LAZ backend, preferring parallel encoding."""
    for backend in (
        laspy.LazBackend.LazrsParallel,
        laspy.LazBackend.Lazrs,
        laspy.LazBackend.Laszip,
    ):
        if backend.is_available():
            return backend
    raise RuntimeError("No compatible LAZ backend found (lazrs/laszip)")


def _crs_provenance(header: laspy.LasHeader) -> tuple[str | None, str]:
    """Resolve CRS metadata without requiring pyproj directly.

    Returns ``(crs, origin)`` with origin in
    ``laspy|wkt2112|geokeys|none``. Resolution order: laspy.parse_crs(),
    WKT VLR 2112, then GeoKeyDirectory EPSG keys 3076/2048. Raw VLR
    metadata remains available to callers.
    """
    from rasterio.crs import CRS

    try:
        crs = header.parse_crs()
        if crs is not None:
            return str(crs), "laspy"
    except Exception:
        pass

    for vlr in getattr(header, "vlrs", None) or []:
        record_id = getattr(vlr, "record_id", None)
        if record_id == 2112:
            try:
                wkt = vlr.bytes.decode("utf-8", errors="replace")
                return str(CRS.from_wkt(wkt)), "wkt2112"
            except Exception:
                continue
        if record_id in (34735, 34737):
            try:
                for key in vlr.geo_keys:
                    if key.id in (3076, 2048) and key.tiff_tag_location == 0:
                        return str(CRS.from_epsg(int(key.value_offset))), "geokeys"
            except Exception:
                continue
    return None, "none"


def _crs_from_rasterio(header: laspy.LasHeader) -> str | None:
    """Resolve CRS metadata without requiring pyproj directly.

    Resolution order: laspy.parse_crs(), WKT VLR 2112, then GeoKeyDirectory
    EPSG keys 3076/2048. Raw VLR metadata remains available to callers.
    """
    crs, _origin = _crs_provenance(header)
    return crs


def _require_no_waveform(header: laspy.LasHeader, source_path) -> None:
    """Refuse full-waveform clouds the pipeline cannot carry.

    Waveform samples live in EVLRs, which laspy silently drops on write:
    tiling PDRF 9/10 would destroy data without error. Fail loudly with
    the file named instead. Inspection-only paths (File Info) stay open.
    """
    try:
        pdrf = int(header.point_format.id)
    except (AttributeError, TypeError, ValueError):
        return
    if pdrf in (9, 10):
        name = Path(source_path).name if source_path else "source"
        raise RuntimeError(
            f"{name}: full-waveform data (PDRF {pdrf}) cannot be processed: "
            "waveform packets live in EVLRs the pipeline cannot carry. "
            "Convert to discrete returns first."
        )


def _extract_crs(header: laspy.LasHeader) -> str:
    return _crs_from_rasterio(header) or "Unknown"


def _has_copc_vlr(vlrs) -> bool:
    """True when a VLR list carries COPC hierarchy metadata.

    Accepts live header VLR objects and ``describe_source`` dicts alike.
    """
    try:
        for v in vlrs or []:
            if isinstance(v, dict):
                uid = v.get("user_id", "")
            else:
                uid = getattr(v, "user_id", "")
            if str(uid or "").lower() == "copc":
                return True
        return False
    except (AttributeError, TypeError, ValueError):
        return False


def _build_bounding_box(mins, maxs) -> dict[str, float]:
    """Build named-axis float bounding box matching file_info.spatial_crs schema."""
    return {
        "x_min": round(float(mins[0]), 6),
        "x_max": round(float(maxs[0]), 6),
        "y_min": round(float(mins[1]), 6),
        "y_max": round(float(maxs[1]), 6),
        "z_min": round(float(mins[2]), 6),
        "z_max": round(float(maxs[2]), 6),
    }


def _crs_units_label(crs_str: str | None) -> str:
    """Return canonical axis linear unit ('m', 'ft', 'deg', or 'unknown')."""
    if not crs_str or crs_str == "Unknown":
        return "unknown"
    try:
        from rasterio.crs import CRS

        crs = CRS.from_string(str(crs_str))
    except Exception:
        return "unknown"
    if crs.is_geographic:
        return "deg"
    try:
        units = str(crs.linear_units or "").strip().lower()
    except Exception:
        units = ""
    if units in ("metre", "meter", "m", "metres", "meters"):
        return "m"
    if "foot" in units or "feet" in units or units in ("ft", "us survey foot"):
        return "ft"
    return units or "unknown"


def describe_source(header: laspy.LasHeader) -> dict:
    """Return a JSON-serializable source descriptor.

    The descriptor is persisted in the manifest and source_meta.json, then
    passed through ``ctx["meta"]`` for nodes that use intensity, returns,
    scan angle, RGB, GPS time, and other dimensions.
    """
    dimensions = [
        {"name": d.name, "dtype": str(d.dtype)}
        for d in header.point_format.dimensions
    ]
    vlrs = [
        {
            "user_id": v.user_id,
            "record_id": int(v.record_id),
            "description": (v.description or "")[:120],
        }
        for v in header.vlrs
    ]
    mins = [round(float(v), 6) for v in header.mins[:3]]
    maxs = [round(float(v), 6) for v in header.maxs[:3]]
    crs_resolved = _crs_from_rasterio(header) or "Unknown"
    return {
        "version": str(header.version),
        "point_format_id": int(header.point_format.id),
        "point_count": int(header.point_count),
        "scales": [float(s) for s in header.scales],
        "offsets": [float(o) for o in header.offsets],
        "mins": mins,
        "maxs": maxs,
        "bounding_box": _build_bounding_box(mins, maxs),
        "bounding_box_source": "las_header",
        "coordinate_units": _crs_units_label(crs_resolved),
        "dimensions": dimensions,
        "vlrs": vlrs,
        "crs_resolved": crs_resolved,
    }


class LiDARTiler:
    def __init__(
        self,
        source_path: str | Path,
        output_dir: str | Path,
        tile_size: float = 100.0,
        buffer_m: float = 10.0,
        max_points_per_tile: int = 0,
        chunk_size: int = CHUNK_SIZE,
        buffer_flush_size: int = BUFFER_FLUSH_SIZE,
        memory_budget_bytes: int | None = None,
        output_format: str = "laz",
        max_workers: int | None = None,
        overwrite: bool = False,
        progress_callback: Callable | None = None,
        tile_callback: Callable[[str], None] | None = None,
        status_callback: Callable[[str], None] | None = None,
        tag: str = "",
        acceleration: AccelerationInfo | None = None,
        provenance: dict | None = None,
        merge_sparse_below: int = 0,
        reproject_mode: str = CRS_MODE_AUTO_UTM,
        target_crs: str = "",
    ):
        self.source_path = Path(source_path)
        self.output_dir = Path(output_dir)
        self.tile_size = tile_size
        self.buffer_m = buffer_m
        self.max_points = int(max_points_per_tile)
        self.merge_floor = int(merge_sparse_below or 0)
        self.reproject_mode = normalize_reproject_mode(reproject_mode)
        self.target_crs = str(target_crs or "").strip()
        self.chunk_size = chunk_size
        self.buffer_flush_size = buffer_flush_size
        self.memory_budget_bytes = int(
            default_memory_budget_bytes()
            if memory_budget_bytes is None
            else memory_budget_bytes
        )
        if output_format not in ("las", "laz"):
            raise ValueError(f"output_format must be 'las' or 'laz', got {output_format!r}")
        self.output_format = output_format
        # Unset worker counts take the engine default (one core stays
        # with the system), matching the process pool policy.
        from lynceus.processing.executor import default_workers

        self.max_workers = max_workers or default_workers()
        self.overwrite = overwrite
        self.progress_callback = progress_callback
        self.tile_callback = tile_callback
        self.status_callback = status_callback
        self.tag = tag
        self.acceleration = acceleration
        self._provenance = provenance
        self._xp = gpu_array_module(acceleration) if acceleration else None
        self._backend = _laz_backend()
        # CuPy (GPU) arrays are not safe to share across decode threads; the
        # passes keep their legacy serial reader when acceleration is active.
        self._use_parallel_decode = self._xp is None
        # COPC sources always decode serially (see _read_grid): laspy
        # seek()+read_points() silently returns zero-filled records on the
        # COPC hierarchy layout, which once poisoned whole tiles with
        # (0,0,0) points clipped into tile (0,0).
        self._is_copc = False
        self._decode_workers = max(
            1, min((os.cpu_count() or 4) - 1, DECODE_MAX_WORKERS)
        )
        self._decode_window = max(
            1, min(self._decode_workers, DECODE_WINDOW)
        )

        self._io_threads = io_thread_count(self.output_format, self._backend)
        self._io_window = max(IO_FUTURE_WINDOW, self._io_threads + 2)
        self._io_executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self._io_threads
        )
        self._io_semaphore = threading.Semaphore(self._io_window)
        self._route_workers = route_worker_count()
        self._route_executor: ThreadPoolExecutor | None = None
        self._writers_lock = threading.Lock()
        self._tile_writers: OrderedDict[int, Any] = OrderedDict()
        self._writer_cap = CAP_WRITERS
        self._tile_paths: dict[int, Path] = {}
        self._tile_locks: dict[int, threading.Lock] = {}
        self._tile_stats: dict[int, dict[str, np.ndarray]] = {}
        self._tile_pending_bounds: dict[int, list[int]] = {}
        self._tile_counts: dict[int, int] = {}
        self._tid_index: dict[int, TileIndex] = {}
        self._tile_header_template: Any = None
        # Phase-0b sampler lock (IO threads accumulate open/write timings).
        self._tm_sample_lock = threading.Lock()
        # Sparse merge routing (P1): None unless the merge floor is set.
        self._merge_on = False
        self._merge_map: dict[int, int] | None = None
        self._merge_supers: dict[int, dict] = {}
        self._merge_base_counts: dict[int, int] = {}
        self._source_header: laspy.LasHeader | None = None
        self._flag_counts: dict[str, int] = {}
        self._flag_dims: tuple[str, ...] = ()
        self._density_first: int = 0
        self._density_class: dict[str, int] = {}
        self._density_returns: dict[str, int] = {}
        self._density_dims: tuple[str, ...] = ()
        self._grid_cols = 1
        self._buffer_flush = BUFFER_FLUSH_SIZE
        self._subdivided = False
        self._sub_levels: dict[int, int] = {}
        self._nonempty_bases: set[int] = set()
        self._reproject_plan: MetricCrsPlan | None = None
        self._reproject_active = False
        self._effective_reproject_crs = ""
        self._src_scales: tuple[float, float, float] | None = None
        self._src_offsets: tuple[float, float, float] | None = None
        self._target_scales: tuple[float, float, float] | None = None
        self._target_offsets: tuple[float, float, float] | None = None
        self._aborted = False
        self._wrote_output_dir = False
        self._reset_telemetry()

    # ------------------------------------------------------------------
    # Public API.
    # ------------------------------------------------------------------

    def _ensure_io_executor(self) -> ThreadPoolExecutor:
        """Ensure a live writer ThreadPoolExecutor even across repeated runs."""
        executor = getattr(self, "_io_executor", None)
        if executor is None or getattr(executor, "_shutdown", False):
            threads = getattr(self, "_io_threads", MAX_IO_THREADS)
            executor = ThreadPoolExecutor(max_workers=threads)
            self._io_executor = executor
        return executor

    def _ensure_route_executor(self) -> ThreadPoolExecutor | None:
        """Ensure a live routing ThreadPoolExecutor across passes/runs."""
        workers = getattr(self, "_route_workers", 1)
        if workers <= 1:
            return None
        executor = getattr(self, "_route_executor", None)
        if executor is None or getattr(executor, "_shutdown", False):
            executor = ThreadPoolExecutor(max_workers=workers)
            self._route_executor = executor
        return executor

    def _emit_status(self, message: str) -> None:
        """Emit a phase/progress status line when ``status_callback`` is set."""
        cb = getattr(self, "status_callback", None)
        if cb is not None:
            cb(message)

    def _report_pass_progress(
        self,
        label: str,
        processed_pts: int,
        total_pts: int,
        state: list,
    ) -> None:
        """Report pre-pass scan progress via ``status_callback`` or legacy callback."""
        if getattr(self, "status_callback", None) is None:
            if self.progress_callback:
                self.progress_callback(processed_pts, total_pts)
            return
        now = time.monotonic()
        pct = int(processed_pts * 100 / total_pts) if total_pts > 0 else 0
        if state[0] != pct or (now - state[1]) >= 1.0 or processed_pts >= total_pts:
            dt = max(now - state[2], 1e-9)
            rate = (processed_pts - state[3]) / dt / 1e6
            self._emit_status(f"{label}... {pct}% ({rate:.1f} M pts/s)")
            state[0] = pct
            state[1] = now
            if (now - state[2]) >= 10.0:
                state[2], state[3] = now, processed_pts

    def _expected_reproject_plan(self, *, strict: bool = False) -> MetricCrsPlan:
        mode = normalize_reproject_mode(
            getattr(self, "reproject_mode", CRS_MODE_AUTO_UTM)
        )
        custom = str(getattr(self, "target_crs", "") or "").strip()
        return resolve_source_reproject_plan(
            self.source_path, mode=mode, custom_crs=custom, strict=strict
        )

    def run(self, cancel_flag: Callable[[], bool] | None = None) -> TilingResult:
        if (
            normalize_reproject_mode(
                getattr(self, "reproject_mode", CRS_MODE_AUTO_UTM)
            )
            == CRS_MODE_CUSTOM
        ):
            self._expected_reproject_plan(strict=True)
        manifest_path = self.output_dir / "tiling_manifest.json"
        if not self.overwrite and manifest_path.exists():
            self._emit_status("Validating tile cache...")
            if self._cache_is_fresh():
                logger.info("[Tiler] Valid cache; loading manifest...")
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                data.pop("source_size", None)
                data.pop("source_mtime", None)
                data.pop("manifest_version", None)
                data["tiles_generated"] = backfill_grid_anchor(
                    data.get("tiles_generated", []),
                    data.get("tile_size_m", self.tile_size),
                )
                self._emit_status(
                    f"Loaded {len(data.get('tiles_generated', [])):,} cached tiles"
                )
                res = TilingResult(**data)
                res.cache_hit = True
                return res

        self._ensure_io_executor()
        try:
            return self._process(cancel_flag)
        finally:
            self._close_all_writers()
            if self._io_executor is not None:
                self._io_executor.shutdown(wait=True)
            if self._route_executor is not None:
                self._route_executor.shutdown(wait=True)
                self._route_executor = None

    # ------------------------------------------------------------------
    # Cache.
    # ------------------------------------------------------------------

    def _cache_is_fresh(self) -> bool:
        manifest_path = self.output_dir / "tiling_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("manifest_version") != MANIFEST_VERSION:
                return False
            source_size = self.source_path.stat().st_size
            source_mtime = self.source_path.stat().st_mtime
            if (
                manifest.get("source_size") != source_size
                or manifest.get("source_mtime") != source_mtime
            ):
                return False
            # Legacy manifests predate the format key and always hold LAZ
            # tiles; treat a missing key accordingly so existing caches reuse.
            manifest_format = str(manifest.get("output_format", "laz"))
            if manifest_format != str(self.output_format):
                return False
            expected_plan = self._expected_reproject_plan(strict=False)
            expected_crs = expected_plan.target_crs if expected_plan.active else ""
            if str(manifest.get("reproject_crs", "")) != expected_crs:
                return False
            key_params = {
                "tile_size_m": float(self.tile_size),
                "buffer_m": float(self.buffer_m),
                "max_points_per_tile": int(self.max_points),
                # Legacy manifests predate the merge key: missing reads as
                # 0.0, which matches the default-off floor, so existing
                # caches keep reusing without a version bump.
                "merge_sparse_below": int(self.merge_floor),
            }
            for key, value in key_params.items():
                try:
                    if float(manifest.get(key, 0.0)) != float(value):
                        return False
                except (TypeError, ValueError):
                    return False
            # Scan output_dir once instead of N individual stat() syscalls.
            out_norm = os.path.normcase(str(self.output_dir.resolve()))
            dir_sizes: dict[str, int] = {}
            with os.scandir(self.output_dir) as it:
                for entry in it:
                    if entry.is_file():
                        dir_sizes[entry.name] = entry.stat().st_size
            resolved_parents: dict[str, str] = {}
            for tile in manifest.get("tiles_generated", []) or []:
                if not isinstance(tile, dict):
                    continue
                path = tile.get("file")
                if not path:
                    return False
                try:
                    expected = tile.get("file_size")
                    tile_p = Path(path)
                    parent_key = str(tile_p.parent)
                    parent_norm = resolved_parents.get(parent_key)
                    if parent_norm is None:
                        parent_norm = os.path.normcase(str(tile_p.parent.resolve()))
                        resolved_parents[parent_key] = parent_norm
                    if parent_norm == out_norm:
                        actual_size = dir_sizes.get(tile_p.name)
                        if actual_size is None:
                            return False
                        if expected is not None and actual_size != int(expected):
                            return False
                    else:
                        if not tile_p.is_file():
                            return False
                        if expected is not None and tile_p.stat().st_size != int(expected):
                            return False
                except (OSError, TypeError, ValueError):
                    return False
            return True
        except (OSError, TypeError, ValueError, KeyError):
            return False

    def _clean_stale_tiles(self) -> None:
        """Remove stale tile files and manifests before writing a fresh pass."""
        self._wrote_output_dir = True
        if not self.output_dir.is_dir():
            return
        try:
            src_resolved = self.source_path.resolve()
        except OSError:
            src_resolved = None
        try:
            with os.scandir(self.output_dir) as it:
                for entry in it:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    name = entry.name.lower()
                    if not (
                        name.endswith(".las")
                        or name.endswith(".laz")
                        or name in ("tiling_manifest.json", "source_meta.json")
                    ):
                        continue
                    try:
                        entry_p = Path(entry.path)
                        if src_resolved is not None and entry_p.resolve() == src_resolved:
                            continue
                        entry_p.unlink()
                    except OSError:
                        pass
        except OSError:
            pass

    def _manifest_meta(self) -> dict:
        stat = self.source_path.stat()
        return {
            "source_size": stat.st_size,
            "source_mtime": stat.st_mtime,
            "tile_size_m": float(self.tile_size),
            "buffer_m": float(self.buffer_m),
            "max_points_per_tile": int(self.max_points),
            "merge_sparse_below": int(self.merge_floor),
            "output_format": str(self.output_format),
            "reproject_crs": str(getattr(self, "_effective_reproject_crs", "") or ""),
        }

    # ------------------------------------------------------------------
    # Output writing.
    # ------------------------------------------------------------------

    def _tile_lock(self, tid: int) -> threading.Lock:
        with self._writers_lock:
            lock = self._tile_locks.get(tid)
            if lock is None:
                lock = threading.Lock()
                self._tile_locks[tid] = lock
            return lock

    def _build_tile_header(self):
        """Prebuilt per-tile header template (fresh opens clone it).

        A massive sparse tiling opens one writer per micro-tile; rebuilding
        the header per open (VLR copies + JSON provenance stamp) repeats
        identical work hundreds of thousands of times. Version, format,
        scales, offsets, VLRs, identity and provenance are per-run
        constants, so one template plus a clone per tile is byte-identical
        to rebuilding (laspy ``.copy()`` owns its arrays/VLRs; the live
        point counts still start at zero per tile).
        """
        header = self._source_header
        new_header = laspy.LasHeader(
            version=header.version, point_format=header.point_format
        )
        reproj_active = (
            getattr(self, "_reproject_active", False)
            and self._reproject_plan is not None
            and self._target_offsets is not None
            and self._target_scales is not None
        )
        if reproj_active:
            new_header.offsets = np.array(self._target_offsets, dtype=np.float64)
            new_header.scales = np.array(self._target_scales, dtype=np.float64)
        else:
            new_header.offsets = header.offsets.copy()
            new_header.scales = header.scales.copy()
        provenance.copy_product_vlrs(new_header, header)
        provenance.copy_header_identity(new_header, header)
        if reproj_active:
            replace_header_crs_vlrs(new_header, self._reproject_plan.target_crs)
        if self._provenance:
            provenance.fill_las_header(new_header, self._provenance)
        return new_header

    def _tile_output_path(self, tid: int) -> Path:
        out_path = self._tile_paths.get(tid)
        if out_path is not None:
            return out_path
        index = self._tid_index.get(tid)
        if index is None:
            index = TileIndex(tid % self._grid_cols, tid // self._grid_cols, self.tag)
        out_path = self.output_dir / f"{index}.{self.output_format}"
        self._tile_paths[tid] = out_path
        return out_path

    def _get_tile_header_template(self):
        with self._writers_lock:
            template = self._tile_header_template
            if template is None:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                template = self._build_tile_header()
                self._tile_header_template = template
            return template

    def _open_tile_writer(self, tid: int):
        """Create a fresh writer, or reopen an evicted tile with append.

        ``mode="a"`` (laspy ``LasAppender``) resumes the LAZ stream, updating
        the header on close, so an evicted tile's later chunks keep appending
        to the same file without ever exceeding the open-handle cap.
        """
        out_path = self._tile_output_path(tid)
        if out_path.exists() and out_path.stat().st_size > 0:
            # Append-reopen of an evicted tile: the LAZ stream resumes, but
            # the chunk table is re-read, so this gets pricier as tiles grow
            # (counted for the throughput diagnostic).
            with self._writers_lock:
                self._tm_reopens += 1
            return laspy.open(
                str(out_path), mode="a", laz_backend=self._backend
            )
        return laspy.open(
            str(out_path),
            mode="w",
            header=self._get_tile_header_template(),
            laz_backend=self._backend,
        )

    def _get_tile_writer(self, tid: int):
        """Return the open writer for ``tid``, maintaining the LRU cap.

        Thread-safe wrt. the writer registry: the ``OrderedDict`` is guarded by
        ``_writers_lock`` and an evicted writer is closed under its own tile
        lock (never under ``_writers_lock``), so a close never races a
        concurrent ``write_points`` on the same object.
        """
        with self._writers_lock:
            writers = self._tile_writers
            existing = writers.get(tid)
            if existing is not None:
                writers.move_to_end(tid)
                return existing
            lru = None
            evicted = None
            if len(writers) >= self._writer_cap and writers:
                lru, evicted = writers.popitem(last=False)
                self._tm_evictions += 1

        if evicted is not None:
            self._close_writer(lru, evicted)

        writer = self._open_tile_writer(tid)
        with self._writers_lock:
            self._tile_writers[tid] = writer
        return writer

    def _close_writer(self, tid: int, writer: Any) -> None:
        with self._tile_lock(tid):
            t0 = time.monotonic()
            try:
                writer.close()
            except Exception as e:
                logger.warning(f"[Tiler] error closing writer {tid}: {e}")
            with self._tm_sample_lock:
                self._tm_close_s += time.monotonic() - t0

    def _write_points_to_tile(
        self,
        tid: int,
        data_chunks: list[np.ndarray],
        int_bounds: tuple[int, int, int, int, int, int] | None = None,
    ) -> None:
        with self._tile_lock(tid):
            with self._tm_sample_lock:
                self._tm_sample_n += 1
                sample = (self._tm_sample_n % _TM_SAMPLE_EVERY) == 0
            t_open = time.monotonic() if sample else 0.0
            writer = self._get_tile_writer(tid)
            if sample:
                t_write = time.monotonic()
            write_chunks_fast(
                writer, data_chunks, self.output_format, int_bounds=int_bounds
            )
            if sample:
                with self._tm_sample_lock:
                    self._tm_sample_open_s += t_write - t_open
                    self._tm_sample_write_s += time.monotonic() - t_write

    def _write_tile_once(
        self,
        tid: int,
        data_chunks: list[np.ndarray],
        int_bounds: tuple[int, int, int, int, int, int] | None = None,
        scaled_bounds: tuple[float, float, float, float, float, float] | None = None,
    ) -> None:
        """Write an entire spilled tile in one open/write/close cycle."""
        out_path = self._tile_output_path(tid)
        with self._tm_sample_lock:
            self._tm_sample_n += 1
            sample = (self._tm_sample_n % _TM_SAMPLE_EVERY) == 0
        t_open = time.monotonic() if sample else 0.0
        writer = laspy.open(
            str(out_path),
            mode="w",
            header=self._get_tile_header_template(),
            laz_backend=self._backend,
        )
        t_write = time.monotonic() if sample else 0.0
        try:
            write_chunks_fast(
                writer,
                data_chunks,
                self.output_format,
                int_bounds=int_bounds,
                scaled_bounds=scaled_bounds,
            )
        finally:
            t_close0 = time.monotonic()
            writer.close()
            close_dt = time.monotonic() - t_close0
            with self._tm_sample_lock:
                self._tm_close_s += close_dt
                if sample:
                    self._tm_sample_open_s += t_write - t_open
                    self._tm_sample_write_s += t_close0 - t_write

    def _async_write_laz(self, tid: int, mem_buf: dict, io_futures: list) -> None:
        chunks = mem_buf[tid]
        mem_buf[tid] = []
        raw_bounds = self._tile_pending_bounds.pop(tid, None)
        int_bounds = tuple(raw_bounds) if raw_bounds is not None else None
        t0 = time.monotonic()
        self._io_semaphore.acquire()
        self._tm_io_stall_s += time.monotonic() - t0
        self._tm_flushes += 1
        executor = self._ensure_io_executor()
        try:
            future = executor.submit(
                self._write_points_to_tile, tid, chunks, int_bounds
            )
        except Exception:
            self._io_semaphore.release()
            raise
        io_futures.append(future)
        future.add_done_callback(lambda _f: self._io_semaphore.release())

    @staticmethod
    def _prune_completed_futures(io_futures: list) -> None:
        """Drop finished write futures and raise immediately on I/O failures."""
        remaining = []
        first_error = None
        for future in io_futures:
            if future.done():
                try:
                    future.result()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                    else:
                        logger.warning(f"[Tiler] async write failed: {exc}")
            else:
                remaining.append(future)
        io_futures[:] = remaining
        if first_error is not None:
            raise first_error

    def _drain_futures(self, io_futures: list):
        """Wait for every in-flight write and surface the first failure."""
        first_error = None
        for future in as_completed(io_futures):
            try:
                future.result()
            except Exception as e:
                if first_error is None:
                    first_error = e
                else:
                    logger.warning(f"[Tiler] async write failed: {e}")
        io_futures.clear()
        return first_error

    def _close_all_writers(self) -> None:
        """Close every open writer. Idempotent; never raises.

        Snapshot under the registry lock, then close each writer under its
        tile lock, so a still-running write cannot be interrupted.
        """
        with self._writers_lock:
            snapshot = list(self._tile_writers.items())
            self._tile_writers.clear()
        for tid, writer in snapshot:
            self._close_writer(tid, writer)

    # ------------------------------------------------------------------
    # Processing.
    # ------------------------------------------------------------------

    def _read_grid(self) -> dict:
        """Open the source, resolve the base grid, and seed dimension ranges."""
        with laspy.open(
            str(self.source_path), laz_backend=self._backend
        ) as reader:
            header = reader.header
            self._source_header = header
            _require_no_waveform(header, self.source_path)
            self._is_copc = _has_copc_vlr(list(header.vlrs))
            if self._is_copc:
                # Span seekers are unusable on COPC (zero-filled reads);
                # fall back to the sequential chunk iterator below.
                self._use_parallel_decode = False
                logger.info(
                    "[Tiler] COPC source: serial decode (seek unsupported)"
                )
            hdr_x0, hdr_y0 = float(header.mins[0]), float(header.mins[1])
            hdr_x1, hdr_y1 = float(header.maxs[0]), float(header.maxs[1])
            src_bounds = (
                (hdr_x0, hdr_y0, hdr_x1, hdr_y1)
                if (
                    int(header.point_count) > 0
                    and math.isfinite(hdr_x0)
                    and math.isfinite(hdr_y0)
                    and math.isfinite(hdr_x1)
                    and math.isfinite(hdr_y1)
                    and hdr_x1 >= hdr_x0
                    and hdr_y1 >= hdr_y0
                )
                else None
            )
            raw_scales = tuple(float(s) for s in header.scales[:3])
            raw_offsets = tuple(float(o) for o in header.offsets[:3])
            pos_src = (
                len(raw_scales) == 3
                and len(raw_offsets) == 3
                and all(s > 0.0 for s in raw_scales)
            )
            src_crs_text = _crs_from_rasterio(header) or ""
            plan = plan_metric_crs(
                src_crs_text,
                src_bounds,
                mode=getattr(self, "reproject_mode", CRS_MODE_AUTO_UTM),
                custom_crs=getattr(self, "target_crs", ""),
                strict=True,
            )
            self._reproject_plan = plan
            if plan.active and plan.target_bounds is not None and pos_src:
                self._reproject_active = True
                self._effective_reproject_crs = plan.target_crs
                self._src_scales = raw_scales
                self._src_offsets = raw_offsets
                tx0, ty0, tx1, ty1 = plan.target_bounds
                pad = (
                    0.0
                    if plan.target_is_geographic
                    else min(25.0, max(1.0, 0.002 * max(tx1 - tx0, ty1 - ty0)))
                )
                x_min, y_min, x_max, y_max = (
                    tx0 - pad,
                    ty0 - pad,
                    tx1 + pad,
                    ty1 + pad,
                )
                self._target_scales, self._target_offsets = (
                    compute_target_scales_offsets(
                        raw_scales,
                        raw_offsets,
                        (x_min, y_min, x_max, y_max),
                        src_is_geographic=plan.source_is_geographic,
                        target_is_geographic=plan.target_is_geographic,
                    )
                )
                if plan.reason == "web_mercator":
                    msg = (
                        f"Reprojecting on the fly: {plan.source_crs} → "
                        f"{plan.target_crs} ({plan.area_scale:.2f}× area "
                        "distortion eliminated)"
                    )
                else:
                    msg = (
                        f"Reprojecting on the fly: {plan.source_crs} → "
                        f"{plan.target_crs}"
                    )
                logger.info("[Tiler] %s", msg)
                self._emit_status(msg)
            else:
                self._reproject_active = False
                self._effective_reproject_crs = ""
                self._src_scales = None
                self._src_offsets = None
                self._target_scales = None
                self._target_offsets = None
                x_min, y_min, x_max, y_max = hdr_x0, hdr_y0, hdr_x1, hdr_y1
                if plan.reason == "multi_zone":
                    msg = (
                        "Auto UTM skipped: source spans multiple UTM zones "
                        f"({plan.lon_span_deg:.1f}°); keeping {plan.source_crs}"
                    )
                    logger.warning("[Tiler] %s", msg)
                    self._emit_status(msg)
                elif plan.reason == "polar":
                    msg = (
                        "Auto UTM skipped: latitude outside UTM limits; "
                        f"keeping {plan.source_crs}"
                    )
                    logger.warning("[Tiler] %s", msg)
                    self._emit_status(msg)

            cols = max(1, math.ceil((x_max - x_min) / self.tile_size))
            rows = max(1, math.ceil((y_max - y_min) / self.tile_size))
            self._grid_cols = cols
            self._dim_ranges: dict[str, list[float]] = {
                d.name: [np.inf, np.negative(np.inf)]
                for d in header.point_format.dimensions
            }
            self._buffer_flush = int(
                max(1, min(self.buffer_flush_size, self.max_points))
                if self.max_points > 0
                else self.buffer_flush_size
            )
            return {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "cols": cols,
                "rows": rows,
                "tile_size": float(self.tile_size),
            }

    def _file_spans(self) -> list[tuple[int, int]]:
        """Contiguous point spans over the source (chunk_size each)."""
        total = int(self._source_header.point_count)
        return [
            (start, min(self.chunk_size, total - start))
            for start in range(0, total, self.chunk_size)
        ]

    def _decode_span(self, start: int, count: int):
        """Read + decode a contiguous span with an independent reader.

        Each span uses its own ``laspy.open``/laz decoder state, so spans can
        be decoded concurrently from worker threads without sharing readers.
        """
        with laspy.open(
            str(self.source_path), laz_backend=self._backend
        ) as reader:
            reader.seek(start)
            return reader.read_points(count)

    def _open_source_reader(self, decompression_selection=None):
        """Open the source file with optional selective LAZ field decompression."""
        if (
            decompression_selection is not None
            and not self._is_copc
            and self.source_path.suffix.lower() != ".las"
        ):
            try:
                return laspy.open(
                    str(self.source_path),
                    laz_backend=self._backend,
                    decompression_selection=decompression_selection,
                )
            except (TypeError, laspy.LaspyException):
                pass
        return laspy.open(str(self.source_path), laz_backend=self._backend)

    def _iter_chunks(self, cancel_flag=None, decompression_selection=None):
        """Yield decoded point records in exact file order.

        With ``LazrsParallel``, COPC, ``.las``, or serial mode, uses a single
        sequential ``chunk_iterator`` so Rust Rayon decodes across cores without
        repeated file opens or seeks. Falls back to the bounded span-seek pool
        only on non-parallel LAZ backends.
        """
        spans = self._file_spans()
        is_las = self.source_path.suffix.lower() == ".las"
        use_stream = (
            self._backend == laspy.LazBackend.LazrsParallel
            or self._is_copc
            or is_las
            or not self._use_parallel_decode
            or self._decode_workers <= 1
            or len(spans) <= 1
        )
        if use_stream:
            with self._open_source_reader(decompression_selection) as reader:
                for chunk in reader.chunk_iterator(self.chunk_size):
                    if cancel_flag is not None and cancel_flag():
                        return
                    yield chunk
            return

        window = min(self._decode_window, len(spans))
        with ThreadPoolExecutor(max_workers=self._decode_workers) as ex:
            futures: dict = {}
            ready: dict = {}
            submitted = 0
            yielded = 0
            while yielded < len(spans):
                if cancel_flag is not None and cancel_flag():
                    break
                while len(futures) < window and submitted < len(spans):
                    start, count = spans[submitted]
                    futures[ex.submit(self._decode_span, start, count)] = (
                        submitted
                    )
                    submitted += 1
                if not futures:
                    break
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for fut in list(done):
                    ready[futures.pop(fut)] = fut.result()
                while yielded in ready:
                    yield ready.pop(yielded)
                    yielded += 1
            # Generator close (e.g. the caller cancelled mid-pass) lets the
            # executor finish only the already submitted (finite) spans.

    def _reset_telemetry(self) -> None:
        """Zero the phase-0 throughput counters (diagnostic only)."""
        self._tm_evictions = 0
        self._tm_reopens = 0
        self._tm_flushes = 0
        self._tm_flush_scan_total = 0
        self._tm_flush_scan_max = 0
        self._tm_io_stall_s = 0.0
        self._tm_chunks = 0
        self._tm_log_next = 0
        self._tm_log_t0 = 0.0
        self._tm_log_last_pts = 0
        self._tm_log_last_t = 0.0
        self._tm_sample_n = 0
        self._tm_sample_open_s = 0.0
        self._tm_sample_write_s = 0.0
        self._tm_close_s = 0.0

    def _telemetry_snapshot(self) -> dict:
        """Current counters as a manifest-safe dict (rounded floats)."""
        sample_open_s, sample_write_s, close_s = self._sample_means()
        with self._tm_sample_lock:
            sample_n = int(self._tm_sample_n)
        return {
            "writer_evictions": int(self._tm_evictions),
            "writer_reopens": int(self._tm_reopens),
            "flush_count": int(self._tm_flushes),
            "flush_scan_total": int(self._tm_flush_scan_total),
            "flush_scan_max": int(self._tm_flush_scan_max),
            "io_stall_s": round(float(self._tm_io_stall_s), 3),
            "chunks": int(self._tm_chunks),
            "sample_n": sample_n,
            "sample_open_s": round(float(sample_open_s), 3),
            "sample_write_s": round(float(sample_write_s), 3),
            "close_s": round(float(close_s), 3),
            "merged_supertiles": len(self._merge_supers),
        }

    def _sample_means(self) -> tuple[float, float, float]:
        """Single locked read of the sampled open/write/close accumulators."""
        with self._tm_sample_lock:
            return (
                float(self._tm_sample_open_s),
                float(self._tm_sample_write_s),
                float(self._tm_close_s),
            )

    def _log_throughput(self, processed_pts: int, total_pts: int) -> None:
        """INFO progress legs (overall + since last leg) for huge files.

        Cheap (bounded line count per run): lets an operator watch whether
        throughput holds or collapses mid-file instead of guessing from a
        frozen percent counter. Percent milestones alone spread apart in
        time exactly when the run slows down, so legs also fire on a fixed
        cadence. Every leg is appended to ``tiling_telemetry.jsonl`` next
        to the tiles (crash-safe open/append/close): killing or cancelling
        the run keeps the legs recorded so far — no manual note-taking.
        """
        if total_pts <= 0:
            return
        now = time.monotonic()
        if self._tm_log_t0 <= 0.0:
            self._tm_log_t0 = now
            self._tm_log_last_t = now
            self._tm_log_next = max(total_pts // 10, 1)
            try:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                leg_path = self.output_dir / "tiling_telemetry.jsonl"
                if leg_path.is_file():
                    leg_path.unlink()
            except OSError:
                pass
        pct = 100.0 * processed_pts / total_pts
        due = (
            (now - self._tm_log_last_t) >= _TILING_LEG_SECONDS
            or processed_pts >= self._tm_log_next
            or processed_pts >= total_pts
        )
        if not due:
            return
        overall = processed_pts / max(now - self._tm_log_t0, 1e-9)
        leg_pts = processed_pts - self._tm_log_last_pts
        leg = leg_pts / max(now - self._tm_log_last_t, 1e-9)
        logger.info(
            "[Tiler] %s/%s pts (%.0f%%) — %.1fM pts/s overall, "
            "%.1fM pts/s this leg",
            f"{processed_pts:,}",
            f"{total_pts:,}",
            pct,
            overall / 1e6,
            leg / 1e6,
        )
        sample_open_s, sample_write_s, close_s = self._sample_means()
        self._append_leg({
            "src": self.tag or "",
            "t_s": round(now - self._tm_log_t0, 1),
            "points": int(processed_pts),
            "total": int(total_pts),
            "pct": round(pct, 2),
            "overall_m_pts_s": round(overall / 1e6, 3),
            "leg_m_pts_s": round(leg / 1e6, 3),
            "tiles": len(self._tile_counts),
            "evictions": int(self._tm_evictions),
            "reopens": int(self._tm_reopens),
            "flushes": int(self._tm_flushes),
            "io_stall_s": round(float(self._tm_io_stall_s), 3),
            "sample_open_s": round(float(sample_open_s), 3),
            "sample_write_s": round(float(sample_write_s), 3),
            "close_s": round(float(close_s), 3),
        })
        self._tm_log_last_pts = processed_pts
        self._tm_log_last_t = now
        self._tm_log_next = processed_pts + max(total_pts // 10, 1)

    def _append_leg(self, record: dict) -> None:
        """Append one JSONL diagnostic leg (crash-safe: open/append/close).

        A killed or cancelled run keeps every leg recorded so far, so the
        slowdown is diagnosable without re-running to completion.
        """
        try:
            with (self.output_dir / "tiling_telemetry.jsonl").open(
                "a",
                encoding="utf-8",
            ) as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            pass

    def _process(self, cancel_flag=None) -> TilingResult:
        grid = self._read_grid()
        self._aborted = False
        self._wrote_output_dir = False
        self._reset_telemetry()
        self._merge_on = int(self.merge_floor) > 0
        self._merge_base_counts = {}
        self._merge_map = None
        self._merge_supers = {}

        levels = None
        if self.max_points > 0:
            levels = self._density_pass(grid, cancel_flag)
            if levels is None or (cancel_flag is not None and cancel_flag()):
                self._aborted = True
        if not self._aborted and (cancel_flag is not None and cancel_flag()):
            self._aborted = True
        if not self._aborted:
            self._plan_merge(grid, levels, cancel_flag)
        if not self._aborted and (cancel_flag is not None and cancel_flag()):
            self._aborted = True
        if not self._aborted:
            self._clean_stale_tiles()
            self._assign_pass(grid, levels, cancel_flag)
        return self._finalize(grid, cancel_flag)

    # -- Pass A: density histogram and subdivision levels -----------------

    def _scales_and_offsets(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], bool]:
        if (
            getattr(self, "_reproject_active", False)
            and self._target_scales is not None
            and self._target_offsets is not None
        ):
            return self._target_scales, self._target_offsets, True
        if self._source_header is None:
            return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), False
        scales = tuple(float(s) for s in self._source_header.scales[:3])
        offsets = tuple(float(o) for o in self._source_header.offsets[:3])
        pos_scales = (
            len(scales) == 3
            and len(offsets) == 3
            and all(s > 0.0 for s in scales)
        )
        if not pos_scales:
            return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), False
        return scales, offsets, True

    def _prepare_chunk_raw(self, chunk, route_pool) -> np.ndarray:
        """Return ``chunk.array`` as ndarray, reprojecting XY in-place when active."""
        raw_array = np.asarray(chunk.array)
        if (
            getattr(self, "_reproject_active", False)
            and self._reproject_plan is not None
            and self._src_scales is not None
            and self._src_offsets is not None
            and self._target_scales is not None
            and self._target_offsets is not None
        ):
            return reproject_raw_chunk_xy(
                raw_array,
                self._src_scales,
                self._src_offsets,
                self._target_scales,
                self._target_offsets,
                self._reproject_plan.source_crs,
                self._reproject_plan.target_crs,
                pool=route_pool,
            )
        return raw_array

    def _chunk_xy_floats(
        self,
        chunk,
        raw_array: np.ndarray,
        scales: tuple[float, float, float],
        offsets: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Float64 X/Y arrays matching active CRS (reprojected or source)."""
        if getattr(self, "_reproject_active", False):
            x = raw_array["X"].astype(np.float64) * scales[0] + offsets[0]
            y = raw_array["Y"].astype(np.float64) * scales[1] + offsets[1]
            return x, y
        return np.asarray(chunk.x), np.asarray(chunk.y)

    def _update_fallback_dim_ranges(
        self, chunk, dim_names: tuple[str, ...]
    ) -> None:
        for name in dim_names:
            try:
                arr = np.asarray(getattr(chunk, name.lower()))
            except AttributeError:
                continue
            if arr.dtype.kind in "iuf" and arr.size:
                rng = self._dim_ranges.get(name)
                if rng is None:
                    continue
                cmin, cmax = float(arr.min()), float(arr.max())
                if cmin < rng[0]:
                    rng[0] = cmin
                if cmax > rng[1]:
                    rng[1] = cmax

    def _update_xyz_dim_ranges_int(
        self,
        xyz_mm: tuple[int, int, int, int, int, int],
        scales: tuple[float, float, float],
        offsets: tuple[float, float, float],
    ) -> None:
        x0, y0, z0, x1, y1, z1 = xyz_mm
        sx, sy, sz = scales
        ox, oy, oz = offsets
        for name, lo, hi in (
            ("X", (x0 * sx) + ox, (x1 * sx) + ox),
            ("Y", (y0 * sy) + oy, (y1 * sy) + oy),
            ("Z", (z0 * sz) + oz, (z1 * sz) + oz),
        ):
            rng = self._dim_ranges.get(name)
            if rng is not None:
                if lo < rng[0]:
                    rng[0] = lo
                if hi > rng[1]:
                    rng[1] = hi

    def _density_pass(
        self, grid: dict, cancel_flag
    ) -> np.ndarray | None:
        """Stream the source once, counting per-sub-cell densities.

        Returns a per-base-tile subdivision level array (``int8``) or None on
        cancellation. Levels are the smallest ``k <= K`` whose sub-tiles all
        fit under ``max_points_per_tile * CAP_SLACK``.
        """
        cols = grid["cols"]
        rows = grid["rows"]
        T = self.tile_size
        x_min, y_min = grid["x_min"], grid["y_min"]

        K = MAX_SUB_DIV
        while cols * rows * (1 << (2 * K)) > SUB_HIST_LIMIT and K > 0:
            K -= 1
        fine = 1 << K
        grid["K"] = K
        hist = np.zeros(cols * rows * fine * fine, dtype=np.int32)

        scales, offsets, pos_scales = self._scales_and_offsets()
        route_pool = self._ensure_route_executor()
        stats_plan: ChunkStatsPlan | None = None
        stats_acc: ChunkStatsAccumulator | None = None
        processed_pts = 0
        total_pts = int(self._source_header.point_count)
        t_pass0 = time.monotonic()
        pass_state = [-1, t_pass0, t_pass0, 0]

        for chunk in self._iter_chunks(cancel_flag):
            if cancel_flag is not None and cancel_flag():
                return None
            raw_array = self._prepare_chunk_raw(chunk, route_pool)
            names = set(raw_array.dtype.names or ())
            if pos_scales and {"X", "Y", "Z"} <= names:
                if stats_plan is None:
                    stats_plan = build_stats_plan(
                        self._source_header.point_format,
                        raw_array.dtype,
                        collect_dim_ranges=True,
                    )
                    stats_acc = ChunkStatsAccumulator(stats_plan.pdrf)
                slice_stats, xyz_mm = count_chunk_density_parallel(
                    raw_array,
                    grid,
                    self.buffer_m,
                    scales,
                    offsets,
                    K,
                    self._merge_on,
                    stats_plan,
                    route_pool,
                    hist,
                    self._merge_base_counts,
                )
                for st in slice_stats:
                    if st is not None:
                        stats_acc.merge(st)
                if xyz_mm is not None:
                    self._update_xyz_dim_ranges_int(xyz_mm, scales, offsets)
                if stats_plan.fallback_dims:
                    self._update_fallback_dim_ranges(
                        chunk, stats_plan.fallback_dims
                    )
            else:
                x, y = self._chunk_xy_floats(chunk, raw_array, scales, offsets)
                for name in self._dim_ranges:
                    if name == "X":
                        arr = x
                    elif name == "Y":
                        arr = y
                    else:
                        try:
                            arr = np.asarray(getattr(chunk, name.lower()))
                        except AttributeError:
                            continue
                    if arr.dtype.kind in "iuf" and arr.size:
                        rng = self._dim_ranges[name]
                        cmin, cmax = float(arr.min()), float(arr.max())
                        if cmin < rng[0]:
                            rng[0] = cmin
                        if cmax > rng[1]:
                            rng[1] = cmax

                c_lo = np.floor((x - x_min - self.buffer_m) / T).astype(np.int64).clip(0, cols - 1)
                c_hi = np.floor((x - x_min + self.buffer_m) / T).astype(np.int64).clip(0, cols - 1)
                r_lo = np.floor((y - y_min - self.buffer_m) / T).astype(np.int64).clip(0, rows - 1)
                r_hi = np.floor((y - y_min + self.buffer_m) / T).astype(np.int64).clip(0, rows - 1)

                for dc in range(2):
                    for dr in range(2):
                        mask = (c_lo + dc <= c_hi) & (r_lo + dr <= r_hi)
                        if not mask.any():
                            continue
                        base = (r_lo[mask] + dr) * cols + (c_lo[mask] + dc)
                        if K:
                            local_x = x[mask] - (x_min + (c_lo[mask] + dc) * T)
                            local_y = y[mask] - (y_min + (r_lo[mask] + dr) * T)
                            cell = T / fine
                            sc = np.floor((local_x + self.buffer_m) / cell).astype(np.int64)
                            sr = np.floor((local_y + self.buffer_m) / cell).astype(np.int64)
                            np.clip(sc, 0, fine - 1, out=sc)
                            np.clip(sr, 0, fine - 1, out=sr)
                        else:
                            sc = np.zeros(base.shape, dtype=np.int64)
                            sr = np.zeros(base.shape, dtype=np.int64)
                        flat = (base * fine + sr) * fine + sc
                        vals, counts = np.unique(flat, return_counts=True)
                        hist[vals] += counts
                        if self._merge_on:
                            for bv, bc in zip(*np.unique(
                                np.asarray(base), return_counts=True
                            ), strict=True):
                                key = int(bv)
                                self._merge_base_counts[key] = (
                                    self._merge_base_counts.get(key, 0)
                                    + int(bc)
                                )

            processed_pts += len(chunk)
            self._report_pass_progress(
                "Analyzing point density", processed_pts, total_pts, pass_state
            )

        if cancel_flag is not None and cancel_flag():
            return None

        if stats_acc is not None:
            stats_acc.finalize((), (), self._dim_ranges, update_dim_ranges=True)

        fine_h = hist.reshape(cols * rows, fine, fine)
        num_base = cols * rows
        levels_out = np.full(num_base, K, dtype=np.int8)
        thr = max(int(self.max_points * CAP_SLACK), 1)
        for k in range(K + 1):
            side = fine >> k  # level-k tile spans this many fine cells
            groups = fine // side
            tall = fine_h.reshape(num_base, groups, side, groups, side)
            tile_count = tall.sum(axis=(2, 4))  # (num_base, groups, groups)
            best = tile_count.max(axis=(1, 2))
            take = best <= thr
            if take.any():
                candidate = np.where(take, np.array(k, dtype=np.int8), levels_out)
                levels_out = np.minimum(levels_out, candidate)
        self._sub_levels = {int(i): int(v) for i, v in enumerate(levels_out)}
        return levels_out

    # -- Sparse-merge planning ------------------------------------------------

    def _counting_pass(
        self, grid: dict, cancel_flag=None
    ) -> dict[int, int] | None:
        """Stream once counting buffer-expanded points per base tile.

        Sparse-dict based (only touched bases): bounded by the nonempty
        count, never by grid size. Feeds the sparse-merge map when the
        density pass did not run (no subdivision cap). Returns None on
        cancellation. Progress reports on the same point scale as the
        other passes so the percent counter advances monotonically.
        """
        cols = grid["cols"]
        rows = grid["rows"]
        T = grid["tile_size"]
        x_min, y_min = grid["x_min"], grid["y_min"]
        total_pts = int(self._source_header.point_count)
        processed_pts = 0
        counts: dict[int, int] = {}
        scales, offsets, pos_scales = self._scales_and_offsets()
        route_pool = self._ensure_route_executor()
        xy_sel = (
            getattr(laspy.DecompressionSelection, "XY_RETURNS_CHANNEL", None)
            if (hasattr(laspy, "DecompressionSelection") and not self._is_copc)
            else None
        )
        t_pass0 = time.monotonic()
        pass_state = [-1, t_pass0, t_pass0, 0]
        for chunk in self._iter_chunks(cancel_flag, decompression_selection=xy_sel):
            if cancel_flag is not None and cancel_flag():
                return None
            raw_array = self._prepare_chunk_raw(chunk, route_pool)
            names = set(raw_array.dtype.names or ())
            if pos_scales and {"X", "Y"} <= names:
                count_chunk_bases_parallel(
                    raw_array,
                    grid,
                    self.buffer_m,
                    scales,
                    offsets,
                    route_pool,
                    counts,
                )
            else:
                x, y = self._chunk_xy_floats(chunk, raw_array, scales, offsets)
                c_lo = np.floor((x - x_min - self.buffer_m) / T).astype(
                    np.int64).clip(0, cols - 1)
                c_hi = np.floor((x - x_min + self.buffer_m) / T).astype(
                    np.int64).clip(0, cols - 1)
                r_lo = np.floor((y - y_min - self.buffer_m) / T).astype(
                    np.int64).clip(0, rows - 1)
                r_hi = np.floor((y - y_min + self.buffer_m) / T).astype(
                    np.int64).clip(0, rows - 1)
                for dc in range(2):
                    for dr in range(2):
                        mask = (c_lo + dc <= c_hi) & (r_lo + dr <= r_hi)
                        if not mask.any():
                            continue
                        base = (r_lo[mask] + dr) * cols + (c_lo[mask] + dc)
                        for bv, bc in zip(
                            *np.unique(base, return_counts=True), strict=True
                        ):
                            key = int(bv)
                            counts[key] = counts.get(key, 0) + int(bc)
            processed_pts += len(chunk)
            self._report_pass_progress(
                "Counting sparse tiles", processed_pts, total_pts, pass_state
            )
        return counts

    def _plan_merge(self, grid, levels, cancel_flag) -> None:
        """Build the sparse-merge routing map (no-op unless enabled).

        Counts ride the density pass when subdividing, else come from a
        light counting pass (+1 streaming read, documented cost).
        Subdivided bases lock their ancestors. Sets ``_merge_map``
        (base -> origin, identity for unmapped) and ``_merge_supers``
        (origin -> block meta with negative super tid).
        """
        self._merge_map = None
        self._merge_supers = {}
        if not self._merge_on:
            return
        cols = grid["cols"]
        rows = grid["rows"]
        if levels is not None:
            base_counts = dict(self._merge_base_counts)
            subdivided = {
                b for b, level in self._sub_levels.items() if level > 0
            }
        else:
            base_counts = self._counting_pass(grid, cancel_flag)
            if base_counts is None:
                self._aborted = True
                return
            subdivided = set()
        self._emit_status(
            f"Planning sparse-tile merge ({len(base_counts):,} base tiles)..."
        )
        super_of, blocks = plan_sparse_merge(
            base_counts, subdivided, cols=cols, rows=rows,
            floor=int(self.merge_floor),
        )
        self._merge_map = super_of
        for origin, block in blocks.items():
            self._merge_supers[origin] = {
                "span": block["span"],
                "points": block["points"],
                "super_tid": -(origin + 1),
            }
        final_count = len(set(super_of.values()))
        self._emit_status(
            f"Sparse merge planned: {len(base_counts):,} base tiles → "
            f"{final_count:,} tiles ({len(blocks):,} supertiles)"
        )

    # -- Pass B: assignment ----------------------------------------------

    def _census_chunk_qa(self, chunk) -> None:
        """Accumulate QA flag and density histograms for a source chunk."""
        if self._flag_dims:
            try:
                for _d in self._flag_dims:
                    self._flag_counts[_d] = self._flag_counts.get(_d, 0) + int(
                        np.asarray(getattr(chunk, _d)).sum()
                    )
            except (AttributeError, TypeError, ValueError) as exc:
                logger.debug("QA flag census skipped: %s", exc)
        if self._density_dims:
            try:
                if "classification" in self._density_dims:
                    cls_arr = np.asarray(chunk.classification)
                    if cls_arr.size:
                        can_bincount = (
                            cls_arr.dtype.kind == "u"
                            or (cls_arr.dtype.kind == "i" and int(cls_arr.min()) >= 0)
                        ) and int(cls_arr.max()) <= 255
                        if can_bincount:
                            counts = np.bincount(cls_arr)
                            pairs = (
                                (int(_k), int(counts[_k]))
                                for _k in np.flatnonzero(counts).tolist()
                            )
                        else:
                            pairs = zip(*np.unique(cls_arr, return_counts=True), strict=True)
                        for _k, _v in pairs:
                            _kk = str(int(_k))
                            self._density_class[_kk] = (
                                self._density_class.get(_kk, 0) + int(_v)
                            )
                if "return_number" in self._density_dims:
                    _rn = np.asarray(chunk.return_number)
                    if _rn.size:
                        if _rn.dtype.kind == "u" or (
                            _rn.dtype.kind == "i" and int(_rn.min()) >= 0
                        ):
                            counts = np.bincount(
                                np.minimum(_rn, 15), minlength=16
                            )
                            self._density_first += int(counts[1])
                            for _k in np.flatnonzero(counts).tolist():
                                _kk = str(int(_k))
                                self._density_returns[_kk] = (
                                    self._density_returns.get(_kk, 0)
                                    + int(counts[_k])
                                )
                        else:
                            self._density_first += int((_rn == 1).sum())
                            for _k, _v in zip(
                                *np.unique(np.minimum(_rn, 15), return_counts=True),
                                strict=True,
                            ):
                                _kk = str(int(_k))
                                self._density_returns[_kk] = (
                                    self._density_returns.get(_kk, 0) + int(_v)
                                )
            except (AttributeError, TypeError, ValueError) as exc:
                logger.debug("Density census skipped: %s", exc)

    def _update_chunk_dim_ranges(
        self,
        chunk,
        *,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        z: np.ndarray | None = None,
    ) -> None:
        """Update min/max dimension ranges during single-pass tiling."""
        if self._subdivided:
            return
        precomputed = {"X": x, "Y": y, "Z": z}
        for name in self._dim_ranges:
            arr = precomputed.get(name)
            if arr is None:
                try:
                    col = getattr(chunk, name.lower())
                except AttributeError:
                    continue
                arr = np.asarray(col)
            if arr.dtype.kind in "iuf" and arr.size:
                rng = self._dim_ranges[name]
                cmin, cmax = float(arr.min()), float(arr.max())
                if cmin < rng[0]:
                    rng[0] = cmin
                if cmax > rng[1]:
                    rng[1] = cmax

    def _assign_chunk_tile_groups(
        self, x, y, grid: dict, levels_arr, array_api, xp
    ) -> tuple[np.ndarray, list[np.ndarray]] | None:
        """Compute sorted unique tile IDs and point index groups for a chunk."""
        cols = grid["cols"]
        rows = grid["rows"]
        T = grid["tile_size"]
        x_min, y_min = grid["x_min"], grid["y_min"]

        c_lo = array_api.floor((x - x_min - self.buffer_m) / T).astype(np.int32).clip(0, cols - 1)
        c_hi = array_api.floor((x - x_min + self.buffer_m) / T).astype(np.int32).clip(0, cols - 1)
        r_lo = array_api.floor((y - y_min - self.buffer_m) / T).astype(np.int32).clip(0, rows - 1)
        r_hi = array_api.floor((y - y_min + self.buffer_m) / T).astype(np.int32).clip(0, rows - 1)

        all_tids_list: list[np.ndarray] = []
        all_pids_list: list[np.ndarray] = []
        for dc in range(2):
            for dr in range(2):
                mask = (c_lo + dc <= c_hi) & (r_lo + dr <= r_hi)
                if not bool(array_api.any(mask)):
                    continue
                pids = array_api.flatnonzero(mask)
                if self._subdivided:
                    base = (r_lo[mask] + dr) * cols + (c_lo[mask] + dc)
                    lvl = levels_arr[base]
                    if (lvl > 0).any():
                        step = np.left_shift(
                            np.ones_like(lvl, dtype=np.int64), lvl.astype(np.int64)
                        )
                        local_x = x[mask] - (x_min + (c_lo[mask] + dc) * T)
                        local_y = y[mask] - (y_min + (r_lo[mask] + dr) * T)
                        cell = T / step
                        sc = np.floor((local_x + self.buffer_m) / cell).astype(np.int64)
                        sr = np.floor((local_y + self.buffer_m) / cell).astype(np.int64)
                        np.clip(sc, 0, step - 1, out=sc)
                        np.clip(sr, 0, step - 1, out=sr)
                        sub_idx = sr * step + sc
                        tids = base.astype(np.int64) * 256 + sub_idx
                    else:
                        tids = base.astype(np.int64) * 256
                else:
                    tids = (r_lo[mask] + dr) * cols + (c_lo[mask] + dc)
                all_tids_list.append(tids)
                all_pids_list.append(pids)

        if not all_tids_list:
            return None

        all_tids = array_api.concatenate(all_tids_list).astype(
            np.int64 if self._subdivided else np.int32
        )
        all_pids = array_api.concatenate(all_pids_list)

        order = array_api.argsort(all_tids, kind="stable")
        sorted_tids = all_tids[order]
        sorted_pids = all_pids[order]
        split_at = array_api.flatnonzero(sorted_tids[1:] != sorted_tids[:-1]) + 1
        groups = array_api.split(sorted_pids, split_at)
        first_index = array_api.asarray([0], dtype=split_at.dtype)
        u_tids = sorted_tids[array_api.concatenate((first_index, split_at))]
        if xp is not None and not self._subdivided:
            groups = [xp.asnumpy(group) for group in groups]
            u_tids = xp.asnumpy(u_tids)
        return u_tids, groups

    def _remap_sparse_merge_groups(
        self, u_tids: np.ndarray, groups: list[np.ndarray]
    ) -> list[tuple[int, np.ndarray]]:
        """Remap base tile groups into sparse-merged super buckets when enabled."""
        if self._merge_map is None:
            return list(zip(u_tids, groups, strict=True))
        merge_map = self._merge_map
        merge_supers = self._merge_supers
        subdivided_mode = bool(self._subdivided)
        super_buckets: dict[int, list] = {}
        super_order: list[int] = []
        for tid_val, group in zip(u_tids, groups, strict=True):
            key = int(tid_val)
            if subdivided_mode:
                base, sub = divmod(key, 256)
                if sub == 0:
                    origin = merge_map.get(base, base)
                    info = merge_supers.get(origin)
                    if info is not None:
                        key = info["super_tid"]
            else:
                origin = merge_map.get(key, key)
                info = merge_supers.get(origin)
                if info is not None:
                    key = info["super_tid"]
            if key not in super_buckets:
                super_buckets[key] = []
                super_order.append(key)
            super_buckets[key].append(group)
        regrouped: list[tuple[int, np.ndarray]] = []
        for sup in super_order:
            parts = super_buckets[sup]
            if len(parts) == 1:
                regrouped.append((sup, parts[0]))
            else:
                regrouped.append((sup, np.unique(np.concatenate(parts))))
        return regrouped

    def _ensure_tile_registered(
        self,
        tid_i: int,
        cols: int,
        tile_mem_buffer: dict[int, list[np.ndarray]],
        tile_mem_counts: dict[int, int],
        tile_mem_bytes: dict[int, int],
    ) -> None:
        """Initialize buffers, stats, and TileIndex on first sight of tid_i."""
        if tid_i in tile_mem_buffer:
            return
        tile_mem_buffer[tid_i] = []
        tile_mem_counts[tid_i] = 0
        tile_mem_bytes[tid_i] = 0
        self._tile_stats[tid_i] = {
            "min": np.array([np.inf] * 3),
            "max": np.array([-np.inf] * 3),
        }
        self._tile_counts[tid_i] = 0
        if tid_i < 0:
            origin = -tid_i - 1
            info = self._merge_supers[origin]
            self._tid_index[tid_i] = TileIndex(
                origin % cols, origin // cols, self.tag, span=info["span"]
            )
        elif self._subdivided:
            base_tid = tid_i // 256
            sub_idx = tid_i % 256
            level_i = self._sub_levels.get(base_tid, 0)
            step = 1 << level_i
            srow, scol = divmod(sub_idx, step)
            self._tid_index[tid_i] = TileIndex(
                base_tid % cols,
                base_tid // cols,
                self.tag,
                sub_level=level_i,
                sub_row=srow,
                sub_col=scol,
            )
            self._nonempty_bases.add(base_tid)
        if self.tile_callback:
            index = self._tid_index.get(tid_i)
            if index is None:
                index = TileIndex(tid_i % cols, tid_i // cols, self.tag)
            self.tile_callback(str(index))

    def _ingest_routed_tile(
        self,
        tid_i: int,
        group_arr: np.ndarray,
        cols: int,
        tile_mem_buffer: dict[int, list[np.ndarray]],
        tile_mem_counts: dict[int, int],
        tile_mem_bytes: dict[int, int],
        pending: dict[int, None],
        int_bounds: tuple[int, int, int, int, int, int],
        scales: tuple[float, float, float],
        offsets: tuple[float, float, float],
    ) -> tuple[int, int]:
        """Append a routed tile slice and update counts, bounds, and stats."""
        self._ensure_tile_registered(
            tid_i, cols, tile_mem_buffer, tile_mem_counts, tile_mem_bytes
        )
        n_pts = int(len(group_arr))
        group_bytes = int(group_arr.nbytes)
        tile_mem_buffer[tid_i].append(group_arr)
        tile_mem_counts[tid_i] += n_pts
        self._tile_counts[tid_i] += n_pts
        tile_mem_bytes[tid_i] += group_bytes
        pending[tid_i] = None

        x0, y0, z0, x1, y1, z1 = int_bounds
        pb = self._tile_pending_bounds.get(tid_i)
        if pb is None:
            self._tile_pending_bounds[tid_i] = [x0, y0, z0, x1, y1, z1]
        else:
            if x0 < pb[0]:
                pb[0] = x0
            if y0 < pb[1]:
                pb[1] = y0
            if z0 < pb[2]:
                pb[2] = z0
            if x1 > pb[3]:
                pb[3] = x1
            if y1 > pb[4]:
                pb[4] = y1
            if z1 > pb[5]:
                pb[5] = z1

        sx, sy, sz = scales
        ox, oy, oz = offsets
        self._update_stats_minmax(
            self._tile_stats[tid_i],
            (x0 * sx) + ox,
            (y0 * sy) + oy,
            (z0 * sz) + oz,
            (x1 * sx) + ox,
            (y1 * sy) + oy,
            (z1 * sz) + oz,
        )
        return n_pts, group_bytes

    def _spill_routed_tile(
        self,
        tid_i: int,
        ga: np.ndarray,
        cols: int,
        tile_mem_buffer: dict[int, list[np.ndarray]],
        tile_mem_counts: dict[int, int],
        tile_mem_bytes: dict[int, int],
        pending: dict[int, None],
        bounds: tuple[int, int, int, int, int, int],
        scales: tuple[float, float, float],
        offsets: tuple[float, float, float],
        spill_mgr: RawSpillManager,
        buffered_total: int,
        buffered_bytes: int,
    ) -> tuple[int, int]:
        """Stream a routed slice directly to disk spill and release buffered RAM."""
        sx, sy, sz = scales
        ox, oy, oz = offsets
        self._ensure_tile_registered(
            tid_i, cols, tile_mem_buffer, tile_mem_counts, tile_mem_bytes
        )
        x0, y0, z0, x1, y1, z1 = bounds
        self._tile_counts[tid_i] += int(len(ga))
        self._update_stats_minmax(
            self._tile_stats[tid_i],
            (x0 * sx) + ox,
            (y0 * sy) + oy,
            (z0 * sz) + oz,
            (x1 * sx) + ox,
            (y1 * sy) + oy,
            (z1 * sz) + oz,
        )
        leftover = tile_mem_buffer[tid_i]
        if leftover:
            buffered_total -= tile_mem_counts[tid_i]
            buffered_bytes -= tile_mem_bytes[tid_i]
            tile_mem_counts[tid_i] = 0
            tile_mem_bytes[tid_i] = 0
            tile_mem_buffer[tid_i] = []
            pending.pop(tid_i, None)
            self._tile_pending_bounds.pop(tid_i, None)
            spill_mgr.spill_tile(tid_i, [*leftover, ga])
        else:
            spill_mgr.spill_tile(tid_i, [ga])
        self._tm_flushes += 1
        return buffered_total, buffered_bytes

    def _submit_write_once(
        self,
        tid: int,
        chunks: list[np.ndarray],
        int_bounds: tuple[int, int, int, int, int, int] | None,
        io_futures: list,
        *,
        scaled_bounds: tuple[float, float, float, float, float, float] | None = None,
    ) -> None:
        t0 = time.monotonic()
        self._io_semaphore.acquire()
        self._tm_io_stall_s += time.monotonic() - t0
        self._tm_flushes += 1
        executor = self._ensure_io_executor()
        try:
            future = executor.submit(
                self._write_tile_once, tid, chunks, int_bounds, scaled_bounds
            )
        except Exception:
            self._io_semaphore.release()
            raise
        io_futures.append(future)
        future.add_done_callback(lambda _f: self._io_semaphore.release())

    def _flush_ready_buffers(
        self,
        pending: dict[int, None],
        tile_mem_buffer: dict[int, list[np.ndarray]],
        tile_mem_counts: dict[int, int],
        tile_mem_bytes: dict[int, int],
        buffered_total: int,
        buffered_bytes: int,
        memory_budget_bytes: int,
        io_futures: list,
        *,
        direct_written_tids: set[int] | None = None,
        spill_mgr: RawSpillManager | None = None,
        estimated_raw_bytes: int = 0,
    ) -> tuple[int, int, RawSpillManager | None]:
        """Flush tiles exceeding per-tile threshold or global memory budget."""
        scan = len(pending)
        self._tm_flush_scan_total += scan
        if scan > self._tm_flush_scan_max:
            self._tm_flush_scan_max = scan
        for tid_i in list(pending):
            if spill_mgr is not None and (
                direct_written_tids is None or tid_i not in direct_written_tids
            ):
                continue
            count = tile_mem_counts[tid_i]
            if count >= self._buffer_flush:
                if direct_written_tids is not None:
                    direct_written_tids.add(tid_i)
                self._async_write_laz(tid_i, tile_mem_buffer, io_futures)
                buffered_total -= count
                buffered_bytes -= tile_mem_bytes[tid_i]
                tile_mem_counts[tid_i] = 0
                tile_mem_bytes[tid_i] = 0
                pending.pop(tid_i, None)

        effective_budget = memory_budget_bytes
        if buffered_bytes > 256 * 1024 * 1024 and memory_budget_bytes >= 256 * 1024 * 1024:
            try:
                avail = int(psutil.virtual_memory().available)
                # Only shed ~256 MiB under genuine critical OS RAM pressure (<1 GiB free);
                # clamping to avail - headroom on every chunk causes writer thrashing.
                if 0 < avail < 1_073_741_824:
                    effective_budget = min(
                        memory_budget_bytes,
                        max(256 * 1024 * 1024, buffered_bytes - 268_435_456),
                    )
            except (psutil.Error, OSError, AttributeError):
                pass

        if buffered_bytes > effective_budget and pending:
            if spill_mgr is None and RawSpillManager.can_activate(
                self.output_dir,
                self._writer_cap,
                len(tile_mem_buffer),
                estimated_raw_bytes,
            ):
                base_parts = (
                    SPILL_PARTITIONS_MAX
                    if estimated_raw_bytes > 8 * 1024**3
                    else SPILL_PARTITIONS_DEFAULT
                )
                num_parts = min(
                    base_parts, max(16, int(self._writer_cap) // 2)
                )
                spill_mgr = RawSpillManager(self.output_dir, num_parts=num_parts)
                logger.info(
                    "[Tiler] Activating %d-partition binary spill (%d tiles > 2*cap=%d)",
                    num_parts,
                    len(tile_mem_buffer),
                    self._writer_cap,
                )

            if spill_mgr is not None:
                # Drain all pending non-direct buckets to spill once so future
                # chunks stream directly without retaining tail RAM or re-sorting.
                for tid_big in list(pending):
                    if direct_written_tids and tid_big in direct_written_tids:
                        continue
                    count_big = tile_mem_counts[tid_big]
                    if count_big == 0:
                        pending.pop(tid_big, None)
                        continue
                    chunks = tile_mem_buffer[tid_big]
                    tile_mem_buffer[tid_big] = []
                    self._tile_pending_bounds.pop(tid_big, None)
                    spill_mgr.spill_tile(tid_big, chunks)
                    self._tm_flushes += 1
                    buffered_total -= count_big
                    buffered_bytes -= tile_mem_bytes[tid_big]
                    tile_mem_counts[tid_big] = 0
                    tile_mem_bytes[tid_big] = 0
                    pending.pop(tid_big, None)
                target = int(effective_budget * 0.50)
                if buffered_bytes > target and pending:
                    for tid_big in sorted(
                        pending, key=tile_mem_bytes.__getitem__, reverse=True
                    ):
                        if buffered_bytes <= target:
                            break
                        count_big = tile_mem_counts[tid_big]
                        if count_big == 0:
                            pending.pop(tid_big, None)
                            continue
                        if direct_written_tids is not None:
                            direct_written_tids.add(tid_big)
                        self._async_write_laz(tid_big, tile_mem_buffer, io_futures)
                        buffered_total -= count_big
                        buffered_bytes -= tile_mem_bytes[tid_big]
                        tile_mem_counts[tid_big] = 0
                        tile_mem_bytes[tid_big] = 0
                        pending.pop(tid_big, None)
            else:
                target = int(effective_budget * 0.70)
                with self._writers_lock:
                    open_tids = set(self._tile_writers)
                ordered = sorted(
                    pending,
                    key=lambda tid_k: (
                        1
                        if (
                            tid_k in open_tids
                            and tile_mem_bytes[tid_k] >= 65_536
                        )
                        else 0,
                        tile_mem_bytes[tid_k],
                    ),
                    reverse=True,
                )
                for tid_big in ordered:
                    if buffered_bytes <= target:
                        break
                    count_big = tile_mem_counts[tid_big]
                    if count_big == 0:
                        pending.pop(tid_big, None)
                        continue
                    if direct_written_tids is not None:
                        direct_written_tids.add(tid_big)
                    self._async_write_laz(tid_big, tile_mem_buffer, io_futures)
                    buffered_total -= count_big
                    buffered_bytes -= tile_mem_bytes[tid_big]
                    tile_mem_counts[tid_big] = 0
                    tile_mem_bytes[tid_big] = 0
                    pending.pop(tid_big, None)

        return buffered_total, buffered_bytes, spill_mgr

    def _assign_pass(self, grid: dict, levels, cancel_flag=None) -> None:
        """Route every point to its final tile and buffer to LAZ.

        ``levels`` None keeps the legacy single-pass behavior (no point cap);
        an int8 array enables adaptive subdivision.
        """
        self._subdivided = levels is not None
        self._tid_index = {}
        self._tile_stats = {}
        self._tile_pending_bounds = {}
        self._tile_counts = {}
        self._nonempty_bases = set()
        self._flag_counts = {}
        self._density_first = 0
        self._density_class = {}
        self._density_returns = {}

        cols = grid["cols"]
        rows = grid["rows"]
        levels_arr = np.asarray(levels) if self._subdivided else None

        total_pts = int(self._source_header.point_count)
        point_size = int(
            getattr(self._source_header.point_format, "size", 32) or 32
        )
        estimated_raw_bytes = total_pts * point_size
        xp = self._xp
        array_api = np if self._subdivided else (xp or np)
        try:
            _dims = set(self._source_header.point_format.dimension_names)
        except (AttributeError, TypeError):
            _dims = set()
        self._flag_dims = tuple(
            d for d in ("withheld", "overlap", "synthetic", "key_point") if d in _dims
        )
        self._density_dims = tuple(
            d for d in ("classification", "return_number") if d in _dims
        )

        tile_mem_buffer: dict[int, list[np.ndarray]] = {}
        tile_mem_counts: dict[int, int] = {}
        tile_mem_bytes: dict[int, int] = {}
        pending: dict[int, None] = {}
        buffered_total = 0
        buffered_bytes = 0
        memory_budget_bytes = self.memory_budget_bytes
        processed_pts = 0
        io_futures: list = []
        cancelled = False

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

        if total_pts > 0 and self._tm_log_t0 <= 0.0:
            now0 = time.monotonic()
            self._tm_log_t0 = now0
            self._tm_log_last_t = now0
            self._tm_log_next = max(total_pts // 10, 1)
            try:
                leg_path = self.output_dir / "tiling_telemetry.jsonl"
                if leg_path.is_file():
                    leg_path.unlink()
            except OSError:
                pass

        scales, offsets, pos_scales = self._scales_and_offsets()
        route_pool = self._ensure_route_executor() if xp is None else None
        prep_pool = (
            route_pool
            if route_pool is not None
            else (
                self._ensure_route_executor()
                if getattr(self, "_reproject_active", False)
                else None
            )
        )
        stats_plan: ChunkStatsPlan | None = None
        stats_acc: ChunkStatsAccumulator | None = None
        fast_stats_used = False
        direct_written_tids: set[int] = set()
        spill_mgr: RawSpillManager | None = None
        raw_dtype: np.dtype | None = None

        try:
            for chunk in self._iter_chunks(cancel_flag):
                if cancel_flag is not None and cancel_flag():
                    cancelled = True
                    break
                raw_array = self._prepare_chunk_raw(chunk, prep_pool)
                if raw_dtype is None:
                    raw_dtype = raw_array.dtype
                raw_names = set(raw_array.dtype.names or ())
                use_fast_cpu = (
                    xp is None
                    and pos_scales
                    and {"X", "Y", "Z"} <= raw_names
                )
                if use_fast_cpu:
                    fast_stats_used = True
                    if stats_plan is None:
                        stats_plan = build_stats_plan(
                            self._source_header.point_format,
                            raw_array.dtype,
                            collect_dim_ranges=not self._subdivided,
                        )
                        stats_acc = ChunkStatsAccumulator(stats_plan.pdrf)

                    if (
                        not self._subdivided
                        and (cols * rows) <= DENSE_GRID_THRESHOLD
                        and self._merge_map is None
                    ):
                        slice_out = route_chunk_dense_slices(
                            raw_array,
                            grid,
                            self.buffer_m,
                            scales,
                            offsets,
                            stats_plan,
                            route_pool,
                        )
                        for st, items in slice_out:
                            if st is not None:
                                stats_acc.merge(st)
                            for tid_i, ga, x0, y0, z0, x1, y1, z1 in items:
                                dp, db = self._ingest_routed_tile(
                                    tid_i,
                                    ga,
                                    cols,
                                    tile_mem_buffer,
                                    tile_mem_counts,
                                    tile_mem_bytes,
                                    pending,
                                    (x0, y0, z0, x1, y1, z1),
                                    scales,
                                    offsets,
                                )
                                buffered_total += dp
                                buffered_bytes += db
                    else:
                        use_merge = self._merge_map is not None
                        slice_stats, u_tids, payload, stats_out = (
                            route_chunk_scatter_parallel(
                                raw_array,
                                grid,
                                self.buffer_m,
                                scales,
                                offsets,
                                stats_plan,
                                route_pool,
                                subdivided=self._subdivided,
                                levels_arr=levels_arr,
                                return_groups=use_merge,
                                copy_views=(spill_mgr is None),
                            )
                        )
                        for st in slice_stats:
                            if st is not None:
                                stats_acc.merge(st)
                        if u_tids.size > 0:
                            if use_merge:
                                work = self._remap_sparse_merge_groups(
                                    u_tids, payload
                                )
                                for tid_i, group_pids in work:
                                    if group_pids.size == 0:
                                        continue
                                    ga = raw_array[group_pids]
                                    gx, gy, gz = ga["X"], ga["Y"], ga["Z"]
                                    bounds = (
                                        int(gx.min()),
                                        int(gy.min()),
                                        int(gz.min()),
                                        int(gx.max()),
                                        int(gy.max()),
                                        int(gz.max()),
                                    )
                                    if (
                                        spill_mgr is not None
                                        and tid_i not in direct_written_tids
                                    ):
                                        buffered_total, buffered_bytes = self._spill_routed_tile(
                                            tid_i,
                                            ga,
                                            cols,
                                            tile_mem_buffer,
                                            tile_mem_counts,
                                            tile_mem_bytes,
                                            pending,
                                            bounds,
                                            scales,
                                            offsets,
                                            spill_mgr,
                                            buffered_total,
                                            buffered_bytes,
                                        )
                                    else:
                                        dp, db = self._ingest_routed_tile(
                                            tid_i,
                                            ga,
                                            cols,
                                            tile_mem_buffer,
                                            tile_mem_counts,
                                            tile_mem_bytes,
                                            pending,
                                            bounds,
                                            scales,
                                            offsets,
                                        )
                                        buffered_total += dp
                                        buffered_bytes += db
                            else:
                                multi_payload = len(payload) > 1
                                for tid_val, ga, bounds in zip(
                                    u_tids.tolist(),
                                    payload,
                                    stats_out,
                                    strict=True,
                                ):
                                    if ga.size == 0:
                                        continue
                                    tid_i = int(tid_val)
                                    if (
                                        spill_mgr is not None
                                        and tid_i not in direct_written_tids
                                    ):
                                        buffered_total, buffered_bytes = self._spill_routed_tile(
                                            tid_i,
                                            ga,
                                            cols,
                                            tile_mem_buffer,
                                            tile_mem_counts,
                                            tile_mem_bytes,
                                            pending,
                                            bounds,
                                            scales,
                                            offsets,
                                            spill_mgr,
                                            buffered_total,
                                            buffered_bytes,
                                        )
                                    else:
                                        stored = (
                                            ga.copy()
                                            if (spill_mgr is not None and multi_payload)
                                            else ga
                                        )
                                        dp, db = self._ingest_routed_tile(
                                            tid_i,
                                            stored,
                                            cols,
                                            tile_mem_buffer,
                                            tile_mem_counts,
                                            tile_mem_bytes,
                                            pending,
                                            bounds,
                                            scales,
                                            offsets,
                                        )
                                        buffered_total += dp
                                        buffered_bytes += db

                    if stats_plan.fallback_dims and not self._subdivided:
                        self._update_fallback_dim_ranges(
                            chunk, stats_plan.fallback_dims
                        )
                else:
                    self._census_chunk_qa(chunk)
                    hx, hy = self._chunk_xy_floats(chunk, raw_array, scales, offsets)
                    hz = np.asarray(chunk.z)
                    if xp is not None and not self._subdivided:
                        x, y, z = xp.asarray(hx), xp.asarray(hy), xp.asarray(hz)
                    else:
                        x, y, z = hx, hy, hz

                    self._update_chunk_dim_ranges(
                        chunk,
                        x=hx,
                        y=hy,
                        z=hz,
                    )
                    assigned = self._assign_chunk_tile_groups(
                        x, y, grid, levels_arr, array_api, xp
                    )
                    if assigned is None:
                        processed_pts += len(chunk)
                        if self.progress_callback:
                            self.progress_callback(processed_pts, total_pts)
                        continue

                    u_tids, groups = assigned
                    work = self._remap_sparse_merge_groups(u_tids, groups)
                    use_xp_to_np = xp is not None and not self._subdivided
                    fast_int_stats = (
                        not use_xp_to_np
                        and pos_scales
                        and {"X", "Y", "Z"} <= raw_names
                    )
                    sx, sy, sz = scales if pos_scales else (1.0, 1.0, 1.0)
                    ox, oy, oz = offsets if pos_scales else (0.0, 0.0, 0.0)
                    for tid_val, group in work:
                        if group.size == 0:
                            continue
                        tid_i = int(tid_val)
                        self._ensure_tile_registered(
                            tid_i, cols, tile_mem_buffer, tile_mem_counts, tile_mem_bytes
                        )
                        group_arr = raw_array[group]
                        group_bytes = int(group_arr.nbytes)
                        tile_mem_buffer[tid_i].append(group_arr)
                        tile_mem_counts[tid_i] += group.size
                        self._tile_counts[tid_i] += group.size
                        tile_mem_bytes[tid_i] += group_bytes
                        pending[tid_i] = None
                        buffered_total += group.size
                        buffered_bytes += group_bytes
                        if fast_int_stats:
                            gx, gy, gz = group_arr["X"], group_arr["Y"], group_arr["Z"]
                            self._update_stats_minmax(
                                self._tile_stats[tid_i],
                                float(gx.min()) * sx + ox,
                                float(gy.min()) * sy + oy,
                                float(gz.min()) * sz + oz,
                                float(gx.max()) * sx + ox,
                                float(gy.max()) * sy + oy,
                                float(gz.max()) * sz + oz,
                            )
                        else:
                            stats_x = xp.asnumpy(x[group]) if use_xp_to_np else x[group]
                            stats_y = xp.asnumpy(y[group]) if use_xp_to_np else y[group]
                            stats_z = xp.asnumpy(z[group]) if use_xp_to_np else z[group]
                            self._update_stats(
                                self._tile_stats[tid_i], stats_x, stats_y, stats_z
                            )

                buffered_total, buffered_bytes, spill_mgr = self._flush_ready_buffers(
                    pending,
                    tile_mem_buffer,
                    tile_mem_counts,
                    tile_mem_bytes,
                    buffered_total,
                    buffered_bytes,
                    memory_budget_bytes,
                    io_futures,
                    direct_written_tids=direct_written_tids,
                    spill_mgr=spill_mgr,
                    estimated_raw_bytes=estimated_raw_bytes,
                )
                if len(io_futures) >= 32:
                    self._prune_completed_futures(io_futures)

                processed_pts += len(chunk)
                self._tm_chunks += 1
                self._log_throughput(processed_pts, total_pts)
                if self.progress_callback:
                    self.progress_callback(processed_pts, total_pts)
                logger.debug(
                    f"[Tiler] {processed_pts / total_pts:.1%} — {processed_pts:,} pts"
                )

            if cancelled:
                self._drain_futures(io_futures)
                self._close_all_writers()
                return

            if fast_stats_used:
                if stats_acc is not None:
                    fc, df, dc, dr = stats_acc.finalize(
                        self._flag_dims,
                        self._density_dims,
                        self._dim_ranges,
                        update_dim_ranges=not self._subdivided,
                    )
                    self._flag_counts = fc
                    self._density_first = df
                    self._density_class = dc
                    self._density_returns = dr
                if not self._subdivided and self._tile_stats:
                    xmin_g = min(float(s["min"][0]) for s in self._tile_stats.values())
                    ymin_g = min(float(s["min"][1]) for s in self._tile_stats.values())
                    zmin_g = min(float(s["min"][2]) for s in self._tile_stats.values())
                    xmax_g = max(float(s["max"][0]) for s in self._tile_stats.values())
                    ymax_g = max(float(s["max"][1]) for s in self._tile_stats.values())
                    zmax_g = max(float(s["max"][2]) for s in self._tile_stats.values())
                    for axis_name, lo, hi in (
                        ("X", xmin_g, xmax_g),
                        ("Y", ymin_g, ymax_g),
                        ("Z", zmin_g, zmax_g),
                    ):
                        if axis_name in self._dim_ranges:
                            self._dim_ranges[axis_name] = [lo, hi]

            spilled_tids = spill_mgr.spilled_tids if spill_mgr is not None else set()
            direct_rem = [
                tid
                for tid, chunks in tile_mem_buffer.items()
                if chunks and tid not in spilled_tids
            ]
            direct_rem.sort(key=lambda tid: tile_mem_counts.get(tid, 0), reverse=True)
            total_direct = len(direct_rem)
            last_direct_emit = time.monotonic()
            for idx_dir, tid in enumerate(direct_rem, 1):
                if cancel_flag is not None and cancel_flag():
                    self._aborted = True
                    break
                if spill_mgr is not None and tid not in direct_written_tids:
                    chunks = tile_mem_buffer[tid]
                    tile_mem_buffer[tid] = []
                    raw_bounds = self._tile_pending_bounds.pop(tid, None)
                    int_bounds = (
                        tuple(raw_bounds) if raw_bounds is not None else None
                    )
                    self._submit_write_once(tid, chunks, int_bounds, io_futures)
                else:
                    self._async_write_laz(tid, tile_mem_buffer, io_futures)
                pending.pop(tid, None)
                if idx_dir % 64 == 0:
                    self._prune_completed_futures(io_futures)
                if total_direct >= 100 and (
                    idx_dir == total_direct or (time.monotonic() - last_direct_emit) >= 0.5
                ):
                    last_direct_emit = time.monotonic()
                    pct_dir = int(idx_dir * 100 / total_direct)
                    self._emit_status(
                        f"Writing tiles... {pct_dir}% ({idx_dir:,}/{total_direct:,} tiles)"
                    )

            write_error = self._drain_futures(io_futures)
            self._close_all_writers()
            if write_error is not None:
                raise write_error
            if self._aborted:
                return

            if (
                spill_mgr is not None
                and spill_mgr.spilled_tids
                and raw_dtype is not None
            ):
                total_spilled = len(spill_mgr.spilled_tids)
                total_parts = max(1, spill_mgr.active_partition_count())
                written_spilled = 0
                part_idx = 0
                last_spill_emit = time.monotonic()
                self._emit_status(
                    f"Writing tiles... 0% (0/{total_spilled:,} tiles · part 1/{total_parts})"
                )
                self._get_tile_header_template()
                for part_map in spill_mgr.iter_partitions(
                    raw_dtype, tile_mem_buffer, cancel_flag=cancel_flag
                ):
                    if cancel_flag is not None and cancel_flag():
                        self._aborted = True
                        return
                    part_idx += 1
                    part_futures: list = []
                    ordered_tids = sorted(
                        part_map,
                        key=lambda tid_p: sum(len(c) for c in part_map[tid_p]),
                        reverse=True,
                    )
                    for idx_tile, tid in enumerate(ordered_tids, 1):
                        if cancel_flag is not None and cancel_flag():
                            self._drain_futures(part_futures)
                            self._aborted = True
                            return
                        self._tile_pending_bounds.pop(tid, None)
                        st = self._tile_stats.get(tid)
                        sb = (
                            (
                                float(st["min"][0]),
                                float(st["min"][1]),
                                float(st["min"][2]),
                                float(st["max"][0]),
                                float(st["max"][1]),
                                float(st["max"][2]),
                            )
                            if st is not None
                            else None
                        )
                        self._submit_write_once(
                            tid,
                            part_map[tid],
                            None,
                            part_futures,
                            scaled_bounds=sb,
                        )
                        if idx_tile % 64 == 0:
                            before_n = len(part_futures)
                            self._prune_completed_futures(part_futures)
                            written_spilled += before_n - len(part_futures)
                            now_t = time.monotonic()
                            if (now_t - last_spill_emit) >= 0.5 and total_spilled > 0:
                                last_spill_emit = now_t
                                pct_sp = min(100, int(written_spilled * 100 / total_spilled))
                                self._emit_status(
                                    f"Writing tiles... {pct_sp}% "
                                    f"({written_spilled:,}/{total_spilled:,} tiles · "
                                    f"part {part_idx}/{total_parts})"
                                )
                    pending_in_part = len(part_futures)
                    part_err = self._drain_futures(part_futures)
                    if part_err is not None:
                        raise part_err
                    written_spilled += pending_in_part
                    last_spill_emit = time.monotonic()
                    pct_sp = (
                        min(100, int(written_spilled * 100 / total_spilled))
                        if total_spilled > 0
                        else 100
                    )
                    self._emit_status(
                        f"Writing tiles... {pct_sp}% "
                        f"({written_spilled:,}/{total_spilled:,} tiles · "
                        f"part {part_idx}/{total_parts})"
                    )
                if total_spilled > 0 and written_spilled < total_spilled:
                    self._emit_status(
                        f"Writing tiles... 100% ({total_spilled:,}/{total_spilled:,} tiles)"
                    )
        finally:
            if spill_mgr is not None:
                spill_mgr.cleanup()

        if self._subdivided:
            possible = sum(4 ** self._sub_levels.get(tid, 0) for tid in self._nonempty_bases)
        else:
            possible = cols * rows
        grid["possible"] = possible
        logger.info("[Tiler] telemetry: %s", self._telemetry_snapshot())

    # -- Finalization -----------------------------------------------------

    def _finalize(self, grid: dict, cancel_flag) -> TilingResult:
        cols = grid["cols"]
        rows = grid["rows"]
        T = grid["tile_size"]

        cancelled = self._aborted or bool(cancel_flag and cancel_flag())
        if cancelled:
            # An aborted run must not poison the shared tile cache once it has
            # begun mutating output_dir: without a manifest the next run re-tiles
            # the source in full. Cancelling before _clean_stale_tiles leaves any
            # pre-existing valid manifest intact.
            if getattr(self, "_wrote_output_dir", False):
                for stale in ("tiling_manifest.json", "source_meta.json"):
                    try:
                        (self.output_dir / stale).unlink()
                    except OSError:
                        pass
            return TilingResult(
                source_file=str(self.source_path.absolute()),
                output_dir=str(self.output_dir.absolute()),
                crs="Unknown",
                total_points=0,
                tile_size_m=float(self.tile_size),
                buffer_m=float(self.buffer_m),
                max_points_per_tile=int(self.max_points),
                max_subdivision=int(self._sub_levels.get(0, 0) if self._subdivided else 0),
                tiles_generated=[],
                tiles_skipped_empty=0,
                source_meta={},
            )

        nonempty_tiles = sum(1 for c in self._tile_counts.values() if c > 0)
        self._emit_status(f"Finalizing tile manifest ({nonempty_tiles:,} tiles)...")
        dir_sizes: dict[str, int] = {}
        if self.output_dir.is_dir():
            try:
                with os.scandir(self.output_dir) as it:
                    for entry in it:
                        if entry.is_file():
                            dir_sizes[entry.name] = entry.stat().st_size
            except OSError:
                dir_sizes = {}

        final_info = []
        for tid_int, stats in self._tile_stats.items():
            count = self._tile_counts.get(tid_int, 0)
            if count == 0:
                continue
            index = self._tid_index.get(tid_int)
            if index is None:
                index = TileIndex(tid_int % cols, tid_int // cols, self.tag)
            tile_name = f"{index}.{self.output_format}"
            tile_file = self.output_dir / tile_name
            if tile_name in dir_sizes:
                tile_size = dir_sizes[tile_name]
            else:
                try:
                    tile_size = tile_file.stat().st_size
                except OSError:
                    tile_size = 0
            x0 = grid["x_min"] + index.col * T
            y0 = grid["y_min"] + index.row * T
            w = T
            if index.span > 1:
                w = T * index.span
            elif index.sub_level:
                s = 1 << index.sub_level
                side = T / s
                x0 += index.sub_col * side
                y0 += index.sub_row * side
                w = side
            final_info.append(
                {
                    "tile_id": str(index),
                    "file": str(tile_file.absolute()),
                    "col": int(index.col),
                    "row": int(index.row),
                    "sub_level": int(index.sub_level),
                    "sub_row": int(index.sub_row),
                    "sub_col": int(index.sub_col),
                    "span": int(index.span),
                    "point_count": count,
                    "file_size": tile_size,
                    "x_min": float(stats["min"][0]),
                    "y_min": float(stats["min"][1]),
                    "x_max": float(stats["max"][0]),
                    "y_max": float(stats["max"][1]),
                    "buffer_m": float(self.buffer_m),
                    "core_x_min": x0,
                    "core_y_min": y0,
                    "core_x_max": x0 + w,
                    "core_y_max": y0 + w,
                    # Tiling-grid anchor for raster registration: tile
                    # raster grids snap outward to res multiples from this
                    # origin (tile_transform), so fragments at ANY
                    # resolution share one exact grid and merge without
                    # resampling. Same origin for base, span and sub tiles.
                    "grid_ox": float(grid["x_min"]),
                    "grid_oy": float(grid["y_min"]),
                }
            )

        final_info.sort(key=lambda item: (item["row"], item["col"], item["sub_row"], item["sub_col"]))
        ranges = {}
        for name, rng in self._dim_ranges.items():
            if np.isfinite(rng[0]) and np.isfinite(rng[1]):
                ranges[name] = [round(float(rng[0]), 6), round(float(rng[1]), 6)]
        with laspy.open(
            str(self.source_path), laz_backend=self._backend
        ) as reader:
            source_meta = describe_source(reader.header)
        source_meta["dimension_ranges"] = ranges
        if (
            getattr(self, "_reproject_active", False)
            and self._reproject_plan is not None
        ):
            if self._tile_stats:
                mins_xyz = [
                    min(float(s["min"][0]) for s in self._tile_stats.values()),
                    min(float(s["min"][1]) for s in self._tile_stats.values()),
                    min(float(s["min"][2]) for s in self._tile_stats.values()),
                ]
                maxs_xyz = [
                    max(float(s["max"][0]) for s in self._tile_stats.values()),
                    max(float(s["max"][1]) for s in self._tile_stats.values()),
                    max(float(s["max"][2]) for s in self._tile_stats.values()),
                ]
            else:
                mins_xyz = [
                    float(grid["x_min"]),
                    float(grid["y_min"]),
                    float(self._source_header.mins[2]) if self._source_header is not None else 0.0,
                ]
                maxs_xyz = [
                    float(grid["x_max"]),
                    float(grid["y_max"]),
                    float(self._source_header.maxs[2]) if self._source_header is not None else 0.0,
                ]
            source_meta["crs_original"] = self._reproject_plan.source_crs
            source_meta["crs_resolved"] = self._reproject_plan.target_crs
            source_meta["reprojected_on_the_fly"] = True
            source_meta["reproject_reason"] = self._reproject_plan.reason
            source_meta["reproject_area_scale"] = round(
                float(self._reproject_plan.area_scale), 3
            )
            if self._target_scales is not None:
                source_meta["scales"] = [float(s) for s in self._target_scales]
            if self._target_offsets is not None:
                source_meta["offsets"] = [float(o) for o in self._target_offsets]
            source_meta["mins"] = [round(float(v), 6) for v in mins_xyz]
            source_meta["maxs"] = [round(float(v), 6) for v in maxs_xyz]
            source_meta["bounding_box"] = _build_bounding_box(mins_xyz, maxs_xyz)
            source_meta["bounding_box_source"] = (
                "point_scan" if self._tile_stats else "las_header"
            )
            source_meta["coordinate_units"] = _crs_units_label(
                self._reproject_plan.target_crs
            )
            result_crs = self._reproject_plan.target_crs
        else:
            result_crs = (
                _extract_crs(self._source_header)
                if self._source_header is not None
                else "Unknown"
            )
            if self._reproject_plan is not None:
                if self._reproject_plan.reason == "multi_zone":
                    source_meta["reproject_warning"] = (
                        f"Source CRS ({self._reproject_plan.source_crs}) spans multiple "
                        f"UTM zones ({self._reproject_plan.lon_span_deg:.1f}°); "
                        "kept source CRS."
                    )
                elif self._reproject_plan.reason == "polar":
                    source_meta["reproject_warning"] = (
                        f"Source CRS ({self._reproject_plan.source_crs}) is outside "
                        "UTM latitude limits; kept source CRS."
                    )

        possible = grid.get("possible", cols * rows)
        if self._merge_map is not None:
            # Merged runs count empty BASE cells (fused cells are not
            # "skipped": their points live in a supertile). The legacy
            # files-based formula below is untouched when merging is off.
            skipped_empty = max(0, cols * rows - len(set(self._merge_map)))
        else:
            skipped_empty = int(max(0, possible - len(final_info)))
        final_info = backfill_grid_anchor(final_info, float(self.tile_size))
        result = TilingResult(
            source_file=str(self.source_path.absolute()),
            output_dir=str(self.output_dir.absolute()),
            crs=result_crs,
            total_points=int(
                self._source_header.point_count if self._source_header else 0
            ),
            tile_size_m=float(self.tile_size),
            buffer_m=float(self.buffer_m),
            max_points_per_tile=int(self.max_points),
            merge_sparse_below=int(self.merge_floor),
            max_subdivision=int(
                max((self._sub_levels.get(tid, 0) for tid in self._nonempty_bases), default=0)
                if self._subdivided
                else 0
            ),
            tiles_generated=final_info,
            tiles_skipped_empty=skipped_empty,
            source_meta=source_meta,
            output_format=str(self.output_format),
            reproject_crs=str(getattr(self, "_effective_reproject_crs", "") or ""),
            flag_counts=dict(self._flag_counts),
            density_counts={
                "first_returns": int(self._density_first),
                "class_histogram": dict(self._density_class),
                "return_histogram": dict(self._density_returns),
            },
            tiling_telemetry=self._telemetry_snapshot(),
        )
        manifest = asdict(result)
        manifest["manifest_version"] = MANIFEST_VERSION
        manifest.update(self._manifest_meta())
        manifest_text = (
            json.dumps(manifest, separators=(",", ":"))
            if len(final_info) > 5_000
            else json.dumps(manifest, indent=2)
        )
        (self.output_dir / "tiling_manifest.json").write_text(
            manifest_text, encoding="utf-8"
        )
        (self.output_dir / "source_meta.json").write_text(
            json.dumps(source_meta, indent=2), encoding="utf-8"
        )
        return result

    @staticmethod
    def _update_stats_minmax(
        stat_dict,
        xmin: float,
        ymin: float,
        zmin: float,
        xmax: float,
        ymax: float,
        zmax: float,
    ) -> None:
        stat_dict["min"] = np.minimum(stat_dict["min"], [xmin, ymin, zmin])
        stat_dict["max"] = np.maximum(stat_dict["max"], [xmax, ymax, zmax])

    @staticmethod
    def _update_stats(stat_dict, x, y, z) -> None:
        stat_dict["min"] = np.minimum(stat_dict["min"], [x.min(), y.min(), z.min()])
        stat_dict["max"] = np.maximum(stat_dict["max"], [x.max(), y.max(), z.max()])