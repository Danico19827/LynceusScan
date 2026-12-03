# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Execute the processing pipeline DAG over point-cloud tiles.

The compiled canvas graph becomes an atomic task DAG. Tasks are dispatched as
soon as dependencies complete:
- tile tasks stream each tile into the next stage
- barrier tasks wait for all required tiles (barrier-only graphs run
  without any tiling stage at all)

Dispatch is lightest-first with RAM admission control: a ready task runs
only if the projected in-flight working set fits the predictive budget
(70% of system RAM); otherwise dispatch pauses until completions free
memory (the reactive 75% RSS throttle backs it up). So the pool may idle
on purpose under memory pressure instead of paging.
"""

from __future__ import annotations

import logging
import os
import queue
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from lynceus.processing.hardware import (
    _ADAPTIVE_BUDGET_FLOOR_BYTES as _ADAPTIVE_BUDGET_FLOOR_BYTES,
    _OS_RAM_CUSHION_BYTES as _OS_RAM_CUSHION_BYTES,
    default_memory_budget_bytes,
    default_workers as default_workers,
    effective_memory_budget as _effective_memory_budget_impl,
    process_rss_mb,
    workers_for_percent as workers_for_percent,
)
from lynceus.processing.steps import Task

logger = logging.getLogger(__name__)

# Metrics for the latest run: task timings and pool occupancy.
# Populated by run_dag() for diagnostics and optimization work.
last_run_stats: dict = {}

# Memory sampling interval (completed tasks).
_MEMORY_SAMPLE_EVERY = 4

# Reduce active workers when GUI plus pool memory exceeds this system ratio.
_MEMORY_RATIO_HARD_LIMIT = 0.75
# Critical threshold: serialize heavy work (1 worker) instead of crashing OOM.
_MEMORY_RATIO_CRITICAL = 0.85
# Soft knee where the linear scale-down begins.
_MEMORY_RATIO_SOFT_START = 0.60
# Minimum workers retained during hard-limit throttling.
_MIN_ACTIVE_WORKERS = 2


def effective_memory_budget(ceiling_bytes: int | None) -> int | None:
    """Return dynamic RAM budget bounded by ``ceiling_bytes`` and live free RAM."""
    try:
        avail = int(psutil.virtual_memory().available)
    except (psutil.Error, OSError, AttributeError):
        return ceiling_bytes
    return _effective_memory_budget_impl(ceiling_bytes, available_bytes=avail)


class AdaptiveWorkerScaler:
    """AIMD concurrency controller: ramps up to ``ceiling`` while RAM is healthy."""

    def __init__(self, ceiling: int, *, start_full: bool = False) -> None:
        self.ceiling = max(1, int(ceiling))
        if start_full or self.ceiling <= 4:
            self.current = self.ceiling
        else:
            self.current = max(2, self.ceiling // 2)

    def step(self, pool, throttle_state: dict) -> int:
        pool_cap = _effective_pool_workers(pool, self.ceiling, _state=throttle_state)
        tier = throttle_state.get("tier", "normal")
        if tier in ("hard", "critical"):
            self.current = max(1, min(pool_cap, self.current // 2))
        elif tier == "soft":
            self.current = min(self.current, pool_cap)
        elif self.current < pool_cap:
            self.current = min(pool_cap, self.current + 1)
        else:
            self.current = pool_cap
        return max(1, self.current)

    def on_oom(self) -> int:
        self.current = max(1, self.current // 2)
        return self.current

# Predictive dispatch: projected in-flight tile RAM cap as a system ratio.
# Stays below the reactive hard limit so both throttles form a staircase:
# dispatch stops as soon as the *estimated* working set of running tiles
# reaches the budget, instead of waiting for RSS to actually blow up.
# Set close to the hard limit (not mid-scale) so ordinary cloud sizes keep
# full concurrency; only near-paging workloads feel the proactive backpressure.
_PREDICTIVE_RAM_RATIO = 0.70
# Rough ceiling for a tile task's peak working set per buffered point
# (record array + numpy intermediates for stats and routing).
_BYTES_PER_POINT_EST = 64
# Default working-set multiplier for a barrier task over its on-disk input
# bytes. Barriers run whole products at once (mosaics, tables, vectors);
# numpy-heavy ones upcast and hold several full-size temporaries, so the
# peak is a small multiple of the inputs. Modules with a measured profile
# declare their own PROCESSING_SPECS["memory_factor"] instead.
_DEFAULT_BARRIER_FACTOR = 4.0


def _worker_init(console_log_path: str | None = None) -> None:
    """Prevent BLAS/OpenMP/Rayon thread oversubscription inside pool workers."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")
    if console_log_path:
        try:
            from lynceus.console_capture import install_worker_capture

            install_worker_capture(console_log_path)
        except Exception:
            pass


def create_pool(max_workers: int | None = None):
    """Create the process pool; this must run on the main thread.

    Explicit counts are respected as given (CLI power override); an
    unset count takes the engine default (one core stays with the
    system).
    """
    from multiprocessing import get_context

    from lynceus.console_capture import active_log_path

    try:
        workers = int(max_workers) if max_workers is not None else 0
    except (TypeError, ValueError):
        workers = 0
    if workers < 1:
        workers = default_workers()
    log_path = active_log_path()
    return get_context("spawn").Pool(
        processes=workers,
        initializer=_worker_init,
        initargs=(str(log_path) if log_path is not None else None,),
    )


def _sample_memory_mb() -> float:
    """Resident Set Size of the current process in MB."""
    return process_rss_mb()


def _sample_pool_memory_mb(pool) -> float:
    """Sum of the RSS of the pool workers in MB."""
    total = 0.0
    pool_procs = getattr(pool, "_pool", None)
    if pool_procs:
        for proc in pool_procs:
            pid = getattr(proc, "pid", None)
            if not pid:
                continue
            try:
                total += psutil.Process(pid).memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
        return total
    try:
        parent = psutil.Process()
        for child in parent.children(recursive=True):
            try:
                total += child.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
    except (psutil.Error, OSError, AttributeError) as exc:
        logger.debug("Pool memory sampling skipped: %s", exc)
    return total


def _task_ctx(task: Task) -> dict:
    """Task context dict, unwrapping any dispatch envelope.

    Core tasks carry ``(ctx,)`` (or ``(fn, ctx)`` through the barrier
    wrapper); extension tasks go through run_file_node_task as
    ``(module_id, fn_name, (ctx,))``. Tile tasks carry ``(tile, ctx)``:
    the ctx (holding ``session_dir``) wins over the tile dict, so new
    wrappers never blind the dispatch estimates again.
    """
    args = getattr(task, "args", ()) or ()
    fallback: dict = {}
    stack = [args]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            if "session_dir" in value:
                return value
            if not fallback:
                fallback = value
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return fallback


def _task_tile(task: Task) -> dict:
    """Tile descriptor dict of a tile task ({} when absent).

    Tile tasks carry ``(tile, ctx)``: the tile is the dict WITHOUT
    ``session_dir`` (core bounds, ids, counts). Used for area-driven
    estimates; missing bounds simply yield no grid term.
    """
    args = getattr(task, "args", ()) or ()
    stack = [args]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            if "session_dir" not in value:
                return value
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return {}


def _tile_grid_bytes(task: Task, worker_budget: int | None = None) -> int:
    """Area-driven working set of a tile task (0 when not a grid node).

    Grid-building nodes (ground filters, surface accumulators) allocate
    by tile AREA at the node's grid resolution, not by point count: a
    sparse supertile holds a large grid for few points. Cells come from
    the tile core bounds; when ``worker_budget`` is known, oversized grids
    fall back to windowed/sub-block mode and cap at ``worker_budget`` so
    dispatch accurately reflects their bounded footprint.
    """
    try:
        bpc = float(getattr(task, "grid_bpc", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0
    try:
        res = float(getattr(task, "grid_res_m", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0
    if bpc <= 0.0 or res <= 0.0:
        return 0
    tile = _task_tile(task)
    try:
        width = float(tile["core_x_max"]) - float(tile["core_x_min"])
        height = float(tile["core_y_max"]) - float(tile["core_y_min"])
    except (KeyError, TypeError, ValueError):
        return 0
    if width <= 0.0 or height <= 0.0:
        return 0
    import math

    cells = max(1, math.ceil(width / res)) * max(1, math.ceil(height / res))
    raw = int(cells * bpc)
    if worker_budget is not None:
        try:
            cap = int(worker_budget)
        except (TypeError, ValueError):
            cap = 0
        if cap > 0:
            return min(raw, cap)
    return raw


def _barrier_input_bytes(task: Task) -> int:
    """On-disk bytes of a barrier task's already-materialized inputs.

    Three channels, all complete before dispatch: provider products
    (``*_path`` ctx keys from ``_inject_input_paths``), tile fragments
    matching the task's ``input_globs`` under its artifacts root, and
    per-segment products injected as ``segment_outputs`` (consolidators).
    Only real files count: missing paths, directories and non-string
    values are skipped, and a barrier with no file inputs budgets zero
    (unchanged).
    """
    total = 0
    try:
        ctx = _task_ctx(task)
    except AttributeError:
        return 0
    try:
        items = ctx.items()
    except AttributeError:
        items = ()
    for key, value in items:
        if not (isinstance(key, str) and key.endswith("_path")):
            continue
        if not (isinstance(value, str) and value):
            continue
        try:
            if Path(value).is_file():
                total += Path(value).stat().st_size
        except OSError:
            continue
    globs = getattr(task, "input_globs", ()) or ()
    if globs:
        try:
            root = (ctx.get("session_dir") or ctx.get("artifacts") or "")
        except AttributeError:
            root = ""
        if root:
            for path in _glob_files(root, globs):
                try:
                    total += path.stat().st_size
                except OSError:
                    continue
    segment_outputs = None
    try:
        segment_outputs = ctx.get("segment_outputs")
    except AttributeError:
        segment_outputs = None
    if segment_outputs:
        total += _nested_file_bytes(segment_outputs)
    return total


def _glob_files(root, globs: list) -> list:
    """Existing files matching glob patterns under a root (best-effort)."""
    found: list = []
    try:
        base = Path(root)
    except (OSError, TypeError, ValueError):
        return found
    for pattern in globs or ():
        try:
            matches = base.glob(str(pattern))
        except (OSError, ValueError):
            continue
        for path in matches:
            try:
                if path.is_file():
                    found.append(path)
            except OSError:
                continue
    return found


_RASTER_INPUT_EXTS = (".tif", ".tiff", ".vrt")


def _barrier_input_files(task: Task) -> list[str]:
    """Raster inputs of a barrier task for header-exact sizing.

    Tile fragments matching ``input_globs`` plus single-file ``*_path``
    raster inputs (mosaic consumers): the same files the writer will
    open, so the mode-aware estimate sizes the same union. Best-effort:
    missing roots, bad patterns and non-files yield fewer (never fail).
    """
    try:
        ctx = _task_ctx(task)
    except AttributeError:
        return []
    try:
        items = ctx.items()
    except AttributeError:
        items = ()
    files: list[str] = []
    seen: set[str] = set()
    for key, value in items:
        if not (isinstance(key, str) and key.endswith("_path")):
            continue
        if not (isinstance(value, str) and value):
            continue
        if value.lower().endswith(_RASTER_INPUT_EXTS) and value not in seen:
            try:
                if Path(value).is_file():
                    seen.add(value)
                    files.append(value)
            except OSError:
                continue
    globs = getattr(task, "input_globs", ()) or ()
    if globs:
        try:
            root = (ctx.get("session_dir") or ctx.get("artifacts") or "")
        except AttributeError:
            root = ""
        if root:
            for path in _glob_files(root, globs):
                text = str(path)
                if text not in seen:
                    seen.add(text)
                    files.append(text)
    return files


def _mode_aware_barrier_est(task: Task, worker_budget) -> int | None:
    """Peak of the mode the writer WILL run (None = legacy estimate).

    The writer goes direct when the union need fits the per-worker
    budget and streams otherwise; budgeting the same decision at
    dispatch keeps windowed barriers admittable (their peak is small)
    while direct ones serialize on their true need. Any doubt (no
    declared copies, no files, unreadable headers, no budget) returns
    None and the caller keeps the legacy input-bytes estimate.
    """
    try:
        copies = float(getattr(task, "merge_copies", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    if copies <= 0.0:
        return None
    try:
        cell = int(getattr(task, "merge_cell_bytes", 0) or 4)
    except (TypeError, ValueError):
        cell = 4
    if cell <= 0:
        cell = 4
    try:
        budget = int(worker_budget or 0)
    except (TypeError, ValueError):
        return None
    if budget <= 0:
        return None
    files = _barrier_input_files(task)
    if not files:
        return None
    try:
        from lynceus.processing.raster import mosaic_need, window_peak
    except (ImportError, OSError):
        return None
    try:
        need = mosaic_need(files, copies, cell)
    except Exception:
        return None
    if need is None:
        return None
    if need <= budget:
        return need
    return window_peak(budget, cell)


def _nested_file_bytes(node) -> int:
    """Sum of existing-file sizes in nested dict/list/tuple payloads."""
    total = 0
    stack = [node]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
        elif isinstance(current, str) and current and current not in seen:
            seen.add(current)
            try:
                if Path(current).is_file():
                    total += Path(current).stat().st_size
            except OSError:
                continue
    return total


def _task_est_bytes(task: Task, worker_budget=None) -> int:
    """Estimated peak working set of a task in bytes.

    Tile tasks scale with their point count (weight, also used for queue
    priority) times the module's ``tile_weight_factor`` when it declares one:
    neighborhood algorithms (k-NN trees, full-cloud passes) hold several
    full-size temporaries beyond the base record array, so their working set
    is a small multiple of the raw estimate. The multiplier only affects
    admission -- queue order stays by raw weight so a heavy node does not
    starve light neighbors. Grid-building nodes add an AREA term (cells ×
    ``grid_bpc`` from the tile core bounds at ``grid_res_m``): point counts
    cannot see a sparse supertile's 683 MB grid. Barrier tasks declaring
    ``merge_copies`` budget the peak of the mode the writer WILL run
    (direct need when it fits ``worker_budget``, window peak when it
    streams); without copies the legacy input-bytes × ``memory_factor``
    applies. ``worker_budget`` (per-worker bytes, None = legacy) comes
    from the dispatcher, which shares it with the writers' own budget.
    """
    if task.kind == "tile" and task.weight > 0:
        tile_f = getattr(task, "tile_f", 0.0) or 0.0
        try:
            tile_f = float(tile_f)
        except (TypeError, ValueError):
            tile_f = 0.0
        factor = tile_f if tile_f > 0.0 else 1.0
        return int(task.weight * _BYTES_PER_POINT_EST * factor) + _tile_grid_bytes(
            task, worker_budget
        )
    if task.kind == "barrier":
        mode_est = _mode_aware_barrier_est(task, worker_budget)
        if mode_est is not None:
            return mode_est
        factor = getattr(task, "mem_factor", 0.0) or 0.0
        try:
            factor = float(factor)
        except (TypeError, ValueError):
            factor = 0.0
        if factor <= 0.0:
            factor = _DEFAULT_BARRIER_FACTOR
        return int(_barrier_input_bytes(task) * factor)
    return 0


def _predictive_budget(total_ram: int, cap_bytes: int | None = None) -> float:
    """Dispatch budget: the performance memory preference caps system RAM.

    An explicit cap only ever tightens the gate (never widens it past RAM),
    so unset preferences keep the historical all-RAM behavior bit for bit.
    """
    base = total_ram
    if cap_bytes is not None:
        try:
            cap = int(cap_bytes)
        except (TypeError, ValueError):
            cap = 0
        if cap > 0:
            base = min(base, cap)
    return base * _PREDICTIVE_RAM_RATIO if base > 0 else float("inf")


def _live_dispatch_budget(
    pool,
    total_ram: int,
    memory_budget_bytes: int | None,
) -> float:
    """Predictive dispatch ceiling that avoids double-counting our own pool RSS.

    ``psutil.virtual_memory().available`` already excludes RAM currently held by
    our running worker pool. Adding our own RSS back before subtracting the OS
    cushion gives the true total headroom available to LynceusScan; comparing
    ``inflight_bytes + cand_est`` against ``min(user_pred, live_headroom)``
    prevents the feedback spiral where launching 2 workers shrinks ``available``
    and starves the remaining workers, while still reacting immediately when
    external OS processes consume RAM.
    """
    user_pred = _predictive_budget(total_ram, memory_budget_bytes)
    if memory_budget_bytes is None:
        return user_pred
    try:
        ceiling = int(memory_budget_bytes)
    except (TypeError, ValueError):
        return user_pred
    if ceiling <= 0:
        return user_pred
    try:
        avail = int(psutil.virtual_memory().available)
    except (psutil.Error, OSError, AttributeError):
        return user_pred
    if avail <= 0:
        return user_pred
    own_bytes = int((_sample_memory_mb() + _sample_pool_memory_mb(pool)) * 1024 * 1024)
    live_headroom = max(
        _ADAPTIVE_BUDGET_FLOOR_BYTES,
        avail + own_bytes - _OS_RAM_CUSHION_BYTES,
    )
    return float(min(user_pred, live_headroom))


def _project_inflight_bytes(
    tasks,
    est_cache: dict[str, int] | None = None,
    worker_share: int | None = None,
) -> int:
    """Sum of the estimated working set of the given in-flight tasks."""
    if est_cache is not None:
        return sum(_resolve_task_est(t, est_cache, worker_share) for t in tasks)
    return sum(_task_est_bytes(t, worker_share) for t in tasks)


def _dispatch_allowed(est_bytes: int, inflight_bytes: int, budget: int) -> bool:
    """Predictive dispatch gate.

    A task with no estimate always fits. An oversized tile whose estimate
    alone exceeds the budget runs anyway (nothing better to do with its
    working set); otherwise the projected in-flight sum must stay in budget.
    """
    if not est_bytes:
        return True
    return inflight_bytes == 0 or inflight_bytes + est_bytes <= budget


def _effective_pool_workers(
    pool,
    workers: int,
    *,
    _state: dict | None = None,
) -> int:
    """Return active workers after applying the memory throttle."""
    vm = psutil.virtual_memory()
    total_ram = vm.total
    if total_ram <= 0:
        return workers
    cur_mb = _sample_memory_mb() + _sample_pool_memory_mb(pool)
    cur_bytes = cur_mb * 1024 * 1024
    pool_ratio = cur_bytes / total_ram
    sys_ratio = (total_ram - vm.available) / total_ram if vm.available >= 0 else 0.0
    # Only let external OS memory pressure force a hard throttle when available
    # RAM is genuinely scarce (<1.5 GiB or >= critical threshold); otherwise let
    # LynceusScan's own pool footprint govern the 60%/75%/85% staircase.
    low_avail = 0 <= vm.available < int(1.5 * 1024**3)
    eff_sys_ratio = sys_ratio if (sys_ratio >= _MEMORY_RATIO_CRITICAL or low_avail) else 0.0
    ratio = max(pool_ratio, eff_sys_ratio)
    prev_tier = _state.get("tier") if _state is not None else None

    if ratio >= _MEMORY_RATIO_CRITICAL:
        if prev_tier != "critical":
            logger.warning(
                f"[Executor] Critical memory pressure ({ratio:.0%} >= "
                f"{_MEMORY_RATIO_CRITICAL:.0%}) -> serializing to 1 worker"
            )
            if _state is not None:
                _state["tier"] = "critical"
        return 1
    if ratio >= _MEMORY_RATIO_HARD_LIMIT:
        if prev_tier != "hard":
            logger.warning(
                f"[Executor] Memory throttle: {cur_mb:.0f}MB / "
                f"{total_ram / (1024**2):.0f}MB (sys {sys_ratio:.0%}) >= "
                f"{_MEMORY_RATIO_HARD_LIMIT:.0%} limit -> min {_MIN_ACTIVE_WORKERS} workers"
            )
            if _state is not None:
                _state["tier"] = "hard"
        return _MIN_ACTIVE_WORKERS
    # Scale linearly between the normal threshold and the hard limit.
    if ratio <= _MEMORY_RATIO_SOFT_START:
        if prev_tier in ("critical", "hard"):
            logger.info(
                "[Executor] Memory pressure cleared (%.0f%%) -> restoring %d workers",
                ratio * 100.0,
                workers,
            )
        if _state is not None:
            _state["tier"] = "normal"
        return workers
    if _state is not None:
        _state["tier"] = "soft"
    span = _MEMORY_RATIO_HARD_LIMIT - _MEMORY_RATIO_SOFT_START
    fraction = max(0.0, 1.0 - (ratio - _MEMORY_RATIO_SOFT_START) / span)
    return max(_MIN_ACTIVE_WORKERS, int(workers * fraction))


def _resolve_task_est(
    task: Task,
    est_cache: dict[str, int],
    worker_share: int | None,
) -> int:
    est = est_cache.get(task.task_id)
    if est is None:
        est = _task_est_bytes(task, worker_share)
        est_cache[task.task_id] = est
    return est


def _build_dependents_index(tasks: list[Task]) -> dict[str, list[Task]]:
    """Build reverse adjacency map ``dep_id -> [dependent tasks]`` in O(V + E)."""
    dependents: dict[str, list[Task]] = {}
    for task in tasks:
        for dep_id in task.deps:
            dependents.setdefault(dep_id, []).append(task)
    return dependents


def _compute_task_priorities(
    tasks: list[Task],
    dependents: dict[str, list[Task]],
) -> dict[str, float]:
    """Compute bottom-level critical-path work for each DAG task in O(V + E)."""
    tasks_by_id = {t.task_id: t for t in tasks}
    memo: dict[str, float] = {}
    visiting: set[str] = set()

    def _own_work(task: Task) -> float:
        base = float(max(1, int(getattr(task, "weight", 0) or 0)))
        if task.kind == "tile":
            try:
                tile_f = float(getattr(task, "tile_f", 0.0) or 0.0)
            except (TypeError, ValueError):
                tile_f = 0.0
            scale = max(0.25, tile_f if tile_f > 0.0 else 1.0)
            return base * scale
        return base

    def _cp(tid: str) -> float:
        cached = memo.get(tid)
        if cached is not None:
            return cached
        if tid in visiting:
            return 0.0
        task = tasks_by_id.get(tid)
        if task is None:
            return 0.0
        visiting.add(tid)
        child_max = 0.0
        for dep_task in dependents.get(tid, ()):
            val = _cp(dep_task.task_id)
            if val > child_max:
                child_max = val
        visiting.remove(tid)
        total = _own_work(task) + child_max
        memo[tid] = total
        return total

    for task in tasks:
        _cp(task.task_id)
    return memo


def _release_task_dependents(
    task_id: str,
    dep_failed: bool,
    tasks: list[Task],
    dependents: dict[str, list[Task]],
    completed: set[str],
    failed: set[str],
    poisoned: set[str],
    ready: list[Task],
    progress_callback: Callable[[int, int, Task, bool, Exception | None], None] | None,
) -> None:
    """Release tasks waiting on ``task_id`` and propagate failure cascades."""
    for other in dependents.get(task_id, ()):
        if task_id not in other.deps:
            continue
        other.deps.discard(task_id)
        if dep_failed:
            poisoned.add(other.task_id)
        if not other.deps and other.task_id not in completed:
            if other.task_id in poisoned:
                completed.add(other.task_id)
                failed.add(other.task_id)
                if progress_callback is not None:
                    progress_callback(len(completed), len(tasks), other, False, None)
                _release_task_dependents(
                    other.task_id,
                    True,
                    tasks,
                    dependents,
                    completed,
                    failed,
                    poisoned,
                    ready,
                    progress_callback,
                )
            else:
                ready.append(other)


def _is_budget_refusal(exc: Exception | None) -> bool:
    """True when a barrier refused early due to a per-worker RAM share limit."""
    if not isinstance(exc, ValueError):
        return False
    msg = str(exc)
    return (
        ("above the ~" in msg and "budget" in msg)
        or "above the per-worker grid budget" in msg
    )


def _patch_solo_budget_in_value(value, solo_budget: int) -> tuple[object, bool]:
    """Recursively raise ``_raster_grid_memory_budget_bytes`` inside nested tuples/dicts."""
    if isinstance(value, dict) and "_raster_grid_memory_budget_bytes" in value:
        cur = int(value.get("_raster_grid_memory_budget_bytes") or 0)
        if solo_budget > cur:
            patched = dict(value)
            patched["_raster_grid_memory_budget_bytes"] = int(solo_budget)
            return patched, True
        return value, False
    if isinstance(value, tuple):
        out = []
        changed = False
        for item in value:
            patched_item, item_changed = _patch_solo_budget_in_value(item, solo_budget)
            out.append(patched_item)
            changed = changed or item_changed
        return (tuple(out), True) if changed else (value, False)
    return value, False


def _solo_args_with_full_budget(
    args: tuple, memory_budget_bytes: int | None
) -> tuple:
    """Elevate per-worker grid budget in a barrier ctx dict when running solo."""
    try:
        explicit = (
            int(memory_budget_bytes)
            if memory_budget_bytes is not None and int(memory_budget_bytes) > 0
            else 0
        )
    except (TypeError, ValueError):
        explicit = 0
    try:
        total_ram = int(psutil.virtual_memory().total)
    except Exception:
        total_ram = 0
    if explicit > 0:
        ceiling = explicit
    elif total_ram > 0:
        ceiling = max(
            default_memory_budget_bytes(),
            int(total_ram * _PREDICTIVE_RAM_RATIO),
        )
    else:
        ceiling = default_memory_budget_bytes()
    if total_ram > 0:
        safe_ram = max(
            _ADAPTIVE_BUDGET_FLOOR_BYTES, total_ram - _OS_RAM_CUSHION_BYTES
        )
        solo_budget = min(ceiling, safe_ram)
    else:
        solo_budget = ceiling
    if solo_budget <= 0 or not isinstance(args, tuple):
        return args
    patched, changed = _patch_solo_budget_in_value(args, int(solo_budget))
    return patched if changed else args


def _pump_ready_tasks(
    pool,
    ready: list[Task],
    in_flight: dict[object, Task],
    futures_by_id: dict[str, object],
    dispatch_ts: dict[str, float],
    completions: queue.Queue[tuple[str, Exception | None]],
    est_cache: dict[str, int],
    worker_share: int | None,
    limit: int,
    memory_budget_bytes: int | None,
    on_task_start: Callable[[Task], None] | None,
    solo_pending: set[str] | None = None,
    dispatch_budget: float | None = None,
    priorities: dict[str, float] | None = None,
) -> None:
    if not ready or len(in_flight) >= limit:
        return
    if solo_pending and any(t.task_id in solo_pending for t in in_flight.values()):
        return
    if dispatch_budget is not None:
        pred_budget = dispatch_budget
    else:
        vm = psutil.virtual_memory()
        pred_budget = _predictive_budget(vm.total, memory_budget_bytes)
    inflight_bytes = _project_inflight_bytes(
        in_flight.values(), est_cache, worker_share
    )
    if priorities is not None:
        ready.sort(
            key=lambda t: (
                1 if t.kind == "barrier" else 0,
                priorities.get(t.task_id, 0.0),
                t.weight,
                _resolve_task_est(t, est_cache, worker_share),
            ),
        )
    else:
        ready.sort(
            key=lambda t: (t.weight, _resolve_task_est(t, est_cache, worker_share)),
        )
    while len(in_flight) < limit and ready:
        pick_idx = -1
        for idx in range(len(ready) - 1, -1, -1):
            cand = ready[idx]
            if solo_pending and cand.task_id in solo_pending and in_flight:
                continue
            cand_est = _resolve_task_est(cand, est_cache, worker_share)
            if _dispatch_allowed(cand_est, inflight_bytes, pred_budget):
                pick_idx = idx
                break
        if pick_idx < 0:
            break
        task = ready.pop(pick_idx)
        is_solo = bool(solo_pending and task.task_id in solo_pending)
        est = _resolve_task_est(task, est_cache, worker_share)
        if on_task_start is not None:
            on_task_start(task)
        dispatch_ts[task.task_id] = time.monotonic()
        call_args = (
            _solo_args_with_full_budget(task.args, memory_budget_bytes)
            if is_solo
            else task.args
        )
        future = pool.apply_async(
            task.fn,
            call_args,
            callback=lambda _result, tid=task.task_id: completions.put(
                (tid, None)
            ),
            error_callback=lambda e, tid=task.task_id: completions.put((tid, e)),
        )
        in_flight[future] = task
        futures_by_id[task.task_id] = future
        inflight_bytes += est
        if is_solo:
            break


def _consume_task_completion(
    tid: str,
    exc: Exception | None,
    *,
    pool,
    tasks: list[Task],
    dependents: dict[str, list[Task]],
    tasks_by_id: dict[str, Task],
    futures_by_id: dict[str, object],
    in_flight: dict[object, Task],
    completed: set[str],
    failed: set[str],
    poisoned: set[str],
    ready: list[Task],
    results: dict[str, object],
    outputs: dict[str, dict],
    tile_results: list[dict],
    dispatch_ts: dict[str, float],
    task_secs: dict[str, float],
    busy: dict[str, float],
    est_cache: dict[str, int],
    worker_share: int | None,
    memory_budget_bytes: int | None,
    peak_memory_mb: float,
    on_barrier_done: Callable[[Task, dict], None] | None,
    progress_callback: Callable[[int, int, Task, bool, Exception | None], None] | None,
    oom_retried: set[str] | None = None,
    solo_pending: set[str] | None = None,
) -> float:
    task = tasks_by_id[tid]
    future = futures_by_id.pop(tid)
    del in_flight[future]

    if (
        (isinstance(exc, MemoryError) or _is_budget_refusal(exc))
        and oom_retried is not None
        and solo_pending is not None
        and tid not in oom_retried
    ):
        oom_retried.add(tid)
        solo_pending.add(tid)
        dispatch_ts.pop(tid, None)
        ready.append(task)
        reason = "MemoryError" if isinstance(exc, MemoryError) else "per-worker RAM budget"
        logger.warning(
            f"[Executor] Task {tid} hit {reason}; scheduling solo retry with full budget"
        )
        return peak_memory_mb

    if solo_pending is not None:
        solo_pending.discard(tid)
    completed.add(tid)

    started = dispatch_ts.pop(tid, None)
    if started is not None:
        secs = time.monotonic() - started
        task_secs[tid] = secs
        busy[task.kind] = busy.get(task.kind, 0.0) + secs

    if exc is not None:
        failed.add(tid)
        if isinstance(exc, MemoryError):
            est_mb = _resolve_task_est(task, est_cache, worker_share) / (1024 * 1024)
            budget_mb = _predictive_budget(
                psutil.virtual_memory().total, memory_budget_bytes
            ) / (1024 * 1024)
            logger.error(
                f"[Executor] Task {tid} ran out of memory "
                f"(est. working set {est_mb:.0f} MB vs "
                f"{budget_mb:.0f} MB dispatch budget)"
            )
        else:
            logger.error(f"[Executor] Task {tid} failed: {exc}")
    else:
        result = future.get()
        results[tid] = result
        if task.kind == "tile":
            tile_results.append(result)
        elif task.kind == "barrier" and isinstance(result, dict):
            outputs[task.iid] = result
            if on_barrier_done is not None:
                try:
                    on_barrier_done(task, result)
                except Exception:
                    logger.exception(
                        f"[Executor] on_barrier_done failed for {tid}"
                    )

    if len(completed) % _MEMORY_SAMPLE_EVERY == 0:
        cur = _sample_memory_mb() + _sample_pool_memory_mb(pool)
        if cur > peak_memory_mb:
            peak_memory_mb = cur

    _release_task_dependents(
        tid,
        exc is not None,
        tasks,
        dependents,
        completed,
        failed,
        poisoned,
        ready,
        progress_callback,
    )

    if progress_callback is not None:
        progress_callback(len(completed), len(tasks), task, exc is None, exc)
    return peak_memory_mb


def _summarize_dag_run(
    tasks: list[Task],
    failed: set[str],
    busy: dict[str, float],
    task_secs: dict[str, float],
    t_start: float,
    workers: int,
    peak_memory_mb: float,
    tile_results: list[dict],
) -> dict:
    wall = max(0.0, time.monotonic() - t_start)
    tile_busy = busy.get("tile", 0.0)
    barrier_busy = busy.get("barrier", 0.0)
    total_busy = tile_busy + barrier_busy
    # Configured workers, not throttle-effective ones: occupancy
    # under-reports saturation whenever a throttle engaged.
    denom = wall * workers if workers else 0.0
    occupancy = (total_busy / denom) if denom > 0 else 0.0

    tile_weights = sorted(
        ((t.task_id, t.weight) for t in tasks if t.kind == "tile" and t.weight),
        key=lambda kv: -kv[1],
    )
    stats = {
        "wall_s": round(wall, 3),
        "workers": workers,
        "tasks_total": len(tasks),
        "tasks_failed": len(failed),
        "busy_s": round(total_busy, 3),
        "busy_tile_s": round(tile_busy, 3),
        "busy_barrier_s": round(barrier_busy, 3),
        "occupancy": round(occupancy, 4),
        "peak_memory_mb": round(peak_memory_mb, 1),
        "task_seconds": {k: round(v, 4) for k, v in task_secs.items()},
    }

    last_run_stats.clear()
    last_run_stats.update(stats)

    slowest = sorted(task_secs.items(), key=lambda kv: -kv[1])[:5]
    slow_txt = ", ".join(f"{k}={v:.1f}s" for k, v in slowest) or "n/a"
    w_max = tile_weights[0][1] if tile_weights else 0
    w_min = tile_weights[-1][1] if tile_weights else 0
    w_imbalance = (w_max / w_min) if w_min > 0 else 0
    logger.info(
        f"[Executor] tasks={len(tasks)} wall={wall:.1f}s "
        f"busy={total_busy:.1f}s (tiles {tile_busy:.1f}s / "
        f"barriers {barrier_busy:.1f}s) on {workers} workers -> "
        f"{occupancy * 100:.0f}% pool | peak RAM {peak_memory_mb:.0f} MB | "
        f"slowest: {slow_txt} | "
        f"tile weight: min={w_min:,} max={w_max:,} imbalance={w_imbalance:.1f}x"
    )

    tile_results.sort(key=lambda r: (r.get("node", ""), r.get("tile_id", "")))
    return stats


def run_dag(
    pool,
    tasks: list[Task],
    progress_callback: Callable[[int, int, Task, bool, Exception | None], None] | None = None,
    on_task_start: Callable[[Task], None] | None = None,
    cancel_flag: Callable[[], bool] | None = None,
    pause_flag: Callable[[], bool] | None = None,
    memory_budget_bytes: int | None = None,
    on_barrier_done: Callable[[Task, dict], None] | None = None,
    on_heartbeat: Callable[[int, int, int, list[str]], None] | None = None,
) -> tuple[dict, list[dict], int, dict]:
    """Execute the DAG while keeping the worker pool busy.

    Returns ``(outputs, tile_results, failed, stats)`` for successful barriers,
    tile-task results, failed tasks including dependency cascades, and metrics.

    Callbacks run in the execution thread. ``on_task_start`` fires when a task
    is submitted; ``progress_callback`` fires when a task reaches a final state
    (with the exception on failure, None for dependency cascades);
    ``on_barrier_done`` fires at each successful barrier completion with the
    barrier payload, so callers can publish products incrementally instead of
    waiting for the whole DAG (the final ``outputs`` still carry everything).

    ``cancel_flag`` stops dispatch and marks pending tasks. ``pause_flag``
    stops dispatch while allowing in-flight tasks to complete.
    ``memory_budget_bytes`` caps the predictive dispatch budget (an explicit
    performance preference only tightens the gate; None keeps the
    historical all-RAM behavior).
    """
    if not tasks:
        return {}, [], 0, {}

    workers = getattr(pool, "_processes", None) or (os.cpu_count() or 4)
    tasks_by_id = {t.task_id: t for t in tasks}
    dependents = _build_dependents_index(tasks)
    task_priorities = _compute_task_priorities(tasks, dependents)
    ready: list[Task] = [t for t in tasks if not t.deps]
    if not ready:
        raise RuntimeError("Pipeline task graph has a cycle or invalid dependencies")
    completed: set[str] = set()
    failed: set[str] = set()
    results: dict[str, object] = {}
    outputs: dict[str, dict] = {}
    tile_results: list[dict] = []

    in_flight: dict[object, Task] = {}
    futures_by_id: dict[str, object] = {}
    completions: queue.Queue[tuple[str, Exception | None]] = queue.Queue()

    t_start = time.monotonic()
    last_progress_ts = t_start
    last_heartbeat_ts = t_start
    dispatch_ts: dict[str, float] = {}
    busy: dict[str, float] = {"tile": 0.0, "barrier": 0.0}
    task_secs: dict[str, float] = {}
    peak_memory_mb = _sample_memory_mb()
    poisoned: set[str] = set()
    oom_retried: set[str] = set()
    solo_pending: set[str] = set()
    throttle_state = {"tier": "normal"}
    start_full = False
    if memory_budget_bytes is not None:
        try:
            avail_now = int(psutil.virtual_memory().available)
        except (psutil.Error, OSError, AttributeError):
            avail_now = 0
        start_full = avail_now >= 2 * _OS_RAM_CUSHION_BYTES
    scaler = AdaptiveWorkerScaler(workers, start_full=start_full)
    effective_limit = scaler.step(pool, throttle_state)
    last_throttle_sample = len(completed)
    try:
        total_ram_bytes = int(psutil.virtual_memory().total)
    except (psutil.Error, OSError, AttributeError):
        total_ram_bytes = 0
    dispatch_budget = _live_dispatch_budget(
        pool, total_ram_bytes, memory_budget_bytes
    )

    # Barrier input files are complete once their tasks are dispatchable,
    # so estimates are stable per task: resolve once, reuse everywhere.
    # The per-worker share mirrors the writers' own budget, so the mode
    # the estimate assumes (direct need vs window peak) is the mode that
    # runs.
    est_cache: dict[str, int] = {}
    try:
        _share = int(memory_budget_bytes or 0) // max(1, int(workers))
    except (TypeError, ValueError):
        _share = 0
    worker_share = _share if _share > 0 else None

    def _consume(tid: str, exc: Exception | None) -> float:
        return _consume_task_completion(
            tid,
            exc,
            pool=pool,
            tasks=tasks,
            dependents=dependents,
            tasks_by_id=tasks_by_id,
            futures_by_id=futures_by_id,
            in_flight=in_flight,
            completed=completed,
            failed=failed,
            poisoned=poisoned,
            ready=ready,
            results=results,
            outputs=outputs,
            tile_results=tile_results,
            dispatch_ts=dispatch_ts,
            task_secs=task_secs,
            busy=busy,
            est_cache=est_cache,
            worker_share=worker_share,
            memory_budget_bytes=memory_budget_bytes,
            peak_memory_mb=peak_memory_mb,
            on_barrier_done=on_barrier_done,
            progress_callback=progress_callback,
            oom_retried=oom_retried,
            solo_pending=solo_pending,
        )

    while len(completed) < len(tasks):
        if cancel_flag and cancel_flag():
            # No pool teardown here by design (the pool is controller-owned
            # and reused): in-flight futures drain via their callbacks while
            # every pending task is marked failed below.
            for task in tasks:
                if task.task_id not in completed:
                    completed.add(task.task_id)
                    failed.add(task.task_id)
            break

        if pause_flag and pause_flag():
            while in_flight and not (cancel_flag and cancel_flag()):
                try:
                    tid, exc = completions.get(timeout=0.5)
                except queue.Empty:
                    continue
                peak_memory_mb = _consume(tid, exc)
                last_progress_ts = time.monotonic()

            while pause_flag and pause_flag() and not (cancel_flag and cancel_flag()):
                time.sleep(0.1)
            last_progress_ts = time.monotonic()
            continue

        sample_stride = (
            1
            if (effective_limit < workers and throttle_state.get("tier") == "normal")
            else _MEMORY_SAMPLE_EVERY
        )
        if len(completed) - last_throttle_sample >= sample_stride:
            prev_oom_count = len(oom_retried)
            effective_limit = scaler.step(pool, throttle_state)
            if prev_oom_count > 0 and throttle_state.get("tier") != "normal":
                effective_limit = min(effective_limit, scaler.on_oom())
            dispatch_budget = _live_dispatch_budget(
                pool, total_ram_bytes, memory_budget_bytes
            )
            last_throttle_sample = len(completed)

        _pump_ready_tasks(
            pool,
            ready,
            in_flight,
            futures_by_id,
            dispatch_ts,
            completions,
            est_cache,
            worker_share,
            effective_limit,
            memory_budget_bytes,
            on_task_start,
            solo_pending=solo_pending,
            dispatch_budget=dispatch_budget,
            priorities=task_priorities,
        )
        if not in_flight and not ready:
            raise RuntimeError("Pipeline stalled (dependency cycle?)")
        try:
            tid, exc = completions.get(timeout=0.5)
        except queue.Empty:
            if on_heartbeat is not None and in_flight:
                now_hb = time.monotonic()
                if (
                    (now_hb - last_progress_ts) >= 2.5
                    and (now_hb - last_heartbeat_ts) >= 2.0
                ):
                    active_barriers = [
                        task.iid
                        for task in in_flight.values()
                        if task.kind == "barrier"
                    ]
                    try:
                        on_heartbeat(
                            len(completed),
                            len(tasks),
                            len(in_flight),
                            active_barriers,
                        )
                    except Exception as exc_hb:
                        logger.debug("DAG heartbeat callback failed: %s", exc_hb)
                    last_heartbeat_ts = now_hb
            continue
        peak_memory_mb = _consume(tid, exc)
        last_progress_ts = time.monotonic()

    final_memory = _sample_memory_mb() + _sample_pool_memory_mb(pool)
    if final_memory > peak_memory_mb:
        peak_memory_mb = final_memory

    stats = _summarize_dag_run(
        tasks, failed, busy, task_secs, t_start, workers, peak_memory_mb, tile_results
    )
    return outputs, tile_results, len(failed), stats
