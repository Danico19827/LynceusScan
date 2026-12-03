# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Memory budgeting, admission guards, and windowed peak estimation for rasters."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import numpy as np

from lynceus.processing.raster_io import _mosaic_plan

logger = logging.getLogger(__name__)

RASTER_CELL_SIZE = 1.0
RASTER_GRID_BYTES_PER_CELL = 32
DEFAULT_RASTER_GRID_BUDGET_BYTES = 512 * 1024 * 1024
POINT_GRID_BYTES_PER_CELL = 96
NODATA = -9999.0
GROUND_CLASS = 2

_GRID_BUDGET_FLOOR_BYTES = 64 * 1024 * 1024
"""Floor for per-worker grid budgets: instantaneous free RAM collapses
under page-cache pressure (dozens of GB streaming through workers) and
must never refuse grids that fit the configured share. Genuinely huge
grids still refuse against the configured cap."""

_GRID_BUDGET_RETRIES = 3
_GRID_BUDGET_RETRY_S = 10.0
"""Transient-pressure backoff: a refused grid waits for siblings to drain
before failing, so legitimate work survives a hot minute (slower, never
dead) while real exhaustion still reports with numbers."""


def _raster_attr(name: str, default):
    """Resolve an attribute through ``lynceus.processing.raster`` when loaded."""
    mod = sys.modules.get("lynceus.processing.raster")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _free_bytes_now() -> int | None:
    """Free RAM right now, or None when unreadable."""
    from lynceus.processing.hardware import available_memory_bytes

    return available_memory_bytes()


def _stable_grid_budget(memory_budget_bytes: int | None) -> tuple[int, str]:
    """Per-worker grid budget plus a forensics note (both numbers).

    The configured share is stable across the run; the free-RAM term only
    ever lowers it to the floor, so a hot page cache cannot zero it.
    Returns ``(budget, detail)`` with ``configured=XMiB/free=YMiB``.
    """
    configured = (
        int(memory_budget_bytes)
        if memory_budget_bytes is not None and int(memory_budget_bytes) > 0
        else DEFAULT_RASTER_GRID_BUDGET_BYTES
    )
    free = _raster_attr("_free_bytes_now", _free_bytes_now)()
    if free is None:
        return max(1, configured), f"configured={configured // (1024 ** 2)}MiB"
    floor = _raster_attr("_GRID_BUDGET_FLOOR_BYTES", _GRID_BUDGET_FLOOR_BYTES)
    headroom = max(free // 4, floor)
    budget = max(1, min(configured, headroom))
    detail = (f"configured={configured // (1024 ** 2)}MiB/"
              f"free={free // (1024 ** 2)}MiB")
    return budget, detail


def _format_grid_budget_suggestions(
    estimated_bytes: int,
    budget_bytes: int,
    *,
    resolution_m: float | None = None,
    param_name: str | None = None,
    tile_size_m: float | None = None,
    workers: int | None = None,
) -> str:
    """Compute actionable parameter adjustments to fit within grid RAM budget."""
    ratio = float(estimated_bytes) / float(max(1, int(budget_bytes)))
    scale = math.sqrt(max(1.0, ratio))
    actions: list[str] = []
    if resolution_m is not None and math.isfinite(resolution_m) and resolution_m > 0:
        # Step slightly above exact sqrt(ratio) so snapping doesn't land over budget.
        raw_res = resolution_m * scale * 1.05
        suggested_res = math.ceil(raw_res * 20.0) / 20.0 if raw_res < 1.0 else round(raw_res, 2)
        if suggested_res <= resolution_m:
            suggested_res = round(resolution_m * 1.5, 3)
        label = param_name or "cell_size"
        actions.append(
            f"increase '{label}' from {resolution_m:g} m to >= {suggested_res:g} m"
        )
    if tile_size_m is not None and math.isfinite(tile_size_m) and tile_size_m > 0:
        raw_tile = (tile_size_m / scale) * 0.95
        suggested_tile = max(1.0, math.floor(raw_tile / 10.0) * 10.0 if raw_tile >= 20.0 else math.floor(raw_tile))
        actions.append(
            f"reduce tile_size_m from {tile_size_m:g} m to <= {suggested_tile:g} m"
        )
    if workers is not None and int(workers) > 1:
        suggested_workers = max(1, int(int(workers) // max(1, math.ceil(ratio))))
        actions.append(
            f"reduce worker count from {int(workers)} to <= {suggested_workers}"
        )
    else:
        actions.append("reduce worker count / increase per-worker RAM budget")
    return "Suggested action: " + ", or ".join(actions) + "."


def _admit_grid(
    estimated_bytes: int,
    memory_budget_bytes: int | None,
    describe: str,
    *,
    node_id: str | None = None,
    param_name: str | None = None,
    resolution_m: float | None = None,
    tile_size_m: float | None = None,
    workers: int | None = None,
) -> int:
    """Return a budget covering ``estimated_bytes`` or raise with numbers.

    Transient pressure waits (bounded retries holding a pool slot:
    backpressure, not idleness); genuine exhaustion raises a ValueError
    carrying required/configured/free so F0 persists the real cause.
    """
    import time

    budget, detail = _stable_grid_budget(memory_budget_bytes)
    if estimated_bytes <= budget:
        return budget
    configured = (
        int(memory_budget_bytes)
        if memory_budget_bytes is not None and int(memory_budget_bytes) > 0
        else DEFAULT_RASTER_GRID_BUDGET_BYTES
    )
    if estimated_bytes <= configured:
        retries = _raster_attr("_GRID_BUDGET_RETRIES", _GRID_BUDGET_RETRIES)
        retry_s = _raster_attr("_GRID_BUDGET_RETRY_S", _GRID_BUDGET_RETRY_S)
        for _ in range(retries):
            logger.warning(
                "Grid budget exceeded (%s needs %s; %s): waiting for RAM",
                describe, f"{estimated_bytes // (1024 ** 2)}MiB", detail,
            )
            time.sleep(retry_s)
            budget, detail = _stable_grid_budget(memory_budget_bytes)
            if estimated_bytes <= budget:
                return budget
    prefix = f"Node {node_id}: " if node_id else ""
    suggestions = _format_grid_budget_suggestions(
        estimated_bytes,
        budget,
        resolution_m=resolution_m,
        param_name=param_name,
        tile_size_m=tile_size_m,
        workers=workers,
    )
    raise ValueError(
        f"{prefix}{describe} would require {estimated_bytes // (1024 ** 2):,} MiB, "
        f"above the per-worker grid budget ({budget // (1024 ** 2):,} MiB; "
        f"{detail}). {suggestions}"
    )


def _point_grid_shape(
    x: np.ndarray,
    y: np.ndarray,
    cell_size: float,
    memory_budget_bytes: int | None,
    method: str,
    tile_id: str | None,
) -> tuple[float, float, int, int]:
    """Validate point-derived raster dimensions before allocating grid arrays."""
    try:
        resolution = float(cell_size)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{method} cell size must be numeric") from exc
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError(
            f"{method} cell size must be finite and greater than 0; got {cell_size!r}"
        )
    if x.size == 0 or y.size == 0:
        return 0.0, 0.0, 1, 1

    x0, y0 = float(np.min(x)), float(np.min(y))
    x_max, y_max = float(np.max(x)), float(np.max(y))
    if not all(math.isfinite(value) for value in (x0, y0, x_max, y_max)):
        raise ValueError(f"{method} received non-finite point coordinates")
    col_ratio = (x_max - x0) / resolution
    row_ratio = (y_max - y0) / resolution
    if not math.isfinite(col_ratio) or not math.isfinite(row_ratio):
        raise ValueError(f"{method} grid dimensions are not finite")
    cols = max(1, math.ceil(col_ratio) + 1)
    rows = max(1, math.ceil(row_ratio) + 1)
    estimated_bytes = rows * cols * POINT_GRID_BYTES_PER_CELL
    label = f" for tile {tile_id}" if tile_id else ""
    tile_span = float(max(x_max - x0, y_max - y0))
    _admit_grid(
        estimated_bytes, memory_budget_bytes,
        f"{method} grid{label} at {resolution:g} m "
        f"({rows:,} x {cols:,} cells)",
        param_name="cell_size",
        resolution_m=resolution,
        tile_size_m=tile_span if tile_span > 0.0 else None,
    )
    return x0, y0, cols, rows



def _guard_raster_alloc(width: int, height: int, bands: int, path) -> None:
    """Refuse single-array raster reads that cannot fit RAM (legibly).

    Tiling covers point clouds; raster barriers read whole bands. A
    Sentinel-2 scale array would swap the machine instead of failing the
    node: fail fast with the shortfall named. Windowed reads arrive
    post-MVP.
    """
    need = max(0, int(width)) * max(0, int(height)) * max(1, int(bands)) * 4
    try:
        import psutil

        available = int(psutil.virtual_memory().available)
    except Exception:
        return
    if available > 0 and need > available // 2:
        raise RuntimeError(
            f"{Path(path).name} needs ~{need // (1024 ** 2)} MiB for one "
            f"read with ~{available // (1024 ** 2)} MiB RAM available: "
            "too large for a single read (windowed processing arrives "
            "post-MVP)"
        )


_MERGE_WORKING_COPIES = 3
"""Full-mosaic temporaries of the direct merge (rio result + crop + write)."""

#: Full-mosaic temporaries of the finishing ops (per float32 cell):
#: hole fill ~9 (distance float64 + indices int64x2 + filled + meters),
#: Gaussian smooth ~8 (mask + data + two smoothed + result),
#: median ~2 (banded full copies).
_FINISH_OP_COPIES = {"fill": 9.0, "smooth": 8.0, "median": 2.0}


def _finish_copies(fill_dist_m: float = 0.0, smooth_sigma: float = 0.0,
                   median_size: int = 0) -> float:
    """Working-set model of finish_mosaic's direct path (float32 cells).

    Shared by the full-fit check and the honest refusal so both agree on
    what "fits" means; the windowed writer needs none of this (bounded
    windows by construction).
    """
    copies = float(_MERGE_WORKING_COPIES)
    try:
        if float(fill_dist_m) > 0:
            copies += _FINISH_OP_COPIES["fill"]
        if float(smooth_sigma) > 0:
            copies += _FINISH_OP_COPIES["smooth"]
        if int(median_size) > 1:
            copies += _FINISH_OP_COPIES["median"]
    except (TypeError, ValueError):
        pass
    return copies

_WINDOW_WORKING_COPIES = 6
"""Per-window temporaries (composite + op internals + output buffer)."""

_WINDOW_MIN_SIDE = 256
_WINDOW_MAX_SIDE = 4096
"""Window side clamp: the floor guarantees progress on tiny budgets (256 KB
per band); the ceiling keeps file-open churn and per-window overhead sane."""

_VOID_BLOCK = 1024
"""Coarse validity block (px) for window skipping: windows whose expanded
region touches no valid block skip reads and compute exactly. One block
row matches the streaming strip, so occupancy rides the validity scan
for free; 1024 px catches flight gaps, water and tile margins without
drowning uniform-sparse data (which legitimately keeps every window)."""


def mosaic_fits(sources: list[str | Path], copies: float,
                budget_bytes: int | None) -> bool:
    """Whether a full-mosaic array of ``copies`` temporaries fits a budget.

    Introspection only (no pixel reads): union cells × 4 B × bands × copies
    against ``budget_bytes``. Unset budget, heterogeneous sources or any
    doubt fit (legacy direct behavior); the windowed writers decide by data.
    """
    try:
        budget = int(budget_bytes or 0)
    except (TypeError, ValueError):
        return True
    if budget <= 0:
        return True
    plan = _mosaic_plan(sources)
    if "skipped" in plan:
        return True
    need = plan["width"] * plan["height"] * 4 * max(1, plan["count"])
    return need * float(copies) <= budget


def mosaic_need(sources: list[str | Path], copies: float,
                cell_bytes: int = 4) -> int | None:
    """Direct-mode working set in bytes (None on any doubt).

    Union cells × cell bytes × bands × copies from the shared planner
    (headers only, no pixels): the peak the writer WILL hold when the
    full fit goes direct. None on heterogeneous sources, unreadable
    files or junk parameters — the dispatcher keeps its legacy
    input-bytes estimate instead. This is the other half of the
    estimate/mode contract: the gate budgets the peak of the mode that
    actually runs, direct or windowed.
    """
    try:
        copies_f = float(copies)
        cell = int(cell_bytes)
    except (TypeError, ValueError):
        return None
    if copies_f <= 0.0 or cell <= 0:
        return None
    plan = _mosaic_plan(sources)
    if "skipped" in plan:
        return None
    return int(plan["width"] * plan["height"] * cell
               * max(1, plan["count"]) * copies_f)


def window_peak(budget_bytes: int | None, cell_bytes: int = 4) -> int:
    """Windowed-mode peak in bytes for a per-worker budget (0 if unknown).

    Inverts the writer's window sizing: the side holds ``copies`` working
    temporaries inside the budget, so the peak is side² × cell × copies —
    just under the budget by construction. 0 when the budget is unset
    (the writer then goes direct and this model does not apply).
    """
    try:
        budget = int(budget_bytes or 0)
        cell = int(cell_bytes or 4)
    except (TypeError, ValueError):
        return 0
    if budget <= 0 or cell <= 0:
        return 0
    side = _window_side(budget, cell, _WINDOW_WORKING_COPIES)
    return side * side * cell * _WINDOW_WORKING_COPIES


#: Assumed raw-bytes-per-compressed-byte for GeoTIFF inputs (deflate on
#: float32 noise lands ~2-4x; 3.0 leans to refusal, the safe direction).
DECOMPRESS_GUESS = 3.0


def refuse_if_unfit(sources: list[str | Path], copies: float,
                    budget_bytes: int | None, describe: str) -> None:
    """Raise an honest ValueError when a full-array computation cannot fit.

    For heterogeneous inputs there is no union plan, so the need is sized
    from compressed file sizes (``DECOMPRESS_GUESS`` × ``copies`` working
    temporaries). Unset budget or fitting needs pass silently (legacy
    behavior); the alternative to this refusal is an opaque worker
    ``MemoryError`` mid-computation, which F0 then reports without numbers.
    """
    try:
        budget = int(budget_bytes or 0)
    except (TypeError, ValueError):
        return
    if budget <= 0:
        return
    total = 0
    try:
        for path in sources:
            total += Path(path).stat().st_size
    except OSError:
        return
    need = int(total * DECOMPRESS_GUESS * float(copies))
    if need <= budget:
        return
    raise ValueError(
        f"{describe} would need ~{need // (1024 ** 2):,} MiB "
        f"(inputs total ~{total // (1024 ** 2):,} MiB on disk, working "
        "copies included), "
        f"above the ~{budget // (1024 ** 2):,} MiB budget. Wire same-grid "
        "inputs, raise the memory budget, or run fewer products at once."
    )


def _window_side(budget_bytes: int, cell_bytes: int, copies: int) -> int:
    """Square window side holding ``copies`` temporaries inside a budget.

    Rounded down to a multiple of ``_WINDOW_MIN_SIDE`` (256 px, matching
    ``_open_tiled_output`` TIFF block size) so window writes never straddle
    256x256 blocks and force read-decompress-recompress churn on boundaries.
    """
    try:
        budget = int(budget_bytes)
    except (TypeError, ValueError):
        budget = 0
    cells = max(1, budget // max(1, cell_bytes * copies))
    side = (int(math.isqrt(cells)) // _WINDOW_MIN_SIDE) * _WINDOW_MIN_SIDE
    return max(_WINDOW_MIN_SIDE, min(_WINDOW_MAX_SIDE, side))


def _note_bounded(notes, text: str) -> None:
    """Record a bounded-mode notice for the barrier payload (or ignore).

    Writers never touch the UI: they append to the barrier's note list
    and the engine wrapper forwards it. ``None`` keeps writers usable
    standalone (tests, tools).
    """
    if notes is not None:
        try:
            notes.append(text)
        except AttributeError:
            pass


