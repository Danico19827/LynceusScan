# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tile masks, transforms, and per-tile raster/count accumulators."""

from __future__ import annotations

import math

import numpy as np
from affine import Affine

from lynceus.processing.raster.budget import (
    NODATA,
    RASTER_CELL_SIZE,
    RASTER_GRID_BYTES_PER_CELL,
    _admit_grid,
)

def _crs_value(crs: str | None) -> str | None:
    """Normalize tiler CRS values for rasterio."""
    if not crs or crs == "Unknown":
        return None
    return crs


# ---------------------------------------------------------------------------
# Per-tile rasterization masks.
# ---------------------------------------------------------------------------

def core_mask(x: np.ndarray, y: np.ndarray, tile: dict) -> np.ndarray:
    """Mask of points inside a tile core (half-open), excluding the buffer.

    The strict core is the right mask for writers whose per-tile partials
    merge back by cell KEY (a frontier cell split between two tiles is
    completed additively): every point lands in exactly one tile. Writers
    whose partials merge as PIXELS (first-wins mosaics) must use
    :func:`extent_mask` instead: the snapped grid can stick out of the
    core, and the strict mask would cut the shared frontier cell in half
    (a one-cell under-dense seam at resolutions that do not divide the
    tile size).
    """
    return (
        (x >= tile["core_x_min"])
        & (x < tile["core_x_max"])
        & (y >= tile["core_y_min"])
        & (y < tile["core_y_max"])
    )


def extent_mask(
    x: np.ndarray, y: np.ndarray, transform, cols: int, rows: int
) -> np.ndarray:
    """Mask of points inside a snapped raster grid (see ``tile_transform``).

    The grid bounds can stick out of the tile core by up to one cell
    (outward snapping keeps neighbors on ONE lattice, so mosaics merge
    exactly). Keeping the strict core would leave the frontier cell shared
    with the neighbor with only this tile's sliver; masking by the grid
    keeps it whole (the buffer holds the neighbor-side points).

    Edges inherit the core's semi-open convention: west/south inclusive,
    east/north exclusive (a point on a far grid limit belongs to the next
    grid and first-wins resolves the ≤1-cell overlap deterministically).
    Both limits compare with the snapping epsilon: a core point lying
    exactly on the south/west line divides to ``rows`` (or ``-0.0``) with
    float dust and would otherwise fall out of its own grid. The
    accumulator clips that index into the edge cell.
    """
    tol = 1e-7  # cells; same epsilon as the snapping, far below LAS scale
    c = (x - transform.c) / transform.a
    r = (transform.f - y) / (-transform.e)
    return (
        (c >= -tol)
        & (c < cols - tol)
        & (r > tol)
        & (r < rows + tol)
    )


def _snap_tile_bounds(tile: dict, x_min: float, x_max: float,
                      y_min: float, y_max: float,
                      resolution: float) -> tuple[float, float, float, float]:
    """Snap tile raster bounds outward to the tiling grid (exact merges).

    A tile size that is not a whole number of cells (100 m tiles at 0.3 m
    = 333.33 cells) leaves neighboring fragments on different sub-pixel
    phases: genuinely unmergeable without resampling, so the merger
    rejects them and the legacy fallback OOMs on big unions. Snapping
    west/south down and east/north up to res multiples from the tiling
    origin (``grid_ox``/``grid_oy``) puts every fragment on ONE exact
    grid at any resolution. Outward (never inward): no point drops out
    of rasterization; the ≤1-cell seam overlap resolves deterministically
    through first-wins merging. Dividing resolutions (1 m, 0.5 m, 2 m)
    snap to identity, bit for bit — the epsilon only absorbs float dust
    on mathematically-integer quotients. Missing anchor keys keep the
    legacy behavior (old manifests, synthetic tiles).
    """
    try:
        ox = float(tile.get("grid_ox"))
        oy = float(tile.get("grid_oy"))
    except (TypeError, ValueError):
        return x_min, x_max, y_min, y_max
    if not (math.isfinite(ox) and math.isfinite(oy)):
        return x_min, x_max, y_min, y_max

    def _snap(value: float, origin: float, down: bool) -> float:
        quotient = (value - origin) / resolution
        # Fixed epsilon: float dust at these magnitudes is ~1e-11 cells
        # (coordinates ~1e7 m in EPSG:3857); 1e-7 cells (~3e-8 m at 0.3 m)
        # sits far below any physically meaningful fraction (LAS stores
        # centimeters) while absorbing inexact-binary resolutions such
        # as 0.1 m. Near-grid origins snap exact.
        eps = 1e-7
        steps = math.floor(quotient + eps) if down else math.ceil(quotient - eps)
        return origin + steps * resolution

    return (
        _snap(x_min, ox, True),
        _snap(x_max, ox, False),
        _snap(y_min, oy, True),
        _snap(y_max, oy, False),
    )


MAX_TILE_GRID_SIDE = 100_000_000


def tile_grid_geometry(
    tile: dict,
    cell_size: float = RASTER_CELL_SIZE,
) -> tuple[Affine, int, int]:
    """Return snapped north-up ``(transform, cols, rows)`` without budget gating."""
    try:
        resolution = float(cell_size)
        bounds = tuple(
            float(tile[key])
            for key in ("core_x_min", "core_x_max", "core_y_min", "core_y_max")
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Tile raster bounds and cell size must be numeric") from exc
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError(
            f"Raster cell size must be finite and greater than 0; got {cell_size!r}"
        )
    if not all(math.isfinite(value) for value in bounds):
        raise ValueError("Tile raster bounds must be finite")

    x_min, x_max, y_min, y_max = bounds
    width = x_max - x_min
    height = y_max - y_min
    if width < 0 or height < 0:
        raise ValueError("Tile raster bounds have a negative extent")
    x_min, x_max, y_min, y_max = _snap_tile_bounds(
        tile, x_min, x_max, y_min, y_max, resolution)
    width = x_max - x_min
    height = y_max - y_min
    col_ratio = width / resolution
    row_ratio = height / resolution
    if not math.isfinite(col_ratio) or not math.isfinite(row_ratio):
        raise ValueError("Raster grid dimensions are not finite")
    # Snapped bounds sit on the lattice, so the ratio is an integer up to
    # float dust (334 * 0.3 re-added to a ~4.3e6 origin lands one ulp
    # high). Without the epsilon that dust adds a WHOLE extra cell: the
    # grid would overshoot the core by 1.5 cells and the extent mask would
    # fill it from the buffer, stealing neighbor cells in first-wins
    # mosaics.
    tolerance = 1e-7
    cols = max(1, math.ceil(col_ratio - tolerance))
    rows = max(1, math.ceil(row_ratio - tolerance))
    return Affine(
        resolution, 0.0, x_min, 0.0, -resolution, y_max
    ), cols, rows


def tile_transform(
    tile: dict,
    cell_size: float = RASTER_CELL_SIZE,
    memory_budget_bytes: int | None = None,
    *,
    node_id: str | None = None,
    param_name: str = "resolution",
) -> tuple[Affine, int, int]:
    """Return bounded north-up grid dimensions for a tile core."""
    transform, cols, rows = tile_grid_geometry(tile, cell_size)
    resolution = float(transform.a)
    cell_count = rows * cols
    estimated_bytes = cell_count * RASTER_GRID_BYTES_PER_CELL
    tile_id = tile.get("tile_id", "unknown")
    tile_span = max(float(cols) * resolution, float(rows) * resolution)
    _admit_grid(
        estimated_bytes, memory_budget_bytes,
        f"Raster grid for tile {tile_id} at {resolution:g} m "
        f"({rows:,} x {cols:,} cells)",
        node_id=node_id,
        param_name=param_name,
        resolution_m=resolution,
        tile_size_m=tile_span if tile_span > 0.0 else None,
    )
    return transform, cols, rows


class TileAccumulator:
    """Accumulate chunked points into a tile-core grid.

    ``min`` and ``max`` support DTM/DSM, ``mean`` and ``median`` produce
    average surfaces, and ``idw`` performs inverse-distance interpolation.
    Buffers are bounded per cell rather than retaining the complete cloud.
    """

    _MEAN_LIKE = {"min", "max", "mean", "median"}
    _IDW_NEEDS_VALUES = {"idw"}

    def __init__(
        self,
        tile: dict,
        cell_size: float = RASTER_CELL_SIZE,
        reducer: str = "min",
        memory_budget_bytes: int | None = None,
    ):
        self._transform, self._cols, self._rows = tile_transform(
            tile, cell_size, memory_budget_bytes
        )
        n = self._rows * self._cols
        # Keep the grid and input values at the same dtype so NumPy can use
        # its fast ufunc.at path.
        if reducer in self._MEAN_LIKE:
            init = np.inf if reducer == "min" else -np.inf
            # min/max select (no arithmetic): float32 is exact. mean sums
            # stay float64; the final cast happens in result() either way.
            dtype = np.float32 if reducer in ("min", "max") else np.float64
            self._grid = np.full(n, init, dtype=dtype)
            if reducer in ("mean", "median"):
                self._sum = np.zeros(n, dtype=np.float64)
                self._count = np.zeros(n, dtype=np.int64)
            else:
                self._sum = self._count = None
        elif reducer in self._IDW_NEEDS_VALUES:
            self._grid = np.zeros(n, dtype=np.float64)
            self._sum = np.zeros(n, dtype=np.float64)
            self._count = np.zeros(n, dtype=np.int64)
        else:
            raise ValueError(f"Unknown reducer: {reducer}")
        # median/idw staging: sorted (flat, value) runs per chunk instead of
        # per-cell lists (a million empty lists cost more than the points).
        self._pending: list[tuple[np.ndarray, np.ndarray]] = []
        self._reducer = reducer

    def extent_mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Mask of points inside this accumulator's own raster extent.

        Use it instead of ``core_mask`` whenever the partials merge as
        pixels: the frontier cell shared with a neighbor stays whole.
        """
        return extent_mask(x, y, self._transform, self._cols, self._rows)

    def _accumulate_mean_buffers(self, flat: np.ndarray, z: np.ndarray) -> None:
        n = self._grid.size
        z64 = np.asarray(z, dtype=np.float64)
        if n <= 16_777_216:
            self._count += np.bincount(flat, minlength=n).astype(np.int64, copy=False)
            self._sum += np.bincount(flat, weights=z64, minlength=n)
        else:
            np.add.at(self._sum, flat, z64)
            np.add.at(self._count, flat, np.int64(1))

    def add(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
        if x.size == 0:
            return
        c = np.floor((x - self._transform.c) / self._transform.a).astype(np.int64)
        r = np.floor((self._transform.f - y) / (-self._transform.e)).astype(np.int64)
        np.clip(c, 0, self._cols - 1, out=c)
        np.clip(r, 0, self._rows - 1, out=r)
        flat = r * self._cols + c
        # Matching dtypes keep ufunc.at on NumPy's fast path (3.6x faster for f32).
        if self._reducer == "min":
            np.minimum.at(self._grid, flat, np.asarray(z, dtype=self._grid.dtype))
        elif self._reducer == "max":
            np.maximum.at(self._grid, flat, np.asarray(z, dtype=self._grid.dtype))
        elif self._reducer == "mean":
            self._accumulate_mean_buffers(flat, z)
        elif self._reducer == "median":
            self._accumulate_mean_buffers(flat, z)
            order = np.argsort(flat, kind="stable")
            self._pending.append((flat[order], np.asanyarray(z)[order]))
        elif self._reducer == "idw":
            order = np.argsort(flat, kind="stable")
            self._pending.append((flat[order], np.asanyarray(z)[order]))

    def result(self) -> tuple[np.ndarray, Affine]:
        if self._reducer == "min" or self._reducer == "max":
            grid = self._grid
        elif self._reducer == "mean":
            valid = self._count > 0
            grid = np.where(valid, self._sum / np.maximum(self._count, 1), np.inf)
        elif self._reducer == "median":
            grid = np.full(self._rows * self._cols, np.inf, dtype=np.float64)
            if self._pending:
                flat_all = np.concatenate([f for f, _ in self._pending])
                vals_all = np.concatenate([v for _, v in self._pending])
                order = np.argsort(flat_all, kind="stable")
                f_sorted = flat_all[order]
                v_sorted = vals_all[order]
                cells, starts, counts = np.unique(
                    f_sorted, return_index=True, return_counts=True
                )
                ends = starts + counts
                for cell, s, e in zip(cells.tolist(), starts.tolist(), ends.tolist(), strict=False):
                    grid[cell] = float(np.median(v_sorted[s:e]))
        elif self._reducer == "idw":
            # Per-cell IDW using the points assigned to that cell. Empty cells
            # remain NODATA. Fully vectorized through group ids + bincount.
            grid = np.full(self._rows * self._cols, np.inf, dtype=np.float64)
            if self._pending:
                flat_all = np.concatenate([f for f, _ in self._pending])
                vals_all = np.concatenate([v for _, v in self._pending])
                order = np.argsort(flat_all, kind="stable")
                f_sorted = flat_all[order]
                v_sorted = vals_all[order].astype(np.float64)
                is_start = np.ones(f_sorted.shape[0], dtype=bool)
                is_start[1:] = f_sorted[1:] != f_sorted[:-1]
                gid = np.cumsum(is_start, dtype=np.int64) - 1
                counts = np.bincount(gid)
                # Weight = 1/distance^2; equal-cell points use an
                # effective distance of one to avoid bias.
                means = np.bincount(gid, weights=v_sorted) / np.maximum(counts, 1)
                weights = np.ones(v_sorted.shape[0]) / np.maximum(
                    (v_sorted - means[gid]) ** 2, 1e-6
                )
                wsum = np.bincount(gid, weights=weights)
                wval = np.bincount(gid, weights=weights * v_sorted)
                cells = f_sorted[is_start]
                grid[cells] = wval / np.maximum(wsum, 1e-300)
        else:
            grid = self._grid
        grid = np.where(np.isfinite(grid), grid, NODATA)
        return grid.reshape(self._rows, self._cols).astype(np.float32), self._transform


class CountAccumulator:
    """Accumulates per-cell counts over the tile core (chunk-aware).

    - add(x, y)            -> counts points per cell (result mode "count")
    - add_sum(x, y, v)     -> counts points and accumulates values (mode "mean")
    - add_unique(x, y, k)  -> counts DISTINCT keys per cell (mode "unique")

    ``add_unique`` sorts (cell, key) per chunk and keeps only first occurrences,
    avoiding per-cell sets. ``result`` returns float32 with NODATA for empty
    cells without requiring pandas.
    """

    def __init__(
        self,
        tile: dict,
        cell_size: float = RASTER_CELL_SIZE,
        memory_budget_bytes: int | None = None,
    ):
        self._transform, self._cols, self._rows = tile_transform(
            tile, cell_size, memory_budget_bytes
        )
        n = self._rows * self._cols
        # int32 counts (2B points per cell is unreachable) and float32 sums
        # (exact for integer values far beyond per-cell counts).
        self._count = np.zeros(n, dtype=np.int32)
        self._sum = np.zeros(n, dtype=np.float32)

    def _flat(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c = np.floor((x - self._transform.c) / self._transform.a).astype(np.int64)
        r = np.floor((self._transform.f - y) / (-self._transform.e)).astype(np.int64)
        np.clip(c, 0, self._cols - 1, out=c)
        np.clip(r, 0, self._rows - 1, out=r)
        return r * self._cols + c

    def flat(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Cell indices for points (shared across accumulators on one chunk)."""
        return self._flat(x, y)

    def extent_mask(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Mask of points inside this accumulator's own raster extent.

        Use it instead of ``core_mask`` whenever the partials merge as
        pixels: the frontier cell shared with a neighbor stays whole.
        """
        return extent_mask(x, y, self._transform, self._cols, self._rows)

    def _add_counts(self, flat: np.ndarray) -> None:
        n = self._count.size
        if n <= 16_777_216:
            self._count += np.bincount(flat, minlength=n).astype(np.int32, copy=False)
        else:
            np.add.at(self._count, flat, np.int32(1))

    def add(
        self, x: np.ndarray, y: np.ndarray, flat: np.ndarray | None = None
    ) -> None:
        if x.size == 0:
            return
        self._add_counts(self._flat(x, y) if flat is None else flat)

    def add_sum(
        self,
        x: np.ndarray,
        y: np.ndarray,
        values: np.ndarray,
        flat: np.ndarray | None = None,
    ) -> None:
        if x.size == 0:
            return
        flat = self._flat(x, y) if flat is None else flat
        n = self._count.size
        if n <= 16_777_216:
            self._count += np.bincount(flat, minlength=n).astype(np.int32, copy=False)
            self._sum += np.bincount(
                flat, weights=np.asarray(values, dtype=np.float64), minlength=n
            ).astype(np.float32, copy=False)
        else:
            np.add.at(self._count, flat, np.int32(1))
            np.add.at(self._sum, flat, np.asarray(values, dtype=np.float32))

    def add_unique(
        self,
        x: np.ndarray,
        y: np.ndarray,
        keys: np.ndarray,
        flat: np.ndarray | None = None,
    ) -> None:
        """Counts unique ``(cell, key)`` pairs in one call.

        Writers call this once per chunk (2M points): a tile larger than a
        chunk can count the same pair twice when its copies land in
        different chunks. Known approximation; tiles under one chunk are
        exact (the usual case: a 100 m tile at 0.3 m is ~1M points).
        """
        if x.size == 0:
            return
        flat = self._flat(x, y) if flat is None else flat
        order = np.lexsort((keys, flat))
        flat_s = flat[order]
        keys_s = keys[order]
        first = np.concatenate(
            (
                np.ones(1, dtype=bool),
                (flat_s[1:] != flat_s[:-1])
                | (keys_s[1:] != keys_s[:-1]),
            )
        )
        self._add_counts(flat_s[first])

    def result(self, mode: str = "count", nodata: float = NODATA):
        count = self._count
        if mode == "mean":
            grid = self._sum / np.maximum(count, 1)
        elif mode in ("count", "unique"):
            grid = count.astype(np.float64)
        else:
            raise ValueError(f"Unknown CountAccumulator mode: {mode}")
        grid = np.where(count > 0, grid, nodata)
        return grid.reshape(self._rows, self._cols).astype(np.float32), self._transform


# ---------------------------------------------------------------------------
# GeoTIFF (rasterio)
# ---------------------------------------------------------------------------

