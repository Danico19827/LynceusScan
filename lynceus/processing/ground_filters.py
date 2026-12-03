# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Ground classification filters (PMF, CSF, SMRF, MCC, ATIN) without Qt."""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

logger = logging.getLogger(__name__)

RASTER_CELL_SIZE = 1.0

# PMF defaults; node configuration can override them.
PMF_SLOPE = 0.3
PMF_INTERCEPT = 0.3
PMF_INITIAL_WINDOW_M = 2.0
PMF_MAX_WINDOW_M = 8.0

# MCC defaults; node configuration can override them.
MCC_CELL_SIZE = 1.0
MCC_SCALE = 1.5
MCC_THRESHOLD = 0.3
MCC_DOMAINS = 3
MCC_ITERATIONS = 10
MCC_MAX_FIT_CENTERS = 1500
MCC_CONVERGENCE = 0.005

# ATIN defaults; node configuration can override them.
ATIN_CELL_SIZE = 1.0
ATIN_SEED_M = 20.0
ATIN_MAX_ANGLE = 6.0
ATIN_MAX_DIST = 1.0
ATIN_ITERATIONS = 10


# ---------------------------------------------------------------------------
# Progressive morphological filter (PMF).
# ---------------------------------------------------------------------------

def progressive_morphological_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cell_size: float = RASTER_CELL_SIZE,
    slope: float = PMF_SLOPE,
    intercept: float = PMF_INTERCEPT,
    initial_window_m: float = PMF_INITIAL_WINDOW_M,
    max_window_m: float = PMF_MAX_WINDOW_M,
    memory_budget_bytes: int | None = None,
    tile_id: str | None = None,
) -> np.ndarray:
    """Return a boolean ground mask using the Zhang et al. (2003) PMF.

    Reference: Zhang, Chen, Whitman, Shyu, Yan, Zhang, "A Progressive
    Morphological Filter for Removing Nonground Measurements From Airborne
    LIDAR Data", IEEE Trans. Geosci. Remote Sens. 41(4):872-878, 2003
    (DOI 10.1109/TGRS.2003.814625).

    Math implemented: a minimum-elevation surface is opened with a growing
    series of odd windows ``w_k`` (cells; ``+2`` per iteration from the
    initial window up to the maximum). At iteration ``k`` cells are removed
    when ``surface - opened > dh_T(k)`` with the paper's differential
    threshold ``dh_T(k) = s * (w_k - w_{k-1}) * c + dh_0`` (``w_0 = 0``),
    where ``s`` = ``slope``, ``c`` = ``cell_size`` and ``dh_0`` =
    ``intercept``. Removed cells take the opened value for the next
    iteration. Units: meters throughout.

    Deliberate refinement vs the paper: the paper labels every point inside
    a surviving cell as ground; we additionally require ``z <= surface +
    s*c + dh_0`` to suppress low-vegetation commission inside ground cells.
    On slopes steeper than ``s`` this gate may omit true ground — use
    CSF/ATIN there (see their fichas). Standards: output codes travel via
    ``output_class`` (default 2 = ground per ASPRS LAS 1.4); ``withheld``
    points are excluded upstream and never labeled (see _classify_base).
    """
    from lynceus.processing import raster as _raster

    if x.size == 0:
        return np.zeros(0, dtype=bool)

    x0, y0, cols, rows = _raster._point_grid_shape(
        x, y, cell_size, memory_budget_bytes, "PMF", tile_id
    )

    c = np.floor((x - x0) / cell_size).astype(np.int64)
    r = np.floor((y - y0) / cell_size).astype(np.int64)
    np.clip(c, 0, cols - 1, out=c)
    np.clip(r, 0, rows - 1, out=r)
    flat = r * cols + c

    # np.minimum.at is substantially faster than sort/reduceat for this
    # aggregation on the supported NumPy versions.
    grid = np.full(rows * cols, np.inf, dtype=np.float64)
    np.minimum.at(grid, flat, z)
    grid = grid.reshape(rows, cols)
    valid = np.isfinite(grid)

    if not valid.any():
        return np.zeros(x.size, dtype=bool)

    fill = float(grid[valid].min())
    surface = np.where(valid, grid, fill)
    ground = valid.copy()

    def _odd_cells(meters: float) -> int:
        n = max(3, int(round(meters / cell_size)))
        return n if n % 2 else n + 1

    window_cells = _odd_cells(initial_window_m)
    max_cells = max(window_cells, _odd_cells(max_window_m))
    last_cells = 0
    while True:
        opened = maximum_filter(minimum_filter(surface, size=window_cells), size=window_cells)
        diff = surface - opened
        threshold = slope * (window_cells - last_cells) * cell_size + intercept
        removed = ground & (diff > threshold)
        if removed.any():
            ground &= ~removed
            surface = np.where(removed, opened, surface)
        last_cells = window_cells
        if window_cells >= max_cells:
            break
        window_cells = min(max_cells, window_cells + 2)

    cell_idx = np.flatnonzero(ground)
    surface_flat = surface.reshape(-1)
    cell_lookup = np.full(rows * cols, np.nan, dtype=np.float64)
    cell_lookup[cell_idx] = surface_flat[cell_idx]

    band = slope * cell_size + intercept
    is_ground = cell_lookup[flat]
    return np.isfinite(is_ground) & (z <= is_ground + band)


def cloth_simulation_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cell_size: float = 0.5,
    class_threshold: float = 0.5,
    rigidness: int = 3,
    iterations: int = 1000,
    gravity: float = 0.05,
    memory_budget_bytes: int | None = None,
    tile_id: str | None = None,
) -> np.ndarray:
    """Return a boolean ground mask using a simplified Cloth Simulation
    Filter (Zhang et al., 2016).

    Reference: Zhang, Qi, Hu, Zhong, Wu, Zhang, "An Easy-to-Use Airborne
    LiDAR Data Filtering Method Based on Cloth Simulation", Remote Sens.
    8(4):283, 2016 (DOI 10.3390/rs8040283).

    Math implemented: heights are flipped (``zinv = max - z``) so bare
    earth becomes the ceiling; a cloth grid starts above everything and
    settles under uniform gravity (``gravity`` meters per iteration),
    spring relaxation toward the 4-neighbor average (``rigidness`` passes
    per step) and collision with the per-cell maximum. Points within
    ``class_threshold`` meters under the settled cloth are ground; small
    objects stay buried because neighbor tension holds the cloth above
    them. Units: meters throughout. Gravity is deliberately small
    (0.05 m/iteration): tension then dominates and the cloth bridges
    roof pits instead of sagging into them (flat roofs would otherwise
    read as ground); ``iterations`` covers 50 m of relief at the default.

    Simplified vs the paper: uniform gravity, fixed stiffness from
    ``rigidness`` (1 = flat/loosely draped, 3 = tight/steep-following),
    nearest-cell collision, no slope post-processing. ``rigidness``
    accepts 1..3. Standards: output codes travel via ``output_class``
    (default 2 = ground per ASPRS LAS 1.4); ``withheld`` points are
    excluded upstream and never labeled (see _classify_base).
    """
    from lynceus.processing import raster as _raster

    if x.size == 0:
        return np.zeros(0, dtype=bool)

    x0, y0, cols, rows = _raster._point_grid_shape(
        x, y, cell_size, memory_budget_bytes, "CSF", tile_id
    )
    c = np.clip(np.floor((x - x0) / cell_size).astype(np.int64), 0, cols - 1)
    r = np.clip(np.floor((y - y0) / cell_size).astype(np.int64), 0, rows - 1)
    flat = r * cols + c

    zinv = (float(z.max()) - z).astype(np.float32, copy=False)
    surf = np.full(rows * cols, -np.inf, dtype=np.float32)
    np.maximum.at(surf, flat, zinv)
    surf = surf.reshape(rows, cols)

    rigidness = int(min(3, max(1, rigidness)))
    iterations = int(max(1, iterations))
    grav32 = np.float32(gravity)
    w_nbr = np.float32(0.125)
    w_self = np.float32(0.5)
    cloth = np.full((rows, cols), float(zinv.max()), dtype=np.float32)
    padded = np.empty((rows + 2, cols + 2), dtype=np.float32)
    acc = np.empty((rows, cols), dtype=np.float32)
    prev = np.empty((rows, cols), dtype=np.float32)
    for it in range(iterations):
        check_conv = it >= 50 and (it % 25 == 0)
        if check_conv:
            np.copyto(prev, cloth)
        cloth -= grav32
        for _ in range(rigidness):
            padded[1:-1, 1:-1] = cloth
            padded[0, 1:-1] = cloth[0, :]
            padded[-1, 1:-1] = cloth[-1, :]
            padded[1:-1, 0] = cloth[:, 0]
            padded[1:-1, -1] = cloth[:, -1]
            padded[0, 0] = cloth[0, 0]
            padded[0, -1] = cloth[0, -1]
            padded[-1, 0] = cloth[-1, 0]
            padded[-1, -1] = cloth[-1, -1]
            np.add(padded[:-2, 1:-1], padded[2:, 1:-1], out=acc)
            np.add(acc, padded[1:-1, :-2], out=acc)
            np.add(acc, padded[1:-1, 2:], out=acc)
            np.multiply(acc, w_nbr, out=acc)
            np.multiply(cloth, w_self, out=cloth)
            np.add(cloth, acc, out=cloth)
        # surf holds -inf on empty cells, so in-place maximum preserves them.
        np.maximum(cloth, surf, out=cloth)
        if check_conv:
            np.subtract(cloth, prev, out=acc)
            np.abs(acc, out=acc)
            if float(acc.max()) < 1e-4:
                break

    cloth_c = cloth[r, c]
    return (cloth_c - zinv) < class_threshold


def simple_morphological_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cell_size: float = 1.0,
    slope: float = 0.2,
    max_window_m: float = 18.0,
    threshold: float = 0.3,
    memory_budget_bytes: int | None = None,
    tile_id: str | None = None,
) -> np.ndarray:
    """Return a boolean ground mask using a simplified SMRF (Pingel 2013).

    Reference: Pingel, Clarke, McBride, "An Improved Simple Morphological
    Filter for Binary LiDAR Data", IEEE Geosci. Remote Sens. Lett.
    10(5):1105-1109, 2013.

    Math implemented: like PMF this opens a minimum-elevation surface
    with growing windows, but the elevation threshold stays FIXED at
    every scale (PMF grows it with the window) while the window itself
    adapts to local slope: steeper cells get larger windows, so
    flat/agricultural ground is cleaned aggressively without stripping
    real relief. Units: meters throughout. Simplified vs the paper:
    quantized window levels instead of truly per-cell windows, no final
    slope-based relabeling. Scope by design: flat-to-mild terrain;
    slopes go to PMF/CSF. Standards: output codes travel via
    ``output_class`` (default 2 = ground per ASPRS LAS 1.4); ``withheld``
    points are excluded upstream and never labeled (see _classify_base).
    """
    from lynceus.processing import raster as _raster

    if x.size == 0:
        return np.zeros(0, dtype=bool)

    x0, y0, cols, rows = _raster._point_grid_shape(
        x, y, cell_size, memory_budget_bytes, "SMRF", tile_id
    )
    c = np.clip(np.floor((x - x0) / cell_size).astype(np.int64), 0, cols - 1)
    r = np.clip(np.floor((y - y0) / cell_size).astype(np.int64), 0, rows - 1)
    flat = r * cols + c

    grid = np.full(rows * cols, np.inf, dtype=np.float64)
    np.minimum.at(grid, flat, z)
    grid = grid.reshape(rows, cols)
    valid = np.isfinite(grid)
    if not valid.any():
        return np.zeros(x.size, dtype=bool)

    fill = float(grid[valid].min())
    surface = np.where(valid, grid, fill)
    gy, gx = np.gradient(surface, cell_size, cell_size)
    steep = np.hypot(gx, gy)

    ground = valid.copy()
    max_cells = max(3, int(round(max_window_m / cell_size)))
    level = 3
    while True:
        opened = maximum_filter(
            minimum_filter(surface, size=level), size=level
        )
        diff = surface - opened
        # Slope-adaptive gating: gentle cells are tested from the first
        # levels (small features caught early); steeper cells wait for
        # larger windows. The threshold itself stays fixed at every
        # scale, unlike PMF's growing one.
        need = 3.0 + (steep / max(slope, 1e-9)) * max(max_cells - 3, 0)
        due = ground & (np.minimum(need, max_cells) <= level)
        removed = due & (diff > threshold)
        ground &= ~removed
        surface = np.where(removed, opened, surface)
        if level >= max_cells or not ground.any():
            break
        level = min(max_cells, level * 2)

    cell_idx = np.flatnonzero(ground)
    surface_flat = surface.reshape(-1)
    cell_lookup = np.full(rows * cols, np.nan, dtype=np.float64)
    cell_lookup[cell_idx] = surface_flat[cell_idx]
    is_ground = cell_lookup[flat]
    return np.isfinite(is_ground) & (z <= is_ground + threshold)


# ---------------------------------------------------------------------------
# Multiscale Curvature Classification (MCC).
# ---------------------------------------------------------------------------

def multiscale_curvature_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cell_size: float = MCC_CELL_SIZE,
    scale: float = MCC_SCALE,
    threshold: float = MCC_THRESHOLD,
    domains: int = MCC_DOMAINS,
    max_iterations: int = MCC_ITERATIONS,
    memory_budget_bytes: int | None = None,
    tile_id: str | None = None,
) -> np.ndarray:
    """Return a boolean ground mask using Multiscale Curvature
    Classification (Evans & Hudak, 2007).

    Reference: Evans, Hudak, "A Multiscale Curvature Algorithm for
    Classifying Discrete Return LiDAR in Forested Environments", IEEE
    Trans. Geosci. Remote Sens. 45(4):1029-1038, 2007
    (DOI 10.1109/TGRS.2006.890412).

    Math implemented: a minimum-elevation surface is fit with a thin-plate
    spline (``scipy.interpolate.RBFInterpolator``, thin-plate kernel);
    cells deviating more than ``threshold`` meters above the plate are
    removed as non-ground and the plate refits until fewer than 0.5% of
    cells change (``max_iterations`` cap). This repeats over ``domains``
    scale domains with plate slack ``(scale + d) ** 2`` for domain ``d``,
    so coarser domains bridge larger objects. Only positive deviations
    are removed (pits below the plate stay ground, per the paper's
    default). Units: meters throughout.

    Mappings vs the paper (declared): the paper's scale parameter is
    carried as ridge smoothing ``(scale + d) ** 2`` of the RBF fit
    (heuristic validated on fixtures, see tests/test_ground_filter_math);
    the plate fits a deterministic strided subsample of at most 1500 cell
    centers (dense solve, exact on the subsample). Final labeling matches
    the PMF/SMRF convention (``z <= surface + threshold`` inside surviving
    cells). Standards: output codes travel via ``output_class`` (default 2
    = ground per ASPRS LAS 1.4); ``withheld`` points are excluded upstream
    and never labeled (see _classify_base).
    """
    from scipy.interpolate import RBFInterpolator

    from lynceus.processing import raster as _raster

    if x.size == 0:
        return np.zeros(0, dtype=bool)

    x0, y0, cols, rows = _raster._point_grid_shape(
        x, y, cell_size, memory_budget_bytes, "MCC", tile_id
    )
    c = np.clip(np.floor((x - x0) / cell_size).astype(np.int64), 0, cols - 1)
    r = np.clip(np.floor((y - y0) / cell_size).astype(np.int64), 0, rows - 1)
    flat = r * cols + c

    grid = np.full(rows * cols, np.inf, dtype=np.float64)
    np.minimum.at(grid, flat, z)
    grid = grid.reshape(rows, cols)
    valid = np.isfinite(grid)
    if not valid.any():
        return np.zeros(x.size, dtype=bool)

    ground = valid.copy()
    ys, ex = np.mgrid[0:rows, 0:cols]
    eval_pts = np.column_stack(
        (
            x0 + (ex.reshape(-1) + 0.5) * cell_size,
            y0 + (ys.reshape(-1) + 0.5) * cell_size,
        )
    )
    surface = grid.reshape(-1)
    for domain in range(max(1, int(domains))):
        smoothing = (float(scale) + domain) ** 2
        for _ in range(max(1, int(max_iterations))):
            idx = np.flatnonzero(ground)
            if idx.size == 0:
                break
            step = max(1, int(np.ceil(idx.size / MCC_MAX_FIT_CENTERS)))
            fit_idx = idx[::step]
            fit_pts = np.column_stack(
                (
                    x0 + (fit_idx % cols + 0.5) * cell_size,
                    y0 + (fit_idx // cols + 0.5) * cell_size,
                )
            )
            plate = RBFInterpolator(
                fit_pts,
                surface[fit_idx],
                kernel="thin_plate_spline",
                smoothing=smoothing,
            )(eval_pts).reshape(rows, cols)
            curvature = np.where(ground, grid - plate, -np.inf)
            removed = ground & (curvature > threshold)
            n_removed = int(removed.sum())
            if n_removed == 0:
                break
            ground &= ~removed
            if n_removed < max(1, MCC_CONVERGENCE * idx.size):
                break

    cell_lookup = np.where(ground, grid, np.nan).reshape(-1)
    is_ground = cell_lookup[flat]
    return np.isfinite(is_ground) & (z <= is_ground + threshold)


# ---------------------------------------------------------------------------
# Adaptive TIN ground filter (ATIN).
# ---------------------------------------------------------------------------

def adaptive_tin_filter(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    cell_size: float = ATIN_CELL_SIZE,
    seed_m: float = ATIN_SEED_M,
    max_angle_deg: float = ATIN_MAX_ANGLE,
    max_dist_m: float = ATIN_MAX_DIST,
    max_iterations: int = ATIN_ITERATIONS,
    memory_budget_bytes: int | None = None,
    tile_id: str | None = None,
) -> np.ndarray:
    """Return a boolean ground mask using an Adaptive TIN filter
    (Axelsson, 2000).

    Reference: Axelsson, "DEM from laser scanner data using adaptive TIN
    models", Int. Arch. Photogramm. Remote Sens. 33(B4/1):110-117, 2000.

    Math implemented: a minimum-elevation surface is seeded with the
    lowest cell of each ``seed_m`` block; a Delaunay TIN over the seed
    centers densifies iteratively: an unclassified cell inside a facet
    joins the ground set when its absolute height above the facet plane
    is within ``max_dist_m`` AND its maximum angle to the three facet
    vertices (angle between vertex-to-point segment and facet plane) is
    within ``max_angle_deg``. Iteration stops when no cell joins or
    ``max_iterations`` is reached. Units: meters and degrees throughout.

    Mappings vs the paper (declared): the paper triangulates raw points;
    here cells stand in for points (grid-based adaptation, consistent
    with the PMF/CSF/SMRF/MCC implementations); the paper's maximum-edge
    guard is not implemented, so triangles may span unseeded gaps and the
    seed spacing (``seed_m``) must exceed the largest building. A
    hull-closing pass grows the ground set across 8-adjacency with the
    same distance criterion (the TIN alone never expands past the seed
    convex hull and would orphan a rim); steps taller than ``max_dist_m``
    still stop the growth. Final labeling matches the family convention
    (``z <= surface + max_dist_m`` inside surviving cells). Standards:
    output codes travel via ``output_class`` (default 2 = ground per
    ASPRS LAS 1.4); ``withheld`` points are excluded upstream and never
    labeled (see _classify_base).
    """
    from scipy.ndimage import binary_dilation
    from scipy.spatial import Delaunay, QhullError

    from lynceus.processing import raster as _raster

    if x.size == 0:
        return np.zeros(0, dtype=bool)

    x0, y0, cols, rows = _raster._point_grid_shape(
        x, y, cell_size, memory_budget_bytes, "ATIN", tile_id
    )
    c = np.clip(np.floor((x - x0) / cell_size).astype(np.int64), 0, cols - 1)
    r = np.clip(np.floor((y - y0) / cell_size).astype(np.int64), 0, rows - 1)
    flat = r * cols + c

    grid = np.full(rows * cols, np.inf, dtype=np.float64)
    np.minimum.at(grid, flat, z)
    grid = grid.reshape(rows, cols)
    valid = np.isfinite(grid)
    if not valid.any():
        return np.zeros(x.size, dtype=bool)

    surface = grid.reshape(-1)
    valid_flat = valid.reshape(-1)
    centers_x = x0 + (np.tile(np.arange(cols), rows) + 0.5) * cell_size
    centers_y = y0 + (np.repeat(np.arange(rows), cols) + 0.5) * cell_size

    # Seed: lowest valid cell of each seed_m block (vectorized O(N log N)).
    block = max(1, int(round(float(seed_m) / cell_size)))
    ground = np.zeros(rows * cols, dtype=bool)
    valid_idx = np.flatnonzero(valid_flat)
    if valid_idx.size:
        n_block_c = (cols - 1) // block + 1
        block_ids = (valid_idx // cols // block) * n_block_c + (valid_idx % cols // block)
        order = np.lexsort((valid_idx, surface[valid_idx], block_ids))
        sorted_blocks = block_ids[order]
        first_mask = np.empty(sorted_blocks.size, dtype=bool)
        first_mask[0] = True
        first_mask[1:] = sorted_blocks[1:] != sorted_blocks[:-1]
        ground[valid_idx[order[first_mask]]] = True

    max_angle = float(np.deg2rad(max_angle_deg))
    for _ in range(max(1, int(max_iterations))):
        pts = np.column_stack((centers_x[ground], centers_y[ground]))
        if pts.shape[0] < 4:
            break
        try:
            tri = Delaunay(pts)
        except QhullError:
            break
        cand = np.flatnonzero(valid_flat & ~ground)
        if cand.size == 0:
            break
        simplex = tri.find_simplex(
            np.column_stack((centers_x[cand], centers_y[cand])))
        inside = simplex >= 0
        if not inside.any():
            break
        in_cand = cand[inside]
        in_simp = simplex[inside]
        verts = tri.simplices[in_simp]  # (M, 3) ground-set positions
        vert_flat = np.flatnonzero(ground)[verts]
        vx = centers_x[vert_flat]
        vy = centers_y[vert_flat]
        vz = surface[vert_flat]
        trans = tri.transform[in_simp]  # (M, 3, 2)
        rel = np.stack((centers_x[in_cand], centers_y[in_cand]),
                       axis=1) - trans[:, 2, :]
        bary12 = np.einsum("mij,mj->mi", trans[:, :2, :], rel)
        bary0 = 1.0 - bary12.sum(axis=1)
        plane_z = (bary0 * vz[:, 0] + bary12[:, 0] * vz[:, 1]
                   + bary12[:, 1] * vz[:, 2])
        dz = np.abs(surface[in_cand] - plane_z)
        # Max angle vertex-to-point vs facet plane.
        px = centers_x[in_cand]
        py = centers_y[in_cand]
        pz = surface[in_cand]
        e1x, e1y, e1z = vx[:, 1] - vx[:, 0], vy[:, 1] - vy[:, 0], vz[:, 1] - vz[:, 0]
        e2x, e2y, e2z = vx[:, 2] - vx[:, 0], vy[:, 2] - vy[:, 0], vz[:, 2] - vz[:, 0]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        norm_n = np.sqrt(nx * nx + ny * ny + nz * nz)
        worst = np.zeros(in_cand.size)
        for k in range(3):
            dx = px - vx[:, k]
            dy = py - vy[:, k]
            dzv = pz - vz[:, k]
            norm_d = np.sqrt(dx * dx + dy * dy + dzv * dzv)
            denom = norm_d * norm_n
            sin_a = np.where(denom > 0,
                             np.abs(dx * nx + dy * ny + dzv * nz) / np.maximum(
                                 denom, 1e-300), np.inf)
            worst = np.maximum(worst, np.arcsin(np.clip(sin_a, 0.0, 1.0)))
        add = np.zeros(rows * cols, dtype=bool)
        join = (dz <= float(max_dist_m)) & (worst <= max_angle)
        add[in_cand[join]] = True
        if not add.any():
            break
        ground |= add

    # Hull-closing pass: the TIN never expands past the seed convex hull,
    # which would orphan a rim of valid cells. Grow the ground set across
    # 8-adjacency with the same distance criterion (documented extension):
    # a cell joins when it stands within ``max_dist_m`` of the lowest
    # neighboring ground surface. Steps taller than the threshold (walls,
    # terrace faces, canopy) still stop the growth.
    ground_2d = ground.reshape(rows, cols)
    for _ in range(2 * max(rows, cols)):
        adjacent = (
            binary_dilation(ground_2d, structure=np.ones((3, 3)))
            & valid
            & ~ground_2d
        )
        if not adjacent.any():
            break
        neighbor = minimum_filter(
            np.where(ground_2d, grid, np.inf), size=3
        )
        with np.errstate(invalid="ignore"):
            close_enough = np.abs(grid - neighbor) <= float(max_dist_m)
        grown = adjacent & close_enough
        if not grown.any():
            break
        ground_2d = ground_2d | grown
    ground = ground_2d.reshape(-1)

    cell_lookup = np.where(ground.reshape(rows, cols), grid,
                           np.nan).reshape(-1)
    is_ground = cell_lookup[flat]
    return np.isfinite(is_ground) & (z <= is_ground + float(max_dist_m))


def run_ground_filter_chunked(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    cell_size: float,
    halo_m: float,
    filter_fn,
    memory_budget_bytes: int | None = None,
    tile_id: str | None = None,
) -> np.ndarray:
    """Run a grid-based ground classifier directly or via overlapping sub-blocks.

    When the full tile's ground grid exceeds the per-worker grid budget (e.g.
    sparse-merged ``800 m x 800 m`` supertiles or fine cell sizes), partitions
    the tile into overlapping buffered sub-blocks sized to fit the budget,
    classifies each block, and keeps each block's unique core predictions.
    """
    from lynceus.processing import raster as _raster

    if x.size == 0:
        return np.zeros(0, dtype=bool)
    res = float(cell_size)
    if not math.isfinite(res) or res <= 0.0:
        return filter_fn(x, y, z)
    x0, y0 = float(np.min(x)), float(np.min(y))
    x1, y1 = float(np.max(x)), float(np.max(y))
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return filter_fn(x, y, z)

    cols = max(1, math.ceil((x1 - x0) / res) + 1)
    rows = max(1, math.ceil((y1 - y0) / res) + 1)
    budget, _ = _raster._stable_grid_budget(memory_budget_bytes)
    est_bytes = rows * cols * _raster.POINT_GRID_BYTES_PER_CELL
    if est_bytes <= budget or cols > 1_000_000 or rows > 1_000_000:
        return filter_fn(x, y, z)

    bpc = _raster.POINT_GRID_BYTES_PER_CELL
    max_side_cells = max(64, int(math.isqrt(max(1, (budget * 3 // 4) // bpc))))
    halo_cells = int(math.ceil(max(0.0, float(halo_m)) / res))
    if max_side_cells <= 2 * halo_cells + 32:
        halo_cells = max(0, (max_side_cells - 32) // 2)
    halo_eff = halo_cells * res
    core_cells = max(32, max_side_cells - 2 * halo_cells)
    core_m = core_cells * res

    n_bx = max(1, math.ceil(max(x1 - x0, res) / core_m))
    n_by = max(1, math.ceil(max(y1 - y0, res) / core_m))
    if n_bx * n_by > 4096:
        return filter_fn(x, y, z)

    core_bc = np.clip(np.floor((x - x0) / core_m).astype(np.int64), 0, n_bx - 1)
    core_br = np.clip(np.floor((y - y0) / core_m).astype(np.int64), 0, n_by - 1)
    block_ids = core_br * n_bx + core_bc
    active_blocks = np.unique(block_ids)

    logger.info(
        "[GroundFilter] Sub-tiled %s into %dx%d blocks (%d active) to fit %d MiB budget",
        tile_id or "tile",
        n_by,
        n_bx,
        int(active_blocks.size),
        budget // (1024 ** 2),
    )

    out = np.zeros(x.size, dtype=bool)
    for bid in active_blocks.tolist():
        br, bc = divmod(int(bid), n_bx)
        bx0 = x0 + bc * core_m
        bx1 = bx0 + core_m
        by0 = y0 + br * core_m
        by1 = by0 + core_m
        is_core = block_ids == bid
        buf_mask = (
            (x >= bx0 - halo_eff)
            & (x <= bx1 + halo_eff)
            & (y >= by0 - halo_eff)
            & (y <= by1 + halo_eff)
        ) | is_core
        buf_idx = np.flatnonzero(buf_mask)
        sub_ground = filter_fn(x[buf_idx], y[buf_idx], z[buf_idx])
        local_core = is_core[buf_idx]
        out[buf_idx[local_core]] = sub_ground[local_core]
    return out
