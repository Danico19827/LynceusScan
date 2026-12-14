# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Density-invariant geometric point features for point-cloud ML (Qt-free).

Design goals:

* **Density invariance** -- every neighbourhood scale works on a voxel-thinned
  copy of the cloud (voxel = radius / 4), so a 3 pts/m2 survey and a 300 pts/m2
  photogrammetric cloud describe the same surface with comparable numbers.
* **No dependence on existing classification** -- features use geometry only,
  so a model trained on a classified cloud can be applied to an unclassified one.
* **Lean memory** -- per-scale features live at voxel level plus an int32
  point->voxel map; the per-point matrix is only materialised in chunks.
"""

from __future__ import annotations

import numpy as np

DEFAULT_RADII = (0.5, 1.0, 2.0, 4.0)
DEFAULT_HEIGHT_CELLS = (1.0, 4.0, 16.0)

# Neighbour sample cap. A disk of radius r holds at most 16*pi voxels, so this
# is the point where the voxel thinning stops bounding the k-NN query: going
# from 48 to 32 measured -27% on the feature pass with a median feature drift
# of 0 (10% at p95, only on sparse 3D neighbourhoods).
_MAX_NEIGHBORS = 32
_MIN_NEIGHBORS = 5
_CHUNK = 120_000
_SCALE_FEATURES = (
    "linearity",
    "planarity",
    "sphericity",
    "anisotropy",
    "omnivariance",
    "surface_variation",
    "verticality",
    "z_range",
    "z_std",
    "z_rel_mean",
    # A stem is a tall, thin vertical column; a shrub or a crown is level
    # scatter. z_level_frac is the share of neighbours at the point's height.
    "xy_spread",
    "aspect_ratio",
    "z_level_frac",
    "count",
)


def parse_radii(text, default=DEFAULT_RADII) -> tuple[float, ...]:
    """Parse ``"1, 2, 4"`` into sorted unique positive radii (max 6)."""
    vals: set[float] = set()
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError:
            continue
        if value > 0.0:
            vals.add(round(value, 3))
    ordered = sorted(vals)[:6]
    return tuple(ordered) if ordered else tuple(default)


def parse_int_list(text) -> tuple[int, ...]:
    out: list[int] = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if part:
            try:
                out.append(int(part))
            except ValueError:
                continue
    return tuple(out)


def wrap_record(cloud, header, scales, offsets):
    """View a raw point array as a ScaleAwarePointRecord (resolves packed fields)."""
    import laspy

    return laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )


def copy_dimensions(src_rec, dst_rec, skip=("X", "Y", "Z")) -> None:
    """Copy every shared dimension, including bit-packed legacy sub-fields.

    Reading ``cloud[name]`` on the raw array misses legacy fields such as
    ``classification`` or ``return_number`` (packed in ``bit_fields``), which
    silently dropped them. Going through the record API keeps them.
    """
    dst_names = set(dst_rec.point_format.dimension_names)
    for dim in src_rec.point_format.dimension_names:
        if dim in skip or dim not in dst_names:
            continue
        dst_rec[dim] = src_rec[dim]
    dst_rec.x = np.asarray(src_rec.x)
    dst_rec.y = np.asarray(src_rec.y)
    dst_rec.z = np.asarray(src_rec.z)


def tile_core(tile: dict) -> tuple[float, float, float, float] | None:
    """Core bounds ``(x0, y0, x1, y1)`` of a tile (buffer excluded) when known."""
    bounds = tile.get("bounds")
    if bounds and len(bounds) == 4:
        return tuple(float(v) for v in bounds)  # type: ignore[return-value]
    keys = ("core_x_min", "core_y_min", "core_x_max", "core_y_max")
    if all(k in tile for k in keys):
        return tuple(float(tile[k]) for k in keys)  # type: ignore[return-value]
    return None


class PointFeatureSet:
    """Lazy per-point feature matrix (voxel-level storage + inverse maps)."""

    def __init__(self, names, point_cols, blocks, n_points: int):
        self.names: list[str] = list(names)
        self._point_cols = point_cols
        self._blocks = blocks
        self.n = int(n_points)

    def take(self, idx=slice(None)) -> np.ndarray:
        cols = [col[idx][:, None] for col in self._point_cols]
        cols.extend(feat[inv[idx]] for feat, inv in self._blocks)
        return np.hstack(cols).astype(np.float32, copy=False)


def _height_above_local_min(xs, ys, zs, cell: float) -> np.ndarray:
    from scipy import ndimage

    cell = float(cell)
    x0 = float(xs.min())
    y0 = float(ys.min())
    while True:
        w = int((xs.max() - x0) / cell) + 1
        h = int((ys.max() - y0) / cell) + 1
        if w * h <= 25_000_000:
            break
        cell *= 2.0
    ix = ((xs - x0) / cell).astype(np.int64)
    iy = ((ys - y0) / cell).astype(np.int64)
    flat = iy * w + ix
    grid = np.full(h * w, np.inf, dtype=np.float64)
    np.minimum.at(grid, flat, zs)
    grid = ndimage.minimum_filter(grid.reshape(h, w), size=3, mode="nearest")
    return (zs - grid.ravel()[flat]).astype(np.float32)


def _scale_block(xyz: np.ndarray, radius: float, workers: int = -1):
    """Voxel-level eigen/height-statistics for one radius -> ``(feat, inv)``."""
    from scipy.spatial import cKDTree

    if xyz.shape[0] == 0:
        return np.zeros((0, len(_SCALE_FEATURES)), dtype=np.float32), np.zeros(0, dtype=np.int32)
    origin = xyz.min(axis=0)
    local = (xyz - origin).astype(np.float32, copy=False)
    voxel = radius / 4.0
    while True:
        ijk = np.floor(local / voxel).astype(np.int64)
        dims = ijk.max(axis=0) + 1
        if float(dims[0]) * float(dims[1]) * float(dims[2]) < 4.0e18:
            break
        voxel *= 2.0
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    del ijk
    uniq, inv = np.unique(key, return_inverse=True)
    del key
    m = int(uniq.size)
    inv = inv.astype(np.int32, copy=False)
    cnt = np.bincount(inv, minlength=m).astype(np.float32)
    cen = np.empty((m, 3), dtype=np.float32)
    for c in range(3):
        cen[:, c] = (np.bincount(inv, weights=local[:, c], minlength=m) / cnt).astype(np.float32)
    del local

    tree = cKDTree(cen)
    ext = np.vstack([cen, np.zeros((1, 3), dtype=np.float32)])
    feat = np.full((m, len(_SCALE_FEATURES)), np.nan, dtype=np.float32)
    for s in range(0, m, _CHUNK):
        q = cen[s : s + _CHUNK]
        dist, nn = tree.query(q, k=_MAX_NEIGHBORS, distance_upper_bound=radius, workers=workers)
        valid = np.isfinite(dist)
        nv = valid.sum(axis=1)
        ok = nv >= _MIN_NEIGHBORS
        if not np.any(ok):
            continue
        nn_ok = nn[ok]
        valid_ok = valid[ok]
        denom = nv[ok].astype(np.float32)
        nbr = ext[nn_ok]
        # Invalid neighbor slots point to ext[m] == (0, 0, 0), so sum and
        # second-moment matmul skip masking; E[X^2] - E[X]^2 avoids (N, K, 3) diff.
        mean = nbr.sum(axis=1) / denom[:, None]
        cov = (
            np.matmul(nbr.swapaxes(1, 2), nbr) / denom[:, None, None]
            - mean[:, :, None] * mean[:, None, :]
        )
        evals, evecs = np.linalg.eigh(cov)
        l3 = np.maximum(evals[:, 0], 0.0)
        l2 = np.maximum(evals[:, 1], 0.0)
        l1 = np.maximum(evals[:, 2], 1e-12)
        total = np.maximum(l1 + l2 + l3, 1e-12)
        zvals = nbr[..., 2]
        zmax = np.where(valid_ok, zvals, -np.inf).max(axis=1)
        zmin = np.where(valid_ok, zvals, np.inf).min(axis=1)
        z_range = zmax - zmin
        xy_spread = np.sqrt(np.maximum(cov[:, 0, 0] + cov[:, 1, 1], 0.0))
        same_level = np.abs(zvals - q[ok, 2][:, None]) <= voxel
        z_level_frac = np.sum(same_level & valid_ok, axis=1) / denom
        block = np.stack(
            [
                (l1 - l2) / l1,
                (l2 - l3) / l1,
                l3 / l1,
                (l1 - l3) / l1,
                np.cbrt(l1 * l2 * l3),
                l3 / total,
                1.0 - np.abs(evecs[:, 2, 0]),
                z_range,
                np.sqrt(np.maximum(cov[:, 2, 2], 0.0)),
                q[ok, 2] - mean[:, 2],
                xy_spread,
                z_range / (xy_spread + 1e-6),
                z_level_frac,
                denom,
            ],
            axis=1,
        )
        feat[s : s + _CHUNK][ok] = block.astype(np.float32, copy=False)
    return feat, inv


def compute_point_features(
    xs,
    ys,
    zs,
    *,
    radii=DEFAULT_RADII,
    height_cells=DEFAULT_HEIGHT_CELLS,
    use_intensity: bool = False,
    intensity=None,
    use_returns: bool = False,
    return_number=None,
    number_of_returns=None,
    use_rgb: bool = False,
    red=None,
    green=None,
    blue=None,
    workers: int = -1,
) -> PointFeatureSet:
    """Build the density-invariant feature set for one cloud/tile."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    n = xs.shape[0]
    names: list[str] = []
    point_cols: list[np.ndarray] = []

    for cell in height_cells:
        names.append(f"h_local_{cell:g}")
        point_cols.append(_height_above_local_min(xs, ys, zs, cell))
    if use_intensity:
        names.append("intensity_norm")
        if intensity is None:
            point_cols.append(np.full(n, np.nan, dtype=np.float32))
        else:
            inten = np.asarray(intensity, dtype=np.float32)
            scale = max(float(np.percentile(inten, 99.0)), 1.0)
            point_cols.append((inten / scale).astype(np.float32))
    if use_returns:
        names.append("return_ratio")
        if return_number is None or number_of_returns is None:
            point_cols.append(np.full(n, np.nan, dtype=np.float32))
        else:
            rn = np.asarray(return_number, dtype=np.float32)
            nr = np.maximum(np.asarray(number_of_returns, dtype=np.float32), 1.0)
            point_cols.append((rn / nr).astype(np.float32))
    if use_rgb:
        names.extend(("r_norm", "g_norm", "b_norm", "exg"))
        if red is None or green is None or blue is None:
            for _ in range(4):
                point_cols.append(np.full(n, np.nan, dtype=np.float32))
        else:
            r_arr = np.asarray(red, dtype=np.float32)
            g_arr = np.asarray(green, dtype=np.float32)
            b_arr = np.asarray(blue, dtype=np.float32)
            max_val = max(
                float(r_arr.max()) if n else 0.0,
                float(g_arr.max()) if n else 0.0,
                float(b_arr.max()) if n else 0.0,
            )
            scale = 65535.0 if max_val > 255.0 else 255.0
            rn = r_arr / scale
            gn = g_arr / scale
            bn = b_arr / scale
            point_cols.extend((rn, gn, bn, (2.0 * gn - rn - bn).astype(np.float32)))

    xyz = np.column_stack([xs, ys, zs])
    blocks = []
    for radius in radii:
        feat, inv = _scale_block(xyz, float(radius), workers=workers)
        blocks.append((feat, inv))
        names.extend(f"r{radius:g}_{fname}" for fname in _SCALE_FEATURES)
    return PointFeatureSet(names, point_cols, blocks, n)
