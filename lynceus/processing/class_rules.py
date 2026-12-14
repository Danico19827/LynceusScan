# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Non-destructive interactive point-cloud classification rules (Qt-free).

Rules can be captured interactively in the 3D viewer (screen-space lasso,
3D axis-aligned box, or XY polygon with optional Z band), toggled/undone
non-destructively, saved to JSON, and replayed on the full-resolution cloud
without losing original classifications or overwriting protected classes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

RULES_SCHEMA = "lynceus-class-rules"
RULES_VERSION = 1


def save_rules(path: str | Path, rules: list[dict[str, Any]]) -> Path:
    """Persist a list of classification rules to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": RULES_SCHEMA,
        "version": RULES_VERSION,
        "rules": list(rules),
    }
    target.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_rules(path: str | Path) -> list[dict[str, Any]]:
    """Load classification rules from JSON."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    if not isinstance(doc, dict) or doc.get("schema") != RULES_SCHEMA:
        raise ValueError(f"Not a LynceusScan class-rules file: {path}")
    return [r for r in (doc.get("rules") or []) if isinstance(r, dict)]


def _points_in_polygon_2d(px: np.ndarray, py: np.ndarray, coords: list) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon mask with fast bbox pre-reject."""
    if len(coords) < 3 or px.size == 0:
        return np.zeros(px.shape[0], dtype=bool)
    poly = np.asarray(coords, dtype=np.float64)
    xmin, xmax = float(poly[:, 0].min()), float(poly[:, 0].max())
    ymin, ymax = float(poly[:, 1].min()), float(poly[:, 1].max())
    in_bbox = (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)
    if not np.any(in_bbox):
        return np.zeros(px.shape[0], dtype=bool)

    idx = np.flatnonzero(in_bbox)
    bx = px[idx]
    by = py[idx]
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    dx = x1 - x0
    dy = y1 - y0
    denom = np.where(np.abs(dy) > 1e-12, dy, 1e-12)
    inv_slope = dx / denom

    hit_local = np.zeros(bx.shape[0], dtype=bool)
    # Chunk only bbox-surviving points to keep memory flat and L2-cache friendly.
    for start in range(0, bx.shape[0], 100_000):
        end = min(bx.shape[0], start + 100_000)
        xs = bx[start:end, None]
        ys = by[start:end, None]
        cond = (y0 > ys) != (y1 > ys)
        x_int = x0 + (ys - y0) * inv_slope
        hit_local[start:end] = (np.sum(cond & (xs < x_int), axis=1) & 1) == 1

    inside = np.zeros(px.shape[0], dtype=bool)
    inside[idx[hit_local]] = True
    return inside


def _rule_mask(xyz: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    rtype = str(rule.get("type") or "").strip().lower()
    n = xyz.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)

    if rtype == "box":
        bounds = rule.get("bounds")
        if not bounds or len(bounds) != 6:
            return np.zeros(n, dtype=bool)
        x0, y0, z0, x1, y1, z1 = (float(v) for v in bounds)
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        if z0 > z1:
            z0, z1 = z1, z0
        return (
            (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1)
            & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
            & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)
        )

    if rtype == "polygon_xy":
        coords = rule.get("coords") or []
        mask = _points_in_polygon_2d(xyz[:, 0], xyz[:, 1], coords)
        if rule.get("z_min") is not None:
            mask &= xyz[:, 2] >= float(rule["z_min"])
        if rule.get("z_max") is not None:
            mask &= xyz[:, 2] <= float(rule["z_max"])
        return mask

    if rtype == "screen_lasso":
        poly_ndc = rule.get("polygon_ndc") or []
        mvp_raw = rule.get("mvp")
        if len(poly_ndc) < 3 or mvp_raw is None:
            return np.zeros(n, dtype=bool)
        mvp = np.asarray(mvp_raw, dtype=np.float64).reshape(4, 4)
        hom = np.empty((n, 4), dtype=np.float64)
        hom[:, :3] = xyz
        hom[:, 3] = 1.0
        clip = hom @ mvp.T
        w = clip[:, 3]
        in_front = w > 1e-6
        ndc_x = np.zeros(n, dtype=np.float64)
        ndc_y = np.zeros(n, dtype=np.float64)
        ndc_z = np.full(n, 2.0, dtype=np.float64)
        ndc_x[in_front] = clip[in_front, 0] / w[in_front]
        ndc_y[in_front] = clip[in_front, 1] / w[in_front]
        ndc_z[in_front] = clip[in_front, 2] / w[in_front]
        visible = in_front & (ndc_z >= -1.0) & (ndc_z <= 1.0)
        mask = np.zeros(n, dtype=bool)
        if np.any(visible):
            mask[visible] = _points_in_polygon_2d(
                ndc_x[visible], ndc_y[visible], poly_ndc
            )
        return mask

    return np.zeros(n, dtype=bool)


def compute_rules_mask(xyz: np.ndarray, rules: list[dict[str, Any]]) -> np.ndarray:
    """Return a boolean mask of points matched by enabled rules.

    Rules apply in order: default ``op="add"`` unions into the mask, while
    ``op="subtract"`` carves/removes points from the accumulated mask.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    combined = np.zeros(pts.shape[0], dtype=bool)
    for rule in rules or ():
        if not isinstance(rule, dict) or not rule.get("enabled", True):
            continue
        hit = _rule_mask(pts, rule)
        if str(rule.get("op") or "add").lower() == "subtract":
            combined &= ~hit
        else:
            combined |= hit
    return combined


def apply_class_rules(
    xyz: np.ndarray,
    cls: np.ndarray,
    rules: list[dict[str, Any]],
) -> np.ndarray:
    """Apply enabled classification rules sequentially, respecting protections.

    Returns a new ``uint8`` classification array; never mutates ``cls``.
    """
    out = np.asarray(cls, dtype=np.uint8).copy()
    pts = np.asarray(xyz, dtype=np.float64)
    for rule in rules or ():
        if not isinstance(rule, dict) or not rule.get("enabled", True):
            continue
        target = rule.get("target_class")
        if target is None:
            continue
        target_code = int(target)
        if not 0 <= target_code <= 255:
            continue
        hit = _rule_mask(pts, rule)
        if not np.any(hit):
            continue
        protect = rule.get("protect_classes") or []
        if protect:
            hit &= ~np.isin(out, [int(c) for c in protect])
        sources = rule.get("source_classes")
        if sources:
            hit &= np.isin(out, [int(c) for c in sources])
        out[hit] = target_code
    return out
