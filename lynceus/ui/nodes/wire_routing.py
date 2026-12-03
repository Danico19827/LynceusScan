# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Smart obstacle-avoiding wire routing and directional arrowhead helpers.

Kept separate from ``canvas.py`` (and never imports ``canvas``) so the canvas
architecture contract stays intact and routing is pure and unit-testable.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainterPath, QPainterPathStroker, QPolygonF


def bezier_path(start: QPointF, end: QPointF) -> QPainterPath:
    """Standard horizontal cubic Bezier between two port centers."""
    dx = max(40.0, abs(end.x() - start.x()) * 0.5)
    path = QPainterPath(start)
    path.cubicTo(
        start.x() + dx, start.y(), end.x() - dx, end.y(), end.x(), end.y()
    )
    return path


def rounded_polyline_path(points: list[QPointF], radius: float = 16.0) -> QPainterPath:
    """Straight line segments with smooth rounded fillets ONLY at bend vertices."""
    if len(points) < 2:
        return QPainterPath()
    if len(points) == 2:
        p = QPainterPath(points[0])
        p.lineTo(points[1])
        return p

    path = QPainterPath(points[0])
    n = len(points)
    for i in range(1, n - 1):
        prev_pt = points[i - 1]
        curr_pt = points[i]
        next_pt = points[i + 1]

        v_in_x = curr_pt.x() - prev_pt.x()
        v_in_y = curr_pt.y() - prev_pt.y()
        len_in = math.hypot(v_in_x, v_in_y)

        v_out_x = next_pt.x() - curr_pt.x()
        v_out_y = next_pt.y() - curr_pt.y()
        len_out = math.hypot(v_out_x, v_out_y)

        if len_in < 1e-3 or len_out < 1e-3:
            path.lineTo(curr_pt)
            continue

        d = min(radius, len_in * 0.42, len_out * 0.42)
        p_enter = QPointF(
            curr_pt.x() - (v_in_x / len_in) * d,
            curr_pt.y() - (v_in_y / len_in) * d,
        )
        p_exit = QPointF(
            curr_pt.x() + (v_out_x / len_out) * d,
            curr_pt.y() + (v_out_y / len_out) * d,
        )
        path.lineTo(p_enter)
        path.quadTo(curr_pt, p_exit)

    path.lineTo(points[-1])
    return path


def closest_segment_index(points: list[QPointF], pos: QPointF) -> int:
    """Return index ``i`` (0..len-2) of the segment ``(points[i], points[i+1])`` closest to ``pos``."""
    best_idx = 0
    best_d2 = float("inf")
    for i in range(len(points) - 1):
        a = points[i]
        b = points[i + 1]
        abx = b.x() - a.x()
        aby = b.y() - a.y()
        ab2 = abx * abx + aby * aby
        if ab2 < 1e-6:
            proj = a
        else:
            t = max(0.0, min(1.0, ((pos.x() - a.x()) * abx + (pos.y() - a.y()) * aby) / ab2))
            proj = QPointF(a.x() + t * abx, a.y() + t * aby)
        dx = pos.x() - proj.x()
        dy = pos.y() - proj.y()
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_idx = i
    return best_idx


def route_wire_path(
    start: QPointF,
    end: QPointF,
    obstacles: list[QRectF] | None = None,
    waypoints: list[QPointF] | None = None,
    pad: float = 20.0,
) -> QPainterPath:
    """Route a wire from ``start`` to ``end``, honoring manual waypoints or avoiding nodes."""
    if waypoints:
        return rounded_polyline_path([start, *waypoints, end], radius=16.0)

    base = bezier_path(start, end)
    if not obstacles:
        return base

    # Check if the direct Bezier stroke intersects any padded obstacle rectangle
    stroker = QPainterPathStroker()
    stroker.setWidth(2.0)
    base_stroke = stroker.createStroke(base)
    blocking: list[QRectF] = []
    for rect in obstacles:
        padded = rect.adjusted(-pad, -pad, pad, pad)
        if base_stroke.intersects(padded):
            blocking.append(padded)

    if not blocking:
        return base

    # Compute shortest top vs. bottom detour around the union of blocking boxes
    union = blocking[0]
    for r in blocking[1:]:
        union = union.united(r)

    top_y = union.top() - 22.0
    bot_y = union.bottom() + 22.0
    mid_y = 0.5 * (start.y() + end.y())
    cost_top = abs(start.y() - top_y) + abs(end.y() - top_y)
    cost_bot = abs(start.y() - bot_y) + abs(end.y() - bot_y)
    detour_y = top_y if (cost_top <= cost_bot or (abs(cost_top - cost_bot) < 10.0 and mid_y <= union.center().y())) else bot_y

    x_left = union.left() - 10.0
    x_right = union.right() + 10.0
    if end.x() >= start.x() and x_left > start.x() and x_right < end.x():
        wp = [QPointF(x_left, detour_y), QPointF(x_right, detour_y)]
    elif end.x() >= start.x():
        wp = [QPointF(0.5 * (start.x() + end.x()), detour_y)]
    else:
        # Backward wire (target left of source): loop cleanly outside
        wp = [QPointF(start.x() + 36.0, detour_y), QPointF(end.x() - 36.0, detour_y)]
    return rounded_polyline_path([start, *wp, end], radius=18.0)


def wire_midpoint_arrow(path: QPainterPath, size: float = 8.0) -> QPolygonF | None:
    """Return a directional triangle polygon at the wire midpoint pointing along the flow."""
    if path.isEmpty() or path.length() < 28.0:
        return None
    pt = path.pointAtPercent(0.5)
    angle_deg = path.angleAtPercent(0.5)
    # QPainterPath.angleAtPercent is counter-clockwise from +X in math coords;
    # in screen coords (+Y down), direction vector is (cos(-a), sin(-a)) = (cos(a), -sin(a))
    rad = math.radians(angle_deg)
    ux = math.cos(rad)
    uy = -math.sin(rad)
    px = -uy
    py = ux

    tip = QPointF(pt.x() + ux * (size * 0.6), pt.y() + uy * (size * 0.6))
    back_x = pt.x() - ux * (size * 0.5)
    back_y = pt.y() - uy * (size * 0.5)
    left = QPointF(back_x + px * (size * 0.45), back_y + py * (size * 0.45))
    right = QPointF(back_x - px * (size * 0.45), back_y - py * (size * 0.45))
    return QPolygonF([tip, left, right])
