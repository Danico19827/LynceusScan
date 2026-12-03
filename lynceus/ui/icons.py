# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared crisp monochrome SVG icons rendered for Qt widgets."""

from __future__ import annotations

import weakref
from collections.abc import Callable

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# Consistent 1.6px-stroke icon paths (16x16 viewBox)
ICON_PLAY = '<polygon points="4.5,3 13,8 4.5,13"/>'
ICON_PAUSE = '<path d="M5.5 3.5v9M10.5 3.5v9"/>'
ICON_STOP = '<rect x="4" y="4" width="8" height="8" rx="1"/>'
ICON_MINUS = '<path d="M3.5 8h9"/>'
ICON_PLUS = '<path d="M8 3.5v9M3.5 8h9"/>'
ICON_RESET = '<path d="M3 8a5 5 0 1 0 1.5-3.5L3 6"/><path d="M3 3v3h3"/>'
ICON_FIT = '<path d="M2.5 5.5V3a.5.5 0 0 1 .5-.5h2.5M10.5 2.5H13a.5.5 0 0 1 .5.5v2.5M13.5 10.5V13a.5.5 0 0 1-.5.5h-2.5M5.5 13.5H3a.5.5 0 0 1-.5-.5v-2.5"/>'
ICON_GRID = '<circle cx="4.5" cy="4.5" r="1"/><circle cx="11.5" cy="4.5" r="1"/><circle cx="4.5" cy="11.5" r="1"/><circle cx="11.5" cy="11.5" r="1"/><path d="M8 3.5v9M3.5 8h9"/>'
ICON_REFRESH = '<path d="M13 8a5 5 0 1 1-1.3-3.3L13 6"/><path d="M13 3v3h-3"/>'
ICON_FOLDER = '<path d="M2 4.5A1.5 1.5 0 0 1 3.5 3H6l1.5 1.8h5A1.5 1.5 0 0 1 14 6.3v5.2A1.5 1.5 0 0 1 12.5 13h-9A1.5 1.5 0 0 1 2 11.5Z"/>'
ICON_TRASH = '<path d="M3 4.5h10M6 4.5V3h4v1.5M5 4.5l.7 8.5h4.6l.7-8.5"/>'
ICON_BROOM = '<path d="M10.5 2.5 6 7M4 9l3 3 5-5-3-3-5 5Zm0 0-1.5 4.5L7 12"/>'
ICON_LAYERS = '<polygon points="8,2.5 14,5.5 8,8.5 2,5.5"/><path d="M2 8.2l6 3 6-3M2 10.8l6 3 6-3"/>'
ICON_EXTERNAL = '<path d="M9.5 2.5h4v4M13.5 2.5 7.5 8.5M12 9v3.5a1 1 0 0 1-1 1H3.5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1H7"/>'
ICON_CHEVRON_RIGHT = '<path d="M6 4l4 4-4 4"/>'
ICON_CHEVRON_DOWN = '<path d="M4 6l4 4 4-4"/>'
ICON_CLOSE = '<path d="M4 4 12 12M12 4 4 12"/>'
ICON_TERMINAL = '<rect x="2" y="3" width="12" height="10" rx="1.5"/><path d="M5 6.5l2.5 2L5 10.5M9 10.5h2.5"/>'
ICON_SLIDERS = '<path d="M2.5 5h2M7.5 5h6M2.5 11h6M11.5 11h2"/><circle cx="6" cy="5" r="1.5"/><circle cx="10" cy="11" r="1.5"/>'
ICON_SPARKLES = '<path d="M8 2.2 9.4 6.6 13.8 8 9.4 9.4 8 13.8 6.6 9.4 2.2 8 6.6 6.6Z"/><path d="M12.5 2.5v2M11.5 3.5h2"/>'
ICON_UNDO = '<path d="M4 6.5h6.5a3 3 0 0 1 0 6H7.5"/><path d="M6.5 4 4 6.5 6.5 9"/>'
ICON_KEY = '<circle cx="5.5" cy="8" r="2.5"/><path d="M8 8h5.5M11.5 8v2.2M13.5 8v1.6"/>'
ICON_SEND = '<path d="M2.5 8 13.5 2.8 10.5 13.5 8 9.2Z"/><path d="M8 9.2 13.5 2.8"/>'
ICON_COPY = '<rect x="5.5" y="5.5" width="8" height="8" rx="1.2"/><path d="M3.5 10.5H3a1.2 1.2 0 0 1-1.2-1.2V3A1.2 1.2 0 0 1 3 1.8h6.3A1.2 1.2 0 0 1 10.5 3v.5"/>'
ICON_LAYOUT = '<rect x="2" y="3" width="4" height="3.5" rx="0.8"/><rect x="2" y="9.5" width="4" height="3.5" rx="0.8"/><rect x="10" y="6.2" width="4" height="3.6" rx="0.8"/><path d="M6 4.8h2v3.2h2M6 11.2h2V8"/>'


def svg_icon(body: str, color: str, size: int = 14) -> QIcon:
    """Render a 16x16 SVG stroke path into a crisp transparent QIcon."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" '
        f'fill="none" stroke="{color}" stroke-width="1.6" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    return QIcon(pm)


def _disconnect_quiet(signal, slot) -> None:
    """Disconnect a Qt signal without failing if receiver/signal was torn down."""
    try:
        signal.disconnect(slot)
    except (RuntimeError, TypeError):
        pass


def bind_themed_icon(
    widget,
    body: str | Callable[[], str],
    role: str | Callable[[], str] = "text",
    size: int = 14,
) -> Callable[[], None]:
    """Bind an SVG icon to ``widget`` and recolor it live on theme changes."""
    from lynceus.ui.branding import THEME_COLORS
    from lynceus.ui.theming import theme_changed

    ref = weakref.ref(widget)

    def _refresh(_theme_id: str = "") -> None:
        w = ref()
        if w is None:
            _disconnect_quiet(theme_changed, _refresh)
            return
        svg_body = body() if callable(body) else body
        color_role = role() if callable(role) else role
        try:
            color = THEME_COLORS.get(color_role) or THEME_COLORS["text"]
            w.setIcon(svg_icon(svg_body, color, size))
            if hasattr(w, "setIconSize"):
                w.setIconSize(QSize(size, size))
        except RuntimeError:
            _disconnect_quiet(theme_changed, _refresh)

    _refresh()
    theme_changed.connect(_refresh)
    widget.destroyed.connect(
        lambda _obj=None: _disconnect_quiet(theme_changed, _refresh)
    )
    return _refresh


def bind_themed_pixmap(
    label,
    body: str | Callable[[], str],
    role: str | Callable[[], str] = "muted",
    size: int = 14,
) -> Callable[[], None]:
    """Bind an SVG pixmap to a ``QLabel`` and recolor it live on theme changes."""
    from lynceus.ui.branding import THEME_COLORS
    from lynceus.ui.theming import theme_changed

    ref = weakref.ref(label)

    def _refresh(_theme_id: str = "") -> None:
        lbl = ref()
        if lbl is None:
            _disconnect_quiet(theme_changed, _refresh)
            return
        svg_body = body() if callable(body) else body
        color_role = role() if callable(role) else role
        try:
            color = THEME_COLORS.get(color_role) or THEME_COLORS["text"]
            pm = svg_icon(svg_body, color, size).pixmap(
                QSize(size, size)
            )
            lbl.setPixmap(pm)
        except RuntimeError:
            _disconnect_quiet(theme_changed, _refresh)

    _refresh()
    theme_changed.connect(_refresh)
    label.destroyed.connect(
        lambda _obj=None: _disconnect_quiet(theme_changed, _refresh)
    )
    return _refresh
