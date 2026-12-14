# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Global wheel guard: unfocused spinboxes, combos and sliders never eat scroll."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QSlider,
    QWidget,
)

_GUARDED_TYPES = (QAbstractSpinBox, QComboBox, QSlider)


def _nearest_scroll_area(widget: QWidget) -> QAbstractScrollArea | None:
    cur = widget.parentWidget()
    while cur is not None:
        if isinstance(cur, QAbstractScrollArea):
            return cur
        cur = cur.parentWidget()
    return None


class _WheelGuardFilter(QObject):
    """Ignore wheel edits unless the target input explicitly has focus."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.Wheel
            and isinstance(obj, _GUARDED_TYPES)
            and not obj.hasFocus()
        ):
            # Keep click-to-focus working for subsequent deliberate wheel edits.
            if obj.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            scroll = _nearest_scroll_area(obj)
            event.ignore()
            if scroll is not None and scroll.viewport() is not None:
                QApplication.sendEvent(scroll.viewport(), event)
            return True
        return False


def install_global_wheel_guard(app: QApplication) -> _WheelGuardFilter:
    """Install the wheel guard once on ``app`` (keeps a strong reference)."""
    existing = getattr(app, "_lynceus_wheel_guard", None)
    if existing is not None:
        return existing
    guard = _WheelGuardFilter(app)
    app.installEventFilter(guard)
    app._lynceus_wheel_guard = guard  # type: ignore[attr-defined]
    return guard
