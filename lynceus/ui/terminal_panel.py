# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Hidden-by-default Python Terminal widget mirroring live stdout/stderr/logs."""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import re
import sys
import threading

from PySide6.QtCore import QEvent, Qt, QTimer, Signal, qInstallMessageHandler
from PySide6.QtGui import QColor, QFont, QKeySequence, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lynceus.console_capture import (
    active_log_path,
    classify_line,
    default_console_log_path,
)
from lynceus.plugins.locale import t
from lynceus.ui.branding import THEME_COLORS
from lynceus.ui.fonts import font_changed, scaled_point_size
from lynceus.ui.theming import theme_changed
from lynceus.ui.translate import set_combo_items

_MAX_UI_LINES = 5000
_INITIAL_TAIL_BYTES = 512 * 1024
_POLL_VISIBLE_MS = 100
_POLL_HIDDEN_MS = 1000

_QT_BRIDGE_LOCK = threading.Lock()
_QT_BRIDGE_INSTALLED = False
_QT_IN_HANDLER = threading.local()
_SUPPRESSED_QT_WARNINGS = ("QFont::setPointSize: Point size <= 0",)


def install_qt_message_bridge() -> None:
    """Route Qt warnings/criticals/fatals into ``sys.stderr`` (captured by terminal)."""
    global _QT_BRIDGE_INSTALLED
    with _QT_BRIDGE_LOCK:
        if _QT_BRIDGE_INSTALLED:
            return
        from PySide6.QtCore import QtMsgType

        debug_enabled = os.environ.get("LYNCEUS_QT_DEBUG", "").strip() == "1"

        def _qt_handler(msg_type, _context, message: str) -> None:
            if getattr(_QT_IN_HANDLER, "busy", False):
                return
            if msg_type == QtMsgType.QtWarningMsg and any(
                frag in message for frag in _SUPPRESSED_QT_WARNINGS
            ):
                return
            prefix_map = {
                QtMsgType.QtWarningMsg: "[Qt Warning] ",
                QtMsgType.QtCriticalMsg: "[Qt Critical] ",
                QtMsgType.QtFatalMsg: "[Qt Fatal] ",
            }
            if debug_enabled:
                prefix_map[QtMsgType.QtDebugMsg] = "[Qt Debug] "
                prefix_map[QtMsgType.QtInfoMsg] = "[Qt Info] "
            prefix = prefix_map.get(msg_type)
            if prefix is None:
                return
            _QT_IN_HANDLER.busy = True
            try:
                err = sys.stderr
                if err is not None:
                    err.write(f"{prefix}{message}\n")
                    err.flush()
            except Exception:
                pass
            finally:
                _QT_IN_HANDLER.busy = False

        qInstallMessageHandler(_qt_handler)
        _QT_BRIDGE_INSTALLED = True


class _TerminalTextView(QPlainTextEdit):
    """Read-only monospace terminal view preserving native Copy & Select All."""

    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("terminalOutput")
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self.setMaximumBlockCount(_MAX_UI_LINES)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.apply_font_scale()

    def apply_font_scale(self) -> None:
        font = QFont("Consolas", scaled_point_size(9))
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(font)

    def event(self, ev) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride:
            if (
                ev.matches(QKeySequence.StandardKey.Copy)
                or ev.matches(QKeySequence.StandardKey.SelectAll)
                or ev.matches(QKeySequence.StandardKey.Paste)
                or ev.matches(QKeySequence.StandardKey.Cut)
            ):
                ev.accept()
                return True
        return super().event(ev)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        copy_act = menu.addAction(t("Copy"))
        copy_act.setEnabled(self.textCursor().hasSelection())
        copy_act.triggered.connect(self.copy)

        copy_all_act = menu.addAction(t("Copy All"))
        copy_all_act.triggered.connect(self.copy_all)

        select_all_act = menu.addAction(t("Select All"))
        select_all_act.triggered.connect(self.selectAll)

        menu.addSeparator()
        clear_act = menu.addAction(t("Clear"))
        clear_act.triggered.connect(self.clear_requested.emit)
        menu.exec(event.globalPos())

    def copy_all(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.toPlainText())


class TerminalPanel(QWidget):
    """Collapsible Python terminal viewer mirroring live console & worker logs."""

    close_requested = Signal()
    unread_errors_changed = Signal(int)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        log_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("terminalPanel")
        self._explicit_log_path = Path(log_path) if log_path is not None else None
        self._lines: deque[tuple[str, str]] = deque(maxlen=_MAX_UI_LINES)
        self._has_partial_line = False
        self._in_traceback = False
        self._file_offset = 0
        self._unread_errors = 0
        self._error_count = 0
        self._warning_count = 0
        self._programmatic_scroll = False

        self._build_ui()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(_POLL_HIDDEN_MS)
        self._poll_timer.timeout.connect(self._on_poll_timer)
        self._poll_timer.start()

        theme_changed.connect(self._on_theme_changed)
        font_changed.connect(self._on_font_changed)
        self.destroyed.connect(self._disconnect_signals)

    def _disconnect_signals(self, *_args) -> None:
        for sig, slot in (
            (theme_changed, self._on_theme_changed),
            (font_changed, self._on_font_changed),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _on_font_changed(self, _family: str = "") -> None:
        try:
            self._output.apply_font_scale()
        except RuntimeError:
            self._disconnect_signals()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QWidget(self)
        header.setObjectName("terminalHeader")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(8, 4, 8, 4)
        hl.setSpacing(6)

        self._title_lbl = QLabel(t("Terminal"), header)
        self._title_lbl.setObjectName("terminalTitle")
        self._title_lbl.setProperty("origText_en", "Terminal")
        hl.addWidget(self._title_lbl)

        self._meta_lbl = QLabel("", header)
        self._meta_lbl.setObjectName("terminalMeta")
        hl.addWidget(self._meta_lbl)

        hl.addStretch(1)

        self._level_combo = QComboBox(header)
        self._level_combo.setObjectName("terminalLevelCombo")
        set_combo_items(
            self._level_combo,
            [
                ("All", "all"),
                ("Warnings & Errors", "warnings_and_errors"),
                ("Errors", "errors"),
            ],
        )
        self._level_combo.currentIndexChanged.connect(self._rebuild_document)
        hl.addWidget(self._level_combo)

        self._filter_edit = QLineEdit(header)
        self._filter_edit.setObjectName("terminalFilter")
        self._filter_edit.setPlaceholderText(t("Filter output..."))
        self._filter_edit.setProperty("origPh_en", "Filter output...")
        self._filter_edit.setClearButtonEnabled(True)
        self._filter_edit.setMaximumWidth(210)
        self._filter_edit.textChanged.connect(self._rebuild_document)
        hl.addWidget(self._filter_edit)

        self._autoscroll_btn = QToolButton(header)
        self._autoscroll_btn.setText(t("Auto-scroll"))
        self._autoscroll_btn.setProperty("origText_en", "Auto-scroll")
        self._autoscroll_btn.setCheckable(True)
        self._autoscroll_btn.setChecked(True)
        self._autoscroll_btn.toggled.connect(self._on_autoscroll_toggled)
        hl.addWidget(self._autoscroll_btn)

        self._copy_btn = QToolButton(header)
        self._copy_btn.setText(t("Copy"))
        self._copy_btn.setProperty("origText_en", "Copy")
        self._copy_btn.clicked.connect(self.copy_output)
        hl.addWidget(self._copy_btn)

        self._clear_btn = QToolButton(header)
        self._clear_btn.setText(t("Clear"))
        self._clear_btn.setProperty("origText_en", "Clear")
        self._clear_btn.clicked.connect(self.clear_view)
        hl.addWidget(self._clear_btn)

        self._close_btn = QToolButton(header)
        self._close_btn.setText("\u2715")
        self._close_btn.setToolTip(t("Close"))
        self._close_btn.setProperty("origTip_en", "Close")
        self._close_btn.clicked.connect(self.close_requested.emit)
        hl.addWidget(self._close_btn)

        root.addWidget(header)

        self._output = _TerminalTextView(self)
        self._output.clear_requested.connect(self.clear_view)
        vbar = self._output.verticalScrollBar()
        vbar.valueChanged.connect(self._on_scrollbar_moved)
        root.addWidget(self._output, 1)

    def _log_file(self) -> Path:
        if self._explicit_log_path is not None:
            return self._explicit_log_path
        return active_log_path() or default_console_log_path()

    def _on_theme_changed(self, _theme_id: str) -> None:
        if self.isVisible():
            self._rebuild_document()

    def _on_scrollbar_moved(self, value: int) -> None:
        if self._programmatic_scroll:
            return
        vbar = self._output.verticalScrollBar()
        if vbar.maximum() > 0 and value < vbar.maximum() - 4:
            if self._autoscroll_btn.isChecked():
                self._autoscroll_btn.blockSignals(True)
                self._autoscroll_btn.setChecked(False)
                self._autoscroll_btn.blockSignals(False)

    def _on_autoscroll_toggled(self, checked: bool) -> None:
        if checked:
            self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        vbar = self._output.verticalScrollBar()
        self._programmatic_scroll = True
        try:
            vbar.setValue(vbar.maximum())
        finally:
            self._programmatic_scroll = False

    def copy_output(self) -> None:
        """Copy selected text if any, otherwise copy all displayed lines."""
        cursor = self._output.textCursor()
        if cursor.hasSelection():
            self._output.copy()
        else:
            self._output.copy_all()

    def clear_view(self) -> None:
        """Clear the visible buffer and advance tail offset without deleting the log."""
        self._lines.clear()
        self._has_partial_line = False
        self._in_traceback = False
        self._error_count = 0
        self._warning_count = 0
        self._unread_errors = 0
        self.unread_errors_changed.emit(0)
        log_f = self._log_file()
        try:
            if log_f.is_file():
                self._file_offset = log_f.stat().st_size
        except OSError:
            pass
        self._output.clear()
        self._refresh_meta()

    def refresh_now(self) -> None:
        """Synchronously read any new log bytes and update UI if visible."""
        self._poll_tail(render=self.isVisible())

    def shutdown(self) -> None:
        """Stop polling timers cleanly before window shutdown."""
        if self._poll_timer.isActive():
            self._poll_timer.stop()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._unread_errors != 0:
            self._unread_errors = 0
            self.unread_errors_changed.emit(0)
        self._poll_tail(render=False)
        self._rebuild_document()
        if self._autoscroll_btn.isChecked():
            self._scroll_to_bottom()
        self._poll_timer.setInterval(_POLL_VISIBLE_MS)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._poll_timer.setInterval(_POLL_HIDDEN_MS)

    def _on_poll_timer(self) -> None:
        self._poll_tail(render=self.isVisible())

    def _poll_tail(self, *, render: bool) -> None:
        log_f = self._log_file()
        if not log_f.is_file():
            return
        try:
            size = log_f.stat().st_size
        except OSError:
            return

        if size == self._file_offset:
            return

        reset_tail = size < self._file_offset
        if reset_tail:
            self._lines.clear()
            self._has_partial_line = False
            self._in_traceback = False
            self._error_count = 0
            self._warning_count = 0
            self._file_offset = max(0, size - _INITIAL_TAIL_BYTES)
        elif self._file_offset == 0 and size > _INITIAL_TAIL_BYTES:
            self._file_offset = size - _INITIAL_TAIL_BYTES
            reset_tail = True

        try:
            with log_f.open("rb") as fh:
                fh.seek(self._file_offset)
                if reset_tail and self._file_offset > 0:
                    fh.readline()
                raw = fh.read()
                self._file_offset = fh.tell()
        except OSError:
            return

        if not raw:
            return

        chunk = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        had_partial = self._has_partial_line
        prev_prefix = ""
        if had_partial and self._lines:
            old_lvl, prev_prefix = self._lines.pop()
            if old_lvl == "error" and self._error_count > 0:
                self._error_count -= 1
            elif old_lvl == "warning" and self._warning_count > 0:
                self._warning_count -= 1
            self._has_partial_line = False

        combined = prev_prefix + chunk
        ends_nl = combined.endswith("\n")
        segments = combined.split("\n")
        if ends_nl:
            segments.pop()

        new_errors = 0
        appended: list[tuple[str, str]] = []
        last_idx = len(segments) - 1
        for i, line_text in enumerate(segments):
            is_partial = (i == last_idx) and not ends_nl
            if is_partial and line_text == "":
                continue
            if is_partial:
                lvl, _ = classify_line(line_text, in_traceback=self._in_traceback)
                self._has_partial_line = True
            else:
                lvl, self._in_traceback = classify_line(
                    line_text, in_traceback=self._in_traceback
                )
            if lvl == "error":
                self._error_count += 1
                if not is_partial:
                    new_errors += 1
            elif lvl == "warning":
                self._warning_count += 1
            item = (lvl, line_text)
            self._lines.append(item)
            appended.append(item)

        if not self.isVisible() and new_errors > 0:
            self._unread_errors += new_errors
            self.unread_errors_changed.emit(self._unread_errors)

        if render:
            if reset_tail or had_partial or len(self._lines) >= _MAX_UI_LINES:
                self._rebuild_document()
            else:
                self._append_lines_incremental(appended)
            self._refresh_meta()

    def _active_filters(self) -> tuple[str, re.Pattern[str] | None]:
        level_mode = str(self._level_combo.currentData() or "all")
        search_text = self._filter_edit.text().strip()
        pattern: re.Pattern[str] | None = None
        if search_text:
            try:
                pattern = re.compile(search_text, re.IGNORECASE)
            except re.error:
                pattern = re.compile(re.escape(search_text), re.IGNORECASE)
        return level_mode, pattern

    @staticmethod
    def _matches_filter(
        lvl: str,
        line_text: str,
        level_mode: str,
        pattern: re.Pattern[str] | None,
    ) -> bool:
        if level_mode == "errors" and lvl != "error":
            return False
        if level_mode == "warnings_and_errors" and lvl not in ("warning", "error"):
            return False
        if pattern is not None and not pattern.search(line_text):
            return False
        return True

    def _formats_by_level(self) -> dict[str, QTextCharFormat]:
        bg = QColor(THEME_COLORS.get("splash_bg", "#0b0f1a"))
        is_dark = bg.lightness() < 128 if bg.isValid() else True
        colors = {
            "info": THEME_COLORS.get("text", "#e6e9f0"),
            "warning": "#d4a94e" if is_dark else "#8f6200",
            "error": "#d46a6a" if is_dark else "#b43232",
        }
        formats: dict[str, QTextCharFormat] = {}
        for key, hex_col in colors.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(hex_col))
            formats[key] = fmt
        return formats

    def _append_lines_incremental(self, entries: list[tuple[str, str]]) -> None:
        level_mode, pattern = self._active_filters()
        matched = [
            item
            for item in entries
            if self._matches_filter(item[0], item[1], level_mode, pattern)
        ]
        if not matched:
            return
        formats = self._formats_by_level()
        self._programmatic_scroll = True
        try:
            cursor = self._output.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            has_existing = not self._output.document().isEmpty()
            for lvl, text in matched:
                if has_existing:
                    cursor.insertBlock()
                cursor.setCharFormat(formats.get(lvl, formats["info"]))
                cursor.insertText(text)
                has_existing = True
        finally:
            self._programmatic_scroll = False
        if self._autoscroll_btn.isChecked():
            self._scroll_to_bottom()

    def _rebuild_document(self) -> None:
        level_mode, pattern = self._active_filters()
        formats = self._formats_by_level()
        matched = [
            item
            for item in self._lines
            if self._matches_filter(item[0], item[1], level_mode, pattern)
        ]
        self._programmatic_scroll = True
        self._output.setUpdatesEnabled(False)
        try:
            self._output.clear()
            if matched:
                cursor = self._output.textCursor()
                cursor.movePosition(QTextCursor.MoveOperation.Start)
                first = True
                for lvl, text in matched:
                    if not first:
                        cursor.insertBlock()
                    cursor.setCharFormat(formats.get(lvl, formats["info"]))
                    cursor.insertText(text)
                    first = False
        finally:
            self._output.setUpdatesEnabled(True)
            self._programmatic_scroll = False
        if self._autoscroll_btn.isChecked():
            self._scroll_to_bottom()
        self._refresh_meta()

    def _refresh_meta(self) -> None:
        total = len(self._lines)
        shown = (
            0
            if (total == 0 or self._output.document().isEmpty())
            else self._output.blockCount()
        )
        parts = [f"{shown}/{total}" if shown != total else str(total)]
        if self._warning_count:
            parts.append(f"{self._warning_count} W")
        if self._error_count:
            parts.append(f"{self._error_count} E")
        self._meta_lbl.setText(" · ".join(parts))
