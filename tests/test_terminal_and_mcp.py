# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for hidden-by-default Python Terminal, console capture, copy/paste shortcuts,
and AI/MCP live terminal inspection."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lynceus.console_capture import (
    CONSOLE_LOG_ENV,
    classify_line,
    console_meta_path,
    install_console_capture,
    previous_console_log_path,
    read_terminal_output,
    sanitize_terminal_chunk,
    uninstall_console_capture,
)


def _sample_worker_task(item: int) -> int:
    """Picklable top-level worker used to test spawned pool console capture."""
    print(f"WORKER_STDOUT_{item}", flush=True)
    logging.getLogger("lynceus.worker_test").warning("WORKER_WARN_%d", item)
    sys.stderr.flush()
    return item * 2


class ConsoleCaptureTests(unittest.TestCase):
    def tearDown(self) -> None:
        uninstall_console_capture()

    def test_sanitize_ansi_and_carriage_returns(self) -> None:
        raw = "\x1b[31mError:\x1b[0m bad\r\nstep 1\rstep 2\r\n"
        self.assertEqual(sanitize_terminal_chunk(raw), "Error: bad\nstep 2\n")

    def test_install_captures_stdout_stderr_and_logging_and_forwards(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_p = Path(tmp) / "console_live.log"
            fake_out = io.StringIO()
            fake_err = io.StringIO()

            test_logger = logging.getLogger("lynceus.capture_test")
            test_logger.setLevel(logging.INFO)
            test_logger.propagate = False
            with patch.object(sys, "stdout", fake_out), patch.object(sys, "stderr", fake_err):
                pre_handler = logging.StreamHandler(sys.stderr)
                test_logger.addHandler(pre_handler)
                try:
                    install_console_capture(log_p, rotate=True)
                    print("hello \x1b[32mgreen\x1b[0m")
                    print("stderr error msg", file=sys.stderr)
                    test_logger.warning("sample logger warning")
                finally:
                    uninstall_console_capture()
                    test_logger.removeHandler(pre_handler)

                # Restored to original streams after uninstall
                self.assertIs(sys.stdout, fake_out)
                self.assertIs(sys.stderr, fake_err)
                self.assertIs(pre_handler.stream, fake_err)

            self.assertIn("hello \x1b[32mgreen\x1b[0m", fake_out.getvalue())
            self.assertIn("stderr error msg", fake_err.getvalue())
            self.assertIn("sample logger warning", fake_err.getvalue())

            captured = log_p.read_text(encoding="utf-8")
            self.assertIn("hello green", captured)
            self.assertIn("stderr error msg", captured)
            self.assertIn("sample logger warning", captured)
            self.assertTrue(console_meta_path(log_p).is_file())

    def test_handles_none_streams_safely(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_p = Path(tmp) / "console_none.log"
            with patch.object(sys, "stdout", None), patch.object(sys, "stderr", None):
                try:
                    install_console_capture(log_p, rotate=False)
                    print("gui-without-console")
                finally:
                    uninstall_console_capture()
            self.assertIn("gui-without-console", log_p.read_text(encoding="utf-8"))

    def test_rotation_moves_previous_log_to_prev(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_p = Path(tmp) / "console_live.log"
            log_p.write_text("previous session output\n", encoding="utf-8")
            install_console_capture(log_p, rotate=True)
            print("new session output")
            uninstall_console_capture()

            prev_p = previous_console_log_path(log_p)
            self.assertTrue(prev_p.is_file())
            self.assertIn("previous session output", prev_p.read_text(encoding="utf-8"))
            self.assertIn("new session output", log_p.read_text(encoding="utf-8"))
            self.assertNotIn("previous session output", log_p.read_text(encoding="utf-8"))

    def test_worker_pool_output_captured(self) -> None:
        from lynceus.processing.executor import create_pool

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_p = Path(tmp) / "console_pool.log"
            fake_out = io.StringIO()
            fake_err = io.StringIO()
            with patch.object(sys, "stdout", fake_out), patch.object(sys, "stderr", fake_err):
                install_console_capture(log_p, rotate=True)
                try:
                    pool = create_pool(max_workers=2)
                    try:
                        results = pool.map(_sample_worker_task, [1, 2])
                        pool.close()
                    finally:
                        pool.join()
                finally:
                    uninstall_console_capture()

            self.assertEqual(results, [2, 4])
            diag = read_terminal_output(log_path=log_p)
            self.assertIn("WORKER_STDOUT_1", diag["text"])
            self.assertIn("WORKER_STDOUT_2", diag["text"])
            self.assertIn("WORKER_WARN_1", diag["text"])
            self.assertIn("WORKER_WARN_2", diag["text"])


class ReadTerminalDiagnosticsTests(unittest.TestCase):
    def test_classify_line_preserves_multiline_tracebacks(self) -> None:
        lines = [
            "12:00:00 [INFO] lynceus: Starting step",
            "Traceback (most recent call last):",
            '  File "app.py", line 10, in <module>',
            "    run()",
            "ValueError: invalid extent",
            "12:00:01 [WARNING] lynceus: Low free RAM",
            "12:00:02 [INFO] lynceus: Done",
        ]
        in_tb = False
        levels = []
        for line in lines:
            lvl, in_tb = classify_line(line, in_traceback=in_tb)
            levels.append(lvl)
        self.assertEqual(
            levels,
            ["info", "error", "error", "error", "error", "warning", "info"],
        )

    def test_filtering_pagination_truncation_and_missing(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_p = Path(tmp) / "console_live.log"
            missing = read_terminal_output(log_path=log_p)
            self.assertFalse(missing["exists"])
            self.assertEqual(missing["total_lines"], 0)
            self.assertEqual(missing["text"], "")

            sample = "\n".join(
                [
                    "01:00:00 [INFO] lynceus: boot",
                    "01:00:01 [WARNING] lynceus: Grid budget exceeded (tile x)",
                    "Traceback (most recent call last):",
                    '  File "node.py", line 42, in run',
                    "    raise RuntimeError('tile boom')",
                    "RuntimeError: tile boom",
                    "01:00:02 [ERROR] lynceus.processing.executor: [Executor] Task t1 failed: boom",
                    "[Qt Warning] QFont::setPixelSize: pixel size <= 0",
                    "01:00:03 [INFO] lynceus: finished",
                ]
            ) + "\n"
            log_p.write_text(sample, encoding="utf-8")

            err_only = read_terminal_output(log_path=log_p, level="errors")
            self.assertEqual(err_only["summary"]["traceback_count"], 1)
            self.assertEqual(err_only["summary"]["warning_count"], 2)
            self.assertGreaterEqual(err_only["summary"]["error_count"], 5)
            self.assertIn("Traceback (most recent call last):", err_only["text"])
            self.assertIn("Task t1 failed", err_only["text"])
            self.assertNotIn("[INFO]", err_only["text"])
            self.assertNotIn("[WARNING]", err_only["text"])

            we = read_terminal_output(log_path=log_p, level="warnings_and_errors")
            self.assertIn("[WARNING]", we["text"])
            self.assertIn("[Qt Warning]", we["text"])

            # Invalid regex safely falls back to literal match
            lit = read_terminal_output(log_path=log_p, search="[ERROR")
            self.assertEqual(lit["returned_lines"], 1)

            inc = read_terminal_output(log_path=log_p, since_line=7)
            self.assertGreaterEqual(inc["from_line"], 7)

            trunc = read_terminal_output(log_path=log_p, max_chars=500)
            # Only small strings below 500 chars fit; test explicit >500 chars payload
            self.assertFalse(trunc["truncated"])

            log_p.write_text(("x" * 200 + "\n") * 20, encoding="utf-8")
            clipped = read_terminal_output(log_path=log_p, max_chars=500)
            self.assertTrue(clipped["truncated"])
            self.assertLessEqual(len(clipped["text"]), 500)


class McpTerminalTests(unittest.TestCase):
    def test_mcp_tool_and_resource_read_terminal(self) -> None:
        from lynceus.mcp_server import handle_request

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log_p = Path(tmp) / "console_live.log"
            log_p.write_text(
                "02:00:00 [INFO] lynceus: started\n"
                "02:00:01 [ERROR] lynceus: failed reading tile\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {CONSOLE_LOG_ENV: str(log_p)}):
                tools_resp = handle_request(
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
                )
                tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
                self.assertIn("read_terminal_output", tool_names)

                call_resp = handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "read_terminal_output",
                            "arguments": {"level": "errors"},
                        },
                    }
                )
                self.assertFalse(call_resp["result"]["isError"])
                payload = json.loads(call_resp["result"]["content"][0]["text"])
                self.assertEqual(payload["summary"]["error_count"], 1)
                self.assertIn("failed reading tile", payload["text"])

                res_list = handle_request(
                    {"jsonrpc": "2.0", "id": 3, "method": "resources/list"}
                )
                uris = {r["uri"] for r in res_list["result"]["resources"]}
                self.assertIn("lynceus://terminal", uris)

                res_read = handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "resources/read",
                        "params": {"uri": "lynceus://terminal"},
                    }
                )
                content = res_read["result"]["contents"][0]
                self.assertEqual(content["mimeType"], "text/plain")
                self.assertIn("started", content["text"])
                self.assertIn("failed reading tile", content["text"])


class TerminalUiAndShortcutsTests(unittest.TestCase):
    def test_mainwindow_terminal_toggle_filters_badge_and_copy_paste(self) -> None:
        from PySide6.QtCore import QSettings, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication

        from lynceus.plugins.locale import locale_manager
        from lynceus.plugins.registry import manager
        from lynceus.ui.main_window import MainWindow
        from lynceus.ui.translate import language_changed

        app = QApplication.instance() or QApplication([])
        old_fmt = QSettings.defaultFormat()
        old_lang = locale_manager.language
        old_provider = manager.disabled_provider
        old_nodes = dict(manager._nodes)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            qsettings_dir = Path(tmp) / "qsettings"
            qsettings_dir.mkdir(parents=True, exist_ok=True)
            QSettings.setDefaultFormat(QSettings.Format.IniFormat)
            QSettings.setPath(
                QSettings.Format.IniFormat,
                QSettings.Scope.UserScope,
                str(qsettings_dir),
            )
            log_p = Path(tmp) / "console_live.log"
            log_p.write_text(
                "10:00:00 [INFO] lynceus: ready\n"
                "10:00:01 [WARNING] lynceus: sample warning\n"
                "10:00:02 [ERROR] lynceus: sample failure\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {CONSOLE_LOG_ENV: str(log_p)}):
                win = MainWindow()
                try:
                    # Terminal starts hidden by default
                    self.assertFalse(win.terminalPanel.isVisible())
                    self.assertFalse(win.btn_terminal.isChecked())
                    self.assertFalse(win.actionTerminal.isChecked())

                    # Unread error arrives while hidden -> updates badge without showing
                    win.terminalPanel.refresh_now()
                    self.assertEqual(win.btn_terminal.property("hasErrors"), "true")
                    self.assertIn("(1)", win.btn_terminal.text())

                    # Toggle visible with the button -> resets badge and renders log
                    win.show()
                    app.processEvents()
                    win.btn_terminal.click()
                    app.processEvents()
                    self.assertTrue(win.terminalPanel.isVisible())
                    self.assertTrue(win.actionTerminal.isChecked())
                    self.assertEqual(win.btn_terminal.property("hasErrors"), "false")
                    self.assertIn("sample failure", win.terminalPanel._output.toPlainText())

                    # Filter to Errors only
                    err_idx = win.terminalPanel._level_combo.findData("errors")
                    self.assertGreaterEqual(err_idx, 0)
                    win.terminalPanel._level_combo.setCurrentIndex(err_idx)
                    app.processEvents()
                    text_err = win.terminalPanel._output.toPlainText()
                    self.assertIn("sample failure", text_err)
                    self.assertNotIn("sample warning", text_err)
                    self.assertIn("1/3", win.terminalPanel._meta_lbl.text())

                    # Reset to All, test Ctrl+C in terminal output (must copy text, not canvas)
                    all_idx = win.terminalPanel._level_combo.findData("all")
                    win.terminalPanel._level_combo.setCurrentIndex(all_idx)
                    app.processEvents()
                    win.terminalPanel._output.setFocus()
                    win.terminalPanel._output.selectAll()
                    cb = QApplication.clipboard()
                    cb.clear()
                    QTest.keyClick(
                        win.terminalPanel._output,
                        Qt.Key.Key_C,
                        Qt.KeyboardModifier.ControlModifier,
                    )
                    app.processEvents()
                    self.assertIn("sample failure", cb.text())

                    # Copy button copies full buffer when no selection
                    cur = win.terminalPanel._output.textCursor()
                    cur.clearSelection()
                    win.terminalPanel._output.setTextCursor(cur)
                    cb.clear()
                    win.terminalPanel._copy_btn.click()
                    self.assertIn("sample warning", cb.text())

                    # Ctrl+V pastes into terminalFilter AND AI input (not canvas)
                    cb.setText("warning")
                    win.terminalPanel._filter_edit.setFocus()
                    QTest.keyClick(
                        win.terminalPanel._filter_edit,
                        Qt.Key.Key_V,
                        Qt.KeyboardModifier.ControlModifier,
                    )
                    app.processEvents()
                    self.assertEqual(win.terminalPanel._filter_edit.text(), "warning")
                    self.assertIn(
                        "sample warning", win.terminalPanel._output.toPlainText()
                    )
                    self.assertNotIn(
                        "sample failure", win.terminalPanel._output.toPlainText()
                    )

                    # Ctrl+V in AIAssistantPanel._input pastes cleanly without canvas hijack
                    cb.setText("check errors")
                    win.rightTabs.setCurrentWidget(win._ai_panel)
                    win._ai_panel._input.setFocus()
                    QTest.keyClick(
                        win._ai_panel._input,
                        Qt.Key.Key_V,
                        Qt.KeyboardModifier.ControlModifier,
                    )
                    app.processEvents()
                    self.assertEqual(win._ai_panel._input.toPlainText(), "check errors")

                    # Clear clears visible buffer without deleting log file on disk
                    win.terminalPanel._filter_edit.clear()
                    win.terminalPanel._clear_btn.click()
                    app.processEvents()
                    self.assertEqual(win.terminalPanel._output.toPlainText(), "")
                    ai_diag = win._ai_panel._bridge.execute("read_terminal_output", {})
                    self.assertIn("sample failure", ai_diag["text"])

                    # Clicking button again hides terminal
                    win.btn_terminal.click()
                    app.processEvents()
                    self.assertFalse(win.terminalPanel.isVisible())
                finally:
                    win.terminalPanel.shutdown()
                    win.close()
                    app.processEvents()
                    QSettings.setDefaultFormat(old_fmt)
                    manager.disabled_provider = old_provider
                    manager._nodes = old_nodes
                    if locale_manager.language != old_lang:
                        locale_manager.set_language(old_lang)
                        language_changed.emit(old_lang)

    def test_qt_bridge_suppresses_point_size_noise_but_keeps_real_warnings(self) -> None:
        from PySide6.QtCore import qWarning

        from lynceus.ui.terminal_panel import install_qt_message_bridge

        install_qt_message_bridge()
        fake_err = io.StringIO()
        with patch.object(sys, "stderr", fake_err):
            qWarning("QFont::setPointSize: Point size <= 0 (-1), must be greater than 0")
            qWarning("Real Qt layout warning")
        captured = fake_err.getvalue()
        self.assertNotIn("Point size <= 0", captured)
        self.assertIn("[Qt Warning] Real Qt layout warning", captured)


if __name__ == "__main__":
    unittest.main()
