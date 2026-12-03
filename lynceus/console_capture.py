# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Qt-free Python terminal stream capture and structured diagnostics reader.

Tees ``sys.stdout`` and ``sys.stderr`` (plus existing logging StreamHandlers and
spawned worker pool streams) into a rotating live log file while preserving the
original console streams unchanged. Exposes structured reading and error/warning
summaries for the UI TerminalPanel, the AI Assistant, and the MCP server.
"""

from __future__ import annotations

import atexit
from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

import psutil

from lynceus import __version__
from lynceus.plugins.store import local_data_root

CONSOLE_LOG_ENV = "LYNCEUS_CONSOLE_LOG"

_MAX_CONSOLE_LOG_BYTES = 16 * 1024 * 1024
_TRIM_KEEP_BYTES = 8 * 1024 * 1024

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_STRUCTURED_LOG_RE = re.compile(r"^(?:\d{2}:\d{2}:\d{2}\s+\[|\[Qt\s+(?:Debug|Info|Warning|Critical|Fatal)\])")
_ERROR_LINE_RE = re.compile(
    r"(?:\[(?:ERROR|CRITICAL)\]"
    r"|\[Qt\s+(?:Critical|Fatal)\]"
    r"|\b(?:ERROR|CRITICAL|FATAL)\b:"
    r"|Pipeline failed:"
    r"|\bTask\s+\S+\s+failed:"
    r"|^Traceback \(most recent call last\):"
    r"|^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Failure|Fault)\s*(?::|$))"
)
_WARN_LINE_RE = re.compile(
    r"(?:\[WARNING\]"
    r"|\[Qt\s+Warning\]"
    r"|\bWARNING\b:"
    r"|Grid budget exceeded"
    r"|\b(?:UserWarning|RuntimeWarning|DeprecationWarning|FutureWarning|ResourceWarning)\b"
    r"|\bWarning:\s)"
)
_TB_CONTINUE_RE = re.compile(
    r"^(?:\s|\^+[~^]*$|Traceback \(most recent call last\):|"
    r"During handling of the above exception|"
    r"The above exception was the direct cause)"
)
_EXC_CLOSE_RE = re.compile(
    r"^[A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit|Interrupt|Failure|Fault)\b"
)

_CAPTURE_LOCK = threading.RLock()
_ACTIVE_CAPTURE: ConsoleCapture | None = None
_WORKER_INSTALLED = False


def default_console_log_path() -> Path:
    """Return the active live console capture file path."""
    override = os.environ.get(CONSOLE_LOG_ENV, "").strip()
    if override:
        return Path(override)
    return local_data_root() / "logs" / "console_live.log"


def console_meta_path(log_path: Path) -> Path:
    """Return the JSON metadata sidecar path for ``log_path``."""
    return log_path.with_suffix(".meta.json")


def previous_console_log_path(log_path: Path) -> Path:
    """Return the previous-session rotated console log path."""
    return log_path.with_name(f"{log_path.stem}.prev{log_path.suffix}")


def app_log_path() -> Path:
    """Return the structured logger file path from ``lynceus.logging_config``."""
    return local_data_root() / "logs" / "lynceus.log"


def sanitize_terminal_chunk(text: str) -> str:
    """Strip ANSI CSI codes and normalize CR/CRLF overwrites cleanly."""
    if not text:
        return ""
    cleaned = _ANSI_RE.sub("", text).replace("\r\n", "\n")
    if "\r" not in cleaned:
        return cleaned
    # Split strictly on '\n' (str.splitlines treats '\r' itself as a break).
    raw_lines = cleaned.split("\n")
    collapsed: list[str] = []
    for seg in raw_lines:
        if "\r" not in seg:
            collapsed.append(seg)
            continue
        cr_parts = seg.split("\r")
        kept = cr_parts[-1]
        if not kept and len(cr_parts) >= 2:
            kept = cr_parts[-2]
        collapsed.append(kept)
    return "\n".join(collapsed)


def classify_line(line: str, *, in_traceback: bool = False) -> tuple[str, bool]:
    """Classify one terminal line as ``info``, ``warning``, or ``error``.

    Returns ``(level, next_in_traceback)`` so multi-line Python tracebacks keep
    every indented frame and the closing exception line grouped as ``error``.
    """
    stripped = line.rstrip("\r\n")
    if stripped.startswith("Traceback (most recent call last):"):
        return "error", True
    if in_traceback:
        if stripped == "":
            return "error", True
        if _TB_CONTINUE_RE.match(stripped):
            return "error", True
        if _STRUCTURED_LOG_RE.match(stripped):
            in_traceback = False
        elif _EXC_CLOSE_RE.match(stripped):
            return "error", False
        else:
            return "error", False

    if _ERROR_LINE_RE.search(stripped):
        return "error", False
    if _WARN_LINE_RE.search(stripped):
        return "warning", False
    return "info", False


def _init_win_append():
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    k32.WriteFile.restype = wintypes.BOOL
    k32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    invalid = ctypes.c_void_p(-1).value
    # FILE_APPEND_DATA only (atomic NTFS append), shared across readers/writers.
    file_append_data = 0x0004
    share_all = 0x0001 | 0x0002 | 0x0004
    open_always = 4
    attr_normal = 0x80

    def _win_write(path: Path, data: bytes) -> None:
        handle = k32.CreateFileW(
            str(path),
            file_append_data,
            share_all,
            None,
            open_always,
            attr_normal,
            None,
        )
        if not handle or handle == invalid:
            raise OSError(ctypes.get_last_error(), "CreateFileW failed", str(path))
        try:
            written = wintypes.DWORD(0)
            if not k32.WriteFile(
                handle, data, len(data), ctypes.byref(written), None
            ):
                raise OSError(ctypes.get_last_error(), "WriteFile failed", str(path))
        finally:
            k32.CloseHandle(handle)

    return _win_write


_WIN_APPEND_FN = _init_win_append()


def _append_bytes(path: Path, data: bytes) -> None:
    """Atomically append UTF-8 bytes to ``path`` (safe across OS processes)."""
    if not data:
        return
    if _WIN_APPEND_FN is not None:
        _WIN_APPEND_FN(path, data)
        return
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
    fd = os.open(str(path), flags, 0o666)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _iter_rebindable_loggers() -> list[logging.Logger]:
    loggers: list[logging.Logger] = [
        logging.getLogger(),
        logging.getLogger("lynceus"),
    ]
    seen_ids = {id(lg) for lg in loggers}
    for obj in list(logging.root.manager.loggerDict.values()):
        if isinstance(obj, logging.Logger) and id(obj) not in seen_ids:
            seen_ids.add(id(obj))
            loggers.append(obj)
    return loggers


def _rebind_stream_handlers(old_out, old_err, new_out, new_err) -> None:
    """Point existing console StreamHandlers to the new tee (or original) streams."""
    for lg in _iter_rebindable_loggers():
        for handler in list(getattr(lg, "handlers", ())):
            if isinstance(handler, logging.FileHandler):
                continue
            if not isinstance(handler, logging.StreamHandler):
                continue
            stream = getattr(handler, "stream", None)
            if old_out is not None and stream is old_out:
                handler.setStream(new_out)
            elif old_err is not None and stream is old_err:
                handler.setStream(new_err)


class _TeeStream:
    """Thread-safe tee forwarding writes to the original stream and ConsoleCapture."""

    def __init__(self, orig_stream, capture: ConsoleCapture, name: str) -> None:
        self._orig = orig_stream
        self._capture = capture
        self._name = name
        self._local = threading.local()

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        if not s:
            return 0
        if getattr(self._local, "writing", False):
            return len(s)
        self._local.writing = True
        try:
            if self._orig is not None:
                try:
                    self._orig.write(s)
                except (OSError, ValueError):
                    pass
            clean = sanitize_terminal_chunk(s)
            if clean:
                self._capture.record(clean, stream=self._name)
        finally:
            self._local.writing = False
        return len(s)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except (OSError, ValueError):
                pass

    def isatty(self) -> bool:
        if self._orig is not None:
            try:
                return bool(self._orig.isatty())
            except (OSError, ValueError):
                return False
        return False

    def fileno(self) -> int:
        if self._orig is not None and hasattr(self._orig, "fileno"):
            return int(self._orig.fileno())
        raise OSError("Underlying stream is unavailable")

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._orig, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._orig, "errors", None) or "replace"

    def __getattr__(self, item: str) -> Any:
        if self._orig is not None:
            return getattr(self._orig, item)
        raise AttributeError(item)


class _WorkerTeeStream:
    """Process-worker tee forwarding verbatim locally and flushing whole lines to log."""

    def __init__(self, orig_stream, log_path: Path) -> None:
        self._orig = orig_stream
        self._log_path = log_path
        self._lock = threading.Lock()
        self._buf = ""
        self._local = threading.local()

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        if not s:
            return 0
        if getattr(self._local, "writing", False):
            return len(s)
        self._local.writing = True
        try:
            if self._orig is not None:
                try:
                    self._orig.write(s)
                except (OSError, ValueError):
                    pass
            clean = sanitize_terminal_chunk(s)
            if clean:
                to_write = ""
                with self._lock:
                    self._buf += clean
                    nl_idx = self._buf.rfind("\n")
                    if nl_idx >= 0:
                        to_write = self._buf[: nl_idx + 1]
                        self._buf = self._buf[nl_idx + 1 :]
                if to_write:
                    try:
                        _append_bytes(self._log_path, to_write.encode("utf-8", errors="replace"))
                    except OSError:
                        pass
        finally:
            self._local.writing = False
        return len(s)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except (OSError, ValueError):
                pass
        with self._lock:
            rem = self._buf
            self._buf = ""
        if rem:
            try:
                _append_bytes(self._log_path, rem.encode("utf-8", errors="replace"))
            except OSError:
                pass

    def isatty(self) -> bool:
        if self._orig is not None:
            try:
                return bool(self._orig.isatty())
            except (OSError, ValueError):
                return False
        return False

    def fileno(self) -> int:
        if self._orig is not None and hasattr(self._orig, "fileno"):
            return int(self._orig.fileno())
        raise OSError("Underlying stream is unavailable")

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._orig, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._orig, "errors", None) or "replace"

    def __getattr__(self, item: str) -> Any:
        if self._orig is not None:
            return getattr(self._orig, item)
        raise AttributeError(item)


class ConsoleCapture:
    """Coordinates stdout/stderr teeing to ``console_live.log`` and error tracking."""

    def __init__(self, log_path: Path, *, rotate: bool = True) -> None:
        self.log_path = log_path
        self._lock = threading.Lock()
        self._in_traceback = False
        self._pending_line = ""
        self.error_count = 0
        self.warning_count = 0
        self.started_at = datetime.now(UTC).isoformat(timespec="seconds")

        self.orig_stdout = sys.stdout
        self.orig_stderr = sys.stderr
        self._stdout_tee: _TeeStream | None = None
        self._stderr_tee: _TeeStream | None = None
        self._installed = False

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if rotate and self.log_path.is_file():
            try:
                if self.log_path.stat().st_size > 0:
                    self.log_path.replace(previous_console_log_path(self.log_path))
            except OSError:
                pass
        self.log_path.write_bytes(b"")
        self._write_metadata()

    def _write_metadata(self) -> None:
        meta = {
            "pid": os.getpid(),
            "started_at": self.started_at,
            "log_path": str(self.log_path),
            "app_version": __version__,
            "python": sys.version.split()[0],
        }
        try:
            console_meta_path(self.log_path).write_text(
                json.dumps(meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    def install(self) -> None:
        if self._installed:
            return
        self._stdout_tee = _TeeStream(self.orig_stdout, self, "stdout")
        self._stderr_tee = _TeeStream(self.orig_stderr, self, "stderr")
        sys.stdout = self._stdout_tee
        sys.stderr = self._stderr_tee
        _rebind_stream_handlers(
            self.orig_stdout,
            self.orig_stderr,
            self._stdout_tee,
            self._stderr_tee,
        )
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        _rebind_stream_handlers(
            self._stdout_tee,
            self._stderr_tee,
            self.orig_stdout,
            self.orig_stderr,
        )
        if sys.stdout is self._stdout_tee:
            sys.stdout = self.orig_stdout
        if sys.stderr is self._stderr_tee:
            sys.stderr = self.orig_stderr
        self._installed = False

    def record(self, text: str, stream: str = "stdout") -> None:
        """Append clean output text to the live log and update line severity counts."""
        _ = stream
        data = text.encode("utf-8", errors="replace")
        with self._lock:
            try:
                _append_bytes(self.log_path, data)
                if self.log_path.stat().st_size > _MAX_CONSOLE_LOG_BYTES:
                    self._trim_locked()
            except OSError:
                pass
            combined = self._pending_line + text
            parts = combined.split("\n")
            self._pending_line = parts.pop()
            for complete_line in parts:
                lvl, self._in_traceback = classify_line(
                    complete_line, in_traceback=self._in_traceback
                )
                if lvl == "error":
                    self.error_count += 1
                elif lvl == "warning":
                    self.warning_count += 1

    def _trim_locked(self) -> None:
        try:
            raw = self.log_path.read_bytes()
        except OSError:
            return
        if len(raw) <= _MAX_CONSOLE_LOG_BYTES:
            return
        tail = raw[-_TRIM_KEEP_BYTES:]
        nl = tail.find(b"\n")
        if nl >= 0:
            tail = tail[nl + 1 :]
        try:
            self.log_path.write_bytes(tail)
        except OSError:
            pass


def install_console_capture(
    log_path: str | Path | None = None,
    *,
    rotate: bool = True,
) -> ConsoleCapture:
    """Install the process-wide console tee idempotently and return it."""
    global _ACTIVE_CAPTURE
    target = Path(log_path) if log_path is not None else default_console_log_path()
    with _CAPTURE_LOCK:
        if _ACTIVE_CAPTURE is not None and _ACTIVE_CAPTURE.log_path == target:
            _ACTIVE_CAPTURE.install()
            return _ACTIVE_CAPTURE
        if _ACTIVE_CAPTURE is not None:
            _ACTIVE_CAPTURE.uninstall()
            _ACTIVE_CAPTURE = None
        cap = ConsoleCapture(target, rotate=rotate)
        cap.install()
        _ACTIVE_CAPTURE = cap
        return cap


def uninstall_console_capture() -> None:
    """Restore original console streams and tear down the active capture."""
    global _ACTIVE_CAPTURE
    with _CAPTURE_LOCK:
        if _ACTIVE_CAPTURE is not None:
            _ACTIVE_CAPTURE.uninstall()
            _ACTIVE_CAPTURE = None


def get_console_capture() -> ConsoleCapture | None:
    """Return the active ConsoleCapture instance, if installed."""
    with _CAPTURE_LOCK:
        return _ACTIVE_CAPTURE


def active_log_path() -> Path | None:
    """Return the live log path if capture is installed, else ``None``."""
    cap = get_console_capture()
    return cap.log_path if cap is not None else None


def install_worker_capture(log_path: str | Path) -> None:
    """Forward spawned pool worker stdout/stderr/logging to ``log_path``."""
    global _WORKER_INSTALLED
    if _WORKER_INSTALLED:
        return
    target = Path(log_path)
    orig_out = sys.stdout
    orig_err = sys.stderr
    tee_out = _WorkerTeeStream(orig_out, target)
    tee_err = _WorkerTeeStream(orig_err, target)
    sys.stdout = tee_out
    sys.stderr = tee_err
    _rebind_stream_handlers(orig_out, orig_err, tee_out, tee_err)
    atexit.register(tee_out.flush)
    atexit.register(tee_err.flush)
    _WORKER_INSTALLED = True


def _resolve_target_log(
    source: str,
    log_path: str | Path | None,
) -> Path:
    if log_path is not None:
        return Path(log_path)
    base_live = active_log_path() or default_console_log_path()
    if source == "terminal":
        return base_live
    if source == "previous":
        return previous_console_log_path(base_live)
    if source == "app_log":
        return app_log_path()
    raise ValueError(
        f"Unknown terminal source {source!r}; expected 'terminal', 'previous', or 'app_log'."
    )


def _read_meta(meta_file: Path) -> tuple[int | None, bool, str | None]:
    if not meta_file.is_file():
        return None, False, None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, False, None
    if not isinstance(meta, dict):
        return None, False, None
    raw_pid = meta.get("pid")
    started_at = meta.get("started_at")
    app_pid: int | None = None
    app_running = False
    if raw_pid is not None:
        try:
            app_pid = int(raw_pid)
            app_running = bool(psutil.pid_exists(app_pid))
        except (TypeError, ValueError, OSError, psutil.Error):
            app_running = False
    return app_pid, app_running, str(started_at) if started_at else None


def read_terminal_output(
    *,
    source: str = "terminal",
    tail_lines: int = 200,
    since_line: int | None = None,
    search: str = "",
    level: str = "all",
    max_chars: int = 32_000,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read captured terminal output with filtering, slicing, and error diagnostics."""
    if level not in ("all", "warnings_and_errors", "errors"):
        raise ValueError(
            f"Unknown level {level!r}; expected 'all', 'warnings_and_errors', or 'errors'."
        )
    clamped_tail = max(1, min(2000, int(tail_lines)))
    clamped_chars = max(500, min(200_000, int(max_chars)))
    target = _resolve_target_log(source, log_path)

    meta_target = (
        console_meta_path(target)
        if source in ("terminal", "previous")
        else console_meta_path(active_log_path() or default_console_log_path())
    )
    app_pid, app_running, started_at = _read_meta(meta_target)

    empty_summary = {
        "error_count": 0,
        "warning_count": 0,
        "traceback_count": 0,
        "last_errors": [],
        "last_warnings": [],
    }
    if not target.is_file():
        return {
            "source": source,
            "log_path": str(target),
            "exists": False,
            "app_pid": app_pid,
            "app_running": app_running,
            "started_at": started_at,
            "updated_at": None,
            "total_lines": 0,
            "returned_lines": 0,
            "from_line": 0,
            "to_line": 0,
            "truncated": False,
            "summary": empty_summary,
            "text": "",
        }

    try:
        mtime = target.stat().st_mtime
        updated_at = datetime.fromtimestamp(mtime, UTC).isoformat(timespec="seconds")
    except OSError:
        updated_at = None

    raw_text = target.read_text(encoding="utf-8", errors="replace")
    all_lines = raw_text.splitlines()
    total_lines = len(all_lines)

    classified: list[tuple[int, str, str]] = []
    error_count = 0
    warning_count = 0
    traceback_count = 0
    last_errors: list[dict[str, Any]] = []
    last_warnings: list[dict[str, Any]] = []
    in_tb = False

    for idx, line_text in enumerate(all_lines, 1):
        if line_text.startswith("Traceback (most recent call last):"):
            traceback_count += 1
        lvl, in_tb = classify_line(line_text, in_traceback=in_tb)
        classified.append((idx, line_text, lvl))
        if lvl == "error":
            error_count += 1
            last_errors.append({"line": idx, "text": line_text})
        elif lvl == "warning":
            warning_count += 1
            last_warnings.append({"line": idx, "text": line_text})

    filtered: list[tuple[int, str, str]] = []
    min_line = max(1, int(since_line)) if since_line is not None else 1
    pattern: re.Pattern[str] | None = None
    if search:
        try:
            pattern = re.compile(search, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(search), re.IGNORECASE)

    for item in classified:
        line_no, line_text, lvl = item
        if line_no < min_line:
            continue
        if level == "errors" and lvl != "error":
            continue
        if level == "warnings_and_errors" and lvl not in ("warning", "error"):
            continue
        if pattern is not None and not pattern.search(line_text):
            continue
        filtered.append(item)

    if since_line is not None:
        selected = filtered[-clamped_tail:] if len(filtered) > clamped_tail else filtered
    else:
        selected = filtered[-clamped_tail:]

    trimmed_by_chars = False
    kept_rev: list[tuple[int, str]] = []
    char_total = 0
    for line_no, line_text, _lvl in reversed(selected):
        line_len = len(line_text) + (1 if kept_rev else 0)
        if char_total + line_len <= clamped_chars:
            kept_rev.append((line_no, line_text))
            char_total += line_len
        elif not kept_rev:
            kept_rev.append((line_no, line_text[-clamped_chars:]))
            trimmed_by_chars = True
            break
        else:
            trimmed_by_chars = True
            break
    final_items = list(reversed(kept_rev))
    out_text = "\n".join(text for _n, text in final_items)

    return {
        "source": source,
        "log_path": str(target),
        "exists": True,
        "app_pid": app_pid,
        "app_running": app_running,
        "started_at": started_at,
        "updated_at": updated_at,
        "total_lines": total_lines,
        "returned_lines": len(final_items),
        "from_line": final_items[0][0] if final_items else 0,
        "to_line": final_items[-1][0] if final_items else 0,
        "truncated": trimmed_by_chars,
        "summary": {
            "error_count": error_count,
            "warning_count": warning_count,
            "traceback_count": traceback_count,
            "last_errors": last_errors[-5:],
            "last_warnings": last_warnings[-5:],
        },
        "text": out_text,
    }
