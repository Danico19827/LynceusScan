# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Cross-process live download progress reporting (Qt-free).

Workers running inside ``multiprocessing.Pool`` write throttled atomic JSON
snapshots to ``<session_dir>/.download_progress/``. The controller heartbeat
polls active snapshots and forwards formatted ``done / total`` metrics to the
UI chip, status log, and CLI.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_THROTTLE_S = 0.35
_IO_LOCK = threading.Lock()
_LAST_WRITE_TS: dict[tuple[int, str], float] = {}
_LAST_LOG_PCT: dict[tuple[int, str], int] = {}


def _progress_dir(ctx: dict | None) -> Path | None:
    if not isinstance(ctx, dict):
        return None
    sdir = ctx.get("session_dir") or ctx.get("_progress_dir")
    if not sdir:
        return None
    return Path(str(sdir)) / ".download_progress"


def _safe_name(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label or "download")).strip("_")
    return cleaned[:48] or "download"


def _fmt_bytes(n: int) -> str:
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.1f} MB"
    return f"{max(0, n) / 1024:.0f} KB"


def format_download_summary(entry: dict) -> str:
    """Format a download progress dict into ``label: done/total (pct%) · size``."""
    label = str(entry.get("label") or "Download")
    done = float(entry.get("done") or 0.0)
    total = float(entry.get("total") or 0.0)
    unit = str(entry.get("unit") or "items")
    b_done = int(entry.get("bytes_done") or 0)
    b_total = int(entry.get("bytes_total") or 0)

    parts: list[str] = []
    if total > 0:
        pct = min(100, max(0, int(round(100.0 * done / total))))
        d_str = f"{int(done):,}" if done.is_integer() else f"{done:,.1f}"
        t_str = f"{int(total):,}" if total.is_integer() else f"{total:,.1f}"
        parts.append(f"{d_str}/{t_str} {unit} ({pct}%)")
    if b_done > 0 and b_total > 0:
        parts.append(f"{_fmt_bytes(b_done)} / {_fmt_bytes(b_total)}")
    elif b_done > 0:
        parts.append(_fmt_bytes(b_done))
    elif b_total > 0:
        parts.append(f"0.0 MB / {_fmt_bytes(b_total)}")

    detail = " · ".join(parts) if parts else "..."
    return f"{label}: {detail}"


def report_download_progress(
    ctx: dict | None,
    label: str,
    done: float,
    total: float,
    *,
    unit: str = "items",
    bytes_done: int = 0,
    bytes_total: int = 0,
    force: bool = False,
) -> None:
    """Write a throttled atomic download progress snapshot for ``ctx``."""
    pdir = _progress_dir(ctx)
    if pdir is None:
        return
    pid = os.getpid()
    key = (pid, label)
    now = time.monotonic()
    is_complete = total > 0 and done >= total
    with _IO_LOCK:
        if not force and not is_complete:
            last_t = _LAST_WRITE_TS.get(key, 0.0)
            if now - last_t < _THROTTLE_S:
                return
        _LAST_WRITE_TS[key] = now

        payload = {
            "pid": pid,
            "label": str(label),
            "done": float(done),
            "total": float(total),
            "unit": str(unit),
            "bytes_done": int(max(0, bytes_done)),
            "bytes_total": int(max(0, bytes_total)),
            "ts": time.time(),
        }
        try:
            pdir.mkdir(parents=True, exist_ok=True)
            target = pdir / f"{pid}_{_safe_name(label)}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(target)
        except OSError:
            return

        if total > 0:
            pct = min(100, max(0, int(100.0 * done / total)))
            bucket = (pct // 25) * 25
            if bucket > _LAST_LOG_PCT.get(key, -1) and (bucket > 0 or force):
                _LAST_LOG_PCT[key] = bucket
                logger.info("[Download] %s", format_download_summary(payload))


def clear_download_progress(ctx: dict | None, label: str = "") -> None:
    """Remove active download progress snapshot(s) for the current worker PID."""
    pdir = _progress_dir(ctx)
    if pdir is None or not pdir.is_dir():
        return
    pid = os.getpid()
    with _IO_LOCK:
        if label:
            _LAST_WRITE_TS.pop((pid, label), None)
            _LAST_LOG_PCT.pop((pid, label), None)
            target = pdir / f"{pid}_{_safe_name(label)}.json"
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            return
        prefix = f"{pid}_"
        for p in pdir.glob(f"{prefix}*.json"):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        for k in [k for k in _LAST_WRITE_TS if k[0] == pid]:
            _LAST_WRITE_TS.pop(k, None)
            _LAST_LOG_PCT.pop(k, None)


def read_active_downloads(
    session_dir: Path | str | None, *, max_age_s: float = 45.0
) -> list[dict]:
    """Return active download progress dicts under ``session_dir``."""
    if not session_dir:
        return []
    pdir = Path(str(session_dir)) / ".download_progress"
    if not pdir.is_dir():
        return []
    now = time.time()
    out: list[dict] = []
    for p in sorted(pdir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        ts = float(data.get("ts") or 0.0)
        if now - ts > max_age_s:
            continue
        out.append(data)
    return out
