# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Centralized CPU and RAM hardware budget governor (Qt-free).

Provides the single source of truth for worker-count defaults, percentage
scaling from Preferences, physical/available RAM probing, and adaptive
per-run/per-tile memory headroom ceilings.
"""

from __future__ import annotations

import os

import psutil

MEMORY_BUDGET_FLOOR_BYTES = 1_073_741_824  # absolute floor (1 GiB)
MEMORY_RAM_RATIO = 0.25  # buffered-tile budget share of system RAM
_OS_RAM_CUSHION_BYTES = int(1.5 * 1024**3)
_ADAPTIVE_BUDGET_FLOOR_BYTES = 256 * 1024 * 1024


def cpu_core_count(total: int | None = None) -> int:
    """Return physical/logical core count with a safe floor of 1."""
    try:
        cores = int(total if total is not None else (os.cpu_count() or 4))
    except (TypeError, ValueError):
        cores = 4
    return max(1, cores)


def default_workers(total: int | None = None) -> int:
    """Engine worker default: all cores minus one reserved for OS/GUI."""
    return max(1, cpu_core_count(total) - 1)


def workers_for_percent(percent: int | float, total: int | None = None) -> int:
    """Pool size for a CPU percentage clamped to ``[1, default_workers]``."""
    cores = cpu_core_count(total)
    try:
        pct = float(percent)
    except (TypeError, ValueError):
        pct = 100.0
    return max(1, min(default_workers(cores), int(round(cores * pct / 100.0))))


def system_memory_bytes() -> int:
    """Total physical system RAM in bytes, or 0 if unavailable."""
    try:
        return int(psutil.virtual_memory().total)
    except (psutil.Error, OSError, AttributeError, ValueError):
        return 0


def available_memory_bytes() -> int | None:
    """Currently available system RAM in bytes, or None if unavailable."""
    try:
        return int(psutil.virtual_memory().available)
    except (psutil.Error, OSError, AttributeError, ValueError):
        return None


def default_memory_budget_bytes(total_ram: int | None = None) -> int:
    """RAM-adaptive buffered-tile budget (bytes) with an absolute floor."""
    ram = total_ram if total_ram is not None else system_memory_bytes()
    return max(MEMORY_BUDGET_FLOOR_BYTES, int(ram * MEMORY_RAM_RATIO))


def memory_budget_for_percent(
    percent: int | float, total_ram: int | None = None
) -> int:
    """Tile budget (bytes) for a RAM percentage clamped to ``[1, 100]``."""
    try:
        pct = float(percent)
    except (TypeError, ValueError):
        pct = MEMORY_RAM_RATIO * 100.0
    pct = min(100.0, max(1.0, pct))
    ram = total_ram if total_ram is not None else system_memory_bytes()
    return max(MEMORY_BUDGET_FLOOR_BYTES, int(ram * pct / 100.0))


def effective_memory_budget(
    ceiling_bytes: int | None, available_bytes: int | None = None
) -> int | None:
    """Return dynamic RAM budget bounded by ``ceiling_bytes`` and live free RAM."""
    if ceiling_bytes is None:
        return None
    try:
        ceiling = int(ceiling_bytes)
    except (TypeError, ValueError):
        return ceiling_bytes
    if ceiling <= 0:
        return ceiling
    avail = (
        available_bytes
        if available_bytes is not None
        else available_memory_bytes()
    )
    if avail is None or avail <= 0:
        return ceiling
    headroom = max(_ADAPTIVE_BUDGET_FLOOR_BYTES, avail - _OS_RAM_CUSHION_BYTES)
    return min(ceiling, headroom)


def process_rss_mb() -> float:
    """Resident Set Size of the current process in MiB (0.0 on failure)."""
    try:
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except (psutil.Error, OSError, AttributeError):
        return 0.0
