# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Centralized structured logging configuration for LynceusScan."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import sys

from lynceus.plugins.store import local_data_root

_CONFIGURED = False
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATEFMT = "%H:%M:%S"
_MAX_LOG_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the ``lynceus`` package logger idempotently.

    Attaches a console stream handler and a rotating file handler under
    ``local_data_root() / "logs" / "lynceus.log"`` (falling back cleanly to
    a null handler if the log directory is not writable).
    """
    global _CONFIGURED
    pkg_logger = logging.getLogger("lynceus")
    pkg_logger.setLevel(level)
    if _CONFIGURED:
        return pkg_logger

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    pkg_logger.addHandler(stream_handler)

    try:
        log_dir = local_data_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "lynceus.log",
            maxBytes=_MAX_LOG_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
            delay=True,
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        pkg_logger.addHandler(file_handler)
    except OSError:
        pkg_logger.addHandler(logging.NullHandler())

    pkg_logger.propagate = False
    _CONFIGURED = True
    return pkg_logger
