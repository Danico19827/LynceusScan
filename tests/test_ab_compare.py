# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Focused checks for the A/B condition scan (tools/perf/ab_compare.py)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "ab_compare", ROOT / "tools" / "perf" / "ab_compare.py")
ab_compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab_compare)


class ForeignProcessTests(unittest.TestCase):
    def test_own_tree_includes_current_process_and_children(self) -> None:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        pids = ab_compare._own_tree_pids()
        self.assertIn(os.getpid(), pids)
        self.assertIn(child.pid, pids)

    def test_only_outside_python_processes_are_reported(self) -> None:
        fake = [
            SimpleNamespace(info={"pid": 10, "name": "python.exe"}),
            SimpleNamespace(info={"pid": 11, "name": "Python"}),
            SimpleNamespace(info={"pid": 12, "name": "graphify.exe"}),
            SimpleNamespace(info={"pid": 13, "name": "explorer.exe"}),
        ]
        with mock.patch.object(
            ab_compare, "_own_tree_pids", return_value={10, 13}
        ), mock.patch.object(
            ab_compare.psutil, "process_iter", return_value=fake
        ):
            found = ab_compare._foreign_processes()
        self.assertEqual(found, ["11:python", "12:graphify.exe"])


if __name__ == "__main__":
    unittest.main()
