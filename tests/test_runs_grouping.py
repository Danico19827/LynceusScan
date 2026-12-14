# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for RunsPanel grouping/badges and partial-run cache reuse."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class RunsGroupingTests(unittest.TestCase):
    def test_group_sessions_by_project_source_and_date(self) -> None:
        from lynceus.ui.runs_model import (
            _group_sessions_by,
            _session_matches_category,
            _session_status_label,
            _session_workflow_tags,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1 = root / "20261210_101500"
            s2 = root / "20261211_120000"
            s3 = root / "20261211_153000"

            _write_json(
                s1 / "session_meta.json",
                {
                    "pipeline_status": "completed",
                    "project_name": "Finca Norte",
                    "sources": [{"file": "C:/data/cloud_a.laz"}],
                    "nodes": ["lynceus.nodes.lidar.terrain.generate_dtm"],
                },
            )
            _write_json(
                s2 / "session_meta.json",
                {
                    "pipeline_status": "completed",
                    "project_name": "Finca Norte",
                    "sources": [{"file": "C:/data/cloud_b.laz"}],
                    "workflow_tags": ["LiDAR", "ML"],
                },
            )
            _write_json(
                s2 / "quality_report.json",
                {
                    "verdict": "FAIL",
                    "performance": {"tasks_failed": 0},
                    "evaluation": {
                        "crs_single": {"result": "fail"},
                        "no_task_failures": {"result": "pass"},
                    },
                },
            )
            _write_json(
                s3 / "session_meta.json",
                {
                    "pipeline_status": "failed",
                    "nodes": ["lynceus.nodes.raster.ops.vegetation_index"],
                },
            )

            # Project grouping puts named projects before unsaved.
            by_proj = _group_sessions_by([s1, s2, s3], mode="project")
            self.assertEqual([k for k, _ in by_proj], ["Finca Norte", "Unsaved project"])
            self.assertEqual(by_proj[0][1], [s2, s1])

            # Date grouping sorts newest date first.
            by_date = _group_sessions_by([s1, s2, s3], mode="date")
            self.assertEqual([k for k, _ in by_date], ["2026-12-11", "2026-12-10"])

            # Workflow tags work both from metadata and legacy node inference.
            self.assertEqual(_session_workflow_tags(s1), ["LiDAR"])
            self.assertEqual(_session_workflow_tags(s2), ["LiDAR", "ML"])
            self.assertEqual(_session_workflow_tags(s3), ["Raster"])

            # Mixed-CRS quality verdict with 0 failed tasks is NOT shown as a hard FAIL.
            self.assertEqual(_session_status_label(s2), ("OK (mixed CRS)", False))
            self.assertEqual(_session_status_label(s3), ("FAIL", True))
            self.assertFalse(_session_matches_category(s2, "failed"))
            self.assertTrue(_session_matches_category(s3, "failed"))
            self.assertTrue(_session_matches_category(s2, "ml"))


class PartialRunCacheReuseTests(unittest.TestCase):
    def test_scan_prov_dir_keeps_only_clean_nodes_from_failed_and_cancelled_runs(self) -> None:
        from lynceus.processing.controller_reuse import _scan_prov_dir

        with tempfile.TemporaryDirectory() as tmp:
            sess = Path(tmp) / "20261212_010000"
            _write_json(sess / "session_meta.json", {"pipeline_status": "failed"})
            _write_json(
                sess / "session_state.json",
                {"failed_nodes": ["n_fail_state"]},
            )
            _write_json(
                sess / "provenance.json",
                {
                    "nodes": {
                        "n_ok": {"module": "m.a", "fp": "111", "files": ["a.laz"]},
                        "n_err": {"module": "m.b", "fp": "222", "error": "boom"},
                        "n_inc": {"module": "m.c", "fp": "333", "incomplete": True},
                        "n_fail_state": {"module": "m.d", "fp": "444", "files": ["d.laz"]},
                    }
                },
            )
            results: list = []
            _scan_prov_dir(sess, results)
            self.assertEqual(len(results), 1)
            self.assertEqual(set(results[0][1]["nodes"].keys()), {"n_ok"})

            # Running sessions are still skipped.
            running = Path(tmp) / "20261212_020000"
            _write_json(running / "session_meta.json", {"pipeline_status": "running"})
            _write_json(
                running / "provenance.json",
                {"nodes": {"n_ok": {"module": "m.a", "fp": "111", "files": ["a.laz"]}}},
            )
            running_res: list = []
            _scan_prov_dir(running, running_res)
            self.assertEqual(running_res, [])


if __name__ == "__main__":
    unittest.main()
