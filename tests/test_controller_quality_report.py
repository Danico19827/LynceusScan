# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Golden and branch tests for the controller quality report."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from lynceus.processing.controller import PipelineController

GRID = "lynceus.nodes.lidar.analysis.grid_metrics"
LOAD = "lynceus.nodes.lidar.source.load_las_laz"


def _controller() -> PipelineController:
    ctrl = PipelineController()
    ctrl._modules = {"L": LOAD, "G": GRID}
    ctrl._cancel.clear()
    ctrl._run_crs_set = {"EPSG:32621"}
    ctrl._run_operator = {"name": "QA", "org": "Test"}
    ctrl._run_source_paths = {"L": "/tmp/source.laz"}
    ctrl._run_source_fps = {"L": "fp123"}
    ctrl._run_flag_counts = {"L": {"total_points": 10,
                                   "flags": {"withheld": 1}}}
    ctrl._run_density_counts = {"L": {
        "total_points": 10, "first_returns": 9,
        "class_histogram": {"2": 3}, "return_histogram": {"1": 9},
    }}
    ctrl._tilings = {"L": SimpleNamespace(
        total_points=10, source_meta={"mins": [0, 0, 0], "maxs": [10, 10, 0]},
    )}
    return ctrl


def _write(ctrl: PipelineController, session: Path, outputs: dict,
           failed: int = 0, tiles: list | None = None,
           iids: tuple = ("L", "G")) -> dict:
    ctrl._write_quality_report(
        session, list(iids), outputs,
        [{"tile_id": "t1", "node": GRID, "output": outputs.get("G", {}).get("file", "")}],
        failed, tiles if tiles is not None else [{"point_count": 10}],
        {"start_iso": "2026-01-01T00:00:00+00:00",
         "end_iso": "2026-01-01T00:00:02+00:00",
         "peak_memory_mb": 12.5},
        {"G": {"resolution": 5.0}},
    )
    return json.loads((session / "quality_report.json").read_text(encoding="utf-8"))


def _normalize(doc: dict) -> dict:
    doc.pop("generated_at", None)
    for source in doc["lineage"]["sources"]:
        source["file"] = "<SOURCE>"
    return doc


class QualityReportGoldenTests(unittest.TestCase):
    def test_full_report_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session"
            artifact = session / "artifacts" / "G"
            artifact.mkdir(parents=True)
            out = artifact / "grid_metrics.gpkg"
            out.write_bytes(b"tiny-product")
            ctrl = _controller()
            doc = _write(ctrl, session, {
                "G": {"file": str(out), "warnings": ["w1", "w2"]},
            })
            normalized = _normalize(doc)
            digest = hashlib.sha256(
                json.dumps(normalized, sort_keys=True, default=str).encode()
            ).hexdigest()
            self.assertEqual(
                digest,
                "13f7bd30ab8fc7ba196efff2a667776c8ccc0de7cd133fa1e97cd493d14b2199",
            )
            self.assertEqual(doc["status"], "completed")
            self.assertEqual(doc["verdict"], "PASS")
            self.assertEqual(doc["warnings"], 2)
            self.assertEqual(doc["counts"]["tiles"], 1)
            self.assertEqual(doc["counts"]["points"], 10)
            self.assertEqual(doc["counts"]["products_written"], 1)
            self.assertEqual(doc["counts"]["density"]["nps_first_m"], 3.3333)
            self.assertEqual(doc["performance"]["duration_s"], 2.0)

    def test_missing_and_empty_products_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session"
            artifact = session / "artifacts" / "G"
            artifact.mkdir(parents=True)
            empty = artifact / "empty.gpkg"
            empty.write_bytes(b"")
            ctrl = _controller()
            ctrl._modules["H"] = GRID
            doc = _write(ctrl, session, {
                "G": {"file": str(empty)},
                "H": {"file": str(artifact / "missing.gpkg")},
            }, iids=("L", "G", "H"))
            self.assertEqual(doc["counts"]["products_expected"], 2)
            self.assertEqual(doc["counts"]["products_written"], 1)
            self.assertEqual(doc["evaluation"]["no_empty_products"]["result"], "fail")
            self.assertIn("empty.gpkg", doc["evaluation"]["no_empty_products"]["detail"])
            self.assertNotEqual(doc["verdict"], "PASS")

    def test_cancelled_and_failed_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session"
            artifact = session / "artifacts" / "G"
            artifact.mkdir(parents=True)
            out = artifact / "grid_metrics.gpkg"
            out.write_bytes(b"data")
            ctrl = _controller()
            ctrl._cancel.set()
            cancelled = _write(ctrl, session, {"G": {"file": str(out)}})
            self.assertEqual(cancelled["status"], "cancelled")

            ctrl2 = _controller()
            failed = _write(ctrl2, session, {"G": {"file": str(out)}}, failed=1)
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["evaluation"]["no_task_failures"]["result"], "fail")

    def test_write_failure_is_best_effort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session"
            artifact = session / "artifacts" / "G"
            artifact.mkdir(parents=True)
            out = artifact / "grid_metrics.gpkg"
            out.write_bytes(b"data")
            ctrl = _controller()
            with mock.patch.object(Path, "write_text", side_effect=OSError("disk")):
                verdict = ctrl._write_quality_report(
                    session, ["L", "G"], {"G": {"file": str(out)}},
                    [], 0, [{"point_count": 10}], {}, {"G": {}},
                )
            self.assertIn(verdict, {"PASS", "FAIL"})

    def test_scan_footprint_area_overrides_header_bbox_in_density_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session"
            artifact = session / "artifacts"
            artifact.mkdir(parents=True)
            bnd = artifact / "scan_boundary.gpkg"
            bnd.write_bytes(b"stub")
            ctrl = _controller()
            ctrl._modules["B"] = "lynceus.nodes.lidar.analysis.scan_boundary"
            doc = _write(
                ctrl,
                session,
                {"B": {"file": str(bnd), "area_m2": 50.0}},
                iids=("L", "B"),
            )
            dens = doc["counts"]["density"]
            self.assertEqual(dens["area_m2"], 50.0)
            self.assertEqual(dens["bbox_area_m2"], 100.0)
            self.assertEqual(dens["area_source"], "scan_footprint")
            self.assertEqual(dens["npd_all_pts_m2"], 0.2)


if __name__ == "__main__":
    unittest.main()
