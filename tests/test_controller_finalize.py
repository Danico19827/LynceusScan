# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Characterization tests for the finalize/source-QA helpers' branches."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from lynceus.processing.controller import PipelineCallbacks, PipelineController

LOAD = "lynceus.nodes.lidar.source.load_las_laz"


def _finalize(ctrl, **overrides):
    args = {
        "outputs": {},
        "tile_results": [],
        "failed": 0,
        "run_metrics": {},
        "run_failed_nodes": {},
        "batch_verdicts": [],
        "cancelled": False,
        "deferred": {"C"},
        "segments": None,
        "segment_output_payloads": [],
        "iids": ["C"],
        "edges": [],
        "configs": {},
        "cb": PipelineCallbacks(),
        "session_root": None,
        "session_dir": Path("session"),
        "batches": [(Path("session"), [])],
        "seg_sig": "",
        "providers_by_port": {},
        "tiling_triggers": [],
    }
    args.update(overrides)
    return ctrl._finalize_batches(**args)


class FinalizeBranchTests(unittest.TestCase):
    def test_empty_final_batch_covers_false_branches(self) -> None:
        ctrl = PipelineController()
        with mock.patch.object(
            ctrl, "_run_batch", return_value=({}, [], 0, [], {})
        ):
            result = _finalize(ctrl)
        self.assertEqual(result.outputs, {})
        self.assertEqual(result.consolidated_outputs, {})
        self.assertEqual(result.failed, 0)

    def test_cancelled_skips_consolidation(self) -> None:
        ctrl = PipelineController()
        with mock.patch.object(ctrl, "_run_batch") as run:
            result = _finalize(ctrl, cancelled=True)
        run.assert_not_called()
        self.assertEqual(result.outputs, {})

    def test_final_outputs_and_metrics_true(self) -> None:
        ctrl = PipelineController()
        payload = {"C": {"file": "final.gpkg"}}
        metrics = {"wall_s": 1.2}
        seen = []
        cb = PipelineCallbacks(on_consolidated_outputs=seen.append)
        with mock.patch.object(
            ctrl, "_run_batch", return_value=(payload, [], 0, [], metrics)
        ):
            result = _finalize(ctrl, outputs={}, cb=cb)
        self.assertEqual(result.consolidated_outputs, payload)
        self.assertEqual(result.outputs, payload)
        self.assertEqual(result.run_metrics, metrics)
        self.assertEqual(seen, [payload])

    def test_final_results_and_message(self) -> None:
        ctrl = PipelineController()
        messages = []
        cb = PipelineCallbacks(
            on_message=lambda text, kind="info": messages.append(text))
        results = [{"tile_id": "t1"}]
        with mock.patch.object(
            ctrl, "_run_batch", return_value=({}, results, 0, [], {})
        ):
            result = _finalize(ctrl, cb=cb)
        self.assertEqual(result.tile_results, results)
        self.assertTrue(messages)

    def test_vrt_guard_true_calls_builder(self) -> None:
        ctrl = PipelineController()
        ctrl._modules = {"L": LOAD}
        with mock.patch.object(ctrl, "_build_segment_vrts") as build:
            _finalize(
                ctrl,
                deferred=set(),
                segments=[["a"], ["b"]],
                configs={"L": {"merge_segments": False}},
                tiling_triggers=["L"],
            )
        build.assert_called_once()

    def test_vrt_guard_false_combinations(self) -> None:
        ctrl = PipelineController()
        ctrl._modules = {"L": LOAD}
        cases = [
            {"cancelled": True, "segments": [["a"], ["b"]],
             "configs": {"L": {"merge_segments": False}}},
            {"failed": 1, "segments": [["a"], ["b"]],
             "configs": {"L": {"merge_segments": False}}},
            {"segments": None,
             "configs": {"L": {"merge_segments": False}}},
            {"segments": [["a"]],
             "configs": {"L": {"merge_segments": False}}},
            {"segments": [["a"], ["b"]], "configs": {"L": {}}},
        ]
        for overrides in cases:
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                with mock.patch.object(ctrl, "_build_segment_vrts") as build:
                    _finalize(
                        ctrl, deferred=set(), tiling_triggers=["L"],
                        **overrides,
                    )
                build.assert_not_called()


class PrepareRunBranchTests(unittest.TestCase):
    def test_missing_source_without_finished_callback_returns_none(self) -> None:
        ctrl = PipelineController()
        cb = PipelineCallbacks()
        with mock.patch.object(
            ctrl, "_check_consent", return_value=True
        ), mock.patch.object(
            ctrl, "_check_available", return_value=True
        ), mock.patch.object(
            ctrl, "_check_required_ports", return_value=True
        ), mock.patch.object(
            ctrl, "_detect_tiling_plan", return_value={"L": {}}
        ):
            prep = ctrl._prepare_run(
                [("L", LOAD)], [], {}, {}, cb, None, None, None, False,
            )
        self.assertIsNone(prep)
        self.assertEqual(ctrl._state, "idle")

    def test_seed_input_fingerprint_without_selected_file(self) -> None:
        ctrl = PipelineController()
        _iids, _edges, configs, _sources = ctrl._prepare_run_inputs(
            [("I", "lynceus.nodes.raster.input_raster")], [], {},
            {"I": {"strategy": "dtm"}}, {}, None, None, False,
        )
        self.assertEqual(configs["I"]["__src_fp__:file_path"], "")


class SourceQaCopcTests(unittest.TestCase):
    def _tiling(self) -> SimpleNamespace:
        return SimpleNamespace(
            total_points=10,
            crs="EPSG:32621",
            flag_counts={},
            density_counts={},
            source_meta={
                "point_format_id": 6,
                "version": "1.4",
                "vlrs": [object()],
            },
        )

    def test_copc_warning_is_emitted(self) -> None:
        ctrl = PipelineController()
        messages = []
        cb = PipelineCallbacks(
            on_message=lambda text, kind="info": messages.append(text))
        with mock.patch(
            "lynceus.processing.tiler._has_copc_vlr", return_value=True
        ):
            ctrl._emit_source_qa_warnings(
                "L", self._tiling(), {}, {}, cb,
            )
        self.assertTrue(any("COPC source" in text for text in messages))

    def test_copc_detection_failure_is_silent(self) -> None:
        ctrl = PipelineController()
        messages = []
        cb = PipelineCallbacks(
            on_message=lambda text, kind="info": messages.append(text))
        with mock.patch(
            "lynceus.processing.tiler._has_copc_vlr",
            side_effect=RuntimeError("boom"),
        ):
            ctrl._emit_source_qa_warnings(
                "L", self._tiling(), {}, {}, cb,
            )
        self.assertFalse(any("COPC source" in text for text in messages))


class SourceQaStorageTests(unittest.TestCase):
    def test_qa_sources_snapshots_flags_density_and_warnings(self) -> None:
        ctrl = PipelineController()
        ctrl._modules = {"L": LOAD}
        ctrl._tilings = {
            "L": SimpleNamespace(
                total_points=10,
                flag_counts={"withheld": 2},
                density_counts={"first_returns": 5},
                crs="EPSG:32621",
                source_meta={},
            ),
        }
        messages: list[tuple[str, str]] = []
        cb = PipelineCallbacks(
            on_message=lambda text, kind="info": messages.append((kind, text)))
        ctrl._qa_sources(["L"], {"L": "s.laz"}, cb)
        self.assertEqual(
            ctrl._run_flag_counts["L"],
            {"total_points": 10, "flags": {"withheld": 2}},
        )
        self.assertEqual(
            ctrl._run_density_counts["L"], {"first_returns": 5})
        self.assertTrue(any(
            kind == "warning" and "withheld" in text.lower()
            for kind, text in messages))


class ResolveInputCrsTests(unittest.TestCase):
    def _tif(self, root: Path) -> Path:
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        tif = root / "input.tif"
        with rasterio.open(
            tif, "w", driver="GTiff", width=4, height=4, count=1,
            dtype="float32", crs="EPSG:32621",
            transform=from_origin(0, 4, 1, 1), nodata=-9999.0,
        ) as dst:
            dst.write(np.full((4, 4), 6.0, dtype=np.float32), 1)
        return tif

    def test_resolves_first_input_raster_crs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = self._tif(root)
            ctrl = PipelineController()
            ctrl._modules = {"I": "lynceus.nodes.raster.input_raster"}
            configs = {"I": {"strategy": "dtm", "file_path": str(tif)}}
            self.assertEqual(
                ctrl._resolve_input_crs(configs, ["I"]), "EPSG:32621")
            missing = {"I": {"strategy": "dtm",
                             "file_path": str(root / "missing.tif")}}
            self.assertEqual(ctrl._resolve_input_crs(missing, ["I"]), "")


class FinishRunTests(unittest.TestCase):
    def test_finish_run_filters_outputs_and_reports_counts(self) -> None:
        ctrl = PipelineController()
        ctrl._run_keep_intermediates = False
        finished: list[tuple] = []
        messages: list[tuple[str, str]] = []
        cb = PipelineCallbacks(
            on_finished=lambda *args: finished.append(args),
            on_message=lambda text, kind="info": messages.append((kind, text)))
        outputs = {"L": {"tiles": ["t1"], "file": "x.laz"}}
        ctrl._finish_run(
            False, cb, outputs, [], 0, [{"t": 1}, {"t": 2}], {},
            [Path("s")], None, None,
        )
        self.assertEqual(finished[0][0], {"L": {"file": "x.laz"}})
        self.assertIn(
            "2 tiles processed (0 with errors)", messages[-1][1])
        self.assertEqual(messages[-1][0], "success")
        self.assertEqual(
            messages[0],
            ("info", "Quality report written: quality_report.json"),
        )

    def test_finish_run_failed_run_reports_error_kind(self) -> None:
        for tiles in ([], [{"t": 1}]):
            with self.subTest(tiles=len(tiles)):
                ctrl = PipelineController()
                messages: list[tuple[str, str]] = []
                cb = PipelineCallbacks(
                    on_message=lambda text, kind="info": messages.append(
                        (kind, text)))
                ctrl._finish_run(
                    False, cb, {}, [], 2, tiles, {}, [Path("s")], None, None,
                )
                self.assertEqual(messages[-1][0], "error")
                self.assertIn("Pipeline finished", messages[-1][1])


if __name__ == "__main__":
    unittest.main()
