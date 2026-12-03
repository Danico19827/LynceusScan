# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Characterization tests for the P7 run-closure sequence."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest import mock

from lynceus.processing.controller import PipelineCallbacks, PipelineController
from tests.test_controller_run_matrix import (
    GRID, LOAD, _grid_graph, _tiny_cloud,
)


class RunClosureOrderTests(unittest.TestCase):
    def _run(
        self, *, keep: bool, cancel: bool = False, fail_batches: bool = False,
        fail_finished: bool = False,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "empty.laz", n=0) if cancel else _tiny_cloud(
                root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}})
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._run_keep_intermediates = keep
            order: list[tuple] = []
            original_cleanup = ctrl._cleanup

            def sweep() -> None:
                order.append(("sweep", ctrl._run_keep_intermediates))

            def qgis(cb) -> None:
                order.append(("qgis", bool(ctrl.last_metrics)))

            def cleanup(cb) -> None:
                order.append(("cleanup", ctrl.state))
                original_cleanup(cb)

            def finished(*args) -> None:
                order.append(("finished", args[2]))
                if fail_finished:
                    raise RuntimeError("callback boom")

            callbacks = PipelineCallbacks(
                on_finished=finished,
                on_message=lambda text, kind="info": order.append(
                    ("message", kind, text)),
                on_node_status=lambda iid, status: order.append(
                    ("status", iid, status)),
                on_run_closed=lambda: order.append(("run_closed",)),
                on_cancelled=lambda: order.append(("cancelled",)),
            )
            if cancel:
                ctrl.cancel()
            if fail_batches:
                def fail_batches(*args, **kwargs):
                    ctrl._node_task_total = {"L": 1}
                    raise RuntimeError("batch boom")
                failing = mock.patch.object(
                    ctrl, "_run_batches", side_effect=fail_batches)
            else:
                failing = nullcontext()
            with mock.patch.object(
                ctrl, "_sweep_intermediates", side_effect=sweep
            ), mock.patch.object(
                ctrl, "_write_qgis_project", side_effect=qgis
            ), mock.patch.object(
                ctrl, "_cleanup", side_effect=cleanup
            ), failing:
                ctrl._run_worker(
                    nodes, edges, {"L": str(src)}, callbacks,
                    str(root / "sessions"), configs, 2, None, keep,
                )
            return order, ctrl

    def test_success_orders_sweep_qgis_cleanup(self) -> None:
        for keep in (True, False):
            with self.subTest(keep=keep):
                order, _ctrl = self._run(keep=keep)
                closure = [entry for entry in order if entry[0] not in ("message", "status")]
                names = [entry[0] for entry in closure]
                self.assertEqual(
                    names,
                    ["finished", "sweep", "qgis", "cleanup", "run_closed"],
                )
                self.assertEqual(closure[1], ("sweep", keep))
                self.assertEqual(closure[0], ("finished", 0))
                self.assertEqual(closure[2], ("qgis", True))
                self.assertEqual(_ctrl.state, "idle")

    def test_cancel_still_sweeps_qgis_and_cleanup(self) -> None:
        order, _ctrl = self._run(keep=False, cancel=True)
        closure = [entry for entry in order if entry[0] not in ("message", "status")]
        names = [entry[0] for entry in closure]
        self.assertNotIn("finished", names)
        self.assertEqual(names[:3], ["sweep", "qgis", "cleanup"])
        self.assertIn("cancelled", names)
        self.assertEqual(names[-1], "run_closed")

    def test_generic_exception_reports_then_closes(self) -> None:
        order, _ctrl = self._run(keep=True, fail_batches=True)
        closure = [entry for entry in order if entry[0] not in ("message", "status")]
        names = [entry[0] for entry in closure]
        self.assertNotIn("finished", names)
        errors = [
            entry[2] for entry in order
            if entry[0] == "message" and entry[1] == "error"
        ]
        self.assertTrue(any("Pipeline error" in text for text in errors))
        self.assertEqual(_ctrl.session_state.get("pipeline_status"), "failed")
        self.assertEqual(
            names, ["sweep", "qgis", "cleanup", "run_closed"],
        )

    def test_cancel_during_batches_skips_finished(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes = [("L", LOAD), ("G", GRID)]
            edges = [("L", "G", "point_cloud", "point_cloud")]
            configs = {
                "L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                      "max_points_per_part": 120},
                "G": {"resolution": 5.0},
            }
            ctrl = PipelineController()
            ctrl._begin_run()
            order: list[str] = []
            original = ctrl._run_batch
            original_cleanup = ctrl._cleanup

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                ctrl._cancel.set()
                return result

            def cleanup(cb) -> None:
                order.append("cleanup")
                original_cleanup(cb)

            callbacks = PipelineCallbacks(
                on_finished=lambda *args: order.append("finished"),
                on_message=lambda *args, **kwargs: None,
                on_run_closed=lambda: order.append("run_closed"),
            )
            with mock.patch.object(
                ctrl, "_run_batch", side_effect=wrapper
            ), mock.patch.object(
                ctrl, "_sweep_intermediates"
            ), mock.patch.object(
                ctrl, "_write_qgis_project"
            ), mock.patch.object(ctrl, "_cleanup", side_effect=cleanup):
                ctrl._run_worker(
                    nodes, edges, {"L": str(src)}, callbacks,
                    str(root / "sessions"), configs, 2, None, False,
                )
            self.assertNotIn("finished", order)
            self.assertIn("cleanup", order)
            self.assertIn("run_closed", order)

    def test_closing_callback_exception_is_caught(self) -> None:
        # Current behavior: an exception from on_finished is caught by the
        # generic handler (documented, not fixed in this pass).
        order, _ctrl = self._run(keep=False, fail_finished=True)
        closure = [entry for entry in order if entry[0] not in ("message", "status")]
        names = [entry[0] for entry in closure]
        self.assertIn("finished", names)
        errors = [
            entry[2] for entry in order
            if entry[0] == "message" and entry[1] == "error"
        ]
        self.assertTrue(any("Pipeline error" in text for text in errors))
        self.assertEqual(
            names, ["finished", "sweep", "qgis", "cleanup", "run_closed"],
        )

    def test_qgis_project_with_and_without_products(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}})
            seen: list[str] = []
            callbacks = PipelineCallbacks(
                on_qgis_project=seen.append,
                on_finished=lambda *args: None,
                on_node_status=lambda *args: None,
            )
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._run_worker(
                nodes, edges, {"L": str(src)}, callbacks,
                str(root / "sessions"), configs, 2, None, False,
            )
            self.assertTrue(seen)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "empty.laz", n=0)
            seen = []
            callbacks = PipelineCallbacks(
                on_qgis_project=seen.append,
                on_node_status=lambda *args: None,
            )
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._cancel.set()
            ctrl._run_worker(
                [("L", "lynceus.nodes.lidar.source.load_las_laz"), ("G",
                  "lynceus.nodes.lidar.analysis.grid_metrics")],
                [("L", "G", "point_cloud", "point_cloud")],
                {"L": str(src)}, callbacks, str(root / "sessions"),
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0},
                 "G": {"resolution": 5.0}}, 2, None, False,
            )
            self.assertEqual(seen, [])


class ClosureFinallyFailureTests(unittest.TestCase):
    """Resilient closure when a step raises inside ``finally``."""

    @staticmethod
    def _close_pool(ctrl: PipelineController) -> None:
        if ctrl._pool is not None:
            ctrl._pool.close()
            ctrl._pool.join()
            ctrl._pool = None

    def _run_with_failures(
        self, *, sweep_fails: bool = False, qgis_fails: bool = False,
        batches_fail: bool = False,
    ):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        src = _tiny_cloud(root / "tiny.laz")
        nodes, edges, configs = _grid_graph(
            {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}})
        ctrl = PipelineController()
        ctrl._begin_run()
        self.addCleanup(self._close_pool, ctrl)
        events: list[tuple] = []
        original_cleanup = ctrl._cleanup

        def sweep() -> None:
            events.append(("sweep",))
            if sweep_fails:
                raise RuntimeError("sweep boom")

        def qgis(cb) -> None:
            events.append(("qgis",))
            if qgis_fails:
                raise RuntimeError("qgis boom")

        def cleanup(cb) -> None:
            events.append(("cleanup",))
            original_cleanup(cb)

        callbacks = PipelineCallbacks(
            on_message=lambda *args, **kwargs: None,
            on_node_status=lambda iid, st: events.append(("status", iid, st)),
            on_finished=lambda *args: events.append(("finished",)),
            on_cancelled=lambda: events.append(("cancelled",)),
            on_run_closed=lambda: events.append(("run_closed",)),
        )
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                ctrl, "_sweep_intermediates", side_effect=sweep))
            stack.enter_context(mock.patch.object(
                ctrl, "_write_qgis_project", side_effect=qgis))
            stack.enter_context(mock.patch.object(
                ctrl, "_cleanup", side_effect=cleanup))
            if batches_fail:
                def fail_batches(*args, **kwargs):
                    ctrl._node_task_total = {"L": 1}
                    raise RuntimeError("batch boom")
                stack.enter_context(mock.patch.object(
                    ctrl, "_run_batches", side_effect=fail_batches))
            ctrl._run_worker(
                nodes, edges, {"L": str(src)}, callbacks,
                str(root / "sessions"), configs, 2, None, True,
            )
        return ctrl, events

    def test_sweep_failure_still_runs_qgis_and_cleanup(self) -> None:
        ctrl, events = self._run_with_failures(sweep_fails=True)
        names = [entry[0] for entry in events if entry[0] != "status"]
        self.assertEqual(
            names, ["finished", "sweep", "qgis", "cleanup", "run_closed"]
        )
        self.assertEqual(ctrl.state, "idle")
        self.assertIsNone(ctrl._pool)

    def test_qgis_failure_still_runs_cleanup(self) -> None:
        ctrl, events = self._run_with_failures(qgis_fails=True)
        names = [entry[0] for entry in events if entry[0] != "status"]
        self.assertEqual(
            names, ["finished", "sweep", "qgis", "cleanup", "run_closed"]
        )
        self.assertEqual(ctrl.state, "idle")
        self.assertIsNone(ctrl._pool)

    def test_both_closure_steps_fail_still_runs_cleanup(self) -> None:
        ctrl, events = self._run_with_failures(
            sweep_fails=True, qgis_fails=True)
        names = [entry[0] for entry in events if entry[0] != "status"]
        self.assertEqual(
            names, ["finished", "sweep", "qgis", "cleanup", "run_closed"]
        )
        self.assertEqual(ctrl.state, "idle")
        self.assertIsNone(ctrl._pool)

    def test_run_abort_then_sweep_failure_still_cleans_up(self) -> None:
        ctrl, events = self._run_with_failures(
            batches_fail=True, sweep_fails=True)
        statuses = [entry for entry in events if entry[0] == "status"]
        self.assertEqual(
            [entry for entry in statuses if entry[2] == "error"],
            [("status", "L", "error")],
        )
        self.assertEqual(ctrl._node_failed, {"L"})
        self.assertTrue(
            ctrl._node_failures["L"].startswith("run aborted: batch boom"))
        self.assertEqual(ctrl.state, "idle")
        self.assertIsNone(ctrl._pool)


class AbortNodeStatusTests(unittest.TestCase):
    """``_record_run_abort`` marks and notifies pending nodes on abort."""

    def test_prepare_run_failure_marks_and_notifies_pending_nodes(self) -> None:
        ctrl = PipelineController()
        ctrl._begin_run()
        self.addCleanup(ClosureFinallyFailureTests._close_pool, ctrl)
        statuses: list[tuple[str, str]] = []

        def fail_prepare(*args, **kwargs):
            ctrl._node_task_total = {"L": 2, "G": 1}
            raise RuntimeError("prep boom")

        callbacks = PipelineCallbacks(
            on_node_status=lambda iid, st: statuses.append((iid, st)),
            on_message=lambda *args, **kwargs: None,
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            ctrl, "_prepare_run", side_effect=fail_prepare
        ):
            ctrl._run_worker([], [], {}, callbacks, tmp, {}, 2, None, True)
        self.assertEqual(statuses, [("L", "error"), ("G", "error")])
        self.assertEqual(ctrl._node_failed, {"L", "G"})
        self.assertEqual(set(ctrl._node_failures), {"L", "G"})
        self.assertTrue(all(
            reason.startswith("run aborted: prep boom")
            for reason in ctrl._node_failures.values()))

    def test_record_run_abort_emits_only_for_unmarked_nodes(self) -> None:
        ctrl = PipelineController()
        statuses: list[tuple[str, str]] = []
        ctrl._node_task_total = {"L": 2, "G": 1}
        ctrl._node_failed = {"L"}
        ctrl._record_run_abort(
            RuntimeError("boom"),
            PipelineCallbacks(
                on_node_status=lambda iid, st: statuses.append((iid, st))
            ),
        )
        self.assertEqual(statuses, [("G", "error")])


if __name__ == "__main__":
    unittest.main()
