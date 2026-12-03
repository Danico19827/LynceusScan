# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Programmatic controller harness and run-matrix characterization tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import geopandas as gpd
import laspy
import numpy as np

from lynceus.processing.controller import PipelineCallbacks, PipelineController

LOAD = "lynceus.nodes.lidar.source.load_las_laz"
GRID = "lynceus.nodes.lidar.analysis.grid_metrics"
CONS = "lynceus.nodes.flow.consolidate"
DTM = "lynceus.nodes.lidar.terrain.generate_dtm"


def _tiny_cloud(path: Path, *, epsg: int = 32621, n: int = 400,
                withheld: bool = False, corner: bool = False,
                clusters: bool = False, geokeys: bool = False) -> Path:
    from rasterio.crs import CRS

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([500000.0, 4000000.0, 0.0])
    if geokeys:
        from laspy.vlrs.known import (
            GeoKeyDirectoryVlr, GeoKeyEntryStruct,
        )

        vlr = GeoKeyDirectoryVlr()
        key = GeoKeyEntryStruct()
        key.id = 3076
        key.tiff_tag_location = 0
        key.count = 1
        key.value_offset = epsg
        vlr.geo_keys = [key]
        vlr.geo_keys_header.number_of_keys = 1
        header.vlrs.append(vlr)
    else:
        header.vlrs.append(laspy.VLR(
            user_id="LASF_Projection", record_id=2112, description="OGC WKT",
            record_data=CRS.from_epsg(epsg).to_wkt().encode("utf-8"),
        ))
    rec = laspy.ScaleAwarePointRecord.zeros(
        n, point_format=header.point_format,
        scales=header.scales, offsets=header.offsets,
    )
    if clusters:
        half = n // 2
        rec.x = np.concatenate([
            np.linspace(500000.0, 500001.0, half),
            np.linspace(500019.0, 500020.0, n - half),
        ])
        rec.y = np.concatenate([
            np.linspace(4000000.0, 4000001.0, half),
            np.linspace(4000019.0, 4000020.0, n - half),
        ])
    elif corner:
        rec.x = np.linspace(500000.0, 500001.0, n)
        rec.y = np.linspace(4000000.0, 4000001.0, n)
    else:
        rec.x = np.linspace(500000.0, 500019.0, n)
        rec.y = np.linspace(4000000.0, 4000019.0, n)
    rec.z = np.linspace(0.0, 10.0, n)
    rec.classification = np.where(
        np.arange(n) % 4 == 0, 2, 5).astype(np.uint8)
    rec.return_number = np.ones(n, dtype=np.uint8)
    rec.number_of_returns = np.ones(n, dtype=np.uint8)
    rec.withheld = np.zeros(n, dtype=bool)
    rec.overlap = np.zeros(n, dtype=bool)
    if withheld:
        rec.withheld[: max(1, n // 10)] = True
    with laspy.open(str(path), mode="w", header=header) as writer:
        writer.write_points(rec)
    return path


class Events:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []
        self.statuses: list[tuple[str, str]] = []
        self.finished: list[tuple] = []
        self.segments: list[tuple] = []
        self.segment_outputs: list[tuple] = []
        self.consolidated: list[dict] = []
        self.barrier_outputs: list[tuple] = []
        self.barrier_started: list[str] = []
        self.qgis: list[str] = []

    def callbacks(self) -> PipelineCallbacks:
        return PipelineCallbacks(
            on_message=lambda text, kind="info": self.messages.append((kind, text)),
            on_node_status=lambda iid, st: self.statuses.append((iid, st)),
            on_tile_count=lambda n: None,
            on_finished=lambda *args: self.finished.append(args),
            on_progress=lambda *args: None,
            on_segment_started=lambda *args: self.segments.append(args),
            on_segment_outputs=lambda *args: self.segment_outputs.append(args),
            on_consolidated_outputs=lambda out: self.consolidated.append(out),
            on_barrier_outputs=lambda iid, out: self.barrier_outputs.append((iid, out)),
            on_barrier_started=lambda iid: self.barrier_started.append(iid),
            on_qgis_project=lambda path: self.qgis.append(path),
        )


def _run(nodes, edges, source_paths, configs, root: Path, *,
         keep: bool = True, events: Events | None = None,
         max_workers: int = 2):
    ctrl = PipelineController()
    ctrl._begin_run()
    events = events or Events()
    ctrl._run_worker(
        nodes, edges, source_paths, events.callbacks(), str(root / "sessions"),
        configs, max_workers, None, keep,
    )
    return ctrl, events


def _grid_graph(configs: dict) -> tuple[list, list, dict]:
    nodes = [("L", LOAD), ("G", GRID), ("C", CONS)]
    edges = [
        ("L", "G", "point_cloud", "point_cloud"),
        ("G", "C", "vector", "data"),
    ]
    configs = dict(configs)
    configs.setdefault("G", {"resolution": 5.0})
    configs.setdefault("C", {})
    return nodes, edges, configs


def _latest_session(root: Path) -> Path:
    sessions = sorted((root / "sessions").rglob("session_meta.json"))
    return sessions[-1].parent


def _reused(root: Path) -> set[str]:
    found: set[str] = set()
    for path in (root / "sessions").rglob("session_meta.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        found.update(data.get("reused_nodes") or [])
    return found


class SegmentedRunTests(unittest.TestCase):
    def test_segmented_consolidated_run_pins_events_and_products(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_tile": 0, "max_points_per_part": 120}})
            ctrl, events = _run(nodes, edges, {"L": str(src)}, configs, root)

            self.assertEqual(len(events.finished), 1)
            outputs, tiles, failed, all_tiles, metrics = events.finished[0]
            self.assertEqual(failed, 0)
            self.assertEqual(len(all_tiles), 4)
            self.assertEqual(len(events.segments), 4)
            self.assertEqual(len(events.segment_outputs), 4)
            self.assertEqual(len(events.consolidated), 1)
            self.assertIn("C", outputs)
            self.assertIn("G", outputs)
            self.assertEqual(events.consolidated[0]["C"]["kind"], "Consolidated")
            self.assertEqual(metrics["failed_nodes"], {})
            self.assertEqual(Path(metrics["session_dir"]).name, ctrl._run_main_session_dir.name)
            self.assertTrue(any("Segment 1/4" in text for kind, text in events.messages))
            self.assertTrue(any("Consolidating 1 deferred" in text
                                for kind, text in events.messages))
            self.assertTrue(any("in 4 segments" in text for kind, text in events.messages))
            self.assertIn(("L", "processing"), events.statuses)
            self.assertIn(("L", "done"), events.statuses)
            self.assertIn(("C", "processing"), events.statuses)
            self.assertIn(("C", "done"), events.statuses)

            session = _latest_session(root)
            meta = json.loads((session / "session_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["segments"]), 4)
            self.assertEqual(meta["pipeline_status"], "completed")
            report = json.loads((session / "quality_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "completed")
            final = Path(events.consolidated[0]["C"]["file"])
            self.assertTrue(final.is_file())
            frame = gpd.read_file(final)
            self.assertGreater(len(frame), 0)

    def test_segment_callbacks_keep_their_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120}})
            ctrl = PipelineController()
            ctrl._begin_run()
            order: list[tuple[str, object]] = []

            def started(index, _total, _points):
                order.append(("start", index))

            def output(index, _total, _payload):
                order.append(("output", index))

            def message(text, _kind="info"):
                if text.startswith("Segment "):
                    order.append(("message", text))

            callbacks = PipelineCallbacks(
                on_segment_started=started,
                on_segment_outputs=output,
                on_message=message,
            )
            ctrl._run_worker(
                nodes, edges, {"L": str(src)}, callbacks,
                str(root / "sessions"), configs, 2, None, False,
            )

            for index in range(1, 5):
                self.assertLess(
                    order.index(("start", index)),
                    order.index(("output", index)),
                )
            first_message = min(
                position for position, (kind, _value) in enumerate(order)
                if kind == "message"
            )
            self.assertLess(order.index(("start", 1)), first_message)

    def test_batch_accumulators_keep_failed_results_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes = [("L", LOAD), ("G", GRID)]
            edges = [("L", "G", "point_cloud", "point_cloud")]
            configs = {
                "L": {"tile_size_m": 10.0, "buffer_m": 0.0},
                "G": {"resolution": 5.0},
            }
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            original = ctrl._run_batch

            def wrapper(*args, **kwargs):
                out, results, failed, tiles, metrics = original(
                    *args, **kwargs)
                return (
                    out,
                    list(results) + [{"tile_id": "batch"}],
                    failed + 1,
                    tiles,
                    {**metrics, "batch_key": 1},
                )

            with mock.patch.object(ctrl, "_run_batch", side_effect=wrapper):
                ctrl._run_worker(
                    nodes, edges, {"L": str(src)}, events.callbacks(),
                    str(root / "sessions"), configs, 2, None, False,
                )
            self.assertEqual(events.finished[0][2], 1)
            self.assertTrue(any(
                item.get("tile_id") == "batch"
                for item in events.finished[0][1]
            ))
            self.assertEqual(events.finished[0][4].get("batch_key"), 1)

    def test_reuse_is_identical_and_parameter_change_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_tile": 0, "max_points_per_part": 120}})
            _ctrl1, first = _run(nodes, edges, {"L": str(src)}, configs, root)
            first_file = Path(first.consolidated[0]["C"]["file"])
            first_rows = gpd.read_file(first_file).drop(columns="geometry")
            _ctrl2, second = _run(nodes, edges, {"L": str(src)}, configs, root)
            self.assertTrue(_reused(root))
            self.assertIn("G", _reused(root))
            self.assertIn("C", _reused(root))
            second_file = Path(second.consolidated[0]["C"]["file"])
            second_rows = gpd.read_file(second_file).drop(columns="geometry")
            self.assertEqual(
                first_rows.sort_values("gid").to_dict("records"),
                second_rows.sort_values("gid").to_dict("records"),
            )

            changed = {key: dict(value) for key, value in configs.items()}
            changed["G"]["resolution"] = 7.0
            before = _reused(root)
            _ctrl3, third = _run(nodes, edges, {"L": str(src)}, changed, root)
            new_reuse = _reused(root) - before
            self.assertNotIn("G", new_reuse)
            self.assertNotIn("C", new_reuse)
            third_rows = gpd.read_file(
                Path(third.consolidated[0]["C"]["file"])).drop(columns="geometry")
            self.assertNotEqual(
                first_rows.sort_values("gid").to_dict("records"),
                third_rows.sort_values("gid").to_dict("records"),
            )


class GateAndBranchTests(unittest.TestCase):
    def test_legacy_source_string_and_missing_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph({})
            _ctrl, events = _run(
                [("L", LOAD), ("G", GRID)], [("L", "G", "point_cloud", "point_cloud")],
                str(src), {"G": {"resolution": 5.0}}, root)
            self.assertEqual(events.finished[0][2], 0)

            _ctrl2, blocked = _run(
                [("L", LOAD), ("G", GRID)], [("L", "G", "point_cloud", "point_cloud")],
                {}, {"G": {"resolution": 5.0}}, root)
            self.assertEqual(len(blocked.finished), 1)
            self.assertTrue(blocked.finished[0][4].get("blocked_by_source"))
            self.assertIn(("L", "error"), blocked.statuses)
            self.assertTrue(any(kind == "error" for kind, _text in blocked.messages))

    def test_legacy_source_string_tiles_instead_of_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            ctrl, events = _run(
                [("L", LOAD), ("G", GRID)],
                [("L", "G", "point_cloud", "point_cloud")],
                str(src), {"G": {"resolution": 5.0}}, root)
            self.assertEqual(events.finished[0][2], 0)
            self.assertNotIn("blocked_by_source", events.finished[0][4])
            self.assertIn("L", ctrl._tilings)

    def test_gate_short_circuits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph({})
            for gate in ("_check_consent", "_check_available",
                         "_check_required_ports"):
                with self.subTest(gate=gate):
                    ctrl = PipelineController()
                    ctrl._begin_run()
                    events = Events()
                    with mock.patch.object(ctrl, gate, return_value=False):
                        ctrl._run_worker(
                            nodes, edges, {"L": str(src)}, events.callbacks(),
                            str(root / "sessions"), configs, 2, None, False,
                        )
                    self.assertEqual(events.finished, [])
                    self.assertEqual(events.statuses, [])

    def test_ghost_override_and_node_without_file_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph({})
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            ctrl._run_worker(
                nodes, edges, {"L": str(src)}, events.callbacks(),
                str(root / "sessions"), configs, 2, None, True,
                {"ghost": str(src), "G": str(src)},
            )
            self.assertEqual(events.finished[0][2], 0)

    def test_tiling_none_branch_is_tolerated(self) -> None:
        class IgnoreDict(dict):
            def __setitem__(self, key, value):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._tilings = IgnoreDict()
            events = Events()
            ctrl._run_worker(
                [("L", LOAD), ("G", GRID)],
                [("L", "G", "point_cloud", "point_cloud")],
                {"L": str(src)}, events.callbacks(), str(root / "sessions"),
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0},
                 "G": {"resolution": 5.0}}, 2, None, True,
            )
            self.assertEqual(events.finished[0][2], 0)

    def test_empty_cloud_blocks_without_tiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "empty.laz", n=0)
            _ctrl, events = _run(
                [("L", LOAD), ("G", GRID)],
                [("L", "G", "point_cloud", "point_cloud")],
                {"L": str(src)}, {"G": {"resolution": 5.0}}, root)
            self.assertTrue(events.finished[0][4].get("blocked_by_tiles"))
            self.assertIn(("L", "error"), events.statuses)

    def test_multi_source_crs_and_segmentation_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = _tiny_cloud(root / "one.laz", epsg=32621)
            two = _tiny_cloud(root / "two.laz", epsg=32622)
            nodes = [("L1", LOAD), ("L2", LOAD), ("G1", GRID), ("G2", GRID)]
            edges = [
                ("L1", "G1", "point_cloud", "point_cloud"),
                ("L2", "G2", "point_cloud", "point_cloud"),
            ]
            configs = {
                "L1": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120},
                "L2": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120},
                "G1": {"resolution": 5.0},
                "G2": {"resolution": 5.0},
            }
            _ctrl, events = _run(
                nodes, edges, {"L1": str(one), "L2": str(two)}, configs, root)
            self.assertEqual(events.finished[0][2], 0)
            texts = [text for _kind, text in events.messages]
            self.assertTrue(any("Sources have different CRS" in text for text in texts))
            self.assertTrue(any("Segmentation only applies to a single source" in text
                                for text in texts))

    def test_empty_cells_suffix_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "clusters.laz", clusters=True)
            ctrl, events = _run(
                [("L", LOAD), ("G", GRID)],
                [("L", "G", "point_cloud", "point_cloud")],
                {"L": str(src)}, {"L": {"tile_size_m": 5.0, "buffer_m": 0.0},
                                  "G": {"resolution": 5.0}}, root)
            tiling = ctrl._tilings["L"]
            self.assertGreater(tiling.tiles_skipped_empty, 0)
            self.assertTrue(any("empty cells skipped" in text
                                for _kind, text in events.messages))

    def test_cancel_at_batch_start_and_after_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120}})

            for mode in ("start", "after"):
                with self.subTest(mode=mode):
                    ctrl = PipelineController()
                    ctrl._begin_run()
                    events = Events()
                    original = ctrl._run_batch
                    calls = {"n": 0}

                    def wrapper(*args, _orig=original, _mode=mode, **kwargs):
                        result = _orig(*args, **kwargs)
                        calls["n"] += 1
                        if _mode == "start":
                            ctrl._cancel.set()
                        else:
                            ctrl._session_state["pipeline_status"] = "cancelled"
                        return result

                    with mock.patch.object(ctrl, "_run_batch", side_effect=wrapper):
                        ctrl._run_worker(
                            nodes, edges, {"L": str(src)}, events.callbacks(),
                            str(root / "sessions"), configs, 2, None, False,
                        )
                    self.assertEqual(calls["n"], 1)
                    self.assertEqual(events.finished, [])

    def test_generic_exception_reports_and_marks_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}})
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()

            def boom(*_args, **_kwargs):
                raise RuntimeError("boom")

            with mock.patch.object(ctrl, "_run_batch", side_effect=boom):
                ctrl._run_worker(
                    nodes, edges, {"L": str(src)}, events.callbacks(),
                    str(root / "sessions"), configs, 2, None, False,
                )
            self.assertTrue(any(kind == "error" and "Pipeline error" in text
                                for kind, text in events.messages))
            self.assertEqual(events.finished, [])

    def test_independent_segments_skip_consolidator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120,
                       "merge_segments": False}})
            _ctrl, events = _run(nodes, edges, {"L": str(src)}, configs, root)
            self.assertEqual(events.finished[0][2], 0)
            outputs = events.finished[0][0]
            self.assertIn("G", outputs)
            self.assertNotIn("C", outputs)
            self.assertTrue(any("Independent segments: skipping Consolidate" in text
                                for _kind, text in events.messages))

    def test_independent_segments_build_vrt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes = [("L", LOAD), ("D", DTM)]
            edges = [("L", "D", "point_cloud", "point_cloud")]
            configs = {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                             "max_points_per_part": 120,
                             "merge_segments": False}}
            _ctrl, events = _run(nodes, edges, {"L": str(src)}, configs, root)
            self.assertEqual(events.finished[0][2], 0)
            self.assertIn("D", events.finished[0][0])
            vrts = list((root / "sessions").rglob("*.vrt"))
            self.assertTrue(vrts, "independent segments must publish a VRT")

    def test_minimal_callbacks_full_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120}})
            finished = []
            cb = PipelineCallbacks(on_finished=lambda *args: finished.append(args))
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._run_worker(
                nodes, edges, {"L": str(src)}, cb, str(root / "sessions"),
                configs, 2, None, False,
            )
            self.assertEqual(len(finished), 1)
            self.assertEqual(finished[0][2], 0)

    def test_loader_override_reaches_tiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph({})
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            ctrl._run_worker(
                nodes, edges, {"L": str(root / "other.laz")}, events.callbacks(),
                str(root / "sessions"), configs, 2, None, True,
                {"L": str(src)},
            )
            self.assertEqual(events.finished[0][2], 0)
            self.assertNotIn("blocked_by_source", events.finished[0][4])
            self.assertIn("G", events.finished[0][0])

    def test_product_input_barrier_only_and_override(self) -> None:
        import rasterio
        from rasterio.transform import from_origin

        input_node = "lynceus.nodes.raster.input_raster"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = root / "input.tif"
            with rasterio.open(
                tif, "w", driver="GTiff", width=4, height=4, count=1,
                dtype="float32", crs="EPSG:32621",
                transform=from_origin(0, 4, 1, 1), nodata=-9999.0,
            ) as dst:
                dst.write(np.full((4, 4), 6.0, dtype=np.float32), 1)

            for override in (None, str(tif)):
                ctrl = PipelineController()
                ctrl._begin_run()
                events = Events()
                ctrl._run_worker(
                    [("I", input_node)], [], {}, events.callbacks(),
                    str(root / "sessions"),
                    {"I": {"file_path": str(tif)}},
                    2, None, True,
                    {} if override is None else {"I": override},
                )
                self.assertEqual(events.finished[0][2], 0)
                self.assertIn("I", events.finished[0][0])

    def test_withheld_warning_is_emitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "withheld.laz", withheld=True)
            _ctrl, events = _run(
                [("L", LOAD), ("G", GRID)],
                [("L", "G", "point_cloud", "point_cloud")],
                {"L": str(src)}, {"G": {"resolution": 5.0}}, root)
            self.assertEqual(events.finished[0][2], 0)
            self.assertTrue(any("withheld" in text.lower()
                                for kind, text in events.messages
                                if kind == "warning"))

    def test_geotiff_keys_warning_is_emitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "geokeys.laz", geokeys=True)
            ctrl, events = _run(
                [("L", LOAD), ("G", GRID)],
                [("L", "G", "point_cloud", "point_cloud")],
                {"L": str(src)}, {"G": {"resolution": 5.0}}, root)
            self.assertEqual(events.finished[0][2], 0)
            warnings = [text for kind, text in events.messages if kind == "warning"]
            self.assertTrue(any("legacy GeoTIFF keys" in text for text in warnings),
                            warnings)
            self.assertEqual(ctrl._run_crs_set, {"EPSG:32621"})

    def test_final_results_are_extended(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120}})
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            original = ctrl._run_batch

            def wrapper(*args, **kwargs):
                out, results, failed, tiles, metrics = original(*args, **kwargs)
                if kwargs.get("segment_outputs") is not None:
                    results = list(results) + [
                        {"tile_id": "final", "node": "C", "output": "final"}
                    ]
                return out, results, failed, tiles, metrics

            with mock.patch.object(ctrl, "_run_batch", side_effect=wrapper):
                ctrl._run_worker(
                    nodes, edges, {"L": str(src)}, events.callbacks(),
                    str(root / "sessions"), configs, 2, None, False,
                )
            self.assertEqual(events.finished[0][2], 0)
            self.assertTrue(any(item.get("tile_id") == "final"
                                for item in events.finished[0][1]))

    def test_cancel_before_tiles_returns_without_finished(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "empty.laz", n=0)
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._cancel.set()
            events = Events()
            ctrl._run_worker(
                [("L", LOAD)], [], {"L": str(src)}, events.callbacks(),
                str(root / "sessions"), {}, 2, None, False,
            )
            self.assertEqual(events.finished, [])

    def test_minimal_callbacks_cover_absent_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120,
                       "merge_segments": False}})
            finished = []
            cb = PipelineCallbacks(on_finished=lambda *args: finished.append(args))
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._run_worker(
                nodes, edges, {"L": str(src)}, cb, str(root / "sessions"),
                configs, 2, None, False,
            )
            self.assertEqual(len(finished), 1)
            self.assertEqual(finished[0][2], 0)

    def test_prepare_run_missing_source_sets_idle(self) -> None:
        ctrl = PipelineController()
        prep = ctrl._prepare_run(
            [("L", LOAD)], [], {}, {}, Events().callbacks(),
            None, 2, None, False,
        )
        self.assertIsNone(prep)
        self.assertEqual(ctrl.state, "idle")

    def test_missing_source_and_empty_cloud_minimal_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "empty.laz", n=0)
            for source_paths in ({}, {"L": str(src)}):
                with self.subTest(source_paths=bool(source_paths)):
                    finished = []
                    cb = PipelineCallbacks(
                        on_finished=lambda *args: finished.append(args))
                    ctrl = PipelineController()
                    ctrl._begin_run()
                    ctrl._run_worker(
                        [("L", LOAD)], [], source_paths, cb,
                        str(root / "sessions"), {}, 2, None, False,
                    )
                    self.assertEqual(len(finished), 1)
                    self.assertTrue(finished[0][4].get("blocked_by_source")
                                    or finished[0][4].get("blocked_by_tiles"))

    def test_exception_with_minimal_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _tiny_cloud(root / "tiny.laz")
            nodes, edges, configs = _grid_graph(
                {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}})
            finished = []
            ctrl = PipelineController()
            ctrl._begin_run()
            cb = PipelineCallbacks(on_finished=lambda *args: finished.append(args))
            with mock.patch.object(ctrl, "_run_batch",
                                   side_effect=RuntimeError("boom")):
                ctrl._run_worker(
                    nodes, edges, {"L": str(src)}, cb, str(root / "sessions"),
                    configs, 2, None, False,
                )
            self.assertEqual(finished, [])

    def test_multi_source_minimal_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = _tiny_cloud(root / "one.laz", epsg=32621)
            two = _tiny_cloud(root / "two.laz", epsg=32622)
            nodes = [("L1", LOAD), ("L2", LOAD), ("G1", GRID), ("G2", GRID)]
            edges = [
                ("L1", "G1", "point_cloud", "point_cloud"),
                ("L2", "G2", "point_cloud", "point_cloud"),
            ]
            configs = {
                "L1": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120},
                "L2": {"tile_size_m": 10.0, "buffer_m": 0.0,
                       "max_points_per_part": 120},
                "G1": {"resolution": 5.0},
                "G2": {"resolution": 5.0},
            }
            finished = []
            cb = PipelineCallbacks(on_finished=lambda *args: finished.append(args))
            ctrl = PipelineController()
            ctrl._begin_run()
            ctrl._run_worker(
                nodes, edges, {"L1": str(one), "L2": str(two)}, cb,
                str(root / "sessions"), configs, 2, None, False,
            )
            self.assertEqual(len(finished), 1)
            self.assertEqual(finished[0][2], 0)


class ReuseUnitTests(unittest.TestCase):
    def test_find_reusable_misses_and_consumed(self) -> None:
        ctrl = PipelineController()
        self.assertEqual(ctrl._find_reusable([], set(), "m", "fp"), (None, None))
        candidates = [
            (Path("d0"), {"module": "m", "fp": "fp"}),
            (Path("d1"), {"module": "other", "fp": "fp"}),
            (Path("d2"), {"module": "m", "fp": "fp"}),
        ]
        self.assertEqual(
            ctrl._find_reusable(candidates, {0}, "m", "fp"),
            (Path("d2"), {"module": "m", "fp": "fp"}),
        )
        self.assertEqual(
            ctrl._find_reusable(candidates, {0, 2}, "m", "fp"), (None, None))

        consumed: set[int] = set()
        self.assertEqual(
            ctrl._find_reusable(candidates, consumed, "m", "fp"),
            (Path("d0"), {"module": "m", "fp": "fp"}),
        )
        self.assertEqual(
            ctrl._find_reusable(candidates, consumed, "m", "fp"),
            (Path("d2"), {"module": "m", "fp": "fp"}),
        )

    def test_build_batches_respects_cap_and_oversized_tile(self) -> None:
        ctrl = PipelineController()
        tiles = [
            {"tile_id": "a", "point_count": 4},
            {"tile_id": "b", "point_count": 4},
            {"tile_id": "c", "point_count": 10},
            {"tile_id": "d", "point_count": 1},
        ]
        self.assertEqual(ctrl._build_batches(tiles, 0), [tiles])
        batches = ctrl._build_batches(tiles, 5)
        self.assertEqual([len(batch) for batch in batches], [1, 1, 1, 1])
        self.assertEqual(batches[2][0]["tile_id"], "c")


class TilingLoopInjectionTests(unittest.TestCase):
    def _ctrl(self, modules: dict) -> PipelineController:
        ctrl = PipelineController()
        ctrl._modules = modules
        ctrl._acceleration = None
        ctrl._prov_blueprint = {}
        ctrl._run_memory_budget_bytes = None
        ctrl._run_keep_intermediates = True
        ctrl._tilings = {}
        return ctrl

    def _tiling(self, crs, tiles):
        return SimpleNamespace(
            tiles_generated=tiles, crs=crs, total_points=0,
            flag_counts={}, density_counts={}, source_meta={},
        )

    def test_callbacks_counters_and_tilings(self) -> None:
        events: list[tuple] = []

        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                self.progress = kwargs["progress_callback"]
                self.tile_cb = kwargs["tile_callback"]

            def run(self, cancel_flag=None):
                self.assert_cancel = (
                    callable(cancel_flag) and cancel_flag() is False)
                self.progress(10_000_000, 100_000_000)
                self.tile_cb("t1")
                self.tile_cb("t2")
                return self.tiling

        tiles = [{"tile_id": "t1"}, {"tile_id": "t2"}]
        FakeTiler.tiling = SimpleNamespace(
            tiles_generated=tiles, crs="EPSG:32621", total_points=0,
            flag_counts={}, density_counts={}, source_meta={},
        )
        ctrl = self._ctrl({"L": LOAD})
        cb = PipelineCallbacks(
            on_message=lambda text, kind="info": events.append(
                ("message", text)),
            on_node_status=lambda iid, status: events.append(
                ("status", status)),
            on_tile_count=lambda n: events.append(("tiles", n)),
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "lynceus.processing.controller.LiDARTiler", FakeTiler
        ):
            result = ctrl._run_tiling_loop(
                ["L"], {"L": "src.laz"}, {"L": "fp"}, Path(tmp), {"L": {}},
                "laz", cb,
            )
        self.assertIsNotNone(result)
        self.assertEqual(ctrl._tiles_seen, 2)
        self.assertEqual(ctrl._tilings["L"].crs, "EPSG:32621")
        self.assertEqual(
            [entry[0] for entry in events],
            ["message", "status", "tiles"],
        )
        self.assertEqual(events[-2:], [("status", "done"), ("tiles", 2)])
        self.assertTrue(all(
            tile["src_iid"] == "L" for tile in result[0]))

    def test_intermediate_format_reaches_the_tiler(self) -> None:
        seen: list[str] = []

        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                seen.append(kwargs["output_format"])

            def run(self, cancel_flag=None):
                return self.tiling

        FakeTiler.tiling = self._tiling("EPSG:32621", [])
        ctrl = self._ctrl({"L": LOAD})
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "lynceus.processing.controller.LiDARTiler", FakeTiler
        ):
            ctrl._run_tiling_loop(
                ["L"], {"L": "src.laz"}, {"L": "fp"}, Path(tmp), {"L": {}},
                "las", PipelineCallbacks(),
            )
        self.assertEqual(seen, ["las"])

    def test_cancel_flag_reaches_the_tiler(self) -> None:
        seen: list[bool] = []

        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def run(self, cancel_flag=None):
                seen.append(cancel_flag())
                return self.tiling

        FakeTiler.tiling = self._tiling("EPSG:32621", [])
        ctrl = self._ctrl({"L": LOAD})
        ctrl._cancel.set()
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "lynceus.processing.controller.LiDARTiler", FakeTiler
        ):
            result = ctrl._run_tiling_loop(
                ["L"], {"L": "src.laz"}, {"L": "fp"}, Path(tmp), {"L": {}},
                "laz", PipelineCallbacks(),
            )
        self.assertIsNone(result)
        self.assertEqual(seen, [True])

    def test_missing_source_uses_block_callback(self) -> None:
        ctrl = self._ctrl({})
        finished: list[tuple] = []
        messages: list[str] = []
        cb = PipelineCallbacks(
            on_finished=lambda *args: finished.append(args),
            on_message=lambda text, kind="info": messages.append(text),
        )
        result = ctrl._run_tiling_loop(
            ["L"], {}, {"L": "fp"}, Path("."), {"L": {}}, "laz", cb)
        self.assertIsNone(result)
        self.assertEqual(finished[0][4], {"blocked_by_source": True})
        self.assertIn("No source file set for LiDAR input", messages)

    def test_begin_source_domain_records_intermediate_format(self) -> None:
        ctrl = self._ctrl({"L": LOAD})
        ctrl._run_operator = None
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "x.laz"
            src.write_bytes(b"x")
            with mock.patch.object(
                ctrl, "_choose_intermediate_format", return_value="las"
            ):
                ctrl._begin_source_domain(
                    ["L"], {"L": str(src)}, Path(tmp), PipelineCallbacks())
        self.assertEqual(ctrl._run_intermediate_ext, "las")

    def test_first_crs_comes_from_the_first_source(self) -> None:
        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                self.source = args[0]

            def run(self, cancel_flag=None):
                return SimpleNamespace(
                    tiles_generated=[{"tile_id": self.source}],
                    crs=self.source, total_points=0,
                    flag_counts={}, density_counts={}, source_meta={},
                )

        ctrl = self._ctrl({"A": LOAD, "B": LOAD})
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "lynceus.processing.controller.LiDARTiler", FakeTiler
        ):
            result = ctrl._run_tiling_loop(
                ["A", "B"], {"A": "A", "B": "B"},
                {"A": "fa", "B": "fb"}, Path(tmp), {"A": {}, "B": {}},
                "laz", PipelineCallbacks(),
            )
        self.assertEqual(result[1], "A")
        self.assertEqual(
            [tile["src_iid"] for tile in result[0]], ["A", "B"])


class StrictTilingProgressTests(unittest.TestCase):
    def test_sixty_second_refresh_resets_the_rate(self) -> None:
        class FakeClock:
            def __init__(self) -> None:
                self.now = 0.0

            def __call__(self) -> float:
                value = self.now
                self.now += 31.0
                return value

        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                self.progress = kwargs.get("progress_callback")

            def run(self, cancel_flag=None):
                for p in (0, 1_000_000, 100_000_000, 101_000_000):
                    self.progress(p, 200_000_000)
                return SimpleNamespace(
                    tiles_generated=[], crs=None, total_points=0,
                    flag_counts={}, density_counts={}, source_meta={},
                )

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.laz"
            src.write_bytes(b"x")
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            with mock.patch(
                "lynceus.processing.controller.LiDARTiler", FakeTiler
            ), mock.patch(
                "lynceus.processing.controller.time.monotonic", FakeClock()
            ):
                ctrl._run_worker(
                    [("L", LOAD)], [], {"L": str(src)}, events.callbacks(),
                    str(Path(tmp) / "sessions"),
                    {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}},
                    2, None, False,
                )
        messages = [text for kind, text in events.messages]
        self.assertIn("Tiling... 50% (1.6 M pts/s)", messages)

    def test_patched_tiler_and_clock_are_used(self) -> None:
        used = {"tiler": False}

        class FakeClock:
            def __init__(self) -> None:
                self.now = 0.0

            def __call__(self) -> float:
                value = self.now
                self.now += 31.0
                return value

        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                used["tiler"] = True
                self.progress = kwargs.get("progress_callback")

            def run(self, cancel_flag=None):
                self.progress(10_000_000, 100_000_000)
                self.progress(20_000_000, 100_000_000)
                return SimpleNamespace(
                    tiles_generated=[], crs=None, total_points=0,
                    flag_counts={}, density_counts={}, source_meta={},
                )

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.laz"
            src.write_bytes(b"x")
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            with mock.patch(
                "lynceus.processing.controller.LiDARTiler", FakeTiler
            ), mock.patch(
                "lynceus.processing.controller.time.monotonic", FakeClock()
            ):
                ctrl._run_worker(
                    [("L", LOAD)], [], {"L": str(src)}, events.callbacks(),
                    str(Path(tmp) / "sessions"),
                    {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}},
                    2, None, False,
                )
        messages = [text for kind, text in events.messages]
        self.assertTrue(used["tiler"])
        self.assertIn("Tiling... 10% (0.0 M pts/s)", messages)
        self.assertIn("Tiling... 20% (0.3 M pts/s)", messages)

    def test_thirty_second_window_refreshes_unchanged_percent(self) -> None:
        class FakeClock:
            def __init__(self) -> None:
                self.now = 0.0

            def __call__(self) -> float:
                value = self.now
                self.now += 31.0
                return value

        class FakeTiler:
            def __init__(self, *args, **kwargs) -> None:
                self.progress = kwargs.get("progress_callback")

            def run(self, cancel_flag=None):
                for p in (100_000_000, 100_000_000):
                    self.progress(p, 200_000_000)
                return SimpleNamespace(
                    tiles_generated=[], crs=None, total_points=0,
                    flag_counts={}, density_counts={}, source_meta={},
                )

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.laz"
            src.write_bytes(b"x")
            ctrl = PipelineController()
            ctrl._begin_run()
            events = Events()
            with mock.patch(
                "lynceus.processing.controller.LiDARTiler", FakeTiler
            ), mock.patch(
                "lynceus.processing.controller.time.monotonic", FakeClock()
            ):
                ctrl._run_worker(
                    [("L", LOAD)], [], {"L": str(src)}, events.callbacks(),
                    str(Path(tmp) / "sessions"),
                    {"L": {"tile_size_m": 10.0, "buffer_m": 0.0}},
                    2, None, False,
                )
        messages = [text for kind, text in events.messages]
        self.assertEqual(
            messages.count("Tiling... 50% (0.0 M pts/s)"), 2,
        )


if __name__ == "__main__":
    unittest.main()
