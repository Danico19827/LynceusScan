# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""End-to-end regression tests for all 9 audit findings."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin

from lynceus.nodes.lidar.source import file_info
from lynceus.plugins.registry import NodeInfo, NodeLoadError, manager
from lynceus.processing import provenance, qml_style, quality, tiler
from lynceus.processing.controller import PipelineCallbacks, PipelineController
from lynceus.processing.controller_finalize import _finish_run, _save_provenance
from lynceus.processing.controller_reuse import (
    _effective_reuse,
    _rebase_payload,
    summarize_execution_mode,
)
from lynceus.processing.controller_telemetry import _inspect_product_quality
from lynceus.processing.preflight import check_tile_grid_budgets
from lynceus.processing.raster.budget import _admit_grid
from lynceus.processing.steps import (
    _CAPABILITY_CACHE,
    build_dag,
    discover_node_capabilities,
)
from lynceus.ui.runs_model import _session_badge


def _write_l_shaped_las(path: Path) -> None:
    """Create a 40x40 m LAZ/LAS whose occupied footprint covers 3 of 4 quadrants (1,200 m^2 vs 1,600 m^2 bbox)."""
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = np.array([500000.0, 6500000.0, 400.0])
    hdr.scales = np.array([0.001, 0.001, 0.001])
    wkt = rasterio.crs.CRS.from_epsg(32621).to_wkt()
    hdr.add_crs(rasterio.crs.CRS.from_wkt(wkt))

    # Build dense 1 m grid on 3 quadrants of [0..40] x [0..40]:
    # skip quadrant (x in [21..39], y in [21..39]) while spanning extremes [0..40].
    xs, ys, zs, cls = [], [], [], []
    for xi in range(0, 41):
        for yi in range(0, 41):
            if 22 <= xi <= 39 and 22 <= yi <= 39:
                continue
            xs.append(500000.0 + float(xi))
            ys.append(6500000.0 + float(yi))
            zs.append(415.0 + 0.05 * float(yi))
            cls.append(2 if (xi + yi) % 2 == 0 else 5)

    las = laspy.LasData(hdr)
    las.x = np.asarray(xs, dtype=np.float64)
    las.y = np.asarray(ys, dtype=np.float64)
    las.z = np.asarray(zs, dtype=np.float64)
    las.classification = np.asarray(cls, dtype=np.uint8)
    las.return_number = np.ones(len(xs), dtype=np.uint8)
    las.number_of_returns = np.ones(len(xs), dtype=np.uint8)
    las.write(str(path))


def _write_tif(
    path: Path,
    arrays: np.ndarray,
    *,
    left: float = 500000.0,
    top: float = 6500100.0,
    res: float = 1.0,
    crs: str = "EPSG:32621",
    nodata: float = -9999.0,
) -> None:
    if arrays.ndim == 2:
        data = arrays[np.newaxis, ...]
    else:
        data = arrays
    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype="float32",
        crs=crs,
        transform=from_origin(left, top, res, res),
        nodata=nodata,
    ) as dst:
        dst.write(data.astype(np.float32))


def _write_gpkg(path: Path, feature_rows: int) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)"
        )
        conn.execute("CREATE TABLE feats (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute(
            "INSERT INTO gpkg_contents VALUES ('feats', 'features')"
        )
        for i in range(feature_rows):
            conn.execute("INSERT INTO feats (id, val) VALUES (?, ?)", (i + 1, "x"))
        conn.commit()
    finally:
        conn.close()


class Point1And9FileInfoUnitTests(unittest.TestCase):
    """Points 1 & 9: footprint vs bbox area separation, density consistency & metadata units."""

    def test_l_shaped_cloud_exposes_bbox_and_footprint_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            las_path = Path(tmp) / "l_shape.las"
            _write_l_shaped_las(las_path)

            report = file_info._inspect_file(str(las_path))
            spatial = report["spatial_crs"]
            derived = report["derived_metrics"]
            checks = report["qa_qc_checks"]

            self.assertAlmostEqual(derived["bbox_area_m2"], 1600.0, places=2)
            self.assertGreater(derived["coverage_area_m2"], 1000.0)
            self.assertLess(derived["coverage_area_m2"], 1450.0)
            self.assertLess(derived["footprint_fill_ratio"], 0.9)
            self.assertEqual(spatial["bounding_box_source"], "las_header")
            self.assertEqual(spatial["coordinate_units"], "m")
            self.assertIn("scanned_bounding_box", spatial)
            self.assertTrue(checks["header_bounds_match_points"])

            n_pts = report["file_info"]["total_points"]
            expected_density = round(n_pts / derived["coverage_area_m2"], 4)
            self.assertAlmostEqual(
                derived["mean_density_pts_m2"], expected_density, places=2
            )
            self.assertEqual(
                derived["metric_sources"]["mean_density_pts_m2"],
                "hybrid",
            )
            self.assertEqual(
                derived["metric_sources"]["coverage_area_m2"], "point_scan"
            )

            with laspy.open(str(las_path)) as reader:
                src_desc = tiler.describe_source(reader.header)
            self.assertEqual(src_desc["bounding_box_source"], "las_header")
            self.assertEqual(src_desc["coordinate_units"], "m")
            bbox = src_desc["bounding_box"]
            self.assertEqual(bbox["x_min"], src_desc["mins"][0])
            self.assertEqual(bbox["z_max"], src_desc["maxs"][2])


class Point2And3QmlTests(unittest.TestCase):
    """Points 2 & 3: degenerate single-band fallback, 5-band RGB styling & range isolation."""

    def test_flat_and_reflectance_and_multiband_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            # Flat single-band raster with NODATA=-9999 -> padded range, no -9999
            flat_tif = tdir / "flat_custom.tif"
            arr = np.full((10, 10), 1.0, dtype=np.float32)
            arr[0, :] = -9999.0
            _write_tif(flat_tif, arr, nodata=-9999.0)
            self.assertTrue(qml_style.generate_qml(str(flat_tif)))
            flat_qml = flat_tif.with_suffix(".qml").read_text(encoding="utf-8")
            self.assertNotIn("-9999", flat_qml)
            self.assertNotIn('classificationMin="1.0" classificationMax="1.0"', flat_qml)

            # 5-band Sentinel-2 reflectance raster + generic & rgb ramps
            sat_tif = tdir / "satellite_imagery.tif"
            bands = np.stack([
                np.linspace(-0.08, -0.001, 100, dtype=np.float32).reshape(10, 10),
                np.linspace(-0.06, 0.03, 100, dtype=np.float32).reshape(10, 10),
                np.linspace(-0.08, 0.09, 100, dtype=np.float32).reshape(10, 10),
                np.linspace(0.11, 0.58, 100, dtype=np.float32).reshape(10, 10),
                np.full((10, 10), 4.0, dtype=np.float32),
            ])
            bands[:, 0, 0] = -9999.0
            _write_tif(sat_tif, bands, nodata=-9999.0)
            (tdir / "satellite_imagery.bands.json").write_text(
                json.dumps({
                    "bands": [
                        {"index": 1, "name": "blue"},
                        {"index": 2, "name": "green"},
                        {"index": 3, "name": "red"},
                        {"index": 4, "name": "nir"},
                        {"index": 5, "name": "scl"},
                    ]
                }),
                encoding="utf-8",
            )
            for ramp in ("rgb", "generic"):
                sat_tif.with_suffix(".qml").unlink(missing_ok=True)
                self.assertTrue(qml_style.generate_qml(str(sat_tif), ramp))
                sat_qml = sat_tif.with_suffix(".qml").read_text(encoding="utf-8")
                self.assertIn('type="multibandcolor"', sat_qml)
                self.assertIn('redBand="3" greenBand="2" blueBand="1"', sat_qml)
                self.assertNotIn("-9999", sat_qml)

            # DTM and DSM QML isolation
            dtm_tif = tdir / "dtm_mosaic.tif"
            dsm_tif = tdir / "dsm_mosaic.tif"
            _write_tif(dtm_tif, np.linspace(414.3, 427.9, 100, dtype=np.float32).reshape(10, 10))
            _write_tif(dsm_tif, np.linspace(414.3, 462.4, 100, dtype=np.float32).reshape(10, 10))
            self.assertTrue(qml_style.generate_qml(str(dtm_tif), "terrain"))
            self.assertTrue(qml_style.generate_qml(str(dsm_tif), "viridis"))
            dtm_qml = dtm_tif.with_suffix(".qml").read_text(encoding="utf-8")
            dsm_qml = dsm_tif.with_suffix(".qml").read_text(encoding="utf-8")
            self.assertIn('classificationMax="427.899', dtm_qml)
            self.assertNotIn("462.", dtm_qml)
            self.assertIn('classificationMax="462.399', dsm_qml)
            self.assertNotIn("427.", dsm_qml)


class Point4NodeResolutionTests(unittest.TestCase):
    """Point 4: unique short-suffix resolution, no negative cache poisoning, strict build_dag."""

    def test_short_alias_unknown_and_ambiguous_handling(self) -> None:
        manager.discover()
        self.assertEqual(
            manager.resolve_node_id("file_info"),
            "lynceus.nodes.lidar.source.file_info",
        )
        caps_short = discover_node_capabilities("file_info")
        caps_full = discover_node_capabilities("lynceus.nodes.lidar.source.file_info")
        self.assertEqual(caps_short.get("output_globs"), caps_full.get("output_globs"))

        fake_missing = "lynceus.nodes.missing_xyz_node"
        _CAPABILITY_CACHE.pop(fake_missing, None)
        discover_node_capabilities(fake_missing, strict=False)
        self.assertNotIn(fake_missing, _CAPABILITY_CACHE)

        with self.assertRaises(NodeLoadError):
            build_dag([fake_missing], [], [], {})

        # Ambiguous suffix check with temporary fake nodes cleaned up afterwards
        manager._nodes["fake.a.dup_tool"] = NodeInfo(
            node_id="fake.a.dup_tool", name="A", category="Test", description="",
            inputs=(), outputs=(), extension_id="fake", source="extension", file_path="",
        )
        manager._nodes["fake.b.dup_tool"] = NodeInfo(
            node_id="fake.b.dup_tool", name="B", category="Test", description="",
            inputs=(), outputs=(), extension_id="fake", source="extension", file_path="",
        )
        try:
            self.assertIsNone(manager.resolve_node_id("dup_tool"))
            with self.assertRaises(NodeLoadError) as ctx:
                build_dag(["dup_tool"], [], [], {})
            self.assertIn("Ambiguous", str(ctx.exception))
        finally:
            manager._nodes.pop("fake.a.dup_tool", None)
            manager._nodes.pop("fake.b.dup_tool", None)


class Point5PreflightBudgetTests(unittest.TestCase):
    """Point 5: actionable _admit_grid hints & pre-dispatch non-windowed blocker."""

    def test_budget_messages_and_preflight_blocker(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _admit_grid(
                1953 * 1024 * 1024,
                628 * 1024 * 1024,
                "Raster grid for tile t0 at 0.1 m (8,000 x 8,000 cells)",
                node_id="generate_dsm",
                param_name="resolution",
                resolution_m=0.1,
                tile_size_m=800.0,
                workers=4,
            )
        msg = str(ctx.exception)
        self.assertIn("Node generate_dsm", msg)
        self.assertIn("'resolution'", msg)
        self.assertIn("tile_size_m", msg)
        self.assertIn("worker count", msg)
        self.assertIn("per-worker grid budget", msg)

        findings = check_tile_grid_budgets(
            [
                ("dtm", "lynceus.nodes.lidar.terrain.generate_dtm"),
                ("custom", "custom.nonwindowed.grid"),
            ],
            {"dtm": {"resolution": 0.1}, "custom": {"cell_size": 0.1}},
            tile_size_m=800.0,
            workers=4,
            budget_bytes=628 * 1024 * 1024,
            node_caps_fn=lambda iid, mid, cfg: (
                {"grid_bytes_per_cell": 32, "grid_resolution_keys": ("resolution",)}
                if iid == "dtm"
                else {"grid_bytes_per_cell": 32, "grid_resolution_keys": ("cell_size",)}
            ),
        )
        by_iid = {f["iid"]: f for f in findings}
        self.assertTrue(by_iid["dtm"]["windowed_supported"])
        self.assertFalse(by_iid["custom"]["windowed_supported"])

        ctrl = PipelineController()
        ctrl._modules = {"custom": "custom.nonwindowed.grid"}
        ctrl._run_max_workers = 4
        ctrl._run_memory_budget_bytes = 256 * 1024 * 1024
        ctrl._reused_tiles = set()
        ctrl._reused_barriers = set()
        tile = {"core_x_min": 0.0, "core_x_max": 800.0, "core_y_min": 0.0, "core_y_max": 800.0}
        blocker = [{
            "iid": "custom",
            "node_id": "custom.nonwindowed.grid",
            "windowed_supported": False,
            "message": "Node custom.nonwindowed.grid (custom): exceeds budget",
        }]
        with mock.patch(
            "lynceus.processing.preflight.check_tile_grid_budgets",
            return_value=blocker,
        ), mock.patch(
            "lynceus.processing.controller.build_dag"
        ) as mock_build_dag:
            with self.assertRaises(ValueError):
                ctrl._execute_dag(
                    ["custom"], [], [tile], {}, PipelineCallbacks(), {"custom": {}}
                )
            mock_build_dag.assert_not_called()


class Point6CacheExecutionModeTests(unittest.TestCase):
    """Point 6: cache_only / partial_cache / full_recompute surfacing."""

    def test_summarize_finish_and_badge(self) -> None:
        caps_map = {
            "L": {"tile_task": lambda: None, "barrier_task": None},
            "D": {"tile_task": lambda: None, "barrier_task": lambda: None},
        }
        cache_only = summarize_execution_mode(
            ["L", "D"], None, {"L", "D"}, {"D"},
            node_caps=lambda iid, _: caps_map[iid],
            modules={"L": "load", "D": "dtm"},
            tiles_from_cache=True,
        )
        self.assertEqual(cache_only["execution_mode"], "cache_only")
        self.assertEqual(cache_only["computed_nodes"], [])

        partial = summarize_execution_mode(
            ["L", "D"], None, {"L"}, set(),
            node_caps=lambda iid, _: caps_map[iid],
            tiles_from_cache=False,
        )
        self.assertEqual(partial["execution_mode"], "partial_cache")
        self.assertEqual(partial["computed_nodes"], ["D"])

        full = summarize_execution_mode(
            ["L", "D"], None, set(), set(),
            node_caps=lambda iid, _: caps_map[iid],
            tiles_from_cache=False,
        )
        self.assertEqual(full["execution_mode"], "full_recompute")

        msgs = []
        _finish_run(
            False,
            PipelineCallbacks(on_message=lambda t, k="info": msgs.append(t)),
            {}, [], 0, [{"t": 1}],
            {"execution_mode": "cache_only", "reused_nodes": ["L", "D"]},
            [], None, None, lambda o: o,
        )
        self.assertTrue(any("cache_only" in m for m in msgs))

        with tempfile.TemporaryDirectory() as tmp:
            sess = Path(tmp) / "20261123_140033"
            sess.mkdir()
            (sess / "session_meta.json").write_text(
                json.dumps({"pipeline_status": "completed", "execution_mode": "cache_only"}),
                encoding="utf-8",
            )
            self.assertIn("cached", _session_badge(sess))
            (sess / "quality_report.json").write_text(
                json.dumps({"verdict": "PASS", "execution": {"execution_mode": "partial_cache"}}),
                encoding="utf-8",
            )
            self.assertIn("partial cache", _session_badge(sess))
            (sess / "quality_report.json").write_text(
                json.dumps({"verdict": "PASS", "execution": {"execution_mode": "full_recompute"}}),
                encoding="utf-8",
            )
            badge_full = _session_badge(sess)
            self.assertNotIn("cached", badge_full)
            self.assertNotIn("partial cache", badge_full)


class Point7QualityContentCoherenceTests(unittest.TestCase):
    """Point 7: raster/GPKG/JSON semantic content, port coverage, alignment & CHM coherence."""

    def test_valid_and_broken_products(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "artifacts"
            art.mkdir()
            dtm = art / "dtm_mosaic.tif"
            dsm = art / "dsm_mosaic.tif"
            chm = art / "chm_mosaic.tif"
            gpkg = art / "scan_boundary.gpkg"

            dtm_arr = np.full((20, 20), 415.0, dtype=np.float32)
            dsm_arr = np.full((20, 20), 425.0, dtype=np.float32)
            chm_arr = np.full((20, 20), 10.0, dtype=np.float32)
            _write_tif(dtm, dtm_arr)
            _write_tif(dsm, dsm_arr)
            _write_tif(chm, chm_arr)
            _write_gpkg(gpkg, feature_rows=1)

            modules = {
                "dtm": "lynceus.nodes.lidar.terrain.generate_dtm",
                "dsm": "lynceus.nodes.lidar.terrain.generate_dsm",
                "chm": "lynceus.nodes.lidar.terrain.generate_chm",
                "vec": "lynceus.nodes.lidar.analysis.scan_boundary",
            }
            outputs = {
                "dtm": {"file": str(dtm)},
                "dsm": {"file": str(dsm)},
                "chm": {"file": str(chm)},
                "vec": {"file": str(gpkg)},
            }
            iids = ["dtm", "dsm", "chm", "vec"]
            audit = _inspect_product_quality(
                iids,
                outputs,
                {"chm": {"smooth_sigma": 0.0}},
                modules,
                lambda iid, _: discover_node_capabilities(modules[iid]),
                artifacts_dir=art,
            )
            self.assertEqual(audit["content_empty_products"], [])
            self.assertEqual(audit["declared_ports"]["missing"], [])
            self.assertTrue(audit["surface_alignment"]["aligned"])
            self.assertTrue(audit["chm_coherence"]["coherent"])

            checks = {
                "failed_tasks": 0,
                "expected_products": iids,
                "written_products": iids,
                "crs_list": ["EPSG:32621"],
                "empty_products": [],
                "traced_inputs": True,
                **audit,
            }
            ev, verdict = quality.evaluate(quality.DEFAULT_SPEC, checks)
            self.assertEqual(verdict, quality.VERDICT_PASS)
            self.assertEqual(ev["chm_coherence"]["result"], "pass")

            # Now test corrupt products: all-nodata CHM, empty gpkg, diverged CHM, missing port
            bad_chm = art / "bad_chm.tif"
            _write_tif(bad_chm, np.full((20, 20), 25.0, dtype=np.float32))
            bad_gpkg = art / "empty.gpkg"
            _write_gpkg(bad_gpkg, feature_rows=0)
            empty_raster = art / "nodata_dtm.tif"
            _write_tif(empty_raster, np.full((20, 20), -9999.0, dtype=np.float32))
            bad_audit = _inspect_product_quality(
                iids,
                {
                    "dtm": {"file": str(empty_raster)},
                    "dsm": {"file": str(dsm)},
                    "chm": {"file": str(bad_chm)},
                    "vec": {"file": str(bad_gpkg)},
                },
                {"chm": {"smooth_sigma": 0.5}},
                modules,
                lambda iid, _: discover_node_capabilities(modules[iid]),
                artifacts_dir=art,
            )
            self.assertIn("nodata_dtm.tif", bad_audit["content_empty_products"])
            self.assertIn("empty.gpkg", bad_audit["content_empty_products"])
            self.assertFalse(bad_audit["chm_coherence"]["coherent"])

            _, bad_verdict = quality.evaluate(
                quality.DEFAULT_SPEC,
                {
                    "failed_tasks": 0,
                    "expected_products": iids,
                    "written_products": iids,
                    "crs_list": ["EPSG:32621"],
                    "empty_products": [],
                    "traced_inputs": True,
                    **bad_audit,
                },
            )
            self.assertEqual(bad_verdict, quality.VERDICT_FAIL)


class Point8ProvenanceNormalizationTests(unittest.TestCase):
    """Point 8: POSIX/session-relative provenance & legacy absolute reuse backward compat."""

    def test_normalization_and_legacy_rebase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess = root / "yuto" / "20261123_140033"
            arts = sess / "artifacts"
            arts.mkdir(parents=True)
            prod = arts / "dtm_mosaic.tif"
            prod.write_bytes(b"tif")
            tiles_dir = root / "yuto" / "cache" / "tiles" / "abcd"
            tiles_dir.mkdir(parents=True)
            tile_file = tiles_dir / "t0.laz"

            _save_provenance(
                sess,
                {"L": "fp1"},
                tiles_dir,
                {"L": "fp1", "D": "fp2"},
                ["D"],
                [{"tile_id": "t0", "file": str(tile_file)}],
                node_outputs={"D": {"file": str(prod)}},
                configs={},
                artifacts_root=lambda s: s / "artifacts",
                provenance_path=lambda s: s / "provenance.json",
                provenance_node_entry=lambda iid, *a, **k: {
                    "module": "lynceus.nodes.lidar.terrain.generate_dtm",
                    "fp": "fp2",
                    "files": ["dtm_mosaic.tif"],
                    "output": {"file": str(prod)},
                },
            )
            saved = json.loads((sess / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["tiles_dir"], "cache/tiles/abcd")
            self.assertEqual(saved["tiles"][0]["file"], "cache/tiles/abcd/t0.laz")
            self.assertEqual(saved["nodes"]["D"]["output"]["file"], "artifacts/dtm_mosaic.tif")

            # Blueprint keeps full POSIX path, build_provenance strips user home dir to basename
            bp = provenance.session_blueprint(
                sess, [{"iid": "L", "file": r"C:\Users\nicco\Downloads\scan.laz"}]
            )
            self.assertEqual(bp["sources"][0]["file"], "C:/Users/nicco/Downloads/scan.laz")
            doc = provenance.build_provenance({"provenance": bp, "node_iid": "D", "node_fps": {"D": "fp2"}})
            self.assertEqual(doc["sources"][0]["file"], "scan.laz")

            # _rebase_payload & _effective_reuse handle BOTH relative & legacy absolute paths
            new_arts = root / "yuto" / "20261123_150000" / "artifacts"
            rebased_rel = _rebase_payload({"file": "artifacts/dtm_mosaic.tif"}, sess, new_arts)
            rebased_abs = _rebase_payload({"file": str(prod)}, sess, new_arts)
            self.assertEqual(rebased_rel["file"], str(new_arts / "dtm_mosaic.tif"))
            self.assertEqual(rebased_abs["file"], str(new_arts / "dtm_mosaic.tif"))

            matched = {
                "D": (
                    sess,
                    {
                        "files": ["dtm_mosaic.tif"],
                        "output": {"file": "artifacts/dtm_mosaic.tif"},
                    },
                )
            }
            _, barriers = _effective_reuse(
                ["D"],
                [],
                matched,
                {},
                node_caps=lambda *_: {"barrier_task": True, "tile_task": False},
            )
            self.assertEqual(barriers, {"D"})


if __name__ == "__main__":
    unittest.main()
