# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Verification tests for Sprint 0 (Release Readiness & Trust Gate)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from affine import Affine
from shapely.geometry import LineString

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lynceus import __version__ as APP_VERSION
from lynceus import cli
from lynceus import project as project_io
from lynceus.nodes.raster.ops.contour_lines import _merge_window_contours
from lynceus.plugins import terms
from lynceus.plugins.manifest import ManifestError
from lynceus.plugins.registry import PluginManager
from lynceus.plugins.theme import theme_manager
from lynceus.processing.controller_reuse import (
    _link_or_copy_file,
    _node_fingerprints,
)
from lynceus.processing.qgis_project import _datasource, _sniff_csv_delimiter
from lynceus.processing.raster_io import merge_geotiffs, write_geotiff
from lynceus.ui.theming import apply_theme, build_stylesheet, qss_template

ROOT = Path(__file__).resolve().parent.parent


class SecurityAndTermsTests(unittest.TestCase):
    def test_materialize_zip_rejects_zip_slip_and_unsafe_pack_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slip_pkg = root / "slip.lxpkg"
            with zipfile.ZipFile(slip_pkg, "w") as zf:
                zf.writestr(
                    "manifest.json",
                    json.dumps({"id": "safe_pack", "version": "1.0.0"}),
                )
                zf.writestr("../evil.txt", "pwn")
            with self.assertRaises(ManifestError):
                PluginManager._materialize_zip(slip_pkg)

            bad_id_pkg = root / "bad_id.lxpkg"
            with zipfile.ZipFile(bad_id_pkg, "w") as zf:
                zf.writestr(
                    "manifest.json",
                    json.dumps({"id": "../../evil", "version": "1.0.0"}),
                )
            with self.assertRaises(ManifestError):
                PluginManager._materialize_zip(bad_id_pkg)

    def test_discover_clears_variants_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pm = PluginManager(extensions_dir=Path(tmp))
            pm._variants["fake.family"] = {"k": {"key": "k"}}
            pm._variant_modules[("fake.family", "k")] = object()
            pm.discover()
            self.assertNotIn("fake.family", pm._variants)
            self.assertEqual(pm._variant_modules, {})

    def test_terms_v6_gplv3_outputs_compliant_and_no_dead_commercial_ref(self) -> None:
        self.assertEqual(terms.TERMS_VERSION, "v6")
        for text in (terms.TERMS_TEXT_ES, terms.TERMS_TEXT_EN):
            self.assertNotIn("LICENSE-COMMERCIAL.md", text)
            self.assertNotIn("7(b)-(c)", text)

    def test_cli_accept_terms_and_bootstrap_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_appdata = os.environ.get("APPDATA")
            os.environ["APPDATA"] = str(Path(tmp) / "appdata")
            try:
                from lynceus.plugins.store import ConsentStore

                store = ConsentStore()
                self.assertFalse(
                    store.terms_accepted(terms.TERMS_VERSION, terms.terms_blob())
                )
                self.assertIsNotNone(cli._check_terms(store, accept=False))
                self.assertIsNone(cli._check_terms(store, accept=True))
                self.assertTrue(
                    store.terms_accepted(terms.TERMS_VERSION, terms.terms_blob())
                )
            finally:
                if old_appdata is None:
                    os.environ.pop("APPDATA", None)
                else:
                    os.environ["APPDATA"] = old_appdata


class LegacyMigrationAndTemplatesTests(unittest.TestCase):
    def test_load_project_migrates_legacy_ports_and_retired_strategies(self) -> None:
        doc = {
            "format": project_io.PROJECT_FORMAT,
            "version": project_io.PROJECT_VERSION,
            "nodes": [
                {
                    "id": "lynceus.nodes.raster.input_raster",
                    "iid": "r1",
                    "x": 0,
                    "y": 0,
                    "config": {"pipeline": {"strategy": "chm"}},
                },
                {
                    "id": "lynceus.nodes.flow.consolidate",
                    "iid": "c1",
                    "x": 200,
                    "y": 0,
                    "config": {"pipeline": {"strategy": "grid_metrics"}},
                },
            ],
            "edges": [
                {
                    "src": "r1",
                    "dst": "c1",
                    "src_out": 0,
                    "dst_in": 0,
                    "out_type": "chm_mosaic",
                    "in_type": "grid_metrics",
                }
            ],
        }
        with tempfile.NamedTemporaryFile(
            suffix=".lynx", mode="w", encoding="utf-8", delete=False
        ) as fh:
            json.dump(doc, fh)
            path = Path(fh.name)
        self.addCleanup(path.unlink, missing_ok=True)

        loaded = project_io.load_project(path)
        r_pipe = loaded["nodes"][0]["config"]["pipeline"]
        c_pipe = loaded["nodes"][1]["config"]["pipeline"]
        self.assertNotIn("strategy", r_pipe)
        self.assertEqual(r_pipe["style_preset"], "chm")
        self.assertNotIn("strategy", c_pipe)
        self.assertEqual(loaded["edges"][0]["out_type"], "raster")
        self.assertEqual(loaded["edges"][0]["in_type"], "vector")

    def test_all_bundled_templates_validate_clean_in_cli(self) -> None:
        templates = sorted((ROOT / "templates").glob("*.lynx"))
        self.assertGreaterEqual(len(templates), 9)
        legacy_ports = {"chm_mosaic", "dtm_mosaic", "dsm_mosaic", "grid_metrics"}
        for tpl in templates:
            doc = json.loads(tpl.read_text(encoding="utf-8"))
            for edge in doc.get("edges", []):
                self.assertNotIn(edge.get("out_type"), legacy_ports, tpl.name)
                self.assertNotIn(edge.get("in_type"), legacy_ports, tpl.name)
            has_ext_nodes = any(
                not str(n.get("type", "")).startswith("lynceus.")
                for n in doc.get("nodes", [])
            )
            if has_ext_nodes and not (ROOT / "extensions" / "nodes").is_dir():
                continue
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["validate", str(tpl)])
            report = json.loads(out.getvalue())
            self.assertEqual(report["errors"], [], f"{tpl.name}: {report}")
            self.assertIn(code, (cli.EXIT_OK, cli.EXIT_BLOCKED), tpl.name)


class CacheReuseDeterminismTests(unittest.TestCase):
    def test_node_fingerprints_include_version_and_edge_order_invariance(self) -> None:
        nodes = ["a", "b", "c"]
        modules = {
            "a": "lynceus.nodes.lidar.source.load_las_laz",
            "b": "lynceus.nodes.lidar.terrain.classify_ground",
            "c": "lynceus.nodes.lidar.terrain.generate_chm",
        }
        edges_1 = [
            ("a", "c", "raster", "raster"),
            ("b", "c", "raster", "raster"),
        ]
        edges_2 = list(reversed(edges_1))
        from lynceus.plugins.registry import manager

        fp1 = _node_fingerprints(
            nodes, edges_1, {}, {"a": "fp_a"},
            modules=modules, registry=manager, operator=None,
        )
        fp2 = _node_fingerprints(
            nodes, edges_2, {}, {"a": "fp_a"},
            modules=modules, registry=manager, operator=None,
        )
        self.assertEqual(fp1["c"], fp2["c"])

        with mock.patch("lynceus.__version__", f"{APP_VERSION}-next"):
            fp_bumped = _node_fingerprints(
                nodes, edges_1, {}, {"a": "fp_a"},
                modules=modules, registry=manager, operator=None,
            )
        self.assertNotEqual(fp1["c"], fp_bumped["c"])

    def test_link_or_copy_uses_streaming_copyfile_on_cross_device(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.bin"
            dst = Path(tmp) / "dst.bin"
            src.write_bytes(b"hello")
            with mock.patch("os.link", side_effect=OSError("EXDEV")), mock.patch(
                "shutil.copyfile"
            ) as copy_mock:
                ok = _link_or_copy_file(src, dst)
            self.assertTrue(ok)
            copy_mock.assert_called_once_with(str(src), str(dst))


class QgisInteroperabilityTests(unittest.TestCase):
    def test_csv_delimiter_sniff_and_datasource(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_semi = Path(tmp) / "semi.csv"
            p_semi.write_text("id;area_ha;mean\n1;2.5;10\n", encoding="utf-8")
            self.assertEqual(_sniff_csv_delimiter(p_semi), ";")
            ds = _datasource("artifacts/semi.csv", "table", delimiter=";")
            self.assertIn("delimiter=%3B", ds)

    def test_merge_geotiffs_does_not_fabricate_epsg4326(self) -> None:
        import rasterio

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t1 = root / "t1.tif"
            out = root / "out.tif"
            tr = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 6000000.0)
            arr = np.ones((16, 16), dtype=np.float32)
            write_geotiff(t1, arr, tr, crs=None)
            merge_geotiffs([t1], None, out)
            with rasterio.open(out) as ds:
                self.assertIsNone(ds.crs)

    def test_write_geotiff_creates_tiles_and_overviews_for_large_rasters(self) -> None:
        import rasterio

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "big.tif"
            tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 600.0)
            arr = np.arange(600 * 600, dtype=np.float32).reshape(600, 600)
            write_geotiff(out, arr, tr, crs="EPSG:32720")
            with rasterio.open(out) as ds:
                self.assertTrue(ds.profile.get("tiled"))
                self.assertTrue(ds.overviews(1))

    def test_merge_window_contours_joins_contiguous_segments(self) -> None:
        l1 = LineString([(0.0, 0.0), (1.0, 0.0)])
        l2 = LineString([(1.0, 0.0), (2.0, 0.0)])
        elevs, majors, lengths, geoms = _merge_window_contours(
            [10.0, 10.0], [1, 1], [l1, l2], min_length_m=0.5
        )
        self.assertEqual(len(geoms), 1)
        self.assertAlmostEqual(lengths[0], 2.0)
        self.assertEqual(elevs, [10.0])
        self.assertEqual(majors, [1])


class UxQuickWinsTests(unittest.TestCase):
    def test_selection_color_adapts_to_bright_accent(self) -> None:
        mono = theme_manager.palette("mono")
        css = build_stylesheet(qss_template(), mono)
        self.assertIn("selection-color: #0b0e14", css)

    def test_light_theme_updates_canvas_grid_colors(self) -> None:
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.nodes import canvas as canvas_mod

        QApplication.instance() or QApplication([])
        try:
            apply_theme("light")
            self.assertGreater(canvas_mod.DOT_MINOR_COLOR.lightnessF(), 0.5)
        finally:
            apply_theme("default")

    def test_preferences_dialog_exposes_preflight_checkbox(self) -> None:
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.preferences_dialog import PreferencesDialog

        QApplication.instance() or QApplication([])
        dlg = PreferencesDialog()
        try:
            general = dlg._pages[0][1]
            self.assertTrue(hasattr(general, "show_preflight"))
        finally:
            dlg.deleteLater()


if __name__ == "__main__":
    unittest.main()
