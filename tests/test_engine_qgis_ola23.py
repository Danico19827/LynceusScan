# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for Wave 2 QGIS P1, Wave 3 Engine Stability, and Open Benchmark."""

from __future__ import annotations

import json
import pickle
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree as ET

import numpy as np
from affine import Affine

from lynceus.nodes.ports import (
    _PORT_SPECS,
    PortType,
    ancestor_chain,
    can_connect,
    get_spec,
    is_subtype,
)
from lynceus.plugins.registry import PluginManager, manager, run_file_node_task
from lynceus.processing.controller import PipelineCallbacks, PipelineController
from lynceus.processing.hardware import default_workers
from lynceus.processing.preflight import check_tile_grid_budgets
from lynceus.processing.products import OutputProduct
from lynceus.processing.qgis_project import build_session_project
from lynceus.processing.qml_style import (
    generate_for_file,
    style_categorized_vector_file,
)
from lynceus.processing.raster import write_geotiff
from lynceus.processing.steps import _task_exec


class DeferredPoolAndStabilityTests(unittest.TestCase):
    """Wave 3 controller hardening: deferred pool, error status, bounded cancel, budget."""

    def test_create_pool_is_deferred_when_fast_gate_rejects(self) -> None:
        ctrl = PipelineController()
        finished: list = []
        cb = PipelineCallbacks(
            on_finished=lambda *a: finished.append(a),
            on_message=lambda *a, **kw: None,
            on_node_status=lambda *a: None,
        )
        with mock.patch("lynceus.processing.controller.create_pool") as mock_pool:
            ctrl._begin_run()
            self.assertIsNone(ctrl._pool)
            mock_pool.assert_not_called()
            # Lone loader without file -> blocked by missing-source gate in _prepare_run.
            ctrl._run_worker(
                [("L1", "lynceus.nodes.lidar.source.load_las_laz")],
                [],
                {},
                cb,
                None,
                {},
                2,
                None,
                False,
            )
            mock_pool.assert_not_called()
        self.assertTrue(finished)
        self.assertTrue(finished[0][4].get("blocked_by_source"))

    def test_grid_budget_failure_emits_error_status_and_uses_real_workers(self) -> None:
        ctrl = PipelineController()
        ctrl._modules = {"custom": "custom.nonwindowed.grid"}
        ctrl._run_max_workers = None  # should fall back to default_workers()
        ctrl._run_memory_budget_bytes = 4 * 1024**3
        ctrl._reused_tiles = set()
        ctrl._reused_barriers = set()

        statuses: list[tuple[str, str]] = []
        cb = PipelineCallbacks(
            on_node_status=lambda iid, st: statuses.append((iid, st)),
            on_message=lambda *a, **kw: None,
        )
        tile = {
            "core_x_min": 0.0,
            "core_x_max": 500.0,
            "core_y_min": 0.0,
            "core_y_max": 500.0,
        }
        blocker = [{
            "iid": "custom",
            "node_id": "custom.nonwindowed.grid",
            "windowed_supported": False,
            "message": "Node custom exceeds budget",
        }]
        with mock.patch(
            "lynceus.processing.preflight.check_tile_grid_budgets",
            return_value=blocker,
        ) as mock_check:
            with self.assertRaises(ValueError):
                ctrl._execute_dag(["custom"], [], [tile], {}, cb, {"custom": {}})
        self.assertEqual(statuses, [("custom", "error")])
        kwargs = mock_check.call_args.kwargs
        self.assertEqual(kwargs["workers"], default_workers())
        self.assertEqual(kwargs["budget_bytes"], 4 * 1024**3)

    def test_cancel_cleanup_terminates_hung_pool_after_timeout(self) -> None:
        release = threading.Event()
        calls: list[str] = []

        class _HungPool:
            def close(self) -> None:
                calls.append("close")

            def join(self) -> None:
                calls.append("join")
                if "terminate" not in calls:
                    release.wait(timeout=5.0)

            def terminate(self) -> None:
                calls.append("terminate")
                release.set()

        ctrl = PipelineController()
        ctrl._CANCEL_POOL_JOIN_TIMEOUT = 0.08
        ctrl._pool = _HungPool()
        ctrl._state = "running"
        ctrl.cancel()

        cancelled_cb: list[bool] = []
        cb = PipelineCallbacks(
            on_cancelled=lambda: cancelled_cb.append(True),
            on_message=lambda *a, **kw: None,
        )
        t0 = time.monotonic()
        ctrl._cleanup(cb)
        elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 2.0)
        self.assertIn("close", calls)
        self.assertIn("terminate", calls)
        self.assertEqual(ctrl.state, "idle")
        self.assertIsNone(ctrl._pool)
        self.assertEqual(cancelled_cb, [True])


class PreflightWorkerBudgetTests(unittest.TestCase):
    """check_tile_grid_budgets divides budget_bytes by max(1, workers)."""

    def test_budget_divided_by_workers(self) -> None:
        # 100 m tile at 1 m res -> 101x101 = 10,201 cells * 100 B = ~1.02 MB
        # Total budget = 2 MB: fits 1 worker (2 MB/w), overflows 4 workers (0.5 MB/w).
        caps_fn = lambda _iid, _mid, _cfg: {
            "grid_bytes_per_cell": 100.0,
            "grid_resolution_keys": ("resolution",),
        }
        one_worker = check_tile_grid_budgets(
            [("n1", "custom.grid")],
            {"n1": {"resolution": 1.0}},
            tile_size_m=100.0,
            workers=1,
            budget_bytes=2_000_000,
            node_caps_fn=caps_fn,
        )
        self.assertEqual(one_worker, [])

        four_workers = check_tile_grid_budgets(
            [("n1", "custom.grid")],
            {"n1": {"resolution": 1.0}},
            tile_size_m=100.0,
            workers=4,
            budget_bytes=2_000_000,
            node_caps_fn=caps_fn,
        )
        self.assertEqual(len(four_workers), 1)
        self.assertEqual(four_workers[0]["budget_bytes"], 500_000)


class ExtensionPortsAndVariantDispatchTests(unittest.TestCase):
    """PORT_TYPE_DEFS parent/traits inheritance + spawn-safe extension variant dispatch."""

    def tearDown(self) -> None:
        for key in [k for k in _PORT_SPECS if k.startswith("ola3.")]:
            _PORT_SPECS.pop(key, None)

    def test_port_type_defs_seeds_parent_and_traits(self) -> None:
        ext_src = '''
NODE_ID = "ola3.hyperspectral"
NODE_NAME = "Hyperspectral"
NODE_CATEGORY = "Raster"
INPUTS = ("ola3.hsi",)
OUTPUTS = ("ola3.hsi",)
PORT_TYPE_DEFS = [
    {
        "id": "ola3.hsi",
        "display_name": "Hyperspectral Cube",
        "color": "#aa55ff",
        "parent": "imagery",
        "traits": ("table",),
        "compatible": (),
        "viewer_kind": "raster",
    }
]
'''
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "hsi.py").write_text(ext_src, encoding="utf-8")
            mgr = PluginManager(extensions_dir=tmp)
            mgr.discover()
            spec = get_spec("ola3.hsi")
            self.assertIsNotNone(spec)
            assert spec is not None
            self.assertEqual(spec.parent, "imagery")
            self.assertEqual(spec.traits, ("table",))
            # Nominal chain: ola3.hsi -> imagery -> raster -> data, plus trait table
            self.assertTrue(can_connect("ola3.hsi", PortType.IMAGERY))
            self.assertTrue(can_connect("ola3.hsi", PortType.RASTER))
            self.assertTrue(can_connect("ola3.hsi", PortType.DATA))
            self.assertTrue(can_connect("ola3.hsi", PortType.TABLE))
            self.assertTrue(is_subtype("ola3.hsi", PortType.RASTER))
            self.assertIn("imagery", ancestor_chain("ola3.hsi"))

    def test_extension_variant_routes_through_run_file_node_task(self) -> None:
        family_id = "lynceus.nodes.raster.ops.terrain_derivatives"
        variant_src = f'''
VARIANT_OF = "{family_id}"
VARIANT_KEY = "ola3_ext_var"
VARIANT_LABEL = "Ola3 Ext Variant"

from lynceus.nodes.ports import PortType

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {{
    "barrier_task": "run_ext_variant",
}}

def run_ext_variant(ctx):
    ctx.setdefault("_bounded_notes", []).append("variant-note")
    return {{"ok": True, "tag": ctx.get("tag", "")}}
'''
        with tempfile.TemporaryDirectory() as tmp:
            vpath = Path(tmp, "ext_variant.py")
            vpath.write_text(variant_src, encoding="utf-8")
            manager.ensure_discovered()
            manager._variant(
                "",
                family_id,
                "ola3_ext_var",
                "Ola3 Ext Variant",
                None,
                file_path=str(vpath),
                extension_id="ola3_test",
            )
            try:
                vmod = manager.import_variant(family_id, "ola3_ext_var")
                exec_fn, exec_args = _task_exec(
                    family_id,
                    vmod.run_ext_variant,
                    ({"tag": "hello"},),
                    {"strategy": "ola3_ext_var"},
                )
                self.assertIs(exec_fn, run_file_node_task)
                self.assertEqual(
                    exec_args,
                    (family_id, "run_ext_variant", ({"tag": "hello"},), "ola3_ext_var"),
                )
                # Must be pickleable for Windows multiprocessing 'spawn'.
                restored_fn, restored_args = pickle.loads(
                    pickle.dumps((exec_fn, exec_args))
                )
                out = restored_fn(*restored_args)
                self.assertEqual(out["ok"], True)
                self.assertEqual(out["tag"], "hello")
                self.assertIn("variant-note", out.get("warnings", []))
            finally:
                manager._variants.get(family_id, {}).pop("ola3_ext_var", None)
                manager._variant_modules.pop((family_id, "ola3_ext_var"), None)


class QgisPointCloudAndContourStyleTests(unittest.TestCase):
    """Wave 2 QGIS P1: PointCloud PDAL layers, categorized QML, labeling, contours."""

    def test_point_cloud_export_in_qgz_with_pdal_and_crs(self) -> None:
        import laspy
        from rasterio.crs import CRS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            artifacts = root / "artifacts"
            artifacts.mkdir(parents=True)
            laz = artifacts / "exported_cloud.laz"
            header = laspy.LasHeader(point_format=6, version="1.4")
            header.scales = np.array([0.01, 0.01, 0.01])
            header.offsets = np.array([500_000.0, 6_000_000.0, 0.0])
            header.vlrs.append(
                laspy.VLR(
                    user_id="LASF_Projection",
                    record_id=2112,
                    description="OGC WKT",
                    record_data=CRS.from_epsg(32633).to_wkt().encode("utf-8"),
                )
            )
            rec = laspy.ScaleAwarePointRecord.zeros(
                10,
                point_format=header.point_format,
                scales=header.scales,
                offsets=header.offsets,
            )
            rec.x = np.linspace(500_000.0, 500_050.0, 10)
            rec.y = np.linspace(6_000_000.0, 6_000_050.0, 10)
            rec.z = np.linspace(100.0, 110.0, 10)
            with laspy.open(str(laz), mode="w", header=header) as writer:
                writer.write_points(rec)

            for viewer in ("point_cloud", "point_cloud_3d"):
                with self.subTest(viewer=viewer):
                    res = build_session_project(
                        root,
                        products=[
                            OutputProduct(
                                iid="exp",
                                node_name="Export Point Cloud",
                                name=laz.name,
                                viewer=viewer,
                                path=str(laz),
                                payload_key="file",
                            )
                        ],
                    )
                    assert res is not None
                    with zipfile.ZipFile(res.project) as zf:
                        xml = zf.read("lynceus.qgs").decode("utf-8")
                    tree = ET.fromstring(xml)
                    ml = tree.find(".//maplayer")
                    assert ml is not None
                    self.assertEqual(ml.get("layerType"), "PointCloud")
                    self.assertEqual(ml.get("type"), "pointcloud")
                    prov = ml.find("provider")
                    assert prov is not None
                    self.assertEqual(prov.text, "pdal")
                    ds = ml.find("datasource")
                    assert ds is not None
                    self.assertEqual(ds.text, "./artifacts/exported_cloud.laz")
                    manifest = json.loads(res.manifest.read_text(encoding="utf-8"))
                    self.assertEqual(manifest["counts"]["point_cloud"], 1)
                    self.assertEqual(manifest["crs"], "EPSG:32633")

    def test_categorized_qml_and_labeling_injected_in_qgz(self) -> None:
        from lynceus.nodes.raster.ops.contour_lines import (
            PROCESSING_SPECS as CONTOUR_SPECS,
            barrier_contour_lines,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            artifacts = root / "artifacts"
            artifacts.mkdir(parents=True)
            dtm = artifacts / "dtm_mosaic.tif"
            yy, xx = np.mgrid[0:40, 0:40]
            elev = (100.0 + 0.5 * xx + 0.25 * yy).astype(np.float32)
            write_geotiff(
                dtm,
                elev,
                Affine(1.0, 0.0, 500_000.0, 0.0, -1.0, 6_000_040.0),
                crs="EPSG:32633",
                nodata=-9999.0,
            )
            out = barrier_contour_lines({
                "session_dir": str(artifacts),
                "dtm_mosaic_path": str(dtm),
                "interval_m": 2.0,
                "major_every": 5,
                "simplify_tol_m": 0.1,
                "min_length_m": 1.0,
            })
            gpkg = Path(out["file"])
            qml = gpkg.with_suffix(".qml")
            self.assertTrue(gpkg.is_file())
            self.assertTrue(qml.is_file())

            qml_text = qml.read_text(encoding="utf-8")
            qml_root = ET.fromstring(qml_text)
            renderer = qml_root.find(".//renderer-v2")
            assert renderer is not None
            self.assertEqual(renderer.get("type"), "categorizedSymbol")
            self.assertEqual(renderer.get("attr"), "is_major")
            labeling = qml_root.find(".//labeling")
            self.assertIsNotNone(labeling)
            self.assertIn('fieldName="elevation"', qml_text)

            # Also verify declarative spec via generate_for_file works identically.
            self.assertTrue(
                generate_for_file(str(gpkg), CONTOUR_SPECS["qml"]["contours.gpkg"])
            )

            # Build .qgz and verify <labeling> + labelsEnabled="1" injection.
            res = build_session_project(
                root,
                products=[
                    OutputProduct(
                        iid="c1",
                        node_name="Contour Lines",
                        name=gpkg.name,
                        viewer="vector",
                        path=str(gpkg),
                        payload_key="file",
                    )
                ],
            )
            assert res is not None
            with zipfile.ZipFile(res.project) as zf:
                qgs_xml = zf.read("lynceus.qgs").decode("utf-8")
            tree = ET.fromstring(qgs_xml)
            ml = tree.find(".//maplayer")
            assert ml is not None
            self.assertEqual(ml.get("labelsEnabled"), "1")
            self.assertIsNotNone(ml.find("labeling"))
            self.assertIsNotNone(ml.find("renderer-v2"))
            self.assertEqual(ml.find("renderer-v2").get("type"), "categorizedSymbol")

    def test_simple_categorized_vector_qml_helper(self) -> None:
        import geopandas as gpd
        from shapely.geometry import Point

        with tempfile.TemporaryDirectory() as tmp:
            gpkg = Path(tmp) / "classes.gpkg"
            gdf = gpd.GeoDataFrame(
                {"cat": ["A", "B"], "label": ["One", "Two"]},
                geometry=[Point(0, 0), Point(10, 10)],
                crs="EPSG:32633",
            )
            gdf.to_file(gpkg, driver="GPKG")
            ok = style_categorized_vector_file(
                str(gpkg),
                field="cat",
                categories=[("A", "#ff0000", "Class A"), ("B", "#0000ff", "Class B")],
                name="Test Cats",
                labeling={"field": "label"},
            )
            self.assertTrue(ok)
            qml_xml = gpkg.with_suffix(".qml").read_text(encoding="utf-8")
            root = ET.fromstring(qml_xml)
            self.assertEqual(root.find(".//renderer-v2").get("type"), "categorizedSymbol")
            self.assertEqual(root.find(".//labeling").get("type"), "simple")


@unittest.skipUnless(
    (Path(__file__).resolve().parent.parent / "tools" / "perf" / "public_benchmark.py").is_file(),
    "tools/perf/public_benchmark.py not present in core-only checkout",
)
class PublicBenchmarkSmokeTests(unittest.TestCase):
    """Smoke-test tools/perf/public_benchmark.py on a small synthetic cloud."""

    def test_synthetic_benchmark_produces_md_json_and_rmse(self) -> None:
        from tools.perf.public_benchmark import (
            format_markdown_report,
            generate_synthetic_scene,
            run_benchmark,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            laz, ref_dtm, ref_chm = generate_synthetic_scene(
                root / "scene",
                extent_m=40.0,
                points=4_000,
                resolution_m=2.0,
                seed=7,
            )
            report = run_benchmark(
                laz,
                strategy="csf",
                resolution_m=2.0,
                tile_size_m=40.0,
                buffer_m=5.0,
                workers=1,
                reference_dtm=ref_dtm,
                reference_chm=ref_chm,
                work_dir=root / "run",
            )
            self.assertEqual(report["performance"]["status"], "ok")
            self.assertGreater(report["performance"]["peak_rss_mb"], 0.0)
            self.assertGreater(report["performance"]["elapsed_s"], 0.0)
            self.assertIsNotNone(report["accuracy"]["dtm_vs_reference"])
            self.assertIsNotNone(report["accuracy"]["chm_vs_reference"])
            self.assertIsNotNone(report["accuracy"]["dtm_ground_point_residual"])
            md = format_markdown_report(report)
            self.assertIn("LynceusScan Public Benchmark Report", md)
            self.assertIn("RMSE (m)", md)


if __name__ == "__main__":
    unittest.main()
