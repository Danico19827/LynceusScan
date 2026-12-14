# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for extension node library hierarchy, bugfixes, and optimizations."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from affine import Affine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lynceus.processing.raster import write_geotiff
from lynceus.ui.node_library import (
    SUBGROUP_ORDER,
    _subcategory_sort_key,
    parse_hierarchy_path,
)

LANGS = ("es", "ru", "it", "pt-BR", "zh", "hi", "ar", "fr", "bn")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ast_node_meta(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            out[node.targets[0].id] = node.value.value
    return out


class ExtensionHierarchyTests(unittest.TestCase):
    def test_forestry_nodes_under_geospatial_forestry(self) -> None:
        forestry_dir = ROOT / "extensions" / "nodes" / "forestry"
        files = sorted(p for p in forestry_dir.glob("*.py") if p.name != "__init__.py")
        self.assertEqual(len(files), 5)
        for path in files:
            meta = _ast_node_meta(path)
            self.assertEqual(meta.get("NODE_CATEGORY"), "Geospatial/Forestry", path.name)
            self.assertNotIn("NODE_SUBCATEGORY", meta, path.name)
            self.assertEqual(
                parse_hierarchy_path(meta["NODE_CATEGORY"], ""),
                ("Geospatial", "Forestry"),
            )

    def test_openmeteo_under_geospatial_weather_and_optional_input(self) -> None:
        path = ROOT / "extensions" / "nodes" / "openmeteo" / "openmeteo_query.py"
        meta = _ast_node_meta(path)
        self.assertEqual(meta.get("NODE_CATEGORY"), "Geospatial/Weather")
        self.assertEqual(meta.get("NODE_FOLDER"), "openmeteo")
        self.assertEqual(
            parse_hierarchy_path(meta["NODE_CATEGORY"], ""),
            ("Geospatial", "Weather"),
        )
        mod = _load_module(path, "openmeteo_meta_test")
        self.assertEqual(len(mod.INPUTS), 1)
        self.assertFalse(mod.INPUTS[0].required)

    def test_demo_nodes_have_subcategories_under_image(self) -> None:
        expected = {
            "demo_input_image.py": ("Image", "Input"),
            "demo_image_blend.py": ("Image", "Transform"),
            "demo_image_filter.py": ("Image", "Transform"),
            "demo_image_resize.py": ("Image", "Transform"),
            "demo_image_histogram.py": ("Image", "Analysis"),
        }
        demo_dir = ROOT / "extensions" / "nodes" / "demo"
        for filename, (cat, sub) in expected.items():
            meta = _ast_node_meta(demo_dir / filename)
            self.assertEqual(meta.get("NODE_CATEGORY"), cat, filename)
            self.assertEqual(meta.get("NODE_SUBCATEGORY"), sub, filename)
            self.assertEqual(parse_hierarchy_path(cat, sub), (cat, sub))

    def test_subgroup_order_and_locale_translations(self) -> None:
        geospatial_subgroups = ["Weather", "Vector", "Forestry", "LiDAR", "Raster", "Imagery"]
        ordered = sorted(geospatial_subgroups, key=_subcategory_sort_key)
        self.assertEqual(
            ordered, ["LiDAR", "Imagery", "Raster", "Vector", "Forestry", "Weather"]
        )
        self.assertIn("Forestry", SUBGROUP_ORDER)
        self.assertIn("Weather", SUBGROUP_ORDER)

        locales_dir = ROOT / "extensions" / "locales"
        for lang in LANGS:
            data = json.loads((locales_dir / lang / f"{lang}.json").read_text(encoding="utf-8"))
            cat = data[lang]
            for key in ("Forestry", "Weather"):
                self.assertIn(key, cat, f"{lang} missing {key}")
                self.assertNotEqual(cat[key], key, f"{lang} untranslated {key}")


class ForestryOptimizationTests(unittest.TestCase):
    def test_treetops_roi_parity_and_memory_guard(self) -> None:
        import geopandas as gpd
        from scipy.ndimage import maximum_filter

        mod = _load_module(
            ROOT / "extensions" / "nodes" / "forestry" / "treetops.py",
            "treetops_opt_test",
        )
        self.assertEqual(mod.PROCESSING_SPECS.get("memory_factor"), 28)

        chm = np.full((32, 32), 1.0, dtype=np.float32)
        # Border corner peak + two distinct height-band interior peaks
        chm[0, 0] = 6.5
        chm[10, 12] = 11.2
        chm[24, 25] = 21.4

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm_path = root / "chm.tif"
            write_geotiff(
                chm_path,
                chm,
                Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000032.0),
                crs="EPSG:32621",
                nodata=-9999.0,
            )

            with self.assertRaises(ValueError):
                mod.barrier_treetops(
                    {
                        "session_dir": str(root / "oom"),
                        "chm_mosaic_path": str(chm_path),
                        "_raster_grid_memory_budget_bytes": 1,
                    }
                )

            payload = mod.barrier_treetops(
                {
                    "session_dir": str(root / "ok"),
                    "chm_mosaic_path": str(chm_path),
                    "min_height_m": 2.0,
                    "crown_factor": 0.6,
                    "smooth_sigma": 0.0,
                }
            )
            tops = gpd.read_file(payload["file"])
            self.assertEqual(len(tops), 3)
            self.assertEqual(sorted(tops["height_m"].tolist()), [6.5, 11.2, 21.4])

            # Cross-check pixel coords against naive full-grid maximum_filter
            res = 1.0
            maxima = np.zeros_like(chm, dtype=bool)
            lo = 2.0
            while lo <= float(chm.max()):
                hi = lo + 2.0
                in_band = (chm >= lo) & (chm < hi)
                if in_band.any():
                    win = max(3, int(round(0.6 * hi / res)) | 1)
                    maxima |= in_band & (maximum_filter(chm, size=win) <= chm + 1e-6)
                lo = hi
            self.assertEqual(int(maxima.sum()), len(tops))

    def test_crown_delineation_crs_reproj_and_lut_guard(self) -> None:
        import geopandas as gpd
        from shapely.geometry import Point

        mod = _load_module(
            ROOT / "extensions" / "nodes" / "forestry" / "crown_delineation.py",
            "crowns_opt_test",
        )
        self.assertEqual(mod.PROCESSING_SPECS.get("memory_factor"), 32)

        chm = np.full((24, 24), 1.0, dtype=np.float32)
        yy, xx = np.mgrid[0:24, 0:24]
        crown = np.maximum(0.0, 18.0 - 1.5 * np.hypot(yy - 12, xx - 12))
        chm = np.maximum(chm, crown).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm_path = root / "chm.tif"
            transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 500024.0)
            write_geotiff(chm_path, chm, transform, crs="EPSG:32621", nodata=-9999.0)

            seed_utm = Point(500012.5, 500024.0 - 12.5)
            tops_wgs84 = gpd.GeoDataFrame(
                [{"tree_id": 1, "height_m": 18.0}],
                geometry=[seed_utm],
                crs="EPSG:32621",
            ).to_crs("EPSG:4326")
            tops_path = root / "tops_wgs84.gpkg"
            tops_wgs84.to_file(tops_path, driver="GPKG")

            with self.assertRaises(ValueError):
                mod.barrier_crown_delineation(
                    {
                        "session_dir": str(root / "oom"),
                        "chm_mosaic_path": str(chm_path),
                        "vector_path": str(tops_path),
                        "_raster_grid_memory_budget_bytes": 1,
                    }
                )

            payload = mod.barrier_crown_delineation(
                {
                    "session_dir": str(root / "ok"),
                    "chm_mosaic_path": str(chm_path),
                    "vector_path": str(tops_path),
                    "min_height_m": 2.0,
                    "smooth_sigma": 0.0,
                    "exclusion": 0.3,
                    "simplify_tolerance": 0.0,
                }
            )
            crowns = gpd.read_file(payload["file"])
            self.assertEqual(len(crowns), 1)
            self.assertGreater(float(crowns.iloc[0]["crown_area_m2"]), 20.0)

    def test_canopy_gaps_prefilter_and_memory_guard(self) -> None:
        import geopandas as gpd

        mod = _load_module(
            ROOT / "extensions" / "nodes" / "forestry" / "canopy_gaps.py",
            "gaps_opt_test",
        )
        self.assertEqual(mod.PROCESSING_SPECS.get("memory_factor"), 24)

        chm = np.full((20, 20), 12.0, dtype=np.float32)
        chm[2:6, 2:6] = 0.5  # 16 m2 true gap
        chm[15, 15:17] = 0.5  # 2 m2 micro-gap (filtered out by min_gap_area_m2=10)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm_path = root / "chm.tif"
            write_geotiff(
                chm_path,
                chm,
                Affine(1.0, 0.0, 0.0, 0.0, -1.0, 20.0),
                crs="EPSG:32621",
                nodata=-9999.0,
            )

            with self.assertRaises(ValueError):
                mod.barrier_canopy_gaps(
                    {
                        "session_dir": str(root / "oom"),
                        "chm_mosaic_path": str(chm_path),
                        "_raster_grid_memory_budget_bytes": 1,
                    }
                )

            payload = mod.barrier_canopy_gaps(
                {
                    "session_dir": str(root / "ok"),
                    "chm_mosaic_path": str(chm_path),
                    "height_threshold": 2.0,
                    "min_gap_area_m2": 10.0,
                    "simplify_tolerance": 0.0,
                }
            )
            gaps = gpd.read_file(payload["file"])
            self.assertEqual(len(gaps), 1)
            self.assertAlmostEqual(float(gaps.iloc[0]["area_m2"]), 16.0, places=1)

    def test_height_strata_windowed_streaming_across_chunk_seam(self) -> None:
        import rasterio

        mod = _load_module(
            ROOT / "extensions" / "nodes" / "forestry" / "height_strata.py",
            "strata_opt_test",
        )
        # 2200 rows crosses the 2048-row streaming boundary
        chm = np.full((2200, 16), 0.25, dtype=np.float32)  # stratum 0: ground
        chm[2040:2060, :] = 15.0  # stratum 4: upper_canopy spanning the seam
        chm[2100:2110, :] = -9999.0  # nodata

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm_path = root / "chm.tif"
            write_geotiff(
                chm_path,
                chm,
                Affine(1.0, 0.0, 0.0, 0.0, -1.0, 2200.0),
                crs="EPSG:32621",
                nodata=-9999.0,
            )
            payload = mod.barrier_height_strata(
                {"session_dir": str(root / "out"), "chm_mosaic_path": str(chm_path)}
            )
            with rasterio.open(payload["file"]) as dst:
                out_arr = dst.read(1)
            self.assertTrue(np.all(out_arr[2040:2060, :] == 4))
            self.assertTrue(np.all(out_arr[2100:2110, :] == mod.STRATA_NODATA))
            self.assertTrue(np.all(out_arr[0:100, :] == 0))
            with open(payload["stats_csv"], encoding="utf-8") as fh:
                rows = {r["stratum"]: int(r["pixels"]) for r in csv.DictReader(fh)}
            self.assertEqual(rows["upper_canopy"], 20 * 16)
            self.assertEqual(rows["ground"], (2200 - 30) * 16)
            self.assertEqual(rows["total"], (2200 - 10) * 16)

    def test_aba_chm_cell_metrics_window_arg_and_legacy_fallback(self) -> None:
        mod = _load_module(
            ROOT / "extensions" / "nodes" / "forestry" / "area_based.py",
            "aba_opt_test",
        )
        vals = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float64)
        base_ctx = {
            "canopy_threshold": 2.0,
            "lai_k": 0.5,
            "lai_max": 8.0,
            "needs_rumple": False,
            "rumple_gx": None,
            "rumple_gy": None,
            "chm_percentiles": [50],
            "window": (0.0, 0.0, 10.0, 10.0),
        }
        s1, p1, sat1 = mod._chm_cell_metrics(vals, True, base_ctx)
        s2, p2, sat2 = mod._chm_cell_metrics(
            vals, True, base_ctx, window=(0.0, 0.0, 10.0, 10.0)
        )
        self.assertEqual(s1, s2)
        self.assertEqual(p1, p2)
        self.assertEqual(sat1, sat2)


class OpenMeteoFixesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module(
            ROOT / "extensions" / "nodes" / "openmeteo" / "openmeteo_query.py",
            "openmeteo_fix_test",
        )

    def test_projected_las_reprojects_to_wgs84(self) -> None:
        import laspy
        from pyproj import CRS, Transformer

        with tempfile.TemporaryDirectory() as tmp:
            las_path = Path(tmp) / "utm.laz"
            header = laspy.LasHeader(point_format=6, version="1.4")
            header.add_crs(CRS.from_epsg(32621))
            header.scales = np.array([0.01, 0.01, 0.01])
            header.offsets = np.array([500000.0, 4000000.0, 0.0])
            las = laspy.LasData(header)
            las.x = np.array([500000.0, 500100.0])
            las.y = np.array([4000000.0, 4000100.0])
            las.z = np.array([10.0, 20.0])
            las.write(str(las_path))

            resolved = self.mod._resolve_las_lat_lon(las_path)
            self.assertIsNotNone(resolved)
            lat, lon = resolved
            exp_lon, exp_lat = Transformer.from_crs(
                "EPSG:32621", "EPSG:4326", always_xy=True
            ).transform(500050.0, 4000050.0)
            self.assertAlmostEqual(lat, exp_lat, places=4)
            self.assertAlmostEqual(lon, exp_lon, places=4)

    def test_geographic_las_lat_lon_order_fixed(self) -> None:
        import laspy

        with tempfile.TemporaryDirectory() as tmp:
            las_path = Path(tmp) / "geo.las"
            header = laspy.LasHeader(point_format=0, version="1.2")
            header.scales = np.array([1e-5, 1e-5, 0.01])
            header.offsets = np.array([-58.0, -34.0, 0.0])
            las = laspy.LasData(header)
            las.x = np.array([-58.5, -58.3])  # longitude
            las.y = np.array([-34.5, -34.3])  # latitude
            las.z = np.array([5.0, 6.0])
            las.write(str(las_path))

            resolved = self.mod._resolve_las_lat_lon(las_path)
            self.assertIsNotNone(resolved)
            lat, lon = resolved
            self.assertAlmostEqual(lat, -34.4, places=3)
            self.assertAlmostEqual(lon, -58.4, places=3)

    def test_parse_and_write_preserves_rows_when_values_none(self) -> None:
        variables = ["temperature_2m", "precipitation"]
        data = {
            "hourly": {
                "time": ["2026-01-01T00:00", "2026-01-01T01:00", "2026-01-01T02:00"],
                "temperature_2m": [15.2, None, 16.0],
                "precipitation": [0.0, 1.5, None],
            }
        }
        rows = self.mod._parse_openmeteo(data, variables)
        self.assertEqual(len(rows), 3)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "weather_data.csv"
            self.mod._write_weather_csv(csv_path, rows, variables)
            with open(csv_path, encoding="utf-8") as fh:
                parsed = list(csv.reader(fh))
            self.assertEqual(len(parsed), 4)
            self.assertEqual(parsed[0], ["time", "temperature_2m", "precipitation"])
            self.assertEqual(parsed[2], ["2026-01-01T01:00", "", "1.5"])
            self.assertEqual(parsed[3], ["2026-01-01T02:00", "16.0", ""])


class DemoHistogramOptimizationTests(unittest.TestCase):
    def test_vectorized_histogram_matches_numpy_histogram(self) -> None:
        from PIL import Image

        mod = _load_module(
            ROOT / "extensions" / "nodes" / "demo" / "demo_image_histogram.py",
            "hist_opt_test",
        )
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        lum_ref = np.asarray(pil_img.convert("L"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "sample.png"
            pil_img.save(img_path)

            for bins in (256, 16, 10):
                session = root / f"s_{bins}"
                payload = mod.barrier_image_histogram(
                    {
                        "session_dir": str(session),
                        "demo.image_path": str(img_path),
                        "bins": bins,
                    }
                )
                edges = np.linspace(0.0, 256.0, bins + 1)
                exp = {
                    "luminance": np.histogram(lum_ref, bins=edges)[0],
                    "red": np.histogram(arr[:, :, 0], bins=edges)[0],
                    "green": np.histogram(arr[:, :, 1], bins=edges)[0],
                    "blue": np.histogram(arr[:, :, 2], bins=edges)[0],
                }
                with open(payload["file"], encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), bins)
                for i, row in enumerate(rows):
                    for col in ("luminance", "red", "green", "blue"):
                        self.assertEqual(int(row[col]), int(exp[col][i]), (bins, i, col))


if __name__ == "__main__":
    unittest.main()
