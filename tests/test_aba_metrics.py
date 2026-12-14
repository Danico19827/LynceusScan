# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the forestry Area-Based Approach node (CHM + point metrics).

Covers the shared vegetation policy, the source-suffixed metric contract,
tile height binning, CHM/point barriers, optional DTM normalization and the
metadata sidecar without Qt or a worker pool.
"""

import csv
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _find_aba() -> Path | None:
    """area_based.py in either layout (dev checkout or extensions repo)."""
    for base in (ROOT / "extensions" / "nodes", ROOT / "nodes"):
        candidate = base / "forestry" / "area_based.py"
        if candidate.is_file():
            return candidate
    return None


_ABA_PATH = _find_aba()
if _ABA_PATH is None:
    raise unittest.SkipTest("forestry nodes not present in this checkout")

_spec = importlib.util.spec_from_file_location("aba", _ABA_PATH)
aba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aba)

from affine import Affine

from lynceus.processing.raster import write_geotiff


def _write_chm(path: Path, *, value: float = 6.0,
               shape: tuple[int, int] = (20, 20),
               transform: Affine | None = None,
               crs: str = "EPSG:32621") -> Path:
    arr = np.full(shape, value, dtype=np.float32)
    write_geotiff(
        path, arr, transform or Affine(1.0, 0.0, 0.0, 0.0, -1.0, 20.0),
        crs=crs, nodata=-9999.0,
    )
    return path


def _write_cloud(path: Path, xs, ys, zs, cls, *, returns=None,
                 withheld=None, overlap=None, point_format: int = 3,
                 version: str = "1.2") -> Path:
    n = len(xs)
    header = laspy.LasHeader(point_format=point_format, version=version)
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.zeros(3)
    rec = laspy.ScaleAwarePointRecord.zeros(
        n, point_format=header.point_format,
        scales=header.scales, offsets=header.offsets,
    )
    rec.x = np.asarray(xs, dtype=float)
    rec.y = np.asarray(ys, dtype=float)
    rec.z = np.asarray(zs, dtype=float)
    rec.classification = np.asarray(cls, dtype=np.uint8)
    rec.return_number = (np.ones(n, dtype=np.uint8)
                         if returns is None else np.asarray(returns, dtype=np.uint8))
    if withheld is not None:
        rec.withheld = np.asarray(withheld, dtype=bool)
    if overlap is not None:
        rec.overlap = np.asarray(overlap, dtype=bool)
    with laspy.open(str(path), mode="w", header=header) as writer:
        writer.write_points(rec)
    return path


def _tile(path: Path, *, x0: float = 0.0, y0: float = 0.0) -> dict:
    return {
        "tile_id": "t1",
        "file": str(path),
        "core_x_min": x0,
        "core_x_max": x0 + 20.0,
        "core_y_min": y0,
        "core_y_max": y0 + 20.0,
    }


def _ctx(session: Path, **kw) -> dict:
    ctx = {
        "session_dir": str(session),
        "grid_size": 20.0,
        "crs": "EPSG:32621",
        "metrics_list": list(aba.DEFAULT_METRICS_LIST) + [
            "cover_pts", "lai_pts", "p10_pts", "p50_pts", "p90_pts",
            "ground_density_pts", "reliability_score_pts"],
    }
    ctx.update(kw)
    return ctx


def _save_partial(session: Path, *, hist, first=None, n_all=None,
                  n_norm=None, n_first=None, ground=None,
                  x: float = 10.0, y: float = 10.0) -> None:
    hist = np.asarray(hist, dtype=np.uint32).reshape(1, -1)
    first = (hist.copy() if first is None
             else np.asarray(first, dtype=np.uint32).reshape(1, -1))
    total = int(hist.sum())
    ground = 0 if ground is None else int(ground)
    n_all = total + ground if n_all is None else int(n_all)
    n_norm = n_all if n_norm is None else int(n_norm)
    n_first = n_all if n_first is None else int(n_first)
    key = aba._cell_key(np.array([x]), np.array([y]), 20.0)
    out = session / "aba" / "partials"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "t1.npz",
        keys=key.astype(np.int64),
        hist=hist,
        first_hist=first,
        n_all=np.array([n_all], dtype=np.uint32),
        n_norm=np.array([n_norm], dtype=np.uint32),
        n_first=np.array([n_first], dtype=np.uint32),
        ground=np.array([ground], dtype=np.uint32),
    )


def _default_hist() -> np.ndarray:
    hist = np.zeros(aba.HIST_BINS, dtype=np.uint32)
    hist[0] = 10
    hist[2] = 20
    hist[5] = 10
    return hist


class MetricCatalogTests(unittest.TestCase):
    def test_default_catalog_is_the_22_source_suffixed_metrics(self) -> None:
        self.assertEqual(len(aba.DEFAULT_METRICS_LIST), 22)
        self.assertTrue(
            all(name in aba.CANONICAL_METRICS
                for name in aba.DEFAULT_METRICS_LIST))
        self.assertTrue(
            all(name.endswith(("_chm", "_pts"))
                for name in aba.DEFAULT_METRICS_LIST))

    def test_deprecated_aliases_resolve_and_keep_working(self) -> None:
        self.assertEqual(aba._canonical_metric("canopy_cover"), "cover_chm")
        self.assertEqual(aba._canonical_metric("VCI"), "gap_fraction_pts")
        self.assertEqual(aba._canonical_metric("p50"), "p50_chm")
        self.assertEqual(aba._canonical_metric("p50_pts"), "p50_pts")
        aba._validate_metric_list(
            ["canopy_cover", "VCI", "p50", "cover_pts"])
        with self.assertRaises(RuntimeError):
            aba._validate_metric_list(["not_a_metric"])

    def test_dtm_input_is_optional(self) -> None:
        from lynceus.nodes.ports import PortType, port_metadata

        ports = {
            (port_metadata(p).name or port_metadata(p).port_type.value): port_metadata(p)
            for p in aba.INPUTS
        }
        self.assertIn("DTM", ports)
        self.assertEqual(ports["DTM"].port_type, PortType.RASTER)
        self.assertFalse(ports["DTM"].required)
        self.assertEqual(ports["CHM"].port_type, PortType.RASTER)
        self.assertTrue(ports["CHM"].required)
        self.assertFalse(ports["point_cloud"].required)

    def test_effective_lai_cap_and_flag(self) -> None:
        value, saturated = aba._calc_lai(0.0, 0.5, 8.0)
        self.assertEqual(value, 0.0)
        self.assertFalse(saturated)
        value, saturated = aba._calc_lai(0.5, 0.5, 8.0)
        self.assertAlmostEqual(value, -math.log(0.5) / 0.5)
        self.assertFalse(saturated)
        value, saturated = aba._calc_lai(1.0, 0.5, 8.0)
        self.assertEqual(value, 8.0)
        self.assertTrue(saturated)

    def test_cell_keys_survive_large_projected_coordinates(self) -> None:
        x = np.array([500_000.0])
        y = np.array([10_000_000.0])
        key = aba._cell_key(x, y, 1.0)
        box = aba._key_to_cell(int(key[0]), 1.0)
        self.assertEqual(box, (500_000.0, 10_000_000.0,
                               500_001.0, 10_000_001.0))
        with self.assertRaises(ValueError):
            aba._cell_key(np.array([1e12]), np.array([1e12]), 1.0)

    def test_parse_vegetation_classes(self) -> None:
        auto = aba._parse_vegetation_classes("")
        self.assertNotIn(2, auto)
        self.assertNotIn(7, auto)
        self.assertNotIn(18, auto)
        for c in (0, 1, 3, 4, 5, 6):
            self.assertIn(c, auto)
        self.assertEqual(aba._parse_vegetation_classes("3,4,5"), {3, 4, 5})
        self.assertEqual(aba._parse_vegetation_classes("5, 2"), {5})


class TileAbaTests(unittest.TestCase):
    def test_clips_height_extremes_into_first_and_last_bins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz",
                [1.0] * 5, [1.0] * 5,
                [100.0, 98.0, 100.5, 130.5, 200.0],
                [2, 5, 5, 5, 5],
            )
            out = aba.tile_aba(
                _tile(src), _ctx(root / "s", max_height_m=30))
            self.assertFalse(out.get("skipped"))
            with np.load(out["output"]) as data:
                self.assertEqual(int(data["hist"].sum()), 4)
                self.assertEqual(int(data["hist"][0, 0]), 2)
                self.assertEqual(int(data["hist"][0, 30]), 2)
                self.assertEqual(int(data["n_all"][0]), 5)
                self.assertEqual(int(data["n_norm"][0]), 5)
                self.assertEqual(int(data["n_first"][0]), 5)
                self.assertEqual(int(data["ground"][0]), 1)

    def test_withheld_is_excluded_and_overlap_defaults_to_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz",
                [1.0] * 17, [1.0] * 17,
                [0.0] * 4 + [6.0] * 13,
                [2] * 4 + [5] * 13,
                withheld=[False] * 16 + [True],
                overlap=[False] * 12 + [True] * 4 + [False],
                point_format=6, version="1.4",
            )
            default = aba.tile_aba(_tile(src), _ctx(root / "default"))
            with np.load(default["output"]) as data:
                self.assertEqual(int(data["hist"].sum()), 8)
                self.assertEqual(int(data["n_all"][0]), 12)
                self.assertEqual(int(data["n_norm"][0]), 12)
                self.assertEqual(int(data["n_first"][0]), 12)
                self.assertEqual(int(data["ground"][0]), 4)
            self.assertTrue(
                any("Overlap-flagged" in w
                    for w in default.get("warnings", [])))

            optout = aba.tile_aba(
                _tile(src), _ctx(root / "optout", exclude_overlap=False))
            with np.load(optout["output"]) as data:
                self.assertEqual(int(data["hist"].sum()), 12)
                self.assertEqual(int(data["n_all"][0]), 16)
                self.assertEqual(int(data["n_first"][0]), 16)
            self.assertFalse(
                any("Overlap-flagged" in w
                    for w in optout.get("warnings", [])))

    def test_no_ground_writes_empty_partial_and_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz", [1.0] * 5, [1.0] * 5,
                [400.0, 401.0, 402.0, 403.0, 404.0], [5] * 5,
            )
            out = aba.tile_aba(_tile(src), _ctx(root / "s"))
            self.assertTrue(out.get("skipped"))
            self.assertTrue(
                any("no datum" in w for w in out.get("warnings", [])))
            with np.load(out["output"]) as data:
                self.assertEqual(len(data["keys"]), 0)
                self.assertEqual(int(data["hist"].sum()), 0)

    def test_geographic_crs_is_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz", [1.0] * 4, [1.0] * 4,
                [0.0, 0.0, 6.0, 7.0], [2, 2, 5, 5],
            )
            with self.assertRaises(RuntimeError) as cm:
                aba.tile_aba(
                    _tile(src), _ctx(root / "s", crs="EPSG:4326"))
            self.assertIn("projected CRS", str(cm.exception))


class BarrierAbaTests(unittest.TestCase):
    def test_barrier_computes_chm_and_point_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            chm = _write_chm(root / "chm.tif")
            _save_partial(session, hist=_default_hist(), ground=60)
            out = aba.barrier_aba(_ctx(session, chm_mosaic_path=str(chm)))
            row = gpd.read_file(out["file"]).iloc[0]
            self.assertEqual(row["cell_col"], 0)
            self.assertEqual(row["cell_row"], 0)
            self.assertEqual(row["n_valid_pixels"], 400)
            self.assertEqual(row["n_cell_pixels"], 400)
            self.assertAlmostEqual(row["valid_pixel_frac"], 1.0)
            self.assertEqual(row["n_pointcloud_samples"], 100)
            self.assertEqual(row["n_normalized_samples"], 100)
            self.assertEqual(row["n_point_returns"], 100)
            self.assertEqual(row["ground_count"], 60)
            self.assertEqual(row["has_pointcloud_data"], True)
            self.assertEqual(row["has_chm_data"], True)

            self.assertAlmostEqual(row["h_mean_chm"], 6.0)
            self.assertAlmostEqual(row["h_max_chm"], 6.0)
            self.assertAlmostEqual(row["h_std_chm"], 0.0)
            self.assertAlmostEqual(row["cover_chm"], 1.0)
            self.assertAlmostEqual(row["lai_chm"], 8.0)
            self.assertEqual(row["lai_saturated_chm"], 1)
            self.assertAlmostEqual(row["rumple_chm"], 1.0)
            self.assertAlmostEqual(row["p10_chm"], 6.0)
            self.assertAlmostEqual(row["p99_chm"], 6.0)

            self.assertAlmostEqual(row["cover_pts"], 0.30)
            self.assertAlmostEqual(row["gap_fraction_pts"], 0.70)
            self.assertAlmostEqual(
                row["lai_pts"], -math.log(0.7) / 0.5, places=9)
            self.assertEqual(row["lai_saturated_pts"], 0)
            self.assertAlmostEqual(row["frac_0_2m_pts"], 0.25)
            self.assertAlmostEqual(row["frac_2_10m_pts"], 0.75)
            self.assertAlmostEqual(row["frac_above_10m_pts"], 0.0)
            entropy = -(
                0.25 * math.log(0.25)
                + 0.5 * math.log(0.5)
                + 0.25 * math.log(0.25)
            )
            self.assertAlmostEqual(row["fhd_pts"], entropy, places=9)
            self.assertAlmostEqual(
                row["shannon_h_pts"],
                -(0.25 * math.log(0.25) + 0.75 * math.log(0.75)),
                places=9)
            self.assertAlmostEqual(row["p10_pts"], 0.4, places=6)
            self.assertAlmostEqual(row["p50_pts"], 2.5, places=6)
            self.assertAlmostEqual(row["p90_pts"], 5.6, places=6)
            self.assertAlmostEqual(row["ground_density_pts"], 0.15)
            self.assertAlmostEqual(
                row["reliability_score_pts"],
                1.0 - math.exp(-2.0 * 0.15), places=9)

    def test_no_point_cloud_leaves_point_columns_nodata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            chm = _write_chm(root / "chm.tif")
            out = aba.barrier_aba(_ctx(session, chm_mosaic_path=str(chm)))
            row = gpd.read_file(out["file"]).iloc[0]
            self.assertEqual(row["cover_chm"], 1.0)
            self.assertEqual(row["cover_pts"], aba.ABA_NODATA)
            self.assertEqual(row["lai_pts"], aba.ABA_NODATA)
            self.assertEqual(row["has_pointcloud_data"], False)
            self.assertEqual(row["n_pointcloud_samples"], 0)
            self.assertFalse(out["warnings"] == [])
            self.assertTrue(
                any("No classified point cloud" in w
                    for w in out["warnings"]))
            sidecar = json.loads(
                Path(out["meta_json"]).read_text(encoding="utf-8"))
            self.assertEqual(sidecar["ground_reference"], "none")

    def test_min_points_per_cell_turns_point_metrics_into_nodata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            chm = _write_chm(root / "chm.tif")
            _save_partial(session, hist=_default_hist(), ground=60)
            out = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                metrics_list=["cover_chm", "cover_pts", "lai_pts", "fhd_pts"],
                min_points_per_cell=101,
            ))
            row = gpd.read_file(out["file"]).iloc[0]
            self.assertEqual(row["cover_chm"], 1.0)
            self.assertEqual(row["cover_pts"], aba.ABA_NODATA)
            self.assertEqual(row["lai_pts"], aba.ABA_NODATA)
            self.assertEqual(row["fhd_pts"], aba.ABA_NODATA)
            self.assertEqual(row["lai_saturated_pts"], 0)
            self.assertEqual(row["n_pointcloud_samples"], 100)
            self.assertEqual(row["n_normalized_samples"], 100)

    def test_min_valid_pixel_fraction_turns_chm_metrics_into_nodata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            arr = np.full((20, 20), -9999.0, dtype=np.float32)
            arr[:10, :10] = 6.0
            chm = root / "chm.tif"
            write_geotiff(
                chm, arr, Affine(1.0, 0.0, 0.0, 0.0, -1.0, 20.0),
                crs="EPSG:32621", nodata=-9999.0,
            )
            _save_partial(session, hist=_default_hist(), ground=60)
            out = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                metrics_list=["cover_chm", "cover_pts"],
                min_valid_pixel_frac=0.5,
            ))
            row = gpd.read_file(out["file"]).iloc[0]
            self.assertAlmostEqual(row["valid_pixel_frac"], 0.25)
            self.assertEqual(row["has_chm_data"], False)
            self.assertEqual(row["cover_chm"], aba.ABA_NODATA)
            self.assertNotIn("lai_saturated_chm", row.index)
            self.assertAlmostEqual(row["cover_pts"], 0.30)

    def test_aliases_are_emitted_but_hidden_from_the_metric_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            chm = _write_chm(root / "chm.tif")
            _save_partial(session, hist=_default_hist(), ground=60)
            out = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                metrics_list=["canopy_cover", "VCI", "density_2_10m", "p50"],
            ))
            row = gpd.read_file(out["file"]).iloc[0]
            self.assertEqual(row["canopy_cover"], 1.0)
            self.assertAlmostEqual(row["VCI"], 0.70)
            self.assertAlmostEqual(row["density_2_10m"], 0.75)
            self.assertAlmostEqual(row["p50"], 6.0)
            self.assertEqual(row["cover_chm"], 1.0)
            self.assertAlmostEqual(row["gap_fraction_pts"], 0.70)
            self.assertAlmostEqual(row["p50_chm"], 6.0)

            sidecar = json.loads(
                Path(out["meta_json"]).read_text(encoding="utf-8"))
            self.assertEqual(
                sidecar["metrics_computed"],
                ["cover_chm", "gap_fraction_pts", "frac_2_10m_pts",
                 "p50_chm"],
            )
            for alias in ("canopy_cover", "VCI", "density_2_10m", "p50"):
                self.assertIn(alias, sidecar["bookkeeping_cols"])
                self.assertTrue(
                    sidecar["column_definitions"][alias]["definition"]
                    .startswith("Deprecated alias"))

    def test_sidecar_documents_sources_definitions_and_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            chm = _write_chm(root / "chm.tif")
            _save_partial(session, hist=_default_hist(), ground=60)
            out = aba.barrier_aba(_ctx(session, chm_mosaic_path=str(chm)))
            sidecar = json.loads(
                Path(out["meta_json"]).read_text(encoding="utf-8"))
            self.assertEqual(sidecar["version"], "aba_lynceus_v2")
            self.assertEqual(
                sidecar["cover_denominator_pts"],
                "all_valid_first_returns_including_ground",
            )
            self.assertEqual(
                sidecar["cover_denominator_chm"], "valid_chm_pixels")
            self.assertEqual(sidecar["ground_reference"], "idw_points")
            self.assertEqual(sidecar["exclude_withheld"], True)
            self.assertEqual(sidecar["exclude_overlap"], True)
            self.assertEqual(sidecar["lai_max"], 8.0)
            self.assertEqual(sidecar["min_points_per_cell"], 1)
            self.assertEqual(sidecar["min_valid_pixel_frac"], 0.5)
            self.assertEqual(
                sidecar["column_definitions"]["cover_chm"]["source"], "chm")
            self.assertEqual(
                sidecar["column_definitions"]["cover_pts"]["source"],
                "points")
            self.assertIn(
                "first returns",
                sidecar["column_definitions"]["cover_pts"]["definition"])
            self.assertIn(
                "floor(canopy_threshold_m)",
                sidecar["column_definitions"]["cover_pts"]["definition"])
            self.assertEqual(sidecar["point_cover_threshold_bin_m"], 2.0)
            self.assertEqual(
                sidecar["point_metric_gate"],
                "n_normalized_samples>=min_points_per_cell")
            definitions = sidecar["column_definitions"]
            self.assertEqual(definitions["h_mean_chm"]["units"], "m")
            self.assertEqual(definitions["p50_chm"]["units"], "m")
            self.assertEqual(
                definitions["h_cv_chm"]["units"], "dimensionless")
            self.assertEqual(
                definitions["h_kurtosis_chm"]["units"], "dimensionless")
            self.assertEqual(
                definitions["quantile_skewness_chm"]["units"],
                "dimensionless")
            self.assertEqual(definitions["cover_pts"]["units"],
                             "fraction 0-1")
            for name in sidecar["metrics_computed"]:
                self.assertIn(name, sidecar["column_definitions"])
            self.assertIn("n_pointcloud_samples",
                          sidecar["column_definitions"])

    def test_empty_grid_writes_defined_products(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm = _write_chm(root / "chm.tif", value=-9999.0)

            session = root / "gpkg"
            out = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                metrics_list=["cover_chm"],
            ))
            frame = gpd.read_file(out["file"])
            self.assertEqual(len(frame), 0)
            self.assertIn("cover_chm", frame.columns)
            self.assertIn("cell_col", frame.columns)

            session = root / "csv"
            out = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                metrics_list=["cover_chm"], include_geometry=False,
            ))
            with open(out["file"], newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 1)
            self.assertIn("cover_chm", rows[0])

    def test_chm_grid_misalignment_warns_and_flags_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            arr = np.full((14, 14), 6.0, dtype=np.float32)
            chm = root / "chm.tif"
            write_geotiff(
                chm, arr, Affine(1.5, 0.0, 0.0, 0.0, -1.5, 21.0),
                crs="EPSG:32621", nodata=-9999.0,
            )
            out = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                metrics_list=["h_mean_chm"],
            ))
            sidecar = json.loads(
                Path(out["meta_json"]).read_text(encoding="utf-8"))
            self.assertEqual(sidecar["grid_pixel_aligned"], False)
            self.assertAlmostEqual(sidecar["grid_pixel_ratio"], 20.0 / 1.5)
            self.assertTrue(
                any("not aligned" in w for w in out["warnings"]))

    def test_geographic_chm_is_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm = _write_chm(root / "chm.tif", crs="EPSG:4326")
            with self.assertRaises(RuntimeError) as cm:
                aba.barrier_aba(_ctx(root / "s", chm_mosaic_path=str(chm)))
            self.assertIn("projected CRS", str(cm.exception))

    def test_cross_crs_point_and_chm_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chm = _write_chm(root / "chm.tif", crs="EPSG:32621")
            out = aba.barrier_aba(_ctx(
                root / "s", chm_mosaic_path=str(chm), crs="EPSG:32622"))
            self.assertTrue(
                any("CRS differs" in w for w in out["warnings"]))


class DtmAbaTests(unittest.TestCase):
    def _slope_points(self, path: Path, x0: float,
                      y: float = 5.0) -> Path:
        xs = np.concatenate([
            np.linspace(x0 + 0.5, x0 + 19.5, 40),
            np.full(16, x0 + 10.5),
        ])
        ys = np.full(xs.shape, y)
        ground = np.arange(xs.size) < 40
        zs = np.where(
            ground, 100.0 + 0.5 * xs, 100.0 + 0.5 * xs + 6.0)
        cls = np.where(ground, 2, 5).astype(np.uint8)
        return _write_cloud(path, xs, ys, zs, cls)

    def _dtm(self, path: Path) -> Path:
        xs = np.arange(0.5, 240.0, 1.0)
        grid = np.tile(100.0 + 0.5 * xs, (10, 1)).astype(np.float32)
        write_geotiff(
            path, grid, Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0),
            crs="EPSG:32621", nodata=-9999.0,
        )
        return path

    def test_wired_dtm_normalizes_exactly_and_no_dtm_uses_idw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self._slope_points(root / "t.laz", 0.0)
            dtm = self._dtm(root / "dtm.tif")
            chm = _write_chm(root / "chm.tif")
            tile = _tile(src)
            base = _ctx(root / "s", chm_mosaic_path=str(chm))

            wired = aba.tile_aba(tile, dict(
                base, session_dir=str(root / "wired"),
                dtm_mosaic_path=str(dtm)))
            with np.load(wired["output"]) as data:
                self.assertEqual(int(data["hist"].sum()), 16)
                self.assertEqual(int(data["hist"][0, 6]), 16)
                self.assertEqual(int(data["n_norm"][0]), 56)
                self.assertEqual(int(data["n_first"][0]), 56)
                self.assertEqual(int(data["ground"][0]), 40)
            self.assertNotIn("warnings", wired)

            idw = aba.tile_aba(tile, dict(
                base, session_dir=str(root / "idw")))
            self.assertNotIn("warnings", idw)
            with np.load(idw["output"]) as data:
                self.assertEqual(int(data["hist"].sum()), 16)
                self.assertEqual(int(data["hist"][0].sum()), 16)
                self.assertEqual(int(data["n_norm"][0]), 56)

            barrier = aba.barrier_aba(dict(
                base, session_dir=str(root / "wired")))
            row = gpd.read_file(barrier["file"]).iloc[0]
            self.assertAlmostEqual(row["cover_pts"], 16.0 / 56.0)
            self.assertAlmostEqual(row["p50_pts"], 6.5, places=6)

    def test_missing_dtm_product_falls_back_to_idw_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self._slope_points(root / "t.laz", 0.0)
            out = aba.tile_aba(
                _tile(src),
                _ctx(root / "s", dtm_mosaic_path=str(root / "nope.tif")))
            self.assertTrue(
                any("ground interpolation" in w
                    for w in out.get("warnings", [])))

    def test_points_outside_dtm_have_no_point_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self._slope_points(root / "t.laz", 900.0)
            dtm = self._dtm(root / "dtm.tif")
            chm = _write_chm(root / "chm.tif")
            session = root / "s"
            out = aba.tile_aba(
                _tile(src, x0=900.0),
                _ctx(session, chm_mosaic_path=str(chm),
                     dtm_mosaic_path=str(dtm)))
            self.assertTrue(out.get("warnings"))
            with np.load(out["output"]) as data:
                self.assertEqual(int(data["n_all"][0]), 56)
                self.assertEqual(int(data["n_norm"][0]), 0)
                self.assertEqual(int(data["hist"].sum()), 0)
            barrier = aba.barrier_aba(_ctx(
                session, chm_mosaic_path=str(chm),
                dtm_mosaic_path=str(dtm)))
            frame = gpd.read_file(barrier["file"])
            point_cell = frame[frame["cell_col"] == 45].iloc[0]
            self.assertEqual(point_cell["n_normalized_samples"], 0)
            self.assertEqual(point_cell["cover_pts"], aba.ABA_NODATA)
            self.assertEqual(point_cell["p50_pts"], aba.ABA_NODATA)


if __name__ == "__main__":
    unittest.main()
