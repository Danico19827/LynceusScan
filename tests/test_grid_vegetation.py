# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for Grid Vegetation (shared vegetation policy + finals)."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np

from lynceus.nodes.lidar.analysis.grid_vegetation import (
    HIST_BINS,
    PERCENTILES,
    barrier_grid_vegetation,
    finalize_vegetation_frame,
    tile_grid_vegetation,
)


def _reference_finals(counts, first, nf_all, na, ground,
                      threshold_m: float = 2.0, lai_k: float = 0.5,
                      lai_max: float = 8.0, min_points: int = 1,
                      nodata: float = -9999.0) -> dict:
    """Obviously-correct scalar version of finalize_vegetation_frame."""
    counts = np.asarray(counts, dtype=np.float64)
    first = np.asarray(first, dtype=np.float64)
    total = float(counts.sum())
    canopy_bin = min(max(int(np.floor(threshold_m)), 0), HIST_BINS - 1)
    cover = (float(first[canopy_bin:].sum()) / float(nf_all)
             if nf_all > 0 else math.nan)

    def pct(p: float) -> float:
        target = p / 100.0 * total
        cum = np.cumsum(counts)
        idx = int(np.searchsorted(cum, target, side="left"))
        idx = min(max(idx, 0), HIST_BINS - 1)
        prev = float(cum[idx - 1]) if idx > 0 else 0.0
        width = float(counts[idx])
        frac = 0.5 if width <= 0 else (target - prev) / width
        return idx + min(max(frac, 0.0), 1.0)

    percentiles = {p: pct(float(p)) for p in PERCENTILES}
    p10, p50, p90 = percentiles[10], percentiles[50], percentiles[90]
    span = p90 - p10
    weights = counts
    props3 = np.array([weights[0:2].sum(), weights[2:10].sum(),
                       weights[10:].sum()])
    props3 = props3[props3 > 0] / total if total > 0 else np.zeros(0)
    fhd = math.nan
    if total > 0:
        nz = weights[weights > 0]
        props = nz / total
        fhd = (0.0 if len(props) <= 1
               else float(-np.sum(props * np.log(props))))
    shannon = (float(-np.sum(props3 * np.log(props3)))
               if len(props3) else math.nan)
    if math.isnan(cover):
        lai = math.nan
        saturated = False
        gap = math.nan
    else:
        gap = 1.0 - cover
        raw = -math.log(max(1.0 - cover, 1e-12)) / lai_k
        lai = min(float(lai_max), raw) if cover > 0 else 0.0
        saturated = cover > 0 and raw > lai_max
    eligible = na >= max(1, int(min_points))

    def metric(value):
        if not eligible:
            return nodata
        return nodata if isinstance(value, float) and math.isnan(value) else value

    out = {
        "point_count": int(total),
        "first_return_count": int(nf_all),
        "n_returns": int(na),
        "lai_saturated": int(bool(eligible and saturated)),
        "ground_count": int(ground),
        "cover": metric(cover),
        "lai": metric(lai),
        "gap_fraction": metric(gap),
        "fhd": metric(fhd),
        "shannon_h": metric(shannon),
        "quantile_skewness": metric(
            (p90 - 2 * p50 + p10) / span if span > 0 else 0.0),
        "frac_0_2m": metric(weights[0:2].sum() / total if total > 0 else 0.0),
        "frac_2_10m": metric(weights[2:10].sum() / total if total > 0 else 0.0),
        "frac_above_10m": metric(
            weights[10:].sum() / total if total > 0 else 0.0),
    }
    for p in PERCENTILES:
        out[f"p{p}"] = metric(percentiles[p])
    out.update({
        "vci": out["gap_fraction"],
        "l_skewness": out["quantile_skewness"],
        "density_0_2m": out["frac_0_2m"],
        "density_2_10m": out["frac_2_10m"],
        "density_above_10m": out["frac_above_10m"],
    })
    return out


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


def _tile_dict(tile_id: str, path: Path) -> dict:
    return {
        "tile_id": tile_id,
        "file": str(path),
        "core_x_min": 0.0,
        "core_x_max": 100.0,
        "core_y_min": 0.0,
        "core_y_max": 100.0,
    }


def _tile_ctx(session: Path, **kw) -> dict:
    ctx = {"session_dir": str(session), "node_iid": "gv", "tile_id": "t",
           "resolution": 10.0, "crs": "EPSG:32621"}
    ctx.update(kw)
    return ctx


def _barrier_ctx(session: Path, **kw) -> dict:
    ctx = {"session_dir": str(session), "node_iid": "gv",
           "resolution": 10.0, "crs": "EPSG:32621"}
    ctx.update(kw)
    return ctx


def _write_dtm_plane(path: Path) -> Path:
    """1 m DTM of the z=100+0.5x plane over x in [0,220), y in [0,10)."""
    from affine import Affine

    from lynceus.processing.raster import write_geotiff

    xs = np.arange(0.5, 220.0, 1.0)
    grid = np.tile(100.0 + 0.5 * xs, (10, 1)).astype(np.float32)
    write_geotiff(
        str(path), grid, Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0),
        crs="EPSG:32721", nodata=-9999.0,
    )
    return path


def _slope_tile(tile_id: str, path: Path, x0: float) -> dict:
    """One tile on the z=100+0.5x slope: ground on the plane, vegetation
    exactly 6 m above local ground at a cell center."""
    xs = np.concatenate([
        np.linspace(x0 + 0.5, x0 + 99.5, 40),
        np.full(16, x0 + 25.5),
    ])
    ys = np.full(xs.shape, 5.0)
    is_ground = np.arange(xs.size) < 40
    zs = np.where(
        is_ground,
        100.0 + 0.5 * xs,
        100.0 + 0.5 * xs + 6.0,
    )
    cls = np.where(is_ground, 2, 5).astype(np.uint8)
    src = _write_cloud(path, xs, ys, zs, cls)
    return {
        "tile_id": tile_id,
        "file": str(src),
        "core_x_min": x0,
        "core_x_max": x0 + 100.0,
        "core_y_min": 0.0,
        "core_y_max": 100.0,
    }


class VegetationPolicyTests(unittest.TestCase):
    def test_cells_without_first_returns_are_explicit_nodata(self) -> None:
        counts = np.zeros(HIST_BINS)
        counts[6] = 4
        first = np.zeros(HIST_BINS)
        got = finalize_vegetation_frame(
            ["0_0"], np.array([0]), np.array([0]),
            counts.reshape(1, -1), first.reshape(1, -1),
            {"n": np.array([4]), "nf_all": np.array([0]),
             "na": np.array([4]), "ground": np.array([0])},
            10.0, 2.0, 0.5, -9999.0, min_points=1,
        )
        for key in ("cover", "lai", "gap_fraction"):
            self.assertEqual(float(got[key][0]), -9999.0, key)
        self.assertAlmostEqual(float(got["p50"][0]), 6.5)
        self.assertAlmostEqual(float(got["frac_2_10m"][0]), 1.0)
        self.assertEqual(int(got["lai_saturated"][0]), 0)

    def test_vectorized_matches_scalar_reference(self) -> None:
        rng = np.random.default_rng(21)
        for trial in range(6):
            counts = rng.integers(0, 40, HIST_BINS).astype(np.int64)
            counts[rng.integers(0, HIST_BINS, 3)] = 0
            first = (counts * rng.integers(0, 2, HIST_BINS)).astype(np.int64)
            nf_all = int(first.sum()) + int(rng.integers(0, 20))
            na = int(counts.sum()) + int(rng.integers(0, 20))
            ground = int(rng.integers(0, 50))
            got = finalize_vegetation_frame(
                ["0_0"], np.array([0]), np.array([0]),
                counts.reshape(1, -1), first.reshape(1, -1),
                {"n": np.array([counts.sum()]),
                 "nf_all": np.array([nf_all]),
                 "na": np.array([na]),
                 "ground": np.array([ground])},
                10.0, 2.0, 0.5, -9999.0,
            )
            want = _reference_finals(counts, first, nf_all, na, ground)
            for key, expected in want.items():
                actual = got[key][0]
                if isinstance(expected, float) and math.isnan(expected):
                    self.assertTrue(math.isnan(float(actual)), f"{key}")
                else:
                    self.assertAlmostEqual(
                        float(actual), expected, places=6,
                        msg=f"{key} trial {trial}",
                    )

    def test_cover_denominator_includes_ground_first_returns(self) -> None:
        counts = np.zeros(HIST_BINS, dtype=np.int64)
        first = np.zeros(HIST_BINS, dtype=np.int64)
        counts[0] = 10
        counts[2] = 20
        counts[5] = 10
        first[0] = 10
        first[2] = 20
        first[5] = 10
        got = finalize_vegetation_frame(
            ["0_0"], np.array([0]), np.array([0]),
            counts.reshape(1, -1), first.reshape(1, -1),
            {"n": np.array([40]), "nf_all": np.array([100]),
             "na": np.array([100]), "ground": np.array([60])},
            10.0, 2.0, 0.5, -9999.0,
        )
        # 30 canopy first returns / 100 valid first returns (40 veg + 60 ground).
        self.assertAlmostEqual(float(got["cover"][0]), 0.30, places=9)
        self.assertAlmostEqual(float(got["gap_fraction"][0]), 0.70, places=9)
        self.assertEqual(int(got["first_return_count"][0]), 100)
        self.assertEqual(int(got["n_returns"][0]), 100)

    def test_cover_uses_only_first_returns(self) -> None:
        counts = np.zeros(HIST_BINS, dtype=np.int64)
        first = np.zeros(HIST_BINS, dtype=np.int64)
        counts[6] = 30
        first[6] = 20
        got = finalize_vegetation_frame(
            ["0_0"], np.array([0]), np.array([0]),
            counts.reshape(1, -1), first.reshape(1, -1),
            {"n": np.array([30]), "nf_all": np.array([20]),
             "na": np.array([30]), "ground": np.array([0])},
            10.0, 2.0, 0.5, -9999.0,
        )
        # Only the 20 first returns are in the denominator, not 30 returns.
        self.assertAlmostEqual(float(got["cover"][0]), 1.0, places=9)

    def test_fhd_is_zero_with_a_single_occupied_bin(self) -> None:
        counts = np.zeros(HIST_BINS, dtype=np.int64)
        first = np.zeros(HIST_BINS, dtype=np.int64)
        counts[6] = 25
        first[6] = 25
        got = finalize_vegetation_frame(
            ["0_0"], np.array([0]), np.array([0]),
            counts.reshape(1, -1), first.reshape(1, -1),
            {"n": np.array([25]), "nf_all": np.array([25]),
             "na": np.array([25]), "ground": np.array([0])},
            10.0, 2.0, 0.5, -9999.0,
        )
        self.assertEqual(float(got["fhd"][0]), 0.0)
        self.assertEqual(float(got["shannon_h"][0]), 0.0)

    def test_lai_saturation_flag(self) -> None:
        counts = np.zeros(HIST_BINS, dtype=np.int64)
        first = np.zeros(HIST_BINS, dtype=np.int64)
        counts[6] = 10
        first[6] = 10
        got = finalize_vegetation_frame(
            ["0_0"], np.array([0]), np.array([0]),
            counts.reshape(1, -1), first.reshape(1, -1),
            {"n": np.array([10]), "nf_all": np.array([10]),
             "na": np.array([10]), "ground": np.array([0])},
            10.0, 2.0, 0.5, -9999.0, lai_max=8.0,
        )
        self.assertAlmostEqual(float(got["cover"][0]), 1.0)
        self.assertAlmostEqual(float(got["lai"][0]), 8.0)
        self.assertEqual(int(got["lai_saturated"][0]), 1)

    def test_min_points_turns_metrics_into_nodata(self) -> None:
        counts = np.zeros(HIST_BINS, dtype=np.int64)
        first = np.zeros(HIST_BINS, dtype=np.int64)
        counts[6] = 2
        first[6] = 2
        got = finalize_vegetation_frame(
            ["0_0"], np.array([0]), np.array([0]),
            counts.reshape(1, -1), first.reshape(1, -1),
            {"n": np.array([2]), "nf_all": np.array([2]),
             "na": np.array([2]), "ground": np.array([0])},
            10.0, 2.0, 0.5, -9999.0, min_points=3,
        )
        for key in ("cover", "lai", "gap_fraction", "fhd", "shannon_h",
                    "quantile_skewness", "frac_0_2m", "frac_2_10m",
                    "frac_above_10m", "p10", "p50", "p99",
                    "vci", "l_skewness", "density_2_10m"):
            self.assertEqual(float(got[key][0]), -9999.0, key)
        self.assertEqual(int(got["point_count"][0]), 2)
        self.assertEqual(int(got["first_return_count"][0]), 2)
        self.assertEqual(int(got["n_returns"][0]), 2)
        self.assertEqual(int(got["lai_saturated"][0]), 0)


class GridVegetationTests(unittest.TestCase):
    def test_tile_normalizes_with_idw_and_bins_heights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xs = [1.0] * 12
            ys = [1.0] * 12
            zs = [400.0] * 4 + [405.0, 406.0, 407.0, 408.0,
                                409.0, 410.0, 412.0, 414.0]
            cls = [2] * 4 + [5] * 8
            src = _write_cloud(root / "t.laz", xs, ys, zs, cls)
            out = tile_grid_vegetation(
                _tile_dict("t", src), _tile_ctx(root / "s")
            )
            frame = gpd.read_file(out["output"])
            self.assertEqual(len(frame), 1)
            row = frame.iloc[0]
            self.assertEqual(row["gid"], "0_0")
            self.assertEqual(row["n"], 8)
            self.assertEqual(row["na"], 12)
            self.assertEqual(row["nf_all"], 12)
            self.assertEqual(row["ground"], 4)
            for b in (5, 6, 7, 8, 9, 10, 12, 14):
                self.assertEqual(row[f"h{b}"], 1, b)
            self.assertEqual(row[[f"h{b}" for b in range(61)]].sum(), 8)

    def test_height_clipping_keeps_out_of_range_returns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # One ground point at z=100; vegetation at -2, 0.5, 30.5 and
            # 200 m relative to it. max_height_m=30 clips both extremes.
            src = _write_cloud(
                root / "t.laz",
                [1.0] * 5, [1.0] * 5,
                [100.0, 98.0, 100.5, 130.5, 200.0],
                [2, 5, 5, 5, 5],
            )
            out = tile_grid_vegetation(
                _tile_dict("t", src), _tile_ctx(root / "s", max_height_m=30)
            )
            row = gpd.read_file(out["output"]).iloc[0]
            self.assertEqual(row["n"], 4)
            self.assertEqual(row["h0"], 2)  # -2 and 0.5
            self.assertEqual(row["h30"], 2)  # 30.5 and 200 (overflow)
            self.assertEqual(row["f0"], 2)
            self.assertEqual(row["f30"], 2)
            self.assertEqual(
                row[[f"h{b}" for b in range(31)]].sum(), 4)

    def test_withheld_is_always_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz",
                [1.0] * 13, [1.0] * 13,
                [0.0] * 4 + [6.0] * 9,
                [2] * 4 + [5] * 9,
                withheld=[False] * 12 + [True],
                point_format=6, version="1.4",
            )
            out = tile_grid_vegetation(
                _tile_dict("t", src), _tile_ctx(root / "s")
            )
            row = gpd.read_file(out["output"]).iloc[0]
            self.assertEqual(row["n"], 8)
            self.assertEqual(row["na"], 12)
            self.assertEqual(row["nf_all"], 12)
            self.assertEqual(row["ground"], 4)

    def test_overlap_is_excluded_by_default_with_optout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz",
                [1.0] * 16, [1.0] * 16,
                [0.0] * 4 + [6.0] * 12,
                [2] * 4 + [5] * 12,
                overlap=[False] * 12 + [True] * 4,
                point_format=6, version="1.4",
            )
            default = tile_grid_vegetation(
                _tile_dict("t", src), _tile_ctx(root / "default")
            )
            row = gpd.read_file(default["output"]).iloc[0]
            self.assertEqual(row["n"], 8)
            self.assertEqual(row["na"], 12)
            self.assertEqual(row["nf_all"], 12)
            self.assertTrue(
                any("Overlap-flagged" in w
                    for w in default.get("warnings", [])))

            optout = tile_grid_vegetation(
                _tile_dict("t", src),
                _tile_ctx(root / "optout", exclude_overlap=False),
            )
            row = gpd.read_file(optout["output"]).iloc[0]
            self.assertEqual(row["n"], 12)
            self.assertEqual(row["na"], 16)
            self.assertEqual(row["nf_all"], 16)
            self.assertFalse(
                any("Overlap-flagged" in w
                    for w in optout.get("warnings", [])))

    def test_no_ground_writes_explicit_nodata_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            src = _write_cloud(
                root / "t.laz", [1.0] * 5, [1.0] * 5,
                [400.0, 401.0, 402.0, 403.0, 404.0], [5] * 5,
            )
            tiled = tile_grid_vegetation(
                _tile_dict("t", src), _tile_ctx(session)
            )
            self.assertTrue(tiled.get("warnings"))
            frame = gpd.read_file(tiled["output"])
            self.assertEqual(len(frame), 1)
            self.assertEqual(frame.iloc[0]["n"], 0)
            self.assertEqual(frame.iloc[0]["na"], 0)

            out = barrier_grid_vegetation(_barrier_ctx(session))
            final = gpd.read_file(out["file"]).iloc[0]
            self.assertEqual(final["point_count"], 0)
            for metric in ("cover", "lai", "fhd", "p50"):
                self.assertEqual(final[metric], -9999.0, metric)
            sidecar = json.loads(
                Path(out["file"]).with_suffix(".meta.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(sidecar["ground_reference"], "none")

    def test_geographic_crs_is_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz", [1.0] * 4, [1.0] * 4,
                [0.0, 0.0, 6.0, 7.0], [2, 2, 5, 5],
            )
            with self.assertRaises(RuntimeError) as cm:
                tile_grid_vegetation(
                    _tile_dict("t", src),
                    _tile_ctx(root / "s", crs="EPSG:4326"),
                )
            self.assertIn("projected CRS", str(cm.exception))

    def test_barrier_sidecar_documents_sources_counts_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "s"
            src = _write_cloud(
                root / "t.laz", [1.0] * 12, [1.0] * 12,
                [400.0] * 4 + [405.0] * 8,
                [2] * 4 + [5] * 8,
            )
            tile_grid_vegetation(_tile_dict("t", src), _tile_ctx(session))
            out = barrier_grid_vegetation(_barrier_ctx(session))
            sidecar = json.loads(
                Path(out["file"]).with_suffix(".meta.json").read_text(
                    encoding="utf-8"))
            self.assertIn("cover", sidecar["metrics_computed"])
            self.assertNotIn("vci", sidecar["metrics_computed"])
            self.assertIn("vci", sidecar["bookkeeping_cols"])
            self.assertIn("l_skewness", sidecar["bookkeeping_cols"])
            self.assertIn("density_2_10m", sidecar["bookkeeping_cols"])
            self.assertIn("n_returns", sidecar["bookkeeping_cols"])
            self.assertIn("h0", sidecar["bookkeeping_cols"])
            self.assertEqual(
                sidecar["cover_denominator"],
                "all_valid_first_returns_including_ground",
            )
            self.assertEqual(sidecar["ground_reference"], "idw_points")
            self.assertEqual(sidecar["canopy_threshold_bin_m"], 2.0)
            self.assertEqual(
                sidecar["point_metric_gate"],
                "n_returns>=min_points_per_cell")
            self.assertEqual(
                sidecar["column_definitions"]["cover"]["source"], "points")
            self.assertIn(
                "floor(canopy_threshold_m)",
                sidecar["column_definitions"]["cover"]["definition"])
            self.assertIn(
                "Deprecated alias",
                sidecar["column_definitions"]["vci"]["definition"])
            self.assertIn(
                "histogram",
                sidecar["column_definitions"]["h0"]["definition"])

            frame = gpd.read_file(out["file"])
            self.assertIn("cover", frame.columns)
            self.assertIn("vci", frame.columns)
            self.assertAlmostEqual(
                float(frame.iloc[0]["vci"]),
                float(frame.iloc[0]["gap_fraction"]),
            )

    def test_unknown_crs_still_keeps_historical_behavior(self) -> None:
        from lynceus.nodes._point_source import UNKNOWN_CRS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_cloud(
                root / "t.laz", [1.0] * 6, [1.0] * 6,
                [400.0, 400.0, 405.0, 406.0, 407.0, 408.0],
                [2, 2, 5, 5, 5, 5],
            )
            ctx = _tile_ctx(root / "s", crs=UNKNOWN_CRS)
            out = tile_grid_vegetation(_tile_dict("t", src), ctx)
            frame = gpd.read_file(out["output"])
            self.assertGreater(len(frame), 0)


class DtmReferenceTests(unittest.TestCase):
    """Optional DTM input: bilinear with a DTM, IDW without one."""

    def _run_pair(self, root: Path, session: str,
                  dtm: Path | None) -> dict:
        tile_a = _slope_tile("s_c0000_r0000", root / "a.laz", 0.0)
        tile_b = _slope_tile("s_c0001_r0000", root / "b.laz", 100.0)
        outs = {}
        for tag, tile in (("a", tile_a), ("b", tile_b)):
            ctx = _tile_ctx(root / session, crs="EPSG:32721")
            if dtm is not None:
                ctx["dtm_mosaic_path"] = str(dtm)
            outs[tag] = tile_grid_vegetation(tile, ctx)
        merged = barrier_grid_vegetation(
            _barrier_ctx(root / session, crs="EPSG:32721"))
        return outs, merged

    def test_wired_dtm_normalizes_slope_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dtm = _write_dtm_plane(root / "dtm.tif")
            outs, merged = self._run_pair(root, "wired", dtm)
            frame = gpd.read_file(merged["file"])
            self.assertEqual(len(frame), 2)
            for _, row in frame.iterrows():
                self.assertEqual(row["point_count"], 16)
                self.assertEqual(row["first_return_count"], 20)
                self.assertEqual(row["n_returns"], 20)
                self.assertEqual(row["ground_count"], 4)
                self.assertAlmostEqual(
                    row["cover"], 16.0 / 20.0, places=9)
                self.assertAlmostEqual(row["frac_2_10m"], 1.0, places=6)
                self.assertAlmostEqual(row["p50"], 6.5, places=6)
            for tag in ("a", "b"):
                self.assertNotIn("unnormalized_dropped", outs[tag])

    def test_without_dtm_idw_removes_the_old_slope_bias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_dtm_plane(root / "dtm.tif")  # present but unwired
            _, merged = self._run_pair(root, "idw", None)
            frame = gpd.read_file(merged["file"])
            self.assertEqual(len(frame), 2)
            for _, row in frame.iterrows():
                self.assertAlmostEqual(
                    row["cover"], 16.0 / 20.0, places=9)
                self.assertGreaterEqual(row["p50"], 5.0)
                self.assertLessEqual(row["p50"], 7.0)
                self.assertAlmostEqual(row["frac_2_10m"], 1.0, places=6)

    def test_missing_dtm_falls_back_to_idw_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile = _slope_tile("s_c0000_r0000", root / "a.laz", 0.0)
            ctx = _tile_ctx(root / "s", crs="EPSG:32721")
            ctx["dtm_mosaic_path"] = str(root / "nope.tif")
            out = tile_grid_vegetation(tile, ctx)
            self.assertTrue(
                any("ground interpolation" in w
                    for w in out.get("warnings", [])))
            frame = gpd.read_file(out["output"])
            self.assertGreater(len(frame), 0)

    def test_corrupt_dtm_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "dtm.tif"
            bad.write_text("not a geotiff", encoding="utf-8")
            src = _write_cloud(
                root / "t.laz", [1.0] * 4, [1.0] * 4,
                [0.0, 0.0, 6.0, 7.0], [2, 2, 5, 5],
            )
            ctx = _tile_ctx(root / "s")
            ctx["dtm_mosaic_path"] = str(bad)
            with self.assertRaises(RuntimeError) as cm:
                tile_grid_vegetation(_tile_dict("t", src), ctx)
            self.assertIn("DTM sampling failed", str(cm.exception))

    def test_points_outside_dtm_are_nodata_not_absolute_heights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dtm = _write_dtm_plane(root / "dtm.tif")
            tile = _slope_tile("s_c0009_r0009", root / "far.laz", 900.0)
            ctx = _tile_ctx(root / "s", crs="EPSG:32721")
            ctx["dtm_mosaic_path"] = str(dtm)
            out = tile_grid_vegetation(tile, ctx)
            self.assertGreater(out.get("unnormalized_dropped", 0), 0)
            frame = gpd.read_file(out["output"])
            self.assertGreater(len(frame), 0)
            self.assertTrue((frame["n"] == 0).all())
            self.assertTrue((frame["na"] == 0).all())
            final = barrier_grid_vegetation(
                _barrier_ctx(root / "s", crs="EPSG:32721"))
            final_frame = gpd.read_file(final["file"])
            self.assertTrue((final_frame["cover"] == -9999.0).all())
            self.assertTrue((final_frame["p50"] == -9999.0).all())

    def test_dtm_path_injected_for_consumer(self) -> None:
        from lynceus.nodes.ports import PortType
        from lynceus.processing.steps import (
            _inject_input_paths,
            effective_node_caps,
        )

        def _posix(path: str) -> str:
            return path.replace("\\", "/")

        DTM = "lynceus.nodes.lidar.terrain.generate_dtm"
        VEG = "lynceus.nodes.lidar.analysis.grid_vegetation"

        def _caps_of(iid: str):
            module = {"d1": DTM, "gv": VEG}[iid]
            return module, effective_node_caps(module, None)

        edges = [("d1", "gv", PortType.RASTER, PortType.RASTER)]
        legacy = {"session_dir": "/s"}
        _inject_input_paths(legacy, VEG, edges, _caps_of, None, {})
        self.assertEqual(
            _posix(legacy["in1_path"]), "/s/dtm_mosaic.tif"
        )
        scoped = {"session_dir": "/s"}
        _inject_input_paths(scoped, VEG, edges, _caps_of, None, {"d1": "d1"})
        self.assertEqual(
            _posix(scoped["in1_path"]), "/s/d1/dtm_mosaic.tif"
        )

    def test_unconnected_optional_dtm_passes_required_gate(self) -> None:
        from lynceus.nodes.ports import PortType
        from lynceus.processing.controller import (
            PipelineCallbacks,
            PipelineController,
        )

        VEG = "lynceus.nodes.lidar.analysis.grid_vegetation"
        LOAD = "lynceus.nodes.lidar.source.load_las_laz"
        ctrl = PipelineController()
        ctrl._modules = {"gv": VEG, "load": LOAD}
        cb = PipelineCallbacks()
        wired_pc = [("load", "gv", PortType.POINT_CLOUD, PortType.POINT_CLOUD)]
        self.assertTrue(ctrl._check_required_ports(["gv"], wired_pc, cb, {}))
        self.assertFalse(ctrl._check_required_ports(["gv"], [], cb, {}))


class TileMergeDepsTests(unittest.TestCase):
    """Tiles consuming barrier finals wait for the provider merge."""

    DTM = "lynceus.nodes.lidar.terrain.generate_dtm"
    VEG = "lynceus.nodes.lidar.analysis.grid_vegetation"
    METRICS = "lynceus.nodes.lidar.analysis.grid_metrics"

    def _tasks(self, order, edges, modules):
        from lynceus.processing.steps import build_dag

        tiles = [{"tile_id": "t1", "file": "x.laz"}]
        return build_dag(
            order, edges, tiles, {"session_dir": "unused"},
            modules=modules, configs={},
        )

    def test_mosaic_edge_waits_for_merge(self) -> None:
        from lynceus.nodes.ports import PortType

        tasks = self._tasks(
            ["d1", "gv"],
            [("d1", "gv", PortType.RASTER, PortType.RASTER)],
            {"d1": self.DTM, "gv": self.VEG},
        )
        by_id = {t.task_id: t for t in tasks}
        self.assertEqual(by_id["gv|t1"].deps, {"d1|merge"})

    def test_stream_edge_keeps_tile_dep(self) -> None:
        from lynceus.nodes.ports import PortType

        tasks = self._tasks(
            ["m", "gv"],
            [("m", "gv", PortType.POINT_CLOUD, PortType.POINT_CLOUD)],
            {"m": self.METRICS, "gv": self.VEG},
        )
        by_id = {t.task_id: t for t in tasks}
        self.assertEqual(by_id["gv|t1"].deps, {"m|t1"})


if __name__ == "__main__":
    unittest.main()
