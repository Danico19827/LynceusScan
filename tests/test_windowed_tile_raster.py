# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Regression and parity tests for bounded-RAM windowed tile rasterization,
sub-blocked ground classification, fast budget refusal, and executor grid caps.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import laspy
import numpy as np
import rasterio

from lynceus.processing.tiler import _laz_backend

OX, OY = 643000.0, 6851000.0
CRS = "EPSG:32621"
NODATA = -9999.0


def _write_synthetic_laz(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    classification: np.ndarray | None = None,
    return_number: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
    scan_angle: np.ndarray | None = None,
    point_source_id: np.ndarray | None = None,
    point_format: int = 6,
) -> Path:
    header = laspy.LasHeader(point_format=point_format, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([float(np.min(x)) if x.size else 0.0,
                               float(np.min(y)) if y.size else 0.0,
                               0.0])
    rec = laspy.ScaleAwarePointRecord.zeros(
        len(x),
        point_format=header.point_format,
        scales=header.scales,
        offsets=header.offsets,
    )
    if len(x):
        rec.x = np.asarray(x, dtype=np.float64)
        rec.y = np.asarray(y, dtype=np.float64)
        rec.z = np.asarray(z, dtype=np.float64)
        if classification is not None:
            rec.classification = np.asarray(classification, dtype=np.uint8)
        if return_number is not None:
            rec.return_number = np.asarray(return_number, dtype=np.uint8)
        if intensity is not None:
            rec.intensity = np.asarray(intensity, dtype=np.uint16)
        if scan_angle is not None:
            if point_format >= 6:
                rec.scan_angle = np.asarray(scan_angle, dtype=np.int16)
            else:
                rec.scan_angle_rank = np.asarray(scan_angle, dtype=np.int8)
        if point_source_id is not None:
            rec.point_source_id = np.asarray(point_source_id, dtype=np.uint16)
    with laspy.open(
        str(path), mode="w", header=header, laz_backend=_laz_backend()
    ) as writer:
        writer.write_points(rec)
    return path


def _make_tile(
    tile_id: str,
    laz_path: Path,
    *,
    x0: float = OX,
    y0: float = OY,
    size_m: float = 100.0,
    point_count: int = 0,
) -> dict:
    return {
        "tile_id": tile_id,
        "file": str(laz_path),
        "core_x_min": x0,
        "core_x_max": x0 + size_m,
        "core_y_min": y0,
        "core_y_max": y0 + size_m,
        "grid_ox": OX,
        "grid_oy": OY,
        "point_count": point_count,
    }


def _read_tif(path: str | Path):
    with rasterio.open(str(path)) as src:
        return (
            src.read(1),
            src.transform,
            str(src.crs) if src.crs else None,
            src.nodata,
            dict(src.tags()),
        )


def _scene_points(
    *,
    size_m: float = 100.0,
    step_m: float = 0.5,
    sparse_corner_only: bool = False,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    if sparse_corner_only:
        # Points strictly inside top-left 16x16 m corner so other 256-windows stay empty
        xs = OX + np.arange(1.0, 15.0, step_m)
        ys = OY + size_m - 15.0 + np.arange(0.5, 14.0, step_m)
    else:
        xs = OX + np.arange(-2.0, size_m + 2.0, step_m)
        ys = OY + np.arange(-2.0, size_m + 2.0, step_m)
    gx, gy = np.meshgrid(xs, ys)
    x = gx.ravel()
    y = gy.ravel()
    n = x.size
    terrain = 100.0 + 0.03 * (x - OX) + 0.02 * (y - OY) + 0.4 * np.sin((x - OX) * 0.15)
    is_ground = (np.arange(n) % 3) == 0
    z = np.where(is_ground, terrain, terrain + 3.0 + rng.uniform(0.0, 4.0, size=n))
    cls = np.where(is_ground, 2, 5).astype(np.uint8)
    ret_num = np.where((np.arange(n) % 2) == 0, 1, 2).astype(np.uint8)
    intensity = (800 + (np.arange(n) * 37) % 1200).astype(np.uint16)
    scan_deg = ((np.arange(n) % 31) - 15).astype(np.float64)
    scan_fmt6 = np.round(scan_deg / 0.006).astype(np.int16)
    scan_rank = scan_deg.astype(np.int8)
    flightline = (10 + (np.arange(n) % 4)).astype(np.uint16)
    return {
        "x": x,
        "y": y,
        "z": z,
        "classification": cls,
        "return_number": ret_num,
        "intensity": intensity,
        "scan_fmt6": scan_fmt6,
        "scan_rank": scan_rank,
        "flightline": flightline,
    }


class AdmitGridFastFailTests(unittest.TestCase):
    """_admit_grid fails immediately when estimated_bytes > configured."""

    def test_fast_fails_without_sleep_when_above_configured(self) -> None:
        from lynceus.processing.raster import budget as budget_mod

        configured = 100 * 1024 * 1024
        estimated = 200 * 1024 * 1024
        with (
            mock.patch("lynceus.processing.raster._free_bytes_now", return_value=8 * 1024**3),
            mock.patch("time.sleep") as sleep_mock,
        ):
            with self.assertRaises(ValueError) as ctx_err:
                budget_mod._admit_grid(estimated, configured, "oversized test grid")
        self.assertIn("per-worker grid budget", str(ctx_err.exception))
        sleep_mock.assert_not_called()

    def test_retries_and_succeeds_when_transient_low_free_ram(self) -> None:
        from lynceus.processing.raster import budget as budget_mod

        configured = 100 * 1024 * 1024
        estimated = 80 * 1024 * 1024
        free_seq = iter([0, 2 * 1024**3])
        with (
            mock.patch("lynceus.processing.raster._free_bytes_now", side_effect=free_seq),
            mock.patch.object(budget_mod, "_GRID_BUDGET_RETRY_S", 0.0),
            mock.patch("time.sleep") as sleep_mock,
        ):
            out_budget = budget_mod._admit_grid(
                estimated, configured, "recoverable grid"
            )
        self.assertEqual(out_budget, configured)
        self.assertEqual(sleep_mock.call_count, 1)


class NodeWindowedParityTests(unittest.TestCase):
    """Exact pixel & metadata parity between direct and forced windowed node paths."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wintile_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

        sc = _scene_points(size_m=100.0, step_m=0.5)
        self.full_laz = _write_synthetic_laz(
            self.tmp / "full.laz",
            sc["x"],
            sc["y"],
            sc["z"],
            classification=sc["classification"],
            return_number=sc["return_number"],
            intensity=sc["intensity"],
            scan_angle=sc["scan_fmt6"],
            point_source_id=sc["flightline"],
            point_format=6,
        )
        self.full_n = int(sc["x"].size)

        # Format 2 with scan_angle_rank, no ground class (all cls=1)
        self.fmt2_noground_laz = _write_synthetic_laz(
            self.tmp / "fmt2_nognd.laz",
            sc["x"],
            sc["y"],
            sc["z"],
            classification=np.ones_like(sc["classification"]),
            return_number=sc["return_number"],
            intensity=sc["intensity"],
            scan_angle=sc["scan_rank"],
            point_source_id=sc["flightline"],
            point_format=2,
        )

        # Sparse corner tile (only one 256x256 window occupied inside 400x400 grid)
        sp = _scene_points(size_m=100.0, step_m=0.5, sparse_corner_only=True)
        self.sparse_laz = _write_synthetic_laz(
            self.tmp / "sparse.laz",
            sp["x"],
            sp["y"],
            sp["z"],
            classification=sp["classification"],
            return_number=sp["return_number"],
            intensity=sp["intensity"],
            scan_angle=sp["scan_fmt6"],
            point_source_id=sp["flightline"],
            point_format=6,
        )
        self.sparse_n = int(sp["x"].size)

        # Completely empty tile
        self.empty_laz = _write_synthetic_laz(
            self.tmp / "empty.laz",
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            classification=np.empty(0, dtype=np.uint8),
            point_format=6,
        )

    def _ctx(self, sub: str, budget_bytes: int, **extra) -> dict:
        sdir = self.tmp / sub
        sdir.mkdir(parents=True, exist_ok=True)
        ctx = {
            "session_dir": str(sdir),
            "crs": CRS,
            "nodata_value": NODATA,
            "_raster_grid_memory_budget_bytes": budget_bytes,
        }
        ctx.update(extra)
        return ctx

    def _assert_parity(self, d_res: dict, w_res: dict, label: str) -> None:
        da, dt, dcrs, dnd, dtags = _read_tif(d_res["output"])
        wa, wt, wcrs, wnd, wtags = _read_tif(w_res["output"])
        self.assertEqual(da.shape, wa.shape, label)
        self.assertEqual(tuple(dt), tuple(wt), label)
        self.assertEqual(dcrs, wcrs, label)
        self.assertEqual(dnd, wnd, label)
        self.assertTrue(
            np.allclose(da, wa, rtol=0.0, atol=1e-5, equal_nan=True),
            f"{label}: max abs diff {float(np.max(np.abs(da - wa)))}",
        )
        for tag_key in ("lynceus_valid_box", "lynceus_occ"):
            if tag_key in dtags or tag_key in wtags:
                self.assertEqual(dtags.get(tag_key), wtags.get(tag_key), f"{label}:{tag_key}")

    def test_generate_dtm_parity_all_reducers_and_edge_cases(self) -> None:
        from lynceus.nodes.lidar.terrain.generate_dtm import tile_generate_dtm

        tile = _make_tile("dtm_tile", self.full_laz, point_count=self.full_n)
        # 100 m / 0.25 m = 400x400 cells (~4.88 MiB at 32 B/cell -> windowed at 512 KiB)
        for method in ("min", "mean", "median", "idw", "max"):
            with self.subTest(method=method):
                d = tile_generate_dtm(
                    tile,
                    self._ctx(f"dtm_d_{method}", 64 * 1024 * 1024, resolution=0.25, interpolation_method=method),
                )
                w = tile_generate_dtm(
                    tile,
                    self._ctx(f"dtm_w_{method}", 512 * 1024, resolution=0.25, interpolation_method=method),
                )
                self._assert_parity(d, w, f"dtm_{method}")

        # Degraded (no class 2 ground points -> falls back to all points)
        nognd_tile = _make_tile("dtm_nognd", self.fmt2_noground_laz, point_count=self.full_n)
        d_ng = tile_generate_dtm(
            nognd_tile,
            self._ctx("dtm_d_ng", 64 * 1024 * 1024, resolution=0.25, interpolation_method="min"),
        )
        w_ng = tile_generate_dtm(
            nognd_tile,
            self._ctx("dtm_w_ng", 512 * 1024, resolution=0.25, interpolation_method="min"),
        )
        self._assert_parity(d_ng, w_ng, "dtm_degraded_no_ground")
        self.assertTrue(w_ng.get("warnings"))

        # Empty points
        empty_tile = _make_tile("dtm_empty", self.empty_laz, point_count=0)
        d_em = tile_generate_dtm(
            empty_tile,
            self._ctx("dtm_d_empty", 64 * 1024 * 1024, resolution=0.25),
        )
        w_em = tile_generate_dtm(
            empty_tile,
            self._ctx("dtm_w_empty", 512 * 1024, resolution=0.25),
        )
        self._assert_parity(d_em, w_em, "dtm_empty")
        wa, *_ = _read_tif(w_em["output"])
        self.assertTrue(np.all(wa == NODATA))

    def test_generate_dsm_parity(self) -> None:
        from lynceus.nodes.lidar.terrain.generate_dsm import tile_generate_dsm

        tile = _make_tile("dsm_tile", self.full_laz, point_count=self.full_n)
        for method in ("max", "mean", "idw"):
            with self.subTest(method=method):
                d = tile_generate_dsm(
                    tile,
                    self._ctx(f"dsm_d_{method}", 64 * 1024 * 1024, resolution=0.25, interpolation_method=method),
                )
                w = tile_generate_dsm(
                    tile,
                    self._ctx(f"dsm_w_{method}", 512 * 1024, resolution=0.25, interpolation_method=method),
                )
                self._assert_parity(d, w, f"dsm_{method}")

    def test_point_density_parity_variants_and_empty_as_zero_windows(self) -> None:
        from lynceus.nodes.lidar.analysis.point_density import tile_point_density

        tile = _make_tile("dens_tile", self.full_laz, point_count=self.full_n)
        for empty_zero in (False, True):
            for units in ("per_m2", "per_cell"):
                for rmode in ("all", "first_returns", "ground"):
                    label = f"dens_{rmode}_{units}_ez{empty_zero}"
                    with self.subTest(label=label):
                        d = tile_point_density(
                            tile,
                            self._ctx(
                                f"d_{label}",
                                64 * 1024 * 1024,
                                resolution=0.25,
                                return_mode=rmode,
                                units=units,
                                empty_as_zero=empty_zero,
                            ),
                        )
                        w = tile_point_density(
                            tile,
                            self._ctx(
                                f"w_{label}",
                                512 * 1024,
                                resolution=0.25,
                                return_mode=rmode,
                                units=units,
                                empty_as_zero=empty_zero,
                            ),
                        )
                        self._assert_parity(d, w, label)

        # Sparse tile leaves entire 256x256 windows empty: verify empty_as_zero fills 0.0 in empty windows too
        sparse_tile = _make_tile("dens_sparse", self.sparse_laz, point_count=self.sparse_n)
        d_sp = tile_point_density(
            sparse_tile,
            self._ctx("dens_d_sp", 64 * 1024 * 1024, resolution=0.25, empty_as_zero=True, return_mode="ground"),
        )
        w_sp = tile_point_density(
            sparse_tile,
            self._ctx("dens_w_sp", 512 * 1024, resolution=0.25, empty_as_zero=True, return_mode="ground"),
        )
        self._assert_parity(d_sp, w_sp, "dens_sparse_empty_windows_zero")

    def test_canopy_penetration_parity(self) -> None:
        from lynceus.nodes.lidar.analysis.canopy_penetration import (
            tile_canopy_penetration,
        )

        tile = _make_tile("cp_tile", self.full_laz, point_count=self.full_n)
        d = tile_canopy_penetration(
            tile, self._ctx("cp_d", 64 * 1024 * 1024, resolution=0.25)
        )
        w = tile_canopy_penetration(
            tile, self._ctx("cp_w", 512 * 1024, resolution=0.25)
        )
        self._assert_parity(d, w, "canopy_penetration")

        nognd = _make_tile("cp_nognd", self.fmt2_noground_laz, point_count=self.full_n)
        d_ng = tile_canopy_penetration(
            nognd, self._ctx("cp_d_ng", 64 * 1024 * 1024, resolution=0.25)
        )
        w_ng = tile_canopy_penetration(
            nognd, self._ctx("cp_w_ng", 512 * 1024, resolution=0.25)
        )
        self._assert_parity(d_ng, w_ng, "canopy_penetration_noground")
        self.assertTrue(w_ng.get("warnings"))

    def test_intensity_ortho_parity_scan_angle_variants(self) -> None:
        from lynceus.nodes.lidar.analysis.intensity_ortho import tile_intensity_ortho

        for name, laz_p, norm in (
            ("fmt6_norm", self.full_laz, True),
            ("fmt6_raw", self.full_laz, False),
            ("fmt2_norm", self.fmt2_noground_laz, True),
        ):
            tile = _make_tile(f"int_{name}", laz_p, point_count=self.full_n)
            with self.subTest(name=name):
                d = tile_intensity_ortho(
                    tile,
                    self._ctx(f"int_d_{name}", 64 * 1024 * 1024, resolution=0.25, normalize_scan_angle=norm),
                )
                w = tile_intensity_ortho(
                    tile,
                    self._ctx(f"int_w_{name}", 512 * 1024, resolution=0.25, normalize_scan_angle=norm),
                )
                self._assert_parity(d, w, f"intensity_{name}")

        # Format 0 without scan_angle or scan_angle_rank? Create fmt 0 with no scan_angle if possible;
        # format 2 always includes scan_angle_rank, whereas point_format=0 also includes scan_angle_rank.
        # Verify normalize=True on empty tile does not crash and matches direct.
        empty_tile = _make_tile("int_empty", self.empty_laz, point_count=0)
        d_em = tile_intensity_ortho(
            empty_tile,
            self._ctx("int_d_empty", 64 * 1024 * 1024, resolution=0.25, normalize_scan_angle=True),
        )
        w_em = tile_intensity_ortho(
            empty_tile,
            self._ctx("int_w_empty", 512 * 1024, resolution=0.25, normalize_scan_angle=True),
        )
        self._assert_parity(d_em, w_em, "intensity_empty")

    def test_flightline_coverage_parity(self) -> None:
        from lynceus.nodes.lidar.analysis.flightline_coverage import (
            tile_flightline_coverage,
        )

        tile = _make_tile("fl_tile", self.full_laz, point_count=self.full_n)
        for mode in ("coverage", "density"):
            with self.subTest(mode=mode):
                d = tile_flightline_coverage(
                    tile,
                    self._ctx(f"fl_d_{mode}", 64 * 1024 * 1024, resolution=0.25, mode=mode),
                )
                w = tile_flightline_coverage(
                    tile,
                    self._ctx(f"fl_w_{mode}", 512 * 1024, resolution=0.25, mode=mode),
                )
                self._assert_parity(d, w, f"flightline_{mode}")


class OversizedSupertileTests(unittest.TestCase):
    """Reproduce the real-world 800 m x 800 m _x08 supertile failure at 0.1 m."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="supertile_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

        # Two distant pockets inside an 800 m x 800 m supertile (1,953 MiB raw grid at 0.1 m)
        xs_a = OX + 10.0 + np.arange(0.05, 10.0, 0.25)
        ys_a = OY + 10.0 + np.arange(0.05, 10.0, 0.25)
        gx_a, gy_a = np.meshgrid(xs_a, ys_a)

        xs_b = OX + 770.0 + np.arange(0.05, 10.0, 0.25)
        ys_b = OY + 770.0 + np.arange(0.05, 10.0, 0.25)
        gx_b, gy_b = np.meshgrid(xs_b, ys_b)

        xa, ya = gx_a.ravel(), gy_a.ravel()
        xb, yb = gx_b.ravel(), gy_b.ravel()

        # Both ground (cls=2, z=100) and canopy (cls=5, z=115) in each corner
        x = np.concatenate([xa, xa, xb, xb])
        y = np.concatenate([ya, ya, yb, yb])
        z = np.concatenate([
            np.full(xa.size, 100.0),
            np.full(xa.size, 115.0),
            np.full(xb.size, 200.0),
            np.full(xb.size, 220.0),
        ])
        cls = np.concatenate([
            np.full(xa.size, 2, dtype=np.uint8),
            np.full(xa.size, 5, dtype=np.uint8),
            np.full(xb.size, 2, dtype=np.uint8),
            np.full(xb.size, 5, dtype=np.uint8),
        ])
        ret_num = np.ones(x.size, dtype=np.uint8)
        intensity = np.full(x.size, 1000, dtype=np.uint16)
        scan_fmt6 = np.zeros(x.size, dtype=np.int16)
        flightline = np.concatenate([
            np.full(xa.size * 2, 1, dtype=np.uint16),
            np.full(xb.size * 2, 2, dtype=np.uint16),
        ])

        self.laz_path = _write_synthetic_laz(
            self.tmp / "bf21d927_C0288_R0016_x08.laz",
            x,
            y,
            z,
            classification=cls,
            return_number=ret_num,
            intensity=intensity,
            scan_angle=scan_fmt6,
            point_source_id=flightline,
            point_format=6,
        )
        self.tile = _make_tile(
            "bf21d927_C0288_R0016_x08",
            self.laz_path,
            x0=OX,
            y0=OY,
            size_m=800.0,
            point_count=int(x.size),
        )

    def test_x08_supertile_at_01m_completes_under_628_and_64_mib(self) -> None:
        from lynceus.nodes.lidar.analysis.canopy_penetration import (
            tile_canopy_penetration,
        )
        from lynceus.nodes.lidar.analysis.flightline_coverage import (
            tile_flightline_coverage,
        )
        from lynceus.nodes.lidar.analysis.intensity_ortho import tile_intensity_ortho
        from lynceus.nodes.lidar.analysis.point_density import tile_point_density
        from lynceus.nodes.lidar.terrain.generate_dsm import tile_generate_dsm
        from lynceus.nodes.lidar.terrain.generate_dtm import tile_generate_dtm
        from lynceus.processing.raster import finish_mosaic

        for budget_mib in (628, 64):
            budget = budget_mib * 1024 * 1024
            sdir = self.tmp / f"s_{budget_mib}"
            sdir.mkdir()
            ctx = {
                "session_dir": str(sdir),
                "crs": CRS,
                "nodata_value": NODATA,
                "resolution": 0.1,
                "_raster_grid_memory_budget_bytes": budget,
            }
            dtm_res = tile_generate_dtm(self.tile, ctx)
            dsm_res = tile_generate_dsm(self.tile, ctx)

            dtm_arr, _, _, dtm_nd, dtm_tags = _read_tif(dtm_res["output"])
            dsm_arr, _, _, dsm_nd, _ = _read_tif(dsm_res["output"])
            self.assertEqual(dtm_arr.shape, (8000, 8000))
            self.assertEqual(dsm_arr.shape, (8000, 8000))
            self.assertEqual(dtm_nd, NODATA)
            self.assertEqual(dsm_nd, NODATA)
            self.assertIn("lynceus_valid_box", dtm_tags)
            self.assertIn("lynceus_occ", dtm_tags)

            dtm_valid = dtm_arr != NODATA
            dsm_valid = dsm_arr != NODATA
            self.assertTrue(dtm_valid.any())
            self.assertTrue(dsm_valid.any())
            self.assertEqual(float(np.min(dtm_arr[dtm_valid])), 100.0)
            self.assertEqual(float(np.max(dtm_arr[dtm_valid])), 200.0)
            self.assertEqual(float(np.min(dsm_arr[dsm_valid])), 115.0)
            self.assertEqual(float(np.max(dsm_arr[dsm_valid])), 220.0)

            mosaic_out = self.tmp / f"dtm_mosaic_{budget_mib}.tif"
            finish_mosaic(
                [dtm_res["output"]],
                mosaic_out,
                crs=CRS,
                nodata=NODATA,
                resolution=0.1,
                crop_to_valid=True,
                memory_budget_bytes=budget,
            )
            mos_arr, *_ = _read_tif(mosaic_out)
            mos_valid = mos_arr != NODATA
            self.assertTrue(mos_valid.any())
            self.assertLess(mos_arr.shape[0], 8000)

        # Also exercise the 4 analysis rasterizers on the 0.1 m supertile under 64 MiB
        s64 = self.tmp / "s_analysis_64"
        s64.mkdir()
        ctx64 = {
            "session_dir": str(s64),
            "crs": CRS,
            "nodata_value": NODATA,
            "resolution": 0.1,
            "_raster_grid_memory_budget_bytes": 64 * 1024 * 1024,
        }
        for fn in (
            tile_point_density,
            tile_canopy_penetration,
            tile_intensity_ortho,
            tile_flightline_coverage,
        ):
            res = fn(self.tile, ctx64)
            arr, *_ = _read_tif(res["output"])
            self.assertEqual(arr.shape, (8000, 8000), fn.__name__)


class SubbandPointCapOverflowTests(unittest.TestCase):
    """Tiny point_mem_cap_bytes triggers recursive sub-band splitting without changing pixels."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="subband_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_recursive_subbanding_matches_uncapped_all_reducers(self) -> None:
        from lynceus.processing.raster import tile_grid_geometry, write_windowed_tile_raster

        tile = {
            "tile_id": "sb_tile",
            "core_x_min": 0.0,
            "core_x_max": 80.0,
            "core_y_min": 0.0,
            "core_y_max": 80.0,
            "grid_ox": 0.0,
            "grid_oy": 0.0,
        }
        transform, cols, rows = tile_grid_geometry(tile, 0.1)  # 800 x 800 grid -> 4x4 256-windows
        rng = np.random.default_rng(7)
        n = 5000
        x = rng.uniform(0.0, 80.0, size=n)
        y = rng.uniform(0.0, 80.0, size=n)
        z = 50.0 + 0.1 * x + rng.normal(0.0, 1.5, size=n)
        flight = rng.integers(1, 5, size=n, dtype=np.uint16)
        is_gnd = rng.integers(0, 2, size=n, dtype=np.uint8)

        for reducer, vals in (
            ("min", z),
            ("max", z),
            ("mean", z),
            ("mean_f32", z),
            ("median", z),
            ("idw", z),
            ("count", None),
            ("unique", flight),
            ("ratio", is_gnd),
        ):
            def _make_iter(v_arr):
                def _iter(extent_fn):
                    for start in range(0, n, 1000):
                        sl = slice(start, start + 1000)
                        m = extent_fn(x[sl], y[sl])
                        yield x[sl][m], y[sl][m], (v_arr[sl][m] if v_arr is not None else None)
                return _iter

            with self.subTest(reducer=reducer):
                ref_p = self.tmp / f"ref_{reducer}.tif"
                sub_p = self.tmp / f"sub_{reducer}.tif"
                write_windowed_tile_raster(
                    ref_p,
                    transform,
                    cols,
                    rows,
                    _make_iter(vals),
                    reducer=reducer,
                    crs=CRS,
                    nodata=NODATA,
                    memory_budget_bytes=512 * 1024,
                    point_mem_cap_bytes=16 * 1024 * 1024,
                )
                write_windowed_tile_raster(
                    sub_p,
                    transform,
                    cols,
                    rows,
                    _make_iter(vals),
                    reducer=reducer,
                    crs=CRS,
                    nodata=NODATA,
                    memory_budget_bytes=512 * 1024,
                    point_mem_cap_bytes=1024,
                )
                ra, rt, _, rnd, _ = _read_tif(ref_p)
                sa, st, _, snd, _ = _read_tif(sub_p)
                self.assertEqual(tuple(rt), tuple(st))
                self.assertEqual(rnd, snd)
                self.assertTrue(
                    np.allclose(ra, sa, rtol=0.0, atol=1e-5, equal_nan=True),
                    reducer,
                )


class GroundFilterChunkedTests(unittest.TestCase):
    """All 5 ground classification nodes complete and classify accurately under tight budget."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gfchunk_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

        # 120 m x 120 m tile at 0.5 m -> 241 x 241 (~5.3 MiB at 96 B/pt) > 3 MiB budget
        xs = OX + np.arange(0.25, 120.0, 0.5)
        ys = OY + np.arange(0.25, 120.0, 0.5)
        gx, gy = np.meshgrid(xs, ys)
        gx_f, gy_f = gx.ravel(), gy.ravel()

        # Ground plane at z=100, plus a 15 m canopy clump in the middle
        is_canopy = ((gx_f - (OX + 60.0)) ** 2 + (gy_f - (OY + 60.0)) ** 2) < 18.0**2
        # Keep ground points underneath canopy too so canopy is clearly elevated above local ground
        x = np.concatenate([gx_f, gx_f[is_canopy] + 0.05])
        y = np.concatenate([gy_f, gy_f[is_canopy] + 0.05])
        z = np.concatenate([
            np.full(gx_f.size, 100.0),
            np.full(int(is_canopy.sum()), 115.0),
        ])
        cls = np.ones(x.size, dtype=np.uint8)
        self.laz_path = _write_synthetic_laz(
            self.tmp / "gf_in.laz", x, y, z, classification=cls, point_format=6
        )
        self.tile = _make_tile(
            "gf_tile", self.laz_path, x0=OX, y0=OY, size_m=120.0, point_count=int(x.size)
        )

    def test_all_five_classifiers_succeed_under_3mib_budget(self) -> None:
        from lynceus.nodes.lidar.terrain.classify_ground_atin import (
            tile_classify_ground_atin,
        )
        from lynceus.nodes.lidar.terrain.classify_ground_csf import (
            tile_classify_ground_csf,
        )
        from lynceus.nodes.lidar.terrain.classify_ground_mcc import (
            tile_classify_ground_mcc,
        )
        from lynceus.nodes.lidar.terrain.classify_ground_pmf import (
            tile_classify_ground_pmf,
        )
        from lynceus.nodes.lidar.terrain.classify_ground_smrf import (
            tile_classify_ground_smrf,
        )

        cases = [
            ("pmf", tile_classify_ground_pmf, {"pmf_cell_size": 0.5, "pmf_max_window_m": 4.0}),
            ("csf", tile_classify_ground_csf, {"csf_resolution": 0.5, "csf_iterations": 200}),
            ("smrf", tile_classify_ground_smrf, {"smrf_cell_size": 0.5, "smrf_window_m": 6.0}),
            ("mcc", tile_classify_ground_mcc, {"mcc_cell_size": 0.5, "mcc_domains": 2, "mcc_iterations": 3}),
            ("atin", tile_classify_ground_atin, {"atin_cell_size": 0.5, "atin_seed_m": 10.0, "atin_iterations": 4}),
        ]
        for name, fn, extra in cases:
            with self.subTest(classifier=name):
                sdir = self.tmp / f"s_{name}"
                sdir.mkdir()
                ctx = {
                    "session_dir": str(sdir),
                    "_raster_grid_memory_budget_bytes": 3 * 1024 * 1024,
                    **extra,
                }
                res = fn(self.tile, ctx)
                out_laz = Path(res["output"])
                self.assertTrue(out_laz.is_file(), name)
                with laspy.open(str(out_laz), laz_backend=_laz_backend()) as reader:
                    pts = reader.read()
                    z = np.asarray(pts.z)
                    c = np.asarray(pts.classification)
                ground_pts = z < 105.0
                canopy_pts = z > 110.0
                self.assertTrue((c[ground_pts] == 2).all(), f"{name}: ground pts missed")
                self.assertTrue((c[canopy_pts] != 2).all(), f"{name}: canopy misclassified as ground")


class ExecutorTileGridBudgetCapTests(unittest.TestCase):
    """_tile_grid_bytes and _task_est_bytes cap oversized tile grids at worker_budget."""

    def test_oversized_tile_grid_capped_only_when_worker_budget_given(self) -> None:
        from lynceus.processing.executor import (
            _BYTES_PER_POINT_EST,
            _task_est_bytes,
            _tile_grid_bytes,
        )
        from lynceus.processing.steps import Task

        supertile = {
            "tile_id": "bf21d927_C0288_R0016_x08",
            "core_x_min": 0.0,
            "core_x_max": 800.0,
            "core_y_min": 0.0,
            "core_y_max": 800.0,
        }
        ctx = {"session_dir": "unused"}
        task = Task(
            task_id="t1",
            iid="n1",
            module_id="lynceus.nodes.lidar.terrain.generate_dtm",
            kind="tile",
            fn=lambda *_: None,
            args=(supertile, ctx),
            tile_id=supertile["tile_id"],
            weight=50_000,
            grid_bpc=32.0,
            grid_res_m=0.1,
        )

        raw_expected = 8000 * 8000 * 32
        worker_budget = 628 * 1024 * 1024

        self.assertEqual(_tile_grid_bytes(task), raw_expected)
        self.assertEqual(_tile_grid_bytes(task, worker_budget), worker_budget)
        self.assertEqual(
            _task_est_bytes(task),
            50_000 * _BYTES_PER_POINT_EST + raw_expected,
        )
        self.assertEqual(
            _task_est_bytes(task, worker_budget),
            50_000 * _BYTES_PER_POINT_EST + worker_budget,
        )

        # Small tile stays below worker_budget in both modes
        small_tile = {
            "tile_id": "small",
            "core_x_min": 0.0,
            "core_x_max": 100.0,
            "core_y_min": 0.0,
            "core_y_max": 100.0,
        }
        small_task = Task(
            task_id="t2",
            iid="n1",
            module_id="lynceus.nodes.lidar.terrain.generate_dtm",
            kind="tile",
            fn=lambda *_: None,
            args=(small_tile, ctx),
            tile_id="small",
            weight=1_000,
            grid_bpc=32.0,
            grid_res_m=1.0,
        )
        self.assertEqual(_tile_grid_bytes(small_task, worker_budget), 100 * 100 * 32)


if __name__ == "__main__":
    unittest.main()
