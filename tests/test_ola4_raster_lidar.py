"""Tests for dem_mosaic MemoryError fallback and Ola 4 Raster/SAR/LiDAR nodes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from affine import Affine

from lynceus.nodes.lidar.clean.transform_point_cloud import tile_transform_point_cloud
from lynceus.nodes.lidar.clean.voxel_downsample import tile_voxel_downsample
from lynceus.nodes.raster.ops.band_stack_split import barrier_band_stack_split
from lynceus.nodes.raster.ops.focal_filter import barrier_focal_filter
from lynceus.nodes.raster.ops.gap_fill_raster import barrier_gap_fill_raster
from lynceus.nodes.raster.ops.multiscale_tpi import barrier_multiscale_tpi
from lynceus.nodes.raster.ops.sample_raster_points import barrier_sample_raster_points
from lynceus.nodes.raster.ops.zonal_histogram import barrier_zonal_histogram
from lynceus.processing.imagery import _collection_band_table
from lynceus.processing.raster.mosaic import dem_mosaic


def _ctx(session: Path, iid: str, **kw) -> dict:
    d = {"session_dir": str(session), "node_iid": iid, "tile_scope": iid}
    d.update(kw)
    return d


def _write_test_raster(path: Path, arr: np.ndarray, *, res: float = 1.0, crs: str = "EPSG:32719", nodata: float = -9999.0) -> None:
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    count, h, w = arr.shape
    tr = Affine(res, 0.0, 500000.0, 0.0, -res, 4000000.0 + h * res)
    with rasterio.open(
        str(path), "w", driver="GTiff", height=h, width=w, count=count,
        dtype="float32", crs=crs, transform=tr, nodata=nodata,
    ) as ds:
        ds.write(arr.astype(np.float32))


class TestOla4RasterSarLidar(unittest.TestCase):
    def test_dem_mosaic_memory_error_falls_back_to_windowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_tif = root / "in.tif"
            out_tif = root / "out.tif"
            arr = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
            _write_test_raster(in_tif, arr)

            tripped = {"done": False}

            def _raise_once_then_pass(data, cx, cy):
                if not tripped["done"]:
                    tripped["done"] = True
                    raise MemoryError("simulated OOM on full array")
                return data * 2.0

            notes: list[str] = []
            with mock.patch("lynceus.processing.raster.mosaic._free_bytes_now", return_value=2 * 1024**3):
                _out, empty = dem_mosaic(
                    in_tif,
                    out_tif,
                    dem_fn=_raise_once_then_pass,
                    halo_cells=1,
                    copies=5.0,
                    memory_budget_bytes=0,
                    notes=notes,
                )
            self.assertFalse(empty)
            self.assertTrue(out_tif.is_file())
            with rasterio.open(out_tif) as ds:
                res = ds.read(1)
            np.testing.assert_allclose(res, arr * 2.0)
            self.assertTrue(any("windows" in n for n in notes))

    def test_sample_raster_at_points_and_zonal_histogram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dem = root / "dem.tif"
            cls_tif = root / "cls.tif"
            arr = np.full((10, 10), 42.5, dtype=np.float32)
            _write_test_raster(dem, arr, res=1.0)
            cls_arr = np.ones((10, 10), dtype=np.float32)
            cls_arr[:, 5:] = 2.0
            _write_test_raster(cls_tif, cls_arr, res=1.0)

            pts = gpd.GeoDataFrame(
                {"id": [1, 2]},
                geometry=[shapely.Point(500002.5, 4000005.5), shapely.Point(500007.5, 4000002.5)],
                crs="EPSG:32719",
            )
            pts_path = root / "pts.gpkg"
            pyogrio.write_dataframe(pts, str(pts_path), driver="GPKG", layer="pts")

            samp = barrier_sample_raster_points(
                _ctx(root, "sp1", in0_path=str(pts_path), in1_path=str(dem), in2_path=str(cls_tif), interpolation="nearest")
            )
            sgdf = pyogrio.read_dataframe(samp["file"])
            self.assertAlmostEqual(float(sgdf["dem"].iloc[0]), 42.5, places=3)
            self.assertEqual(int(round(float(sgdf["cls"].iloc[1]))), 2)

            polys = gpd.GeoDataFrame(
                {"zone": ["Z1"]},
                geometry=[shapely.box(500000.0, 4000000.0, 500010.0, 4000010.0)],
                crs="EPSG:32719",
            )
            poly_path = root / "zones.gpkg"
            pyogrio.write_dataframe(polys, str(poly_path), driver="GPKG", layer="zones")
            zh = barrier_zonal_histogram(
                _ctx(root, "zh1", in0_path=str(cls_tif), in1_path=str(poly_path), zone_id_field="zone")
            )
            zgdf = pyogrio.read_dataframe(zh["file"])
            self.assertAlmostEqual(float(zgdf["cls_1_pct"].iloc[0]), 50.0, places=1)
            self.assertAlmostEqual(float(zgdf["cls_2_pct"].iloc[0]), 50.0, places=1)
            tab = pd.read_csv(Path(zh["file"]).with_suffix(".csv"))
            self.assertEqual(len(tab), 2)

    def test_focal_band_stack_gap_fill_and_multiscale_tpi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r1 = root / "red.tif"
            r2 = root / "nir.tif"
            base = np.full((24, 24), 10.0, dtype=np.float32)
            base[10:14, 10:14] = 20.0
            base[12, 12] = -9999.0
            _write_test_raster(r1, base, res=1.0)
            _write_test_raster(r2, np.full((24, 24), 50.0, dtype=np.float32), res=1.0)

            foc = barrier_focal_filter(_ctx(root, "ff1", in0_path=str(r1), operation="median", window_size=3))
            with rasterio.open(foc["file"]) as ds:
                self.assertEqual(ds.shape, (24, 24))

            gf = barrier_gap_fill_raster(_ctx(root, "gf1", in0_path=str(r1), method="idw", max_search_distance_px=5.0))
            with rasterio.open(gf["file"]) as ds:
                filled = ds.read(1)
            self.assertNotEqual(float(filled[12, 12]), -9999.0)

            stk = barrier_band_stack_split(
                _ctx(root, "bs1", mode="stack", in0_path=gf["file"], in1_path=str(r2), band_names="red, nir")
            )
            with rasterio.open(stk["file"]) as ds:
                self.assertEqual(ds.count, 2)

            spl = barrier_band_stack_split(
                _ctx(root, "bs2", mode="split", in0_path=stk["file"], band_index=2)
            )
            with rasterio.open(spl["file"]) as ds:
                self.assertEqual(ds.count, 1)
                self.assertAlmostEqual(float(ds.read(1)[0, 0]), 50.0, places=2)

            tpi = barrier_multiscale_tpi(_ctx(root, "tpi1", in0_path=gf["file"], mode="tpi", radius_m=5.0))
            with rasterio.open(tpi["file"]) as ds:
                tpi_arr = ds.read(1)
            self.assertGreater(float(tpi_arr[11, 11]), 0.0)

            lf = barrier_multiscale_tpi(
                _ctx(root, "lf1", in0_path=gf["file"], mode="landforms", small_radius_m=3.0, large_radius_m=8.0)
            )
            with rasterio.open(lf["file"]) as ds:
                lf_arr = ds.read(1)
            valid_cls = lf_arr[lf_arr != -9999.0]
            self.assertTrue(((valid_cls >= 1.0) & (valid_cls <= 10.0)).all())

    def test_sar_collection_registered(self) -> None:
        table = _collection_band_table("sentinel-1-rtc")
        names = [row[0] for row in table]
        self.assertEqual(names, ["vv", "vh"])

    def test_transform_and_voxel_point_cloud(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            laz_in = root / "t1.laz"
            header = laspy.LasHeader(point_format=3, version="1.2")
            header.offsets = np.array([0.0, 0.0, 0.0])
            header.scales = np.array([0.001, 0.001, 0.001])
            las = laspy.LasData(header)
            las.x = np.array([0.1, 0.2, 5.1, 5.2])
            las.y = np.array([0.1, 0.2, 5.1, 5.2])
            las.z = np.array([1.1, 1.2, 5.1, 5.2])
            las.write(str(laz_in))

            tile = {"tile_id": "t1", "file": str(laz_in)}
            tr_res = tile_transform_point_cloud(
                tile,
                _ctx(root, "tr1", dx=10.0, dy=20.0, dz=5.0),
            )
            tr_las = laspy.read(tr_res["file"])
            self.assertAlmostEqual(float(tr_las.x[0]), 10.1, places=3)
            self.assertAlmostEqual(float(tr_las.z[0]), 6.1, places=3)

            vx_res = tile_voxel_downsample(
                tile,
                _ctx(root, "vx1", voxel_size_m=1.0, representative="nearest_to_center"),
            )
            self.assertEqual(vx_res["points"], 2)
            vx_las = laspy.read(vx_res["file"])
            self.assertEqual(len(vx_las.points), 2)

    def test_hydrology_vectorized_fill_d8_twi_fast(self) -> None:
        import time
        from lynceus.nodes.raster.ops.hydrology import (
            barrier_hydrology,
            d8_flow_accumulation,
            priority_flood_fill,
        )

        # 5x5 grid draining to (4, 2) with a central closed sink at (2, 2)
        dtm = np.array([
            [10, 10, 10, 10, 10],
            [10,  5,  5,  5, 10],
            [10,  5,  1,  5, 10],
            [10,  5,  4,  5, 10],
            [10, 10,  3, 10, 10],
        ], dtype=np.float64)
        valid = np.ones_like(dtm, dtype=bool)
        filled = priority_flood_fill(dtm, valid, epsilon=0.0)
        self.assertAlmostEqual(float(filled[2, 2]), 4.0, places=5)

        filled_eps = priority_flood_fill(dtm, valid, epsilon=1e-4)
        acc, _slope = d8_flow_accumulation(filled_eps, valid, 1.0, 1.0)
        # Outlet at (4, 2) drains the interior basin
        self.assertGreaterEqual(float(acc[4, 2]), 9.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yy, xx = np.mgrid[0:128, 0:128]
            bowl = (yy - 64) ** 2 + (xx - 64) ** 2 + 100.0
            bowl[60:68, 60:68] -= 50.0  # artificial depression
            dtm_tif = root / "bowl.tif"
            _write_test_raster(dtm_tif, bowl.astype(np.float32), res=1.0)
            t0 = time.perf_counter()
            out = barrier_hydrology(_ctx(root, "h1", in0_path=str(dtm_tif), output_product="twi"))
            dt = time.perf_counter() - t0
            self.assertLess(dt, 2.0)
            with rasterio.open(out["file"]) as ds:
                twi = ds.read(1)
            self.assertTrue(np.isfinite(twi).all())
