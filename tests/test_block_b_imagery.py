# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Verification suite for Bloque B (Satellite/Multiband Imagery, STAC COG
fetching, Cloud & Shadow Mask, Spectral Index streaming/auto-bands, and
2D RGB composite viewing)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np


def _write_band_tif(
    path: Path,
    arr: np.ndarray,
    *,
    west: float = 500000.0,
    north: float = 4900100.0,
    res: float = 10.0,
    crs: str = "EPSG:32619",
    nodata: float | int | None = None,
    dtype: str = "uint16",
    descriptions: tuple[str, ...] = (),
) -> None:
    import rasterio
    from affine import Affine

    stack = arr[np.newaxis, :, :] if arr.ndim == 2 else arr
    _, h, w = stack.shape
    tr = Affine.translation(west, north) * Affine.scale(res, -res)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=stack.shape[0],
        dtype=dtype,
        crs=crs,
        transform=tr,
        nodata=nodata,
    ) as dst:
        dst.write(stack.astype(dtype))
        for idx, desc in enumerate(descriptions, start=1):
            if desc:
                dst.set_band_description(idx, desc)


class BandMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_aliases_sidecar_and_detect_rgb_composites(self) -> None:
        from lynceus.processing.imagery import (
            band_map_for_raster,
            detect_rgb_composites,
            normalize_band_name,
            write_bands_sidecar,
        )

        self.assertEqual(normalize_band_name("B02"), "blue")
        self.assertEqual(normalize_band_name("rededge1"), "rededge")
        self.assertEqual(normalize_band_name("QA_PIXEL"), "qa_pixel")

        one = self.root / "one.tif"
        _write_band_tif(one, np.ones((4, 4), dtype=np.float32), dtype="float32", nodata=-9999.0)
        self.assertEqual(detect_rgb_composites(one), [])

        three = self.root / "rgb.tif"
        _write_band_tif(three, np.ones((3, 4, 4), dtype=np.uint8), dtype="uint8")
        opts3 = detect_rgb_composites(three)
        self.assertEqual([o[0] for o in opts3], ["true_color", "single_band"])
        self.assertEqual(opts3[0][2], (1, 2, 3))

        s2 = self.root / "s2.tif"
        _write_band_tif(s2, np.ones((6, 4, 4), dtype=np.float32), dtype="float32", nodata=-9999.0)
        write_bands_sidecar(
            s2,
            {
                "sensor": "sentinel-2-l2a",
                "bands": [
                    {"index": 1, "name": "blue"},
                    {"index": 2, "name": "green"},
                    {"index": 3, "name": "red"},
                    {"index": 4, "name": "nir"},
                    {"index": 5, "name": "swir16"},
                    {"index": 6, "name": "scl"},
                ],
            },
        )
        self.assertEqual(band_map_for_raster(s2)["nir"], 4)
        opts_s2 = detect_rgb_composites(s2)
        self.assertEqual(
            [(k, b) for k, _lbl, b in opts_s2],
            [
                ("true_color", (3, 2, 1)),
                ("false_color", (4, 3, 2)),
                ("agriculture", (5, 4, 1)),
                ("land_water", (4, 5, 3)),
                ("swir", (5, 4, 3)),
                ("single_band", None),
            ],
        )


class InputImageryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sentinel2_safe_and_zip_pb04_calibration(self) -> None:
        import rasterio

        from lynceus.nodes.imagery.input_imagery import barrier_input_imagery
        from lynceus.processing.imagery import band_map_for_raster

        safe = self.root / "S2A_MSIL2A_20250201.SAFE"
        img_dir = safe / "GRANULE" / "L2A_T19H" / "IMG_DATA"
        mtd = safe / "MTD_MSIL2A.xml"
        mtd.parent.mkdir(parents=True, exist_ok=True)
        mtd.write_text(
            "<n1:Level-2A_User_Product xmlns:n1='https://psd-14.sentinel2.eo.esa.int'>"
            "<n1:General_Info><Product_Info><PRODUCT_START_TIME>2025-02-01T14:30:00Z</PRODUCT_START_TIME>"
            "<QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE></QUANTIFICATION_VALUES_LIST>"
            "<Radiometric_Offset_List><BOA_ADD_OFFSET band_id='0'>-1000</BOA_ADD_OFFSET></Radiometric_Offset_List>"
            "</Product_Info></n1:General_Info></n1:Level-2A_User_Product>",
            encoding="utf-8",
        )

        # 10m 4x4 grids (40x40 m at 500000..500040, 4900060..4900100).
        _write_band_tif(img_dir / "R10m" / "T19H_B02_10m.tif", np.full((4, 4), 2000, dtype=np.uint16), res=10.0)
        _write_band_tif(img_dir / "R10m" / "T19H_B03_10m.tif", np.full((4, 4), 2500, dtype=np.uint16), res=10.0)
        _write_band_tif(img_dir / "R10m" / "T19H_B04_10m.tif", np.full((4, 4), 3000, dtype=np.uint16), res=10.0)
        _write_band_tif(img_dir / "R10m" / "T19H_B08_10m.tif", np.full((4, 4), 5000, dtype=np.uint16), res=10.0)
        # 20m 2x2 grids covering exact same 40x40 m area -> resamples to 4x4!
        _write_band_tif(img_dir / "R20m" / "T19H_B11_20m.tif", np.full((2, 2), 4000, dtype=np.uint16), res=20.0)
        scl = np.array([[4, 9], [4, 3]], dtype=np.uint8)
        _write_band_tif(img_dir / "R20m" / "T19H_SCL_20m.tif", scl, res=20.0, dtype="uint8")

        sess = self.root / "sess_safe"
        res = barrier_input_imagery({
            "session_dir": str(sess),
            "node_iid": "img1",
            "file_path": str(mtd),
            "band_preset": "vegetation_full",
            "calibrate_reflectance": True,
        })
        out = Path(res["file"])
        bmap = band_map_for_raster(out)
        self.assertTrue({"blue", "green", "red", "nir", "swir16", "scl"}.issubset(bmap))

        with rasterio.open(out) as ds:
            self.assertEqual((ds.height, ds.width), (4, 4))
            red = ds.read(bmap["red"])
            swir = ds.read(bmap["swir16"])
            scl_out = ds.read(bmap["scl"])
            # PB04: (3000 - 1000) / 10000 = 0.2; (4000 - 1000) / 10000 = 0.3
            np.testing.assert_allclose(red, 0.2, atol=1e-5)
            np.testing.assert_allclose(swir, 0.3, atol=1e-5)
            # SCL stays unscaled (values 4, 9, 3).
            self.assertEqual(float(scl_out[0, 0]), 4.0)
            self.assertEqual(float(scl_out[0, 3]), 9.0)
            self.assertEqual(float(scl_out[3, 3]), 3.0)

        # Zip archive containing the SAFE bundle also works seamlessly.
        zip_path = self.root / "bundle.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for p in safe.rglob("*"):
                if p.is_file():
                    zf.write(p, p.relative_to(self.root))
        res_zip = barrier_input_imagery({
            "session_dir": str(self.root / "sess_zip"),
            "node_iid": "img_zip",
            "file_path": str(zip_path),
            "band_preset": "rgb_nir",
            "calibrate_reflectance": True,
        })
        self.assertTrue(Path(res_zip["file"]).is_file())

    def test_landsat_c2_calibration_and_generic_preset(self) -> None:
        import rasterio

        from lynceus.nodes.imagery.input_imagery import barrier_input_imagery
        from lynceus.processing.imagery import IMAGERY_NODATA, band_map_for_raster

        ls_dir = self.root / "LC08_L2SP"
        ls_dir.mkdir()
        dn_red = np.array([[10000, 0], [12000, 14000]], dtype=np.uint16)
        dn_nir = np.full((2, 2), 20000, dtype=np.uint16)
        qa = np.array([[0, 0], [8, 16]], dtype=np.uint16)
        for suf, arr in (
            ("SR_B2", np.full((2, 2), 8000, dtype=np.uint16)),
            ("SR_B3", np.full((2, 2), 9000, dtype=np.uint16)),
            ("SR_B4", dn_red),
            ("SR_B5", dn_nir),
            ("QA_PIXEL", qa),
        ):
            _write_band_tif(ls_dir / f"LC08_{suf}.TIF", arr, res=30.0)

        res = barrier_input_imagery({
            "session_dir": str(self.root / "sess_l8"),
            "node_iid": "l8",
            "file_path": str(ls_dir / "LC08_SR_B4.TIF"),
            "band_preset": "rgb_nir",
            "calibrate_reflectance": True,
        })
        bmap = band_map_for_raster(res["file"])
        with rasterio.open(res["file"]) as ds:
            red = ds.read(bmap["red"])
            qa_out = ds.read(bmap["qa_pixel"])
            self.assertAlmostEqual(float(red[0, 0]), 0.0000275 * 10000 - 0.2, places=5)
            self.assertEqual(float(red[0, 1]), IMAGERY_NODATA)
            # Clear pixel QA=0 and cloud bitmask QA=8/16 preserved unscaled!
            self.assertEqual(float(qa_out[0, 0]), 0.0)
            self.assertEqual(float(qa_out[1, 0]), 8.0)

        # Generic 5-band GeoTIFF with bgr_re_nir preset.
        gen = self.root / "drone.tif"
        _write_band_tif(gen, np.ones((5, 3, 3), dtype=np.float32), res=0.5, dtype="float32", nodata=-9999.0)
        res_gen = barrier_input_imagery({
            "session_dir": str(self.root / "sess_gen"),
            "node_iid": "d1",
            "file_path": str(gen),
            "sensor_preset": "bgr_re_nir",
        })
        gmap = band_map_for_raster(res_gen["file"])
        self.assertEqual(gmap["rededge"], 4)
        self.assertEqual(gmap["nir"], 5)


class FetchSatelliteAndCloudMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _mock_http_response(self, obj: dict):
        raw = json.dumps(obj).encode("utf-8")
        resp = mock.MagicMock()
        resp.read.return_value = raw
        resp.headers.get_content_charset.return_value = "utf-8"
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    def test_fetch_stac_median_composite_cache_and_cap_guard(self) -> None:
        import geopandas as gpd
        import pyogrio
        import rasterio
        from shapely.geometry import box

        from lynceus.nodes.imagery.fetch_satellite import barrier_fetch_satellite
        from lynceus.processing.imagery import _apply_sas_token, band_map_for_raster

        # Verify SAS token signing helper preserves local/already-signed and appends cleanly.
        self.assertEqual(
            _apply_sas_token("https://example.blob.core.windows.net/c/b04.tif", "sv=1&sig=abc"),
            "https://example.blob.core.windows.net/c/b04.tif?sv=1&sig=abc",
        )
        self.assertEqual(
            _apply_sas_token("C:/local/b04.tif", "sv=1&sig=abc"),
            "C:/local/b04.tif",
        )

        # AOI vector: 40x40 m in EPSG:32619.
        aoi_path = self.root / "aoi.gpkg"
        gdf = gpd.GeoDataFrame(
            [{"geometry": box(500000.0, 4900060.0, 500040.0, 4900100.0)}],
            geometry="geometry",
            crs="EPSG:32619",
        )
        pyogrio.write_dataframe(gdf, str(aoi_path), driver="GPKG")

        # Two Sentinel-2 synthetic scenes covering same extent at 10m resolution.
        # Scene 1: cloud (SCL=9) on col 0 (high DN=9000), clear (SCL=4, DN=4000) elsewhere.
        # Scene 2: clear everywhere (SCL=4, DN=2000 on col 0, DN=6000 on cols 1..3).
        s1_dir = self.root / "scene1"
        s2_dir = self.root / "scene2"
        s1_nir = np.full((4, 4), 4000, dtype=np.uint16)
        s1_nir[:, 0] = 9000
        s1_scl = np.full((4, 4), 4, dtype=np.uint8)
        s1_scl[:, 0] = 9

        s2_nir = np.full((4, 4), 6000, dtype=np.uint16)
        s2_nir[:, 0] = 2000
        s2_scl = np.full((4, 4), 4, dtype=np.uint8)

        for d, nir_arr, scl_arr in ((s1_dir, s1_nir, s1_scl), (s2_dir, s2_nir, s2_scl)):
            _write_band_tif(d / "red.tif", np.full((4, 4), 1000, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "green.tif", np.full((4, 4), 1000, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "blue.tif", np.full((4, 4), 1000, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "nir.tif", nir_arr, res=10.0)
            _write_band_tif(d / "scl.tif", scl_arr, res=10.0, dtype="uint8")

        stac_features = {
            "type": "FeatureCollection",
            "features": [
                {
                    "id": "S2_SCENE_1",
                    "properties": {"datetime": "2025-02-01T14:30:00Z", "eo:cloud_cover": 10.0},
                    "assets": {
                        "red": {"href": str(s1_dir / "red.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "green": {"href": str(s1_dir / "green.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "blue": {"href": str(s1_dir / "blue.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "nir": {"href": str(s1_dir / "nir.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "scl": {"href": str(s1_dir / "scl.tif")},
                    },
                },
                {
                    "id": "S2_SCENE_2",
                    "properties": {"datetime": "2025-02-06T14:30:00Z", "eo:cloud_cover": 15.0},
                    "assets": {
                        "red": {"href": str(s2_dir / "red.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "green": {"href": str(s2_dir / "green.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "blue": {"href": str(s2_dir / "blue.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "nir": {"href": str(s2_dir / "nir.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "scl": {"href": str(s2_dir / "scl.tif")},
                    },
                },
            ],
        }

        cache_dir = self.root / "stac_cache"
        base_ctx = {
            "session_dir": str(self.root / "sess_fetch"),
            "vector_path": str(aoi_path),
            "provider": "planetary_computer",
            "collection": "sentinel-2-l2a",
            "compositing": "median_composite",
            "band_preset": "rgb_nir",
            "_stac_cache_dir": str(cache_dir),
        }

        # 1. Planetary Computer fetch (SAS endpoint + STAC search) & median composite.
        def fake_urlopen(req, timeout=60):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/api/sas/v1/token/" in url:
                return self._mock_http_response({"token": "sig=ok"})
            return self._mock_http_response(stac_features)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen) as m_open:
            res = barrier_fetch_satellite(base_ctx)
            self.assertEqual(m_open.call_count, 2)

        bmap = band_map_for_raster(res["file"])
        with rasterio.open(res["file"]) as ds:
            self.assertEqual(ds.dtypes[0], "uint16")
            self.assertEqual(ds.nodata, 65535)
            self.assertEqual(ds.block_shapes[0], (512, 512))
            self.assertEqual(ds.compression.name.lower(), "deflate")
            sc_nir = float(ds.scales[bmap["nir"] - 1])
            off_nir = float(ds.offsets[bmap["nir"] - 1])
            self.assertAlmostEqual(sc_nir, 0.0001, places=6)
            self.assertAlmostEqual(off_nir, 0.0, places=6)
            nir_comp = ds.read(bmap["nir"]).astype(np.float32) * sc_nir + off_nir
            # Col 0 was cloudy in Scene 1 -> only Scene 2 (2000 * 0.0001 = 0.2) survives!
            np.testing.assert_allclose(nir_comp[:, 0], 0.2, atol=1e-4)
            # Cols 1..3 clear in both -> median(0.4, 0.6) = 0.5!
            np.testing.assert_allclose(nir_comp[:, 1:], 0.5, atol=1e-4)

        items_doc = json.loads((Path(res["file"]).parent / "stac_items.json").read_text(encoding="utf-8"))
        self.assertEqual([i["id"] for i in items_doc["items"]], ["S2_SCENE_1", "S2_SCENE_2"])

        # 3. Cache hit succeeds offline without touching network and preserves scenes_used in sidecar!
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Network called on cache hit!")):
            res_cached = barrier_fetch_satellite({
                **base_ctx,
                "session_dir": str(self.root / "sess_fetch_2"),
            })
        self.assertTrue(Path(res_cached["file"]).is_file())
        cached_sidecar = json.loads(Path(res_cached["file"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertTrue(cached_sidecar["cache_hit"])
        self.assertEqual(cached_sidecar["scenes_used"], 2)

    def test_earth_search_boa_offset_already_applied_not_doubled(self) -> None:
        from lynceus.processing.imagery import _asset_scale_offset

        es_asset = {"raster:bands": [{"scale": 0.0001, "offset": -0.1, "nodata": 0}]}
        # Earth Search PB05 item where Element84 already subtracted -1000 BOA offset from COG pixels.
        es_props = {
            "s2:processing_baseline": "05.11",
            "earthsearch:boa_offset_applied": True,
        }
        self.assertEqual(
            _asset_scale_offset(es_asset, es_props, "sentinel-2-l2a", is_qa=False, calibrate=True),
            (0.0001, 0.0, True),
        )
        # Planetary Computer PB05 item (no raster:bands, no earthsearch:boa_offset_applied) still applies -0.1.
        pc_props = {"s2:processing_baseline": "05.11"}
        self.assertEqual(
            _asset_scale_offset({}, pc_props, "sentinel-2-l2a", is_qa=False, calibrate=True),
            (0.0001, -0.1, True),
        )
        # Custom STAC item where boa_offset_applied is False honors raster:bands offset.
        raw_props = {
            "s2:processing_baseline": "05.11",
            "earthsearch:boa_offset_applied": False,
        }
        self.assertEqual(
            _asset_scale_offset(es_asset, raw_props, "sentinel-2-l2a", is_qa=False, calibrate=True),
            (0.0001, -0.1, True),
        )

    def test_fetch_stac_clip_to_aoi_polygon_and_perimeter_ring(self) -> None:
        import geopandas as gpd
        import pyogrio
        import rasterio
        from shapely.geometry import LineString, MultiLineString, Polygon

        from lynceus.nodes.imagery.fetch_satellite import barrier_fetch_satellite
        from lynceus.processing.imagery import (
            IMAGERY_UINT16_NODATA,
            band_map_for_raster,
            read_bands_sidecar,
        )

        # 10x10 10m scene covering 500000..500100 x 4900000..4900100 (EPSG:32619).
        sc_dir = self.root / "clip_scene"
        for name, val in (("red", 1200), ("green", 1800), ("blue", 1000), ("nir", 4500)):
            _write_band_tif(
                sc_dir / f"{name}.tif",
                np.full((10, 10), val, dtype=np.uint16),
                west=500000.0,
                north=4900100.0,
                res=10.0,
            )

        stac_resp = {
            "type": "FeatureCollection",
            "features": [
                {
                    "id": "S2_CLIP_SCENE",
                    "properties": {"datetime": "2025-03-01T14:30:00Z", "eo:cloud_cover": 2.0},
                    "assets": {
                        n: {
                            "href": str(sc_dir / f"{n}.tif"),
                            "raster:bands": [{"scale": 0.0001, "offset": 0.0}],
                        }
                        for n in ("red", "green", "blue", "nir")
                    },
                }
            ],
        }

        tri_path = self.root / "triangle.gpkg"
        tri_poly = Polygon([(500000.0, 4900000.0), (500100.0, 4900000.0), (500000.0, 4900100.0)])
        pyogrio.write_dataframe(
            gpd.GeoDataFrame([{"geometry": tri_poly}], geometry="geometry", crs="EPSG:32619"),
            str(tri_path),
            driver="GPKG",
        )

        cache_dir = self.root / "clip_cache"

        def fake_open(req, timeout=60):
            return self._mock_http_response(stac_resp)

        # 1. Triangular polygon clipped to silhouette vs full rectangular bbox.
        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            res_clip = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_clip_on"),
                "vector_path": str(tri_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "rgb_nir",
                "clip_to_aoi": True,
                "_stac_cache_dir": str(cache_dir),
            })
            res_bbox = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_clip_off"),
                "vector_path": str(tri_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "rgb_nir",
                "clip_to_aoi": False,
                "_stac_cache_dir": str(cache_dir),
            })

        bmap = band_map_for_raster(res_clip["file"])
        with rasterio.open(res_clip["file"]) as ds_c, rasterio.open(res_bbox["file"]) as ds_b:
            sc_c = float(ds_c.scales[bmap["nir"] - 1])
            off_c = float(ds_c.offsets[bmap["nir"] - 1])
            sc_b = float(ds_b.scales[bmap["nir"] - 1])
            off_b = float(ds_b.offsets[bmap["nir"] - 1])
            nir_clip = ds_c.read(bmap["nir"])
            nir_bbox = ds_b.read(bmap["nir"])
            self.assertEqual(int(nir_clip[0, 9]), IMAGERY_UINT16_NODATA)
            self.assertAlmostEqual(float(nir_clip[9, 0]) * sc_c + off_c, 0.45, places=4)
            self.assertAlmostEqual(float(nir_bbox[0, 9]) * sc_b + off_b, 0.45, places=4)
        self.assertTrue(read_bands_sidecar(res_clip["file"])["clipped_to_aoi"])
        self.assertFalse(read_bands_sidecar(res_bbox["file"])["clipped_to_aoi"])

        # 2. Closed perimeter LineString (outer + hole) reconstructs donut instead of erasing interior.
        donut_path = self.root / "perimeter_donut.gpkg"
        outer = LineString([
            (500000.0, 4900000.0),
            (500100.0, 4900000.0),
            (500100.0, 4900100.0),
            (500000.0, 4900100.0),
            (500000.0, 4900000.0),
        ])
        inner = LineString([
            (500030.0, 4900030.0),
            (500070.0, 4900030.0),
            (500070.0, 4900070.0),
            (500030.0, 4900070.0),
            (500030.0, 4900030.0),
        ])
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                [{"geometry": MultiLineString([outer, inner])}],
                geometry="geometry",
                crs="EPSG:32619",
            ),
            str(donut_path),
            driver="GPKG",
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            res_donut = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_donut"),
                "vector_path": str(donut_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "rgb_nir",
                "clip_to_aoi": True,
                "_stac_cache_dir": str(cache_dir),
            })
        with rasterio.open(res_donut["file"]) as ds_d:
            sc_d = float(ds_d.scales[bmap["nir"] - 1])
            off_d = float(ds_d.offsets[bmap["nir"] - 1])
            nir_d = ds_d.read(bmap["nir"])
            self.assertAlmostEqual(float(nir_d[1, 1]) * sc_d + off_d, 0.45, places=4)
            self.assertEqual(int(nir_d[5, 5]), IMAGERY_UINT16_NODATA)

        # 3. Open LineString degrades gracefully (skips silhouette mask cleanly).
        open_path = self.root / "open_line.gpkg"
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                [{"geometry": LineString([(500000.0, 4900000.0), (500100.0, 4900100.0)])}],
                geometry="geometry",
                crs="EPSG:32619",
            ),
            str(open_path),
            driver="GPKG",
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            res_open = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_open"),
                "vector_path": str(open_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "rgb_nir",
                "clip_to_aoi": True,
                "_stac_cache_dir": str(cache_dir),
            })
        self.assertFalse(read_bands_sidecar(res_open["file"])["clipped_to_aoi"])
        with rasterio.open(res_open["file"]) as ds_o:
            sc_o = float(ds_o.scales[bmap["nir"] - 1])
            off_o = float(ds_o.offsets[bmap["nir"] - 1])
            self.assertAlmostEqual(float(ds_o.read(bmap["nir"])[0, 9]) * sc_o + off_o, 0.45, places=4)

    def test_fetch_stac_sharpen_20m_sentinel2_improves_edge_and_preserves_radiometry(self) -> None:
        import geopandas as gpd
        import pyogrio
        import rasterio
        from shapely.geometry import Polygon

        from lynceus.nodes.imagery.fetch_satellite import barrier_fetch_satellite
        from lynceus.processing.imagery import (
            IMAGERY_UINT16_NODATA,
            band_map_for_raster,
            read_bands_sidecar,
        )

        # Construct 20x20 10m ground truth with crisp crop-zone boundaries.
        rng = np.random.default_rng(7)
        nir_true = np.full((20, 20), 2200.0, dtype=np.float64)
        nir_true[:, 10:] = 6200.0
        nir_true[:8, :8] = 4800.0
        nir_true += rng.normal(0.0, 40.0, size=(20, 20))
        red_true = 3500.0 - 0.35 * nir_true
        green_true = 2400.0 - 0.12 * nir_true
        blue_true = 1800.0 - 0.08 * nir_true

        # 20 m target bands physically linked to surface structure, then block-averaged 2x2.
        re_true = 0.62 * nir_true + 450.0
        swir16_true = 4400.0 - 0.38 * nir_true
        re_20m = re_true.reshape(10, 2, 10, 2).mean(axis=(1, 3))
        swir16_20m = swir16_true.reshape(10, 2, 10, 2).mean(axis=(1, 3))
        scl_20m = np.full((10, 10), 4, dtype=np.uint8)
        scl_20m[0, 0] = 5  # bare soil marker to check exact QA preservation

        sc_dir = self.root / "s2_sharp_scene"
        west, north = 500000.0, 4900200.0
        for name, arr in (("blue", blue_true), ("green", green_true), ("red", red_true), ("nir", nir_true)):
            _write_band_tif(
                sc_dir / f"{name}.tif",
                np.rint(arr).astype(np.uint16),
                west=west,
                north=north,
                res=10.0,
            )
        _write_band_tif(
            sc_dir / "rededge1.tif",
            np.rint(re_20m).astype(np.uint16),
            west=west,
            north=north,
            res=20.0,
        )
        _write_band_tif(
            sc_dir / "swir16.tif",
            np.rint(swir16_20m).astype(np.uint16),
            west=west,
            north=north,
            res=20.0,
        )
        _write_band_tif(
            sc_dir / "scl.tif",
            scl_20m,
            west=west,
            north=north,
            res=20.0,
            dtype="uint8",
        )

        # Diagonal-cut polygon covering most of the 200x200 m scene while leaving one corner clipped.
        aoi_path = self.root / "parcel.gpkg"
        poly = Polygon([
            (500000.0, 4900000.0),
            (500200.0, 4900000.0),
            (500200.0, 4900160.0),
            (500040.0, 4900200.0),
            (500000.0, 4900200.0),
        ])
        pyogrio.write_dataframe(
            gpd.GeoDataFrame([{"geometry": poly}], geometry="geometry", crs="EPSG:32619"),
            str(aoi_path),
            driver="GPKG",
        )

        stac_resp = {
            "type": "FeatureCollection",
            "features": [
                {
                    "id": "S2_SHARP_SCENE",
                    "properties": {"datetime": "2025-04-10T14:30:00Z", "eo:cloud_cover": 1.0},
                    "assets": {
                        "blue": {"href": str(sc_dir / "blue.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "green": {"href": str(sc_dir / "green.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "red": {"href": str(sc_dir / "red.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "rededge1": {"href": str(sc_dir / "rededge1.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "nir": {"href": str(sc_dir / "nir.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "swir16": {"href": str(sc_dir / "swir16.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]},
                        "scl": {"href": str(sc_dir / "scl.tif")},
                    },
                }
            ],
        }

        cache_dir = self.root / "sharp_cache"

        def fake_open(req, timeout=60):
            return self._mock_http_response(stac_resp)

        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            res_base = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_base"),
                "vector_path": str(aoi_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "vegetation_full",
                "clip_to_aoi": True,
                "sharpen_20m": False,
                "_stac_cache_dir": str(cache_dir),
            })
            res_sharp = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_sharp"),
                "vector_path": str(aoi_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "vegetation_full",
                "clip_to_aoi": True,
                "sharpen_20m": True,
                "_stac_cache_dir": str(cache_dir),
            })

        self.assertFalse(read_bands_sidecar(res_base["file"])["sharpened_20m"])
        self.assertTrue(read_bands_sidecar(res_sharp["file"])["sharpened_20m"])

        bmap = band_map_for_raster(res_sharp["file"])
        with rasterio.open(res_base["file"]) as ds_b, rasterio.open(res_sharp["file"]) as ds_s:
            # 10m bands and SCL QA band must be bit-for-bit untouched.
            np.testing.assert_array_equal(ds_b.read(bmap["red"]), ds_s.read(bmap["red"]))
            np.testing.assert_array_equal(ds_b.read(bmap["nir"]), ds_s.read(bmap["nir"]))
            np.testing.assert_array_equal(ds_b.read(bmap["scl"]), ds_s.read(bmap["scl"]))

            re_b_raw = ds_b.read(bmap["rededge"])
            re_s_raw = ds_s.read(bmap["rededge"])
            sw_b_raw = ds_b.read(bmap["swir16"])
            sw_s_raw = ds_s.read(bmap["swir16"])

            # Clipped corner remains strictly NODATA.
            self.assertEqual(int(re_s_raw[0, 19]), IMAGERY_UINT16_NODATA)
            self.assertEqual(int(sw_s_raw[0, 19]), IMAGERY_UINT16_NODATA)

            valid = (re_b_raw != IMAGERY_UINT16_NODATA) & (re_s_raw != IMAGERY_UINT16_NODATA)
            self.assertTrue(bool(valid.any()))
            re_b = re_b_raw.astype(np.float32) * float(ds_b.scales[bmap["rededge"] - 1]) + float(ds_b.offsets[bmap["rededge"] - 1])
            re_s = re_s_raw.astype(np.float32) * float(ds_s.scales[bmap["rededge"] - 1]) + float(ds_s.offsets[bmap["rededge"] - 1])
            sw_b = sw_b_raw.astype(np.float32) * float(ds_b.scales[bmap["swir16"] - 1]) + float(ds_b.offsets[bmap["swir16"] - 1])
            sw_s = sw_s_raw.astype(np.float32) * float(ds_s.scales[bmap["swir16"] - 1]) + float(ds_s.offsets[bmap["swir16"] - 1])

            gt_re = (np.rint(re_true).astype(np.float32) * 0.0001)[valid]
            gt_sw = (np.rint(swir16_true).astype(np.float32) * 0.0001)[valid]
            rmse_re_base = float(np.sqrt(np.mean((re_b[valid] - gt_re) ** 2)))
            rmse_re_sharp = float(np.sqrt(np.mean((re_s[valid] - gt_re) ** 2)))
            rmse_sw_base = float(np.sqrt(np.mean((sw_b[valid] - gt_sw) ** 2)))
            rmse_sw_sharp = float(np.sqrt(np.mean((sw_s[valid] - gt_sw) ** 2)))

            self.assertLess(rmse_re_sharp, rmse_re_base)
            self.assertLess(rmse_sw_sharp, rmse_sw_base)
            # Local radiometric mean is preserved cleanly.
            self.assertAlmostEqual(float(re_s[valid].mean()), float(re_b[valid].mean()), delta=0.01)
            self.assertAlmostEqual(float(sw_s[valid].mean()), float(sw_b[valid].mean()), delta=0.01)

    def test_fetch_stac_multitile_mosaic_least_cloudy_and_median_composite(self) -> None:
        import geopandas as gpd
        import pyogrio
        import pyproj
        import rasterio
        from shapely.geometry import box, mapping
        from shapely.ops import transform as shapely_transform

        from lynceus.nodes.imagery.fetch_satellite import barrier_fetch_satellite
        from lynceus.processing.imagery import band_map_for_raster

        # 80x40 m AOI (8x4 cols at 10 m) spanning left (0..4) and right (4..8) tiles.
        aoi_path = self.root / "multi_aoi.gpkg"
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                [{"geometry": box(500000.0, 4900060.0, 500080.0, 4900100.0)}],
                geometry="geometry",
                crs="EPSG:32619",
            ),
            str(aoi_path),
            driver="GPKG",
        )

        tr = pyproj.Transformer.from_crs("EPSG:32619", "EPSG:4326", always_xy=True)

        def _fp(x0: float, y0: float, x1: float, y1: float) -> dict:
            return mapping(shapely_transform(tr.transform, box(x0, y0, x1, y1)))

        def _make_scene(
            name: str, *, west: float, cols: int, nir_dn: int, valid_cols: int | None = None
        ) -> dict:
            sdir = self.root / name
            vc = cols if valid_cols is None else valid_cols
            spec_arr = np.zeros((4, cols), dtype=np.uint16)
            spec_arr[:, :vc] = 1000
            nir_arr = np.zeros((4, cols), dtype=np.uint16)
            nir_arr[:, :vc] = nir_dn
            scl_arr = np.zeros((4, cols), dtype=np.uint8)
            scl_arr[:, :vc] = 4
            for b in ("red", "green", "blue"):
                _write_band_tif(sdir / f"{b}.tif", spec_arr, west=west, north=4900100.0, res=10.0)
            _write_band_tif(sdir / "nir.tif", nir_arr, west=west, north=4900100.0, res=10.0)
            _write_band_tif(sdir / "scl.tif", scl_arr, west=west, north=4900100.0, res=10.0, dtype="uint8")
            assets = {
                b: {"href": str(sdir / f"{b}.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]}
                for b in ("red", "green", "blue", "nir")
            }
            assets["scl"] = {"href": str(sdir / "scl.tif")}
            return assets

        scenes = {
            "SLIVER_LEFT": {
                "id": "SLIVER_LEFT",
                "geometry": _fp(500000.0, 4900060.0, 500010.0, 4900100.0),
                "properties": {"datetime": "2025-05-01T14:30:00Z", "eo:cloud_cover": 0.0},
                "assets": _make_scene("sliver_left", west=500000.0, cols=1, nir_dn=1000),
            },
            # LEFT_CLEAR writes 5 cols with col 4 as zero-fill + SCL=0 to prove
            # out-of-swath SCL=0 never overwrites RIGHT_CLEAR's valid pixels.
            "LEFT_CLEAR": {
                "id": "LEFT_CLEAR",
                "geometry": _fp(500000.0, 4900060.0, 500040.0, 4900100.0),
                "properties": {"datetime": "2025-05-02T14:30:00Z", "eo:cloud_cover": 2.0},
                "assets": _make_scene("left_clear", west=500000.0, cols=5, nir_dn=3000, valid_cols=4),
            },
            "LEFT_ALT": {
                "id": "LEFT_ALT",
                "geometry": _fp(500000.0, 4900060.0, 500040.0, 4900100.0),
                "properties": {"datetime": "2025-05-07T14:30:00Z", "eo:cloud_cover": 10.0},
                "assets": _make_scene("left_alt", west=500000.0, cols=4, nir_dn=5000),
            },
            "RIGHT_CLEAR": {
                "id": "RIGHT_CLEAR",
                "geometry": _fp(500040.0, 4900060.0, 500080.0, 4900100.0),
                "properties": {"datetime": "2025-05-03T14:30:00Z", "eo:cloud_cover": 3.0},
                "assets": _make_scene("right_clear", west=500040.0, cols=4, nir_dn=7000),
            },
            "RIGHT_ALT": {
                "id": "RIGHT_ALT",
                "geometry": _fp(500040.0, 4900060.0, 500080.0, 4900100.0),
                "properties": {"datetime": "2025-05-08T14:30:00Z", "eo:cloud_cover": 8.0},
                "assets": _make_scene("right_alt", west=500040.0, cols=4, nir_dn=9000),
            },
            "OUTSIDE_TILE": {
                "id": "OUTSIDE_TILE",
                "geometry": _fp(510000.0, 4900060.0, 510040.0, 4900100.0),
                "properties": {"datetime": "2025-05-01T14:30:00Z", "eo:cloud_cover": 0.0},
                "assets": {
                    b: {"href": str(self.root / f"missing_{b}.tif")}
                    for b in ("red", "green", "blue", "nir", "scl")
                },
            },
        }

        page1 = {
            "type": "FeatureCollection",
            "features": [scenes["SLIVER_LEFT"], scenes["LEFT_ALT"], scenes["OUTSIDE_TILE"]],
            "links": [
                {
                    "rel": "next",
                    "method": "POST",
                    "href": "https://earth-search.aws.element84.com/v1/search",
                    "body": {"page": 2},
                }
            ],
        }
        page2 = {
            "type": "FeatureCollection",
            "features": [scenes["LEFT_CLEAR"], scenes["RIGHT_CLEAR"], scenes["RIGHT_ALT"]],
        }

        def fake_paged_search(req, timeout=60):
            body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
            if body.get("page") == 2:
                return self._mock_http_response(page2)
            return self._mock_http_response(page1)

        cache_dir = self.root / "multi_cache"

        # 1. least_cloudy stitches full mosaic (LEFT_CLEAR + RIGHT_CLEAR) across 2 STAC pages.
        with mock.patch("urllib.request.urlopen", side_effect=fake_paged_search) as m_open:
            res_lc = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_multi_lc"),
                "vector_path": str(aoi_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "compositing": "least_cloudy",
                "band_preset": "rgb_nir",
                "clip_to_aoi": True,
                "_stac_cache_dir": str(cache_dir),
            })
            self.assertEqual(m_open.call_count, 2)

        meta_lc = json.loads(Path(res_lc["file"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta_lc["scenes_used"], 2)
        items_lc = json.loads((Path(res_lc["file"]).parent / "stac_items.json").read_text(encoding="utf-8"))
        self.assertEqual({it["id"] for it in items_lc["items"]}, {"LEFT_CLEAR", "RIGHT_CLEAR"})

        bmap = band_map_for_raster(res_lc["file"])
        with rasterio.open(res_lc["file"]) as ds_lc:
            sc_lc = float(ds_lc.scales[bmap["nir"] - 1])
            off_lc = float(ds_lc.offsets[bmap["nir"] - 1])
            nir_lc = ds_lc.read(bmap["nir"]).astype(np.float32) * sc_lc + off_lc
            scl_lc = ds_lc.read(bmap["scl"])
            self.assertEqual(nir_lc.shape, (4, 8))
            np.testing.assert_allclose(nir_lc[:, :4], 0.3, atol=1e-4)
            np.testing.assert_allclose(nir_lc[:, 4:], 0.7, atol=1e-4)
            np.testing.assert_allclose(scl_lc, 4.0, atol=1e-4)

        # 2. median_composite builds a 2-layer mosaic (4 scenes) without OUTSIDE_TILE or SLIVER_LEFT.
        with mock.patch("urllib.request.urlopen", side_effect=fake_paged_search) as m_open:
            res_mc = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_multi_mc"),
                "vector_path": str(aoi_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "compositing": "median_composite",
                "max_scenes": 2,
                "band_preset": "rgb_nir",
                "clip_to_aoi": True,
                "_stac_cache_dir": str(cache_dir),
            })
            self.assertEqual(m_open.call_count, 2)

        meta_mc = json.loads(Path(res_mc["file"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta_mc["scenes_used"], 4)
        items_mc = json.loads((Path(res_mc["file"]).parent / "stac_items.json").read_text(encoding="utf-8"))
        self.assertEqual(
            {it["id"] for it in items_mc["items"]},
            {"LEFT_CLEAR", "LEFT_ALT", "RIGHT_CLEAR", "RIGHT_ALT"},
        )
        with rasterio.open(res_mc["file"]) as ds_mc:
            sc_mc = float(ds_mc.scales[bmap["nir"] - 1])
            off_mc = float(ds_mc.offsets[bmap["nir"] - 1])
            nir_mc = ds_mc.read(bmap["nir"]).astype(np.float32) * sc_mc + off_mc
            scl_mc = ds_mc.read(bmap["scl"])
            np.testing.assert_allclose(nir_mc[:, :4], 0.4, atol=1e-4)
            np.testing.assert_allclose(nir_mc[:, 4:], 0.8, atol=1e-4)
            np.testing.assert_allclose(scl_mc, 4.0, atol=1e-4)

    def test_fetch_hls_30m_fmask_backoff_and_spectral_index_end_to_end(self) -> None:
        import email.message
        import urllib.error
        import geopandas as gpd
        import pyogrio
        import rasterio
        from shapely.geometry import box

        from lynceus.nodes.imagery.fetch_satellite import barrier_fetch_satellite
        from lynceus.nodes.raster.ops.vegetation_index import barrier_vegetation_index
        from lynceus.processing.imagery import (
            IMAGERY_UINT16_NODATA,
            band_map_for_raster,
            read_bands_sidecar,
        )
        from lynceus.processing.raster import read_geotiff

        aoi_path = self.root / "hls_aoi.gpkg"
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                [{"geometry": box(500000.0, 4900000.0, 500120.0, 4900120.0)}],
                geometry="geometry",
                crs="EPSG:32619",
            ),
            str(aoi_path),
            driver="GPKG",
        )

        # Two native 30m HLS S30 scenes (4x4, int16 nodata=-9999, Fmask uint8 nodata=255).
        # Scene 1 has cloud bit 2 set on left half; Scene 2 is clear everywhere.
        def _make_hls(name: str, red_val: int, nir_val: int, swir_val: int, fmask_cloud_left: bool):
            sdir = self.root / name
            specs = {
                "B02": np.full((4, 4), 500, dtype=np.int16),
                "B03": np.full((4, 4), 1000, dtype=np.int16),
                "B04": np.full((4, 4), red_val, dtype=np.int16),
                "B05": np.full((4, 4), 2500, dtype=np.int16),
                "B06": np.full((4, 4), 3500, dtype=np.int16),
                "B07": np.full((4, 4), 4000, dtype=np.int16),
                "B8A": np.full((4, 4), nir_val, dtype=np.int16),
                "B11": np.full((4, 4), swir_val, dtype=np.int16),
                "B12": np.full((4, 4), 1500, dtype=np.int16),
            }
            for bkey, arr in specs.items():
                _write_band_tif(
                    sdir / f"{bkey}.tif",
                    arr,
                    west=500000.0,
                    north=4900120.0,
                    res=30.0,
                    nodata=-9999,
                    dtype="int16",
                )
            fmask = np.zeros((4, 4), dtype=np.uint8)
            if fmask_cloud_left:
                fmask[:, :2] = 2  # bit 1 = Cloud
            _write_band_tif(
                sdir / "Fmask.tif",
                fmask,
                west=500000.0,
                north=4900120.0,
                res=30.0,
                nodata=255,
                dtype="uint8",
            )
            assets = {k: {"href": str(sdir / f"{k}.tif")} for k in specs}
            assets["Fmask"] = {"href": str(sdir / "Fmask.tif")}
            return assets

        hls_resp = {
            "type": "FeatureCollection",
            "features": [
                {
                    "id": "HLS_S30_1",
                    "properties": {"datetime": "2025-03-01T14:30:00Z", "eo:cloud_cover": 10.0},
                    "assets": _make_hls("hls1", red_val=9000, nir_val=9000, swir_val=9000, fmask_cloud_left=True),
                },
                {
                    "id": "HLS_S30_2",
                    "properties": {"datetime": "2025-03-06T14:30:00Z", "eo:cloud_cover": 5.0},
                    "assets": _make_hls("hls2", red_val=1000, nir_val=5000, swir_val=2500, fmask_cloud_left=False),
                },
            ],
        }
        # Give Scene 1 clear right half the same values on cols 2..3 so median == 1000/5000/2500 on left,
        # while right half blends Scene 1 (9000 -> 0.9) and Scene 2 (1000/5000/2500).

        calls = {"search": 0}

        def fake_open(req, timeout=60):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/api/sas/v1/token/" in url:
                return self._mock_http_response({"token": "sig=ok"})
            calls["search"] += 1
            if calls["search"] == 1:
                hdrs = email.message.Message()
                hdrs["Retry-After"] = "0.01"
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", hdrs, None)
            return self._mock_http_response(hls_resp)

        cache_dir = self.root / "hls_cache"
        with mock.patch("urllib.request.urlopen", side_effect=fake_open), mock.patch("time.sleep") as m_sleep:
            res = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_hls"),
                "vector_path": str(aoi_path),
                "provider": "planetary_computer",
                "collection": "hls2-s30",
                "compositing": "median_composite",
                "band_preset": "vegetation_full",
                "clip_to_aoi": True,
                "_stac_cache_dir": str(cache_dir),
            })
        self.assertGreaterEqual(calls["search"], 2)
        self.assertGreaterEqual(m_sleep.call_count, 1)

        meta = json.loads(Path(res["file"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertIn("timings", meta)
        self.assertIn("download_and_mosaic_s", meta["timings"])

        bmap = band_map_for_raster(res["file"])
        self.assertIn("fmask", bmap)
        self.assertIn("rededge", bmap)
        self.assertIn("swir16", bmap)
        side = read_bands_sidecar(res["file"])
        self.assertEqual(side["dtype"], "uint16")
        self.assertEqual(side["nodata"], IMAGERY_UINT16_NODATA)
        self.assertAlmostEqual(side["scale_factor"], 0.0001, places=6)

        with rasterio.open(res["file"]) as ds:
            self.assertEqual(ds.dtypes[0], "uint16")
            self.assertEqual(ds.nodata, IMAGERY_UINT16_NODATA)
            self.assertEqual(ds.tags().get("scale_factor"), "0.0001")

        # End-to-end Spectral Index on scaled uint16 cube (left half uses clear HLS_S30_2: R=0.1, NIR=0.5, B=0.05, SWIR1=0.25).
        for idx_name, expected_left in (
            ("ndvi", (0.5 - 0.1) / (0.5 + 0.1)),
            ("evi", 2.5 * (0.5 - 0.1) / (0.5 + 6.0 * 0.1 - 7.5 * 0.05 + 1.0)),
            ("ndmi", (0.5 - 0.25) / (0.5 + 0.25)),
        ):
            idx_out = barrier_vegetation_index({
                "session_dir": str(self.root / f"sess_idx_{idx_name}"),
                "imagery_path": res["file"],
                "index": idx_name,
                "auto_bands": True,
            })
            self.assertFalse(any("calibrated reflectance" in w for w in idx_out.get("warnings", [])))
            arr, _, _ = read_geotiff(idx_out["file"])
            np.testing.assert_allclose(arr[:, :2], expected_left, atol=1e-4)

    def test_massive_max_megapixels_default_and_high_limit(self) -> None:
        from shapely.geometry import box

        from lynceus.nodes.imagery.fetch_satellite import PROCESSING_SPECS
        from lynceus.processing.imagery import _S2_BAND_TABLE, _select_mosaic_features

        self.assertNotIn("max_megapixels", PROCESSING_SPECS["config_schema"])
        self.assertFalse(
            any(
                spec.get("group") == "Safety"
                for spec in PROCESSING_SPECS["config_schema"].values()
            )
        )

        # Build 80 non-overlapping 1x0.1 deg tiles spanning [-70..-62, -25..-24]; layer 0 must keep all 80 (>64).
        aoi = box(-70.0, -25.0, -62.0, -24.0)
        feats = []
        for i in range(80):
            x0 = -70.0 + i * 0.1
            x1 = x0 + 0.1
            feats.append({
                "id": f"TILE_{i}",
                "bbox": [x0, -25.0, x1, -24.0],
                "properties": {"datetime": "2025-01-01T14:00:00Z", "eo:cloud_cover": 2.0},
                "assets": {"red": {"href": f"https://example.com/{i}.tif"}},
            })
        chosen = _select_mosaic_features(
            feats,
            aoi_geom_wgs84=aoi,
            compositing="least_cloudy",
            max_scenes=5,
            collection="sentinel-2-l2a",
            desired_names=("red",),
            band_table=_S2_BAND_TABLE,
        )
        self.assertEqual(len(chosen), 80)

    def test_fetch_satellite_defaults_most_recent_and_auto_lookback(self) -> None:
        from datetime import date
        import geopandas as gpd
        import pyogrio
        from shapely.geometry import box

        from lynceus.nodes.imagery.fetch_satellite import (
            PROCESSING_SPECS,
            barrier_fetch_satellite,
        )
        from lynceus.processing.imagery import _resolve_stac_date_range

        schema = PROCESSING_SPECS["config_schema"]
        self.assertEqual(schema["date_start"]["default"], "")
        self.assertEqual(schema["date_end"]["default"], "")
        self.assertEqual(schema["compositing"]["default"], "most_recent")

        ref_day = date(2026, 12, 8)
        self.assertEqual(
            _resolve_stac_date_range("", "", today=ref_day, lookback_days=90),
            ("2026-09-09", "2026-12-08", True),
        )
        self.assertEqual(
            _resolve_stac_date_range("2026-01-01", "", today=ref_day, lookback_days=90),
            ("2026-01-01", "2026-12-08", False),
        )
        self.assertEqual(
            _resolve_stac_date_range("", "2026-10-15", today=ref_day, lookback_days=90),
            ("2026-07-17", "2026-10-15", True),
        )
        self.assertEqual(
            _resolve_stac_date_range("2026-01-01", "2026-02-01", today=ref_day),
            ("2026-01-01", "2026-02-01", False),
        )

        aoi_path = self.root / "recent_aoi.gpkg"
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                [{"geometry": box(500000.0, 4900060.0, 500040.0, 4900100.0)}],
                geometry="geometry",
                crs="EPSG:32619",
            ),
            str(aoi_path),
            driver="GPKG",
        )

        old_dir = self.root / "old_clear"
        new_dir = self.root / "new_scene"
        for d, dn in ((old_dir, 1500), (new_dir, 4500)):
            _write_band_tif(d / "red.tif", np.full((4, 4), 1000, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "green.tif", np.full((4, 4), 1000, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "blue.tif", np.full((4, 4), 1000, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "nir.tif", np.full((4, 4), dn, dtype=np.uint16), res=10.0)
            _write_band_tif(d / "scl.tif", np.full((4, 4), 4, dtype=np.uint8), res=10.0, dtype="uint8")

        def _make_feat(fid: str, dt: str, cc: float, d: Path) -> dict:
            return {
                "id": fid,
                "properties": {"datetime": dt, "eo:cloud_cover": cc},
                "assets": {
                    b: {"href": str(d / f"{b}.tif"), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]}
                    for b in ("red", "green", "blue", "nir")
                }
                | {"scl": {"href": str(d / "scl.tif")}},
            }

        seen_bodies: list[dict] = []

        def fake_recent_search(req, timeout=60):
            body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
            seen_bodies.append(body)
            return self._mock_http_response(
                {
                    "type": "FeatureCollection",
                    "features": [
                        _make_feat("OLD_CLEAR", "2026-09-15T14:00:00Z", 1.0, old_dir),
                        _make_feat("NEW_SCENE", "2026-12-01T14:00:00Z", 12.0, new_dir),
                    ],
                }
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_recent_search):
            res = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_recent"),
                "vector_path": str(aoi_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "rgb_nir",
                "use_cache": False,
            })

        self.assertEqual(
            seen_bodies[0].get("sortby"),
            [{"field": "properties.datetime", "direction": "desc"}],
        )
        items_doc = json.loads(
            (Path(res["file"]).parent / "stac_items.json").read_text(encoding="utf-8")
        )
        self.assertEqual([it["id"] for it in items_doc["items"]], ["NEW_SCENE"])
        meta_doc = json.loads(
            Path(res["file"]).with_suffix(".meta.json").read_text(encoding="utf-8")
        )
        self.assertEqual(meta_doc["acquired_date"], "2026-12-01")

        # Verify automatic 90 -> 365 day fallback when blank dates return 0 features first.
        fallback_bodies: list[dict] = []

        def fake_widening_search(req, timeout=60):
            body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
            fallback_bodies.append(body)
            if len(fallback_bodies) == 1:
                return self._mock_http_response({"type": "FeatureCollection", "features": []})
            return self._mock_http_response(
                {
                    "type": "FeatureCollection",
                    "features": [_make_feat("OLDER_OK", "2026-05-20T14:00:00Z", 5.0, old_dir)],
                }
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_widening_search):
            res_w = barrier_fetch_satellite({
                "session_dir": str(self.root / "sess_recent_wide"),
                "vector_path": str(aoi_path),
                "provider": "earth_search",
                "collection": "sentinel-2-l2a",
                "band_preset": "rgb_nir",
                "use_cache": False,
            })

        self.assertEqual(len(fallback_bodies), 2)
        self.assertNotEqual(fallback_bodies[0]["datetime"], fallback_bodies[1]["datetime"])
        meta_w = json.loads(
            Path(res_w["file"]).with_suffix(".meta.json").read_text(encoding="utf-8")
        )
        self.assertEqual(meta_w["acquired_date"], "2026-05-20")

    def test_cloud_mask_sentinel2_and_landsat(self) -> None:
        import rasterio

        from lynceus.nodes.imagery.cloud_mask import barrier_cloud_mask
        from lynceus.processing.imagery import (
            IMAGERY_NODATA,
            band_map_for_raster,
            write_bands_sidecar,
        )

        # Sentinel-2 SCL mask test.
        s2 = self.root / "s2_cloudy.tif"
        nir = np.full((2, 3), 0.5, dtype=np.float32)
        scl = np.array([[4, 9, 3], [10, 11, 1]], dtype=np.float32)
        _write_band_tif(s2, np.stack([nir, scl]), dtype="float32", nodata=IMAGERY_NODATA)
        write_bands_sidecar(s2, {
            "bands": [
                {"index": 1, "name": "nir", "is_qa": False},
                {"index": 2, "name": "scl", "is_qa": True},
            ]
        })
        out = barrier_cloud_mask({
            "session_dir": str(self.root / "sess_cm_s2"),
            "imagery_path": str(s2),
            "mask_snow": False,
        })
        self.assertEqual(out["count"], 4)  # 9, 3, 10, 1 masked; 4 and 11 preserved!
        self.assertTrue(Path(out["file"]).with_suffix(".bands.json").is_file())
        with rasterio.open(out["file"]) as ds:
            arr = ds.read(1)
            self.assertAlmostEqual(float(arr[0, 0]), 0.5)
            self.assertAlmostEqual(float(arr[1, 1]), 0.5)  # snow preserved
            self.assertEqual(float(arr[0, 1]), IMAGERY_NODATA)
            self.assertEqual(float(arr[0, 2]), IMAGERY_NODATA)
            self.assertEqual(float(arr[1, 0]), IMAGERY_NODATA)
            self.assertEqual(float(arr[1, 2]), IMAGERY_NODATA)
            self.assertEqual(float(ds.read(2)[0, 1]), 9.0)  # SCL kept intact

        # Landsat QA_PIXEL mask test (bit 3 cloud = 8, bit 4 shadow = 16, clear = 0).
        l8 = self.root / "l8_cloudy.tif"
        qa = np.array([[0, 8], [16, 64]], dtype=np.float32)
        _write_band_tif(l8, np.stack([nir[:, :2], qa]), dtype="float32", nodata=IMAGERY_NODATA)
        write_bands_sidecar(l8, {
            "bands": [
                {"index": 1, "name": "nir", "is_qa": False},
                {"index": 2, "name": "qa_pixel", "is_qa": True},
            ]
        })
        out_l8 = barrier_cloud_mask({
            "session_dir": str(self.root / "sess_cm_l8"),
            "imagery_path": str(l8),
        })
        bmap = band_map_for_raster(out_l8["file"])
        self.assertEqual(bmap["qa_pixel"], 2)
        with rasterio.open(out_l8["file"]) as ds:
            arr = ds.read(1)
            self.assertAlmostEqual(float(arr[0, 0]), 0.5)
            self.assertAlmostEqual(float(arr[1, 1]), 0.5)
            self.assertEqual(float(arr[0, 1]), IMAGERY_NODATA)
            self.assertEqual(float(arr[1, 0]), IMAGERY_NODATA)


class SpectralIndexAndRgbViewerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_spectral_index_auto_bands_new_presets_and_evi_warning(self) -> None:
        from lynceus.nodes.raster.ops.vegetation_index import barrier_vegetation_index
        from lynceus.processing.imagery import IMAGERY_NODATA, write_bands_sidecar
        from lynceus.processing.raster import read_geotiff

        # Bands in deliberately non-default order to verify auto_bands lookup!
        # [swir22, blue, green, red, nir, swir16]
        b_swir2 = np.full((2, 2), 0.1, dtype=np.float32)
        b_blue = np.full((2, 2), 0.05, dtype=np.float32)
        b_green = np.full((2, 2), 0.15, dtype=np.float32)
        b_red = np.full((2, 2), 0.10, dtype=np.float32)
        b_nir = np.full((2, 2), 0.50, dtype=np.float32)
        b_swir1 = np.full((2, 2), 0.25, dtype=np.float32)

        img = self.root / "s2_ref.tif"
        _write_band_tif(
            img,
            np.stack([b_swir2, b_blue, b_green, b_red, b_nir, b_swir1]),
            dtype="float32",
            nodata=IMAGERY_NODATA,
        )
        write_bands_sidecar(
            img,
            {
                "bands": [
                    {"index": 1, "name": "swir22"},
                    {"index": 2, "name": "blue"},
                    {"index": 3, "name": "green"},
                    {"index": 4, "name": "red"},
                    {"index": 5, "name": "nir"},
                    {"index": 6, "name": "swir16"},
                ]
            },
        )

        # Analytical expected values:
        expected = {
            "evi": 2.5 * (0.5 - 0.1) / (0.5 + 6.0 * 0.1 - 7.5 * 0.05 + 1.0),
            "ndwi": (0.15 - 0.5) / (0.15 + 0.5),
            "ndmi": (0.5 - 0.25) / (0.5 + 0.25),
            "nbr": (0.5 - 0.1) / (0.5 + 0.1),
            "ndbi": (0.25 - 0.5) / (0.25 + 0.5),
        }
        for preset, exp_val in expected.items():
            sess = self.root / f"sess_{preset}"
            out = barrier_vegetation_index({
                "session_dir": str(sess),
                "imagery_path": str(img),
                "index": preset,
                "auto_bands": True,
            })
            arr, _, _ = read_geotiff(out["file"])
            np.testing.assert_allclose(arr, exp_val, atol=1e-5)

        # EVI uncalibrated warning when values exceed 2.0.
        uncal = self.root / "uncal.tif"
        _write_band_tif(
            uncal,
            np.stack([
                np.full((2, 2), 500.0, dtype=np.float32),
                np.full((2, 2), 1000.0, dtype=np.float32),
                np.full((2, 2), 3000.0, dtype=np.float32),
            ]),
            dtype="float32",
            nodata=IMAGERY_NODATA,
        )
        write_bands_sidecar(
            uncal,
            {
                "bands": [
                    {"index": 1, "name": "blue"},
                    {"index": 2, "name": "red"},
                    {"index": 3, "name": "nir"},
                ]
            },
        )
        out_warn = barrier_vegetation_index({
            "session_dir": str(self.root / "sess_warn"),
            "raster_path": str(uncal),
            "index": "evi",
            "auto_bands": True,
        })
        self.assertTrue(any("reflectance" in w for w in out_warn.get("warnings", [])))

        # Negative reflectance (e.g. double-applied -0.1 BOA offset) saturating NDVI > 1.0 warns explicitly.
        neg_img = self.root / "neg_s2.tif"
        _write_band_tif(
            neg_img,
            np.stack([
                np.full((4, 4), -0.063, dtype=np.float32),
                np.full((4, 4), 0.305, dtype=np.float32),
            ]),
            dtype="float32",
            nodata=IMAGERY_NODATA,
        )
        write_bands_sidecar(
            neg_img,
            {
                "bands": [
                    {"index": 1, "name": "red"},
                    {"index": 2, "name": "nir"},
                ]
            },
        )
        out_neg = barrier_vegetation_index({
            "session_dir": str(self.root / "sess_neg_warn"),
            "imagery_path": str(neg_img),
            "index": "ndvi",
            "auto_bands": True,
        })
        self.assertTrue(
            any("negative reflectance" in w.lower() for w in out_neg.get("warnings", []))
        )

    def test_rgb_viewer_render_and_combo_visibility(self) -> None:
        import threading
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication
        from rasterio.windows import Window

        from lynceus.processing.imagery import write_bands_sidecar
        from lynceus.ui.viewers.raster_2d import Raster2DViewer
        from lynceus.ui.viewers.raster_loader import (
            _load_window,
            _rgb_to_image,
            load_overview,
        )

        cube = np.stack([
            np.array([[10.0, 20.0], [30.0, -9999.0]], dtype=np.float32),
            np.array([[20.0, 40.0], [60.0, -9999.0]], dtype=np.float32),
            np.array([[30.0, 60.0], [90.0, -9999.0]], dtype=np.float32),
        ])
        img_rgba, _ = _rgb_to_image(cube, -9999.0, transparent_nodata=True)
        self.assertIsNotNone(img_rgba)
        assert img_rgba is not None
        self.assertEqual(img_rgba.format(), QImage.Format.Format_RGBA8888)
        self.assertEqual(img_rgba.pixelColor(1, 1).alpha(), 0)
        self.assertEqual(img_rgba.pixelColor(0, 0).alpha(), 255)

        img_rgb, _ = _rgb_to_image(cube, -9999.0, transparent_nodata=False)
        self.assertIsNotNone(img_rgb)
        assert img_rgb is not None
        self.assertEqual(img_rgb.format(), QImage.Format.Format_RGB888)

        ms = self.root / "view_ms.tif"
        _write_band_tif(
            ms,
            np.stack([
                np.linspace(0.05, 0.25, 16, dtype=np.float32).reshape(4, 4),
                np.linspace(0.10, 0.30, 16, dtype=np.float32).reshape(4, 4),
                np.linspace(0.15, 0.35, 16, dtype=np.float32).reshape(4, 4),
                np.linspace(0.40, 0.80, 16, dtype=np.float32).reshape(4, 4),
            ]),
            dtype="float32",
            nodata=-9999.0,
        )
        write_bands_sidecar(
            ms,
            {
                "bands": [
                    {"index": 1, "name": "blue"},
                    {"index": 2, "name": "green"},
                    {"index": 3, "name": "red"},
                    {"index": 4, "name": "nir"},
                ]
            },
        )
        ov = load_overview(str(ms), 1000, threading.Event(), rgb_bands=(3, 2, 1))
        self.assertIsNotNone(ov)
        assert ov is not None
        self.assertIsInstance(ov[0], QImage)

        win_res = _load_window(str(ms), (Window(0, 0, 4, 4), None), rgb_bands=(4, 3, 2))
        self.assertIsNotNone(win_res)
        self.assertIsInstance(win_res[0], QImage)

        dtm = self.root / "view_dtm.tif"
        _write_band_tif(dtm, np.ones((4, 4), dtype=np.float32), dtype="float32", nodata=-9999.0)

        app = QApplication.instance() or QApplication([])
        viewer = Raster2DViewer("raster")
        try:
            with mock.patch.object(viewer, "_start_overview"):
                viewer.set_payload({"file": str(ms)})
                app.processEvents()
                self.assertFalse(viewer._band_combo.isHidden())
                self.assertEqual(viewer._rgb_bands, (3, 2, 1))

                viewer.set_payload({"file": str(dtm)})
                app.processEvents()
                self.assertTrue(viewer._band_combo.isHidden())
                self.assertIsNone(viewer._rgb_bands)
        finally:
            viewer.deleteLater()


class DownloadProgressTests(unittest.TestCase):
    def test_report_read_format_and_clear(self) -> None:
        from lynceus.processing.download_progress import (
            clear_download_progress,
            format_download_summary,
            read_active_downloads,
            report_download_progress,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ctx = {"session_dir": tmp}
            report_download_progress(
                ctx,
                "sentinel-2-l2a (10 m)",
                3,
                8,
                unit="blocks",
                bytes_done=12 * 1024 * 1024,
                bytes_total=32 * 1024 * 1024,
                force=True,
            )
            active = read_active_downloads(tmp)
            self.assertEqual(len(active), 1)
            msg = format_download_summary(active[0])
            self.assertIn("3/8 blocks (38%)", msg)
            self.assertIn("12.0 MB / 32.0 MB", msg)

            clear_download_progress(ctx, "sentinel-2-l2a (10 m)")
            self.assertEqual(read_active_downloads(tmp), [])

    def test_controller_heartbeat_reads_artifacts_download_progress(self) -> None:
        from lynceus.processing.controller import PipelineCallbacks, PipelineController
        from lynceus.processing.download_progress import (
            clear_download_progress,
            report_download_progress,
        )

        with tempfile.TemporaryDirectory() as tmp:
            sess = Path(tmp)
            artifacts = sess / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)
            ctx = {"session_dir": str(artifacts)}
            report_download_progress(
                ctx,
                "sentinel-2-l2a (10 m)",
                2,
                4,
                unit="bands",
                bytes_done=5 * 1024 * 1024,
                bytes_total=10 * 1024 * 1024,
                force=True,
            )

            dl_msgs: list[str] = []
            info_msgs: list[str] = []
            ctrl = PipelineController()
            ctrl._session_dir = sess
            cb = PipelineCallbacks(
                on_message=lambda msg, _lvl: info_msgs.append(msg),
                on_download_progress=dl_msgs.append,
            )
            hb = ctrl._make_dag_heartbeat(cb)
            hb(0, 1, 1, ["fetch"])
            self.assertEqual(len(dl_msgs), 1)
            self.assertIn("2/4 bands (50%)", dl_msgs[0])
            self.assertIn("5.0 MB / 10.0 MB", dl_msgs[0])
            # Avoid duplicating the download chip inside the notice tray
            self.assertEqual(info_msgs, [])

            # When no dedicated chip callback exists (e.g. CLI), fall back to on_message
            cli_msgs: list[str] = []
            cb_cli = PipelineCallbacks(
                on_message=lambda msg, _lvl: cli_msgs.append(msg),
            )
            ctrl._make_dag_heartbeat(cb_cli)(0, 1, 1, ["fetch"])
            self.assertEqual(len(cli_msgs), 1)
            self.assertIn("2/4 bands (50%)", cli_msgs[0])

            clear_download_progress(ctx)
            hb(0, 1, 1, ["fetch"])
            self.assertEqual(dl_msgs[-1], "")


if __name__ == "__main__":
    unittest.main()
