# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the Vegetation Index node + multiband input variant (U1).

Pixel-exact reference against brute-force numpy on a synthetic 5-band
GeoTIFF (common Blue/Green/Red/RedEdge/NIR layout). Stdlib + engine
modules only (no Qt, no real runs).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lynceus.nodes.raster.ops.vegetation_index import barrier_vegetation_index
from lynceus.plugins.registry import manager
from lynceus.processing.raster import read_geotiff, read_geotiff_bands

NODATA = -9999.0


def _write_multispectral(path: Path) -> None:
    import rasterio

    red = np.array([[100.0, 200.0], [0.0, NODATA]], dtype=np.float32)
    nir = np.array([[300.0, 200.0], [0.0, 400.0]], dtype=np.float32)
    green = np.array([[50.0, 100.0], [25.0, 75.0]], dtype=np.float32)
    rededge = np.array([[150.0, 250.0], [50.0, 350.0]], dtype=np.float32)
    blue = np.zeros((2, 2), dtype=np.float32)
    cube = np.stack([blue, green, red, rededge, nir])
    profile = {
        "driver": "GTiff",
        "height": 2,
        "width": 2,
        "count": 5,
        "dtype": "float32",
        "crs": "EPSG:32720",
        "transform": rasterio.Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        "nodata": NODATA,
    }
    with rasterio.open(str(path), "w", **profile) as ds:
        ds.write(cube)


def _ctx(session: Path, **overrides):
    cfg = {
        "index": "ndvi",
        "red_band": 3,
        "nir_band": 5,
        "rededge_band": 4,
        "green_band": 2,
        "soil_brightness_L": 0.5,
        "nodata_value": NODATA,
    }
    cfg.update(overrides)
    return {"session_dir": str(session), **cfg}


class ReadBandsTests(unittest.TestCase):
    def test_reads_selected_bands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ms.tif"
            _write_multispectral(src)
            cube, _transform, crs = read_geotiff_bands(src, [5, 3])
            self.assertEqual(cube.shape, (2, 2, 2))
            self.assertEqual(crs, "EPSG:32720")
            self.assertAlmostEqual(float(cube[0, 0, 0]), 300.0)
            self.assertAlmostEqual(float(cube[1, 0, 1]), 200.0)

    def test_out_of_range_band_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ms.tif"
            _write_multispectral(src)
            with self.assertRaises(RuntimeError):
                read_geotiff_bands(src, [6])

    def test_non_positive_band_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ms.tif"
            _write_multispectral(src)
            with self.assertRaises(RuntimeError):
                read_geotiff_bands(src, [0])


class VegetationIndexTests(unittest.TestCase):
    def _run(self, session: Path, **overrides):
        src = session / "multispectral.tif"
        _write_multispectral(src)
        return barrier_vegetation_index(
            {**_ctx(session, **overrides), "raster_path": str(src)}
        )

    def test_ndvi_matches_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            out = self._run(session)
            arr, _transform, crs = read_geotiff(out["file"])
            self.assertEqual(crs, "EPSG:32720")
            # (300-100)/(300+100)=0.5; (200-200)/400=0.0;
            # 0/0 -> NODATA; input NODATA -> NODATA.
            expected = np.array(
                [[0.5, 0.0], [NODATA, NODATA]], dtype=np.float32
            )
            np.testing.assert_allclose(arr, expected, rtol=1e-5)

    def test_unknown_session_crs_falls_back_to_raster_crs(self) -> None:
        from lynceus.nodes._point_source import UNKNOWN_CRS

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            out = self._run(session, crs=UNKNOWN_CRS)
            _, _, crs = read_geotiff(out["file"])
            self.assertEqual(crs, "EPSG:32720")

    def test_ndre_uses_rededge_band(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            out = self._run(session, index="ndre")
            arr, _, _ = read_geotiff(out["file"])
            # (300-150)/(300+150)=1/3.
            self.assertAlmostEqual(float(arr[0, 0]), 1 / 3, places=5)

    def test_savi_applies_soil_factor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            out = self._run(session, index="savi")
            arr, _, _ = read_geotiff(out["file"])
            # ((300-100)/(300+100+0.5))*1.5.
            self.assertAlmostEqual(
                float(arr[0, 0]), (200 / 400.5) * 1.5, places=5
            )

    def test_vari_rgb_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            out = self._run(session, index="vari")
            arr, _, _ = read_geotiff(out["file"])
            # (50-100)/(50+100-0)=-1/3; (100-200)/(100+200-0)=-1/3;
            # (25-0)/(25+0-0)=1.0; input NODATA -> NODATA.
            self.assertAlmostEqual(float(arr[0, 0]), -1 / 3, places=5)
            self.assertAlmostEqual(float(arr[0, 1]), -1 / 3, places=5)
            self.assertAlmostEqual(float(arr[1, 0]), 1.0, places=5)
            self.assertEqual(float(arr[1, 1]), NODATA)

    def test_gli_rgb_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            out = self._run(session, index="gli")
            arr, _, _ = read_geotiff(out["file"])
            # (100-100-0)/(100+100+0)=0; (200-200-0)/(200+200+0)=0;
            # (50-0-0)/(50+0+0)=1.0.
            self.assertAlmostEqual(float(arr[0, 0]), 0.0, places=5)
            self.assertAlmostEqual(float(arr[0, 1]), 0.0, places=5)
            self.assertAlmostEqual(float(arr[1, 0]), 1.0, places=5)

    def test_unknown_index_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            with self.assertRaises(RuntimeError):
                self._run(session, index="not_an_index")

    def test_missing_input_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            with self.assertRaises(RuntimeError):
                barrier_vegetation_index(_ctx(session))

    def test_all_nodata_input_writes_nodata_mosaic(self) -> None:
        import rasterio

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            src = session / "multispectral.tif"
            profile = {
                "driver": "GTiff",
                "height": 2,
                "width": 2,
                "count": 5,
                "dtype": "float32",
                "crs": "EPSG:32720",
                "transform": rasterio.Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
                "nodata": NODATA,
            }
            with rasterio.open(str(src), "w", **profile) as ds:
                ds.write(
                    np.full((5, 2, 2), NODATA, dtype=np.float32)
                )
            out = barrier_vegetation_index(
                {**_ctx(session), "raster_path": str(src)}
            )
            arr, _, _ = read_geotiff(out["file"])
            self.assertTrue(bool((arr == NODATA).all()))
            self.assertTrue(out.get("warnings"))


class SpectralIndexStylingTests(unittest.TestCase):
    def _write_gradient_ms(self, path: Path) -> None:
        import rasterio

        g = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
        b_blue = np.full((8, 8), 0.05, dtype=np.float32)
        b_green = 0.12 + 0.08 * g
        b_red = 0.10 + 0.10 * (1.0 - g)
        b_re = 0.22 + 0.10 * (1.0 - g)
        b_nir = 0.50 + 0.30 * g
        b_swir1 = 0.18 + 0.25 * (1.0 - g)
        b_swir2 = 0.12 + 0.20 * (1.0 - g)
        cube = np.stack([b_blue, b_green, b_red, b_re, b_nir, b_swir1, b_swir2])
        # Leave corner pixel as NODATA to ensure percentiles ignore NODATA.
        cube[:, 0, 7] = NODATA
        profile = {
            "driver": "GTiff",
            "height": 8,
            "width": 8,
            "count": 7,
            "dtype": "float32",
            "crs": "EPSG:32720",
            "transform": rasterio.Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 4900080.0),
            "nodata": NODATA,
        }
        with rasterio.open(str(path), "w", **profile) as ds:
            ds.write(cube)

    def test_per_index_qml_ramps_stretch_modes_and_self_styled(self) -> None:
        from PySide6.QtWidgets import QApplication

        from lynceus.nodes.raster.ops.vegetation_index import PROCESSING_SPECS
        from lynceus.processing.qml_style import (
            RAMPS,
            read_ramp_stops,
            style_outputs,
        )
        from lynceus.ui.viewers.raster_2d import _hex_rgb, _raster_to_image

        QApplication.instance() or QApplication([])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "ms7.tif"
            self._write_gradient_ms(src)

            base = {
                "raster_path": str(src),
                "auto_bands": False,
                "blue_band": 1,
                "green_band": 2,
                "red_band": 3,
                "rededge_band": 4,
                "nir_band": 5,
                "swir1_band": 6,
                "swir2_band": 7,
                "nodata_value": NODATA,
            }

            expected_ramps = ("ndvi", "ndmi", "ndre", "ndwi", "nbr", "ndbi")
            for idx_name in expected_ramps:
                sess = root / f"sess_{idx_name}"
                out = barrier_vegetation_index(
                    {**base, "session_dir": str(sess), "index": idx_name}
                )
                qml_path = Path(out["file"]).with_suffix(".qml")
                self.assertTrue(qml_path.is_file(), f"Missing QML for {idx_name}")
                parsed = read_ramp_stops(str(qml_path))
                self.assertIsNotNone(parsed)
                assert parsed is not None
                lo, hi, stops = parsed
                want_stops = RAMPS[idx_name]["stops"]
                self.assertEqual(stops[0][1].lower(), want_stops[0][1].lower())
                self.assertEqual(stops[-1][1].lower(), want_stops[-1][1].lower())
                # Parcel stretch focuses tightly on actual parcel variability, not [-1, 1].
                self.assertGreater(lo, -1.0)
                self.assertLess(hi, 1.0)
                self.assertGreater(hi, lo)

                # style_outputs must honor self_styled=True, keep custom QML untouched,
                # and never treat display_name ("NDVI · vegetation_index.tif") as a path.
                before = qml_path.read_text(encoding="utf-8")
                with self.assertNoLogs("lynceus.processing.qml_style", level="WARNING"):
                    style_outputs(
                        {"vi": out},
                        {"vi": PROCESSING_SPECS["qml"]},
                    )
                self.assertEqual(qml_path.read_text(encoding="utf-8"), before)

                # Viewer image reproduces distinct endpoint ramp colors across parcel corners.
                arr, _, _ = read_geotiff(out["file"])
                ramp_arg = (lo, hi, [(v, _hex_rgb(c)) for v, c, _ in stops])
                img, _ = _raster_to_image(arr, NODATA, ramp=ramp_arg)
                self.assertIsNotNone(img)
                assert img is not None
                c_low = img.pixelColor(0, 0)
                c_high = img.pixelColor(7, 7)
                self.assertNotEqual(c_low.rgb(), c_high.rgb())
                if idx_name == "ndmi":
                    # Dry pixel has higher red than blue; wet pixel has dominant blue.
                    self.assertGreater(c_low.red(), c_low.blue())
                    self.assertGreater(c_high.blue(), c_high.red())

            # Fixed (-1..1) and positive (0..1) stretch modes.
            out_fixed = barrier_vegetation_index(
                {**base, "session_dir": str(root / "sess_fixed"), "index": "ndvi", "stretch_mode": "fixed"}
            )
            fixed_parsed = read_ramp_stops(str(Path(out_fixed["file"]).with_suffix(".qml")))
            self.assertIsNotNone(fixed_parsed)
            assert fixed_parsed is not None
            self.assertAlmostEqual(fixed_parsed[0], -1.0, places=5)
            self.assertAlmostEqual(fixed_parsed[1], 1.0, places=5)

            out_pos = barrier_vegetation_index(
                {**base, "session_dir": str(root / "sess_pos"), "index": "ndvi", "stretch_mode": "positive"}
            )
            pos_parsed = read_ramp_stops(str(Path(out_pos["file"]).with_suffix(".qml")))
            self.assertIsNotNone(pos_parsed)
            assert pos_parsed is not None
            self.assertAlmostEqual(pos_parsed[0], 0.0, places=5)
            self.assertAlmostEqual(pos_parsed[1], 1.0, places=5)


class MultispectralVariantTests(unittest.TestCase):
    def test_input_raster_emits_direct_raster_port(self) -> None:
        from lynceus.nodes.ports import PortType

        manager.discover()
        self.assertFalse(manager.has_variants("lynceus.nodes.raster.input_raster"))
        inputs, outputs = manager.load_ports("lynceus.nodes.raster.input_raster")
        self.assertEqual(inputs, ())
        self.assertEqual(outputs, (PortType.RASTER,))
        info = manager.node_info("lynceus.nodes.raster.input_raster")
        self.assertIsNotNone(info)

    def test_multiband_file_passes_without_band_warning(self) -> None:
        from lynceus.nodes._product_input import _raster_validation_warnings

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ms.tif"
            _write_multispectral(src)
            single = _raster_validation_warnings(src)
            multi = _raster_validation_warnings(src, multiband=True)
            auto_mb = _raster_validation_warnings(src, multiband=None)
            self.assertTrue(
                any("only band 1" in w for w in single),
                single,
            )
            self.assertEqual(multi, [])
            self.assertEqual(auto_mb, [])

    def test_single_band_multispectral_warns(self) -> None:
        import rasterio

        from lynceus.nodes._product_input import _raster_validation_warnings

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "chm.tif"
            profile = {
                "driver": "GTiff",
                "height": 2,
                "width": 2,
                "count": 1,
                "dtype": "float32",
                "crs": "EPSG:32720",
                "transform": rasterio.Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
                "nodata": NODATA,
            }
            with rasterio.open(str(src), "w", **profile) as ds:
                ds.write(
                    np.full((1, 2, 2), 10.0, dtype=np.float32)
                )
            warnings = _raster_validation_warnings(src, multiband=True)
            self.assertTrue(
                any("multiband" in w for w in warnings),
                warnings,
            )

    def test_band_warning_names_the_product(self) -> None:
        from lynceus.nodes._product_input import _raster_validation_warnings

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ms.tif"
            _write_multispectral(src)
            warnings = _raster_validation_warnings(src, product="DSM")
            self.assertTrue(
                any("DSM" in w and "only band 1" in w for w in warnings),
                warnings,
            )


if __name__ == "__main__":
    unittest.main()
