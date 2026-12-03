# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the generic Merge Rasters node (dynamic inputs + type_var='T')."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from affine import Affine

from lynceus.nodes.raster.ops.merge_rasters import NODE_ID, barrier_merge_rasters
from lynceus.processing.raster import read_geotiff, write_geotiff

CRS = "EPSG:32621"


def _write(
    path: Path,
    grid: np.ndarray,
    west: float,
    north: float,
    res: float = 1.0,
    crs: str = CRS,
) -> Path:
    write_geotiff(
        str(path),
        grid.astype(np.float32),
        Affine(res, 0.0, west, 0.0, -res, north),
        crs=crs,
        nodata=-9999.0,
    )
    return path


def _ctx(session: Path, files: list[Path], extra: dict | None = None) -> dict:
    session.mkdir(parents=True, exist_ok=True)
    ctx = {"session_dir": str(session)}
    for pos, path in enumerate(files):
        ctx[f"in{pos}_path"] = str(path)
        ctx[f"in{pos}_type"] = "raster"
    if extra:
        ctx.update(extra)
    return ctx


def _tiles(root: Path) -> list[Path]:
    """Two adjacent 10x10 DTM tiles: west [0..10), east [10..20)."""
    west = np.full((10, 10), 100.0, dtype=np.float32)
    east = np.full((10, 10), 200.0, dtype=np.float32)
    return [
        _write(root / "w.tif", west, 0.0, 10.0),
        _write(root / "e.tif", east, 10.0, 10.0),
    ]


class FusionTests(unittest.TestCase):
    def test_exact_fusion_adjacent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = barrier_merge_rasters(_ctx(root / "s", _tiles(root)))
            arr, transform, _crs = read_geotiff(out["file"])
            self.assertEqual(arr.shape, (10, 20))
            self.assertTrue(bool((arr[:, :10] == 100.0).all()))
            self.assertTrue(bool((arr[:, 10:] == 200.0).all()))
            self.assertEqual((transform.c, transform.f), (0.0, 10.0))
            self.assertNotIn("warnings", out)
            self.assertEqual(out["display_name"], "Raster")

    def test_overlap_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = _write(root / "a.tif", np.full((10, 10), 10.0, dtype=np.float32), 0.0, 10.0)
            b = _write(root / "b.tif", np.full((10, 10), 20.0, dtype=np.float32), 0.0, 10.0)
            expected = {"first": 10.0, "last": 20.0, "min": 10.0, "max": 20.0}
            for method, want in expected.items():
                with self.subTest(method=method):
                    out = barrier_merge_rasters(
                        _ctx(root / f"s_{method}", [a, b], {"method": method})
                    )
                    arr, _t, _c = read_geotiff(out["file"])
                    self.assertTrue(bool((arr == want).all()))

    def test_nodata_seams_fill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = np.full((10, 10), -9999.0, dtype=np.float32)
            a[:, :5] = 50.0
            b = np.full((10, 10), -9999.0, dtype=np.float32)
            b[:, 5:] = 60.0
            pa = _write(root / "a.tif", a, 0.0, 10.0)
            pb = _write(root / "b.tif", b, 0.0, 10.0)
            out = barrier_merge_rasters(_ctx(root / "s", [pa, pb]))
            arr, _t, _c = read_geotiff(out["file"])
            self.assertTrue(bool((arr[:, :5] == 50.0).all()))
            self.assertTrue(bool((arr[:, 5:] == 60.0).all()))

    def test_all_nodata_propagates_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [
                _write(
                    root / f"{name}.tif",
                    np.full((4, 4), -9999.0, dtype=np.float32),
                    0.0,
                    4.0,
                )
                for name in ("a", "b")
            ]
            out = barrier_merge_rasters(_ctx(root / "s", files))
            arr, _t, _c = read_geotiff(out["file"])
            self.assertTrue(bool((arr == -9999.0).all()))
            self.assertTrue(out.get("warnings"))

    def test_multiband_imagery_merge_preserves_bands_and_sidecar(self) -> None:
        import rasterio

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "left.tif"
            right = root / "right.tif"
            for p, west, val in ((left, 0.0, 0.2), (right, 20.0, 0.7)):
                with rasterio.open(
                    str(p),
                    "w",
                    driver="GTiff",
                    height=2,
                    width=2,
                    count=3,
                    dtype="float32",
                    crs=CRS,
                    transform=Affine(10.0, 0.0, west, 0.0, -10.0, 20.0),
                    nodata=-9999.0,
                ) as ds:
                    for b in range(1, 4):
                        ds.write(np.full((2, 2), val * b, dtype=np.float32), b)
                        ds.set_band_description(b, ("red", "nir", "swir16")[b - 1])
            left.with_suffix(".bands.json").write_text(
                json.dumps({"bands": [{"index": 1, "name": "red"}, {"index": 2, "name": "nir"}]}),
                encoding="utf-8",
            )
            out = barrier_merge_rasters(
                {
                    "session_dir": str(root / "sess_img"),
                    "in0_path": str(left),
                    "in0_type": "imagery",
                    "in1_path": str(right),
                    "in1_type": "imagery",
                }
            )
            out_path = Path(out["file"])
            self.assertEqual(out["display_name"], "Imagery")
            self.assertTrue(out_path.with_suffix(".bands.json").is_file())
            with rasterio.open(out_path) as ds:
                self.assertEqual(ds.count, 3)
                self.assertEqual(ds.descriptions, ("red", "nir", "swir16"))
                self.assertAlmostEqual(float(ds.read(2)[0, 0]), 0.4, places=4)
                self.assertAlmostEqual(float(ds.read(2)[0, 3]), 1.4, places=4)


class ValidationTests(unittest.TestCase):
    def test_needs_two_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _tiles(root)
            for subset in ([], files[:1]):
                with self.subTest(n=len(subset)):
                    with self.assertRaisesRegex(RuntimeError, "at least two"):
                        barrier_merge_rasters(_ctx(root / "s", subset))

    def test_crs_mismatch_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _tiles(root)
            other = _write(
                root / "c.tif",
                np.full((10, 10), 1.0, dtype=np.float32),
                0.0,
                10.0,
                crs="EPSG:32721",
            )
            with self.assertRaisesRegex(RuntimeError, "one CRS"):
                barrier_merge_rasters(_ctx(root / "s", [files[0], other]))

    def test_resolution_mismatch_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fine = _write(
                root / "f.tif",
                np.full((10, 10), 7.0, dtype=np.float32),
                0.0,
                10.0,
                res=1.0,
            )
            coarse = _write(
                root / "c.tif",
                np.full((5, 5), 8.0, dtype=np.float32),
                0.0,
                10.0,
                res=2.0,
            )
            out = barrier_merge_rasters(_ctx(root / "s", [fine, coarse]))
            self.assertTrue(
                any("resolution" in str(w).lower() for w in out.get("warnings", []))
            )
            arr, _t, _c = read_geotiff(out["file"])
            self.assertTrue(bool((arr != -9999.0).any()))

    def test_unknown_method_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "unknown method"):
                barrier_merge_rasters(
                    _ctx(root / "s", _tiles(root), {"method": "median"})
                )


class SingleScaleQmlTests(unittest.TestCase):
    def test_qml_spans_merged_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = barrier_merge_rasters(_ctx(root / "s", _tiles(root)))
            path = Path(out["file"])
            text = path.with_suffix(".qml").read_text(encoding="utf-8")
            lo = float(re.search(r'minimumValue="([\d.\-]+)"', text).group(1))
            hi = float(re.search(r'maximumValue="([\d.\-]+)"', text).group(1))
            arr, _t, _c = read_geotiff(path)
            valid = arr[arr != -9999.0]
            self.assertAlmostEqual(lo, float(valid.min()), places=4)
            self.assertAlmostEqual(hi, float(valid.max()), places=4)


class GenericContractTests(unittest.TestCase):
    def test_generic_dynamic_ports_and_no_variants(self) -> None:
        from lynceus.nodes.ports import PortType, port_metadata
        from lynceus.plugins.registry import manager

        manager.discover()
        self.assertEqual(manager.list_variants(NODE_ID), [])
        inputs, outputs = manager.load_ports(NODE_ID)
        self.assertEqual(len(inputs), 2)
        self.assertTrue(port_metadata(inputs[0]).required)
        self.assertFalse(port_metadata(inputs[1]).required)
        self.assertTrue(all(port_metadata(p).dynamic and port_metadata(p).type_var == "T" for p in inputs))
        out_m = port_metadata(outputs[0])
        self.assertEqual(out_m.port_type, PortType.RASTER)
        self.assertEqual(out_m.type_var, "T")


if __name__ == "__main__":
    unittest.main()
