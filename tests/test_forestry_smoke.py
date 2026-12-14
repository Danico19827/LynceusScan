# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Smoke tests for the forestry canopy_gaps and height_strata nodes.

These modules were not imported by the suite, so their metadata and barrier
paths had zero coverage. The tests load the extension files directly (dual
checkout: dev `extensions/nodes` or the extensions repo `nodes/`) and run each
barrier against a minimal synthetic CHM.
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _find_node(folder: str, stem: str) -> Path | None:
    for base in (ROOT / "nodes", ROOT / "extensions" / "nodes"):
        candidate = base / folder / f"{stem}.py"
        if candidate.is_file():
            return candidate
    return None


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chm(path: Path, grid: np.ndarray) -> Path:
    from affine import Affine

    from lynceus.processing.raster import write_geotiff

    write_geotiff(
        str(path), grid,
        Affine(1.0, 0.0, 0.0, 0.0, -1.0, float(grid.shape[0])),
        crs="EPSG:32721", nodata=-9999.0,
    )
    return path


def _ctx(session: Path, extra: dict | None = None) -> dict:
    session.mkdir(parents=True, exist_ok=True)
    ctx = {"session_dir": str(session)}
    if extra:
        ctx.update(extra)
    return ctx


CANOPY_PATH = _find_node("forestry", "canopy_gaps")
STRATA_PATH = _find_node("forestry", "height_strata")


class CanopyGapsSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if CANOPY_PATH is None:
            raise unittest.SkipTest("canopy_gaps node not present")
        cls.mod = _load(CANOPY_PATH, "canopy_gaps_under_test")

    def test_metadata(self) -> None:
        from lynceus.nodes.ports import PortDef, PortType

        self.assertEqual(self.mod.NODE_ID, "forestry.canopy_gaps")
        self.assertEqual(self.mod.NODE_NAME, "Canopy Gaps")
        self.assertEqual(self.mod.NODE_CATEGORY, "Geospatial/Forestry")
        self.assertEqual(self.mod.NODE_FOLDER, "forestry")
        self.assertEqual(self.mod.NODE_LICENSE, "GPL-3.0-or-later")
        self.assertTrue(self.mod.NODE_AUTHOR)
        self.assertTrue(self.mod.NODE_DESCRIPTION)
        self.assertTrue(self.mod.NODE_EULA)
        self.assertEqual(self.mod.INPUTS, (PortDef(PortType.RASTER, "CHM"),))
        self.assertEqual(
            self.mod.OUTPUTS, (PortType.VECTOR, PortType.TABLE))
        self.assertEqual(
            self.mod.PROCESSING_SPECS["barrier_task"],
            "barrier_canopy_gaps",
        )
        self.assertEqual(
            set(self.mod.PROCESSING_SPECS["output_files"]),
            {"vector", "table"},
        )

    def test_barrier_detects_a_gap(self) -> None:
        import geopandas as gpd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = np.full((10, 10), 10.0, dtype=np.float32)
            grid[3:7, 3:7] = 0.5
            chm = _chm(root / "chm.tif", grid)
            payload = self.mod.barrier_canopy_gaps(
                _ctx(
                    root / "session",
                    {
                        "chm_mosaic_path": str(chm),
                        "height_threshold": 2.0,
                        "min_gap_area_m2": 1.0,
                        "max_gap_area_m2": 10000.0,
                        "simplify_tolerance": 0.0,
                        "min_gap_width_m": 0.0,
                    },
                )
            )
            self.assertTrue(Path(payload["file"]).is_file())
            self.assertTrue(Path(payload["stats_csv"]).is_file())
            self.assertTrue(payload["file"].endswith("canopy_gaps.gpkg"))
            frame = gpd.read_file(payload["file"])
            self.assertGreaterEqual(len(frame), 1)
            self.assertIn("area_m2", frame.columns)


class HeightStrataSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if STRATA_PATH is None:
            raise unittest.SkipTest("height_strata node not present")
        cls.mod = _load(STRATA_PATH, "height_strata_under_test")

    def test_metadata(self) -> None:
        from lynceus.nodes.ports import PortDef, PortType

        self.assertEqual(self.mod.NODE_ID, "forestry.height_strata")
        self.assertEqual(self.mod.NODE_NAME, "Height Strata")
        self.assertEqual(self.mod.NODE_CATEGORY, "Geospatial/Forestry")
        self.assertEqual(self.mod.NODE_FOLDER, "forestry")
        self.assertEqual(self.mod.NODE_LICENSE, "GPL-3.0-or-later")
        self.assertTrue(self.mod.NODE_AUTHOR)
        self.assertTrue(self.mod.NODE_DESCRIPTION)
        self.assertTrue(self.mod.NODE_EULA)
        self.assertEqual(self.mod.INPUTS, (PortDef(PortType.RASTER, "CHM"),))
        self.assertEqual(
            self.mod.OUTPUTS, (PortType.RASTER, PortType.TABLE))
        self.assertEqual(
            self.mod.PROCESSING_SPECS["barrier_task"],
            "barrier_height_strata",
        )
        self.assertEqual(
            set(self.mod.PROCESSING_SPECS["output_files"]),
            {"raster", "table"},
        )

    def test_barrier_classifies_all_six_strata(self) -> None:
        import rasterio

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = np.array(
                [
                    [0.2, 0.2, 1.0, 1.0, 3.0, 3.0],
                    [7.0, 7.0, 15.0, 15.0, 25.0, 25.0],
                ] * 3,
                dtype=np.float32,
            )
            chm = _chm(root / "chm.tif", grid)
            payload = self.mod.barrier_height_strata(
                _ctx(root / "session", {"chm_mosaic_path": str(chm)})
            )
            self.assertTrue(Path(payload["file"]).is_file())
            self.assertTrue(Path(payload["stats_csv"]).is_file())
            with rasterio.open(payload["file"]) as dataset:
                classes = {int(value) for value in np.unique(dataset.read(1))}
            self.assertEqual(classes, {0, 1, 2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()
