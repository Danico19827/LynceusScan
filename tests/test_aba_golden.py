# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Golden output tests for the Area-Based Approach barrier.

The digest covers the whole product: return payload, sidecar (minus the
timestamp), summary CSV and every cell record. A single changed value breaks
the test even when line coverage stays high.
"""

from __future__ import annotations

import csv
import hashlib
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


def _find_aba() -> Path | None:
    for base in (ROOT / "extensions" / "nodes", ROOT / "nodes"):
        candidate = base / "forestry" / "area_based.py"
        if candidate.is_file():
            return candidate
    return None


_ABA_PATH = _find_aba()
if _ABA_PATH is None:
    raise unittest.SkipTest("forestry nodes not present in this checkout")

_spec = importlib.util.spec_from_file_location("aba_golden", _ABA_PATH)
aba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aba)

METRICS = [
    "h_mean_chm", "cover_chm", "lai_chm", "p10_chm", "p50_chm", "p90_chm",
    "frac_2_10m_pts", "shannon_h_pts", "gap_fraction_pts", "fhd_pts",
    "ground_density_pts", "reliability_score_pts",
]


def _write_chm(path: Path) -> Path:
    arr = np.full((20, 20), 6.0, dtype=np.float32)
    write_geotiff(
        path, arr, Affine(1.0, 0.0, 0.0, 0.0, -1.0, 20.0),
        crs="EPSG:32621", nodata=-9999.0,
    )
    return path


def _write_partial(session: Path) -> None:
    hist = np.zeros(aba.HIST_BINS, dtype=np.uint32)
    hist[0] = 10
    hist[2] = 20
    hist[5] = 10
    key = aba._cell_key(np.array([10.0]), np.array([10.0]), 20.0)
    out = session / "aba" / "partials"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "t1.npz",
        keys=key.astype(np.int64),
        hist=hist.reshape(1, -1),
        first_hist=hist.reshape(1, -1),
        n_all=np.array([40], dtype=np.uint32),
        n_norm=np.array([40], dtype=np.uint32),
        n_first=np.array([40], dtype=np.uint32),
        ground=np.array([0], dtype=np.uint32),
    )


def _ctx(session: Path) -> dict:
    return {
        "session_dir": str(session),
        "chm_mosaic_path": str(session.parent / "chm.tif"),
        "grid_size": 20.0,
        "crs": "EPSG:32621",
        "metrics_list": list(METRICS),
    }


def _normalize(out: dict) -> dict:
    payload = {
        "result": {
            key: (Path(value).name if isinstance(value, str) and Path(value).is_file() else value)
            for key, value in out.items()
        },
        "meta": json.loads(Path(out["meta_json"]).read_text(encoding="utf-8")),
        "summary": Path(out["stats_csv"]).read_text(encoding="utf-8"),
    }
    payload["meta"].pop("generated_at", None)
    provenance = payload["meta"].get("provenance")
    if isinstance(provenance, dict):
        provenance.pop("generated_at", None)
    if str(out["file"]).endswith(".gpkg"):
        import geopandas as gpd

        frame = gpd.read_file(out["file"])
        payload["rows"] = [
            {key: (value.item() if hasattr(value, "item") else value)
             for key, value in row.items() if key != "geometry"}
            for _, row in frame.iterrows()
        ]
        payload["bounds"] = [list(geom.bounds) for geom in frame.geometry]
    else:
        with Path(out["file"]).open(newline="", encoding="utf-8") as handle:
            payload["rows"] = list(csv.DictReader(handle))
        payload["bounds"] = []
    return payload


def _digest(payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AbaGoldenTests(unittest.TestCase):
    def test_geopackage_output_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_chm(root / "chm.tif")
            session = root / "session"
            session.mkdir()
            _write_partial(session)
            out = aba.barrier_aba(_ctx(session))
            payload = _normalize(out)
            self.assertEqual(
                _digest(payload),
                "4b17dc37bc16b6f91915fff64cf2df4f1af8bfea33759fd99160bf5e4482adeb",
            )
            row = payload["rows"][0]
            self.assertEqual(row["cell_col"], 0)
            self.assertEqual(row["n_valid_pixels"], 400)
            self.assertEqual(row["n_pointcloud_samples"], 40)
            self.assertEqual(row["h_mean_chm"], 6.0)
            self.assertEqual(row["cover_chm"], 1.0)
            self.assertEqual(row["lai_chm"], 8.0)
            self.assertEqual(row["lai_saturated_chm"], 1)
            self.assertEqual(payload["bounds"], [[0.0, 0.0, 20.0, 20.0]])
            self.assertEqual(payload["result"]["warnings"], [])

    def test_csv_without_points_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_chm(root / "chm.tif")
            session = root / "session"
            session.mkdir()
            ctx = _ctx(session)
            ctx["include_geometry"] = False
            out = aba.barrier_aba(ctx)
            payload = _normalize(out)
            self.assertEqual(
                _digest(payload),
                "6d0073262c60b9c467e72dfcbae2328bdb7524067f3fc0d4826221362d4023b8",
            )
            row = payload["rows"][0]
            self.assertEqual(row["h_mean_chm"], "6.0")
            self.assertEqual(row["has_pointcloud_data"], "False")
            self.assertEqual(row["fhd_pts"], "-9999.0")
            self.assertIn(
                "No classified point cloud",
                payload["result"]["warnings"][0],
            )

    def test_missing_chm_and_bad_metrics_are_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session"
            session.mkdir()
            with self.assertRaisesRegex(RuntimeError, "requires a CHM mosaic"):
                aba.barrier_aba(_ctx(session))
            ctx = _ctx(session)
            ctx["chm_mosaic_path"] = str(_write_chm(root / "chm.tif"))
            ctx["metrics_list"] = ["not_a_metric"]
            with self.assertRaises(RuntimeError):
                aba.barrier_aba(ctx)


if __name__ == "__main__":
    unittest.main()
