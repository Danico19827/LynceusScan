# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Branch-focused tests left uncovered by the Pasada 4 golden suites."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from lynceus.nodes.lidar.source import file_info


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_aba():
    path = ROOT / "extensions" / "nodes" / "forestry" / "area_based.py"
    spec = importlib.util.spec_from_file_location("aba_branches", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABA = _load_aba()


class _FailingFormat:
    id = 6
    dimension_names = ("intensity",)

    @property
    def size(self):
        raise RuntimeError("size unavailable")

    @property
    def extra_dimensions(self):
        raise RuntimeError("extra dimensions unavailable")


class _FailingHeader:
    point_format = _FailingFormat()
    version = "1.4"
    point_count = 0
    generating_software = ""
    system_identifier = ""
    vlrs = []

    @property
    def creation_date(self):
        raise RuntimeError("date unavailable")

    @property
    def evlrs(self):
        raise RuntimeError("evlrs unavailable")

    @property
    def number_of_points_by_return(self):
        raise RuntimeError("returns unavailable")


class FileInfoPartialBranchTests(unittest.TestCase):
    def test_header_fallbacks_cover_exception_paths(self) -> None:
        meta = file_info._file_header_meta(_FailingHeader(), "source.laz")
        self.assertEqual(meta["record_len"], 0)
        self.assertIsNone(meta["day_of_year"])
        self.assertIsNone(meta["year"])
        self.assertEqual(meta["evlr_count"], 0)
        self.assertEqual(meta["extra"], [])
        self.assertEqual(meta["by_return"], [0] * 15)

    def test_waveform_metadata_with_and_without_wdp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.laz"
            path.write_bytes(b"")
            meta = file_info._header_channel_meta(
                _FailingHeader(), {"waveform"}, 9, str(path))
            self.assertTrue(meta["has_waveform"])
            self.assertFalse(meta["wdp"])
            path.with_suffix(".wdp").write_text("", encoding="utf-8")
            meta = file_info._header_channel_meta(
                _FailingHeader(), {"waveform"}, 9, str(path))
            self.assertTrue(meta["wdp"])

    def test_strip_merge_truncates_at_cap(self) -> None:
        strip = {}
        uk = np.array([1, 2], dtype=np.int64)
        ct = np.array([1, 1], dtype=np.int64)
        sums = np.array([0.0, 0.0], dtype=float)
        mn = np.array([0.0, 0.0], dtype=float)
        mx = np.array([0.0, 0.0], dtype=float)
        with mock.patch.object(file_info, "STRIP_CELL_CAP", 1):
            truncated = file_info._strip_merge(
                strip, uk, ct, sums, mn, mx, True, 0, 0, 1, 1)
        self.assertTrue(truncated)
        self.assertEqual(len(strip), 1)

    def test_strip_merge_updates_existing_cell(self) -> None:
        strip = {(1, 0, 0): [1, 1.0, 0.0, 0.0]}
        truncated = file_info._strip_merge(
            strip, np.array([1]), np.array([2]), np.array([4.0]),
            np.array([1.0]), np.array([3.0]), True, 0, 0, 1, 1)
        self.assertFalse(truncated)
        self.assertEqual(strip[(1, 0, 0)], [3, 5.0, 0.0, 3.0])

    def test_scan_angle_uses_rank_when_present(self) -> None:
        state = {
            "ang_sum": 0.0, "ang_n": 0, "ang_min": np.inf,
            "ang_max": float("-inf"), "ang_extreme": 0,
        }

        class Chunk:
            scan_angle_rank = np.array([10.0, -40.0, np.nan])

        file_info._scan_angle(Chunk(), state, False, True)
        self.assertEqual(state["ang_n"], 2)
        self.assertEqual(state["ang_sum"], -30.0)
        self.assertEqual(state["ang_min"], -40.0)
        self.assertEqual(state["ang_extreme"], 1)

    def test_header_channel_meta_fallbacks(self) -> None:
        class Header:
            @property
            def global_encoding(self):
                raise RuntimeError("no encoding")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.laz"
            path.write_bytes(b"")
            with mock.patch.object(
                Path, "with_suffix", side_effect=ValueError("bad suffix")
            ):
                meta = file_info._header_channel_meta(
                    Header(), {"gps_time", "waveform"}, 9, str(path))
        self.assertIsNone(meta["gps_type"])
        self.assertFalse(meta["wdp"])

    def test_header_extra_dimensions_are_reported(self) -> None:
        import laspy

        header = laspy.LasHeader(point_format=6, version="1.4")
        header.add_extra_dim(laspy.ExtraBytesParams(name="custom", type="f8"))
        meta = file_info._file_header_meta(header, "source.laz")
        self.assertEqual(meta["extra"][0]["name"], "custom")

    def test_scan_angle_without_angle_dimension_is_noop(self) -> None:
        state = {
            "ang_sum": 0.0, "ang_n": 0, "ang_min": np.inf,
            "ang_max": float("-inf"), "ang_extreme": 0,
        }
        file_info._scan_angle(object(), state, False, False)
        self.assertEqual(state["ang_sum"], 0.0)
        self.assertEqual(state["ang_n"], 0)
        self.assertEqual(state["ang_extreme"], 0)


class AbaPartialBranchTests(unittest.TestCase):
    def test_sanitize_records_replaces_non_finite_values(self) -> None:
        records = [{
            "nan": float("nan"),
            "inf": float("inf"),
            "ninf": float("-inf"),
            "ok": 1.5,
            "count": 2,
        }]
        ABA._sanitize_records(records)
        self.assertEqual(records[0]["nan"], ABA.ABA_NODATA)
        self.assertEqual(records[0]["inf"], ABA.ABA_NODATA)
        self.assertEqual(records[0]["ninf"], ABA.ABA_NODATA)
        self.assertEqual(records[0]["ok"], 1.5)
        self.assertEqual(records[0]["count"], 2)


if __name__ == "__main__":
    unittest.main()
