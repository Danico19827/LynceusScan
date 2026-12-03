# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Golden output tests for the File Info inspector.

The fixed LAS header (constant creation date, software and WKT) makes the
whole 7-block report deterministic. The SHA-256 covers every leaf value;
explicit assertions document the most important ones.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import laspy
import numpy as np

from lynceus.nodes.lidar.source.file_info import _inspect_file


def _wkt() -> str:
    from rasterio.crs import CRS

    return CRS.from_epsg(25831).to_wkt()


def _write_cloud(path: Path, n: int = 12) -> Path:
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([100.0, 200.0, 0.0])
    header.system_identifier = "TEST-SYSTEM"
    header.generating_software = "TEST-SOFT 1.0"
    header.creation_date = datetime(2026, 1, 2)
    header.vlrs.append(laspy.VLR(
        user_id="LASF_Projection", record_id=2112,
        description="OGC WKT", record_data=_wkt().encode("utf-8"),
    ))
    header.vlrs.append(laspy.VLR(
        user_id="copc", record_id=1, description="", record_data=b"\x00",
    ))
    record = laspy.ScaleAwarePointRecord.zeros(
        n, point_format=header.point_format,
        scales=header.scales, offsets=header.offsets,
    )
    if n:
        record.x = np.linspace(100.0, 199.0, n)
        record.y = np.linspace(200.0, 299.0, n)
        record.z = np.linspace(400.0, 411.0, n)
        record.classification = np.array(
            [2, 2, 5, 5, 5, 7, 12, 18, 2, 5, 3, 4], dtype=np.uint8
        )[:n]
        record.intensity = np.array(
            [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200],
            dtype=np.uint16,
        )[:n]
        record.return_number = np.array(
            [1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1], dtype=np.uint8
        )[:n]
        record.number_of_returns = np.array(
            [1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1], dtype=np.uint8
        )[:n]
        record.withheld = np.array([False] * 11 + [True])[:n]
        record.overlap = np.array([False] * 10 + [True, False])[:n]
        record.key_point = np.array([True] + [False] * 11)[:n]
        record.synthetic = np.array([False] * 9 + [True, False, False])[:n]
        record.scanner_channel = np.array(
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.uint8
        )[:n]
        record.scan_angle = np.array(
            [0, 1000, -2000, 3000, -4000, 5000, -6000, 7000, -800, 900, 0, 0],
            dtype=np.int16,
        )[:n]
        record.gps_time = np.linspace(1000.0, 1011.0, n)
    with laspy.open(str(path), mode="w", header=header) as writer:
        writer.write_points(record)
    return path


def _digest(path: Path) -> tuple[dict, str]:
    doc = _inspect_file(str(path))
    doc["spatial_crs"]["crs_wkt"] = "<WKT>"
    text = json.dumps(doc, sort_keys=True, default=str)
    return doc, hashlib.sha256(text.encode("utf-8")).hexdigest()


class FileInfoGoldenTests(unittest.TestCase):
    def test_full_report_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc, digest = _digest(_write_cloud(Path(tmp) / "full.laz"))
            self.assertEqual(
                digest,
                "f8c0122f05423ac2b4d5dbd49df230c43114d4131a2fc77584b86d8e6a4945a3",
            )
            info = doc["file_info"]
            self.assertEqual(info["total_points"], 12)
            self.assertEqual(info["raw_size_bytes"], 360)
            self.assertEqual(info["processing_ram_estimate_bytes"], 1440)
            self.assertEqual(info["creation_date"], {"day_of_year": 2, "year": 2026})
            self.assertEqual(
                doc["classification_flags"]["class_histogram"],
                {"2": 3, "3": 1, "4": 1, "5": 4, "7": 1, "12": 1, "18": 1},
            )
            self.assertEqual(
                doc["classification_flags"]["returns"]["counts_1_to_15"][:3],
                [10, 2, 0],
            )
            self.assertTrue(doc["qa_qc_checks"]["reserved_classes_alert"])
            self.assertTrue(doc["qa_qc_checks"]["high_noise_withheld_alert"])
            self.assertEqual(
                doc["spatial_crs"]["bounding_box"],
                {"x_min": 100.0, "x_max": 199.0,
                 "y_min": 200.0, "y_max": 299.0,
                 "z_min": 400.0, "z_max": 411.0},
            )

    def test_empty_cloud_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc, digest = _digest(_write_cloud(Path(tmp) / "empty.laz", 0))
            self.assertEqual(
                digest,
                "adddd685d5007afdc6667b1cd72c32b49b5d048b9c19c9e2ee6939e463b9f863",
            )
            self.assertEqual(doc["file_info"]["total_points"], 0)
            self.assertEqual(doc["file_info"]["raw_size_bytes"], 0)
            self.assertEqual(doc["classification_flags"]["class_histogram"], {})
            self.assertEqual(doc["derived_metrics"]["coverage_area_m2"], 0.0)

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                _inspect_file(str(Path(tmp) / "missing.laz"))

    def test_withheld_alert_threshold_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "withheld.laz"
            header = laspy.LasHeader(point_format=6, version="1.4")
            header.scales = np.array([0.01, 0.01, 0.01])
            header.offsets = np.zeros(3)
            header.generating_software = "TEST-SOFT 1.0"
            header.creation_date = datetime(2026, 1, 2)
            record = laspy.ScaleAwarePointRecord.zeros(
                30, point_format=header.point_format,
                scales=header.scales, offsets=header.offsets,
            )
            record.x = np.arange(30, dtype=float)
            record.y = np.zeros(30)
            record.z = np.zeros(30)
            record.return_number = np.ones(30, dtype=np.uint8)
            record.number_of_returns = np.ones(30, dtype=np.uint8)
            record.withheld = np.array([True] + [False] * 29)
            with laspy.open(str(path), mode="w", header=header) as writer:
                writer.write_points(record)
            doc = _inspect_file(str(path))
            self.assertEqual(
                doc["classification_flags"]["qa_flags"]["pct_withheld"], 3.333333)
            self.assertTrue(doc["qa_qc_checks"]["high_noise_withheld_alert"])


if __name__ == "__main__":
    unittest.main()
