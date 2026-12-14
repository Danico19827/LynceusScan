# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Unit tests for non-destructive point-cloud classification rules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lynceus.processing.class_rules import apply_class_rules, load_rules, save_rules


class TestClassRules(unittest.TestCase):
    def test_save_and_load_roundtrip(self) -> None:
        rules = [
            {
                "type": "box",
                "bounds": [0, 0, 0, 10, 10, 10],
                "target_class": 6,
                "protect_classes": [2],
                "enabled": True,
            },
            {
                "type": "polygon_xy",
                "coords": [[0, 0], [5, 0], [5, 5], [0, 5]],
                "z_min": 1.0,
                "z_max": 4.0,
                "target_class": 14,
                "enabled": False,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            save_rules(path, rules)
            loaded = load_rules(path)
        self.assertEqual(loaded, rules)

    def test_box_rule_respects_protect_and_source_classes(self) -> None:
        xyz = np.array(
            [
                [1.0, 1.0, 1.0],  # inside, class 1 -> should become 6
                [2.0, 2.0, 2.0],  # inside, class 2 (protected) -> stays 2
                [3.0, 3.0, 3.0],  # inside, class 5 (not in source_classes) -> stays 5
                [9.0, 9.0, 9.0],  # outside -> stays 1
            ],
            dtype=np.float64,
        )
        cls = np.array([1, 2, 5, 1], dtype=np.uint8)
        orig = cls.copy()
        out = apply_class_rules(
            xyz,
            cls,
            [
                {
                    "type": "box",
                    "bounds": [0, 0, 0, 5, 5, 5],
                    "target_class": 6,
                    "protect_classes": [2],
                    "source_classes": [1, 2],
                    "enabled": True,
                }
            ],
        )
        np.testing.assert_array_equal(out, np.array([6, 2, 5, 1], dtype=np.uint8))
        # Original array must not be mutated.
        np.testing.assert_array_equal(cls, orig)

    def test_polygon_xy_with_z_band(self) -> None:
        xyz = np.array(
            [
                [1.0, 1.0, 2.0],  # inside XY and Z -> becomes 14
                [1.0, 1.0, 0.2],  # inside XY, below z_min -> stays 1
                [1.0, 1.0, 5.5],  # inside XY, above z_max -> stays 1
                [8.0, 8.0, 2.0],  # outside XY -> stays 1
            ],
            dtype=np.float64,
        )
        cls = np.ones(4, dtype=np.uint8)
        out = apply_class_rules(
            xyz,
            cls,
            [
                {
                    "type": "polygon_xy",
                    "coords": [[0, 0], [4, 0], [4, 4], [0, 4]],
                    "z_min": 1.0,
                    "z_max": 4.0,
                    "target_class": 14,
                    "enabled": True,
                }
            ],
        )
        np.testing.assert_array_equal(out, np.array([14, 1, 1, 1], dtype=np.uint8))

    def test_screen_lasso_with_identity_mvp(self) -> None:
        # Identity MVP maps world coords directly to NDC.
        xyz = np.array(
            [
                [0.0, 0.0, 0.0],   # inside NDC square and Z in [-1, 1]
                [0.9, 0.9, 0.0],   # outside NDC square
                [0.0, 0.0, 1.5],   # inside NDC square, outside clip depth
            ],
            dtype=np.float64,
        )
        cls = np.ones(3, dtype=np.uint8)
        out = apply_class_rules(
            xyz,
            cls,
            [
                {
                    "type": "screen_lasso",
                    "polygon_ndc": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
                    "mvp": np.eye(4).tolist(),
                    "target_class": 14,
                    "enabled": True,
                }
            ],
        )
        np.testing.assert_array_equal(out, np.array([14, 1, 1], dtype=np.uint8))

    def test_disabled_rule_is_skipped(self) -> None:
        xyz = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
        cls = np.array([1], dtype=np.uint8)
        out = apply_class_rules(
            xyz,
            cls,
            [
                {
                    "type": "box",
                    "bounds": [0, 0, 0, 5, 5, 5],
                    "target_class": 6,
                    "enabled": False,
                }
            ],
        )
        np.testing.assert_array_equal(out, cls)


if __name__ == "__main__":
    unittest.main()
