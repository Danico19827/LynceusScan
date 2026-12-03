# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Notice tray family grouping: repeated warnings collapse into one row.

The engine dedupes exact warning text, but per-node/per-tile messages carry
different counts and node names, so the tray used to fill with near-identical
rows. ``_notice_family`` groups them by meaning; the tray keeps one row per
family with the occurrence count and affected nodes.
"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from lynceus.ui.nodes.canvas import (
    _NoticeTray,
    _notice_family,
    _notice_node,
)

# Real literals emitted by the engine (kept verbatim on purpose).
DATUM = ("Grid Vegetation: 312 returns without a ground datum were excluded "
         "from point metrics.")
DATUM_NORMALIZE = ("Normalize Heights: 45 points without ground datum dropped")
DTM = ("Area-Based Approach: 840 returns outside DTM coverage; their cells "
       "may become NODATA")
GRID = ("CHM pixel grid (0.5 m) is not aligned with the 1 m metric grid "
        "(ratio 2.0); cell metrics are approximate at pixel edges.")
WITHHELD = ("Source: 100 points (1.2%) carry the vendor withheld flag and "
            "are excluded from surfaces and metrics.")
OVERLAP = ("Source: 50 points (0.6%) carry the overlap flag: density is "
           "doubled in overlap zones")
OVERLAP_VEG = ("Overlap-flagged points were excluded from vegetation "
               "metrics (exclude_overlap=True).")
RESAMPLE = ("Merge DTM: inputs differ in resolution; resampling to the first "
            "input's grid (nearest)")
BOUNDED = ("Large table grid_metrics: merged in chunks at full resolution; "
           "same result, slower.")


class FakeCanvas:
    def __init__(self) -> None:
        from PySide6.QtWidgets import QWidget

        self._viewport = QWidget()

    def viewport(self):
        return self._viewport

    def _position_notice_tray(self) -> None:
        pass


class FamilyHelperTests(unittest.TestCase):
    def test_family_maps_real_literals(self) -> None:
        cases = {
            DATUM: "datum",
            DATUM_NORMALIZE: "datum",
            DTM: "dtm",
            GRID: "grid",
            WITHHELD: "withheld",
            OVERLAP: "overlap",
            OVERLAP_VEG: "overlap",
            RESAMPLE: "resample",
            BOUNDED: "bounded",
        }
        for text, expected in cases.items():
            with self.subTest(text=text[:40]):
                family = _notice_family(text)
                self.assertIsNotNone(family)
                self.assertEqual(family[0], expected)

    def test_unknown_warning_is_not_grouped(self) -> None:
        self.assertIsNone(_notice_family("Some node: a one-off message"))

    def test_node_label_from_prefix(self) -> None:
        self.assertEqual(_notice_node(DATUM), "Grid Vegetation")
        self.assertEqual(_notice_node(DTM), "Area-Based Approach")

    def test_node_label_rejects_sentences_and_generic(self) -> None:
        self.assertEqual(_notice_node(OVERLAP_VEG), "")
        self.assertEqual(_notice_node(WITHHELD), "")
        self.assertEqual(_notice_node(RESAMPLE), "")
        self.assertEqual(_notice_node("No prefix here at all"), "")


class TrayGroupingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._canvas = FakeCanvas()
        self.addCleanup(self._canvas._viewport.deleteLater)
        self.tray = _NoticeTray(self._canvas)

    def _texts(self) -> list:
        return [row.text() for row in self.tray._rows]

    def test_repeats_collapse_into_one_family_row(self) -> None:
        self.tray.add_notice(DATUM, "warning")
        self.tray.add_notice(DTM, "warning")
        self.tray.add_notice(DATUM_NORMALIZE, "warning")
        self.tray.add_notice("Area-Based Approach: 12 returns outside DTM "
                             "coverage; their cells may become NODATA",
                             "warning")
        texts = self._texts()
        self.assertEqual(len(texts), 2)
        datum_row = [x for x in texts if x.startswith("Ground datum missing")]
        self.assertEqual(len(datum_row), 1)
        self.assertIn("2 occurrence(s)", datum_row[0])
        self.assertIn("Grid Vegetation", datum_row[0])
        self.assertIn("Normalize Heights", datum_row[0])

    def test_single_occurrence_keeps_original_text(self) -> None:
        self.tray.add_notice(GRID, "warning")
        self.assertEqual(self._texts(), [GRID])

    def test_family_update_promotes_to_summary(self) -> None:
        self.tray.add_notice(OVERLAP, "warning")
        self.assertEqual(self._texts(), [OVERLAP])
        self.tray.add_notice(OVERLAP_VEG, "warning")
        texts = self._texts()
        self.assertEqual(len(texts), 1)
        self.assertTrue(texts[0].startswith("Vendor overlap flag"))

    def test_dismiss_family_row_removes_it_once(self) -> None:
        self.tray.add_notice(DATUM, "warning")
        self.tray.add_notice(DATUM_NORMALIZE, "warning")
        row = self.tray._rows[0]
        row.dismissed.emit()  # must not recurse or crash
        self.assertEqual(self._texts(), [])
        self.assertEqual(self.tray._family_counts, {})

    def test_clear_all_resets_family_state(self) -> None:
        self.tray.add_notice(DATUM, "warning")
        self.tray.add_notice(DATUM_NORMALIZE, "warning")
        self.tray.clear_all()
        self.assertEqual(self.tray._rows, [])
        self.assertEqual(self.tray._family_counts, {})
        self.assertEqual(self.tray._family_nodes, {})
        self.assertEqual(self.tray._family_rows, {})

    def test_transient_progress_still_coalesces(self) -> None:
        self.tray.add_notice("CHM 12/35", "info")
        self.tray.add_notice("CHM 13/35", "info")
        self.assertEqual(len(self.tray._rows), 1)
        self.assertIsNotNone(self.tray._transient_row)
        self.assertEqual(self.tray._transient_row.text(), "CHM 13/35")

    def test_windowed_raster_notes_collapse_into_bounded_family(self) -> None:
        notes = [
            "Large stack chm_mosaic.tif: processed in windows (4096 px) at full resolution; slower, identical pixels.",
            "Large mosaic dtm_mosaic.tif: merged in windows (4096 px) at full resolution; slower, identical pixels.",
            "Large raster slope.tif: processed in windows (4096 px) at full resolution; slower, identical pixels.",
        ]
        for msg in notes:
            self.tray.add_notice(msg, "warning")
        texts = self._texts()
        self.assertEqual(len(texts), 1)
        self.assertIn("3 occurrence(s)", texts[0])

    def test_caps_visible_rows_and_toggles_show_all(self) -> None:
        for idx in range(5):
            self.tray.add_notice(f"Unique warning #{idx}", "warning")
        self.assertEqual(len(self.tray._rows), 5)
        visible_count = sum(1 for row in self.tray._rows if not row.isHidden())
        self.assertEqual(visible_count, 3)
        self.assertFalse(self.tray._more_btn.isHidden())
        self.tray._more_btn.click()
        visible_after = sum(1 for row in self.tray._rows if not row.isHidden())
        self.assertEqual(visible_after, 5)


class LiveProgressBarTests(unittest.TestCase):
    """Inline progress bar, 100%-pulse transition, elapsed text, MainWindow cancel."""

    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._canvas = FakeCanvas()
        self.addCleanup(self._canvas._viewport.deleteLater)
        self.tray = _NoticeTray(self._canvas)

    def test_extract_progress_pct_and_format_elapsed(self) -> None:
        from lynceus.ui.nodes.notice_tray import (
            _extract_progress_pct,
            _format_elapsed,
        )

        self.assertEqual(
            _extract_progress_pct("Tiling... 42% (3.5 M pts/s)"), 42
        )
        self.assertEqual(
            _extract_progress_pct("Writing tiles... 65% (1,200/2,000 tiles · part 3/96)"),
            65,
        )
        self.assertEqual(_extract_progress_pct("DTM 10/50 | CHM 20/50"), 30)
        self.assertIsNone(_extract_progress_pct("Segment 2/5 (1000 points)..."))
        self.assertIsNone(_extract_progress_pct("Merging generate_dtm..."))
        self.assertEqual(_format_elapsed(5.2), "5s")
        self.assertEqual(_format_elapsed(125.0), "02:05")

    def test_live_progress_row_pins_pulses_and_tracks_elapsed(self) -> None:
        self.tray.set_run_active(True)
        self.tray.add_notice("Merging generate_dtm...", "info")
        row = self.tray._transient_row
        self.assertIsNotNone(row)
        self.assertFalse(hasattr(row, "_auto_hide"))
        self.assertFalse(row._progress.isHidden())
        self.assertEqual((row._progress.minimum(), row._progress.maximum()), (0, 0))

        self.tray.add_notice("Tiling... 42% (3.5 M pts/s)", "info")
        self.assertEqual(row._progress.maximum(), 100)
        self.assertEqual(row._progress.value(), 42)
        self.assertEqual(row.text(), "Tiling... 42% (3.5 M pts/s)")

        # 100% while run stays active keeps pulsing instead of appearing hung.
        self.tray.add_notice("Tiling... 100% (3.5 M pts/s)", "info")
        self.assertEqual((row._progress.minimum(), row._progress.maximum()), (0, 0))

        row._last_update_ts -= 5.0
        row._on_activity_tick()
        self.assertIn("·", row._body.text())
        self.assertEqual(row.text(), "Tiling... 100% (3.5 M pts/s)")

        self.tray.set_run_active(False)
        self.assertFalse(row._activity_timer.isActive())
        self.assertTrue(row._progress.isHidden())

    def test_mainwindow_cancel_and_live_status_priority(self) -> None:
        from types import SimpleNamespace
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QLabel
        from lynceus.ui.main_window import MainWindow

        dummy = SimpleNamespace(
            _KIND_PRIORITY=MainWindow._KIND_PRIORITY,
            _KIND_COLORS=MainWindow._KIND_COLORS,
            _COLOR_IDLE=MainWindow._COLOR_IDLE,
            _COLOR_NORMAL=MainWindow._COLOR_NORMAL,
            _color_for_threshold=MainWindow._color_for_threshold,
            _status_kind="idle",
            _run_active=False,
            _status_dot=QLabel(),
            _status_text=QLabel(),
            _status_full="",
            _seg_timer=QLabel(),
            _seg_ram=QLabel(),
            _seg_cpu=QLabel(),
            _seg_tasks=QLabel(),
            _seg_pool=QLabel(),
            _metrics_timer=QTimer(),
            _metrics_start_time=0.0,
            _tasks_done=0,
            _tasks_total=0,
            canvasView=SimpleNamespace(_pipeline=SimpleNamespace(last_metrics={})),
        )
        dummy._apply_dot_color = lambda c: MainWindow._apply_dot_color(dummy, c)
        dummy._refresh_status_elision = lambda: None
        dummy._set_segment = lambda lbl, txt, c: MainWindow._set_segment(
            dummy, lbl, txt, c
        )
        dummy._update_metrics_display = lambda final=False: MainWindow._update_metrics_display(dummy, final=final)
        self.addCleanup(dummy._metrics_timer.stop)

        MainWindow._on_pipeline_started(dummy)
        self.assertTrue(dummy._run_active)
        self.assertTrue(dummy._metrics_timer.isActive())

        MainWindow._on_status_message(dummy, "Overlap warning", "warning")
        MainWindow._on_status_message(dummy, "Writing tiles... 50%", "info")
        self.assertEqual(dummy._status_full, "Writing tiles... 50%")

        MainWindow._on_pipeline_finished_metrics(dummy)
        self.assertFalse(dummy._run_active)
        self.assertFalse(dummy._metrics_timer.isActive())

        # Once idle, warnings are not overwritten by info.
        MainWindow._on_status_message(dummy, "Final warning", "warning")
        MainWindow._on_status_message(dummy, "Trailing info", "info")
        self.assertEqual(dummy._status_full, "Final warning")


if __name__ == "__main__":
    unittest.main()
