# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Offscreen UX tests for Ola 2 P1 and Ola 3 Power-User canvas/theme/QGIS features."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtGui import QImage, QKeyEvent, QPainter
from PySide6.QtWidgets import QApplication, QListWidgetItem

from lynceus import project as project_io
from lynceus.ui.fonts import font_changed
from lynceus.ui.nodes.canvas import NodeCanvasView, WirePathItem
from lynceus.ui.nodes.canvas_notes import NoteItem
from lynceus.ui.nodes.node_item import (
    STATUS_BORDER,
    STATUS_CACHED,
    STATUS_DONE,
    STATUS_IDLE,
)
from lynceus.ui.nodes.widgets.group import GroupNodeItem
from lynceus.ui.outputs import OutputDock
from lynceus.ui.preferences_dialog import PreferencesDialog
from lynceus.ui.runs_panel import RunsPanel
from lynceus.ui.settings_keys import (
    FONT_SIZE_DEFAULT,
    FONT_SIZE_KEY,
    QGIS_EXECUTABLE_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
)
from lynceus.ui.start_dialog import _fit_card_item
from lynceus.ui.terminal_panel import TerminalPanel

LOAD_ID = "lynceus.nodes.lidar.source.load_las_laz"
CLASSIFY_ID = "lynceus.nodes.lidar.terrain.classify_ground"
DTM_ID = "lynceus.nodes.lidar.terrain.generate_dtm"
DERIV_ID = "lynceus.nodes.raster.ops.terrain_derivatives"

ROOT = Path(__file__).resolve().parent.parent


def _contrast_ratio(back: str, fore: str) -> float:
    def _lum(hex_color: str) -> float:
        rgb = [int(hex_color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
        ch = [
            v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
            for v in rgb
        ]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]

    l1, l2 = _lum(back), _lum(fore)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


class StrategyAndWiresTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self.canvas = NodeCanvasView()
        self.canvas.resize(900, 600)
        self.messages: list[tuple[str, str]] = []
        self.canvas.message_requested.connect(
            lambda text, kind: self.messages.append((text, kind))
        )

    def tearDown(self) -> None:
        self.canvas.close()
        self.canvas.deleteLater()
        self._app.processEvents()

    def test_set_strategy_preserves_compatible_cables_classify_ground(self) -> None:
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        classify = self.canvas.add_node(CLASSIFY_ID, QPointF(300, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(600, 0))
        if not classify.strategy():
            self.canvas.set_strategy(classify, "pmf")
        self.canvas._create_connection(load.outputs()[0], classify.inputs()[0])
        self.canvas._create_connection(classify.outputs()[0], dtm.inputs()[0])
        self.assertEqual(len(self.canvas._connections), 2)
        self.messages.clear()

        next_strat = "csf" if classify.strategy() != "csf" else "pmf"
        self.canvas.set_strategy(classify, next_strat)
        self.assertEqual(classify.strategy(), next_strat)
        self.assertEqual(len(self.canvas._connections), 2)
        # Rebound ports belong to the rebuilt port instances.
        self.assertIs(self.canvas._connections[0].target, classify.inputs()[0])
        self.assertIs(self.canvas._connections[1].source, classify.outputs()[0])
        self.assertEqual(self.messages, [])

    def test_set_strategy_preserves_compatible_cables_terrain_derivatives(self) -> None:
        dtm = self.canvas.add_node(DTM_ID, QPointF(0, 0))
        deriv = self.canvas.add_node(DERIV_ID, QPointF(300, 0))
        self.canvas.set_strategy(deriv, "slope")
        self.canvas._create_connection(dtm.outputs()[0], deriv.inputs()[0])
        self.assertEqual(len(self.canvas._connections), 1)
        self.messages.clear()

        self.canvas.set_strategy(deriv, "hillshade")
        self.assertEqual(deriv.strategy(), "hillshade")
        self.assertEqual(len(self.canvas._connections), 1)
        self.assertIs(self.canvas._connections[0].target, deriv.inputs()[0])
        self.assertEqual(self.messages, [])

    def test_set_strategy_cuts_incompatible_cables_with_warning(self) -> None:
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        classify = self.canvas.add_node(CLASSIFY_ID, QPointF(300, 0))
        if not classify.strategy():
            self.canvas.set_strategy(classify, "pmf")
        self.canvas._create_connection(load.outputs()[0], classify.inputs()[0])
        self.messages.clear()

        # Clearing strategy leaves 0 ports -> incoming cable must disconnect + warn.
        self.canvas.set_strategy(classify, "")
        self.assertEqual(len(self.canvas._connections), 0)
        self.assertTrue(
            any(kind == "warning" and "1" in msg for msg, kind in self.messages),
            f"expected disconnect warning, got {self.messages}",
        )

    def test_drag_connected_input_port_unplugs_and_redirects_wire(self) -> None:
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        dtm1 = self.canvas.add_node(DTM_ID, QPointF(320, 0))
        dtm2 = self.canvas.add_node(DTM_ID, QPointF(320, 180))
        self.canvas._create_connection(load.outputs()[0], dtm1.inputs()[0])
        self.assertEqual(len(self.canvas._connections), 1)

        # Start dragging from the already-wired input port on dtm1.
        self.canvas._start_wire(dtm1.inputs()[0])
        self.assertEqual(len(self.canvas._connections), 0)
        self.assertIs(self.canvas._wire_source, load.outputs()[0])

        # Drop onto dtm2's input port -> wire is redirected cleanly.
        target_pos = self.canvas._port_scene_pos(dtm2.inputs()[0])
        self.canvas._finish_wire(target_pos)
        self.assertEqual(len(self.canvas._connections), 1)
        self.assertIs(self.canvas._connections[0].source, load.outputs()[0])
        self.assertIs(self.canvas._connections[0].target, dtm2.inputs()[0])

        # Unplugging and dropping on empty canvas simply leaves it disconnected.
        self.canvas._start_wire(dtm2.inputs()[0])
        self.canvas._finish_wire(QPointF(900, 900))
        self.assertEqual(len(self.canvas._connections), 0)

    def test_wire_path_item_widened_hitbox_and_disconnect_action(self) -> None:
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(320, 0))
        self.canvas._create_connection(load.outputs()[0], dtm.inputs()[0])
        conn = self.canvas._connections[0]
        self.assertIsInstance(conn.path_item, WirePathItem)

        mid = conn.path_item.path().pointAtPercent(0.5)
        shape = conn.path_item.shape()
        # 4px offset is well inside the 10px stroked hitbox; 20px is outside.
        self.assertTrue(shape.contains(QPointF(mid.x(), mid.y() + 4.0)))
        self.assertFalse(shape.contains(QPointF(mid.x(), mid.y() + 20.0)))

        # Invoking the wire's disconnect callback removes the connection cleanly.
        conn.path_item._on_disconnect()
        self.assertEqual(len(self.canvas._connections), 0)


class ScalingAndVisualFeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        self._prev_font_size = self._settings.value(FONT_SIZE_KEY, FONT_SIZE_DEFAULT)

    def tearDown(self) -> None:
        self._settings.setValue(FONT_SIZE_KEY, self._prev_font_size)
        font_changed.emit("")
        self._app.processEvents()

    def test_full_scaling_70_to_150_percent(self) -> None:
        canvas = NodeCanvasView()
        terminal = TerminalPanel()
        try:
            node = canvas.add_node(DTM_ID, QPointF(0, 0))
            group = GroupNodeItem("lynceus.nodes.flow.group", "Group", "Flow")
            card_item = QListWidgetItem()

            metrics: dict[int, tuple[float, float, float, int, int]] = {}
            for pct in (70, 100, 150):
                self._settings.setValue(FONT_SIZE_KEY, pct)
                font_changed.emit("")
                self._app.processEvents()
                group.refresh_layout()
                _fit_card_item(card_item)
                metrics[pct] = (
                    node._header_height(),
                    float(node.boundingRect().height()),
                    group.content_height(),
                    card_item.sizeHint().height(),
                    terminal._output.font().pointSize(),
                )

            for idx, name in enumerate(
                ("node_header", "node_height", "group_content", "start_card", "terminal_pt")
            ):
                self.assertLess(
                    metrics[70][idx],
                    metrics[100][idx],
                    f"{name}: 70% ({metrics[70][idx]}) not < 100% ({metrics[100][idx]})",
                )
                self.assertLess(
                    metrics[100][idx],
                    metrics[150][idx],
                    f"{name}: 100% ({metrics[100][idx]}) not < 150% ({metrics[150][idx]})",
                )
        finally:
            terminal.shutdown()
            terminal.deleteLater()
            canvas.close()
            canvas.deleteLater()
            self._app.processEvents()

    def test_cached_badge_and_orphan_draft_visual_feedback(self) -> None:
        canvas = NodeCanvasView()
        try:
            load = canvas.add_node(LOAD_ID, QPointF(0, 0))
            dtm = canvas.add_node(DTM_ID, QPointF(300, 0))

            # Source node has no required inputs -> not an orphan draft.
            self.assertFalse(load.is_orphan_draft())
            # Unwired DTM has a required input -> orphan draft before wiring.
            self.assertTrue(dtm.is_orphan_draft())

            # Wiring DTM clears draft status immediately.
            canvas._create_connection(load.outputs()[0], dtm.inputs()[0])
            self.assertFalse(dtm.is_orphan_draft())

            # STATUS_CACHED has an explicit CACHE badge and distinct border vs STATUS_DONE.
            self.assertNotEqual(
                STATUS_BORDER[STATUS_CACHED].name(),
                STATUS_BORDER[STATUS_DONE].name(),
            )
            dtm.set_status(STATUS_DONE)
            self.assertEqual(dtm._header_badges(), [])
            dtm.set_status(STATUS_CACHED)
            badges = [label for label, _, _ in dtm._header_badges()]
            self.assertIn("CACHE", badges)

            # Paint smoke test across all visual states (no crashes).
            img = QImage(420, 220, QImage.Format.Format_ARGB32)
            painter = QPainter(img)
            try:
                for st in (STATUS_IDLE, STATUS_CACHED, STATUS_DONE):
                    dtm.set_status(st)
                    dtm.paint(painter, None, None)
                dtm.set_muted(True)
                dtm.paint(painter, None, None)
            finally:
                painter.end()
        finally:
            canvas.close()
            canvas.deleteLater()
            self._app.processEvents()


class PowerUserCanvasTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self.canvas = NodeCanvasView()
        self.canvas.resize(900, 600)

    def tearDown(self) -> None:
        self.canvas.close()
        self.canvas.deleteLater()
        self._app.processEvents()

    def test_auto_layout_orders_topologically_without_overlap(self) -> None:
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        classify = self.canvas.add_node(CLASSIFY_ID, QPointF(0, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(0, 0))
        if not classify.strategy():
            self.canvas.set_strategy(classify, "pmf")
        self.canvas._create_connection(load.outputs()[0], classify.inputs()[0])
        self.canvas._create_connection(classify.outputs()[0], dtm.inputs()[0])

        count = self.canvas.auto_layout(fit=False)
        self.assertEqual(count, 3)
        self.assertLess(load.pos().x(), classify.pos().x())
        self.assertLess(classify.pos().x(), dtm.pos().x())
        # Verify toolbar Auto-Layout button is present and wired.
        self.assertTrue(hasattr(self.canvas._toolbar, "btn_layout"))

    def test_quick_insert_filters_and_inserts_node(self) -> None:
        popup = self.canvas.open_quick_insert(QPointF(160, 100))
        self.assertIsNotNone(popup)
        popup.search_edit.setText("Generate DTM")
        self.assertGreater(popup.results_list.count(), 0)
        chosen = popup.accept_current()
        self.assertTrue(chosen)
        self.assertEqual(len(self.canvas._node_items), 1)
        self.assertEqual(self.canvas._node_items[0].node_id(), DTM_ID)

        # Pressing Tab on canvas opens Quick-Insert popup.
        ev = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Tab,
            Qt.KeyboardModifier.NoModifier,
        )
        self.assertTrue(self.canvas.event(ev))
        self.assertIsNotNone(self.canvas._quick_insert_popup)
        self.canvas._quick_insert_popup.close()

    def test_mute_persistence_visuals_and_bypass(self) -> None:
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        classify = self.canvas.add_node(CLASSIFY_ID, QPointF(300, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(600, 0))
        if not classify.strategy():
            self.canvas.set_strategy(classify, "pmf")
        self.canvas._create_connection(load.outputs()[0], classify.inputs()[0])
        self.canvas._create_connection(classify.outputs()[0], dtm.inputs()[0])

        self.canvas.set_node_muted(classify, True)
        self.assertTrue(classify.is_muted())
        self.assertLess(classify.opacity(), 1.0)
        self.assertIn("MUTED", [lbl for lbl, _, _ in classify._header_badges()])
        self.assertTrue(classify.capture_config().get("muted"))

        # Bypass bridges Load -> DTM directly when Classify is muted.
        nodes, edges = self.canvas._apply_mute_bypass(
            self.canvas._pipeline_nodes(),
            self.canvas._typed_edges(),
        )
        node_iids = [iid for iid, _ in nodes]
        self.assertNotIn(classify.iid, node_iids)
        self.assertIn(load.iid, node_iids)
        self.assertIn(dtm.iid, node_iids)
        self.assertTrue(
            any(e[0] == load.iid and e[1] == dtm.iid for e in edges),
            f"expected bypassed Load -> DTM edge, got {edges}",
        )

        # Round-trip serialization preserves config["muted"].
        doc = self.canvas.serialize_graph()
        canvas2 = NodeCanvasView()
        try:
            canvas2.restore_graph(doc)
            restored = {it.iid: it for it in canvas2._node_items}
            self.assertTrue(restored[classify.iid].is_muted())
            self.assertFalse(restored[dtm.iid].is_muted())
        finally:
            canvas2.close()
            canvas2.deleteLater()

    def test_replace_node_preserves_outgoing_wires_and_undoes(self) -> None:
        from lynceus.ui.nodes.quick_insert import compatible_replacement_entries

        input_raster_id = "lynceus.nodes.raster.input_raster"
        contour_id = "lynceus.nodes.raster.ops.contour_lines"
        hydro_id = "lynceus.nodes.raster.ops.hydrology"

        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(300, 0))
        contour = self.canvas.add_node(contour_id, QPointF(600, -80))
        hydro = self.canvas.add_node(hydro_id, QPointF(600, 80))

        self.canvas._create_connection(load.outputs()[0], dtm.inputs()[0])
        self.canvas._create_connection(dtm.outputs()[0], contour.inputs()[0])
        self.canvas._create_connection(dtm.outputs()[0], hydro.inputs()[0])
        old_pos = dtm.pos()

        # Candidate finder discovers Input Raster (normal) and Terrain Derivatives (variant).
        candidates = compatible_replacement_entries(dtm)
        cand_keys = [(nid, skey) for nid, skey, _, _ in candidates]
        self.assertIn((input_raster_id, ""), cand_keys)
        self.assertIn((DERIV_ID, "slope"), cand_keys)

        # Swap Generate DTM -> Input Raster: keep both outgoing wires,
        # cleanly disconnect incompatible point_cloud incoming wire.
        replaced = self.canvas.replace_node(dtm, input_raster_id)
        self.assertIsNotNone(replaced)
        self.assertEqual(replaced.node_id(), input_raster_id)
        self.assertEqual(replaced.pos(), old_pos)
        self.assertNotIn(dtm, self.canvas._node_items)
        self.assertEqual(len(load.outputs()[0].connections), 0)
        self.assertEqual(
            {c.target.node for c in replaced.outputs()[0].connections},
            {contour, hydro},
        )
        self.assertEqual(len(self.canvas._connections), 2)

        # Single undo restores Generate DTM and all 3 wires.
        self.canvas.undo()
        restored_dtm = next(
            it for it in self.canvas._node_items if it.node_id() == DTM_ID
        )
        self.assertEqual(len(self.canvas._connections), 3)
        self.assertEqual(
            {c.source.node.node_id() for c in restored_dtm.inputs()[0].connections},
            {LOAD_ID},
        )
        self.assertEqual(
            {c.target.node.node_id() for c in restored_dtm.outputs()[0].connections},
            {contour_id, hydro_id},
        )

        # Also verify replacing Generate DTM with a strategy variant (Terrain Derivatives: slope).
        replaced_var = self.canvas.replace_node(restored_dtm, DERIV_ID, "slope")
        self.assertIsNotNone(replaced_var)
        self.assertEqual(replaced_var.node_id(), DERIV_ID)
        self.assertEqual(replaced_var.strategy(), "slope")
        self.assertEqual(
            {c.target.node.node_id() for c in replaced_var.outputs()[0].connections},
            {contour_id, hydro_id},
        )

    def test_node_context_menu_works_on_load_node(self) -> None:
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QMenu

        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        ev = mock.MagicMock()
        ev.pos.return_value = QPointF(10, 10)
        ev.screenPos.return_value = QPoint(10, 10)
        captured_actions: list[str] = []

        class _StubMenu(QMenu):
            def exec(self, *args, **kwargs):
                captured_actions.extend(
                    a.text() for a in self.actions() if a.text()
                )
                return None

        with mock.patch("PySide6.QtWidgets.QMenu", _StubMenu):
            load.contextMenuEvent(ev)

        ev.accept.assert_called_once()
        self.assertTrue(
            any("Replace" in lbl or "Reemplazar" in lbl for lbl in captured_actions)
        )

    def test_insert_node_on_wire_and_splice_existing(self) -> None:
        from lynceus.ui.nodes.quick_insert import compatible_wire_insert_entries

        decimate_id = "lynceus.nodes.lidar.clean.decimate"
        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(600, 0))
        self.canvas._create_connection(load.outputs()[0], dtm.inputs()[0])
        conn = self.canvas._connections[0]

        cand_keys = [
            (nid, skey)
            for nid, skey, _, _ in compatible_wire_insert_entries(
                conn.source, conn.target
            )
        ]
        self.assertIn((decimate_id, ""), cand_keys)
        self.assertIn((CLASSIFY_ID, "pmf"), cand_keys)

        # 1) Insert a new node directly onto the wire -> Load -> Decimate -> DTM.
        mid_item = self.canvas.insert_node_on_wire(
            conn, decimate_id, QPointF(300, 0)
        )
        self.assertIsNotNone(mid_item)
        self.assertEqual(mid_item.node_id(), decimate_id)
        self.assertEqual(len(self.canvas._connections), 2)
        self.assertEqual(
            [c.target.node for c in load.outputs()[0].connections], [mid_item]
        )
        self.assertEqual(
            [c.target.node for c in mid_item.outputs()[0].connections], [dtm]
        )

        # Undo restores the single direct Load -> DTM wire in 1 step.
        self.canvas.undo()
        self.assertEqual(len(self.canvas._node_items), 2)
        self.assertEqual(len(self.canvas._connections), 1)
        restored_conn = self.canvas._connections[0]
        self.assertEqual(restored_conn.source.node.node_id(), LOAD_ID)
        self.assertEqual(restored_conn.target.node.node_id(), DTM_ID)

        # 2) Splice an existing unconnected node onto the wire.
        free_decimate = self.canvas.add_node(decimate_id, QPointF(300, 120))
        ok = self.canvas.splice_existing_node_on_wire(free_decimate, restored_conn)
        self.assertTrue(ok)
        self.assertEqual(len(self.canvas._connections), 2)
        self.assertEqual(
            {c.source.node for c in free_decimate.inputs()[0].connections},
            {restored_conn.source.node},
        )
        self.assertEqual(
            {c.target.node for c in free_decimate.outputs()[0].connections},
            {restored_conn.target.node},
        )

    def test_replace_node_with_existing_preserves_outputs(self) -> None:
        input_raster_id = "lynceus.nodes.raster.input_raster"
        contour_id = "lynceus.nodes.raster.ops.contour_lines"
        hydro_id = "lynceus.nodes.raster.ops.hydrology"

        load = self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        dtm = self.canvas.add_node(DTM_ID, QPointF(300, 0))
        contour = self.canvas.add_node(contour_id, QPointF(600, -80))
        hydro = self.canvas.add_node(hydro_id, QPointF(600, 80))
        self.canvas._create_connection(load.outputs()[0], dtm.inputs()[0])
        self.canvas._create_connection(dtm.outputs()[0], contour.inputs()[0])
        self.canvas._create_connection(dtm.outputs()[0], hydro.inputs()[0])
        target_pos = dtm.pos()

        raster_in = self.canvas.add_node(input_raster_id, QPointF(300, 200))
        ok = self.canvas.replace_node_with_existing(dtm, raster_in)
        self.assertTrue(ok)
        self.assertNotIn(dtm, self.canvas._node_items)
        self.assertEqual(raster_in.pos(), target_pos)
        self.assertEqual(len(load.outputs()[0].connections), 0)
        self.assertEqual(
            {c.target.node for c in raster_in.outputs()[0].connections},
            {contour, hydro},
        )
        self.assertEqual(len(self.canvas._connections), 2)

        self.canvas.undo()
        restored_dtm = next(
            it for it in self.canvas._node_items if it.node_id() == DTM_ID
        )
        self.assertEqual(len(self.canvas._connections), 3)
        self.assertEqual(
            {c.target.node.node_id() for c in restored_dtm.outputs()[0].connections},
            {contour_id, hydro_id},
        )

    def test_view_state_restored_after_hidden_load_and_show(self) -> None:
        canvas2 = NodeCanvasView()
        try:
            n1 = canvas2.add_node(LOAD_ID, QPointF(0, 0))
            n2 = canvas2.add_node(DTM_ID, QPointF(500, -240))
            doc = canvas2.serialize_graph()
            doc["view"] = {"scale": 0.65, "cx": 250.0, "cy": -120.0}

            self.assertFalse(canvas2.isVisible())
            canvas2.restore_graph(doc)
            self.assertEqual(canvas2._pending_view, (0.65, 250.0, -120.0))

            canvas2.resize(900, 700)
            canvas2.show()
            QApplication.processEvents()
            # Simulate a subsequent maximize resize right after show.
            canvas2.resize(1280, 900)
            QApplication.processEvents()

            self.assertIsNone(canvas2._pending_view)
            self.assertAlmostEqual(canvas2.transform().m11(), 0.65, places=3)
            center = canvas2.mapToScene(canvas2.viewport().rect().center())
            self.assertAlmostEqual(center.x(), 250.0, delta=3.0)
            self.assertAlmostEqual(center.y(), -120.0, delta=3.0)
            self.assertEqual(n1.node_id(), LOAD_ID)
            self.assertEqual(n2.node_id(), DTM_ID)
        finally:
            canvas2.close()
            canvas2.deleteLater()

    def test_sticky_notes_roundtrip_and_legacy_compat(self) -> None:
        self.canvas.add_node(LOAD_ID, QPointF(0, 0))
        note = self.canvas.add_note(
            "Verify CRS before export",
            QPointF(100, 200),
            title="QA Check",
            width=260.0,
            height=140.0,
        )
        self.assertIsInstance(note, NoteItem)
        doc = self.canvas.serialize_graph()
        self.assertIn("notes", doc)
        self.assertEqual(len(doc["notes"]), 1)
        self.assertEqual(doc["notes"][0]["text"], "Verify CRS before export")

        # Save/load through project.py (.lynx) and restore on a new canvas.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "with_notes.lynx"
            project_io.save_project(path, doc)
            loaded = project_io.load_project(path)

        canvas2 = NodeCanvasView()
        try:
            warnings = canvas2.restore_graph(loaded)
            self.assertEqual(warnings, [])
            self.assertEqual(len(canvas2._note_items), 1)
            restored_note = canvas2._note_items[0]
            self.assertEqual(restored_note.text(), "Verify CRS before export")
            self.assertEqual(restored_note.title(), "QA Check")
            self.assertEqual(restored_note.note_size(), (260.0, 140.0))

            # Deleting a selected note removes it cleanly.
            restored_note.set_selected(True)
            canvas2.delete_selected()
            self.assertEqual(len(canvas2._note_items), 0)

            # Backward compatibility: legacy .lynx without "notes" restores cleanly.
            legacy_doc = {k: v for k, v in loaded.items() if k != "notes"}
            warnings_legacy = canvas2.restore_graph(legacy_doc)
            self.assertEqual(warnings_legacy, [])
            self.assertEqual(len(canvas2._note_items), 0)
        finally:
            canvas2.close()
            canvas2.deleteLater()


class QgisExecutablePreferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        self._prev_qgis = self._settings.value(QGIS_EXECUTABLE_KEY, "")

    def tearDown(self) -> None:
        self._settings.setValue(QGIS_EXECUTABLE_KEY, self._prev_qgis)
        self._app.processEvents()

    def test_preferences_dialog_persists_qgis_executable(self) -> None:
        self.assertEqual(QGIS_EXECUTABLE_KEY, "qgis_executable")
        self._settings.setValue(QGIS_EXECUTABLE_KEY, "")
        dlg = PreferencesDialog()
        try:
            general = dlg._pages[0][1]
            self.assertTrue(hasattr(general, "qgis_executable"))
            general.qgis_executable.setText("C:/QGIS/bin/qgis-bin.exe")
            general.save()
            self.assertEqual(
                self._settings.value(QGIS_EXECUTABLE_KEY, ""),
                "C:/QGIS/bin/qgis-bin.exe",
            )
            general.restore_defaults()
            self.assertEqual(general.qgis_executable.text(), "")
        finally:
            dlg.deleteLater()

    def test_outputs_and_runs_panel_use_qprocess_or_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_exe = tmp_dir / "qgis-bin.exe"
            fake_exe.write_text("stub", encoding="utf-8")
            session_dir = tmp_dir / "20260101_000000"
            session_dir.mkdir()
            qgz = session_dir / "lynceus.qgz"
            qgz.write_text("zip", encoding="utf-8")

            dock = OutputDock()
            runs = RunsPanel()
            try:
                dock.set_qgis_project(qgz)

                # With valid executable configured -> QProcess.startDetached.
                self._settings.setValue(QGIS_EXECUTABLE_KEY, str(fake_exe))
                with (
                    mock.patch("lynceus.ui.outputs.QProcess.startDetached", return_value=True) as p_out,
                    mock.patch("lynceus.ui.outputs.QDesktopServices.openUrl", return_value=True) as d_out,
                ):
                    dock._open_qgis_project()
                    p_out.assert_called_once_with(str(fake_exe), [str(qgz)])
                    d_out.assert_not_called()

                with (
                    mock.patch("lynceus.ui.runs_panel.QProcess.startDetached", return_value=True) as p_run,
                    mock.patch("lynceus.ui.runs_panel.QDesktopServices.openUrl", return_value=True) as d_run,
                ):
                    runs._open_qgis_project(session_dir)
                    p_run.assert_called_once_with(str(fake_exe), [str(qgz)])
                    d_run.assert_not_called()

                # With empty setting -> QDesktopServices.openUrl fallback.
                self._settings.setValue(QGIS_EXECUTABLE_KEY, "")
                with (
                    mock.patch("lynceus.ui.outputs.QProcess.startDetached") as p_out,
                    mock.patch("lynceus.ui.outputs.QDesktopServices.openUrl", return_value=True) as d_out,
                ):
                    dock._open_qgis_project()
                    p_out.assert_not_called()
                    d_out.assert_called_once()

                with (
                    mock.patch("lynceus.ui.runs_panel.QProcess.startDetached") as p_run,
                    mock.patch("lynceus.ui.runs_panel.QDesktopServices.openUrl", return_value=True) as d_run,
                ):
                    runs._open_qgis_project(session_dir)
                    p_run.assert_not_called()
                    d_run.assert_called_once()
            finally:
                runs.shutdown()
                runs.deleteLater()
                dock.deleteLater()
                self._app.processEvents()


class ThemeMutedContrastTests(unittest.TestCase):
    AFFECTED_PACKS = (
        "dracula",
        "tokyo-night",
        "solarized-dark",
        "everforest",
        "one-dark",
        "nord",
        "rose-pine-dawn",
        "solarized-light",
    )

    def test_muted_contrast_over_surface_meets_wcag(self) -> None:
        for pack in self.AFFECTED_PACKS:
            with self.subTest(pack=pack):
                path = ROOT / "extensions" / "themes" / pack / "theme.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                ratio = _contrast_ratio(data["surface"], data["muted"])
                self.assertGreaterEqual(
                    ratio,
                    4.5,
                    f"{pack}: muted {data['muted']} on surface {data['surface']} has ratio {ratio:.2f}",
                )


if __name__ == "__main__":
    unittest.main()
