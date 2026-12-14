# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for 6-type structural port contracts, polymorphism, TypeVar propagation, and canvas UX."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QGraphicsSceneHoverEvent


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


class HierarchicalPortContractTests(unittest.TestCase):
    def test_six_core_types_lca_polymorphism_and_extensibility(self) -> None:
        from lynceus.nodes.ports import (
            _ANCESTOR_CACHE,
            _PORT_SPECS,
            _REACHABLE_CACHE,
            ANY_PORT_ID,
            PortDef,
            PortSpec,
            PortType,
            accepted_input_specs,
            can_connect_port,
            is_polymorphic_input,
            lowest_common_supertype,
            register_spec,
            resolve_generic_ports,
        )

        # 1. Exact 6 structural core PortType values.
        self.assertEqual(
            {p.value for p in PortType},
            {"data", "point_cloud", "raster", "imagery", "vector", "table"},
        )

        # 2. Lowest common supertype across the simplified hierarchy.
        self.assertEqual(lowest_common_supertype(["imagery", "imagery"]), "imagery")
        self.assertEqual(lowest_common_supertype(["imagery", "raster"]), "raster")
        self.assertEqual(lowest_common_supertype(["vector", "table"]), "table")
        self.assertEqual(lowest_common_supertype(["point_cloud", "raster"]), "data")

        # 3. Strict vs polymorphic socket rules.
        for strict in (
            PortType.POINT_CLOUD,
            PortType.RASTER,
            PortType.IMAGERY,
            PortType.VECTOR,
            PortType.TABLE,
        ):
            with self.subTest(strict=strict.value):
                self.assertFalse(is_polymorphic_input(strict))

        self.assertTrue(is_polymorphic_input(PortType.DATA))
        self.assertTrue(is_polymorphic_input(ANY_PORT_ID))
        self.assertTrue(is_polymorphic_input(PortDef(PortType.RASTER, type_var="T")))

        # Spectral Index union accepts both Imagery and Raster while keeping Imagery identity.
        vi_in = PortDef(PortType.IMAGERY, accepts=(PortType.IMAGERY, PortType.RASTER))
        self.assertTrue(is_polymorphic_input(vi_in))
        self.assertTrue(can_connect_port(PortType.IMAGERY, vi_in))
        self.assertTrue(can_connect_port(PortType.RASTER, vi_in))
        self.assertFalse(can_connect_port(PortType.VECTOR, vi_in))

        # Fetch Satellite unified optional AOI accepts Vector, Raster, and Imagery.
        aoi_in = PortDef(
            PortType.DATA,
            name="AOI",
            required=False,
            accepts=(PortType.VECTOR, PortType.RASTER),
        )
        self.assertTrue(is_polymorphic_input(aoi_in))
        self.assertTrue(can_connect_port(PortType.VECTOR, aoi_in))
        self.assertTrue(can_connect_port(PortType.RASTER, aoi_in))
        self.assertTrue(can_connect_port(PortType.IMAGERY, aoi_in))
        self.assertFalse(can_connect_port(PortType.TABLE, aoi_in))
        self.assertFalse(can_connect_port(PortType.POINT_CLOUD, aoi_in))

        # Generic TypeVar resolution (unbound, specialized to imagery, widened to raster).
        in_defs = (
            PortDef(PortType.RASTER, "R1", type_var="T", dynamic=True),
            PortDef(PortType.RASTER, "R2", required=False, type_var="T", dynamic=True),
        )
        out_defs = (PortDef(PortType.RASTER, type_var="T"),)
        self.assertEqual(
            resolve_generic_ports(in_defs, out_defs, {}),
            (("raster", "raster"), ("raster",), {}),
        )
        self.assertEqual(
            resolve_generic_ports(in_defs, out_defs, {0: "imagery"}),
            (("imagery", "imagery"), ("imagery",), {"T": "imagery"}),
        )
        self.assertEqual(
            resolve_generic_ports(in_defs, out_defs, {0: "imagery", 1: "raster"}),
            (("raster", "raster"), ("raster",), {"T": "raster"}),
        )

        # Future-extensibility: adding a subtype updates accepted_input_specs & LCA automatically.
        try:
            register_spec(
                PortSpec("table_excel", "Table (Excel)", "#217346", parent="table")
            )
            accepted_names = [s.display_name for s in accepted_input_specs(PortType.TABLE)]
            self.assertIn("Table (Excel)", accepted_names)
            self.assertTrue(can_connect_port("table_excel", PortType.DATA))
            self.assertEqual(
                lowest_common_supertype(["table_excel", "table"]), "table"
            )
        finally:
            _PORT_SPECS.pop("table_excel", None)
            _REACHABLE_CACHE.clear()
            _ANCESTOR_CACHE.clear()


class CanvasPortUXAndGenericPropagationTests(unittest.TestCase):
    def setUp(self) -> None:
        _app()
        from lynceus.plugins.registry import manager
        from lynceus.ui.nodes.canvas import NodeCanvasView

        manager.discover()
        self.canvas = NodeCanvasView()

    def tearDown(self) -> None:
        self.canvas.close()

    @staticmethod
    def _hover_port(item, port) -> str:
        ev = QGraphicsSceneHoverEvent()
        ev.setPos(item.port_center(port))
        item.hoverMoveEvent(ev)
        return item.toolTip()

    @staticmethod
    def _sample_port_center_alpha(item, port) -> int:
        img = QImage(320, 220, QImage.Format.Format_ARGB32)
        img.fill(0)
        painter = QPainter(img)
        try:
            painter.translate(20, 20)
            item._paint_port(painter, port)
        finally:
            painter.end()
        center = item.port_center(port)
        return img.pixelColor(int(round(center.x() + 20)), int(round(center.y() + 20))).alpha()

    def test_node_defaults_circle_vs_diamond_and_tooltips(self) -> None:
        from lynceus.nodes.ports import _ANCESTOR_CACHE, _PORT_SPECS, _REACHABLE_CACHE, PortSpec, register_spec
        from lynceus.ui.nodes.widgets.input_file import InputFileNodeItem

        in_r = self.canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(0, 0))
        cg = self.canvas.add_node("lynceus.nodes.lidar.terrain.classify_ground", QPointF(0, 140))
        td = self.canvas.add_node("lynceus.nodes.raster.ops.terrain_derivatives", QPointF(0, 280))
        vi = self.canvas.add_node("lynceus.nodes.raster.ops.vegetation_index", QPointF(300, 0))
        cm = self.canvas.add_node("lynceus.nodes.imagery.cloud_mask", QPointF(300, 140))
        fetch = self.canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(300, 280))
        clip = self.canvas.add_node("lynceus.nodes.raster.ops.clip_raster", QPointF(600, 0))
        cons = self.canvas.add_node("lynceus.nodes.flow.consolidate", QPointF(600, 140))

        # Input Raster collapsed to InputFileNodeItem (no strategy); remaining Strategy defaults preserved.
        self.assertIsInstance(in_r, InputFileNodeItem)
        self.assertFalse(hasattr(in_r, "strategy"))
        self.assertEqual([p.port_type_id for p in in_r.outputs()], ["raster"])
        self.assertEqual(cg.strategy(), "csf")
        self.assertEqual(td.strategy(), "slope")
        self.assertEqual(td.inputs()[0].port_type_id, "raster")
        self.assertEqual(td.outputs()[0].port_type_id, "raster")

        # Strict circles vs polymorphic diamonds.
        for circle_port in (
            in_r.outputs()[0],
            td.inputs()[0],
            td.outputs()[0],
            cm.inputs()[0],
            fetch.outputs()[0],
            clip.inputs()[1],
        ):
            self.assertFalse(circle_port.is_polymorphic(), repr(circle_port))

        for diamond_port in (
            vi.inputs()[0],
            fetch.inputs()[0],
            clip.inputs()[0],
            clip.outputs()[0],
            cons.inputs()[0],
            cons.outputs()[0],
        ):
            self.assertTrue(diamond_port.is_polymorphic(), repr(diamond_port))

        # Specializing Consolidate turns its sockets into circles.
        self.canvas._create_connection(in_r.outputs()[0], cons.inputs()[0])
        self.assertEqual(cons.outputs()[0].port_type_id, "raster")
        self.assertFalse(cons.inputs()[0].is_polymorphic())
        self.assertFalse(cons.outputs()[0].is_polymorphic())

        # Tooltips omit "Accepts:" on single-type ports and show chips on multi-type ports.
        self.assertNotIn("Accepts:", self._hover_port(cm, cm.inputs()[0]))
        self.assertNotIn("Accepts:", self._hover_port(clip, clip.inputs()[1]))
        self.assertNotIn("Accepts:", self._hover_port(cg, cg.inputs()[0]))

        for poly_item, poly_port in ((vi, vi.inputs()[0]), (fetch, fetch.inputs()[0])):
            tip = self._hover_port(poly_item, poly_port)
            self.assertIn("Accepts:", tip)
            self.assertIn("&#9679;", tip)

        # Tooltips cap accepted chips at 4 and summarize overflow as "+{n} more…".
        exp_tbl = self.canvas.add_node("lynceus.nodes.table.export_table", QPointF(600, 320))
        extra_ids = ("table_t1", "table_t2", "table_t3", "table_t4")
        try:
            for tid in extra_ids:
                register_spec(PortSpec(tid, tid.upper(), "#b98c6b", parent="table"))
            tbl_tip = self._hover_port(exp_tbl, exp_tbl.inputs()[0])
            self.assertIn("Accepts:", tbl_tip)
            self.assertIn("+2 more…", tbl_tip)
        finally:
            for tid in extra_ids:
                _PORT_SPECS.pop(tid, None)
            _REACHABLE_CACHE.clear()
            _ANCESTOR_CACHE.clear()

    def test_optional_socket_hollow_vs_hovered_vs_connected_fill(self) -> None:
        fetch = self.canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(300, 0))
        in_vec = self.canvas.add_node("lynceus.nodes.vector.input_vector", QPointF(0, 0))
        aoi = fetch.inputs()[0]
        self.assertFalse(aoi.required)

        # Disconnected & unhovered optional socket stays completely hollow (alpha == 0 at center).
        fetch._hovered_port = None
        self.assertEqual(self._sample_port_center_alpha(fetch, aoi), 0)

        # Disconnected & hovered gets a translucent hover tint (not opaque solid).
        fetch._hovered_port = aoi
        hover_alpha = self._sample_port_center_alpha(fetch, aoi)
        self.assertGreater(hover_alpha, 0)
        self.assertLess(hover_alpha, 150)

        # Connected optional socket paints solid opaque fill.
        fetch._hovered_port = None
        self.canvas._create_connection(in_vec.outputs()[0], aoi)
        self.assertEqual(self._sample_port_center_alpha(fetch, aoi), 255)

    def test_fetch_satellite_aoi_and_downstream_compatibility_plus_wire_drag(self) -> None:
        in_v = self.canvas.add_node("lynceus.nodes.vector.input_vector", QPointF(0, 0))
        in_r = self.canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(0, 140))
        fetch = self.canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(260, 40))

        self.assertEqual(len(fetch.inputs()), 1)
        self.assertEqual(fetch.inputs()[0].name, "AOI")
        self.assertFalse(fetch.inputs()[0].required)
        self.assertTrue(in_v.outputs()[0].can_connect_to(fetch.inputs()[0]))
        self.assertTrue(in_r.outputs()[0].can_connect_to(fetch.inputs()[0]))

        # Fetch Satellite Imagery (imagery) connects cleanly into all raster/imagery consumers.
        fetch_out = fetch.outputs()[0]
        td = self.canvas.add_node("lynceus.nodes.raster.ops.terrain_derivatives", QPointF(540, 0))
        cnt = self.canvas.add_node("lynceus.nodes.raster.ops.contour_lines", QPointF(540, 120))
        chm = self.canvas.add_node("lynceus.nodes.lidar.terrain.generate_chm", QPointF(540, 240))
        clip = self.canvas.add_node("lynceus.nodes.raster.ops.clip_raster", QPointF(540, 360))
        cm = self.canvas.add_node("lynceus.nodes.imagery.cloud_mask", QPointF(540, 480))

        for target_in in (
            td.inputs()[0],
            cnt.inputs()[0],
            chm.inputs()[0],
            clip.inputs()[0],
            cm.inputs()[0],
        ):
            self.assertTrue(fetch_out.can_connect_to(target_in), repr(target_in))

        # Bidirectional wire-drag highlighting & snap on canvas.
        out_raster = in_r.outputs()[0]
        self.canvas._start_wire(out_raster)
        try:
            self.assertTrue(td._drag_active)
            self.assertIn(td.inputs()[0], td._drag_compatible_ports)
            self.assertTrue(cm._drag_active)
            self.assertNotIn(cm.inputs()[0], cm._drag_compatible_ports)

            target_pos = self.canvas._port_scene_pos(td.inputs()[0]) + QPointF(12, 4)
            self.canvas._update_ghost(target_pos)
            self.assertIs(td._drag_snap_port, td.inputs()[0])
            self.canvas._finish_wire(target_pos)
        finally:
            if self.canvas._wire_source is not None:
                self.canvas._finish_wire(QPointF(-9999, -9999))

        self.assertFalse(td._drag_active)
        self.assertEqual(len(self.canvas._connections), 1)

        # Reverse drag from Cloud Mask Imagery input back to Fetch Satellite Imagery output.
        cm_in = cm.inputs()[0]
        self.canvas._start_wire(cm_in)
        self.assertIn(fetch_out, fetch._drag_compatible_ports)
        self.canvas._finish_wire(self.canvas._port_scene_pos(fetch_out))
        self.assertEqual(len(self.canvas._connections), 2)
        self.assertIs(self.canvas._connections[-1].source, fetch_out)
        self.assertIs(self.canvas._connections[-1].target, cm_in)

    def test_generic_typevar_propagation_widening_restore_and_reverse_chm_order(self) -> None:
        from lynceus.processing.steps import _inject_input_paths
        from lynceus.ui.nodes import canvas_groups

        fetch1 = self.canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(0, 0))
        fetch2 = self.canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(0, 140))
        in_r = self.canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(0, 280))

        clip = self.canvas.add_node("lynceus.nodes.raster.ops.clip_raster", QPointF(300, 0))
        reproj = self.canvas.add_node("lynceus.nodes.raster.ops.reproject_raster", QPointF(580, 0))
        cm = self.canvas.add_node("lynceus.nodes.imagery.cloud_mask", QPointF(860, 0))
        merge = self.canvas.add_node("lynceus.nodes.raster.ops.merge_rasters", QPointF(300, 220))

        # Initially unbound generic raster ports render as diamonds.
        self.assertEqual(clip.outputs()[0].port_type_id, "raster")
        self.assertTrue(clip.outputs()[0].is_polymorphic())

        # Wire Fetch Satellite (imagery) -> Clip -> Reproject -> Cloud Mask sequentially.
        self.canvas._create_connection(fetch1.outputs()[0], clip.inputs()[0])
        self.assertEqual(clip.inputs()[0].port_type_id, "imagery")
        self.assertEqual(clip.outputs()[0].port_type_id, "imagery")
        self.assertFalse(clip.outputs()[0].is_polymorphic())

        self.canvas._create_connection(clip.outputs()[0], reproj.inputs()[0])
        self.assertEqual(reproj.outputs()[0].port_type_id, "imagery")
        self.assertFalse(reproj.outputs()[0].is_polymorphic())

        self.canvas._create_connection(reproj.outputs()[0], cm.inputs()[0])
        self.assertEqual(len(self.canvas._connections), 3)

        # Unplugging upstream unbinds Clip & Reproject back to generic diamond and drops invalid wire.
        self.canvas._disconnect(clip.inputs()[0].connections[0])
        self.assertEqual(clip.outputs()[0].port_type_id, "raster")
        self.assertTrue(clip.outputs()[0].is_polymorphic())
        self.assertEqual(reproj.outputs()[0].port_type_id, "raster")
        self.assertTrue(reproj.outputs()[0].is_polymorphic())
        self.assertEqual(len(self.canvas._connections), 1)

        # Dynamic ports on Merge Rasters grow and widen T on mixed imagery + raster.
        self.assertEqual(len(merge.inputs()), 2)
        self.canvas._create_connection(fetch1.outputs()[0], merge.inputs()[0])
        self.canvas._create_connection(fetch2.outputs()[0], merge.inputs()[1])
        self.assertEqual(len(merge.inputs()), 3)
        self.assertEqual(merge.outputs()[0].port_type_id, "imagery")
        self.assertFalse(merge.outputs()[0].is_polymorphic())

        self.canvas._create_connection(in_r.outputs()[0], merge.inputs()[2])
        self.assertEqual(len(merge.inputs()), 4)
        self.assertEqual(merge.outputs()[0].port_type_id, "raster")
        self.assertFalse(merge.outputs()[0].is_polymorphic())

        # Reconnect Fetch Satellite -> Clip -> Reproject -> Cloud Mask, serialize reversed, and restore.
        self.canvas._create_connection(fetch1.outputs()[0], clip.inputs()[0])
        self.assertEqual(reproj.outputs()[0].port_type_id, "imagery")
        self.canvas._create_connection(reproj.outputs()[0], cm.inputs()[0])
        doc = self.canvas.serialize_graph()
        doc["edges"] = list(reversed(doc["edges"]))

        warnings = self.canvas.restore_graph(doc)
        self.assertEqual(warnings, [])
        self.assertEqual(len(self.canvas._connections), 6)

        restored_merge = next(
            it for it in self.canvas._node_items
            if it.node_id() == "lynceus.nodes.raster.ops.merge_rasters"
        )
        self.assertEqual(len(restored_merge.inputs()), 4)
        self.assertEqual(restored_merge.outputs()[0].port_type_id, "raster")

        # Reverse-order wiring on Generate CHM preserves DTM -> in0, DSM -> in1.
        self.canvas.clear_graph()
        dtm_in = self.canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(0, 0))
        dsm_in = self.canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(0, 140))
        chm = self.canvas.add_node("lynceus.nodes.lidar.terrain.generate_chm", QPointF(300, 60))

        self.canvas._create_connection(dsm_in.outputs()[0], chm.inputs()[1])
        self.canvas._create_connection(dtm_in.outputs()[0], chm.inputs()[0])

        typed = self.canvas._typed_edges()
        self.assertEqual(
            [(e[0], e[1]) for e in typed],
            [(dtm_in.iid, chm.iid), (dsm_in.iid, chm.iid)],
        )

        flat_run = canvas_groups.prepare_flattened_run(self.canvas.serialize_graph())
        self.assertEqual(
            [(e[0], e[1]) for e in flat_run["edges"]],
            [(dtm_in.iid, chm.iid), (dsm_in.iid, chm.iid)],
        )

        def caps_of(iid: str) -> tuple[str, dict]:
            if iid == dtm_in.iid:
                return ("lynceus.nodes.raster.input_raster", {"output_files": {"raster": "dtm.tif"}})
            return ("lynceus.nodes.raster.input_raster", {"output_files": {"raster": "dsm.tif"}})

        ctx = {"session_dir": "/tmp/sess"}
        _inject_input_paths(ctx, "lynceus.nodes.lidar.terrain.generate_chm", typed, caps_of)
        self.assertEqual(ctx["in0_path"], str(Path("/tmp/sess") / "dtm.tif"))
        self.assertEqual(ctx["in1_path"], str(Path("/tmp/sess") / "dsm.tif"))

    def test_swapped_dtm_dsm_warning_on_chm_canvas_connection(self) -> None:
        self.canvas.clear_graph()
        dtm = self.canvas.add_node("lynceus.nodes.lidar.terrain.generate_dtm", QPointF(0, 0))
        dsm = self.canvas.add_node("lynceus.nodes.lidar.terrain.generate_dsm", QPointF(0, 140))
        chm = self.canvas.add_node("lynceus.nodes.lidar.terrain.generate_chm", QPointF(300, 60))

        seen: list[tuple[str, str]] = []
        self.canvas.message_requested.connect(lambda txt, kind="info": seen.append((txt, kind)))

        # Swapped wiring emits warning.
        self.canvas._create_connection(dsm.outputs()[0], chm.inputs()[0])
        self.canvas._create_connection(dtm.outputs()[0], chm.inputs()[1])
        swapped_warns = [txt for txt, kind in seen if kind == "warning" and "swapped" in txt.lower()]
        self.assertEqual(len(swapped_warns), 2)

        # Correct wiring emits no warning.
        seen.clear()
        for c in list(self.canvas._connections):
            self.canvas._disconnect(c)
        self.canvas._create_connection(dtm.outputs()[0], chm.inputs()[0])
        self.canvas._create_connection(dsm.outputs()[0], chm.inputs()[1])
        self.assertEqual([w for w in seen if w[1] == "warning"], [])

    def test_polymorphic_port_cycles_colors_and_inspector_lists_compatible_inputs(self) -> None:
        from PySide6.QtWidgets import QLabel

        from lynceus.nodes.ports import get_port_color
        from lynceus.ui.inspector import InspectorPanel

        self.canvas.clear_graph()
        draw = self.canvas.add_node("lynceus.nodes.vector.draw_polygons", QPointF(0, 0))
        fetch = self.canvas.add_node("lynceus.nodes.imagery.fetch_satellite", QPointF(300, 0))
        band_c = self.canvas.add_node("lynceus.nodes.imagery.band_composite", QPointF(600, 0))

        aoi_port = fetch.inputs()[0]
        bc_in = band_c.inputs()[0]

        # Unwired polymorphic ports report >= 2 cycle colors and vary per 2 s tick.
        aoi_cycle = aoi_port.cycle_colors()
        self.assertGreaterEqual(len(aoi_cycle), 2)
        self.assertIn(get_port_color("vector"), aoi_cycle)
        self.assertIn(get_port_color("raster"), aoi_cycle)
        self.assertNotEqual(
            aoi_port.active_display_color(0),
            aoi_port.active_display_color(1),
        )
        self.assertTrue(fetch.has_cycling_ports())

        bc_cycle = bc_in.cycle_colors()
        self.assertEqual(
            set(bc_cycle),
            {get_port_color("imagery"), get_port_color("raster")},
        )

        # Normal circle input ports that accept subtypes/traits (e.g. Raster = Raster+Imagery,
        # Table = Table+Vector) also cycle colors when unwired and lock when wired; strict
        # single-format inputs (e.g. Imagery only) never cycle.
        td = self.canvas.add_node("lynceus.nodes.raster.ops.terrain_derivatives", QPointF(0, 260))
        exp_tbl = self.canvas.add_node("lynceus.nodes.table.export_table", QPointF(300, 260))
        cm = self.canvas.add_node("lynceus.nodes.imagery.cloud_mask", QPointF(600, 260))
        self.assertFalse(td.inputs()[0].is_polymorphic())
        self.assertEqual(
            set(td.inputs()[0].cycle_colors()),
            {get_port_color("raster"), get_port_color("imagery")},
        )
        self.assertFalse(exp_tbl.inputs()[0].is_polymorphic())
        self.assertEqual(
            set(exp_tbl.inputs()[0].cycle_colors()),
            {get_port_color("table"), get_port_color("vector")},
        )
        self.assertEqual(cm.inputs()[0].cycle_colors(), ())
        self.canvas._create_connection(fetch.outputs()[0], td.inputs()[0])
        self.assertEqual(td.inputs()[0].cycle_colors(), ())
        self.assertEqual(td.inputs()[0].active_display_color(0), get_port_color("imagery"))
        self.assertEqual(td.inputs()[0].active_display_color(1), get_port_color("imagery"))
        self.canvas._disconnect(td.inputs()[0].connections[0])
        self.assertEqual(
            set(td.inputs()[0].cycle_colors()),
            {get_port_color("raster"), get_port_color("imagery")},
        )

        # Inspector lists compatible input ports and accepted formats for selected node.
        inspector = InspectorPanel()
        try:
            inspector.set_node(draw)  # Source node (0 inputs) has no Input ports summary.
            self.assertIsNone(
                inspector.findChild(QLabel, "inspectorPortsSummary")
            )

            inspector.set_node(fetch)
            ports_lbl = inspector.findChild(QLabel, "inspectorPortsSummary")
            self.assertIsNotNone(ports_lbl)
            assert ports_lbl is not None
            txt = ports_lbl.text()
            self.assertIn("AOI", txt)
            self.assertIn("Vector", txt)
            self.assertIn("Raster", txt)
            self.assertNotIn("Connected", txt)

            # Wiring Vector locks the polymorphic socket color to Vector blue and updates Inspector.
            self.canvas._create_connection(draw.outputs()[0], aoi_port)
            self.assertEqual(aoi_port.cycle_colors(), ())
            self.assertEqual(
                aoi_port.active_display_color(0), get_port_color("vector")
            )
            self.assertEqual(
                aoi_port.active_display_color(1), get_port_color("vector")
            )
            self.assertFalse(fetch.has_cycling_ports())

            inspector.refresh()
            ports_lbl_wired = inspector.findChild(QLabel, "inspectorPortsSummary")
            self.assertIsNotNone(ports_lbl_wired)
            assert ports_lbl_wired is not None
            self.assertIn("Connected", ports_lbl_wired.text())

            # Disconnecting resumes cycling cleanly.
            self.canvas._disconnect(aoi_port.connections[0])
            self.assertGreaterEqual(len(aoi_port.cycle_colors()), 2)
            self.assertTrue(fetch.has_cycling_ports())
        finally:
            inspector.deleteLater()


if __name__ == "__main__":
    unittest.main()
