# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for Group (subgraph) node flattening, validation, CLI, and canvas UI."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from lynceus import project as project_io
from lynceus.nodes._subgraph import (
    collect_all_node_ids,
    flatten_project_doc,
)
from lynceus.nodes.flow.group import (
    GROUP_INPUT_ID,
    GROUP_NODE_ID,
    GROUP_OUTPUT_ID,
)

LOAD_ID = "lynceus.nodes.lidar.source.load_las_laz"
SOR_ID = "lynceus.nodes.lidar.clean.class_noise"
NOISE_ID = "lynceus.nodes.lidar.clean.decimate"
GROUND_ID = "lynceus.nodes.lidar.terrain.classify_ground"
DTM_ID = "lynceus.nodes.lidar.terrain.generate_dtm"
CHM_DIFF_ID = "lynceus.nodes.raster.ops.chm_difference"


class SubgraphFlattenTests(unittest.TestCase):
    def test_flatten_single_group_rewires_external_and_internal_edges(self) -> None:
        doc = {
            "nodes": [
                {"iid": "src1", "id": LOAD_ID, "config": {"file_path": "/tmp/a.laz"}},
                {
                    "iid": "grp1",
                    "id": GROUP_NODE_ID,
                    "config": {
                        "subgraph": {
                            "inputs": [
                                {"port_type": "point_cloud", "name": "Point Cloud", "required": True}
                            ],
                            "outputs": [
                                {"port_type": "point_cloud", "name": "Point Cloud"}
                            ],
                            "nodes": [
                                {"iid": "c1", "id": SOR_ID, "config": {"pipeline": {"k": 8}}},
                                {"iid": "c2", "id": NOISE_ID, "config": {}},
                            ],
                            "edges": [
                                {"src": GROUP_INPUT_ID, "src_out": 0, "dst": "c1", "dst_in": 0, "out_type": "point_cloud", "in_type": "point_cloud"},
                                {"src": "c1", "src_out": 0, "dst": "c2", "dst_in": 0, "out_type": "point_cloud", "in_type": "point_cloud"},
                                {"src": "c2", "src_out": 0, "dst": GROUP_OUTPUT_ID, "dst_in": 0, "out_type": "point_cloud", "in_type": "point_cloud"},
                            ],
                        }
                    },
                },
                {"iid": "dtm1", "id": DTM_ID, "config": {}},
            ],
            "edges": [
                {"src": "src1", "src_out": 0, "dst": "grp1", "dst_in": 0, "out_type": "point_cloud", "in_type": "point_cloud"},
                {"src": "grp1", "src_out": 0, "dst": "dtm1", "dst_in": 0, "out_type": "point_cloud", "in_type": "point_cloud"},
            ],
        }
        flat = flatten_project_doc(doc)
        node_iids = [n["iid"] for n in flat["nodes"]]
        self.assertEqual(node_iids, ["src1", "grp1::c1", "grp1::c2", "dtm1"])
        self.assertEqual(flat["group_children"]["grp1"], ["grp1::c1", "grp1::c2"])
        edge_pairs = [(e["src"], e["dst"]) for e in flat["edges"]]
        self.assertEqual(
            edge_pairs,
            [
                ("grp1::c1", "grp1::c2"),
                ("src1", "grp1::c1"),
                ("grp1::c2", "dtm1"),
            ],
        )

    def test_flatten_nested_groups_and_distinct_port_indices(self) -> None:
        inner_sub = {
            "inputs": [{"port_type": "raster", "name": "A"}, {"port_type": "raster", "name": "B"}],
            "outputs": [{"port_type": "raster", "name": "Diff"}],
            "nodes": [{"iid": "diff", "id": CHM_DIFF_ID, "config": {}}],
            "edges": [
                {"src": GROUP_INPUT_ID, "src_out": 0, "dst": "diff", "dst_in": 0, "out_type": "raster", "in_type": "raster"},
                {"src": GROUP_INPUT_ID, "src_out": 1, "dst": "diff", "dst_in": 1, "out_type": "raster", "in_type": "raster"},
                {"src": "diff", "src_out": 0, "dst": GROUP_OUTPUT_ID, "dst_in": 0, "out_type": "raster", "in_type": "raster"},
            ],
        }
        outer_sub = {
            "inputs": [{"port_type": "raster", "name": "A"}, {"port_type": "raster", "name": "B"}],
            "outputs": [{"port_type": "raster", "name": "Diff"}],
            "nodes": [{"iid": "inner", "id": GROUP_NODE_ID, "config": {"subgraph": inner_sub}}],
            "edges": [
                {"src": GROUP_INPUT_ID, "src_out": 0, "dst": "inner", "dst_in": 0, "out_type": "raster", "in_type": "raster"},
                {"src": GROUP_INPUT_ID, "src_out": 1, "dst": "inner", "dst_in": 1, "out_type": "raster", "in_type": "raster"},
                {"src": "inner", "src_out": 0, "dst": GROUP_OUTPUT_ID, "dst_in": 0, "out_type": "raster", "in_type": "raster"},
            ],
        }
        doc = {
            "nodes": [
                {"iid": "a", "id": "chm_a", "config": {}},
                {"iid": "b", "id": "chm_b", "config": {}},
                {"iid": "outer", "id": GROUP_NODE_ID, "config": {"subgraph": outer_sub}},
            ],
            "edges": [
                {"src": "a", "src_out": 0, "dst": "outer", "dst_in": 0, "out_type": "raster", "in_type": "raster"},
                {"src": "b", "src_out": 0, "dst": "outer", "dst_in": 1, "out_type": "raster", "in_type": "raster"},
            ],
        }
        flat = flatten_project_doc(doc)
        self.assertIn("outer::inner::diff", [n["iid"] for n in flat["nodes"]])
        dst_ins = {(e["src"], e["dst"], e.get("dst_in")) for e in flat["edges"]}
        self.assertEqual(
            dst_ins,
            {
                ("a", "outer::inner::diff", 0),
                ("b", "outer::inner::diff", 1),
            },
        )

    def test_validate_nodes_checks_inside_groups(self) -> None:
        doc = {
            "nodes": [
                {
                    "iid": "g1",
                    "id": GROUP_NODE_ID,
                    "config": {
                        "subgraph": {
                            "nodes": [{"iid": "x", "id": "nonexistent.fake.node"}]
                        }
                    },
                }
            ],
            "edges": [],
        }
        ids = collect_all_node_ids(doc)
        self.assertIn("nonexistent.fake.node", ids)
        missing = project_io.validate_nodes(doc)
        self.assertEqual(missing, ["nonexistent.fake.node"])


class GroupCanvasUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_group_selected_enter_exit_and_ungroup(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            expose_inner_port,
            group_selected,
            ungroup_item,
        )
        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        sor = canvas.add_node(SOR_ID, QPointF(260, 0))
        noise = canvas.add_node(NOISE_ID, QPointF(520, 0))
        dtm = canvas.add_node(DTM_ID, QPointF(780, 0))

        canvas._create_connection(src.outputs()[0], sor.inputs()[0])
        canvas._create_connection(sor.outputs()[0], noise.inputs()[0])
        canvas._create_connection(noise.outputs()[0], dtm.inputs()[0])

        for it in canvas._node_items:
            it.setSelected(it in (sor, noise))

        grp = group_selected(canvas)
        self.assertIsInstance(grp, GroupNodeItem)
        self.assertEqual(len(grp.inputs()), 2)  # 1 exposed + 1 trailing '+'
        self.assertEqual(len(grp.outputs()), 1)
        # Root now has: src, grp, dtm
        self.assertEqual(len(canvas._node_items), 3)
        self.assertEqual(len(canvas._connections), 2)

        # Enter group: boundary nodes + 2 inner nodes + breadcrumb visible
        canvas.enter_group(grp)
        self.assertEqual(len(canvas._group_stack), 1)
        self.assertFalse(canvas._group_breadcrumb.isHidden())
        self.assertEqual(len(canvas._node_items), 4)

        # Serialize while inside group -> still returns full root doc
        saved = canvas.serialize_graph()
        self.assertEqual(len(saved["nodes"]), 3)
        self.assertTrue(any(n["id"] == GROUP_NODE_ID for n in saved["nodes"]))

        # Expose an extra output inside the group
        inner_sor = next(it for it in canvas._node_items if it.node_id() == SOR_ID)
        expose_inner_port(canvas, inner_sor.outputs()[0])

        # Exit back to root -> GroupNodeItem now has 2 outputs
        canvas.exit_group_to(0)
        self.assertEqual(len(canvas._group_stack), 0)
        self.assertTrue(canvas._group_breadcrumb.isHidden())
        restored_grp = next(
            it for it in canvas._node_items if isinstance(it, GroupNodeItem)
        )
        self.assertEqual(len(restored_grp.outputs()), 2)

        # Ungroup -> back to 4 root nodes and 3 connections
        ungroup_item(canvas, restored_grp)
        self.assertEqual(len(canvas._node_items), 4)
        self.assertEqual(len(canvas._connections), 3)
        canvas.close()

    def test_wire_drop_onto_empty_group_auto_exposes_input(self) -> None:
        from lynceus.nodes.ports import ANY_PORT_ID
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import handle_group_node_wire_drop
        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        grp = canvas.add_node(GROUP_NODE_ID, QPointF(300, 0))
        self.assertIsInstance(grp, GroupNodeItem)
        # Empty group starts with 1 gray '+' virtual input port
        self.assertEqual(len(grp.inputs()), 1)
        self.assertEqual(grp.inputs()[0].port_type_id, ANY_PORT_ID)

        # Connect directly to the '+' virtual port -> promotes + adds new '+'
        canvas._create_connection(src.outputs()[0], grp.inputs()[0])
        self.assertEqual(len(grp.inputs()), 2)
        self.assertEqual(grp.inputs()[0].port_type_id, "point_cloud")
        self.assertEqual(grp.inputs()[1].port_type_id, ANY_PORT_ID)
        self.assertEqual(len(canvas._connections), 1)

        # Dropping a second wire on the node preserves the first connection
        src2 = canvas.add_node(LOAD_ID, QPointF(0, 120))
        drop_pos = grp.mapToScene(grp.boundingRect().center())
        handled2 = handle_group_node_wire_drop(canvas, src2.outputs()[0], drop_pos)
        self.assertTrue(handled2)
        self.assertEqual(len(grp.inputs()), 3)
        self.assertEqual(len(canvas._connections), 2)

        # Disconnecting the first wire removes its exposed port
        canvas._disconnect(canvas._connections[0])
        self.assertEqual(len(grp.inputs()), 2)  # 1 remaining + 1 '+'
        self.assertEqual(len(canvas._connections), 1)

        # Deleting a selected wire via delete_selected() also removes its port
        grp.setSelected(False)
        canvas._connections[0].path_item.setSelected(True)
        canvas.delete_selected()
        self.assertEqual(len(canvas._connections), 0)
        self.assertEqual(len(grp.inputs()), 1)
        self.assertEqual(grp.inputs()[0].port_type_id, ANY_PORT_ID)
        self.assertEqual(grp.subgraph()["inputs"], [])
        canvas.close()

    def test_selecting_group_in_inspector_shows_no_popup_window(self) -> None:
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.inspector import InspectorPanel

        shown_windows: list[object] = []

        class _ShowWatcher(QObject):
            def eventFilter(self, obj, ev):
                if (
                    ev.type() == QEvent.Type.Show
                    and hasattr(obj, "isWindow")
                    and obj.isWindow()
                ):
                    shown_windows.append(obj)
                return False

        app = QApplication.instance()
        watcher = _ShowWatcher()
        app.installEventFilter(watcher)
        try:
            from lynceus.nodes.flow.group import NODE_ID as GROUP_NODE_ID
            from lynceus.ui.nodes.canvas import NodeCanvasView

            canvas = NodeCanvasView()
            inspector = InspectorPanel()
            canvas.node_selected.connect(inspector.set_node)
            grp = canvas.add_node(GROUP_NODE_ID, QPointF(100, 100))
            canvas._select_node(grp)
            app.processEvents()
            self.assertEqual(shown_windows, [])
            inspector.close()
            canvas.close()
        finally:
            app.removeEventFilter(watcher)

    def test_prepare_flattened_run_succeeds_with_group(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            build_root_document,
            group_selected,
            prepare_flattened_run,
        )

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        sor = canvas.add_node(SOR_ID, QPointF(260, 0))
        dtm = canvas.add_node(DTM_ID, QPointF(520, 0))
        canvas._create_connection(src.outputs()[0], sor.inputs()[0])
        canvas._create_connection(sor.outputs()[0], dtm.inputs()[0])
        canvas.scene().clearSelection()
        sor.setSelected(True)
        grp = group_selected(canvas)
        self.assertIsNotNone(grp)

        flat_run = prepare_flattened_run(build_root_document(canvas))
        node_ids = {nid for _, nid in flat_run["nodes"]}
        self.assertIn(LOAD_ID, node_ids)
        self.assertIn(SOR_ID, node_ids)
        self.assertIn(DTM_ID, node_ids)
        self.assertTrue(flat_run["missing_loader_file"])
        canvas.close()

    def test_prepare_flattened_run_respects_muted_group_and_inner_node(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            build_root_document,
            enter_group,
            exit_to_level,
            group_selected,
            prepare_flattened_run,
        )

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        sor = canvas.add_node(SOR_ID, QPointF(260, 0))
        dtm = canvas.add_node(DTM_ID, QPointF(520, 0))
        canvas._create_connection(src.outputs()[0], sor.inputs()[0])
        canvas._create_connection(sor.outputs()[0], dtm.inputs()[0])
        canvas.scene().clearSelection()
        sor.setSelected(True)
        grp = group_selected(canvas)
        self.assertIsNotNone(grp)

        # Case 1: mute the Group node itself -> inner SOR is skipped and src bridges to dtm.
        grp.set_muted(True)
        flat_run = prepare_flattened_run(build_root_document(canvas))
        node_ids = {nid for _, nid in flat_run["nodes"]}
        self.assertIn(LOAD_ID, node_ids)
        self.assertNotIn(SOR_ID, node_ids)
        self.assertIn(DTM_ID, node_ids)
        self.assertEqual(len(flat_run["edges"]), 1)
        self.assertEqual(flat_run["edges"][0][0], src.iid)
        self.assertEqual(flat_run["edges"][0][1], dtm.iid)

        # Case 2: unmute the Group, mute the inner SOR node -> same bypass behavior.
        grp.set_muted(False)
        enter_group(canvas, grp)
        inner_sor = next(n for n in canvas._node_items if n.node_id() == SOR_ID)
        inner_sor.set_muted(True)
        exit_to_level(canvas, 0)

        flat_run2 = prepare_flattened_run(build_root_document(canvas))
        node_ids2 = {nid for _, nid in flat_run2["nodes"]}
        self.assertIn(LOAD_ID, node_ids2)
        self.assertNotIn(SOR_ID, node_ids2)
        self.assertIn(DTM_ID, node_ids2)
        self.assertEqual(len(flat_run2["edges"]), 1)
        self.assertEqual(flat_run2["edges"][0][0], src.iid)
        self.assertEqual(flat_run2["edges"][0][1], dtm.iid)
        canvas.close()

    def test_undo_redo_inside_group_stays_inside_group(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import enter_group, group_selected

        canvas = NodeCanvasView()
        sor = canvas.add_node(SOR_ID, QPointF(0, 0))
        canvas.scene().clearSelection()
        sor.setSelected(True)
        grp = group_selected(canvas)
        self.assertIsNotNone(grp)

        enter_group(canvas, grp)
        self.assertEqual(len(canvas._group_stack), 1)
        canvas.add_node(DTM_ID, QPointF(260, 0))
        self.assertTrue(any(it.node_id() == DTM_ID for it in canvas._node_items))

        canvas.undo()
        self.assertEqual(len(canvas._group_stack), 1)
        self.assertFalse(any(it.node_id() == DTM_ID for it in canvas._node_items))
        self.assertTrue(any(it.node_id() == SOR_ID for it in canvas._node_items))

        canvas.redo()
        self.assertEqual(len(canvas._group_stack), 1)
        self.assertTrue(any(it.node_id() == DTM_ID for it in canvas._node_items))
        canvas.close()

    def test_collect_flattened_node_labels_resolves_group_children(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            collect_flattened_node_labels,
            group_selected,
        )

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        sor = canvas.add_node(SOR_ID, QPointF(260, 0))
        canvas._create_connection(src.outputs()[0], sor.inputs()[0])
        sor.setSelected(True)
        grp = group_selected(canvas)
        self.assertIsNotNone(grp)
        grp.set_label("Limpieza")

        node_info, custom_labels = collect_flattened_node_labels(canvas)
        flat_key = f"{grp.iid}::{sor.iid}"
        self.assertIn(flat_key, node_info)
        self.assertIn(flat_key, custom_labels)
        self.assertTrue(custom_labels[flat_key].startswith("Limpieza \u203a "))
        canvas.close()

    def test_nested_group_breadcrumb_stays_sized_and_navigable(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import enter_group, exit_to_level

        canvas = NodeCanvasView()
        canvas.resize(1200, 800)
        canvas.show()
        g1 = canvas.add_node(GROUP_NODE_ID, QPointF(0, 0))
        g1.set_label("Outer")
        enter_group(canvas, g1)
        self.assertEqual(len(canvas._group_stack), 1)
        self.assertTrue(canvas._group_breadcrumb.isVisible())
        self.assertGreater(canvas._group_breadcrumb.width(), 100)
        self.assertGreater(canvas._group_breadcrumb.height(), 15)

        g2 = canvas.add_node(GROUP_NODE_ID, QPointF(0, 0))
        g2.set_label("Inner")
        enter_group(canvas, g2)
        self.assertEqual(len(canvas._group_stack), 2)
        self.assertTrue(canvas._group_breadcrumb.isVisible())
        self.assertGreater(canvas._group_breadcrumb.width(), 100)
        self.assertGreater(canvas._group_breadcrumb.height(), 15)

        exit_to_level(canvas, 1)
        self.assertEqual(len(canvas._group_stack), 1)
        self.assertTrue(canvas._group_breadcrumb.isVisible())
        self.assertGreater(canvas._group_breadcrumb.width(), 100)

        exit_to_level(canvas, 0)
        self.assertEqual(len(canvas._group_stack), 0)
        self.assertFalse(canvas._group_breadcrumb.isVisible())
        canvas.close()

    def test_collect_flattened_node_labels_while_inside_nested_group(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            collect_flattened_node_labels,
            enter_group,
            exit_to_level,
        )

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        g1 = canvas.add_node(GROUP_NODE_ID, QPointF(260, 0))
        g1.set_label("Outer")
        enter_group(canvas, g1)
        g2 = canvas.add_node(GROUP_NODE_ID, QPointF(0, 0))
        g2.set_label("Inner")
        enter_group(canvas, g2)
        dtm = canvas.add_node(DTM_ID, QPointF(0, 0))
        dtm_iid = dtm.iid

        node_info, custom_labels = collect_flattened_node_labels(canvas)
        flat_key = f"{g1.iid}::{g2.iid}::{dtm_iid}"
        self.assertIn(src.iid, node_info)
        self.assertIn(flat_key, node_info)
        self.assertIn(flat_key, custom_labels)
        self.assertTrue(custom_labels[flat_key].startswith("Outer \u203a Inner \u203a "))

        exit_to_level(canvas, 0)
        canvas.close()

    def test_nested_group_preserves_outer_ports_and_boundaries_on_exit(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            build_root_document,
            enter_group,
            exit_to_level,
            group_selected,
        )
        from lynceus.ui.nodes.widgets.group import (
            GroupInputNodeItem,
            GroupNodeItem,
            GroupOutputNodeItem,
        )

        canvas = NodeCanvasView()
        src = canvas.add_node(LOAD_ID, QPointF(0, 0))
        dtm = canvas.add_node(DTM_ID, QPointF(260, 0))
        chm = canvas.add_node("lynceus.nodes.lidar.terrain.generate_chm", QPointF(520, 0))
        canvas._create_connection(src.outputs()[0], dtm.inputs()[0])
        canvas._create_connection(dtm.outputs()[0], chm.inputs()[0])

        dtm.setSelected(True)
        chm.setSelected(True)
        outer = group_selected(canvas)
        self.assertIsNotNone(outer)
        self.assertEqual([p["port_type"] for p in outer.subgraph()["inputs"]], ["point_cloud"])

        enter_group(canvas, outer)
        inner_chm = next(
            it for it in canvas._node_items
            if it.node_id() == "lynceus.nodes.lidar.terrain.generate_chm"
        )
        for it in canvas._node_items:
            it.setSelected(False)
        inner_chm.setSelected(True)
        inner = group_selected(canvas)
        self.assertIsNotNone(inner)
        self.assertEqual([p["port_type"] for p in inner.subgraph()["inputs"]], ["raster"])

        enter_group(canvas, inner)
        # While inside the nested group, build_root_document must keep Outer's
        # point_cloud port and Inner's dtm_mosaic port distinct.
        root_doc = build_root_document(canvas)
        outer_entry = next(n for n in root_doc["nodes"] if n["iid"] == outer.iid)
        outer_sub = outer_entry["config"]["subgraph"]
        self.assertEqual([p["port_type"] for p in outer_sub["inputs"]], ["point_cloud"])
        inner_entry = next(n for n in outer_sub["nodes"] if n["iid"] == inner.iid)
        self.assertEqual(
            [p["port_type"] for p in inner_entry["config"]["subgraph"]["inputs"]],
            ["raster"],
        )

        # Exit one level back to Outer: boundaries and internal wires must survive.
        exit_to_level(canvas, 1)
        self.assertEqual(len(canvas._group_stack), 1)
        in_bnd = next(it for it in canvas._node_items if isinstance(it, GroupInputNodeItem))
        out_bnd = next(it for it in canvas._node_items if isinstance(it, GroupOutputNodeItem))
        self.assertEqual([p.port_type_id for p in in_bnd.outputs()], ["point_cloud"])
        self.assertIsNotNone(out_bnd)
        inner_node = next(it for it in canvas._node_items if isinstance(it, GroupNodeItem))
        self.assertEqual(
            [p.port_type_id for p in inner_node.inputs() if p.port_type_id != "__any__"],
            ["raster"],
        )
        self.assertEqual(len(canvas._connections), 3)

        # Exit to Root: outer group still exposes point_cloud and stays wired to Load.
        exit_to_level(canvas, 0)
        outer_node = next(it for it in canvas._node_items if isinstance(it, GroupNodeItem))
        self.assertEqual(
            [p.port_type_id for p in outer_node.inputs() if p.port_type_id != "__any__"],
            ["point_cloud"],
        )
        self.assertEqual(len(canvas._connections), 1)
        canvas.close()

    def test_exposed_output_ports_use_descriptive_names(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            enter_group,
            exit_to_level,
            group_selected,
            promote_virtual_port,
        )
        from lynceus.ui.nodes.widgets.group import GroupOutputNodeItem

        canvas = NodeCanvasView()
        slope = canvas.add_node(
            "lynceus.nodes.raster.ops.terrain_derivatives", QPointF(0, 0)
        )
        canvas.set_strategy(slope, "slope")
        hillshade = canvas.add_node(
            "lynceus.nodes.raster.ops.terrain_derivatives", QPointF(0, 120)
        )
        canvas.set_strategy(hillshade, "hillshade")
        chm = canvas.add_node(
            "lynceus.nodes.lidar.terrain.generate_chm", QPointF(0, 240)
        )

        slope.setSelected(True)
        hillshade.setSelected(True)
        chm.setSelected(False)
        grp = group_selected(canvas)
        self.assertIsNotNone(grp)
        out_names = [p.name for p in grp.outputs()]
        self.assertEqual(out_names, ["Slope", "Hillshade"])

        # Also verify dropping/promoting a virtual '+' port on Group Output
        enter_group(canvas, grp)
        out_bnd = next(it for it in canvas._node_items if isinstance(it, GroupOutputNodeItem))
        inner_slope = canvas.add_node(
            "lynceus.nodes.raster.ops.terrain_derivatives", QPointF(0, 300)
        )
        canvas.set_strategy(inner_slope, "aspect")
        promote_virtual_port(canvas, inner_slope.outputs()[0], out_bnd.inputs()[-1])
        self.assertEqual(out_bnd.inputs()[-2].name, "Aspect")

        exit_to_level(canvas, 0)
        # Specific mosaic port names (non-generic) stay intact
        root_chm = next(
            it for it in canvas._node_items
            if it.node_id() == "lynceus.nodes.lidar.terrain.generate_chm"
        )
        for it in canvas._node_items:
            it.setSelected(False)
        root_chm.setSelected(True)
        grp_chm = group_selected(canvas)
        self.assertIsNotNone(grp_chm)
        self.assertEqual([p.name for p in grp_chm.outputs()], ["Generate CHM"])
        canvas.close()

    def test_saved_project_resolves_legacy_generic_group_output_names(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.widgets.group import GroupNodeItem

        legacy_doc = {
            "nodes": [
                {
                    "iid": "outer1",
                    "id": GROUP_NODE_ID,
                    "x": 0.0,
                    "y": 0.0,
                    "config": {
                        "subgraph": {
                            "inputs": [],
                            "outputs": [
                                {"port_type": "raster", "name": "Raster"},
                                {"port_type": "raster", "name": "Custom Name"},
                            ],
                            "nodes": [
                                {
                                    "iid": "inner1",
                                    "id": GROUP_NODE_ID,
                                    "x": 0.0,
                                    "y": 0.0,
                                    "config": {
                                        "subgraph": {
                                            "inputs": [],
                                            "outputs": [
                                                {"port_type": "raster", "name": "Raster"}
                                            ],
                                            "nodes": [
                                                {
                                                    "iid": "slp1",
                                                    "id": "lynceus.nodes.raster.ops.terrain_derivatives",
                                                    "x": 0.0,
                                                    "y": 0.0,
                                                    "config": {"strategy": "slope"},
                                                }
                                            ],
                                            "edges": [
                                                {
                                                    "src": "slp1",
                                                    "src_out": 0,
                                                    "dst": GROUP_OUTPUT_ID,
                                                    "dst_in": 0,
                                                    "out_type": "raster",
                                                    "in_type": "raster",
                                                }
                                            ],
                                        }
                                    },
                                },
                                {
                                    "iid": "hs1",
                                    "id": "lynceus.nodes.raster.ops.terrain_derivatives",
                                    "x": 0.0,
                                    "y": 100.0,
                                    "config": {"strategy": "hillshade"},
                                },
                            ],
                            "edges": [
                                {
                                    "src": "inner1",
                                    "src_out": 0,
                                    "dst": GROUP_OUTPUT_ID,
                                    "dst_in": 0,
                                    "out_type": "raster",
                                    "in_type": "raster",
                                },
                                {
                                    "src": "hs1",
                                    "src_out": 0,
                                    "dst": GROUP_OUTPUT_ID,
                                    "dst_in": 1,
                                    "out_type": "raster",
                                    "in_type": "raster",
                                },
                            ],
                        }
                    },
                }
            ],
            "edges": [],
        }

        canvas = NodeCanvasView()
        canvas.restore_graph(legacy_doc)
        outer = next(it for it in canvas._node_items if isinstance(it, GroupNodeItem))
        self.assertEqual([p.name for p in outer.outputs()], ["Slope", "Custom Name"])
        canvas.close()

    def test_copy_paste_and_duplicate_inside_group(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import enter_group, exit_to_level

        canvas = NodeCanvasView()
        grp = canvas.add_node(GROUP_NODE_ID, QPointF(0, 0))
        enter_group(canvas, grp)

        dtm = canvas.add_node(DTM_ID, QPointF(0, 0))
        chm = canvas.add_node("lynceus.nodes.lidar.terrain.generate_chm", QPointF(260, 0))
        canvas._create_connection(dtm.outputs()[0], chm.inputs()[0])

        # Select all (including boundary nodes) and copy/paste
        canvas.select_all()
        canvas.copy_selection()
        pasted = canvas.paste()
        self.assertIsNotNone(pasted)
        self.assertEqual(len(pasted), 2)
        self.assertEqual({it.node_id() for it in pasted}, {DTM_ID, "lynceus.nodes.lidar.terrain.generate_chm"})
        # Internal wire between pasted nodes was recreated
        self.assertEqual(len(canvas._connections), 2)

        # Duplicate inside group
        for it in canvas._node_items:
            it.setSelected(False)
        dtm.setSelected(True)
        duped = canvas.duplicate()
        self.assertIsNotNone(duped)
        self.assertEqual(len(duped), 1)
        self.assertEqual(duped[0].node_id(), DTM_ID)

        exit_to_level(canvas, 0)
        canvas.close()

    def test_enter_group_during_run_preserves_statuses_and_no_pending_changes(self) -> None:
        from lynceus.ui.nodes.canvas import NodeCanvasView
        from lynceus.ui.nodes.canvas_groups import (
            enter_group,
            exit_to_level,
            group_selected,
        )

        canvas = NodeCanvasView()
        dtm = canvas.add_node(DTM_ID, QPointF(0, 0))
        dtm_iid = dtm.iid
        dtm.set_selected(True)
        group = group_selected(canvas)
        self.assertIsNotNone(group)
        gid = group.iid

        # Simulate starting a run at root level.
        canvas._run_active = True
        canvas._item_by_iid = {item.iid: item for item in canvas._node_items}
        canvas._graph_snapshot = canvas.serialize_graph()
        canvas._active_group_children = {gid: [f"{gid}::{dtm_iid}"]}

        flat_child = f"{gid}::{dtm_iid}"
        canvas._on_worker_node_status(flat_child, "processing")
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        self.assertEqual(group._status, "processing")

        # Enter group mid-run: inner node must show "processing" and NO pending changes.
        enter_group(canvas, group)
        self.assertFalse(canvas._pending_has_changes())
        inner_dtm = canvas._item_by_iid[dtm_iid]
        self.assertEqual(inner_dtm._status, "processing")

        # Live status updates while inside group must paint the inner node.
        canvas._on_worker_node_status(flat_child, "done")
        QApplication.processEvents()
        self.assertEqual(inner_dtm._status, "done")

        # Exit back to root: group must show aggregated "done" and no pending changes.
        exit_to_level(canvas, 0)
        self.assertFalse(canvas._pending_has_changes())
        root_group = canvas._item_by_iid[gid]
        self.assertEqual(root_group._status, "done")
        canvas.close()


class GroupedExecutionAndClipboardTests(unittest.TestCase):
    def test_grouped_colliding_barriers_use_windows_safe_scope_dirs(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        import numpy as np
        import rasterio

        from lynceus.nodes._subgraph import (
            GROUP_INPUT_ID,
            GROUP_NODE_ID,
            GROUP_OUTPUT_ID,
            flatten_project_doc,
        )
        from lynceus.processing.controller_reuse import _module_bundle_files
        from lynceus.processing.steps import (
            build_ctx,
            build_dag,
            compile_pipeline,
        )

        veg_mod = "lynceus.nodes.raster.ops.vegetation_index"
        ras_mod = "lynceus.nodes.raster.input_raster"
        vec_mod = "lynceus.nodes.vector.input_vector"
        zon_mod = "lynceus.nodes.raster.ops.zonal_statistics"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ms_tif = root / "ms5.tif"
            nodata = -9999.0
            cube = np.stack([
                np.full((4, 4), 50.0, dtype=np.float32),   # B1 blue
                np.full((4, 4), 80.0, dtype=np.float32),   # B2 green
                np.full((4, 4), 100.0, dtype=np.float32),  # B3 red
                np.full((4, 4), 200.0, dtype=np.float32),  # B4 rededge
                np.full((4, 4), 300.0, dtype=np.float32),  # B5 nir
            ])
            with rasterio.open(
                str(ms_tif),
                "w",
                driver="GTiff",
                height=4,
                width=4,
                count=5,
                dtype="float32",
                crs="EPSG:32720",
                transform=rasterio.Affine(1.0, 0.0, 100.0, 0.0, -1.0, 100.0),
                nodata=nodata,
            ) as ds:
                ds.write(cube)

            vec_geojson = root / "zone.geojson"
            vec_geojson.write_text(
                json.dumps({
                    "type": "FeatureCollection",
                    "crs": {"type": "name", "properties": {"name": "EPSG:32720"}},
                    "features": [{
                        "type": "Feature",
                        "properties": {"id": 1},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[100.0, 100.0], [104.0, 100.0], [104.0, 96.0], [100.0, 96.0], [100.0, 100.0]]],
                        },
                    }],
                }),
                encoding="utf-8",
            )

            doc = {
                "nodes": [
                    {"iid": "src_ras", "id": ras_mod, "config": {"file_path": str(ms_tif)}},
                    {"iid": "src_vec", "id": vec_mod, "config": {"file_path": str(vec_geojson)}},
                    {
                        "iid": "d751bc54",
                        "id": GROUP_NODE_ID,
                        "config": {
                            "subgraph": {
                                "nodes": [
                                    {"iid": GROUP_INPUT_ID, "id": GROUP_INPUT_ID, "config": {}},
                                    {
                                        "iid": "049b0a44",
                                        "id": veg_mod,
                                        "config": {
                                            "index": "ndvi",
                                            "auto_bands": False,
                                            "red_band": 3,
                                            "nir_band": 5,
                                            "nodata_value": nodata,
                                        },
                                    },
                                    {
                                        "iid": "132c7738",
                                        "id": veg_mod,
                                        "config": {
                                            "index": "ndre",
                                            "auto_bands": False,
                                            "rededge_band": 4,
                                            "nir_band": 5,
                                            "nodata_value": nodata,
                                        },
                                    },
                                    {"iid": GROUP_OUTPUT_ID, "id": GROUP_OUTPUT_ID, "config": {}},
                                ],
                                "edges": [
                                    {
                                        "src": GROUP_INPUT_ID,
                                        "src_out": 0,
                                        "dst": "049b0a44",
                                        "dst_in": 0,
                                        "out_type": "raster",
                                        "in_type": "imagery",
                                    },
                                    {
                                        "src": GROUP_INPUT_ID,
                                        "src_out": 0,
                                        "dst": "132c7738",
                                        "dst_in": 0,
                                        "out_type": "raster",
                                        "in_type": "imagery",
                                    },
                                    {
                                        "src": "049b0a44",
                                        "src_out": 0,
                                        "dst": GROUP_OUTPUT_ID,
                                        "dst_in": 0,
                                        "out_type": "raster",
                                        "in_type": "raster",
                                    },
                                ],
                            },
                        },
                    },
                    {"iid": "zon_out", "id": zon_mod, "config": {"prefix": "vi_"}},
                ],
                "edges": [
                    {"src": "src_ras", "src_out": 0, "dst": "d751bc54", "dst_in": 0, "out_type": "raster", "in_type": "raster"},
                    {"src": "d751bc54", "src_out": 0, "dst": "zon_out", "dst_in": 0, "out_type": "raster", "in_type": "raster"},
                    {"src": "src_vec", "src_out": 0, "dst": "zon_out", "dst_in": 1, "out_type": "vector", "in_type": "vector"},
                ],
            }

            flat = flatten_project_doc(doc)
            self.assertEqual(
                set(flat["group_children"]["d751bc54"]),
                {"d751bc54::049b0a44", "d751bc54::132c7738"},
            )

            modules = {n["iid"]: n["id"] for n in flat["nodes"]}
            configs = {n["iid"]: dict(n.get("config") or {}) for n in flat["nodes"]}
            edges = [(e["src"], e["dst"], e["out_type"], e["in_type"]) for e in flat["edges"]]
            order = compile_pipeline(list(modules.keys()), edges)

            arts = root / "artifacts"
            arts.mkdir()
            ctx = build_ctx(str(arts), "EPSG:32720", 1.0)
            tasks = build_dag(order, edges, [], ctx, modules=modules, configs=configs)

            pending = list(tasks)
            done_ids: set[str] = set()
            while pending:
                progressed = False
                for task in list(pending):
                    if not (task.deps - done_ids):
                        task_ctx = task.args[0] if task.args and isinstance(task.args[0], dict) else {}
                        self.assertNotIn(":", str(task_ctx.get("tile_scope", "")))
                        task.fn(*task.args)
                        done_ids.add(task.task_id)
                        pending.remove(task)
                        progressed = True
                self.assertTrue(progressed, f"Unresolved task deps: {pending}")

            ndvi_out = arts / "d751bc54__049b0a44" / "vegetation_index.tif"
            ndre_out = arts / "d751bc54__132c7738" / "vegetation_index.tif"
            self.assertTrue(ndvi_out.is_file())
            self.assertTrue(ndre_out.is_file())
            self.assertTrue((arts / "zonal_stats.gpkg").is_file())

            for created in arts.rglob("*"):
                self.assertNotIn(":", created.name, f"Illegal colon in disk path: {created}")

            bundle_ndvi = _module_bundle_files(
                arts,
                veg_mod,
                None,
                "d751bc54::049b0a44",
                {"d751bc54::049b0a44", "d751bc54::132c7738"},
            )
            self.assertIn("d751bc54__049b0a44/vegetation_index.tif", bundle_ndvi)
            self.assertNotIn("d751bc54__132c7738/vegetation_index.tif", bundle_ndvi)

    def test_copy_from_root_far_coords_and_paste_inside_group_even_with_combo_focus(self) -> None:
        from PySide6.QtCore import QPointF
        from PySide6.QtWidgets import QApplication, QComboBox, QVBoxLayout, QWidget

        from lynceus.nodes._subgraph import is_boundary_node_id, is_group_node_id
        from lynceus.ui.nodes import canvas_groups
        from lynceus.ui.nodes.canvas import NodeCanvasView

        QApplication.instance() or QApplication([])
        host = QWidget()
        layout = QVBoxLayout(host)
        combo = QComboBox(host)
        combo.addItems(["NDVI", "NDWI"])
        canvas = NodeCanvasView(host)
        layout.addWidget(combo)
        layout.addWidget(canvas)
        host.resize(960, 720)
        host.show()
        QApplication.processEvents()

        try:
            n_src = canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(2800.0, 1200.0))
            n_veg = canvas.add_node("lynceus.nodes.raster.ops.vegetation_index", QPointF(3060.0, 1200.0))
            canvas._create_connection(n_src.outputs()[0], n_veg.inputs()[0])
            self.assertEqual(len(canvas._connections), 1)

            anchor = canvas.add_node("lynceus.nodes.raster.input_raster", QPointF(0.0, 0.0))
            anchor.setSelected(True)
            canvas.group_selected()
            group_item = next(
                it for it in canvas._node_items if is_group_node_id(it.node_id())
            )

            for item in list(canvas._node_items):
                item.setSelected(False)
            n_src.setSelected(True)
            n_veg.setSelected(True)

            # Focus on a non-editable QComboBox must not swallow Ctrl+C / Ctrl+V.
            combo.setFocus()
            QApplication.processEvents()
            self.assertIs(QApplication.focusWidget(), combo)
            self.assertFalse(combo.isEditable())

            canvas._shortcut_copy()
            payload = canvas._clipboard_subgraph()
            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertEqual(len(payload["nodes"]), 2)
            self.assertEqual(len(payload["edges"]), 1)

            canvas_groups.enter_group(canvas, group_item)
            QApplication.processEvents()
            self.assertEqual(len(canvas._group_stack), 1)

            before_iids = {it.iid for it in canvas._node_items}
            before_edges = len(canvas._connections)
            combo.setFocus()
            QApplication.processEvents()

            canvas._shortcut_paste()
            QApplication.processEvents()

            added_nodes = [
                it
                for it in canvas._node_items
                if it.iid not in before_iids and not is_boundary_node_id(it.node_id())
            ]
            self.assertEqual(len(added_nodes), 2)
            self.assertEqual(len(canvas._connections), before_edges + 1)

            view_rect = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
            for node in added_nodes:
                self.assertTrue(
                    node.sceneBoundingRect().intersects(view_rect),
                    f"Pasted node landed off-screen at {node.pos()} outside {view_rect}",
                )
                self.assertLess(node.pos().x(), 1000.0)

            pasted_at = canvas.paste(target_pos=QPointF(140.0, -60.0))
            self.assertIsNotNone(pasted_at)
            assert pasted_at is not None
            self.assertEqual(len(pasted_at), 2)
            avg_x = sum(item.pos().x() for item in pasted_at) / len(pasted_at)
            avg_y = sum(item.pos().y() for item in pasted_at) / len(pasted_at)
            self.assertAlmostEqual(avg_x + 90.0, 140.0, delta=25.0)
            self.assertAlmostEqual(avg_y + 45.0, -60.0, delta=25.0)

            canvas_groups.exit_to_level(canvas, 0)
            restored_grp = next(
                it for it in canvas._node_items if is_group_node_id(it.node_id())
            )
            inner_non_boundary = [
                n
                for n in restored_grp.subgraph()["nodes"]
                if not is_boundary_node_id(str(n.get("id", "")))
            ]
            self.assertEqual(len(inner_non_boundary), 5)
        finally:
            host.close()


if __name__ == "__main__":
    unittest.main()
