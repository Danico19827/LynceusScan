# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node painting: offscreen render smoke + style constants.

Painting overrides abort the process on any Python exception, so every
visual tweak to NodeItem earns a render pass here (normal, hovered port,
selected).
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from lynceus.ui.nodes.canvas import NodeCanvasView
from lynceus.ui.nodes import node_item as node_mod

LOAD_ID = "lynceus.nodes.lidar.source.load_las_laz"
DTM_ID = "lynceus.nodes.lidar.terrain.generate_dtm"


class NodeStyleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])

    def test_style_constants(self) -> None:
        from PySide6.QtGui import QColor

        from lynceus.nodes.ports import get_port_color

        self.assertEqual(node_mod.CORNER_RADIUS, 8)
        view = NodeCanvasView()
        try:
            item = view.add_node(DTM_ID, QPointF(0, 0))
            expected = QColor(get_port_color(
                item.outputs()[0].port_type_id)).name()
            self.assertEqual(item._spine_color().name(), expected)
        finally:
            view.deleteLater()

    def test_paint_smoke(self) -> None:
        view = NodeCanvasView()
        try:
            first = view.add_node(LOAD_ID, QPointF(0, 0))
            second = view.add_node(DTM_ID, QPointF(300, 0))
            view._create_connection(
                first.outputs()[0], second.inputs()[0])
            for item in (first, second):
                rect = item.boundingRect()
                image = QImage(int(rect.width()) + 40,
                               int(rect.height()) + 40,
                               QImage.Format.Format_ARGB32)
                painter = QPainter(image)
                try:
                    item.paint(painter, None, None)
                finally:
                    painter.end()
                self.assertFalse(image.isNull())
            # Hovered port + selection paths paint too.
            second._hovered_port = second.inputs()[0]
            rect = second.boundingRect()
            image = QImage(int(rect.width()) + 40,
                           int(rect.height()) + 40,
                           QImage.Format.Format_ARGB32)
            painter = QPainter(image)
            try:
                second.paint(painter, None, None)
            finally:
                painter.end()
                second._hovered_port = None
            self.assertFalse(image.isNull())
        finally:
            view.deleteLater()

    def test_canvas_render_smoke(self) -> None:
        """Full scene render: wires, vignette grid and notice styling."""
        from lynceus.ui.nodes.canvas import NOTICE_KIND_COLORS

        view = NodeCanvasView()
        try:
            first = view.add_node(LOAD_ID, QPointF(0, 0))
            second = view.add_node(DTM_ID, QPointF(300, 0))
            view._create_connection(
                first.outputs()[0], second.inputs()[0])
            view.resize(800, 600)
            view.show()
            image = QImage(800, 600, QImage.Format.Format_ARGB32)
            painter = QPainter(image)
            try:
                view.render(painter)
            finally:
                painter.end()
            self.assertFalse(image.isNull())
            view.post_notice("smoke", "warning")
            rows = view._notice_tray.findChildren(object, "noticeRow") \
                if hasattr(view, "_notice_tray") else []
            if rows:
                row = rows[0]
                self.assertEqual(row.property("noticeKind"), "warning")
                self.assertEqual(row.styleSheet(), "")
                dots = row.findChildren(object, "noticeDot")
                self.assertEqual(len(dots), 1)
            self.assertIn("warning", NOTICE_KIND_COLORS)
        finally:
            view.deleteLater()

    def test_background_stable_across_partial_repaints(self) -> None:
        """A partial repaint must shade exactly like the full frame.

        Regression: the vignette was centered on the exposed rect, so the
        rubber-band repaint left a dirty rectangle behind (light themes).
        """
        from PySide6.QtCore import QRectF

        view = NodeCanvasView()
        try:
            view.resize(700, 420)
            view.show()
            full = QImage(700, 420, QImage.Format.Format_ARGB32)
            painter = QPainter(full)
            try:
                view.drawBackground(
                    painter, QRectF(0, 0, 700, 420))
            finally:
                painter.end()
            part = QImage(700, 420, QImage.Format.Format_ARGB32)
            part.fill(0xFFFF00FF)
            painter = QPainter(part)
            try:
                view.drawBackground(painter, QRectF(100, 100, 200, 150))
            finally:
                painter.end()
            for x, y in ((100, 100), (150, 175), (299, 249), (200, 150)):
                self.assertEqual(full.pixel(x, y), part.pixel(x, y))
        finally:
            view.deleteLater()

    def test_wire_drag_port_label_visible_in_light_and_dark_themes(self) -> None:
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QStyleOptionGraphicsItem

        from lynceus.ui.nodes import node_item
        from lynceus.ui.theming import apply_theme

        def rgb_dist(a, b) -> float:
            return (
                (a.red() - b.red()) ** 2
                + (a.green() - b.green()) ** 2
                + (a.blue() - b.blue()) ** 2
            ) ** 0.5

        view = NodeCanvasView()
        try:
            item = view.add_node(
                "lynceus.nodes.lidar.terrain.generate_dtm", QPointF(0, 0)
            )
            port = item.outputs()[0]
            item.set_wire_drag_state(True, compatible={port}, snapped=port)
            rect = item.boundingRect()
            pad = 20
            img_w = int(rect.width()) + pad * 2
            img_h = int(rect.height()) + pad * 2
            off_x = -rect.left() + pad
            off_y = -rect.top() + pad

            font = node_item._port_label_font()
            font.setBold(True)
            fm = QFontMetrics(font)
            center = item.port_center(port)
            width = fm.horizontalAdvance(port.name)
            radius = node_item.PORT_DOT_SIZE / 2
            if port.kind == "input":
                label_x = center.x() + radius + node_item.PORT_LABEL_SPACING
            else:
                label_x = (
                    center.x() - radius - node_item.PORT_LABEL_SPACING - width
                )
            x0 = max(0, int(label_x + off_x) - 2)
            x1 = min(img_w, int(label_x + width + off_x) + 3)
            y0 = max(0, int(center.y() - fm.height() / 2 + off_y) - 2)
            y1 = min(img_h, int(center.y() + fm.height() / 2 + off_y) + 3)

            for theme_id in ("default", "light", "sepia"):
                with self.subTest(theme_id=theme_id):
                    apply_theme(theme_id)
                    image = QImage(img_w, img_h, QImage.Format.Format_ARGB32)
                    image.fill(node_item.FILL)
                    painter = QPainter(image)
                    try:
                        painter.translate(off_x, off_y)
                        option = QStyleOptionGraphicsItem()
                        option.rect = rect.toRect()
                        item.paint(painter, option, None)
                    finally:
                        painter.end()

                    expected_text = node_item._port_label_color(True)
                    visible_glyph_pixels = 0
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            px = image.pixelColor(x, y)
                            if (
                                rgb_dist(px, node_item.FILL) > 80.0
                                and rgb_dist(px, expected_text) < 70.0
                            ):
                                visible_glyph_pixels += 1
                    self.assertGreater(
                        visible_glyph_pixels,
                        10,
                        msg=f"No visible active port label pixels rendered for {theme_id}",
                    )
        finally:
            apply_theme("default")
            view.deleteLater()


if __name__ == "__main__":
    unittest.main()
