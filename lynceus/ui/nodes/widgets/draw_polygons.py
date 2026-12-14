# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Canvas node item for Draw Polygons (button to open the satellite map editor)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import QDialog

from lynceus.nodes.vector.draw_polygons import (
    format_area,
    normalize_feature_collection,
    summarize_feature_collection,
)
from lynceus.plugins.locale import t
from lynceus.ui.nodes.node_item import LABEL_COLOR, NodeItem
from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog

BUTTON_HEIGHT = 24
LABEL_LINE_HEIGHT = 16
READY_COLOR = QColor("#8ec59a")


class DrawPolygonsNodeItem(NodeItem):
    """Canvas node with 'Open Map Editor...' button + drawn polygon summary."""

    file_changed = Signal()

    def content_height(self) -> float:
        from lynceus.ui.fonts import scaled_px

        return scaled_px(BUTTON_HEIGHT) + 8 + scaled_px(LABEL_LINE_HEIGHT) + 4

    def _button_rect(self) -> QRectF:
        from lynceus.ui.fonts import scaled_px

        rect = self._content_rect()
        return QRectF(rect.x(), rect.y(), rect.width(), scaled_px(BUTTON_HEIGHT))

    def _label_rect(self) -> QRectF:
        from lynceus.ui.fonts import scaled_px

        rect = self._content_rect()
        return QRectF(
            rect.x(),
            rect.y() + scaled_px(BUTTON_HEIGHT) + 8,
            rect.width(),
            scaled_px(LABEL_LINE_HEIGHT),
        )

    def _hit_region(self, pos):
        if self._button_rect().contains(pos):
            return "button"
        return super()._hit_region(pos)

    def on_content_click(self, region) -> None:
        if region == "button":
            self.open_editor()

    def is_empty_source(self) -> bool:
        count, _area = summarize_feature_collection(
            self.pipeline_config().get("features_geojson")
        )
        return count == 0

    def open_editor(self) -> bool:
        cfg = self.pipeline_config()
        fc = normalize_feature_collection(cfg.get("features_geojson"))
        basemap = str(cfg.get("basemap") or "satellite")
        basemap_date = str(cfg.get("basemap_date") or "")
        target_crs = str(cfg.get("target_crs") or "auto")

        parent = None
        if self.scene() and self.scene().views():
            parent = self.scene().views()[0].window()

        dlg = PolygonMapDialog(
            features_geojson=fc,
            basemap=basemap,
            basemap_date=basemap_date,
            target_crs=target_crs,
            parent=parent,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False

        new_cfg = dict(cfg)
        new_cfg["features_geojson"] = dlg.result_geojson()
        new_cfg["basemap"] = dlg.selected_basemap()
        new_cfg["basemap_date"] = dlg.selected_basemap_date()
        new_cfg["target_crs"] = dlg.selected_crs()
        self.set_pipeline_config(new_cfg)
        self.update()
        self.file_changed.emit()
        return True

    def paint_content(self, painter: QPainter, rect: QRectF) -> None:
        hovered = self._hover_region == "button"
        self.paint_button(
            painter, self._button_rect(), t("Open Map Editor..."), hovered
        )

        count, total_m2 = summarize_feature_collection(
            self.pipeline_config().get("features_geojson")
        )
        if count > 0:
            text = f"{count} {t('polygon(s)')} · {format_area(total_m2)}"
            painter.setPen(READY_COLOR)
        else:
            text = t("No polygons drawn")
            painter.setPen(LABEL_COLOR)

        label_rect = self._label_rect()
        from lynceus.ui.fonts import scaled_point_size

        font = QFont()
        font.setPointSize(scaled_point_size(9))
        elided = QFontMetrics(font).elidedText(
            text, Qt.TextElideMode.ElideRight, int(label_rect.width())
        )
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
