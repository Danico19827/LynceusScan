# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Canvas node item for Edit Vector (opens map editor preloaded with upstream polygons)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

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


class EditVectorNodeItem(NodeItem):
    """Canvas node with 'Edit on Map...' button + edited polygon summary."""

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

    def _canvas_view(self):
        if self.scene() and self.scene().views():
            return self.scene().views()[0]
        return None

    def _resolve_upstream_vector_path(self) -> str | None:
        if not self._input_ports:
            return None
        conns = self._input_ports[0].connections
        if not conns:
            return None
        src_node = conns[-1].source.node
        file_fn = getattr(src_node, "file_path", None)
        if callable(file_fn):
            try:
                fp = file_fn()
                if fp and Path(fp).exists():
                    return str(fp)
            except Exception:
                pass
        view = self._canvas_view()
        if view is not None and hasattr(view, "latest_output_file"):
            out_fp = view.latest_output_file(src_node.iid)
            if out_fp and Path(out_fp).exists():
                return str(out_fp)
        return None

    def _load_upstream_geojson(self) -> dict:
        from lynceus.processing.vector_import import load_vector_as_wgs84_geojson

        path = self._resolve_upstream_vector_path()
        if not path:
            return {"type": "FeatureCollection", "features": []}
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            fc, _crs = load_vector_as_wgs84_geojson(path)
            return fc
        finally:
            QApplication.restoreOverrideCursor()

    def open_editor(self) -> bool:
        cfg = self.pipeline_config()
        fc = normalize_feature_collection(cfg.get("features_geojson"))
        basemap = str(cfg.get("basemap") or "satellite")
        basemap_date = str(cfg.get("basemap_date") or "")
        target_crs = str(cfg.get("target_crs") or "match")

        view = self._canvas_view()
        parent = view.window() if view is not None else None
        upstream_path = self._resolve_upstream_vector_path()

        if not fc["features"]:
            if upstream_path:
                try:
                    fc = normalize_feature_collection(self._load_upstream_geojson())
                except Exception as exc:
                    QMessageBox.warning(parent, t("Edit Vector"), str(exc))
                    return False
            elif self._input_ports and self._input_ports[0].connections:
                QMessageBox.information(
                    parent,
                    t("Edit Vector"),
                    t(
                        "Run the upstream node first (or connect an Input Vector with a file) "
                        "so polygons can be loaded into the editor."
                    ),
                )
                return False

        reload_fn = self._load_upstream_geojson if upstream_path else None
        dlg = PolygonMapDialog(
            features_geojson=fc,
            basemap=basemap,
            basemap_date=basemap_date,
            target_crs=target_crs,
            title=t("Edit Vector on Satellite Map"),
            reload_fn=reload_fn,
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
            painter, self._button_rect(), t("Edit on Map..."), hovered
        )

        count, total_m2 = summarize_feature_collection(
            self.pipeline_config().get("features_geojson")
        )
        has_conn = bool(self._input_ports and self._input_ports[0].connections)
        if count > 0:
            text = f"{count} {t('polygon(s)')} \u00b7 {format_area(total_m2)}"
            painter.setPen(READY_COLOR)
        elif has_conn:
            text = t("Connected (ready to edit)")
            painter.setPen(LABEL_COLOR)
        else:
            text = t("Connect Vector to edit")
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
