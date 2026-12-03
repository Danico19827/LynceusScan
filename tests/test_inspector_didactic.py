# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""UI tests for didactic Inspector features and Node Library tooltips."""

from __future__ import annotations

import math
import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QToolButton,
    QTreeWidget,
    QWidget,
)

from lynceus.plugins.locale import locale_manager, t
from lynceus.plugins.registry import manager
from lynceus.plugins.theme import theme_manager
from lynceus.ui.inspector import InspectorPanel
from lynceus.ui.node_library import extract_summary_text, populate_library
from lynceus.ui.nodes.node_item import NodeItem
from lynceus.ui.theming import apply_theme, build_stylesheet, qss_template
from lynceus.ui.translate import ORIG_ITEM_ROLE, translate_widget

DTM_ID = "lynceus.nodes.lidar.terrain.generate_dtm"
CHM_ID = "lynceus.nodes.lidar.terrain.generate_chm"
NOISE_ID = "lynceus.nodes.lidar.clean.class_noise"
GROUND_ID = "lynceus.nodes.lidar.terrain.classify_ground"
LOAD_ID = "lynceus.nodes.lidar.source.load_las_laz"


def _make_item(node_id: str, config: dict | None = None) -> NodeItem:
    manager.discover()
    info = manager.node_info(node_id)
    in_ports, out_ports = manager.load_ports(node_id)
    item = NodeItem(
        node_id,
        info.name if info else node_id,
        info.category if info else "Geospatial/LiDAR",
        in_ports,
        out_ports,
    )
    if config:
        item.set_pipeline_config(config)
    return item


def _find_tree_item(tree: QTreeWidget, target_node_id: str):
    def walk(item):
        if (
            item.childCount() == 0
            and item.data(0, Qt.ItemDataRole.UserRole) == target_node_id
        ):
            return item
        for i in range(item.childCount()):
            found = walk(item.child(i))
            if found is not None:
                return found
        return None

    for i in range(tree.topLevelItemCount()):
        found = walk(tree.topLevelItem(i))
        if found is not None:
            return found
    return None


class InspectorDidacticTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._prev_lang = locale_manager.language
        locale_manager.set_language("en")
        self.panel = InspectorPanel()
        self.panel.resize(400, 720)
        self.panel.show()

    def tearDown(self) -> None:
        locale_manager.set_language(self._prev_lang or "en")
        self.panel.hide()
        self.panel.deleteLater()

    def test_summary_human_labels_option_hints_and_advanced_toggle(self) -> None:
        item = _make_item(DTM_ID)
        self.panel.set_node(item)
        QApplication.processEvents()

        summary = self.panel.findChild(QLabel, "inspectorSummary")
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertTrue(summary.text())
        self.assertNotIn("<b>", summary.text())

        labels_text = {
            lbl.text() for lbl in self.panel.findChildren(QLabel)
        }
        self.assertIn("Grid cell size (m)", labels_text)
        self.assertIn("Height per cell", labels_text)
        self.assertNotIn("interpolation method", labels_text)

        adv_toggle = self.panel.findChild(
            QToolButton, "inspectorAdvancedToggle"
        )
        adv_content = self.panel.findChild(
            QWidget, "inspectorAdvancedContent"
        )
        self.assertIsNotNone(adv_toggle)
        self.assertIsNotNone(adv_content)
        assert adv_toggle is not None and adv_content is not None
        self.assertFalse(adv_toggle.isChecked())
        self.assertTrue(adv_content.isHidden())

        adv_toggle.setChecked(True)
        QApplication.processEvents()
        self.assertFalse(adv_content.isHidden())
        adv_impacts = adv_content.findChildren(QLabel, "inspectorImpact")
        self.assertTrue(any(lbl.text() for lbl in adv_impacts))

        combos = [
            cb
            for cb in self.panel.findChildren(QComboBox)
            if cb.findData("idw") >= 0
        ]
        self.assertEqual(len(combos), 1)
        interp_cb = combos[0]
        hint = self.panel.findChild(QLabel, "inspectorOptionHint")
        self.assertIsNotNone(hint)
        assert hint is not None
        first_hint = hint.text()
        self.assertTrue(first_hint)

        interp_cb.setCurrentIndex(interp_cb.findData("idw"))
        QApplication.processEvents()
        self.assertNotEqual(hint.text(), first_hint)
        self.assertFalse(hint.isHidden())

    def test_advanced_section_auto_expands_when_modified(self) -> None:
        item = _make_item(DTM_ID, {"nodata_value": -1234.0})
        self.panel.set_node(item)
        QApplication.processEvents()

        adv_toggle = self.panel.findChild(
            QToolButton, "inspectorAdvancedToggle"
        )
        adv_content = self.panel.findChild(
            QWidget, "inspectorAdvancedContent"
        )
        assert adv_toggle is not None and adv_content is not None
        self.assertTrue(adv_toggle.isChecked())
        self.assertFalse(adv_content.isHidden())

    def test_visible_when_and_empty_group_headers_toggle_live(self) -> None:
        item = _make_item(NOISE_ID)
        self.panel.set_node(item)
        QApplication.processEvents()

        def find_label(text: str) -> QLabel:
            for lbl in self.panel.findChildren(QLabel):
                if lbl.text() == text:
                    return lbl
            raise AssertionError(f"Label not found: {text!r}")

        sor_lbl = find_label("Neighbors to inspect (k)")
        ror_lbl = find_label("Search radius (m)")
        ror_header = find_label("ROR SETTINGS")
        protect_lbl = find_label("Protect existing ground (class 2)")

        self.assertFalse(sor_lbl.isHidden())
        self.assertTrue(ror_lbl.isHidden())
        self.assertTrue(ror_header.isHidden())
        self.assertFalse(protect_lbl.isHidden())

        method_cb = next(
            cb
            for cb in self.panel.findChildren(QComboBox)
            if cb.findData("ror") >= 0
        )
        method_cb.setCurrentIndex(method_cb.findData("ror"))
        QApplication.processEvents()

        self.assertTrue(sor_lbl.isHidden())
        self.assertFalse(ror_lbl.isHidden())
        self.assertFalse(ror_header.isHidden())

        action_cb = next(
            cb
            for cb in self.panel.findChildren(QComboBox)
            if cb.findData("remove") >= 0
        )
        action_cb.setCurrentIndex(action_cb.findData("remove"))
        QApplication.processEvents()
        self.assertTrue(protect_lbl.isHidden())

    def test_strategy_option_hint_renders_for_classify_ground(self) -> None:
        item = _make_item(GROUND_ID, {"strategy": "csf"})
        self.panel.set_node(item)
        QApplication.processEvents()

        hint = self.panel.findChild(QLabel, "inspectorOptionHint")
        self.assertIsNotNone(hint)
        assert hint is not None
        self.assertFalse(hint.isHidden())
        self.assertIn("Cloth Simulation Filter", hint.text())

    def test_panel_resize_reflows_form_width_and_wrapped_labels(self) -> None:
        item = _make_item(LOAD_ID)
        self.panel.resize(320, 700)
        QApplication.processEvents()
        self.panel.set_node(item)
        QApplication.processEvents()

        narrow_max_w = self.panel._form_host.maximumWidth()
        summary = self.panel.findChild(QLabel, "inspectorSummary")
        crs_cb = next(
            cb
            for cb in self.panel.findChildren(QComboBox)
            if cb.findData("auto_utm") >= 0
        )
        assert summary is not None
        narrow_cb_w = crs_cb.width()
        narrow_summary_h = summary.minimumHeight()

        self.panel.resize(680, 700)
        QApplication.processEvents()
        wide_max_w = self.panel._form_host.maximumWidth()
        wide_cb_w = crs_cb.width()
        wide_summary_h = summary.minimumHeight()

        self.assertGreater(wide_max_w, 500)
        self.assertGreater(wide_max_w - narrow_max_w, 200)
        self.assertGreater(wide_cb_w - narrow_cb_w, 150)
        self.assertLessEqual(wide_summary_h, narrow_summary_h)

        self.panel.resize(300, 700)
        QApplication.processEvents()
        shrunk_max_w = self.panel._form_host.maximumWidth()
        shrunk_summary_h = summary.minimumHeight()
        self.assertEqual(shrunk_max_w, self.panel._scroll.viewport().width())
        self.assertLess(shrunk_max_w, wide_max_w - 200)
        self.assertGreaterEqual(shrunk_summary_h, wide_summary_h)

    def test_node_guide_never_clips_bottom_line_across_widths_and_font_scales(
        self,
    ) -> None:
        clip_id = "lynceus.nodes.lidar.clean.clip_polygon"
        try:
            locale_manager.set_language("es")
            for scale in (1.0, 1.25):
                self._app.setStyleSheet(
                    build_stylesheet(
                        qss_template(),
                        theme_manager.palette("dark"),
                        font_scale=scale,
                    )
                )
                self.panel.resize(580, 420)
                self.panel.set_node(_make_item(clip_id))
                QApplication.processEvents()

                guide_btn = self.panel.findChild(
                    QToolButton, "inspectorGuideToggle"
                )
                desc = self.panel.findChild(QLabel, "inspectorDescription")
                assert guide_btn is not None and desc is not None
                guide_btn.setChecked(True)
                QApplication.processEvents()

                for width in (580, 480, 380, 620):
                    self.panel.resize(width, 420)
                    QApplication.processEvents()
                    sb = self.panel._scroll.verticalScrollBar()
                    sb.setValue(sb.maximum())
                    QApplication.processEvents()

                    doc = QTextDocument()
                    doc.setDefaultFont(desc.font())
                    doc.setHtml(desc.text())
                    doc.setTextWidth(desc.contentsRect().width())
                    expected_h = math.ceil(doc.size().height())

                    self.assertGreaterEqual(
                        desc.contentsRect().height(),
                        expected_h,
                        f"clipped internal text at scale={scale} w={width}",
                    )
                    vp = self.panel._scroll.viewport()
                    desc_bot_vp = desc.mapTo(vp, desc.rect().bottomLeft()).y()
                    self.assertLessEqual(
                        desc_bot_vp,
                        vp.rect().bottom(),
                        f"bottom unreachable when scrolled to max at scale={scale} w={width}",
                    )
        finally:
            apply_theme("default")


class TranslationAndTooltipTests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._prev_lang = locale_manager.language
        locale_manager.set_language("en")
        self.panel = InspectorPanel()
        self.panel.resize(400, 720)
        self.panel.show()
        self.tree = QTreeWidget()

    def tearDown(self) -> None:
        locale_manager.set_language(self._prev_lang or "en")
        self.panel.hide()
        self.panel.deleteLater()
        self.tree.deleteLater()

    def test_language_switch_updates_inspector_and_reverts_cleanly(self) -> None:
        item = _make_item(DTM_ID)
        self.panel.set_node(item)
        translate_widget(self.panel)
        QApplication.processEvents()

        adv_btn = self.panel.findChild(QToolButton, "inspectorAdvancedToggle")
        assert adv_btn is not None
        self.assertEqual(adv_btn.text(), "Advanced options")

        if not (Path(__file__).resolve().parent.parent / "extensions" / "locales" / "es" / "es.json").is_file():
            self.skipTest("Spanish locale pack not installed in core-only checkout")

        locale_manager.set_language("es")
        self.panel.refresh()
        translate_widget(self.panel)
        QApplication.processEvents()

        adv_btn_es = self.panel.findChild(
            QToolButton, "inspectorAdvancedToggle"
        )
        summary_es = self.panel.findChild(QLabel, "inspectorSummary")
        hint_es = self.panel.findChild(QLabel, "inspectorOptionHint")
        interp_cb_es = next(
            cb
            for cb in self.panel.findChildren(QComboBox)
            if cb.findData("idw") >= 0
        )
        assert adv_btn_es is not None and summary_es is not None and hint_es is not None

        self.assertEqual(adv_btn_es.text(), t("Advanced options"))
        self.assertNotEqual(adv_btn_es.text(), "Advanced options")
        self.assertNotIn("Creates a terrain elevation raster", summary_es.text())
        self.assertNotIn("Takes the lowest ground return", hint_es.text())
        self.assertEqual(
            interp_cb_es.itemData(0, ORIG_ITEM_ROLE),
            "Lowest point in cell (standard DTM)",
        )
        self.assertNotEqual(
            interp_cb_es.itemText(0),
            "Lowest point in cell (standard DTM)",
        )

        locale_manager.set_language("en")
        self.panel.refresh()
        translate_widget(self.panel)
        QApplication.processEvents()

        adv_btn_back = self.panel.findChild(
            QToolButton, "inspectorAdvancedToggle"
        )
        assert adv_btn_back is not None
        self.assertEqual(adv_btn_back.text(), "Advanced options")

    def test_node_library_tooltips_are_human_readable_and_localized(self) -> None:
        self.assertEqual(
            extract_summary_text(
                "<b>Node</b> -- Subtitle<br><br>First plain sentence.<br><br><b>Tips:</b> More."
            ),
            "First plain sentence.",
        )

        populate_library(self.tree)
        chm_item = _find_tree_item(self.tree, CHM_ID)
        self.assertIsNotNone(chm_item)
        assert chm_item is not None
        tip_en = chm_item.toolTip(0)
        self.assertNotIn("PortType.", tip_en)
        self.assertNotIn("lynceus.nodes.", tip_en)
        self.assertIn("Inputs:", tip_en)
        self.assertIn("Outputs:", tip_en)
        self.assertIn("DTM", tip_en)
        self.assertIn("DSM", tip_en)

        locale_manager.set_language("es")
        populate_library(self.tree)
        chm_item_es = _find_tree_item(self.tree, CHM_ID)
        assert chm_item_es is not None
        tip_es = chm_item_es.toolTip(0)
        self.assertIn(f"{t('Inputs')}:", tip_es)
        self.assertIn(f"{t('Outputs')}:", tip_es)
        self.assertNotIn("PortType.", tip_es)


class _MockNodeItem:
    def __init__(self, node_id: str, node_name: str, config: dict | None = None):
        self.iid = "mock-1"
        self._node_id = node_id
        self._node_name = node_name
        self._label = ""
        self._config = dict(config or {})

    def node_id(self) -> str:
        return self._node_id

    def label(self) -> str:
        return self._label

    def set_label(self, text: str) -> None:
        self._label = text

    def node_name(self) -> str:
        return self._node_name

    def node_name_en(self) -> str:
        return self._node_name

    def display_name(self) -> str:
        return self._label or self._node_name

    def pipeline_config(self) -> dict:
        return dict(self._config)

    def set_pipeline_config(self, cfg: dict) -> None:
        self._config = dict(cfg)


class NonLidarDidacticInspectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def _make_panel(self, node_id: str, node_name: str, config: dict | None = None):
        from lynceus.ui.inspector import InspectorPanel

        panel = InspectorPanel()
        item = _MockNodeItem(node_id, node_name, config)
        panel.set_node(item)
        return panel, item

    def _select_combo_data(self, combo, value: str) -> None:
        idx = combo.findData(value)
        self.assertGreaterEqual(idx, 0, f"Option data {value!r} not found")
        combo.setCurrentIndex(idx)

    def test_fetch_satellite_visibility_and_group_headers(self) -> None:
        panel, _ = self._make_panel(
            "lynceus.nodes.imagery.fetch_satellite",
            "Fetch Satellite Imagery",
            {},
        )
        try:
            self.assertTrue(panel._param_rows["custom_stac_url"][1].isHidden())
            self.assertTrue(panel._param_rows["max_scenes"][1].isHidden())
            self.assertFalse(panel._param_rows["sharpen_20m"][1].isHidden())
            self.assertFalse(panel._param_rows["date_start"][1].isHidden())

            self._select_combo_data(panel._param_rows["provider"][1], "custom_stac")
            self.assertFalse(panel._param_rows["custom_stac_url"][1].isHidden())

            self._select_combo_data(panel._param_rows["compositing"][1], "median_composite")
            self.assertFalse(panel._param_rows["max_scenes"][1].isHidden())

            self._select_combo_data(panel._param_rows["collection"][1], "cop-dem-glo-30")
            for k in (
                "date_start",
                "date_end",
                "max_cloud_cover",
                "compositing",
                "max_scenes",
                "band_preset",
                "sharpen_20m",
            ):
                self.assertTrue(panel._param_rows[k][1].isHidden(), k)

            headers = {
                h.property("origText_en"): h
                for h, _ in panel._group_headers
            }
            for grp in ("Query", "Compositing", "Bands"):
                self.assertTrue(headers[grp].isHidden(), grp)
        finally:
            panel.deleteLater()

    def test_vegetation_index_visibility_rules(self) -> None:
        panel, _ = self._make_panel(
            "lynceus.nodes.raster.ops.vegetation_index",
            "Spectral Index",
            {},
        )
        band_keys = (
            "red_band",
            "nir_band",
            "rededge_band",
            "green_band",
            "blue_band",
            "swir1_band",
            "swir2_band",
        )
        try:
            self.assertTrue(panel._param_rows["soil_brightness_L"][1].isHidden())
            for k in band_keys:
                self.assertTrue(panel._param_rows[k][1].isHidden(), k)

            panel._param_rows["auto_bands"][1].setChecked(False)
            for k in band_keys:
                self.assertFalse(panel._param_rows[k][1].isHidden(), k)

            self._select_combo_data(panel._param_rows["index"][1], "savi")
            self.assertFalse(panel._param_rows["soil_brightness_L"][1].isHidden())

            self._select_combo_data(panel._param_rows["index"][1], "ndre")
            self.assertTrue(panel._param_rows["soil_brightness_L"][1].isHidden())
        finally:
            panel.deleteLater()

    def test_terrain_derivatives_strategy_option_hints(self) -> None:
        panel, _ = self._make_panel(
            "lynceus.nodes.raster.ops.terrain_derivatives",
            "Terrain Derivatives",
            {"strategy": "slope"},
        )
        try:
            row = panel._param_rows["strategy"]
            combo = row[1]
            hint_lbl = next(
                w for w in row if w.objectName() == "inspectorOptionHint"
            )
            strategies = (
                "slope",
                "aspect",
                "hillshade",
                "multidirectional_hillshade",
                "curvature",
                "tri",
                "tpi",
                "roughness",
            )
            seen: dict[str, str] = {}
            for strat in strategies:
                self._select_combo_data(combo, strat)
                self.assertFalse(hint_lbl.isHidden(), strat)
                text = hint_lbl.text().strip()
                self.assertTrue(text, strat)
                seen[strat] = text
            self.assertEqual(len(set(seen.values())), len(strategies))
        finally:
            panel.deleteLater()

    def test_export_vector_dxf_visibility_and_group_header(self) -> None:
        panel, _ = self._make_panel(
            "lynceus.nodes.vector.export_vector",
            "Export Vector",
            {},
        )
        try:
            headers = {
                h.property("origText_en"): h
                for h, _ in panel._group_headers
            }
            self.assertTrue(panel._param_rows["dxf_layer_field"][1].isHidden())
            self.assertTrue(panel._param_rows["dxf_elevation_field"][1].isHidden())
            self.assertTrue(headers["CAD (DXF)"].isHidden())

            self._select_combo_data(panel._param_rows["format"][1], "dxf")
            self.assertFalse(panel._param_rows["dxf_layer_field"][1].isHidden())
            self.assertFalse(panel._param_rows["dxf_elevation_field"][1].isHidden())
            self.assertFalse(headers["CAD (DXF)"].isHidden())
        finally:
            panel.deleteLater()


class InspectorClippingAndStrategyI18nTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def _assert_no_vertical_or_horizontal_clipping(self, panel) -> None:
        import math
        from PySide6.QtCore import QRect, Qt
        from PySide6.QtGui import QFontMetrics, QTextDocument
        from PySide6.QtWidgets import QLabel

        vp_w = panel._scroll.viewport().width()
        checked = 0
        for lbl in panel._form_host.findChildren(QLabel):
            if not lbl.isVisible() or not lbl.text().strip():
                continue
            checked += 1
            self.assertLessEqual(
                lbl.width(),
                vp_w + 1,
                f"Label overflow {lbl.objectName()}: w={lbl.width()} > vp={vp_w}",
            )
            cr = lbl.contentsRect()
            if cr.width() <= 0:
                continue
            doc = QTextDocument()
            doc.setDocumentMargin(0)
            doc.setDefaultFont(lbl.font())
            if lbl.textFormat() == Qt.TextFormat.RichText:
                doc.setHtml(lbl.text())
            else:
                doc.setPlainText(lbl.text())
            doc.setTextWidth(cr.width())
            doc_h = math.ceil(doc.size().height())
            req_h = doc_h
            if lbl.textFormat() != Qt.TextFormat.RichText:
                fm_h = QFontMetrics(lbl.font()).boundingRect(
                    QRect(0, 0, cr.width(), 100_000),
                    Qt.TextFlag.TextWordWrap,
                    lbl.text(),
                ).height()
                req_h = max(doc_h, fm_h)
            self.assertGreaterEqual(
                cr.height(),
                req_h,
                f"Vertical clip on {lbl.objectName()} ({lbl.text()[:40]!r}): "
                f"cr_h={cr.height()} < req_h={req_h} (w={lbl.width()})",
            )
        self.assertGreater(checked, 0, "Expected at least one visible label in inspector")

    def test_classify_ground_labels_never_clip_across_widths_and_resizes(self) -> None:
        from PySide6.QtWidgets import QToolButton

        from lynceus.plugins.locale import locale_manager
        from lynceus.ui.inspector import InspectorPanel
        from lynceus.ui.theming import apply_theme

        orig_lang = locale_manager.language
        apply_theme("dark")
        locale_manager.set_language("es")
        panel = InspectorPanel()
        try:
            panel.resize(620, 480)
            panel.show()
            self._app.processEvents()
            item = _MockNodeItem(
                "lynceus.nodes.lidar.terrain.classify_ground",
                "Classify Ground",
                {"strategy": "csf"},
            )
            panel.set_node(item)
            self._app.processEvents()
            for w in (560, 450, 320, 480):
                panel.resize(w, 480)
                self._app.processEvents()
                self._assert_no_vertical_or_horizontal_clipping(panel)
            adv = panel.findChild(QToolButton, "inspectorAdvancedToggle")
            self.assertIsNotNone(adv)
            adv.setChecked(True)
            self._app.processEvents()
            for w in (480, 340):
                panel.resize(w, 480)
                self._app.processEvents()
                self._assert_no_vertical_or_horizontal_clipping(panel)
        finally:
            panel.deleteLater()
            locale_manager.set_language(orig_lang)

    def test_generate_chm_advanced_wrapped_field_labels_never_clip(self) -> None:
        from PySide6.QtWidgets import QToolButton

        from lynceus.plugins.locale import locale_manager
        from lynceus.ui.inspector import InspectorPanel
        from lynceus.ui.theming import apply_theme

        orig_lang = locale_manager.language
        apply_theme("dark")
        locale_manager.set_language("es")
        panel = InspectorPanel()
        try:
            panel.resize(450, 480)
            panel.show()
            self._app.processEvents()
            panel.set_node(
                _MockNodeItem("lynceus.nodes.lidar.terrain.generate_chm", "Generate CHM", {})
            )
            self._app.processEvents()
            adv = panel.findChild(QToolButton, "inspectorAdvancedToggle")
            self.assertIsNotNone(adv)
            adv.setChecked(True)
            self._app.processEvents()
            for w in (560, 450, 340):
                panel.resize(w, 480)
                self._app.processEvents()
                self._assert_no_vertical_or_horizontal_clipping(panel)
        finally:
            panel.deleteLater()
            locale_manager.set_language(orig_lang)

    def test_spanish_strategy_labels_and_hints_translated_cleanly(self) -> None:
        from PySide6.QtWidgets import QLabel

        from lynceus.plugins.locale import locale_manager
        from lynceus.ui.inspector import InspectorPanel

        if not (Path(__file__).resolve().parent.parent / "extensions" / "locales" / "es" / "es.json").is_file():
            self.skipTest("Spanish locale pack not installed in core-only checkout")

        orig_lang = locale_manager.language
        locale_manager.set_language("es")
        panel = InspectorPanel()
        try:
            panel.resize(480, 600)
            panel.set_node(
                _MockNodeItem(
                    "lynceus.nodes.lidar.terrain.classify_ground",
                    "Classify Ground",
                    {"strategy": "csf"},
                )
            )
            self._app.processEvents()
            headers = {h.text() for h, _ in panel._group_headers}
            self.assertNotIn("METHOD", headers)
            strat_label = panel._param_rows["strategy"][0].text()
            self.assertNotEqual(strat_label, "Ground filtering algorithm")
            hint = next(
                w.text()
                for w in panel._param_rows["strategy"]
                if isinstance(w, QLabel) and w.objectName() == "inspectorOptionHint"
            )
            self.assertNotIn("Cloth Simulation Filter:", hint)
            impact = next(
                w.text()
                for w in panel._param_rows["strategy"]
                if isinstance(w, QLabel) and w.objectName() == "inspectorImpact"
            )
            self.assertNotIn("Each algorithm reveals its own tuning parameters", impact)

            panel.set_node(
                _MockNodeItem(
                    "lynceus.nodes.raster.ops.terrain_derivatives",
                    "Terrain Derivatives",
                    {"strategy": "slope"},
                )
            )
            self._app.processEvents()
            td_label = panel._param_rows["strategy"][0].text()
            self.assertNotEqual(td_label, "Terrain derivative")
            td_hint = next(
                w.text()
                for w in panel._param_rows["strategy"]
                if isinstance(w, QLabel) and w.objectName() == "inspectorOptionHint"
            )
            self.assertNotIn("Steepness in degrees", td_hint)
        finally:
            panel.deleteLater()
            locale_manager.set_language(orig_lang)


if __name__ == "__main__":
    unittest.main()
