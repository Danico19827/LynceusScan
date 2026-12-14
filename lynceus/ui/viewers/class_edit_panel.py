# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Floating non-destructive Classify & Crop panel for PointCloud3DViewer."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lynceus.plugins.locale import t


def _parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text or "").replace(";", ",").split(","):
        s = part.strip()
        if not s:
            continue
        try:
            code = int(s)
        except ValueError:
            continue
        if 0 <= code <= 255 and code not in out:
            out.append(code)
    return out


class _BoxRuleDialog(QDialog):
    """Prompt for world-space 3D box bounds (X/Y/Z min and max)."""

    def __init__(self, extent: tuple[float, float, float, float, float, float], parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("Add 3D Box"))
        form = QFormLayout(self)
        x0, y0, z0, x1, y1, z1 = extent
        self._spins: list[QDoubleSpinBox] = []
        for label, val in (
            ("X min", x0),
            ("X max", x1),
            ("Y min", y0),
            ("Y max", y1),
            ("Z min", z0),
            ("Z max", z1),
        ):
            sb = QDoubleSpinBox(self)
            sb.setRange(-1e9, 1e9)
            sb.setDecimals(2)
            sb.setValue(float(val))
            form.addRow(label, sb)
            self._spins.append(sb)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def bounds(self) -> list[float]:
        # [x0, y0, z0, x1, y1, z1]
        x0, x1, y0, y1, z0, z1 = (s.value() for s in self._spins)
        return [x0, y0, z0, x1, y1, z1]


class ClassEditPanel(QWidget):
    """Compact floating panel with independent Classify and Crop tabs."""

    draw_tool_changed = Signal(str)
    lasso_toggled = Signal(bool)
    rules_changed = Signal()
    crop_regions_changed = Signal()
    preview_requested = Signal()
    reset_preview_requested = Signal()
    save_requested = Signal()
    load_requested = Signal()
    export_requested = Signal()
    crop_requested = Signal()
    add_box_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("classEditPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(308)
        self.setStyleSheet(
            "#classEditPanel {"
            "  background-color: rgba(24, 26, 30, 232);"
            "  border: 1px solid rgba(255, 255, 255, 42);"
            "  border-radius: 8px;"
            "}"
        )

        self._rules: list[dict[str, Any]] = []
        self._crop_regions: list[dict[str, Any]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        title = QLabel(t("Interactive Edit"), self)
        title.setStyleSheet("font-weight: 600;")
        root.addWidget(title)

        # Shared drawing tool grid (2 neat rows so labels never clip/elide)
        tool_grid = QGridLayout()
        tool_grid.setContentsMargins(0, 0, 0, 0)
        tool_grid.setSpacing(4)
        self._tool_buttons: dict[str, QToolButton] = {}
        tools = (
            ("orbit", t("Orbit"), t("Orbit / pan camera"), 0, 0, 1, 2),
            ("lasso", t("Lasso"), t("Freehand lasso selection"), 0, 2, 1, 2),
            ("rect", t("Rect"), t("Drag a rectangle selection"), 0, 4, 1, 2),
            ("circle", t("Circle"), t("Drag a circle selection from center"), 1, 0, 1, 3),
        )
        for key, label, tip, r, c, rs, cs in tools:
            tb = QToolButton(self)
            tb.setText(label)
            tb.setToolTip(tip)
            tb.setCheckable(True)
            tb.setChecked(key == "orbit")
            tb.setMinimumHeight(26)
            tb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            tb.clicked.connect(lambda _c=False, k=key: self._set_draw_tool(k))
            self._tool_buttons[key] = tb
            tool_grid.addWidget(tb, r, c, rs, cs)
        self._orbit_btn = self._tool_buttons["orbit"]
        self._lasso_btn = self._tool_buttons["lasso"]
        self._box_btn = QPushButton(t("+ Box"), self)
        self._box_btn.setToolTip(t("Add a 3D world-space box by coordinates"))
        self._box_btn.setMinimumHeight(26)
        self._box_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._box_btn.clicked.connect(self.add_box_requested.emit)
        tool_grid.addWidget(self._box_btn, 1, 3, 1, 3)
        for col in range(6):
            tool_grid.setColumnStretch(col, 1)
        root.addLayout(tool_grid)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_classify_tab(), t("Classify"))
        self._tabs.addTab(self._build_crop_tab(), t("Crop"))
        root.addWidget(self._tabs)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(4)
        preview_btn = QPushButton(t("Preview"), self)
        preview_btn.setToolTip(t("Apply pending Classify and Crop edits to the 3D preview"))
        preview_btn.clicked.connect(self.preview_requested.emit)
        reset_btn = QPushButton(t("Reset"), self)
        reset_btn.setToolTip(t("Restore original untouched cloud preview"))
        reset_btn.clicked.connect(self.reset_preview_requested.emit)
        preview_row.addWidget(preview_btn, 2)
        preview_row.addWidget(reset_btn, 1)
        root.addLayout(preview_row)

        self._hint = QLabel(t("Draw shapes, then click Preview to apply."), self)
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: rgba(255,255,255,165); font-size: 11px;")
        root.addWidget(self._hint)

    def _build_classify_tab(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        self._target_spin = QSpinBox(page)
        self._target_spin.setRange(0, 255)
        self._target_spin.setValue(6)
        self._target_spin.setToolTip(t("ASPRS class code to assign (e.g. 6 = Building, 14 = Wire)"))
        self._protect_edit = QLineEdit("2", page)
        self._protect_edit.setPlaceholderText("e.g. 2, 6")
        self._protect_edit.setToolTip(t("Classes that will NOT be overwritten"))
        self._source_edit = QLineEdit("", page)
        self._source_edit.setPlaceholderText(t("Any (optional)"))
        self._source_edit.setToolTip(t("Only reclassify points currently in these classes"))
        form.addRow(t("Target class"), self._target_spin)
        form.addRow(t("Protect"), self._protect_edit)
        form.addRow(t("Only from"), self._source_edit)
        lay.addLayout(form)

        self._list = QListWidget(page)
        self._list.setFixedHeight(125)
        self._list.itemChanged.connect(self._on_item_toggled)
        lay.addWidget(self._list)

        list_row = QHBoxLayout()
        list_row.setSpacing(4)
        undo_btn = QPushButton(t("Undo"), page)
        undo_btn.clicked.connect(self.undo_rule)
        del_btn = QPushButton(t("Remove"), page)
        del_btn.clicked.connect(self.remove_selected)
        clear_btn = QPushButton(t("Clear"), page)
        clear_btn.clicked.connect(self.clear_rules)
        list_row.addWidget(undo_btn)
        list_row.addWidget(del_btn)
        list_row.addWidget(clear_btn)
        lay.addLayout(list_row)

        io_row = QHBoxLayout()
        io_row.setSpacing(4)
        load_btn = QPushButton(t("Load JSON"), page)
        load_btn.clicked.connect(self.load_requested.emit)
        save_btn = QPushButton(t("Save JSON"), page)
        save_btn.clicked.connect(self.save_requested.emit)
        io_row.addWidget(load_btn)
        io_row.addWidget(save_btn)
        lay.addLayout(io_row)

        export_btn = QPushButton(t("Export LAS/LAZ..."), page)
        export_btn.clicked.connect(self.export_requested.emit)
        lay.addWidget(export_btn)
        return page

    def _build_crop_tab(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        self._crop_mode_combo = QComboBox(page)
        self._crop_mode_combo.addItem(t("Keep inside"), "keep")
        self._crop_mode_combo.addItem(t("Remove inside"), "remove")
        self._crop_mode_combo.currentIndexChanged.connect(
            lambda *_: self.crop_regions_changed.emit()
        )
        form.addRow(t("Crop mode"), self._crop_mode_combo)
        self._crop_op_combo = QComboBox(page)
        self._crop_op_combo.addItem(t("Add region"), "add")
        self._crop_op_combo.addItem(t("Subtract (cutout)"), "subtract")
        form.addRow(t("Next shape"), self._crop_op_combo)
        lay.addLayout(form)

        note = QLabel(
            t("Crop regions are independent from classification rules."),
            page,
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: rgba(255,255,255,155); font-size: 11px;")
        lay.addWidget(note)

        self._crop_list = QListWidget(page)
        self._crop_list.setFixedHeight(140)
        self._crop_list.itemChanged.connect(self._on_crop_item_toggled)
        lay.addWidget(self._crop_list)

        list_row = QHBoxLayout()
        list_row.setSpacing(4)
        undo_btn = QPushButton(t("Undo"), page)
        undo_btn.clicked.connect(self.undo_crop_region)
        del_btn = QPushButton(t("Remove"), page)
        del_btn.clicked.connect(self.remove_selected_crop)
        clear_btn = QPushButton(t("Clear"), page)
        clear_btn.clicked.connect(self.clear_crop_regions)
        list_row.addWidget(undo_btn)
        list_row.addWidget(del_btn)
        list_row.addWidget(clear_btn)
        lay.addLayout(list_row)

        crop_btn = QPushButton(t("Export Cropped LAS/LAZ..."), page)
        crop_btn.setToolTip(
            t("Export a new LAS/LAZ cropped using only the regions above")
        )
        crop_btn.clicked.connect(self.crop_requested.emit)
        lay.addWidget(crop_btn)
        return page

    def active_mode(self) -> str:
        return "crop" if self._tabs.currentIndex() == 1 else "classify"

    def crop_mode(self) -> str:
        return str(self._crop_mode_combo.currentData() or "keep")

    def _set_draw_tool(self, tool: str) -> None:
        for key, btn in self._tool_buttons.items():
            btn.setChecked(key == tool)
        self.draw_tool_changed.emit(tool)
        self.lasso_toggled.emit(tool != "orbit")

    def _set_lasso(self, enabled: bool) -> None:
        self._set_draw_tool("lasso" if enabled else "orbit")

    def set_status(self, text: str) -> None:
        self._hint.setText(text)

    # -- Classification rules API ----------------------------------------
    def rules(self) -> list[dict[str, Any]]:
        return list(self._rules)

    def set_rules(self, rules: list[dict[str, Any]]) -> None:
        self._rules = [dict(r) for r in rules]
        self._rebuild_list()
        self.rules_changed.emit()

    def build_rule_defaults(self) -> dict[str, Any]:
        return {
            "target_class": int(self._target_spin.value()),
            "protect_classes": _parse_int_list(self._protect_edit.text()),
            "source_classes": _parse_int_list(self._source_edit.text()) or None,
            "enabled": True,
        }

    def add_rule(self, rule: dict[str, Any]) -> None:
        entry = dict(self.build_rule_defaults())
        entry.update(rule)
        self._rules.append(entry)
        self._rebuild_list()
        self.rules_changed.emit()

    def undo_rule(self) -> None:
        if not self._rules:
            return
        self._rules.pop()
        self._rebuild_list()
        self.rules_changed.emit()

    def remove_selected(self) -> None:
        row = self._list.currentRow()
        if row < 0 or row >= len(self._rules):
            return
        self._rules.pop(row)
        self._rebuild_list()
        self.rules_changed.emit()

    def clear_rules(self) -> None:
        if not self._rules:
            return
        self._rules.clear()
        self._rebuild_list()
        self.rules_changed.emit()

    def _rebuild_list(self) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for idx, r in enumerate(self._rules, start=1):
            rtype = str(r.get("type") or "rule")
            target = r.get("target_class", "?")
            prot = r.get("protect_classes") or []
            label = f"#{idx} {rtype} → cls {target}"
            if prot:
                label += f" (prot: {','.join(str(c) for c in prot)})"
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if r.get("enabled", True) else Qt.CheckState.Unchecked
            )
            item.setData(Qt.ItemDataRole.UserRole, idx - 1)
            self._list.addItem(item)
        self._list.blockSignals(False)

    def _on_item_toggled(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is None or not 0 <= int(idx) < len(self._rules):
            return
        self._rules[int(idx)]["enabled"] = item.checkState() == Qt.CheckState.Checked
        self.rules_changed.emit()

    # -- Independent crop regions API ------------------------------------
    def crop_regions(self) -> list[dict[str, Any]]:
        return list(self._crop_regions)

    def add_crop_region(self, region: dict[str, Any]) -> None:
        entry = {
            "enabled": True,
            "op": str(self._crop_op_combo.currentData() or "add"),
        }
        entry.update(region)
        self._crop_regions.append(entry)
        self._rebuild_crop_list()
        self.crop_regions_changed.emit()

    def undo_crop_region(self) -> None:
        if not self._crop_regions:
            return
        self._crop_regions.pop()
        self._rebuild_crop_list()
        self.crop_regions_changed.emit()

    def remove_selected_crop(self) -> None:
        row = self._crop_list.currentRow()
        if row < 0 or row >= len(self._crop_regions):
            return
        self._crop_regions.pop(row)
        self._rebuild_crop_list()
        self.crop_regions_changed.emit()

    def clear_crop_regions(self) -> None:
        if not self._crop_regions:
            return
        self._crop_regions.clear()
        self._rebuild_crop_list()
        self.crop_regions_changed.emit()

    def _rebuild_crop_list(self) -> None:
        self._crop_list.blockSignals(True)
        self._crop_list.clear()
        for idx, r in enumerate(self._crop_regions, start=1):
            rtype = str(r.get("type") or "region")
            op_tag = " (−)" if str(r.get("op") or "add") == "subtract" else " (+)"
            item = QListWidgetItem(f"#{idx} {rtype}{op_tag}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if r.get("enabled", True) else Qt.CheckState.Unchecked
            )
            item.setData(Qt.ItemDataRole.UserRole, idx - 1)
            self._crop_list.addItem(item)
        self._crop_list.blockSignals(False)

    def _on_crop_item_toggled(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is None or not 0 <= int(idx) < len(self._crop_regions):
            return
        self._crop_regions[int(idx)]["enabled"] = item.checkState() == Qt.CheckState.Checked
        self.crop_regions_changed.emit()
