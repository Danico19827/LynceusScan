# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Searchable floating popups for inserting or replacing nodes on the canvas."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lynceus.nodes._subgraph import GROUP_NODE_ID, is_boundary_node_id
from lynceus.nodes._variants import resolved_ports
from lynceus.nodes.ports import can_connect, port_metadata
from lynceus.plugins.locale import t
from lynceus.plugins.registry import manager


def _format_category(cat_raw: str, sub_raw: str) -> str:
    cat_parts = [p.strip() for p in (cat_raw or "").split("/") if p.strip()]
    if sub_raw:
        cat_parts.append(sub_raw.strip())
    return " / ".join(t(p) for p in cat_parts)


def _match_score(
    needle: str,
    name_loc: str,
    name_en: str,
    cat_display: str,
    cat_raw: str,
    sub_raw: str,
    node_id: str,
) -> int | None:
    if not needle:
        return 0
    if name_loc.lower().startswith(needle) or name_en.lower().startswith(needle):
        return 0
    if needle in f"{name_loc} {name_en}".lower():
        return 1
    if needle in f"{cat_display} {cat_raw} {sub_raw}".lower():
        return 2
    if needle in node_id.lower():
        return 3
    return None


def search_node_entries(query: str) -> list[tuple[str, str, str]]:
    """Return matching ``(node_id, display_name, category_path)`` entries."""
    needle = (query or "").strip().lower()
    ranked: list[tuple[int, str, str, str, str]] = []
    for info in manager.list_nodes():
        if is_boundary_node_id(info.node_id):
            continue
        name_en = info.name or info.node_id
        name_loc = t(name_en)
        cat_raw = info.category or ""
        sub_raw = getattr(info, "subcategory", "") or ""
        cat_display = _format_category(cat_raw, sub_raw)
        score = _match_score(
            needle, name_loc, name_en, cat_display, cat_raw, sub_raw, info.node_id
        )
        if score is None:
            continue
        ranked.append((score, name_loc.lower(), info.node_id, name_loc, cat_display))

    ranked.sort(key=lambda row: (row[0], row[1]))
    return [(nid, name_loc, cat_disp) for _, _, nid, name_loc, cat_disp in ranked]


def _collect_compatible_entries(
    query: str,
    matcher,
    *,
    skip_node_id: str = "",
    skip_strategy_key: str = "",
) -> list[tuple[str, str, str, str]]:
    """Collect and rank compatible ``(node_id, strategy_key, name_loc, cat)``."""
    needle = (query or "").strip().lower()
    ranked: list[tuple[int, str, str, str, str, str]] = []

    for info in manager.list_nodes():
        if is_boundary_node_id(info.node_id) or info.node_id == GROUP_NODE_ID:
            continue
        cat_raw = info.category or ""
        sub_raw = getattr(info, "subcategory", "") or ""
        cat_display = _format_category(cat_raw, sub_raw)
        base_en = info.name or info.node_id

        if manager.has_variants(info.node_id):
            for var in manager.list_variants(info.node_id):
                vkey = var["key"]
                if skip_node_id == info.node_id and skip_strategy_key == vkey:
                    continue
                cand_in, cand_out = resolved_ports(info.node_id, {"strategy": vkey})
                if not matcher(cand_in, cand_out):
                    continue
                vlabel = var.get("label") or vkey
                name_en = f"{base_en} — {vlabel}"
                name_loc = f"{t(base_en)} — {t(vlabel)}"
                score = _match_score(
                    needle, name_loc, name_en, cat_display, cat_raw, sub_raw, info.node_id
                )
                if score is not None:
                    ranked.append(
                        (score, name_loc.lower(), info.node_id, vkey, name_loc, cat_display)
                    )
            continue

        if info.node_id == skip_node_id:
            continue
        cand_in, cand_out = manager.load_ports(info.node_id)
        if not matcher(cand_in, cand_out):
            continue
        name_loc = t(base_en)
        score = _match_score(
            needle, name_loc, base_en, cat_display, cat_raw, sub_raw, info.node_id
        )
        if score is not None:
            ranked.append(
                (score, name_loc.lower(), info.node_id, "", name_loc, cat_display)
            )

    ranked.sort(key=lambda row: (row[0], row[1]))
    return [
        (nid, skey, name_loc, cat_disp)
        for _, _, nid, skey, name_loc, cat_disp in ranked
    ]


def compatible_replacement_entries(
    source_item, query: str = ""
) -> list[tuple[str, str, str, str]]:
    """Return ``(node_id, strategy_key, display_name, category_path)`` for
    nodes (including strategy variants) whose outputs satisfy ``source_item``."""
    out_ports = list(source_item.outputs())
    if not out_ports:
        return []
    required_targets = [
        conn.target.port_type_id
        for port in out_ports
        for conn in port.connections
    ]
    source_out_types = [port.port_type_id for port in out_ports]

    def _matches(_cand_in: tuple, cand_outputs: tuple) -> bool:
        cand_types = [port_metadata(p).port_type for p in cand_outputs]
        if not cand_types:
            return False
        if required_targets:
            return all(
                any(can_connect(ct, dst_t) for ct in cand_types)
                for dst_t in required_targets
            )
        return any(
            can_connect(ct, st) or ct == st
            for ct in cand_types
            for st in source_out_types
        )

    return _collect_compatible_entries(
        query,
        _matches,
        skip_node_id=source_item.node_id(),
        skip_strategy_key=getattr(source_item, "strategy", lambda: "")(),
    )


def compatible_wire_insert_entries(
    src_port, dst_port, query: str = ""
) -> list[tuple[str, str, str, str]]:
    """Return ``(node_id, strategy_key, display_name, category_path)`` for
    nodes that can splice between ``src_port`` and ``dst_port``."""
    src_type = src_port.port_type_id
    dst_type = dst_port.port_type_id

    def _fits_wire(cand_inputs: tuple, cand_outputs: tuple) -> bool:
        in_types = [port_metadata(p).port_type for p in cand_inputs]
        out_types = [port_metadata(p).port_type for p in cand_outputs]
        return (
            any(can_connect(src_type, it) for it in in_types)
            and any(can_connect(ot, dst_type) for ot in out_types)
        )

    return _collect_compatible_entries(query, _fits_wire)


class _BaseSearchPopup(QFrame):
    """Shared frameless searchable list popup with keyboard navigation."""

    def __init__(self, placeholder_en: str, parent: QWidget | None = None):
        super().__init__(
            parent,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint,
        )
        self._placeholder_en = placeholder_en
        self.setObjectName("quickInsertPopup")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setFixedWidth(340)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.search_edit = QLineEdit(self)
        self.search_edit.setObjectName("quickInsertSearch")
        self.search_edit.setPlaceholderText(t(self._placeholder_en))
        self.search_edit.textChanged.connect(self.filter_entries)
        self.search_edit.installEventFilter(self)
        layout.addWidget(self.search_edit)

        self.results_list = QListWidget(self)
        self.results_list.setObjectName("quickInsertList")
        self.results_list.setMaximumHeight(260)
        self.results_list.itemActivated.connect(self._accept_item)
        self.results_list.itemClicked.connect(self._accept_item)
        layout.addWidget(self.results_list)

    def filter_entries(self, query: str) -> None:
        raise NotImplementedError

    def _emit_payload(self, payload) -> None:
        raise NotImplementedError

    def _show_at_clamped(self, global_pos: QPoint) -> None:
        self.search_edit.setPlaceholderText(t(self._placeholder_en))
        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)
        self.filter_entries("")
        self.adjustSize()
        pos = QPoint(global_pos)
        screen = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = min(max(avail.left(), pos.x()), avail.right() - self.width())
            y = min(max(avail.top(), pos.y()), avail.bottom() - self.height())
            pos = QPoint(x, y)
        self.move(pos)
        self.show()
        self.search_edit.setFocus()

    def _accept_item(self, item: QListWidgetItem | None) -> None:
        if item is None or not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return
        payload = item.data(Qt.ItemDataRole.UserRole)
        self.close()
        if payload:
            self._emit_payload(payload)

    def accept_current(self) -> bool:
        """Emit the currently highlighted entry and close; returns True on hit."""
        item = self.results_list.currentItem()
        if item is None and self.results_list.count() > 0:
            item = self.results_list.item(0)
        if item is None or not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return False
        self._accept_item(item)
        return True

    def eventFilter(self, obj, event) -> bool:
        if obj is self.search_edit and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Escape:
                self.close()
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.accept_current()
                return True
            if key == Qt.Key.Key_Down:
                count = self.results_list.count()
                if count > 0:
                    row = (self.results_list.currentRow() + 1) % count
                    self.results_list.setCurrentRow(row)
                return True
            if key == Qt.Key.Key_Up:
                count = self.results_list.count()
                if count > 0:
                    row = (self.results_list.currentRow() - 1) % count
                    self.results_list.setCurrentRow(row)
                return True
        return super().eventFilter(obj, event)


class QuickInsertPopup(_BaseSearchPopup):
    """Keyboard-driven node search popup triggered by Tab / Shift+A."""

    node_chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__("Search node to insert...", parent)
        self.filter_entries("")

    def filter_entries(self, query: str) -> None:
        self.results_list.clear()
        for node_id, name_loc, cat_display in search_node_entries(query):
            label = f"{name_loc}  ·  {cat_display}" if cat_display else name_loc
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, node_id)
            item.setToolTip(node_id)
            self.results_list.addItem(item)
        if self.results_list.count() > 0:
            self.results_list.setCurrentRow(0)

    def open_at(self, global_pos: QPoint) -> None:
        self._show_at_clamped(global_pos)

    def _emit_payload(self, payload) -> None:
        if isinstance(payload, str) and payload:
            self.node_chosen.emit(payload)


class _CandidateNodePopup(_BaseSearchPopup):
    """Shared popup rendering ``(node_id, strategy_key, name, cat)`` lists."""

    def _populate_candidates(
        self, entries: list[tuple[str, str, str, str]], empty_key: str
    ) -> None:
        self.results_list.clear()
        if not entries:
            empty = QListWidgetItem(t(empty_key))
            empty.setFlags(
                empty.flags()
                & ~Qt.ItemFlag.ItemIsEnabled
                & ~Qt.ItemFlag.ItemIsSelectable
            )
            self.results_list.addItem(empty)
            return
        for node_id, strategy_key, name_loc, cat_display in entries:
            label = f"{name_loc}  ·  {cat_display}" if cat_display else name_loc
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, (node_id, strategy_key))
            item.setToolTip(
                f"{node_id} [{strategy_key}]" if strategy_key else node_id
            )
            self.results_list.addItem(item)
        self.results_list.setCurrentRow(0)


class ReplaceNodePopup(_CandidateNodePopup):
    """Searchable popup listing output-compatible replacement nodes."""

    replacement_chosen = Signal(str, str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__("Search replacement node...", parent)
        self._source_item = None

    def open_for_node(self, source_item, global_pos: QPoint) -> None:
        self._source_item = source_item
        self._show_at_clamped(global_pos)

    def filter_entries(self, query: str) -> None:
        if self._source_item is None:
            self.results_list.clear()
            return
        entries = compatible_replacement_entries(self._source_item, query)
        self._populate_candidates(entries, "No compatible replacement nodes")

    def _emit_payload(self, payload) -> None:
        if isinstance(payload, tuple) and len(payload) == 2:
            node_id, strategy_key = payload
            if node_id:
                self.replacement_chosen.emit(node_id, strategy_key)


class InsertOnWirePopup(_CandidateNodePopup):
    """Searchable popup listing nodes compatible to splice onto a wire."""

    node_chosen = Signal(str, str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__("Search node to insert on wire...", parent)
        self._src_port = None
        self._dst_port = None

    def open_for_wire(self, src_port, dst_port, global_pos: QPoint) -> None:
        self._src_port = src_port
        self._dst_port = dst_port
        self._show_at_clamped(global_pos)

    def filter_entries(self, query: str) -> None:
        if self._src_port is None or self._dst_port is None:
            self.results_list.clear()
            return
        entries = compatible_wire_insert_entries(
            self._src_port, self._dst_port, query
        )
        self._populate_candidates(entries, "No compatible nodes for this wire")

    def _emit_payload(self, payload) -> None:
        if isinstance(payload, tuple) and len(payload) == 2:
            node_id, strategy_key = payload
            if node_id:
                self.node_chosen.emit(node_id, strategy_key)
