# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tabular viewer for CSV statistics and GeoPackage attribute tables.

The payload prefers ``stats_csv`` and falls back to ``file``. CSV and
GeoPackage attributes both use the standard library (``sqlite3`` for
GPKG): the GUI process never loads the geopandas/pyproj stack, which
crashes natively next to rasterio's PROJ. Registered for ``table_csv``.
"""

import csv
from pathlib import Path

from PySide6.QtCore import Qt, QAbstractTableModel, QModelIndex, QSortFilterProxyModel
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QTableView, QWidget

from lynceus.plugins.locale import t
from lynceus.ui.viewers.base import BaseViewer
from lynceus.ui.viewers.registry import register

MAX_PREVIEW_ROWS = 5000


def max_preview_rows() -> int:
    """Table rows shown in previews (Preferences > Display)."""
    try:
        from PySide6.QtCore import QSettings

        from lynceus.ui.settings_keys import (
            DISPLAY_TABLE_ROWS_KEY,
            SETTINGS_APP,
            SETTINGS_ORG,
        )

        value = int(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                DISPLAY_TABLE_ROWS_KEY, MAX_PREVIEW_ROWS
            )
        )
        return value if value > 0 else MAX_PREVIEW_ROWS
    except Exception:
        return MAX_PREVIEW_ROWS


class _TableModel(QAbstractTableModel):
    def __init__(self, headers: list[str], rows: list[list[str]]):
        super().__init__()
        self._headers = headers
        self._rows = rows

    def rowCount(self, parent=QModelIndex()):
        return len(self._rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self._headers)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole or not index.isValid():
            return None
        r, c = index.row(), index.column()
        if r < 0 or r >= len(self._rows):
            return None
        row = self._rows[r]
        return row[c] if 0 <= c < len(row) else ""

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self._headers[section] if 0 <= section < len(self._headers) else ""
        return str(section + 1)


class TableCsvViewer(BaseViewer):
    """Read-only table with search filter, column sorting, and row/column summary."""

    def __init__(self, kind: str, parent=None):
        super().__init__(kind, parent)
        self._total_rows = 0
        self._total_cols = 0
        self._row_limit = MAX_PREVIEW_ROWS

        self._toolbar = QWidget(self)
        tb_layout = QHBoxLayout(self._toolbar)
        tb_layout.setContentsMargins(0, 0, 0, 2)
        tb_layout.setSpacing(6)
        self._filter_edit = QLineEdit(self._toolbar)
        self._filter_edit.setObjectName("viewerFilterEdit")
        self._filter_edit.setClearButtonEnabled(True)
        self._filter_edit.setPlaceholderText(t("Filter rows..."))
        self._filter_edit.textChanged.connect(self._on_filter_changed)
        tb_layout.addWidget(self._filter_edit, 1)
        self._toolbar.hide()

        self._proxy = QSortFilterProxyModel(self)
        self._proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._proxy.setFilterKeyColumn(-1)

        self._table = QTableView(self)
        self._table.setAlternatingRowColors(True)
        self._table.setSortingEnabled(True)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(True)

        self._info_bar = QWidget(self)
        info_layout = QHBoxLayout(self._info_bar)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(4)
        self._info = QLabel("", self._info_bar)
        self._info.setObjectName("viewerInfo")
        info_layout.addWidget(self._info, 1)
        self.install_help_button(info_layout)
        self._info_bar.hide()

        self._layout.addWidget(self._toolbar)
        self._layout.addWidget(self._table)
        self._layout.addWidget(self._info_bar)
        self._table.hide()

    def set_payload(self, payload) -> None:
        path = None
        if isinstance(payload, dict):
            candidate = payload.get("stats_csv") or payload.get("file")
            path = str(candidate) if candidate else ""
        if not path:
            self.show_placeholder(t("No table data available"))
            return

        suffix = Path(path).suffix.lower()
        limit = max_preview_rows()

        def load(cancelled):
            if cancelled.is_set():
                return None
            if suffix == ".gpkg":
                return self._read_gpkg(path, limit)
            return self._read_csv(path, limit, cancelled)

        def loaded(result) -> None:
            if result is None:
                return
            headers, rows = result
            if not rows:
                self.show_placeholder(t("Table has no data rows"))
                return
            self._total_rows = len(rows)
            self._total_cols = len(headers)
            self._row_limit = limit
            self._proxy.setSourceModel(_TableModel(headers, rows))
            self._table.setModel(self._proxy)
            self._filter_edit.clear()
            self._toolbar.show()
            self._table.show()
            self._info_bar.show()
            self._update_info()
            self._placeholder.hide()
            self.setWindowTitle(self._compose_title())

        def failed(exc: str) -> None:
            self.show_placeholder(
                t("Cannot read table: {exc}").format(exc=exc)
                + (f"\n{path}" if path else "")
            )

        self._toolbar.hide()
        self._table.hide()
        self._info_bar.hide()
        self.start_async_load(load, loaded, failed)

    def _on_filter_changed(self, text: str) -> None:
        self._proxy.setFilterFixedString(text)
        self._update_info()

    def _update_info(self) -> None:
        shown = self._proxy.rowCount()
        if shown == self._total_rows:
            text = t("{rows} rows · {cols} cols").format(
                rows=f"{self._total_rows:,}", cols=self._total_cols
            )
        else:
            text = t("{shown} / {rows} rows · {cols} cols").format(
                shown=f"{shown:,}",
                rows=f"{self._total_rows:,}",
                cols=self._total_cols,
            )
        if self._total_rows >= self._row_limit:
            text += "  " + t("(capped at {limit})").format(limit=f"{self._row_limit:,}")
        self._info.setText(text)

    @staticmethod
    def _read_csv(path: str, limit: int, cancelled) -> tuple[list[str], list[list[str]]]:
        with Path(path).open(newline="", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.reader(f)
            headers: list[str] = []
            rows: list[list[str]] = []
            for raw in reader:
                if cancelled.is_set():
                    return [], []
                if not headers:
                    if not raw:
                        continue
                    headers = raw
                    continue
                if not raw:
                    continue
                rows.append(raw)
                if len(rows) >= limit:
                    break
        if not headers:
            return [], []
        return headers, rows

    @staticmethod
    def _read_gpkg(path: str, limit: int) -> tuple[list[str], list[list[str]]]:
        from lynceus.processing.vector_table import read_vector_rows

        return read_vector_rows(path, limit=limit)


register("table_csv", TableCsvViewer)
register("table", TableCsvViewer)
