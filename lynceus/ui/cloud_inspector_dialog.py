# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Standalone QA/QC inspector dialog for LAS/LAZ point clouds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lynceus.plugins.locale import t
from lynceus.ui.viewers.point_cloud_loader import _CLASS_COLOR_LUT, class_display_name as class_name


def inspect_cloud_file(path: str | Path, *, scan_classes: bool = True) -> dict[str, Any]:
    """Read header metadata and (optionally) class counts from a LAS/LAZ file."""
    import laspy

    target = Path(path)
    with laspy.open(str(target)) as reader:
        hdr = reader.header
        mins = np.asarray(hdr.mins, dtype=np.float64)
        maxs = np.asarray(hdr.maxs, dtype=np.float64)
        count = int(hdr.point_count)
        dx = float(maxs[0] - mins[0])
        dy = float(maxs[1] - mins[1])
        dz = float(maxs[2] - mins[2])
        area = dx * dy if dx > 0 and dy > 0 else 0.0
        density = (count / area) if area > 0 else 0.0
        pdrf = int(hdr.point_format.id)
        version = f"{hdr.version.major}.{hdr.version.minor}"
        try:
            crs = hdr.parse_crs()
            crs_text = crs.to_string() if crs is not None else ""
        except Exception:
            crs_text = ""
        extra_dims = [d.name for d in hdr.point_format.extra_dimensions]
        has_rgb = all(d in hdr.point_format.dimension_names for d in ("red", "green", "blue"))

        warnings: list[str] = []
        if not crs_text:
            warnings.append(t("Missing CRS (no WKT projection metadata found)."))
        if pdrf < 6:
            warnings.append(
                t("Legacy PDRF {p} (LAS {v}): classes are limited to 0–31.").format(
                    p=pdrf, v=version
                )
            )
        if area <= 0:
            warnings.append(t("Zero XY extent in header bounds."))

        class_counts: dict[int, int] = {}
        if scan_classes and count > 0:
            counts_arr = np.zeros(256, dtype=np.int64)
            for chunk in reader.chunk_iterator(1_000_000):
                cls = np.asarray(chunk.classification, dtype=np.uint8)
                counts_arr += np.bincount(cls, minlength=256)
            for code in np.flatnonzero(counts_arr):
                class_counts[int(code)] = int(counts_arr[code])

    return {
        "path": str(target),
        "name": target.name,
        "size_bytes": target.stat().st_size,
        "point_count": count,
        "version": version,
        "pdrf": pdrf,
        "crs": crs_text,
        "mins": mins.tolist(),
        "maxs": maxs.tolist(),
        "extent_xyz": [dx, dy, dz],
        "area_m2": area,
        "density_pts_m2": density,
        "has_rgb": has_rgb,
        "extra_dims": extra_dims,
        "class_counts": class_counts,
        "warnings": warnings,
    }


def _swatch_icon(code: int, size: int = 12) -> QIcon:
    rgb = _CLASS_COLOR_LUT[max(0, min(255, code))]
    pm = QPixmap(size, size)
    pm.fill(QColor.fromRgbF(float(rgb[0]), float(rgb[1]), float(rgb[2])))
    return QIcon(pm)


def _format_size(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


class CloudInspectorDialog(QDialog):
    """Standalone QA/QC summary dialog for a LAS/LAZ file."""

    def __init__(self, path: str | Path, parent: QWidget | None = None):
        super().__init__(parent)
        self._path = str(path)
        self.setWindowTitle(f"{t('Inspect Point Cloud')} — {Path(path).name}")
        self.resize(620, 520)

        root = QVBoxLayout(self)
        info = inspect_cloud_file(path, scan_classes=True)

        summary_box = QGroupBox(t("Header & Geometry"), self)
        form = QFormLayout(summary_box)
        form.addRow(t("File"), QLabel(info["name"], self))
        form.addRow(t("Size"), QLabel(_format_size(info["size_bytes"]), self))
        form.addRow(t("Points"), QLabel(f"{info['point_count']:,}", self))
        form.addRow(
            t("Format"),
            QLabel(f"LAS {info['version']} · PDRF {info['pdrf']}", self),
        )
        form.addRow(t("CRS"), QLabel(info["crs"] or t("Unknown / missing"), self))
        dx, dy, dz = info["extent_xyz"]
        form.addRow(
            t("Extent (X × Y × Z)"),
            QLabel(f"{dx:.2f} × {dy:.2f} × {dz:.2f} m", self),
        )
        form.addRow(
            t("Density (est.)"),
            QLabel(
                f"{info['density_pts_m2']:.2f} pts/m²"
                if info["area_m2"] > 0
                else "—",
                self,
            ),
        )
        z0, z1 = info["mins"][2], info["maxs"][2]
        form.addRow(t("Z range"), QLabel(f"{z0:.2f} – {z1:.2f} m", self))
        form.addRow(t("RGB"), QLabel(t("Yes") if info["has_rgb"] else t("No"), self))
        if info["extra_dims"]:
            form.addRow(
                t("Extra dimensions"),
                QLabel(", ".join(info["extra_dims"]), self),
            )
        root.addWidget(summary_box)

        if info["warnings"]:
            warn_box = QGroupBox(t("QA Warnings"), self)
            wl = QVBoxLayout(warn_box)
            for msg in info["warnings"]:
                lbl = QLabel(f"• {msg}", warn_box)
                lbl.setWordWrap(True)
                lbl.setStyleSheet("color: #fbbf24;")
                wl.addWidget(lbl)
            root.addWidget(warn_box)

        cls_box = QGroupBox(t("Classification Distribution"), self)
        cl = QVBoxLayout(cls_box)
        table = QTableWidget(0, 4, cls_box)
        table.setHorizontalHeaderLabels(
            [t("Code"), t("Name"), t("Points"), "%"]
        )
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        total = max(1, int(info["point_count"]))
        for code, cnt in sorted(info["class_counts"].items()):
            row = table.rowCount()
            table.insertRow(row)
            code_item = QTableWidgetItem(str(code))
            code_item.setIcon(_swatch_icon(code))
            name_item = QTableWidgetItem(t(class_name(code)))
            cnt_item = QTableWidgetItem(f"{cnt:,}")
            cnt_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            pct_item = QTableWidgetItem(f"{100.0 * cnt / total:.2f}%")
            pct_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            table.setItem(row, 0, code_item)
            table.setItem(row, 1, name_item)
            table.setItem(row, 2, cnt_item)
            table.setItem(row, 3, pct_item)
        cl.addWidget(table)
        root.addWidget(cls_box, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        open_3d_btn = QPushButton(t("Open in 3D Classifier..."), self)
        open_3d_btn.clicked.connect(self._open_in_3d)
        close_btn = QPushButton(t("Close"), self)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(open_3d_btn)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    def _open_in_3d(self) -> None:
        self.done(2)


def run_cloud_inspector_dialog(parent: QWidget | None = None) -> str | None:
    """Prompt for a LAS/LAZ file, inspect it, and return path if user opens 3D."""
    path, _ = QFileDialog.getOpenFileName(
        parent,
        t("Inspect Point Cloud"),
        "",
        "LAS/LAZ (*.las *.laz);;All files (*)",
    )
    if not path:
        return None
    dlg = CloudInspectorDialog(path, parent=parent)
    result = dlg.exec()
    return path if result == 2 else None
