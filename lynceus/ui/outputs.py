# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Output dock containing the pipeline products.

The single "All Products" gallery includes CSV statistics and point clouds.
Double-click opens a floating preview; the context menu opens the containing
folder. The QGIS project button opens the ready-to-use project generated for
the latest session. Per-node embedded preview tabs were removed.
"""

from pathlib import Path

from PySide6.QtCore import QProcess, QSettings, QSize, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from lynceus.plugins.locale import t
from lynceus.processing.products import OutputProduct
from lynceus.ui.dialogs import show_warning
from lynceus.ui.icons import ICON_EXTERNAL, bind_themed_icon
from lynceus.ui.outputs_panel import OutputsPanel
from lynceus.ui.settings_keys import (
    QGIS_EXECUTABLE_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
)


def open_qgis_project_file(project: Path) -> bool:
    """Open a ``.qgz`` project via configured QGIS executable or OS association."""
    exe = str(
        QSettings(SETTINGS_ORG, SETTINGS_APP).value(QGIS_EXECUTABLE_KEY, "")
        or ""
    ).strip()
    if exe and Path(exe).is_file():
        res = QProcess.startDetached(exe, [str(project)])
        return bool(res[0] if isinstance(res, tuple) else res)
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(project))))


class OutputDock(QWidget):
    """Results dock containing the visualizable product gallery."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("outputDock")
        self._qgis_project = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        action_bar = QVBoxLayout()
        action_bar.setContentsMargins(4, 0, 4, 0)
        action_bar.setSpacing(4)

        self.products = OutputsPanel(self, external_bar=action_bar)

        self.qgis_project_button = QPushButton(t("Open QGIS Project"), self)
        self.qgis_project_button.setProperty("origText_en", "Open QGIS Project")
        self.qgis_project_button.setObjectName("qgisProjectButton")
        bind_themed_icon(self.qgis_project_button, ICON_EXTERNAL, "text", 13)
        self.qgis_project_button.setIconSize(QSize(13, 13))
        self.qgis_project_button.setFixedHeight(28)
        _qgis_tip = (
            "Open the QGIS project generated for the latest run. "
            "QGIS is required for .qgz files; the individual GeoTIFF, "
            "GeoPackage and CSV layers open in any GIS application."
        )
        self.qgis_project_button.setProperty("origTip_en", _qgis_tip)
        self.qgis_project_button.setToolTip(t(_qgis_tip))
        self.qgis_project_button.setEnabled(False)
        self.qgis_project_button.clicked.connect(self._open_qgis_project)
        action_bar.addWidget(self.qgis_project_button)

        layout.addLayout(action_bar)
        layout.addWidget(self.products)

    def set_products(self, products: list[OutputProduct]) -> None:
        """Replace gallery products after a pipeline run."""
        self.products.set_products(products)

    def set_qgis_project(self, path: str | Path | None) -> None:
        """Enable the QGIS button for an existing session project."""
        candidate = Path(path) if path else None
        if candidate is not None and candidate.is_file():
            self._qgis_project = str(candidate)
            self.qgis_project_button.setEnabled(True)
        else:
            self._qgis_project = ""
            self.qgis_project_button.setEnabled(False)

    def clear_qgis_project(self) -> None:
        """Disable the QGIS button (new run, deleted or empty session)."""
        self.set_qgis_project(None)

    def current_qgis_project(self) -> Path | None:
        return Path(self._qgis_project) if self._qgis_project else None

    def _open_qgis_project(self) -> None:
        if not self._qgis_project:
            return
        project = Path(self._qgis_project)
        if not project.is_file():
            self.set_qgis_project(None)
            return
        if open_qgis_project_file(project):
            return
        show_warning(
            self,
            t("QGIS Project"),
            t(
                "Could not open the QGIS project. It is saved at:\n{path}\n\n"
                "QGIS is not required to use the outputs: every layer is a "
                "standard GeoTIFF, GeoPackage or CSV file that any GIS "
                "application can open."
            ).format(path=project),
        )

    def clear_outputs(self) -> None:
        """Clear products and the project reference from the active session."""
        self.products.clear()
        self.clear_qgis_project()
