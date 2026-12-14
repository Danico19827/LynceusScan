# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Application preferences window (Qt UI).

Sections on the left, settings pages on the right: General (language,
start window) and Performance (CPU/memory budgets, acceleration policy).
Values persist in QSettings and apply on Ok; Cancel discards; Restore
defaults resets the widgets (saved only on Ok). Performance settings take
effect on the next run (the worker pool is created per run) and never
enter node fingerprints.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings, QSize, QThread, Qt, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lynceus.ai.secrets import get_proxy_password, set_proxy_password
from lynceus.network import (
    ProxyConfig,
    apply_network_config,
    test_proxy_connection,
)
from lynceus.plugins.locale import locale_manager, t
from lynceus.ui.dialogs import localize_buttons
from lynceus.ui.fonts import available_families
from lynceus.ui.translate import set_combo_items
from lynceus.ui.theming import available_themes
from lynceus.processing.acceleration import available_acceleration_devices
from lynceus.processing.executor import workers_for_percent
from lynceus.processing.tiler import (
    MEMORY_BUDGET_FLOOR_BYTES,
    memory_budget_for_percent,
    system_memory_bytes,
)
from lynceus.ui.settings_keys import (
    ACCEL_BACKEND_KEY,
    ACCEL_DEVICE_KEY,
    ACCEL_MODE_KEY,
    CPU_PERCENT_DEFAULT,
    CPU_PERCENT_KEY,
    DISPLAY_BUDGET_DEFAULT,
    DISPLAY_BUDGET_KEY,
    DISPLAY_RASTER_CELLS_DEFAULT,
    DISPLAY_RASTER_CELLS_KEY,
    DISPLAY_TABLE_ROWS_DEFAULT,
    DISPLAY_TABLE_ROWS_KEY,
    FONT_FAMILY_DEFAULT,
    FONT_FAMILY_KEY,
    FONT_SIZE_DEFAULT,
    FONT_SIZE_KEY,
    KEEP_INTERMEDIATES_DEFAULT,
    KEEP_INTERMEDIATES_KEY,
    MEMORY_PERCENT_DEFAULT,
    MEMORY_PERCENT_KEY,
    OPERATOR_NAME_KEY,
    OPERATOR_ORG_KEY,
    OUTPUT_ROOT_KEY,
    PREFLIGHT_QUIET_KEY,
    PROXY_CA_BUNDLE_KEY,
    PROXY_HTTP_KEY,
    PROXY_HTTPS_KEY,
    PROXY_MODE_DEFAULT,
    PROXY_MODE_KEY,
    PROXY_NO_PROXY_DEFAULT,
    PROXY_NO_PROXY_KEY,
    PROXY_USER_KEY,
    PROXY_USE_SYSTEM_CA_DEFAULT,
    PROXY_USE_SYSTEM_CA_KEY,
    QGIS_EXECUTABLE_KEY,
    RECENT_LIMIT_DEFAULT,
    RECENT_LIMIT_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
    SHOW_START_KEY,
    SNAP_KEY,
    THEME_DEFAULT,
    THEME_KEY,
)

ACCEL_MODES = ("auto", "on", "off")


def _settings() -> QSettings:
    return QSettings(SETTINGS_ORG, SETTINGS_APP)


def _int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _gb(bytes_value: int) -> str:
    return f"{bytes_value / 1024**3:.1f} GB"


def _desc(text: str, parent=None) -> QLabel:
    """Dimmed description line under a setting (Inspector-style help)."""
    label = QLabel(t(text), parent)
    label.setObjectName("panelHint")
    label.setProperty("origText_en", text)
    label.setWordWrap(True)
    return label


def _T(text: str, parent=None) -> QLabel:
    """Translated static label with the English source pinned.

    The translate pass captures the current text as the original on its
    first run; pages built with t() at construction would strand that pass
    in the old language, so the source is pinned up front instead.
    """
    label = QLabel(t(text), parent)
    label.setProperty("origText_en", text)
    return label


class _GeneralPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        self.language = QComboBox(self)
        for code in locale_manager.available():
            self.language.addItem(code.upper(), code)
        form.addRow(_T("Language"), self.language)
        form.addRow(_desc(
            "Interface language. Applies immediately when you press Ok.",
            self,
        ))
        self._lang_pack_hint = QLabel(self)
        self._lang_pack_hint.setObjectName("panelHint")
        self._lang_pack_hint.setWordWrap(True)
        self._lang_pack_hint.setOpenExternalLinks(True)
        self._lang_pack_hint.setTextInteractionFlags(
            Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self._refresh_lang_pack_hint()
        form.addRow(self._lang_pack_hint)
        self.theme = QComboBox(self)
        self._reload_theme()
        form.addRow(_T("Theme"), self.theme)
        form.addRow(_desc(
            "Color theme. Applies immediately when you press Ok.",
            self,
        ))
        self.font = QComboBox(self)
        self._reload_fonts()
        form.addRow(_T("Font"), self.font)
        form.addRow(_desc(
            "Interface font. Applies immediately when you press Ok.",
            self,
        ))
        self.font_size = QSpinBox(self)
        self.font_size.setRange(70, 150)
        self.font_size.setSuffix("%")
        form.addRow(_T("Font size"), self.font_size)
        form.addRow(_desc(
            "Interface font size. Applies immediately when you press Ok.",
            self,
        ))
        self.show_start = QCheckBox(t("Show start window on launch"), self)
        self.show_start.setProperty(
            "origText_en", "Show start window on launch"
        )
        form.addRow("", self.show_start)
        form.addRow(_desc(
            "Open the launcher with recent projects and templates "
            "on startup. Disable to start directly on a blank canvas.",
            self,
        ))
        self.show_preflight = QCheckBox(
            t("Show pre-flight advisor before heavy runs"), self
        )
        self.show_preflight.setProperty(
            "origText_en", "Show pre-flight advisor before heavy runs"
        )
        form.addRow("", self.show_preflight)
        form.addRow(_desc(
            "Inspect large LiDAR headers before running to suggest caching, "
            "CRS reprojection, or batching.",
            self,
        ))
        self.recent_limit = QSpinBox(self)
        self.recent_limit.setRange(5, 30)
        form.addRow(_T("Recent projects limit"), self.recent_limit)
        form.addRow(_desc(
            "How many recent projects the launcher and the File menu remember.",
            self,
        ))
        self.snap = QCheckBox(t("Snap nodes to grid"), self)
        self.snap.setProperty("origText_en", "Snap nodes to grid")
        form.addRow("", self.snap)
        form.addRow(_desc(
            "When on, nodes align to the grid while dragging. "
            "Toggle anytime with Ctrl+G.",
            self,
        ))
        self.output_root = QLineEdit(self)
        self.output_root.setPlaceholderText(t("Default"))
        self.output_root.setProperty("origPh_en", "Default")
        browse = QPushButton(t("Browse\u2026"), self)
        browse.setProperty("origText_en", "Browse\u2026")
        browse.clicked.connect(self._pick_output_root)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.output_root, 1)
        row.addWidget(browse)
        box = QWidget(self)
        box.setLayout(row)
        form.addRow(_T("Output folder"), box)
        form.addRow(_desc(
            "Where runs store their sessions (artifacts, quality report, "
            "cache). Leave empty for the default output folder. Changing it "
            "redirects future runs only; existing sessions stay where they "
            "are. The CLI --output flag, when given, overrides this value.",
            self,
        ))
        self.qgis_executable = QLineEdit(self)
        self.qgis_executable.setPlaceholderText(t("System default"))
        self.qgis_executable.setProperty("origPh_en", "System default")
        browse_qgis = QPushButton(t("Browse\u2026"), self)
        browse_qgis.setProperty("origText_en", "Browse\u2026")
        browse_qgis.clicked.connect(self._pick_qgis_executable)
        qgis_row = QHBoxLayout()
        qgis_row.setContentsMargins(0, 0, 0, 0)
        qgis_row.addWidget(self.qgis_executable, 1)
        qgis_row.addWidget(browse_qgis)
        qgis_box = QWidget(self)
        qgis_box.setLayout(qgis_row)
        form.addRow(_T("QGIS executable"), qgis_box)
        form.addRow(_desc(
            "Optional path to the QGIS executable (e.g. qgis-bin.exe) used "
            "when opening .qgz projects. Leave empty to use the system file "
            "association.",
            self,
        ))
        self.load()

    def _reload_theme(self) -> None:
        set_combo_items(
            self.theme,
            [(label, tid) for tid, label in available_themes()],
        )

    def _pick_output_root(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        current = self.output_root.text().strip()
        initial = current if os.path.isdir(current) else ""  # noqa: PTH112  # empty current must stay empty
        folder = QFileDialog.getExistingDirectory(
            self, t("Choose output folder"), initial
        )
        if folder:
            self.output_root.setText(folder)

    def _pick_qgis_executable(self) -> None:
        from pathlib import Path

        from PySide6.QtWidgets import QFileDialog

        current = self.qgis_executable.text().strip()
        initial = str(Path(current).parent) if current and Path(current).parent.is_dir() else ""
        exe_path, _ = QFileDialog.getOpenFileName(
            self,
            t("Choose QGIS executable"),
            initial,
            "Executables (*.exe *.bat *.cmd);;All files (*)",
        )
        if exe_path:
            self.qgis_executable.setText(exe_path)

    def _reload_fonts(self) -> None:
        set_combo_items(
            self.font,
            [("System default", "")]
            + [(family, family) for family in available_families()],
        )
        # Each family renders in itself; pin an explicit size so the style
        # never resolves a default (-1) size with a setPointSize warning.
        base_size = self.font.font().pointSize()
        if base_size <= 0:
            base_size = 9
        for i in range(1, self.font.count()):
            item_font = QFont(self.font.itemData(i))
            item_font.setPointSize(base_size)
            self.font.setItemData(
                i, item_font, Qt.ItemDataRole.FontRole
            )

    def _refresh_lang_pack_hint(self) -> None:
        from lynceus import links

        label = t("Download additional language packs here")
        self._lang_pack_hint.setText(
            f'<a href="{links.EXTENSIONS_REPO_URL}">{label}</a>'
        )

    def _retranslate_combos(self) -> None:
        """Rebuild combos from English sources (language switch)."""
        self._refresh_lang_pack_hint()
        self._reload_theme()
        self._reload_fonts()

    def load(self) -> None:
        settings = _settings()
        code = str(settings.value("language", "en") or "en").lower()
        index = self.language.findData(code)
        self.language.setCurrentIndex(index if index >= 0 else 0)
        tid = str(
            settings.value(THEME_KEY, THEME_DEFAULT) or THEME_DEFAULT
        ).lower()
        tindex = self.theme.findData(tid)
        self.theme.setCurrentIndex(tindex if tindex >= 0 else 0)
        fam = str(
            settings.value(FONT_FAMILY_KEY, FONT_FAMILY_DEFAULT)
            or FONT_FAMILY_DEFAULT
        )
        findex = self.font.findData(fam)
        self.font.setCurrentIndex(findex if findex >= 0 else 0)
        size = _int(
            settings.value(FONT_SIZE_KEY, FONT_SIZE_DEFAULT),
            FONT_SIZE_DEFAULT,
        )
        self.font_size.setValue(min(150, max(70, size)))
        show = settings.value(SHOW_START_KEY, True)
        self.show_start.setChecked(str(show).lower() not in ("false", "0", ""))
        quiet = settings.value(PREFLIGHT_QUIET_KEY, False)
        self.show_preflight.setChecked(
            str(quiet).lower() in ("false", "0", "")
        )
        recent = _int(settings.value(RECENT_LIMIT_KEY, RECENT_LIMIT_DEFAULT),
                      RECENT_LIMIT_DEFAULT)
        self.recent_limit.setValue(min(30, max(5, recent)))
        snap = settings.value(SNAP_KEY, True)
        self.snap.setChecked(str(snap).lower() not in ("false", "0", ""))
        self.output_root.setText(
            str(settings.value(OUTPUT_ROOT_KEY, "") or "").strip()
        )
        self.qgis_executable.setText(
            str(settings.value(QGIS_EXECUTABLE_KEY, "") or "").strip()
        )

    def save(self) -> None:
        settings = _settings()
        settings.setValue("language", self.language.currentData() or "en")
        settings.setValue(THEME_KEY, self.theme.currentData() or THEME_DEFAULT)
        settings.setValue(
            FONT_FAMILY_KEY, self.font.currentData() or FONT_FAMILY_DEFAULT
        )
        settings.setValue(FONT_SIZE_KEY, self.font_size.value())
        settings.setValue(SHOW_START_KEY, self.show_start.isChecked())
        settings.setValue(
            PREFLIGHT_QUIET_KEY, not self.show_preflight.isChecked()
        )
        settings.setValue(RECENT_LIMIT_KEY, self.recent_limit.value())
        settings.setValue(SNAP_KEY, self.snap.isChecked())
        settings.setValue(
            OUTPUT_ROOT_KEY, self.output_root.text().strip()
        )
        settings.setValue(
            QGIS_EXECUTABLE_KEY, self.qgis_executable.text().strip()
        )

    def restore_defaults(self) -> None:
        self.language.setCurrentIndex(max(0, self.language.findData("en")))
        self.theme.setCurrentIndex(
            max(0, self.theme.findData(THEME_DEFAULT))
        )
        self.font.setCurrentIndex(
            max(0, self.font.findData(FONT_FAMILY_DEFAULT))
        )
        self.font_size.setValue(FONT_SIZE_DEFAULT)
        self.show_start.setChecked(True)
        self.show_preflight.setChecked(True)
        self.recent_limit.setValue(RECENT_LIMIT_DEFAULT)
        self.snap.setChecked(True)
        self.output_root.setText("")
        self.qgis_executable.setText("")


class _PerformancePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._cores = max(1, os.cpu_count() or 4)
        self._ram = system_memory_bytes()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        form = QFormLayout()
        self.cpu_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.cpu_slider.setRange(10, 100)
        self.cpu_slider.setSingleStep(5)
        self.cpu_label = QLabel(self)
        self.cpu_slider.valueChanged.connect(self._refresh_cpu_label)
        cpu_row = QHBoxLayout()
        cpu_row.addWidget(self.cpu_slider, 1)
        cpu_row.addWidget(self.cpu_label)
        form.addRow(_T("CPU limit"), cpu_row)
        form.addRow(_desc(
            "Share of CPU cores used per run. 100% is fastest. "
            "Recommended: 50-75% when working alongside other apps.",
            self,
        ))

        self.mem_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.mem_slider.setRange(5, 100)
        self.mem_slider.setSingleStep(5)
        self.mem_label = QLabel(self)
        self.mem_slider.valueChanged.connect(self._refresh_mem_label)
        mem_row = QHBoxLayout()
        mem_row.addWidget(self.mem_slider, 1)
        mem_row.addWidget(self.mem_label)
        form.addRow(_T("Memory budget"), mem_row)
        form.addRow(_desc(
            "RAM ceiling for tiling per run. Recommended: 25%. "
            "Never drops below 1 GiB.",
            self,
        ))
        layout.addLayout(form)

        accel_form = QFormLayout()
        self.accel_mode = QComboBox(self)
        self._reload_accel_mode()
        accel_form.addRow(_T("Acceleration"), self.accel_mode)
        self.accel_backend = QComboBox(self)
        self._reload_accel_backend()
        self.accel_backend.currentIndexChanged.connect(self._reload_devices)
        accel_form.addRow(_T("Backend"), self.accel_backend)
        self.accel_device = QComboBox(self)
        accel_form.addRow(_T("Device"), self.accel_device)
        layout.addLayout(accel_form)
        layout.addWidget(_desc(
            "Hardware acceleration for numeric passes. Auto lets the app "
            "decide; Off forces CPU. Specific backends fall back to CPU "
            "with a warning when unavailable.",
            self,
        ))

        self.keep_intermediates = QCheckBox(
            t("Keep intermediate files and session cache"), self
        )
        self.keep_intermediates.setProperty(
            "origText_en", "Keep intermediate files and session cache"
        )
        layout.addWidget(self.keep_intermediates)
        layout.addWidget(_desc(
            "Keep per-tile intermediates and the shared tile cache so "
            "identical re-runs reuse previous sessions. On (default): "
            "re-runs reuse cached tiles and intermediates; Off: runs keep "
            "only final products and always recompute.",
            self,
        ))

        hint = QLabel(
            t("Performance settings apply to the next run."),
            self,
        )
        hint.setProperty(
            "origText_en", "Performance settings apply to the next run."
        )
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addStretch(1)
        self.load()

    def _refresh_cpu_label(self) -> None:
        pct = self.cpu_slider.value()
        workers = workers_for_percent(pct, self._cores)
        self.cpu_label.setText(
            t("{n} cores ({p}%)").format(n=workers, p=pct)
        )

    def _refresh_mem_label(self) -> None:
        pct = self.mem_slider.value()
        budget = memory_budget_for_percent(pct, self._ram or None)
        floor_note = ""
        if budget <= MEMORY_BUDGET_FLOOR_BYTES:
            floor_note = " " + t("(minimum)")
        self.mem_label.setText(
            t("{size} ({p}%)").format(size=_gb(budget), p=pct) + floor_note
        )

    def _reload_accel_mode(self) -> None:
        set_combo_items(
            self.accel_mode,
            [(mode.capitalize(), mode) for mode in ACCEL_MODES],
        )

    def _reload_accel_backend(self) -> None:
        from lynceus.processing.acceleration import available_backends

        set_combo_items(
            self.accel_backend,
            [
                ("Auto" if backend == "auto" else backend.upper(), backend)
                for backend in available_backends()
            ],
        )

    def _reload_devices(self) -> None:
        backend = self.accel_backend.currentData() or "auto"
        items = [("Auto", "")]
        for dev in available_acceleration_devices():
            if backend != "auto" and dev.backend != backend:
                continue
            if not dev.available:
                continue
            items.append((f"{dev.name} ({dev.backend})", dev.device_id))
        set_combo_items(self.accel_device, items)

    def _retranslate_combos(self) -> None:
        """Rebuild combos from English sources (language switch)."""
        self._reload_accel_mode()
        self._reload_accel_backend()
        self._reload_devices()
        self._refresh_cpu_label()
        self._refresh_mem_label()

    def load(self) -> None:
        settings = _settings()
        cpu = _int(settings.value(CPU_PERCENT_KEY, CPU_PERCENT_DEFAULT),
                   CPU_PERCENT_DEFAULT)
        self.cpu_slider.setValue(min(100, max(10, cpu)))
        self._refresh_cpu_label()
        mem = _int(settings.value(MEMORY_PERCENT_KEY, MEMORY_PERCENT_DEFAULT),
                   MEMORY_PERCENT_DEFAULT)
        self.mem_slider.setValue(min(100, max(5, mem)))
        self._refresh_mem_label()
        mode = str(settings.value(ACCEL_MODE_KEY, "auto") or "auto")
        self.accel_mode.setCurrentIndex(
            max(0, list(ACCEL_MODES).index(mode) if mode in ACCEL_MODES else 0)
        )
        backend = str(settings.value(ACCEL_BACKEND_KEY, "auto") or "auto")
        from lynceus.processing.acceleration import available_backends

        offered = available_backends()
        self.accel_backend.setCurrentIndex(
            max(0, self.accel_backend.findData(
                backend if backend in offered else "auto"))
        )
        self._reload_devices()
        device = str(settings.value(ACCEL_DEVICE_KEY, "") or "")
        index = self.accel_device.findData(device)
        self.accel_device.setCurrentIndex(index if index >= 0 else 0)
        keep = settings.value(KEEP_INTERMEDIATES_KEY, KEEP_INTERMEDIATES_DEFAULT)
        self.keep_intermediates.setChecked(
            str(keep).lower() not in ("false", "0", "")
        )

    def save(self) -> None:
        settings = _settings()
        settings.setValue(CPU_PERCENT_KEY, self.cpu_slider.value())
        settings.setValue(MEMORY_PERCENT_KEY, self.mem_slider.value())
        settings.setValue(ACCEL_MODE_KEY, self.accel_mode.currentData() or "auto")
        settings.setValue(ACCEL_BACKEND_KEY,
                          self.accel_backend.currentData() or "auto")
        settings.setValue(ACCEL_DEVICE_KEY, self.accel_device.currentData() or "")
        settings.setValue(
            KEEP_INTERMEDIATES_KEY, self.keep_intermediates.isChecked()
        )

    def restore_defaults(self) -> None:
        self.cpu_slider.setValue(CPU_PERCENT_DEFAULT)
        self.mem_slider.setValue(MEMORY_PERCENT_DEFAULT)
        self.accel_mode.setCurrentIndex(0)
        self.accel_backend.setCurrentIndex(0)
        self._reload_devices()
        self.accel_device.setCurrentIndex(0)
        self.keep_intermediates.setChecked(KEEP_INTERMEDIATES_DEFAULT)


BUDGET_PRESETS = (
    ("Auto", "auto"),
    ("0.75M", 750_000),
    ("1.5M", 1_500_000),
    ("3M", 3_000_000),
    ("6M", 6_000_000),
    ("12M", 12_000_000),
    ("25M", 25_000_000),
    ("50M", 50_000_000),
    ("100M", 100_000_000),
)
RASTER_CELL_PRESETS = (
    ("1M", 1_000_000),
    ("2M", 2_000_000),
    ("4M", 4_000_000),
    ("8M", 8_000_000),
    ("16M", 16_000_000),
    ("32M", 32_000_000),
)
TABLE_ROW_PRESETS = (
    ("1k", 1_000),
    ("2k", 2_000),
    ("5k", 5_000),
    ("10k", 10_000),
    ("20k", 20_000),
    ("50k", 50_000),
    ("100k", 100_000),
)


def _preset_combo(presets, parent=None) -> QComboBox:
    combo = QComboBox(parent)
    set_combo_items(combo, [(label, data) for label, data in presets])
    return combo


def _select_preset(combo: QComboBox, raw, fallback: int = 0) -> None:
    """Select a preset by value (settings may store ints as strings)."""
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        index = combo.findData("auto")
    else:
        try:
            index = combo.findData(int(raw))
        except (TypeError, ValueError):
            index = -1
    combo.setCurrentIndex(index if index >= 0 else fallback)


class _DisplayPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        self.budget = _preset_combo(BUDGET_PRESETS, self)
        form.addRow(_T("Point budget"), self.budget)
        form.addRow(_desc(
            "How many points previews draw. Auto adapts to available RAM. "
            "Higher values show more detail but use more memory.",
            self,
        ))
        self.raster_cells = _preset_combo(RASTER_CELL_PRESETS, self)
        form.addRow(_T("Raster cells"), self.raster_cells)
        form.addRow(_desc(
            "Maximum raster cells drawn in 2D previews. Larger rasters "
            "are decimated.",
            self,
        ))
        self.table_rows = _preset_combo(TABLE_ROW_PRESETS, self)
        form.addRow(_T("Table rows"), self.table_rows)
        form.addRow(_desc(
            "Maximum rows shown in table previews.",
            self,
        ))
        self.load()

    def load(self) -> None:
        settings = _settings()
        _select_preset(
            self.budget,
            settings.value(DISPLAY_BUDGET_KEY, DISPLAY_BUDGET_DEFAULT),
        )
        _select_preset(
            self.raster_cells,
            settings.value(
                DISPLAY_RASTER_CELLS_KEY, DISPLAY_RASTER_CELLS_DEFAULT
            ),
            fallback=2,
        )
        _select_preset(
            self.table_rows,
            settings.value(
                DISPLAY_TABLE_ROWS_KEY, DISPLAY_TABLE_ROWS_DEFAULT
            ),
            fallback=2,
        )

    def save(self) -> None:
        settings = _settings()
        settings.setValue(DISPLAY_BUDGET_KEY, self.budget.currentData())
        settings.setValue(
            DISPLAY_RASTER_CELLS_KEY, self.raster_cells.currentData()
        )
        settings.setValue(
            DISPLAY_TABLE_ROWS_KEY, self.table_rows.currentData()
        )

    def restore_defaults(self) -> None:
        _select_preset(self.budget, DISPLAY_BUDGET_DEFAULT)
        _select_preset(
            self.raster_cells, DISPLAY_RASTER_CELLS_DEFAULT, fallback=2
        )
        _select_preset(
            self.table_rows, DISPLAY_TABLE_ROWS_DEFAULT, fallback=2
        )


def load_network_config() -> ProxyConfig:
    """Read saved proxy/TLS configuration from QSettings + secrets.json."""
    settings = _settings()
    mode = str(settings.value(PROXY_MODE_KEY, PROXY_MODE_DEFAULT) or PROXY_MODE_DEFAULT).lower()
    if mode not in ("system", "manual", "none"):
        mode = PROXY_MODE_DEFAULT
    raw_sys_ca = settings.value(PROXY_USE_SYSTEM_CA_KEY, PROXY_USE_SYSTEM_CA_DEFAULT)
    if isinstance(raw_sys_ca, bool):
        use_sys_ca = raw_sys_ca
    else:
        use_sys_ca = str(raw_sys_ca).strip().lower() not in ("false", "0", "no")
    return ProxyConfig(
        mode=mode,
        http_proxy=str(settings.value(PROXY_HTTP_KEY, "") or "").strip(),
        https_proxy=str(settings.value(PROXY_HTTPS_KEY, "") or "").strip(),
        no_proxy=str(
            settings.value(PROXY_NO_PROXY_KEY, PROXY_NO_PROXY_DEFAULT) or ""
        ).strip(),
        username=str(settings.value(PROXY_USER_KEY, "") or "").strip(),
        password=get_proxy_password(),
        use_system_ca=use_sys_ca,
        ca_bundle=str(settings.value(PROXY_CA_BUNDLE_KEY, "") or "").strip(),
    )


def apply_saved_network_config() -> ProxyConfig:
    """Load saved proxy/TLS settings and apply them process-wide."""
    cfg = load_network_config()
    apply_network_config(cfg)
    return cfg


class _ProxyTestWorker(QThread):
    test_done = Signal(bool, str)

    def __init__(self, cfg: ProxyConfig, parent=None):
        super().__init__(parent)
        self._cfg = cfg

    def run(self) -> None:
        ok, msg = test_proxy_connection(self._cfg)
        self.test_done.emit(ok, msg)


class _NetworkPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._test_worker: _ProxyTestWorker | None = None
        form = QFormLayout(self)

        self.mode = QComboBox(self)
        self._reload_mode()
        self.mode.currentIndexChanged.connect(self._update_field_states)
        form.addRow(_T("Proxy mode"), self.mode)
        form.addRow(_desc(
            "Controls how satellite downloads, the online extensions catalog, "
            "and AI providers connect on corporate or restricted networks.",
            self,
        ))

        self.http_proxy = QLineEdit(self)
        self.http_proxy.setPlaceholderText("http://proxy.company.com:8080")
        form.addRow(_T("HTTP proxy"), self.http_proxy)

        self.https_proxy = QLineEdit(self)
        self.https_proxy.setPlaceholderText(t("Leave blank to use HTTP proxy"))
        self.https_proxy.setProperty("origPh_en", "Leave blank to use HTTP proxy")
        form.addRow(_T("HTTPS proxy"), self.https_proxy)

        self.no_proxy = QLineEdit(self)
        self.no_proxy.setPlaceholderText("localhost,127.0.0.1")
        form.addRow(_T("Bypass proxy for"), self.no_proxy)

        self.username = QLineEdit(self)
        self.username.setPlaceholderText(t("Optional"))
        self.username.setProperty("origPh_en", "Optional")
        form.addRow(_T("Proxy username"), self.username)

        self.password = QLineEdit(self)
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText(t("Stored securely outside projects"))
        self.password.setProperty("origPh_en", "Stored securely outside projects")
        form.addRow(_T("Proxy password"), self.password)

        self.use_system_ca = QCheckBox(
            t("Use Windows system certificate store"), self
        )
        self.use_system_ca.setProperty(
            "origText_en", "Use Windows system certificate store"
        )
        form.addRow(self.use_system_ca)
        form.addRow(_desc(
            "Recommended on corporate networks with SSL inspection so GDAL "
            "and Python trust company root certificates automatically.",
            self,
        ))

        ca_row = QHBoxLayout()
        ca_row.setContentsMargins(0, 0, 0, 0)
        self.ca_bundle = QLineEdit(self)
        self.ca_bundle.setPlaceholderText(t("Optional custom .pem / .crt bundle"))
        self.ca_bundle.setProperty("origPh_en", "Optional custom .pem / .crt bundle")
        self.ca_browse = QPushButton(t("Browse..."), self)
        self.ca_browse.setProperty("origText_en", "Browse...")
        self.ca_browse.clicked.connect(self._browse_ca)
        ca_row.addWidget(self.ca_bundle, 1)
        ca_row.addWidget(self.ca_browse)
        form.addRow(_T("Custom CA bundle"), ca_row)

        test_row = QHBoxLayout()
        test_row.setContentsMargins(0, 0, 0, 0)
        self.test_btn = QPushButton(t("Test connection"), self)
        self.test_btn.setProperty("origText_en", "Test connection")
        self.test_btn.clicked.connect(self._on_test_connection)
        self.test_status = QLabel("", self)
        self.test_status.setObjectName("panelHint")
        self.test_status.setWordWrap(True)
        test_row.addWidget(self.test_btn)
        test_row.addWidget(self.test_status, 1)
        form.addRow(_T("Connectivity"), test_row)

        self.load()

    def _reload_mode(self) -> None:
        set_combo_items(
            self.mode,
            [
                ("System proxy (Windows / environment)", "system"),
                ("Manual proxy", "manual"),
                ("Direct (no proxy)", "none"),
            ],
        )

    def _retranslate_combos(self) -> None:
        current = self.mode.currentData()
        self._reload_mode()
        idx = self.mode.findData(current)
        if idx >= 0:
            self.mode.setCurrentIndex(idx)

    def _update_field_states(self) -> None:
        manual = (self.mode.currentData() or "system") == "manual"
        for widget in (
            self.http_proxy,
            self.https_proxy,
            self.no_proxy,
            self.username,
            self.password,
        ):
            widget.setEnabled(manual)

    def _browse_ca(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            t("Select CA certificate bundle"),
            self.ca_bundle.text(),
            "Certificates (*.pem *.crt *.cer);;All files (*)",
        )
        if path:
            self.ca_bundle.setText(path)

    def current_config(self) -> ProxyConfig:
        return ProxyConfig(
            mode=str(self.mode.currentData() or "system"),
            http_proxy=self.http_proxy.text().strip(),
            https_proxy=self.https_proxy.text().strip(),
            no_proxy=self.no_proxy.text().strip(),
            username=self.username.text().strip(),
            password=self.password.text(),
            use_system_ca=self.use_system_ca.isChecked(),
            ca_bundle=self.ca_bundle.text().strip(),
        )

    def _on_test_connection(self) -> None:
        if self._test_worker is not None and self._test_worker.isRunning():
            return
        self.test_btn.setEnabled(False)
        self.test_status.setText(t("Testing satellite catalog connection..."))
        worker = _ProxyTestWorker(self.current_config(), parent=self)
        self._test_worker = worker
        worker.test_done.connect(
            self._on_test_done, Qt.ConnectionType.QueuedConnection
        )
        worker.finished.connect(
            self._on_test_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.start()

    @Slot(bool, str)
    def _on_test_done(self, ok: bool, message: str) -> None:
        self.test_btn.setEnabled(True)
        prefix = t("OK") if ok else t("Failed")
        self.test_status.setText(f"{prefix}: {message}")

    @Slot()
    def _on_test_finished(self) -> None:
        sender = self.sender()
        if self._test_worker is sender:
            self._test_worker = None
        if sender is not None:
            sender.deleteLater()

    def shutdown(self) -> None:
        worker = self._test_worker
        if worker is not None and worker.isRunning():
            worker.wait(500)

    def load(self) -> None:
        cfg = load_network_config()
        idx = self.mode.findData(cfg.mode)
        if idx >= 0:
            self.mode.setCurrentIndex(idx)
        self.http_proxy.setText(cfg.http_proxy)
        self.https_proxy.setText(cfg.https_proxy)
        self.no_proxy.setText(cfg.no_proxy)
        self.username.setText(cfg.username)
        self.password.setText(cfg.password)
        self.use_system_ca.setChecked(cfg.use_system_ca)
        self.ca_bundle.setText(cfg.ca_bundle)
        self._update_field_states()

    def save(self) -> None:
        cfg = self.current_config()
        settings = _settings()
        settings.setValue(PROXY_MODE_KEY, cfg.mode)
        settings.setValue(PROXY_HTTP_KEY, cfg.http_proxy)
        settings.setValue(PROXY_HTTPS_KEY, cfg.https_proxy)
        settings.setValue(PROXY_NO_PROXY_KEY, cfg.no_proxy)
        settings.setValue(PROXY_USER_KEY, cfg.username)
        settings.setValue(PROXY_USE_SYSTEM_CA_KEY, cfg.use_system_ca)
        settings.setValue(PROXY_CA_BUNDLE_KEY, cfg.ca_bundle)
        set_proxy_password(cfg.password)
        apply_network_config(cfg)

    def restore_defaults(self) -> None:
        idx = self.mode.findData(PROXY_MODE_DEFAULT)
        if idx >= 0:
            self.mode.setCurrentIndex(idx)
        self.http_proxy.clear()
        self.https_proxy.clear()
        self.no_proxy.setText(PROXY_NO_PROXY_DEFAULT)
        self.username.clear()
        self.password.clear()
        self.use_system_ca.setChecked(PROXY_USE_SYSTEM_CA_DEFAULT)
        self.ca_bundle.clear()
        self.test_status.clear()
        self._update_field_states()


class _OperatorPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        self.name = QLineEdit(self)
        self.org = QLineEdit(self)
        form.addRow(_T("Name"), self.name)
        form.addRow(_T("Organization"), self.org)
        form.addRow(_desc(
            "Optional, embedded in the provenance of every product you "
            "produce. Leave empty to omit your identity from the output "
            "files (your responsibility as the producer is governed by the "
            "Terms & Conditions regardless).",
            self,
        ))
        form.addRow(_desc(
            "Changing the operator recomputes cached products.",
            self,
        ))
        self.load()

    def load(self) -> None:
        settings = _settings()
        self.name.setText(
            str(settings.value(OPERATOR_NAME_KEY, "") or "")
        )
        self.org.setText(str(settings.value(OPERATOR_ORG_KEY, "") or ""))

    def save(self) -> None:
        settings = _settings()
        settings.setValue(OPERATOR_NAME_KEY, self.name.text().strip())
        settings.setValue(OPERATOR_ORG_KEY, self.org.text().strip())

    def restore_defaults(self) -> None:
        self.name.clear()
        self.org.clear()


class _AboutPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        from lynceus import __version__ as app_version
        from lynceus import links

        form = QFormLayout(self)
        for label, value in (
            (_T("Version"), app_version),
            (_T("License"), "GPL-3.0-or-later"),
            (_T("Built with"), "Qt for Python (PySide6) \u00b7 LGPL-3.0"),
            (_T("Contact"), "lynceusscan@gmail.com"),
        ):
            field = QLabel(value, self)
            field.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            form.addRow(label, field)
        repo = QLabel(
            f'<a href="{links.CORE_REPO_URL}">{links.CORE_REPO_URL}</a>', self
        )
        repo.setOpenExternalLinks(True)
        repo.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        form.addRow(_T("Repository"), repo)

    def load(self) -> None:
        return None

    def save(self) -> None:
        return None

    def restore_defaults(self) -> None:
        return None


class PreferencesDialog(QDialog):
    """Sections-based application preferences."""

    def __init__(self, parent=None, on_apply=None):
        super().__init__(parent)
        self._on_apply_callback = on_apply
        self.setWindowTitle(t("Preferences"))
        self.setProperty("origWinTitle_en", "Preferences")
        self.setModal(True)
        from PySide6.QtGui import QGuiApplication

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry().size()
            self.setMaximumSize(
                int(avail.width() * 0.92), int(avail.height() * 0.88)
            )
            self.resize(
                min(740, int(avail.width() * 0.88)),
                min(620, int(avail.height() * 0.82)),
            )
        else:
            self.resize(720, 560)

        root = QVBoxLayout(self)
        content = QHBoxLayout()
        self.nav = QListWidget(self)
        self.nav.setObjectName("prefsNav")
        self.nav.setFixedWidth(150)
        self.pages = QStackedWidget(self)
        # English section names: QListWidgetItem is outside the translate
        # pass, so they are re-applied manually on language changes.
        self._nav_en = [
            "General", "Performance", "Display", "Network", "Operator", "About",
        ]
        self._pages = [
            (t("General"), _GeneralPage(self)),
            (t("Performance"), _PerformancePage(self)),
            (t("Display"), _DisplayPage(self)),
            (t("Network"), _NetworkPage(self)),
            (t("Operator"), _OperatorPage(self)),
            (t("About"), _AboutPage(self)),
        ]
        for label, page in self._pages:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, self.pages.count())
            self.nav.addItem(item)
            scroll = QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
        self.nav.setCurrentRow(0)
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        content.addWidget(self.nav)
        content.addWidget(self.pages, 1)
        root.addLayout(content, 1)
        from lynceus.ui.translate import language_changed

        language_changed.connect(self._on_language_changed)

        bottom = QHBoxLayout()
        restore = QPushButton(t("Restore defaults"), self)
        restore.setProperty("origText_en", "Restore defaults")
        restore.clicked.connect(self._on_restore)
        bottom.addWidget(restore)
        bottom.addStretch(1)
        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        self._buttons.clicked.connect(self._on_button_clicked)
        bottom.addWidget(self._buttons)
        root.addLayout(bottom)
        # Standard buttons follow the OS locale, not the app language: pin
        # our own texts so the whole box translates with everything else.
        localize_buttons(
            self._buttons, "Ok", "Apply", "Cancel"
        )

    def _on_restore(self) -> None:
        for _label, page in self._pages:
            page.restore_defaults()

    def select_section(self, section_en: str) -> None:
        """Jump to a section by its English name (pre-flight advisor)."""
        if section_en not in self._nav_en:
            return
        row = self._nav_en.index(section_en)
        self.nav.setCurrentRow(row)

    def _on_language_changed(self, _code: str) -> None:
        """Re-run the translate pass over the open dialog (Apply path)."""
        from lynceus.ui.translate import translate_widget

        for row, name_en in enumerate(self._nav_en):
            item = self.nav.item(row)
            if item is not None:
                item.setText(t(name_en))
        translate_widget(self)
        for _label, page in self._pages:
            retranslate = getattr(page, "_retranslate_combos", None)
            if retranslate is not None:
                retranslate()
        self._settle_geometry()

    def _settle_geometry(self) -> None:
        """Grow to fit retranslated text without geometry warnings.

        A bare adjustSize() can request the (possibly stale or
        word-wrap-shrunk) size hint, which the window manager clamps up
        to the layout minimum with a setGeometry warning. Growing only
        to the layout minimum can never be clamped, so it never warns.
        """
        layout = self.layout()
        if layout is not None:
            layout.invalidate()
        need = self.minimumSizeHint().expandedTo(self.sizeHint())
        target = need.expandedTo(self.size())
        cap = self.maximumSize()
        target = QSize(
            min(target.width(), cap.width()),
            min(target.height(), cap.height()),
        )
        if target != self.size():
            self.resize(target)
        self._center_on_screen()

    def _center_on_screen(self) -> None:
        """Center dialog within parent/screen bounds so title bar is never clipped."""
        from PySide6.QtGui import QGuiApplication

        parent = self.parentWidget()
        screen = (
            parent.screen()
            if parent is not None and parent.screen() is not None
            else QGuiApplication.primaryScreen()
        )
        if screen is None:
            return
        avail = screen.availableGeometry()
        w = min(self.width(), max(320, avail.width() - 16))
        h = min(self.height(), max(240, avail.height() - 16))
        if w != self.width() or h != self.height():
            self.resize(w, h)
        anchor = parent.frameGeometry().center() if parent is not None else avail.center()
        x = max(avail.left() + 8, min(anchor.x() - w // 2, avail.right() - w - 8))
        y = max(avail.top() + 8, min(anchor.y() - h // 2, avail.bottom() - h - 8))
        self.move(x, y)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._center_on_screen()

    def closeEvent(self, event) -> None:
        for _label, page in self._pages:
            shutdown = getattr(page, "shutdown", None)
            if callable(shutdown):
                shutdown()
        super().closeEvent(event)

    def _on_accept(self) -> None:
        for _label, page in self._pages:
            page.save()
        self.accept()

    def _on_button_clicked(self, button) -> None:
        if (
            self._buttons.buttonRole(button)
            == QDialogButtonBox.ButtonRole.ApplyRole
            and self._on_apply_callback is not None
        ):
            for _label, page in self._pages:
                page.save()
            self._on_apply_callback()
