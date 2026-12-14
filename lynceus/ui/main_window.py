# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
import logging
import os
from pathlib import Path

import psutil
import time as _time
from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QPoint,
    QRect,
    QSettings,
    QSize,
    QThread,
    QTimer,
    Qt,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QKeySequence,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QToolButton,
    QWidget,
)
from lynceus import project as project_io
from lynceus import templates as templates_io
from lynceus.plugins.locale import is_rtl, locale_manager, t
from lynceus.plugins.registry import manager
from lynceus.plugins.store import ConsentStore
from lynceus.resources import resource_path
from lynceus.processing.controller import default_output_root
from lynceus.ui.ai_assistant import AIAssistantPanel, AISettingsDialog
from lynceus.ui.dialogs import (
    ask_save_discard_cancel,
    ask_yes_no,
    show_critical,
    show_info,
)
from lynceus.ui.extensions_dialog import (
    ExtensionsDialog,
    build_ui_gate,
    build_worker_gate,
)
from lynceus.ui.frameless_resize import (
    MIN_WINDOW_SIZE,
    RESIZE_MARGIN,
    _EDGE_CURSORS,
    apply_edge_resize,
    edge_at_point,
    update_edge_cursor,
)
from lynceus.ui.node_library import apply_library_filter, populate_library
from lynceus.ui.settings_keys import (
    RECENT_KEY,
    RECENT_LIMIT_DEFAULT,
    RECENT_LIMIT_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
    SPLITTER_LEFT_KEY,
    SPLITTER_MAIN_KEY,
    SPLITTER_RIGHT_KEY,
    TERMINAL_HEIGHT_DEFAULT,
    TERMINAL_HEIGHT_KEY,
)
from lynceus.ui.start_dialog import TemplateMetaDialog, TemplatePickerDialog
from lynceus.ui.translate import language_changed, translate_widget
from lynceus.ui.ui_loader import load_ui_inplace

MAINWINDOW_UI_PATH = str(resource_path("lynceus/ui/mainwindow.ui"))
_FRAMELESS_REEXPORTS = (MIN_WINDOW_SIZE, RESIZE_MARGIN, _EDGE_CURSORS)
_logger = logging.getLogger(__name__)


class _UpdateCheckWorker(QThread):
    """Fetch the signed online catalog off the GUI thread to detect updates."""

    check_done = Signal(bool, object)
    check_failed = Signal(bool, str)

    def __init__(self, manual: bool, parent=None):
        super().__init__(parent)
        self._manual = manual

    def run(self) -> None:
        try:
            from lynceus.plugins.catalog import list_catalog

            self.check_done.emit(self._manual, list_catalog())
        except Exception as exc:
            self.check_failed.emit(self._manual, str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._store = ConsentStore()
        manager.disabled_provider = lambda: self._store.disabled_ids()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        load_ui_inplace(MAINWINDOW_UI_PATH, self)
        self.setWindowTitle("LynceusScan")
        self._init_status_dot()
        self._init_runs_panel()
        self._live_bridge = None
        try:
            from lynceus.ui.live_bridge import LiveBridge

            self._live_bridge = LiveBridge(self)
            self._live_bridge.start()
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning("LiveBridge failed to start: %s", exc)
        self._init_library_search()
        self._refresh_library()
        self.libraryNodes.node_add_requested.connect(self.canvasView.add_node)
        self.canvasView.message_requested.connect(self._on_status_message)
        self.canvasView.node_selected.connect(self.inspectorPanel.set_node)
        self.canvasView.nodes_selected.connect(self.inspectorPanel.set_multi)
        self.inspectorPanel.config_changed.connect(
            self.canvasView.on_config_changed
        )
        self.inspectorPanel.bulk_action_requested.connect(
            self._on_inspector_bulk_action
        )
        self.inspectorPanel.strategy_change_requested.connect(
            self.canvasView.on_strategy_requested
        )
        self.inspectorPanel.label_changed.connect(self.canvasView.on_node_renamed)
        self.canvasView.inspector_refresh_requested.connect(
            self.inspectorPanel.refresh
        )
        self.canvasView.outputs_updated.connect(
            self.outputDock.set_products
        )
        self.canvasView.qgis_project_ready.connect(
            self.outputDock.set_qgis_project
        )
        self.canvasView.pipeline_started.connect(
            self.outputDock.clear_qgis_project
        )
        self.canvasView.node_preview_requested.connect(self._on_node_preview)
        self.canvasView.open_preferences_requested.connect(
            self.show_preferences
        )
        self._connect_view_actions()
        self._init_project_state()
        self._connect_project_actions()
        self._install_edit_menu()
        self._install_template_actions()
        self._install_preview_action()
        self._install_tools_menu()
        self._install_menu_logo()
        self._install_ai_tab()
        self.canvasView.set_consent_gates(
            build_ui_gate(self._store, self),
            build_worker_gate(self._store),
        )
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        right_width = max(self.rightPanel.minimumWidth(), 320)
        middle_width = max(
            self.splitter.width()
            - self.nodesPanel.minimumWidth()
            - right_width,
            0,
        )
        self.splitter.setSizes(
            [
                self.nodesPanel.minimumWidth(),
                middle_width,
                right_width,
            ]
        )
        self.rightSplitter.setStretchFactor(0, 4)
        self.rightSplitter.setStretchFactor(1, 6)
        # Taller default for the outputs gallery. Applied once (any user
        # drag marks it done, so manual adjustments are never overridden).
        self._right_split_init_done = False
        self.rightSplitter.splitterMoved.connect(
            lambda *_: setattr(self, "_right_split_init_done", True)
        )
        QTimer.singleShot(0, self._maybe_init_right_splitter)

        left_splitter = getattr(self, "nodesLeftSplitter", None)
        if left_splitter is not None:
            left_splitter.setStretchFactor(0, 3)
            left_splitter.setStretchFactor(1, 2)
            left_splitter.setSizes([320, 220])
        self._restore_splitter_states()

        self._dragging_window = False
        self._drag_offset = QPoint()
        self._resize_edge: str | None = None
        self._resize_origin = QPoint()
        self._resize_geometry = QRect()
        self._window_maximized = False
        self._normal_geometry: QRect | None = None

        self._last_catalog_entries = None
        self._available_updates = []
        self._update_worker: _UpdateCheckWorker | None = None

        self._install_window_controls()
        self._enable_edge_tracking()

        QApplication.instance().installEventFilter(self)

        self._init_metrics_display()
        self._init_terminal_panel()
        self._setup_language()
        QTimer.singleShot(2500, self._maybe_check_extension_updates)

    # ---------- language ----------

    @staticmethod
    def _apply_text_direction(code: str) -> None:
        """Mirror widget layouts for right-to-left languages (Arabic).

        The canvas graph itself stays left-to-right by design (ports and
        edges are spatial, like any node editor); only widget chrome
        mirrors. Painted text still shapes correctly per run.
        """
        app = QApplication.instance()
        if app is None:
            return
        app.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
            if is_rtl(code)
            else Qt.LayoutDirection.LeftToRight
        )

    def _setup_language(self) -> None:
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        saved = settings.value("language", "en")
        locale_manager.set_language(saved or "en")
        self._apply_text_direction(locale_manager.language)
        language_changed.connect(self._on_language_changed)
        translate_widget(self)
        qtb = getattr(self, "_quick_toolbar", None)
        if qtb is not None:
            qtb.setWindowTitle(t("Quick Tools"))
            for act in qtb.actions():
                orig = act.property("origText_en")
                if orig:
                    act.setText(t(str(orig)))
                orig_tip = act.property("origTip_en")
                if orig_tip:
                    act.setToolTip(t(str(orig_tip)))

    def _set_language(self, code: str) -> None:
        locale_manager.set_language(code)
        QSettings(SETTINGS_ORG, SETTINGS_APP).setValue("language", code)
        self._apply_text_direction(locale_manager.language)
        language_changed.emit(locale_manager.language)

    def _init_library_search(self) -> None:
        """Search box above the node tree (placeholder follows the catalog)."""
        search = getattr(self, "librarySearch", None)
        if search is None:
            return
        search.setProperty("origPh_en", "Search nodes...")
        search.setPlaceholderText(t("Search nodes..."))
        search.textChanged.connect(self._on_library_search_text)

    def _on_library_search_text(self, text: str) -> None:
        apply_library_filter(self.libraryNodes, text)

    def _refresh_library(self) -> None:
        """Repopulate the tree, keeping the current search filter applied."""
        populate_library(self.libraryNodes)
        search = getattr(self, "librarySearch", None)
        text = search.text() if search is not None else ""
        apply_library_filter(self.libraryNodes, text)

    def _restore_splitter_states(self) -> None:
        """Restore persisted splitter layouts over the coded defaults."""
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        for name, key in (
            ("splitter", SPLITTER_MAIN_KEY),
            ("nodesLeftSplitter", SPLITTER_LEFT_KEY),
            ("rightSplitter", SPLITTER_RIGHT_KEY),
        ):
            splitter = getattr(self, name, None)
            if splitter is None:
                continue
            try:
                raw = settings.value(key)
            except Exception:
                continue
            if not isinstance(raw, QByteArray) or raw.isEmpty():
                continue
            try:
                restored = splitter.restoreState(raw)
            except Exception:
                continue
            if restored and key == SPLITTER_RIGHT_KEY:
                # A restored layout wins over the deferred 50/50 init.
                self._right_split_init_done = True

    def _save_splitter_states(self) -> None:
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        for name, key in (
            ("splitter", SPLITTER_MAIN_KEY),
            ("nodesLeftSplitter", SPLITTER_LEFT_KEY),
            ("rightSplitter", SPLITTER_RIGHT_KEY),
        ):
            splitter = getattr(self, name, None)
            if splitter is None:
                continue
            try:
                settings.setValue(key, splitter.saveState())
            except Exception:
                continue

    def _on_language_changed(self, _code: str) -> None:
        # Rebuilds first (fresh English text), then a single translate pass
        # over the whole tree using origText_en, so switching back to English
        # really reverts everything.
        self._refresh_library()
        self.canvasView.retranslate_items()
        self.inspectorPanel.refresh()
        translate_widget(self)
        qtb = getattr(self, "_quick_toolbar", None)
        if qtb is not None:
            qtb.setWindowTitle(t("Quick Tools"))
            for act in qtb.actions():
                orig = act.property("origText_en")
                if orig:
                    act.setText(t(str(orig)))
                orig_tip = act.property("origTip_en")
                if orig_tip:
                    act.setToolTip(t(str(orig_tip)))
        self._refresh_status_elision()
        # The floating overlay toolbar must reflow to fit longer Spanish text.
        # A plain adjustSize() reuses stale layout hints; reflow() invalidates
        # and resizes so buttons are never clipped.
        toolbar = getattr(self.canvasView, "_toolbar", None)
        if toolbar is not None:
            toolbar.reflow()
        runs = getattr(self, "runsPanel", None)
        if runs is not None:
            runs.refresh()
        self._refresh_terminal_badge_text()
        self._update_title()
        self._apply_available_updates(self._available_updates)

    def _on_extensions_changed(self) -> None:
        from lynceus.plugins.theme import theme_manager
        from lynceus.ui.settings_keys import THEME_DEFAULT, THEME_KEY
        from lynceus.ui.theming import apply_theme

        locale_manager.mark_dirty()
        if locale_manager.language not in locale_manager.available():
            self._set_language("en")
        theme_manager.mark_dirty()
        if theme_manager.theme not in theme_manager.available():
            QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(
                THEME_KEY, THEME_DEFAULT
            )
            apply_theme(THEME_DEFAULT)
        self._refresh_library()
        self.canvasView.refresh_node_availability()
        self._recompute_available_updates()

    # ---------- View menu actions ----------

    def _connect_view_actions(self) -> None:
        reset_action = getattr(self, "actionReset_View", None)
        if reset_action is not None:
            reset_action.setShortcut(QKeySequence("Ctrl+0"))
            reset_action.triggered.connect(self.canvasView.reset_view)

        zoom_action = getattr(self, "actionZoom100", None) or getattr(
            self, "actionZoom_100", None
        )
        if zoom_action is None:
            view_menu = getattr(self, "viewMenu", None)
            self.actionZoom100 = QAction("Zoom 100%", self)
            self.actionZoom100.setShortcut(QKeySequence("Ctrl+1"))
            if view_menu is not None:
                view_menu.addAction(self.actionZoom100)
            zoom_action = self.actionZoom100
        else:
            zoom_action.setShortcut(QKeySequence("Ctrl+1"))
        zoom_action.triggered.connect(self.canvasView.set_zoom_100)

    # ---------- Edit menu (fleet operations) ----------

    def _install_edit_menu(self) -> None:
        """Insert the Edit menu between File and View.

        Actions carry no ``setShortcut``: the canvas owns the keyboard
        shortcuts (window-scoped, guarded while editing text), so a single
        binding stays authoritative and text fields keep their clipboard.
        """
        menubar = self.menuBar()
        edit = QMenu(t("Edit"), self)
        edit.menuAction().setProperty("origText_en", "Edit")

        self.actionUndo = edit.addAction(t("Undo"))
        self.actionUndo.setProperty("origText_en", "Undo")
        self.actionUndo.triggered.connect(self.canvasView.undo)
        self.actionRedo = edit.addAction(t("Redo"))
        self.actionRedo.setProperty("origText_en", "Redo")
        self.actionRedo.triggered.connect(self.canvasView.redo)
        self.canvasView.history_changed.connect(self._on_history_changed)
        self.canvasView.history_applied.connect(self._refresh_dirty_from_document)
        self._on_history_changed(
            self.canvasView.can_undo(), self.canvasView.can_redo()
        )
        edit.addSeparator()

        cut = edit.addAction(t("Cut"))
        cut.setProperty("origText_en", "Cut")
        cut.triggered.connect(self.canvasView.cut_selection)
        copy = edit.addAction(t("Copy"))
        copy.setProperty("origText_en", "Copy")
        copy.triggered.connect(self.canvasView.copy_selection)
        paste = edit.addAction(t("Paste"))
        paste.setProperty("origText_en", "Paste")
        paste.triggered.connect(self.canvasView.paste)
        edit.addSeparator()
        duplicate = edit.addAction(t("Duplicate"))
        duplicate.setProperty("origText_en", "Duplicate")
        duplicate.triggered.connect(self.canvasView.duplicate)
        select_all = edit.addAction(t("Select All"))
        select_all.setProperty("origText_en", "Select All")
        select_all.triggered.connect(self.canvasView.select_all)
        self.actionAutoLayout = edit.addAction(t("Auto-Layout"))
        self.actionAutoLayout.setProperty("origText_en", "Auto-Layout")
        self.actionAutoLayout.triggered.connect(self.canvasView.auto_layout)
        edit.addSeparator()
        delete = edit.addAction(t("Delete"))
        delete.setProperty("origText_en", "Delete")
        delete.triggered.connect(self.canvasView.delete_selected)

        view_menu = getattr(self, "viewMenu", None)
        if view_menu is not None:
            menubar.insertMenu(view_menu.menuAction(), edit)
        else:
            menubar.addMenu(edit)

    def _on_inspector_bulk_action(self, action: str) -> None:
        """Batch buttons from the multi-selection Inspector panel."""
        if action == "delete":
            self.canvasView.delete_selected()

    def _on_history_changed(self, can_undo: bool, can_redo: bool) -> None:
        self.actionUndo.setEnabled(can_undo)
        self.actionRedo.setEnabled(can_redo)

    # ---------- project (state and File menu actions) ----------

    def _init_project_state(self) -> None:
        self._project_path: str | None = None
        self._template_name: str | None = None
        self._dirty = False
        self._saved_snapshot = self.canvasView.document_snapshot()
        self._recent_paths = self._load_recent()
        self._recent_menu: QMenu | None = None
        self.canvasView.graph_changed.connect(self._on_graph_changed)
        self._update_title()

    def _connect_project_actions(self) -> None:
        new_action = getattr(self, "actionNew_Project", None)
        if new_action is not None:
            new_action.setShortcut(QKeySequence("Ctrl+N"))
            new_action.triggered.connect(self.new_project)

        open_action = getattr(self, "actionOpen_File", None)
        if open_action is not None:
            open_action.setShortcut(QKeySequence("Ctrl+O"))
            open_action.triggered.connect(self.open_project)

        save_action = getattr(self, "actionSave", None)
        if save_action is not None:
            save_action.setShortcut(QKeySequence("Ctrl+S"))
            save_action.triggered.connect(self.save_project)

        save_as_action = getattr(self, "actionSave_As", None)
        if save_as_action is not None:
            save_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
            save_as_action.triggered.connect(self.save_project_as)

        copy_action = getattr(self, "actionSave_a_Copy", None)
        if copy_action is not None:
            copy_action.triggered.connect(self.save_project_copy)

        exit_action = getattr(self, "actionExit", None)
        if exit_action is not None:
            exit_action.setShortcut(QKeySequence("Ctrl+Q"))
            exit_action.triggered.connect(self.close)

        self._install_recent_menu()

    def _install_recent_menu(self) -> None:
        file_menu = getattr(self, "fileMenu", None)
        if file_menu is None:
            return
        self._recent_menu = QMenu("Open Recent", file_menu)
        self._recent_menu.menuAction().setProperty("origText_en", "Open Recent")
        before = getattr(self, "actionSave", None)
        if before is not None:
            file_menu.insertMenu(before, self._recent_menu)
        else:
            file_menu.addMenu(self._recent_menu)
        self._rebuild_recent_menu()

    def _install_extensions_menu(self, menubar=None) -> None:
        """Dedicated top-level Extensions menu between Tools and Help."""
        if menubar is None:
            menubar = getattr(self, "menubar", None)
        if menubar is None:
            return
        ext_menu = QMenu(t("Extensions"), menubar)
        ext_menu.menuAction().setProperty("origText_en", "Extensions")

        manage_act = QAction(t("Manage Extensions..."), self)
        manage_act.setProperty("origText_en", "Manage Extensions...")
        manage_act.triggered.connect(lambda: self.show_extensions_dialog(0))
        ext_menu.addAction(manage_act)

        catalog_act = QAction(t("Online Catalog..."), self)
        catalog_act.setProperty("origText_en", "Online Catalog...")
        catalog_act.triggered.connect(lambda: self.show_extensions_dialog(1))
        ext_menu.addAction(catalog_act)

        check_act = QAction(t("Check for Updates"), self)
        check_act.setProperty("origText_en", "Check for Updates")
        check_act.triggered.connect(
            lambda: self.check_extension_updates(manual=True)
        )
        ext_menu.addAction(check_act)

        ext_menu.addSeparator()

        folder_act = QAction(t("Open Extensions Folder"), self)
        folder_act.setProperty("origText_en", "Open Extensions Folder")
        folder_act.triggered.connect(self._open_extensions_folder)
        ext_menu.addAction(folder_act)

        menubar.addMenu(ext_menu)
        self._extensions_menu = ext_menu
        self._catalog_action = catalog_act

    def _open_extensions_folder(self) -> None:
        from lynceus.ui.runs_panel import open_in_file_explorer

        ext_dir = manager.extensions_dir
        ext_dir.mkdir(parents=True, exist_ok=True)
        open_in_file_explorer(ext_dir)

    def _install_template_actions(self) -> None:
        file_menu = getattr(self, "fileMenu", None)
        if file_menu is None:
            return
        new_from = QAction(t("New From Template..."), self)
        new_from.setProperty("origText_en", "New From Template...")
        new_from.triggered.connect(self.new_from_template)
        save_tpl = QAction(t("Save as Template..."), self)
        save_tpl.setProperty("origText_en", "Save as Template...")
        save_tpl.triggered.connect(self.save_as_template)
        before = getattr(self, "actionExit", None)
        if before is not None:
            file_menu.insertAction(before, new_from)
            file_menu.insertAction(before, save_tpl)
        else:
            file_menu.addAction(new_from)
            file_menu.addAction(save_tpl)

    def _install_preview_action(self) -> None:
        file_menu = getattr(self, "fileMenu", None)
        if file_menu is None:
            return
        action = QAction(t("Open Preview..."), self)
        action.setProperty("origText_en", "Open Preview...")
        action.setShortcut(QKeySequence("Ctrl+Shift+O"))
        action.triggered.connect(self.open_preview_file)
        before = getattr(self, "actionExit", None)
        if before is not None:
            file_menu.insertAction(before, action)
        else:
            file_menu.addAction(action)

    def open_preview_file(self) -> None:
        """Open a floating preview for any supported file (bridge mode).

        No pipeline runs, no session is created, and nothing is copied: the
        file is visualized in place through its canonical viewer.
        """
        from lynceus.ui.outputs_model import viewer_for_path

        preview_filter = (
            "Point Cloud (*.las *.laz);;Raster (*.tif *.tiff *.vrt);;"
            "Vector (*.gpkg *.shp *.geojson);;Table (*.csv *.txt);;"
            "JSON (*.json);;All Files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(
            self, t("Open Preview"), "", preview_filter
        )
        if not path:
            return
        if viewer_for_path(path) is None:
            self._on_status_message(
                t("Cannot preview '{name}': no viewer for this file type").format(
                    name=Path(path).name
                ),
                "warning",
            )
            return
        self.outputDock.products.open_external_file(path, t("External file"))

    def new_from_template(self) -> None:
        if self.canvasView.is_run_active():
            show_info(
                self, t("Run in progress"),
                t("Cancel or wait for the current run before opening a template."),
            )
            return
        if not self._confirm_discard():
            return
        infos = templates_io.list_templates()
        if not [i for i in infos if getattr(i, "loadable", i.valid)]:
            show_info(
                self,
                t("New From Template"),
                t(
                    "No templates yet. Build a workflow and save it with "
                    "File > Save as Template."
                ),
            )
            return
        dlg = TemplatePickerDialog(infos, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        selected = dlg.selected()
        if selected is not None:
            self._open_path(selected.path, from_template=True)

    def save_as_template(self) -> bool:
        suggested = ""
        if self._project_path:
            suggested = Path(self._project_path).stem
        elif self._template_name:
            suggested = self._template_name
        dlg = TemplateMetaDialog(suggested, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        meta = dlg.meta()
        doc = templates_io.build_template_doc(
            self.canvasView.serialize_graph(), meta
        )
        dest = (
            templates_io.save_target_dir()
            / templates_io.template_file_name(meta["name"])
        )
        if dest.exists():
            if not ask_yes_no(
                self,
                t("Save as Template"),
                t("A template with this name already exists. Overwrite it?"),
            ):
                return False
        try:
            project_io.save_project(dest, doc)
        except OSError as exc:
            show_critical(
                self,
                t("Save as Template"),
                t("Could not save template: {exc}").format(exc=exc),
            )
            return False
        self._on_status_message(t("Template saved: ") + dest.name, "info")
        return True
    def _install_tools_menu(self) -> None:
        menubar = getattr(self, "menubar", None)
        if menubar is None:
            return
        tools_menu = QMenu(t("Tools"), menubar)
        tools_menu.menuAction().setProperty("origText_en", "Tools")
        explore_menu = QMenu(t("Explore & Edit"), tools_menu)
        explore_menu.menuAction().setProperty("origText_en", "Explore & Edit")
        map_2d_act = QAction(t("Open 2D Layered Map Viewer..."), self)
        map_2d_act.setProperty("origText_en", "Open 2D Layered Map Viewer...")
        map_2d_act.triggered.connect(self._open_standalone_map_2d)
        explore_menu.addAction(map_2d_act)
        pc_3d_act = QAction(t("Open 3D Point Cloud Viewer..."), self)
        pc_3d_act.setProperty("origText_en", "Open 3D Point Cloud Viewer...")
        pc_3d_act.triggered.connect(self._open_standalone_point_cloud_3d)
        explore_menu.addAction(pc_3d_act)
        draw_poly_act = QAction(t("Draw Polygons (Export GeoPackage)..."), self)
        draw_poly_act.setProperty("origText_en", "Draw Polygons (Export GeoPackage)...")
        draw_poly_act.triggered.connect(self._open_standalone_draw_polygons)
        explore_menu.addAction(draw_poly_act)
        inspect_pc_act = QAction(t("Inspect Point Cloud (QA/QC)..."), self)
        inspect_pc_act.setProperty("origText_en", "Inspect Point Cloud (QA/QC)...")
        inspect_pc_act.triggered.connect(self._open_standalone_cloud_inspector)
        explore_menu.addAction(inspect_pc_act)
        tools_menu.addMenu(explore_menu)
        tools_menu.addSeparator()
        prefs = QAction(t("Preferences..."), self)
        prefs.setProperty("origText_en", "Preferences...")
        prefs.triggered.connect(self.show_preferences)
        tools_menu.addAction(prefs)
        ai_act = QAction(t("AI Assistant Settings..."), self)
        ai_act.setProperty("origText_en", "AI Assistant Settings...")
        ai_act.triggered.connect(self._open_ai_settings)
        tools_menu.addAction(ai_act)
        menubar.addMenu(tools_menu)
        self._install_extensions_menu(menubar)
        self._install_help_menu(menubar)
        self._install_quick_toolbar()

    def _install_quick_toolbar(self) -> None:
        """Install a single compact, theme-aware icon strip for daily actions."""
        from PySide6.QtWidgets import QToolBar

        from lynceus.ui.icons import (
            ICON_FOLDER,
            ICON_GRID,
            ICON_LAYERS,
            ICON_LAYOUT,
            ICON_PLUS,
            ICON_SLIDERS,
            bind_themed_icon,
        )

        if getattr(self, "_quick_toolbar", None) is not None:
            return
        tb = QToolBar(t("Quick Tools"), self)
        tb.setObjectName("quickToolsBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setIconSize(QSize(15, 15))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb.setStyleSheet(
            "QToolBar#quickToolsBar { spacing: 4px; padding: 2px 8px; border-bottom: 1px solid rgba(128,128,128,40); }"
            "QToolBar#quickToolsBar QToolButton { padding: 3px 7px; border-radius: 4px; }"
        )

        def _add(label: str, tip: str, icon_svg: str, handler) -> None:
            act = QAction(t(label), self)
            act.setProperty("origText_en", label)
            act.setProperty("origTip_en", tip)
            act.setToolTip(t(tip))
            bind_themed_icon(act, icon_svg, 15)
            act.triggered.connect(handler)
            tb.addAction(act)

        _add("New", "New Blank Canvas", ICON_PLUS, self.new_project)
        _add("Open", "Open Project...", ICON_FOLDER, self.open_project)
        _add("Save", "Save Project", ICON_LAYOUT, self.save_project)
        tb.addSeparator()
        _add("3D Cloud", "Open 3D Point Cloud Viewer (Classify / Crop / Measure)", ICON_GRID, self._open_standalone_point_cloud_3d)
        _add("Inspector", "Inspect Point Cloud (QA/QC)", ICON_SLIDERS, self._open_standalone_cloud_inspector)
        _add("2D Map", "Open 2D Layered Map Viewer", ICON_LAYERS, self._open_standalone_map_2d)
        _add("Polygons", "Draw Polygons (Export GeoPackage)", ICON_LAYOUT, self._open_standalone_draw_polygons)
        tb.addSeparator()
        _add("Preferences", "Open Preferences", ICON_SLIDERS, self.show_preferences)

        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self._quick_toolbar = tb

    def _keep_standalone_viewer(self, window) -> None:
        viewers = getattr(self, "_standalone_viewers", None)
        if viewers is None:
            viewers = []
            self._standalone_viewers = viewers
        self._standalone_viewers = [w for w in viewers if w.isVisible()] + [window]

    def _open_standalone_map_2d(self) -> None:
        from lynceus.ui.outputs_panel import OutputProduct
        from lynceus.ui.preview_window import show_preview
        from lynceus.ui.viewers.map_2d import Map2DViewer

        files, _ = QFileDialog.getOpenFileNames(
            self,
            t("Open 2D Layers (optional)"),
            "",
            "Geospatial (*.tif *.tiff *.vrt *.gpkg);;All files (*)",
        )
        viewer = Map2DViewer()
        for idx, path in enumerate(files):
            ext = Path(path).suffix.lower()
            kind = "vector" if ext == ".gpkg" else "raster"
            viewer.add_product(
                OutputProduct(
                    iid=f"standalone:{idx}",
                    node_name=Path(path).stem,
                    name=Path(path).name,
                    viewer=kind,
                    path=path,
                )
            )
        if files:
            viewer.fit_all()
        window = show_preview(viewer)
        self._keep_standalone_viewer(window)

    def _open_standalone_cloud_inspector(self) -> None:
        from lynceus.ui.cloud_inspector_dialog import run_cloud_inspector_dialog
        from lynceus.ui.preview_window import show_preview
        from lynceus.ui.viewers.point_cloud_3d import PointCloud3DViewer

        path = run_cloud_inspector_dialog(self)
        if not path:
            return
        viewer = PointCloud3DViewer("point_cloud", edit_mode=True)
        viewer.set_product_title(t("Point Cloud 3D"), Path(path).name)
        viewer.set_payload({"file": path})
        window = show_preview(viewer)
        self._keep_standalone_viewer(window)

    def _open_standalone_point_cloud_3d(self) -> None:
        from lynceus.ui.preview_window import show_preview
        from lynceus.ui.viewers.point_cloud_3d import PointCloud3DViewer

        path, _ = QFileDialog.getOpenFileName(
            self,
            t("Open Point Cloud"),
            "",
            "LAS/LAZ (*.las *.laz);;All files (*)",
        )
        if not path:
            return
        viewer = PointCloud3DViewer("point_cloud", edit_mode=True)
        viewer.set_product_title(t("Point Cloud 3D"), Path(path).name)
        viewer.set_payload({"file": path})
        window = show_preview(viewer)
        self._keep_standalone_viewer(window)

    def _open_standalone_draw_polygons(self) -> None:
        from PySide6.QtWidgets import QDialog

        from lynceus.nodes.vector.draw_polygons import (
            empty_feature_collection,
            feature_area_m2,
            normalize_feature_collection,
            resolve_target_crs,
        )
        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog

        dlg = PolygonMapDialog(
            features_geojson=empty_feature_collection(),
            basemap="satellite",
            basemap_date="",
            target_crs="auto",
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        fc = normalize_feature_collection(dlg.result_geojson())
        features = fc.get("features") or []
        if not features:
            return
        dest, _ = QFileDialog.getSaveFileName(
            self,
            t("Export Polygons as GeoPackage"),
            "polygons.gpkg",
            "GeoPackage (*.gpkg)",
        )
        if not dest:
            return
        if not dest.lower().endswith(".gpkg"):
            dest += ".gpkg"
        try:
            import geopandas as gpd
            from shapely.geometry import shape

            rows = []
            for idx, feat in enumerate(features, start=1):
                geom = shape(feat["geometry"])
                if geom.is_empty:
                    continue
                area_m2 = feature_area_m2(feat)
                props = feat.get("properties") or {}
                rows.append(
                    {
                        "label": str(props.get("label") or f"polygon_{idx}"),
                        "area_m2": round(area_m2, 2),
                        "area_ha": round(area_m2 / 10_000.0, 4),
                        "geometry": geom,
                    }
                )
            if not rows:
                show_critical(
                    self,
                    t("Export Polygons"),
                    t("All drawn polygons were empty."),
                )
                return
            gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
            target_crs = resolve_target_crs(fc, dlg.selected_crs())
            if target_crs.upper() != "EPSG:4326":
                gdf = gdf.to_crs(target_crs)
            gdf.to_file(dest, driver="GPKG", layer="drawn_polygons")
            self._on_status_message(
                t("Polygons exported: ") + Path(dest).name, "info"
            )
        except Exception as exc:
            show_critical(
                self,
                t("Export Polygons"),
                t("Could not export polygons: {exc}").format(exc=exc),
            )

    def _install_ai_tab(self) -> None:
        """Mount Inspector + optional AI Assistant as tabs in the top-right dock."""
        import weakref

        from lynceus.ui.icons import _disconnect_quiet
        from lynceus.ui.theming import theme_changed

        splitter = getattr(self, "rightSplitter", None)
        inspector = getattr(self, "inspectorPanel", None)
        if splitter is None or inspector is None:
            return
        idx = splitter.indexOf(inspector)
        if idx < 0:
            return
        tabs = QTabWidget()
        tabs.setObjectName("rightInspectorTabs")
        tabs.setDocumentMode(True)
        tabs.setMovable(False)
        tabs.setIconSize(QSize(13, 13))
        tab_bar = tabs.tabBar()
        tab_bar.setExpanding(True)
        tab_bar.setDrawBase(False)
        tab_bar.setElideMode(Qt.TextElideMode.ElideRight)
        tab_bar.setCursor(Qt.CursorShape.PointingHandCursor)

        self._ai_panel = AIAssistantPanel(self, tabs)
        splitter.replaceWidget(idx, tabs)
        tabs.addTab(inspector, t("Inspector"))
        tabs.addTab(self._ai_panel, t("AI Assistant"))
        tabs.setProperty("origTab0_en", "Inspector")
        tabs.setProperty("origTab1_en", "AI Assistant")
        self.rightTabs = tabs

        self._refresh_right_tab_icons()
        tabs.currentChanged.connect(lambda _idx: self._refresh_right_tab_icons())
        mw_ref = weakref.ref(self)

        def _on_theme(_tid: str = "") -> None:
            mw = mw_ref()
            if mw is None:
                _disconnect_quiet(theme_changed, _on_theme)
                return
            try:
                mw._refresh_right_tab_icons()
            except RuntimeError:
                _disconnect_quiet(theme_changed, _on_theme)

        theme_changed.connect(_on_theme)
        tabs.destroyed.connect(
            lambda _obj=None: _disconnect_quiet(theme_changed, _on_theme)
        )

    def _refresh_right_tab_icons(self) -> None:
        from lynceus.ui.branding import THEME_COLORS
        from lynceus.ui.icons import ICON_SLIDERS, ICON_SPARKLES, svg_icon

        tabs = getattr(self, "rightTabs", None)
        if tabs is None or tabs.count() < 2:
            return
        active = tabs.currentIndex()
        tabs.setTabIcon(
            0,
            svg_icon(
                ICON_SLIDERS,
                THEME_COLORS["text"] if active == 0 else THEME_COLORS["muted"],
                13,
            ),
        )
        tabs.setTabIcon(
            1,
            svg_icon(
                ICON_SPARKLES,
                THEME_COLORS["text"] if active == 1 else THEME_COLORS["muted"],
                13,
            ),
        )

    def _open_ai_settings(self) -> None:
        dlg = AISettingsDialog(self)
        if dlg.exec():
            panel = getattr(self, "_ai_panel", None)
            if panel is not None:
                panel._refresh_badge()
                tabs = getattr(self, "rightTabs", None)
                if tabs is not None:
                    tabs.setCurrentWidget(panel)

    def _install_help_menu(self, menubar) -> None:
        """Help menu: outbound links to the website, docs and trackers."""
        from lynceus import links

        help_menu = QMenu(t("Help"), menubar)
        help_menu.menuAction().setProperty("origText_en", "Help")
        for label, url in (
            ("Get Extensions", links.EXTENSIONS_REPO_URL),
            ("Report Issue", links.ISSUES_URL),
        ):
            action = QAction(t(label), self)
            action.setProperty("origText_en", label)
            action.triggered.connect(
                lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u))
            )
            help_menu.addAction(action)
        help_menu.addSeparator()
        about_action = QAction(t("About LynceusScan..."), self)
        about_action.setProperty("origText_en", "About LynceusScan...")
        about_action.triggered.connect(lambda: self.show_preferences("About"))
        help_menu.addAction(about_action)
        menubar.addMenu(help_menu)

    def _install_menu_logo(self) -> None:
        """Brand button at the left of the menubar: opens the website."""
        from lynceus import links
        from lynceus.ui.theming import theme_changed

        menubar = getattr(self, "menubar", None)
        if menubar is None:
            return
        logo = QToolButton(menubar)
        logo.setObjectName("menuLogo")
        logo.setIconSize(QSize(22, 22))
        logo.setFixedSize(28, 28)
        logo.setCursor(Qt.CursorShape.PointingHandCursor)
        logo.setToolTip(t("Repository"))
        logo.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(links.CORE_REPO_URL))
        )
        menubar.setCornerWidget(logo, Qt.Corner.TopLeftCorner)
        self._menu_logo = logo
        self._refresh_menu_logo()
        theme_changed.connect(self._on_theme_changed_logo)

    def _on_theme_changed_logo(self, _theme_id: str) -> None:
        """Retint the menubar logo with the new theme text color."""
        self._refresh_menu_logo()

    def _refresh_menu_logo(self) -> None:
        from PySide6.QtGui import QColor, QIcon

        from lynceus.ui.branding import (
            ICON_SQUARE_SVG,
            THEME_COLORS,
            render_svg,
            tint_pixmap,
        )

        logo = getattr(self, "_menu_logo", None)
        if logo is None:
            return
        pixmap = render_svg(ICON_SQUARE_SVG, 44)
        if pixmap.isNull():
            return
        logo.setIcon(
            QIcon(tint_pixmap(pixmap, QColor(THEME_COLORS["text"])))
        )

    def show_preferences(self, section: str | None = None) -> None:
        from lynceus.ui.fonts import saved_size
        from lynceus.ui.preferences_dialog import PreferencesDialog
        from lynceus.ui.settings_keys import (
            FONT_FAMILY_DEFAULT,
            FONT_FAMILY_KEY,
            THEME_DEFAULT,
            THEME_KEY,
        )

        baseline = {
            "language": str(
                QSettings(SETTINGS_ORG, SETTINGS_APP).value("language", "en")
                or "en"
            ),
            "theme": str(
                QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                    THEME_KEY, THEME_DEFAULT
                )
                or THEME_DEFAULT
            ).lower(),
            "font": str(
                QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                    FONT_FAMILY_KEY, FONT_FAMILY_DEFAULT
                )
                or FONT_FAMILY_DEFAULT
            ),
            "font_size": saved_size(),
        }
        dialog = PreferencesDialog(
            self, on_apply=lambda: self._apply_prefs_changes(baseline)
        )
        if section:
            dialog.select_section(section)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._apply_prefs_changes(baseline)

    def _apply_prefs_changes(self, baseline: dict) -> None:
        """Apply language/theme/font deltas vs `baseline` (Ok/Apply share)."""
        from lynceus.ui.fonts import apply_font, saved_size
        from lynceus.ui.settings_keys import (
            FONT_FAMILY_DEFAULT,
            FONT_FAMILY_KEY,
            THEME_DEFAULT,
            THEME_KEY,
        )
        from lynceus.ui.theming import apply_theme

        current_language = str(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value("language", "en")
            or "en"
        )
        if current_language != baseline["language"]:
            self._set_language(current_language)
            baseline["language"] = locale_manager.language
        current_theme = str(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                THEME_KEY, THEME_DEFAULT
            )
            or THEME_DEFAULT
        ).lower()
        if current_theme != baseline["theme"]:
            apply_theme(current_theme)
            from lynceus.plugins.theme import theme_manager

            baseline["theme"] = theme_manager.theme
        current_font = str(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                FONT_FAMILY_KEY, FONT_FAMILY_DEFAULT
            )
            or FONT_FAMILY_DEFAULT
        )
        current_size = saved_size()
        if (
            current_font != baseline["font"]
            or current_size != baseline["font_size"]
        ):
            # The stylesheet carries the size: rebuild it even when only
            # the size moved (the family path alone leaves QSS sizes stale).
            baseline["font"] = apply_font(current_font)
            apply_theme()
            baseline["font_size"] = current_size

    def show_extensions_dialog(self, initial_tab: int = 0) -> None:
        ExtensionsDialog(
            self._store,
            parent=self,
            on_extensions_changed=self._on_extensions_changed,
            active_check=lambda: self.canvasView.is_run_active(),
            initial_tab=initial_tab,
            preloaded_catalog=self._last_catalog_entries,
        ).show()

    def _maybe_check_extension_updates(self) -> None:
        """Silent background update check at startup when extensions exist."""
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        from lynceus.plugins.catalog import installed_extension_versions

        if not installed_extension_versions(manager.extensions_dir):
            return
        self.check_extension_updates(manual=False)

    def check_extension_updates(self, manual: bool = False) -> None:
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        if manual:
            self._on_status_message(
                t("Checking for extension updates..."), "info"
            )
        worker = _UpdateCheckWorker(manual=manual, parent=self)
        self._update_worker = worker
        worker.check_done.connect(
            self._on_update_check_done, Qt.ConnectionType.QueuedConnection
        )
        worker.check_failed.connect(
            self._on_update_check_failed, Qt.ConnectionType.QueuedConnection
        )
        worker.finished.connect(
            self._on_update_worker_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.start()

    @Slot(bool, object)
    def _on_update_check_done(self, manual: bool, entries: object) -> None:
        from lynceus.plugins.catalog import (
            find_available_updates,
            installed_extension_versions,
        )

        catalog_list = list(entries) if isinstance(entries, list) else []
        self._last_catalog_entries = catalog_list
        installed = installed_extension_versions(manager.extensions_dir)
        updates = find_available_updates(catalog_list, installed)
        self._apply_available_updates(updates)
        if manual:
            if updates:
                self._on_status_message(
                    t("{n} extension update(s) available").format(
                        n=len(updates)
                    ),
                    "info",
                )
            else:
                self._on_status_message(
                    t("All extensions are up to date"), "info"
                )

    @Slot(bool, str)
    def _on_update_check_failed(self, manual: bool, message: str) -> None:
        _logger.debug("Extension update check failed: %s", message)
        if manual:
            self._on_status_message(
                f"{t('Could not check for updates')}: {message}", "warning"
            )

    @Slot()
    def _on_update_worker_finished(self) -> None:
        sender = self.sender()
        if self._update_worker is sender:
            self._update_worker = None
        if sender is not None:
            sender.deleteLater()

    def _recompute_available_updates(self) -> None:
        if self._last_catalog_entries is None:
            return
        from lynceus.plugins.catalog import (
            find_available_updates,
            installed_extension_versions,
        )

        installed = installed_extension_versions(manager.extensions_dir)
        updates = find_available_updates(self._last_catalog_entries, installed)
        self._apply_available_updates(updates)

    def _apply_available_updates(self, updates: list) -> None:
        self._available_updates = list(updates)
        count = len(self._available_updates)

        badge = getattr(self, "_updates_badge", None)
        if badge is not None:
            if count > 0:
                badge.setText(f"{t('Updates')} ({count})")
                lines = [
                    f"{e.name} \u2192 v{e.version}"
                    for e in self._available_updates
                ]
                badge.setToolTip("\n".join(lines))
                badge.setVisible(True)
            else:
                badge.setVisible(False)
                badge.setText("")
                badge.setToolTip("")
            badge.adjustSize()
            container = badge.parentWidget()
            if container is not None:
                container.adjustSize()
                container.updateGeometry()
                menubar = getattr(self, "menubar", None)
                if menubar is not None:
                    menubar.setCornerWidget(
                        container, Qt.Corner.TopRightCorner
                    )
                    menubar.updateGeometry()

        ext_menu = getattr(self, "_extensions_menu", None)
        if ext_menu is not None:
            ext_menu.setTitle(
                f"{t('Extensions')} ({count})" if count else t("Extensions")
            )

        catalog_act = getattr(self, "_catalog_action", None)
        if catalog_act is not None:
            catalog_act.setText(
                f"{t('Online Catalog...')} ({count})"
                if count
                else t("Online Catalog...")
            )

    def _on_graph_changed(self) -> None:
        self._set_dirty(True)

    def _refresh_dirty_from_document(self) -> None:
        """Dirty by comparison with the last saved snapshot (item 9).

        Re-computed after undo/redo: reversing back to the saved state clears
        the asterisk; any other real mutation keeps it set (cheap path).
        """
        self._set_dirty(
            self.canvasView.document_snapshot() != self._saved_snapshot
        )

    def _set_dirty(self, dirty: bool) -> None:
        if self._dirty == dirty:
            return
        self._dirty = dirty
        self._update_title()

    def _update_title(self) -> None:
        title = "LynceusScan"
        if self._project_path:
            stem = Path(self._project_path).stem
            title += f" - {stem}"
            badge_text = Path(self._project_path).name
            badge_tip = self._project_path
            untitled = False
        elif self._template_name:
            title += f" - {self._template_name} ({t('template')})"
            badge_text = f"{self._template_name} ({t('template')})"
            badge_tip = t("Unsaved project created from a template")
            untitled = True
        else:
            badge_text = t("Untitled")
            badge_tip = t("Unsaved project — use File → Save to name it")
            untitled = True
        if self._dirty:
            title += "*"
        if hasattr(self, "canvasView") and self.canvasView is not None:
            self.canvasView.project_path = self._project_path or ""
            self.canvasView.project_name = (
                Path(self._project_path).stem
                if self._project_path
                else (self._template_name or "")
            )
            badge_text += "  •"
        self.setWindowTitle(title)

        badge = getattr(self, "_project_badge", None)
        if badge is not None:
            elided = QFontMetrics(badge.font()).elidedText(
                badge_text, Qt.TextElideMode.ElideMiddle, 420
            )
            badge.setText(elided)
            badge.setToolTip(badge_tip)
            if badge.property("untitled") != untitled or badge.property("unsaved") != self._dirty:
                badge.setProperty("untitled", untitled)
                badge.setProperty("unsaved", self._dirty)
                badge.style().unpolish(badge)
                badge.style().polish(badge)
            badge.adjustSize()
            container = badge.parentWidget()
            if container is not None:
                container.adjustSize()
                container.updateGeometry()
                menubar = getattr(self, "menubar", None)
                if menubar is not None:
                    menubar.setCornerWidget(
                        container, Qt.Corner.TopRightCorner
                    )
                    menubar.updateGeometry()

    def new_project(self) -> None:
        if self.canvasView.is_run_active():
            show_info(
                self, t("Run in progress"),
                t("Cancel or wait for the current run before starting a new project."),
            )
            return
        if not self._confirm_discard():
            return
        self.canvasView.clear_graph()
        self.canvasView.clear_history()
        self._project_path = None
        self._template_name = None
        self._sync_session_root()
        self._saved_snapshot = self.canvasView.document_snapshot()
        self._set_dirty(False)

    def open_project(self) -> None:
        if self.canvasView.is_run_active():
            show_info(
                self, t("Run in progress"),
                t("Cancel or wait for the current run before opening a project."),
            )
            return
        if not self._confirm_discard():
            return
        start_dir = (
            str(Path(self._project_path).parent)
            if self._project_path
            else self._last_project_dir()
        )
        path, _ = QFileDialog.getOpenFileName(
            self, t("Open Project"), start_dir, project_io.FILE_FILTER
        )
        if path:
            self._open_path(path)

    def _open_path(self, path: str, from_template: bool = False) -> None:
        try:
            data = project_io.load_project(path)
            missing = project_io.validate_nodes(data)
        except project_io.ProjectError as exc:
            show_critical(self, t("Open Project"), str(exc))
            return
        if missing:
            show_info(
                self,
                t("Open Project"),
                t(
                    "The project contains node(s) whose extension is missing "
                    "or disabled:\n  {names}\n\nThey were kept but won't run "
                    "until you enable or re-import the extension, or remove "
                    "the node(s)."
                ).format(names=", ".join(missing)),
            )
        open_warnings: list[str] = []
        template_missing: list[str] = []
        if from_template:
            # Item 45: a template on a different machine may reference files
            # that do not exist here. Keep the surviving paths; empty the
            # vanished ones so the nodes open clean, and report them in one
            # non-blocking notice.
            try:
                _existing, template_missing = templates_io.partition_template_files(
                    data
                )
            except Exception as exc:  # best-effort: open with original refs
                open_warnings.append(
                    t("Skipped template file check: {exc}").format(exc=exc)
                )
                template_missing = []
            else:
                if template_missing:
                    try:
                        templates_io.strip_missing_files(
                            data, set(template_missing)
                        )
                    except Exception as exc:  # best-effort, same as above
                        open_warnings.append(
                            t("Skipped template file check: {exc}").format(
                                exc=exc
                            )
                        )
                        template_missing = []
        # Atomic open: snapshot the live canvas first. If the restore blows
        # up on input the validator did not catch, the user keeps their
        # current work and gets an error instead of a cleared canvas + crash.
        previous = self.canvasView.serialize_graph()
        try:
            warnings = self.canvasView.restore_graph(data)
        except Exception as exc:
            try:
                self.canvasView.restore_graph(previous)
            except Exception:
                self.canvasView.clear_graph()
            show_critical(
                self,
                t("Open Project"),
                t("Could not open project: {exc}").format(exc=exc),
            )
            return
        if from_template:
            # Untitled copy: the template file itself is never overwritten;
            # the first save prompts Save As.
            self._project_path = None
            self._template_name = templates_io.template_metadata(
                data, Path(path)
            )["name"]
        else:
            self._project_path = str(Path(path).resolve())
            self._template_name = None
            self._add_recent(self._project_path)
        self._sync_session_root()
        self._saved_snapshot = self.canvasView.document_snapshot()
        self.canvasView.clear_history()
        self._set_dirty(False)
        all_warnings = open_warnings + warnings
        if all_warnings:
            self._on_status_message(
                " | ".join(t(w) for w in all_warnings), "warning"
            )
        if from_template and template_missing:
            names = ", ".join(Path(p).name for p in template_missing)
            self.canvasView.post_notice(
                t(
                    "Template references {n} file(s) not found on this "
                    "machine: {names} — set them again in their nodes"
                ).format(n=len(template_missing), names=names),
                "warning",
            )

    def save_project(self) -> bool:
        if not self._project_path:
            return self.save_project_as()
        if not self._write_project(self._project_path):
            return False
        self._saved_snapshot = self.canvasView.document_snapshot()
        self._set_dirty(False)
        self._add_recent(self._project_path)
        return True

    def save_project_as(self) -> bool:
        suggested = self._project_path or str(
            Path(self._last_project_dir())
            / (
                templates_io.template_file_name(self._template_name)
                if self._template_name
                else "project.lynx"
            )
        )
        path, _ = QFileDialog.getSaveFileName(
            self, t("Save Project As"), suggested, project_io.FILE_FILTER
        )
        if not path:
            return False
        if not self._write_project(path):
            return False
        self._project_path = str(Path(path).resolve())
        self._template_name = None
        self._sync_session_root()
        self._saved_snapshot = self.canvasView.document_snapshot()
        self._set_dirty(False)
        self._add_recent(self._project_path)
        return True

    def save_project_copy(self) -> bool:
        suggested = self._project_path or str(
            Path(self._last_project_dir()) / "project.lynx"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, t("Save a Copy"), suggested, project_io.FILE_FILTER
        )
        if not path:
            return False
        ok = self._write_project(path)
        if ok:
            self._add_recent(str(Path(path).resolve()))
        return ok

    def _write_project(self, path: str) -> bool:
        data = self.canvasView.serialize_graph()
        data["name"] = Path(path).stem
        try:
            project_io.save_project(path, data)
        except OSError as exc:
            show_critical(
                self,
                t("Save Project"),
                t("Could not save project: {exc}").format(exc=exc),
            )
            return False
        return True

    def _confirm_discard(self) -> bool:
        """True if we can continue (no changes, saved or discarded)."""
        if not self._dirty:
            return True
        ret = ask_save_discard_cancel(
            self,
            t("Unsaved Changes"),
            t("The project has unsaved changes. Save them?"),
        )
        if ret == QMessageBox.StandardButton.Save:
            return self.save_project()
        return ret == QMessageBox.StandardButton.Discard

    def closeEvent(self, event) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        bridge = getattr(self, "_live_bridge", None)
        if bridge is not None:
            bridge.stop()
        pipeline = getattr(getattr(self, "canvasView", None), "_pipeline", None)
        if pipeline is not None and hasattr(pipeline, "shutdown"):
            pipeline.shutdown(timeout=5.0)
        runs = getattr(self, "runsPanel", None)
        shutdown = getattr(runs, "shutdown", None)
        if callable(shutdown):
            shutdown()
        terminal = getattr(self, "terminalPanel", None)
        if terminal is not None:
            if terminal.isVisible():
                self._save_terminal_height()
            terminal.shutdown()
        worker = getattr(self, "_update_worker", None)
        if worker is not None and worker.isRunning():
            worker.wait(500)
        self._save_splitter_states()
        super().closeEvent(event)

    # ---------- project: sessions by folder ----------

    def _sync_session_root(self) -> None:
        if self._project_path:
            slug = project_io.session_dir_name(Path(self._project_path).stem)
            self.canvasView.session_root = default_output_root() / slug
        elif self._template_name:
            # Template runs group under the template name (untitled copies
            # would otherwise pile up in _default_project/).
            slug = project_io.session_dir_name(self._template_name)
            self.canvasView.session_root = default_output_root() / slug
        else:
            self.canvasView.session_root = None
        runs = getattr(self, "runsPanel", None)
        if runs is not None:
            runs.set_session_root(self.canvasView.session_root)

    # ---------- project: recent files ----------

    def _last_project_dir(self) -> str:
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        last = settings.value("last_project_dir", "", type=str)
        return last if last and Path(last).is_dir() else ""

    def _load_recent(self) -> list[str]:
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        paths = settings.value(RECENT_KEY, []) or []
        if isinstance(paths, str):
            paths = [paths]
        return [p for p in paths if isinstance(p, str)]

    def _save_recent(self) -> None:
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        settings.setValue(RECENT_KEY, self._recent_paths)

    def _recent_limit(self) -> int:
        try:
            limit = int(
                QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                    RECENT_LIMIT_KEY, RECENT_LIMIT_DEFAULT
                )
            )
        except (TypeError, ValueError):
            limit = RECENT_LIMIT_DEFAULT
        return min(50, max(1, limit))

    def _add_recent(self, path: str) -> None:
        norm = str(Path(path).resolve())
        parent = str(Path(norm).parent)
        QSettings(SETTINGS_ORG, SETTINGS_APP).setValue("last_project_dir", parent)
        rest = [p for p in self._recent_paths if p.lower() != norm.lower()]
        self._recent_paths = ([norm] + rest)[: self._recent_limit()]
        self._save_recent()
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        if self._recent_menu is None:
            return
        self._recent_menu.clear()
        self._recent_menu.menuAction().setProperty("origText_en", "Open Recent")
        for path in self._recent_paths:
            exists = Path(path).exists()
            label = f"{Path(path).stem}  ({Path(path).parent})"
            action = self._recent_menu.addAction(label)
            if not exists:
                action.setText(f"{label} - missing")
            action.setEnabled(exists)
            action.triggered.connect(lambda _=False, p=path: self._open_recent(p))
        self._recent_menu.addSeparator()
        clear = self._recent_menu.addAction(t("Clear List"))
        clear.setProperty("origText_en", "Clear List")
        clear.triggered.connect(self._clear_recent)

    def _clear_recent(self) -> None:
        self._recent_paths = []
        self._save_recent()
        self._rebuild_recent_menu()

    def _open_recent(self, path: str) -> None:
        if not self._confirm_discard():
            return
        self._open_path(path)

    # ---------- window buttons ----------

    def _maybe_init_right_splitter(self, retries: int = 8) -> None:
        """Split inspector/outputs 50/50 once, when the layout is real.

        setGeometry() does not lay out synchronously: reading the splitter
        height too early yields the small pre-maximize value and the floors
        below would eat the whole panel. So this validates against the
        available screen height and retries (120 ms, capped) until the
        window is truly maximized. A user drag also marks it done.
        """
        if self._right_split_init_done:
            return
        splitter = getattr(self, "rightSplitter", None)
        if splitter is None or splitter.count() < 2:
            return
        total = splitter.height()
        try:
            avail = self.screen().availableGeometry().height()
        except (AttributeError, RuntimeError):
            avail = 0
        if total <= 0 or (avail > 0 and total < avail - 150):
            if retries > 0:
                QTimer.singleShot(
                    120,
                    lambda: self._maybe_init_right_splitter(retries - 1),
                )
            return
        outputs_h = max(260, total // 2)
        inspector_h = total - outputs_h
        if inspector_h < 220 and total > 480:
            inspector_h = 220
            outputs_h = total - inspector_h
        splitter.setSizes([inspector_h, outputs_h])
        self._right_split_init_done = True

    def _install_window_controls(self) -> None:
        container = QWidget(self.menubar)
        container.setObjectName("windowControls")
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._updates_badge = QToolButton(container)
        self._updates_badge.setObjectName("updatesBadge")
        self._updates_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self._updates_badge.setVisible(False)
        self._updates_badge.clicked.connect(
            lambda: self.show_extensions_dialog(1)
        )

        self._project_badge = QLabel(container)
        self._project_badge.setObjectName("projectTitleBadge")
        self._project_badge.setMaximumWidth(460)
        self._project_badge.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignCenter
        )

        self.btn_minimize = QToolButton(container)
        self.btn_minimize.setObjectName("btnMinimize")
        self.btn_minimize.setText("\u2013")
        self.btn_minimize.setFixedSize(32, 26)
        self.btn_minimize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_minimize.clicked.connect(self.showMinimized)

        self.btn_maximize = QToolButton(container)
        self.btn_maximize.setObjectName("btnMaximize")
        self.btn_maximize.setFixedSize(32, 26)
        self.btn_maximize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_maximize.clicked.connect(self._toggle_maximize)

        self.btn_close = QToolButton(container)
        self.btn_close.setObjectName("btnClose")
        self.btn_close.setText("\u2715")
        self.btn_close.setFixedSize(32, 26)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.close)

        layout.addWidget(self._updates_badge)
        layout.addWidget(self._project_badge)
        layout.addWidget(self.btn_minimize)
        layout.addWidget(self.btn_maximize)
        layout.addWidget(self.btn_close)

        self.menubar.setCornerWidget(container, Qt.Corner.TopRightCorner)
        self._update_maximize_glyph()
        self._update_title()

    def _toggle_maximize(self) -> None:
        if self._window_maximized:
            self.restore_window()
        else:
            self.maximize_window()

    def maximize_window(self) -> None:
        self._normal_geometry = self.geometry()
        screen_geometry = self.screen().availableGeometry()
        self.setGeometry(screen_geometry)
        self._window_maximized = True
        self._update_maximize_glyph()
        self._maybe_init_right_splitter()

    def restore_window(self) -> None:
        if self._normal_geometry is not None and self._normal_geometry.isValid():
            self.setGeometry(self._normal_geometry)
        self._window_maximized = False
        self._update_maximize_glyph()

    def _update_maximize_glyph(self) -> None:
        self.btn_maximize.setText(
            "\u2750" if self._window_maximized else "\u25a1"
        )

    def changeEvent(self, event) -> None:
        if (
            event.type() == QEvent.Type.WindowStateChange
            and hasattr(self, "btn_maximize")
        ):
            self._update_maximize_glyph()
        super().changeEvent(event)

    # ---------- edge-resize cursor tracking ----------

    def _enable_edge_tracking(self) -> None:
        for widget in (
            self,
            self.menubar,
            self.centralwidget,
            self.statusbar,
            self.nodesPanel,
            self.canvasPanel,
        ):
            widget.setMouseTracking(True)

    # ---------- metrics display ----------

    _COLOR_NORMAL = "#6ec87a"
    _COLOR_WARN = "#d4a94e"
    _COLOR_CRIT = "#d46a6a"
    _COLOR_IDLE = "#8a93a6"
    _KIND_COLORS = {
        "info": "#7aa8d4",
        "action": "#d4a94e",
        "warning": "#d4a94e",
        "success": "#6ec87a",
        "error": "#d46a6a",
    }
    # Transient kinds only replace a message with equal-or-lower priority, so
    # warnings/errors stay visible instead of being covered by the final
    # "Pipeline finished" success message.
    _KIND_PRIORITY = {
        "idle": 0,
        "info": 1,
        "action": 1,
        "success": 1,
        "warning": 2,
        "error": 3,
    }

    def _init_status_dot(self) -> None:
        """Persistent dot in the status bar corner plus a message label
        colored by category.

        The label yields to the metric segments: it keeps the full text
        but only shows what fits (elided), so a long message can never
        stretch the frameless window beyond the screen.
        """
        self._status_kind = "idle"
        self._run_active = False
        self._status_dot = QLabel("")
        self._status_dot.setFixedSize(10, 10)
        self._status_dot.setObjectName("statusDot")
        self._apply_dot_color(self._COLOR_IDLE)
        self._status_text = QLabel("")
        self._status_text.setObjectName("statusMessage")
        self._status_text.setStyleSheet(f"color: {self._COLOR_IDLE};")
        self._status_text.setVisible(False)
        self._status_text.setMinimumWidth(0)
        self._status_text.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self._status_full = ""
        self.statusbar.addWidget(self._status_dot)
        self.statusbar.addWidget(self._status_text)
        self.statusbar.installEventFilter(self)

    def _apply_dot_color(self, color: str) -> None:
        self._status_dot.setStyleSheet(
            f"background-color: {color}; border-radius: 5px; padding: 0px;"
        )

    def _on_status_message(self, message: str, kind: str = "info") -> None:
        # During an active run, keep live progress/action updates flowing in the
        # status bar even if a warning arrived (warnings persist in the tray).
        live_progress_override = (
            getattr(self, "_run_active", False)
            and kind in ("info", "action")
            and self._status_kind != "error"
        )
        priority = self._KIND_PRIORITY.get(kind, 1)
        if not live_progress_override and priority < self._KIND_PRIORITY.get(
            self._status_kind, 0
        ):
            return  # keep the higher-priority message visible
        self._status_kind = kind
        color = self._KIND_COLORS.get(kind, self._COLOR_IDLE)
        self._apply_dot_color(color)
        translated = t(message)
        if translated:
            # Stored as received (callers pre-translate, so a language
            # switch keeps the old text like before; only the width adapts).
            self._status_full = translated
            self._status_text.setToolTip(translated)
            self._status_text.setStyleSheet(f"color: {color};")
            self._status_text.setVisible(True)
            self._refresh_status_elision()
        else:
            self._status_full = ""
            self._status_text.setVisible(False)

    def _refresh_status_elision(self) -> None:
        """Show the status message elided to the label's current width."""
        if not self._status_text.isVisible() or not self._status_full:
            return
        available = max(50, self._status_text.width() - 4)
        self._status_text.setText(
            self._status_text.fontMetrics().elidedText(
                self._status_full, Qt.TextElideMode.ElideRight, available
            )
        )

    def _init_runs_panel(self) -> None:
        """Configures the session browser on the bottom-left panel."""
        runs = getattr(self, "runsPanel", None)
        if runs is None:
            return
        runs.set_active_check(
            lambda p: self.canvasView._pipeline is not None
            and self.canvasView._pipeline.session_dir == p
            and self.canvasView._pipeline.state in ("running", "paused", "cancelling")
        )
        runs.set_run_active_check(self.canvasView.is_run_active)
        runs.set_session_root(self.canvasView.session_root)
        runs.session_deleted.connect(self._on_session_deleted)
        runs.session_preview_requested.connect(self._on_session_preview)
        self.canvasView.pipeline_finished.connect(runs.refresh)
        self.canvasView.pipeline_cancelled.connect(runs.refresh)

    def _on_session_deleted(self, path) -> None:
        """Clears the output panel ONLY if the deleted session is the one being
        displayed (the last run processed, session_dir)."""
        deleted = Path(path)
        project = self.outputDock.current_qgis_project()
        if project is not None and deleted in project.parents:
            self.outputDock.clear_outputs()
            return
        pipe = getattr(self.canvasView, "_pipeline", None)
        if pipe is not None and pipe.session_dir is not None:
            if Path(pipe.session_dir) == deleted:
                self.outputDock.clear_outputs()

    def _on_session_preview(self, path) -> None:
        """Load a past session's surviving products into the gallery.

        Bridge mode: read-only reconstruction (no run, no copies); swept or
        deleted files simply offer no preview via the ghost rule.
        """
        from lynceus.ui.outputs_model import products_from_session

        products = products_from_session(Path(path))
        if not products:
            self._on_status_message(
                t("No previewable products in this session"), "warning"
            )
            return
        self.outputDock.set_products(products)
        self.outputDock.set_qgis_project(Path(path) / "lynceus.qgz")

    def _on_node_preview(self, path: str, node_name: str) -> None:
        """Open a floating preview from a body double-click on a node.

        Bridge mode, same as File → Open Preview: the file is visualized in
        place with no run involved.
        """
        if not self.outputDock.products.open_external_file(path, node_name):
            self._on_status_message(
                t("Cannot preview '{name}': no viewer for this file type").format(
                    name=Path(path).name
                ),
                "warning",
            )

    def _init_metrics_display(self) -> None:
        self._seg_timer = self._create_segment()
        self._seg_ram = self._create_segment()
        self._seg_cpu = self._create_segment()
        self._seg_tasks = self._create_segment()
        self._seg_pool = self._create_segment()

        for seg in (
            self._seg_timer,
            self._seg_ram,
            self._seg_cpu,
            self._seg_tasks,
            self._seg_pool,
        ):
            self.statusbar.addPermanentWidget(seg)
            seg.setVisible(False)

        self._metrics_timer = QTimer(self)
        self._metrics_timer.setInterval(1000)
        self._metrics_timer.timeout.connect(self._update_metrics_display)

        self._metrics_start_time = 0.0
        self._tasks_done = 0
        self._tasks_total = 0

        self.canvasView.pipeline_started.connect(self._on_pipeline_started)
        self.canvasView.pipeline_finished.connect(self._on_pipeline_finished_metrics)
        self.canvasView.pipeline_cancelled.connect(self._on_pipeline_finished_metrics)
        self.canvasView.pipeline_progress.connect(self._on_pipeline_progress)

    def _create_segment(self) -> QLabel:
        label = QLabel("")
        label.setFont(QFont("Consolas", 8))
        label.setStyleSheet(f"color: {self._COLOR_IDLE}; padding: 0 6px;")
        return label

    def _set_segment(self, label: QLabel, text: str, color: str) -> None:
        label.setText(text)
        label.setStyleSheet(f"color: {color}; padding: 0 6px;")
        label.setVisible(bool(text.strip()))

    @staticmethod
    def _color_for_threshold(
        ratio: float,
        green: str = "#6ec87a",
        amber: str = "#d4a94e",
        red: str = "#d46a6a",
    ) -> str:
        if ratio >= 0.80:
            return red
        if ratio >= 0.60:
            return amber
        return green

    def _on_pipeline_started(self) -> None:
        self._run_active = True
        self._status_kind = "idle"
        self._metrics_start_time = _time.monotonic()
        self._tasks_done = 0
        self._tasks_total = 0
        self._seg_timer.setVisible(True)
        self._seg_ram.setVisible(True)
        self._seg_cpu.setVisible(True)
        self._metrics_timer.start()
        self._update_metrics_display()

    def _on_pipeline_finished_metrics(self, *args) -> None:
        self._run_active = False
        self._metrics_timer.stop()
        self._update_metrics_display(final=True)
        # Final segments stay visible until the next run resets them: hiding
        # them on a timer meant returning users found no trace of the run.

    def _on_pipeline_progress(self, done: int, total: int) -> None:
        self._tasks_done = done
        self._tasks_total = total

    def _update_metrics_display(self, final: bool = False) -> None:
        elapsed = (
            _time.monotonic() - self._metrics_start_time
            if self._metrics_start_time
            else 0
        )
        mins, secs = divmod(int(elapsed), 60)

        # --- Timer ---
        timer_color = self._COLOR_NORMAL if not final else self._COLOR_IDLE
        self._set_segment(self._seg_timer, f" {mins:02d}:{secs:02d} ", timer_color)

        # --- RAM ---
        from lynceus.processing.hardware import process_rss_mb, system_memory_bytes

        gui_mb = process_rss_mb()
        total_ram_mb = system_memory_bytes() / (1024 * 1024)

        if final:
            metrics = getattr(self.canvasView._pipeline, "last_metrics", {})
            peak = metrics.get("peak_memory_mb", gui_mb)
            ram_ratio = peak / total_ram_mb if total_ram_mb else 0.0
            self._set_segment(
                self._seg_ram, f" Peak {peak:.0f} MB ",
                self._color_for_threshold(ram_ratio),
            )
        else:
            ram_ratio = gui_mb / total_ram_mb if total_ram_mb else 0.0
            self._set_segment(
                self._seg_ram, f" RAM {gui_mb:.0f} MB ",
                self._color_for_threshold(ram_ratio),
            )

        # --- CPU (system) ---
        cpu_pct = psutil.cpu_percent(interval=None)
        self._set_segment(
            self._seg_cpu, f" CPU Sys {cpu_pct:.0f}% ",
            self._color_for_threshold(cpu_pct / 100.0),
        )

        # --- Tasks ---
        if self._tasks_total > 0:
            task_color = (
                self._COLOR_NORMAL
                if self._tasks_done >= self._tasks_total
                else self._COLOR_IDLE
            )
            self._set_segment(
                self._seg_tasks,
                f" {self._tasks_done}/{self._tasks_total} tasks ",
                task_color,
            )
        else:
            self._set_segment(self._seg_tasks, "", self._COLOR_IDLE)

        # --- Pool ---
        if final:
            metrics = getattr(self.canvasView._pipeline, "last_metrics", {})
            occ = metrics.get("occupancy", 0)
            self._set_segment(
                self._seg_pool, f" Pool {occ * 100:.0f}% ",
                self._color_for_threshold(occ),
            )
        else:
            self._set_segment(self._seg_pool, "", self._COLOR_IDLE)

    # ---------- Python Terminal (hidden until toggled) ----------

    def _init_terminal_panel(self) -> None:
        """Mount the hidden-by-default Python Terminal drawer and toggle button."""
        from lynceus.ui.terminal_panel import TerminalPanel
        from lynceus.ui.theming import theme_changed

        self._terminal_unread_errors = 0
        self.terminalPanel = TerminalPanel(self)
        self.terminalPanel.setVisible(False)
        self.terminalPanel.close_requested.connect(lambda: self.toggle_terminal(False))
        self.terminalPanel.unread_errors_changed.connect(
            self._on_terminal_unread_errors
        )

        layout = self.centralwidget.layout()
        if layout is not None and getattr(self, "splitter", None) is not None:
            workspace = QSplitter(Qt.Orientation.Vertical, self.centralwidget)
            workspace.setObjectName("workspaceSplitter")
            workspace.setChildrenCollapsible(False)
            layout.removeWidget(self.splitter)
            workspace.addWidget(self.splitter)
            workspace.addWidget(self.terminalPanel)
            workspace.setStretchFactor(0, 1)
            workspace.setStretchFactor(1, 0)
            layout.addWidget(workspace, 0, 0)
            self.workspaceSplitter = workspace
        else:
            self.workspaceSplitter = None

        self.btn_terminal = QToolButton(self)
        self.btn_terminal.setObjectName("btnTerminalToggle")
        self.btn_terminal.setCheckable(True)
        self.btn_terminal.setChecked(False)
        self.btn_terminal.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.btn_terminal.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_terminal.setText(t("Terminal"))
        self.btn_terminal.setProperty("origText_en", "Terminal")
        self.btn_terminal.setToolTip(t("Show or hide Python terminal"))
        self.btn_terminal.setProperty("origTip_en", "Show or hide Python terminal")
        self.btn_terminal.toggled.connect(self.toggle_terminal)
        self.statusbar.addPermanentWidget(self.btn_terminal)
        self._refresh_terminal_button_icon()
        theme_changed.connect(lambda _tid: self._refresh_terminal_button_icon())

        view_menu = getattr(self, "viewMenu", None)
        if view_menu is not None:
            view_menu.addSeparator()
            self.actionTerminal = QAction(t("Terminal"), self)
            self.actionTerminal.setProperty("origText_en", "Terminal")
            self.actionTerminal.setCheckable(True)
            self.actionTerminal.setChecked(False)
            self.actionTerminal.setShortcut(QKeySequence("Ctrl+`"))
            self.actionTerminal.toggled.connect(self.toggle_terminal)
            view_menu.addAction(self.actionTerminal)
        else:
            self.actionTerminal = None

    def _refresh_terminal_button_icon(self) -> None:
        from lynceus.ui.branding import THEME_COLORS
        from lynceus.ui.icons import ICON_TERMINAL, svg_icon

        btn = getattr(self, "btn_terminal", None)
        if btn is None:
            return
        btn.setIcon(svg_icon(ICON_TERMINAL, THEME_COLORS["text"], 14))
        btn.setIconSize(QSize(14, 14))

    def _refresh_terminal_badge_text(self) -> None:
        btn = getattr(self, "btn_terminal", None)
        if btn is None:
            return
        count = getattr(self, "_terminal_unread_errors", 0)
        label = t("Terminal")
        btn.setText(f"{label} ({count})" if count > 0 else label)

    def _set_terminal_error_badge(self, count: int) -> None:
        self._terminal_unread_errors = max(0, int(count))
        btn = getattr(self, "btn_terminal", None)
        if btn is None:
            return
        btn.setProperty(
            "hasErrors", "true" if self._terminal_unread_errors > 0 else "false"
        )
        style = btn.style()
        if style is not None:
            style.unpolish(btn)
            style.polish(btn)
        self._refresh_terminal_badge_text()
        self._update_title()
        self._apply_available_updates(self._available_updates)

    def _on_terminal_unread_errors(self, count: int) -> None:
        if not self.terminalPanel.isVisible():
            self._set_terminal_error_badge(count)

    def _apply_terminal_height(self) -> None:
        ws = getattr(self, "workspaceSplitter", None)
        if ws is None or ws.count() < 2:
            return
        total = ws.height()
        if total <= 0:
            total = max(400, self.centralwidget.height())
        try:
            saved = int(
                QSettings(SETTINGS_ORG, SETTINGS_APP).value(
                    TERMINAL_HEIGHT_KEY, TERMINAL_HEIGHT_DEFAULT
                )
            )
        except (TypeError, ValueError):
            saved = TERMINAL_HEIGHT_DEFAULT
        term_h = max(140, min(saved, max(240, total // 2)))
        ws.setSizes([max(200, total - term_h), term_h])

    def _save_terminal_height(self) -> None:
        ws = getattr(self, "workspaceSplitter", None)
        if ws is None or ws.count() < 2:
            return
        sizes = ws.sizes()
        if len(sizes) >= 2 and sizes[1] >= 100:
            QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(
                TERMINAL_HEIGHT_KEY, int(sizes[1])
            )

    def toggle_terminal(self, visible: bool | None = None) -> None:
        """Show or hide the Python Terminal panel cleanly."""
        if visible is None:
            visible = not self.terminalPanel.isVisible()
        visible = bool(visible)
        was_visible = self.terminalPanel.isVisible()
        if was_visible and not visible:
            self._save_terminal_height()
        self.terminalPanel.setVisible(visible)
        if visible:
            self._apply_terminal_height()
            self._set_terminal_error_badge(0)
        for ctrl in (self.btn_terminal, getattr(self, "actionTerminal", None)):
            if ctrl is not None:
                ctrl.blockSignals(True)
                ctrl.setChecked(visible)
                ctrl.blockSignals(False)

    # ---------- move window from menubar ----------

    def _menubar_item_at(self, pos: QPoint):
        for action in self.menubar.actions():
            if self.menubar.actionGeometry(action).contains(pos):
                return action
        return None

    # ---------- edge resize ----------

    def _edge_at(self, global_pos: QPoint) -> str | None:
        return edge_at_point(
            self.geometry(),
            global_pos,
            margin=RESIZE_MARGIN,
            global_coords=True,
        )

    def _update_cursor_for_edge(self, edge: str | None) -> None:
        update_edge_cursor(self, edge)

    def _apply_resize(self, global_pos: QPoint) -> None:
        apply_edge_resize(
            self,
            self._resize_geometry,
            self._resize_edge,
            self._resize_origin,
            global_pos,
            min_size=MIN_WINDOW_SIZE,
        )

    # ---------- global event filter ----------

    def eventFilter(self, obj, event) -> bool:
        if obj is getattr(self, "statusbar", None):
            if event.type() == QEvent.Type.Resize:
                self._refresh_status_elision()
            return super().eventFilter(obj, event)
        if not isinstance(obj, QWidget) or not self.isAncestorOf(obj):
            return super().eventFilter(obj, event)
        if not isinstance(event, QMouseEvent):
            return super().eventFilter(obj, event)

        etype = event.type()
        buttons = event.buttons()

        if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            if isinstance(obj, QAbstractButton):
                return super().eventFilter(obj, event)
            global_pos = event.globalPosition().toPoint()
            if not self._window_maximized:
                edge = self._edge_at(global_pos)
                if edge:
                    self._resize_edge = edge
                    self._resize_origin = global_pos
                    self._resize_geometry = self.geometry()
                    event.accept()
                    return True
                if obj is self.menubar:
                    if self._menubar_item_at(event.position().toPoint()) is None:
                        self._dragging_window = True
                        self._drag_offset = (
                            global_pos - self.frameGeometry().topLeft()
                        )
                        event.accept()
                        return True

        elif etype == QEvent.Type.MouseMove:
            global_pos = event.globalPosition().toPoint()
            if self._resize_edge and buttons & Qt.MouseButton.LeftButton:
                self._apply_resize(global_pos)
                event.accept()
                return True
            if self._dragging_window and buttons & Qt.MouseButton.LeftButton:
                self.move(global_pos - self._drag_offset)
                event.accept()
                return True
            if not self._window_maximized:
                self._update_cursor_for_edge(self._edge_at(global_pos))

        elif etype == QEvent.Type.MouseButtonDblClick:
            if (
                obj is self.menubar
                and self._menubar_item_at(event.position().toPoint()) is None
            ):
                self._toggle_maximize()
                event.accept()
                return True

        elif etype == QEvent.Type.MouseButtonRelease:
            self._dragging_window = False
            self._resize_edge = None

        return super().eventFilter(obj, event)
