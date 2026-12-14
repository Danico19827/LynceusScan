# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Run-session browser shown in the lower-left panel.

Lists run directories under ``default_output_root()`` and their contents. Users can open a
session, copy its path, refresh the tree, or delete a session. Discovery uses
the same rule as the controller: session directories start with a digit and
cache directories are excluded.
"""

from __future__ import annotations

import json as json
import logging
import os
import shutil as shutil
import stat as stat
import subprocess as subprocess
import sys as sys
import threading
from pathlib import Path
from collections.abc import Callable

from PySide6.QtCore import QObject, QProcess, QSettings, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressDialog,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lynceus.plugins.locale import t
from lynceus.processing.controller import resolve_output_root
from lynceus.ui.branding import THEME_COLORS
from lynceus.ui.dialogs import (
    ask_yes_no,
    show_critical,
    show_info,
    show_warning,
)
from lynceus.ui.icons import (
    ICON_BROOM,
    ICON_FOLDER,
    ICON_REFRESH,
    ICON_TRASH,
    svg_icon,
)
from lynceus.ui.theming import theme_changed
from lynceus.ui.runs_model import (
    _cache_size_label as _cache_size_label,
    _collect_sessions_in as _collect_sessions_in,
    _extract_source_names as _extract_source_names,
    _format_source_summary as _format_source_summary,
    _group_origins as _group_origins,
    _group_sessions_by as _group_sessions_by,
    _is_session_dir as _is_session_dir,
    _iter_cache_files as _iter_cache_files,
    _open_dir as _open_dir,
    _parse_meta_summary as _parse_meta_summary,
    _parse_quality_summary as _parse_quality_summary,
    _purge_cache_dirs as _purge_cache_dirs,
    _read_json_dict as _read_json_dict,
    _remove_session_dir as _remove_session_dir,
    _rmtree_onerror as _rmtree_onerror,
    _session_badge as _session_badge,
    _session_children as _session_children,
    _session_matches_category as _session_matches_category,
    _sessions_in as _sessions_in,
    _tiles_cache_dirs as _tiles_cache_dirs,
    _tiles_cache_size as _tiles_cache_size,
    open_in_file_explorer as open_in_file_explorer,
)
from lynceus.ui.settings_keys import (
    OUTPUT_ROOT_KEY,
    QGIS_EXECUTABLE_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
)

logger = logging.getLogger(__name__)


class _PanelSignals(QObject):
    """Queued signals from panel background workers (GUI thread only).

    Byte/count payloads travel as ``object``: Qt ``int`` is 32-bit and a
    tile cache easily exceeds it (68 GB observed in the wild).
    """

    cache_sized = Signal(int, object)
    purge_progress = Signal(int)
    purge_finished = Signal(int, object, object, bool)


class RunsPanel(QWidget):
    """Session tree with action header and context menu."""

    session_deleted = Signal(object)  # Path of the deleted session
    session_preview_requested = Signal(object)  # Session dir to browse in the gallery

    def __init__(
        self,
        parent: QWidget | None = None,
        active_check: Callable[[Path], bool] | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("runsPanel")
        self._active_check = active_check or (lambda _p: False)
        self._run_active_check: Callable[[], bool] = lambda: False
        self._signals = _PanelSignals(self)
        self._signals.cache_sized.connect(self._on_cache_size)
        self._signals.purge_progress.connect(self._on_purge_progress)
        self._signals.purge_finished.connect(self._on_purge_finished)
        self._cache_size_bytes: int | None = None
        self._cache_size_seq = 0
        self._size_stop = threading.Event()
        self._purge_stop = threading.Event()
        self._purge_dialog = None
        # Session rows whose file children are already materialized (item 41:
        # sessions list collapsed; files load once, on first expand).
        self._populated: set[str] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(4)

        layout.addWidget(self._build_header(), 0)

        controls = QHBoxLayout()
        controls.setContentsMargins(2, 0, 2, 0)
        controls.setSpacing(4)

        self._group_combo = QComboBox(self)
        self._group_combo.setToolTip(t("Group runs by"))
        for label, key in (
            ("Project", "project"),
            ("Source", "source"),
            ("Date", "date"),
        ):
            self._group_combo.addItem(t(label), key)
        saved_group = str(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value("runs_group_by", "project")
            or "project"
        )
        gidx = self._group_combo.findData(saved_group)
        self._group_combo.setCurrentIndex(gidx if gidx >= 0 else 0)
        self._group_combo.currentIndexChanged.connect(self._on_group_mode_changed)
        controls.addWidget(self._group_combo, 1)

        self._category_combo = QComboBox(self)
        self._category_combo.setToolTip(t("Filter by workflow or status"))
        for label, key in (
            ("All", "all"),
            ("Failed", "failed"),
            ("LiDAR", "lidar"),
            ("Raster", "raster"),
            ("ML", "ml"),
            ("Table", "table"),
            ("Vector", "vector"),
        ):
            self._category_combo.addItem(t(label), key)
        self._category_combo.currentIndexChanged.connect(lambda _i: self.refresh())
        controls.addWidget(self._category_combo, 1)
        layout.addLayout(controls)

        self._filter_edit = QLineEdit(self)
        self._filter_edit.setObjectName("viewerFilterEdit")
        self._filter_edit.setClearButtonEnabled(True)
        self._filter_edit.setPlaceholderText(t("Filter runs..."))
        self._filter_edit.setProperty("origPh_en", "Filter runs...")
        self._filter_edit.textChanged.connect(self._apply_run_filter)
        layout.addWidget(self._filter_edit, 0)

        self.tree = QTreeWidget(self)
        self.tree.setObjectName("runsTree")
        self.tree.setColumnCount(1)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setItemsExpandable(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setIndentation(12)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.itemExpanded.connect(self._on_item_expanded)
        self.tree.currentItemChanged.connect(
            lambda *_a: self._update_buttons_state()
        )
        layout.addWidget(self.tree, 1)

        self._empty_hint = QLabel(t("No runs yet"), self)
        self._empty_hint.setProperty("origText_en", "No runs yet")
        self._empty_hint.setObjectName("panelHint")
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setWordWrap(True)
        layout.addWidget(self._empty_hint, 1)
        self._update_empty_state()
        self._update_buttons_state()

    def _on_group_mode_changed(self, _index: int) -> None:
        mode = str(self._group_combo.currentData() or "project")
        QSettings(SETTINGS_ORG, SETTINGS_APP).setValue("runs_group_by", mode)
        self.refresh()

    def _apply_run_filter(self, text: str) -> None:
        needle = (text or "").strip().lower()

        def _filter_item(item: QTreeWidgetItem) -> bool:
            matched_self = not needle or needle in item.text(0).lower()
            child_match = False
            for idx in range(item.childCount()):
                if _filter_item(item.child(idx)):
                    child_match = True
            visible = matched_self or child_match
            item.setHidden(not visible)
            if needle and child_match:
                item.setExpanded(True)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            _filter_item(self.tree.topLevelItem(i))

    # ------------------------------------------------------------------
    # Header construction
    # ------------------------------------------------------------------

    @property
    def _always_root(self) -> Path:
        """Active output root (item 43): honors the Preferences setting.

        Reads the QSettings value live so a preference change applies on the
        next panel refresh without a reopen; falls back to the package
        default root when empty.
        """
        value = str(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value(OUTPUT_ROOT_KEY, "")
            or ""
        )
        return resolve_output_root(value)

    def _build_header(self) -> QFrame:
        frame = QFrame(self)
        frame.setObjectName("runsHeader")
        hlay = QHBoxLayout(frame)
        hlay.setContentsMargins(4, 2, 4, 2)
        hlay.setSpacing(2)

        title = QLabel(t("Runs"), frame)
        title.setObjectName("runsTitle")
        title.setProperty("origText_en", "Runs")
        hlay.addWidget(title)
        hlay.addStretch(1)

        self.btn_refresh = self._icon_button(ICON_REFRESH, "Refresh")
        self.btn_refresh.clicked.connect(self.refresh)

        self.btn_open = self._icon_button(
            ICON_FOLDER,
            "Open in File Explorer",
        )
        self.btn_open.clicked.connect(self._open_selected)

        self.btn_delete = self._icon_button(ICON_TRASH, "Delete")
        self.btn_delete.setObjectName("runsActionDelete")
        self.btn_delete.clicked.connect(self._delete_selected)

        self.btn_cache = self._icon_button(ICON_BROOM, "Clear tile cache")
        self.btn_cache.clicked.connect(self._clear_tile_cache)

        hlay.addWidget(self.btn_refresh)
        hlay.addWidget(self.btn_open)
        hlay.addWidget(self.btn_delete)
        hlay.addWidget(self.btn_cache)

        self._buttons = (
            self.btn_refresh, self.btn_open, self.btn_delete, self.btn_cache
        )
        theme_changed.connect(lambda _tid: self._refresh_header_icons())
        return frame

    def _refresh_header_icons(self) -> None:
        fg = THEME_COLORS["text"]
        for btn, icon_path in (
            (self.btn_refresh, ICON_REFRESH),
            (self.btn_open, ICON_FOLDER),
            (self.btn_delete, ICON_TRASH),
            (self.btn_cache, ICON_BROOM),
        ):
            btn.setIcon(svg_icon(icon_path, fg, 14))

    def _icon_button(self, icon_path: str, tooltip_key: str) -> QToolButton:
        """Create an icon-only button with a translatable tooltip."""
        btn = QToolButton(self)
        btn.setObjectName("runsAction")
        btn.setIcon(svg_icon(icon_path, THEME_COLORS["text"], 14))
        btn.setIconSize(QSize(14, 14))
        btn.setFixedSize(24, 24)
        btn.setAutoRaise(True)
        btn.setProperty("origTip_en", tooltip_key)
        btn.setToolTip(t(tooltip_key))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_session_root(self, session_root: Path | None) -> None:
        """Refresh sessions after a project root change."""
        self.refresh()

    def set_active_check(self, active_check: Callable[[Path], bool] | None) -> None:
        """Set the callback used to identify the active session."""
        self._active_check = active_check or (lambda _p: False)

    def set_run_active_check(self, check: Callable[[], bool] | None) -> None:
        """Set the callback reporting whether any pipeline run is active."""
        self._run_active_check = check or (lambda: False)

    def _collect_origins(self) -> dict[Path, list[Path]]:
        """Return ``{origin: [sessions]}`` for all runs below the output root.

        An origin directly contains sessions. Results are sorted newest first.
        """
        out = self._always_root
        out.mkdir(parents=True, exist_ok=True)
        origins: dict[Path, list[Path]] = {}
        self._collect_in(out, origins)
        return origins

    _group_origins = staticmethod(_group_origins)
    _session_badge = staticmethod(_session_badge)

    def _collect_in(
        self, directory: Path, origins: dict[Path, list[Path]]
    ) -> None:
        """Register each session under its containing directory."""
        _collect_sessions_in(directory, origins)

    def refresh(self) -> None:
        """Rebuild the session tree while preserving the current selection.

        Atomic: the collection runs fully before the tree is touched, so
        a failed collect keeps the previous tree instead of blanking the
        panel (which used to hide sessions that were still on disk).

        Layout is a nested ``output → project/source → sessions`` tree:
        sessions list collapsed in one line each (files load on expand);
        only the chain holding the newest session is expanded, down to the
        session row itself.
        """
        selected = self._selected_path()
        try:
            origins = self._collect_origins()
        except Exception as exc:
            logger.warning("Runs refresh skipped: %s", exc)
            return

        all_sessions: list[Path] = []
        seen_sessions: set[Path] = set()
        for sessions in origins.values():
            for s in sessions:
                if s not in seen_sessions:
                    seen_sessions.add(s)
                    all_sessions.append(s)

        category = str(self._category_combo.currentData() or "all")
        filtered_sessions = [
            s for s in all_sessions if _session_matches_category(s, category)
        ]
        mode = str(self._group_combo.currentData() or "project")
        buckets = _group_sessions_by(
            filtered_sessions,
            mode=mode,
            unsaved_label=t("Unsaved project"),
            no_source_label=t("No LiDAR source"),
        )

        newest: Path | None = None
        for _key, sessions in buckets:
            for session in sessions:
                if newest is None or session.name > newest.name:
                    newest = session

        self.tree.clear()
        self._populated.clear()
        root_label = self._always_root.name or str(self._always_root)
        total = len(filtered_sessions)
        root_item = QTreeWidgetItem(
            [f"{root_label}  [{t('Runs')}: {total}]"]
        )
        root_item.setData(0, Qt.ItemDataRole.UserRole, str(self._always_root))
        root_item.setData(0, Qt.ItemDataRole.ToolTipRole, str(self._always_root))
        root_item.setData(0, Qt.ItemDataRole.FontRole, self._bold_font())
        self.tree.addTopLevelItem(root_item)

        for key, sessions in buckets:
            group_item = QTreeWidgetItem([f"{key} ({len(sessions)})"])
            group_item.setData(0, Qt.ItemDataRole.UserRole, f"__group__:{mode}:{key}")
            group_item.setData(0, Qt.ItemDataRole.ToolTipRole, key)
            group_item.setData(0, Qt.ItemDataRole.FontRole, self._bold_font())
            root_item.addChild(group_item)
            for session in sessions:
                self._add_session(session, group_item)
            if newest is not None and newest in sessions:
                group_item.setExpanded(True)
        root_item.setExpanded(True)
        if self._filter_edit.text().strip():
            self._apply_run_filter(self._filter_edit.text())

        if selected is not None:
            self._populate_ancestor(selected)
            self._select_path(selected)
        self._update_empty_state()
        self._update_buttons_state()
        self._update_cache_button()

    def _expand_newest(self, root_item: QTreeWidgetItem, newest: Path | None) -> None:
        """Expand the chain holding the newest session, not the session row."""
        if newest is None:
            return
        target = str(newest)
        stack = [root_item]
        while stack:
            item = stack.pop()
            for index in range(item.childCount()):
                child = item.child(index)
                data = child.data(0, Qt.ItemDataRole.UserRole)
                if target == data:
                    continue  # the session itself stays collapsed
                if target.startswith(str(data) + os.sep):
                    child.setExpanded(True)
                    stack.append(child)

    def _bold_font(self):
        from PySide6.QtGui import QFont

        font = QFont(self.tree.font())
        font.setBold(True)
        return font

    def _add_session(self, session: Path, parent: QTreeWidgetItem) -> None:
        """One collapsed session row; file children load on first expand."""
        item = QTreeWidgetItem([self._session_badge(session)])
        item.setData(0, Qt.ItemDataRole.UserRole, str(session))
        item.setData(0, Qt.ItemDataRole.ToolTipRole, str(session))
        item.setToolTip(0, str(session))
        item.setChildIndicatorPolicy(
            QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator
        )
        parent.addChild(item)

    def _on_item_expanded(self, item: QTreeWidgetItem) -> None:
        # Only session rows lazy-load: group/source/root children are
        # eager, and populating them would duplicate their rows.
        val = item.data(0, Qt.ItemDataRole.UserRole)
        if not val:
            return
        path = Path(val)
        if _is_session_dir(path):
            self._populate_children(item, path)

    def _populate_children(
        self, item: QTreeWidgetItem, path: Path
    ) -> None:
        """Materialize one level of file children, once per refresh.

        Sessions list collapsed so refreshes stay proportional to the
        session count; expanding a session reads its single directory
        level on demand. Empty directories lose the expander arrow.
        """
        key = str(path)
        if key in self._populated:
            return
        self._populated.add(key)
        children = _session_children(path) if path.is_dir() else []
        for child in children:
            leaf = QTreeWidgetItem([child.name])
            leaf.setData(0, Qt.ItemDataRole.UserRole, str(child))
            leaf.setData(0, Qt.ItemDataRole.ToolTipRole, str(child))
            item.addChild(leaf)
        if not children:
            item.setChildIndicatorPolicy(
                QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator
            )

    def _populate_ancestor(self, target: Path) -> None:
        """Pre-load a session row holding the path being re-selected.

        After a refresh the file children are lazy; a previously selected
        file would otherwise not be found by ``_select_path``.
        """
        wanted = str(target)
        stack = [
            self.tree.topLevelItem(i)
            for i in range(self.tree.topLevelItemCount())
        ]
        while stack:
            item = stack.pop()
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if (
                data
                and wanted.startswith(str(data) + os.sep)
                and _is_session_dir(Path(data))
            ):
                self._populate_children(item, Path(data))
            for index in range(item.childCount()):
                stack.append(item.child(index))

    # ------------------------------------------------------------------
    # Header actions
    # ------------------------------------------------------------------

    def _selected_path(self) -> Path | None:
        item = self.tree.currentItem()
        if item is None:
            return None
        val = item.data(0, Qt.ItemDataRole.UserRole)
        return Path(val) if val else None

    def _open_selected(self) -> None:
        path = self._selected_path()
        if path is not None:
            _open_dir(path)

    def _deletable(self, path: Path | None) -> bool:
        """Sessions plus folders holding at least one session (never root)."""
        if path is None:
            return False
        try:
            if _is_session_dir(path):
                return True
            if path == self._always_root or not path.is_dir():
                return False
            return len(_sessions_in(path)) > 0
        except OSError:
            return False

    def _delete_selected(self) -> None:
        path = self._selected_path()
        if path is None:
            return
        if _is_session_dir(path):
            self._delete_session(path)
        elif path != self._always_root and path.is_dir():
            self._delete_folder(path)

    def _update_buttons_state(self) -> None:
        path = self._selected_path()
        self.btn_open.setEnabled(path is not None)
        self.btn_delete.setEnabled(self._deletable(path))

    def _update_cache_button(self) -> None:
        """Enable cache purge only when there is something to purge.

        Enablement is a cheap directory probe; the exact byte size
        arrives asynchronously (a full walk would freeze startup on
        hundred-thousand-file trees).
        """
        try:
            has_cache = bool(_tiles_cache_dirs(self._always_root))
        except Exception:
            has_cache = False
        self.btn_cache.setEnabled(has_cache)
        self._refresh_cache_size()

    def _refresh_cache_size(self) -> None:
        """Recompute the exact cache size off the GUI thread."""
        self._size_stop.set()
        self._size_stop = threading.Event()
        self._cache_size_seq += 1
        seq = self._cache_size_seq
        root = self._always_root
        stop = self._size_stop
        signals = self._signals

        def _work() -> None:
            try:
                size = _tiles_cache_size(root, stop.is_set)
            except Exception:
                return
            if not stop.is_set():
                signals.cache_sized.emit(seq, size)

        thread = threading.Thread(target=_work, daemon=True)
        thread.start()

    def _on_cache_size(self, seq: int, size: int) -> None:
        if seq == self._cache_size_seq:
            self._cache_size_bytes = size

    def shutdown(self) -> None:
        """Stop background workers (call on application exit)."""
        self._size_stop.set()
        self._purge_stop.set()
        dialog, self._purge_dialog = self._purge_dialog, None
        if dialog is not None:
            try:
                dialog.reject()
            except Exception:
                pass

    def _clear_tile_cache(self) -> None:
        """Purge every tile cache under the output root (loose + projects).

        Deleting sessions never touches the source-keyed tile cache, so a
        suspect cache (or disk-heavy legacy caches) needs this explicit
        action. Refused while a run is active: the tiler may be writing.
        Deletion runs on a worker thread with progress and cancel; the
        run starting mid-purge aborts it.
        """
        if self._run_active_check():
            show_info(
                self,
                t("Run in progress"),
                t("Wait for the current run to finish before clearing the cache."),
            )
            return
        size = self._cache_size_bytes
        if size is not None and size <= 0:
            return
        if size is None:
            ok = ask_yes_no(
                self,
                t("Clear tile cache"),
                t("Delete all cached tiles? "
                  "They will be rebuilt on the next run."),
            )
        else:
            ok = ask_yes_no(
                self,
                t("Clear tile cache"),
                t(
                    "Tile cache uses {size}. Delete all cached tiles? "
                    "They will be rebuilt on the next run."
                ).format(size=_cache_size_label(size)),
            )
        if not ok:
            return
        self._purge_stop.set()
        self._purge_stop = threading.Event()
        stop = self._purge_stop
        signals = self._signals
        root = self._always_root
        run_active = self._run_active_check
        dialog = QProgressDialog(
            t("Clear tile cache"), t("Cancel"), 0, 0, self
        )
        dialog.setWindowTitle(t("Clear tile cache"))
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(stop.set)
        self._purge_dialog = dialog

        def _work() -> None:
            errors, _files, _freed = _purge_cache_dirs(
                root, stop.is_set,
                lambda n: signals.purge_progress.emit(n),
                run_active,
            )
            cancelled = stop.is_set() or bool(run_active())
            signals.purge_finished.emit(errors, _files, _freed, cancelled)

        self.btn_cache.setEnabled(False)
        dialog.show()
        thread = threading.Thread(target=_work, daemon=True)
        thread.start()

    def _on_purge_progress(self, files: int) -> None:
        dialog = self._purge_dialog
        if dialog is not None:
            try:
                dialog.setLabelText(
                    t("Deleting cached tiles ({n} files)").format(n=f"{files:,}")
                )
            except Exception:
                pass

    def _on_purge_finished(
        self, errors: int, _files: int, _freed: int, cancelled: bool
    ) -> None:
        dialog, self._purge_dialog = self._purge_dialog, None
        if dialog is not None:
            try:
                dialog.close()
            except Exception:
                pass
        self.btn_cache.setEnabled(True)
        if cancelled:
            show_info(
                self,
                t("Run in progress"),
                t("Wait for the current run to finish before clearing the cache."),
            )
        elif errors:
            show_critical(
                self,
                t("Clear tile cache"),
                t("Could not delete tile cache"),
            )
        self.refresh()

    # ------------------------------------------------------------------
    # Context menu
    # ------------------------------------------------------------------

    def _open_qgis_project(self, session: Path) -> None:
        """Open an existing session project or build it on demand."""
        project = session / "lynceus.qgz"
        if not project.is_file():
            try:
                from lynceus.processing.qgis_project import build_qgis_project

                built = build_qgis_project(session)
            except Exception as exc:
                show_critical(
                    self,
                    t("QGIS Project"),
                    t("Could not create the QGIS project:\n{reason}").format(
                        reason=exc
                    ),
                )
                return
            if built is None:
                show_info(
                    self,
                    t("QGIS Project"),
                    t("This session has no GIS products to export."),
                )
                return
            project = built
        exe = str(
            QSettings(SETTINGS_ORG, SETTINGS_APP).value(QGIS_EXECUTABLE_KEY, "")
            or ""
        ).strip()
        if exe and Path(exe).is_file():
            res = QProcess.startDetached(exe, [str(project)])
            opened = bool(res[0] if isinstance(res, tuple) else res)
        else:
            opened = bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(project))))
        if opened:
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

    def _show_context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if not path:
            return
        menu = QMenu(self)

        act_open = QAction(t("Open in File Explorer"), menu)
        act_open.triggered.connect(lambda: _open_dir(Path(path)))
        menu.addAction(act_open)

        act_copy = QAction(t("Copy Path"), menu)
        act_copy.triggered.connect(lambda: self._copy_path(Path(path)))
        menu.addAction(act_copy)

        if path and _is_session_dir(Path(path)):
            act_preview = QAction(t("Preview products"), menu)
            act_preview.triggered.connect(
                lambda: self.session_preview_requested.emit(Path(path))
            )
            menu.addAction(act_preview)
            session_path = Path(path)
            project = session_path / "lynceus.qgz"
            if project.is_file():
                act_qgis = QAction(t("Open QGIS Project"), menu)
            else:
                act_qgis = QAction(t("Create QGIS Project"), menu)
            act_qgis.triggered.connect(
                lambda: self._open_qgis_project(session_path)
            )
            menu.addAction(act_qgis)
            menu.addSeparator()
            act_delete = QAction(t("Delete"), menu)
            act_delete.triggered.connect(lambda: self._delete_session(Path(path)))
            menu.addAction(act_delete)
        elif (
            path
            and Path(path) != self._always_root
            and Path(path).is_dir()
            and _sessions_in(Path(path))
        ):
            menu.addSeparator()
            act_delete = QAction(t("Delete"), menu)
            act_delete.triggered.connect(lambda: self._delete_folder(Path(path)))
            menu.addAction(act_delete)

        menu.addSeparator()
        act_refresh = QAction(t("Refresh"), menu)
        act_refresh.triggered.connect(self.refresh)
        menu.addAction(act_refresh)

        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _delete_folder(self, path: Path) -> None:
        """Delete a whole folder of runs after an explicit headcount confirm.

        Refused while any pipeline run is active (sessions inside may be
        written to). Emits one gallery-clear signal per removed session so
        previews never point at deleted products.
        """
        sessions = _sessions_in(path)
        if not sessions:
            return
        if self._run_active_check():
            show_info(
                self,
                t("Run in progress"),
                t("Wait for the current run to finish before deleting."),
            )
            return
        if not ask_yes_no(
            self,
            t("Delete"),
            t("Delete {n} runs in '{name}'? This cannot be undone.").format(
                n=len(sessions), name=path.name
            ),
        ):
            return
        try:
            _remove_session_dir(path)
        except OSError as exc:
            show_critical(
                self,
                t("Delete"),
                f"{t('Could not delete the run')}: {exc}",
            )
        else:
            for session in sessions:
                self.session_deleted.emit(session)
        self.refresh()

    def _delete_session(self, path: Path) -> None:
        if not _is_session_dir(path):
            return
        if self._active_check(path):
            show_info(
                self,
                t("Runs"),
                t("This run is currently being processed."),
            )
            return
        if not ask_yes_no(
            self,
            t("Delete"),
            t("Are you sure you want to delete this run?"),
        ):
            return
        try:
            _remove_session_dir(path)
        except OSError as exc:
            show_critical(
                self,
                t("Delete"),
                f"{t('Could not delete the run')}: {exc}",
            )
        else:
            self.session_deleted.emit(path)
        self.refresh()

    @staticmethod
    def _copy_path(path: Path) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(str(path))

    def _on_item_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        val = item.data(0, Qt.ItemDataRole.UserRole)
        if not val:
            return
        # setExpandsOnDoubleClick(False) prevents the double click from toggling
        # expansion; here it only opens the file explorer.
        _open_dir(Path(val))

    # ------------------------------------------------------------------
    # Selection and state helpers
    # ------------------------------------------------------------------

    def _select_path(self, target: Path) -> None:
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            self._select_descendant(top, target)

    def _select_descendant(self, item: QTreeWidgetItem, target: Path) -> bool:
        for i in range(item.childCount()):
            child = item.child(i)
            val = child.data(0, Qt.ItemDataRole.UserRole)
            if val and Path(val) == target:
                self.tree.setCurrentItem(child)
                self.tree.scrollToItem(child)
                self._update_buttons_state()
                return True
            if self._select_descendant(child, target):
                return True
        return False

    def _update_empty_state(self) -> None:
        has_items = self.tree.topLevelItemCount() > 0
        self.tree.setVisible(has_items)
        if not has_items:
            self._empty_hint.setText(t("No runs yet"))
        self._empty_hint.setVisible(not has_items)