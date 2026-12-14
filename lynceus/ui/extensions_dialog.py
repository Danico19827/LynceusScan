# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Extensions dialog (Qt UI).

Lists installed extensions - standalone node files and packs - with their
consent state (installed / EULA pending) resolved against the local
ConsentStore. From here the user can import new extensions (node .py,
.lxpkg or pack folder, including drag & drop), accept EULAs and open the
extension folder.

There is no licensing machinery: extensions are open (GPL inherited from
the core, see lynceus/plugins/terms.py) and the only gate is optional EULA
consent.

No Qt in the domain layer: this is a pure adapter, translating
plugins.store / plugins.registry / plugins.importer into widgets.
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable

from PySide6.QtCore import QThread, Qt, Signal, Slot
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from lynceus.plugins.catalog import (
    CatalogEntry,
    download_and_install,
    find_available_updates,
    is_newer_version,
    list_catalog,
    load_recorded_versions,
)
from lynceus.plugins.importer import (
    ExtensionImportError,
    import_extension,
    remove_node_file,
    remove_pack,
)
from lynceus.plugins.locale import t
from lynceus.plugins.manifest import DEFAULT_LICENSE, ExtensionManifest, ManifestError
from lynceus.plugins.registry import ast_meta, manager
from lynceus.plugins.store import (
    PACK_EULA_PENDING,
    PACK_INSTALLED,
    ConsentStore,
)
from lynceus.ui.dialogs import (
    ask_yes_no,
    show_critical,
    show_info,
    show_warning,
)
from lynceus.ui.widgets import CollapsibleSection

_GROUP_LABELS = {
    "node": "Nodes",
    "locale": "Languages",
    "theme": "Themes",
}


def _contributor_labels(raw) -> tuple[str, ...]:
    """Normalise contributors (list of str/dict or of Contributor) to labels."""
    if not raw:
        return ()
    labels: list[str] = []
    for item in raw:
        if hasattr(item, "label") and item.label:
            labels.append(item.label)
        elif isinstance(item, str) and item.strip():
            labels.append(item.strip())
        elif isinstance(item, dict) and item.get("name"):
            parts = [str(item["name"])]
            if item.get("role"):
                parts.append(str(item["role"]))
            if item.get("years"):
                parts.append(f"({item['years']})")
            labels.append(" · ".join(parts))
    return tuple(labels)


def _pack_meta(manifest) -> dict:
    """Unified optional-metadata dict from an ExtensionManifest."""
    info = manifest.info
    return {
        "description": manifest.description,
        "min_app_version": manifest.min_app_version,
        "contributors": _contributor_labels(info.contributors),
        "homepage": info.homepage,
        "repository": info.repository,
        "issues": info.issues,
        "documentation": info.documentation,
        "donate": info.donate,
        "changelog": info.changelog,
        "tags": tuple(info.tags),
        "compatibility": tuple(info.compatibility),
        "copyright": info.copyright,
    }


def _node_info_meta(info) -> dict:
    """Unified optional-metadata dict from a NodeInfo:
    description from the node, trust fields from the node/pack manifest."""
    return {
        "description": info.description,
        "contributors": _contributor_labels(getattr(info, "contributors", None)),
        "homepage": info.homepage,
        "repository": info.repository,
        "issues": info.issues,
        "documentation": info.documentation,
        "donate": info.donate,
        "changelog": info.changelog,
        "tags": tuple(getattr(info, "tags", ()) or ()),
        "compatibility": (),
        "copyright": info.copyright,
    }


def _ast_node_meta(raw: dict) -> dict:
    """Unified optional-metadata dict from raw AST NODE_* metadata."""
    contributors = raw.get("NODE_CONTRIBUTORS")
    if isinstance(contributors, dict):
        contributors = [contributors]
    return {
        "description": raw.get("NODE_DESCRIPTION", ""),
        "contributors": _contributor_labels(contributors),
        "homepage": raw.get("NODE_HOMEPAGE", ""),
        "repository": raw.get("NODE_REPOSITORY", ""),
        "issues": raw.get("NODE_ISSUES", ""),
        "documentation": raw.get("NODE_DOCUMENTATION", ""),
        "donate": raw.get("NODE_DONATE", ""),
        "changelog": raw.get("NODE_CHANGELOG", ""),
        "tags": tuple(raw.get("NODE_TAGS") or ()),
        "compatibility": (),
        "copyright": raw.get("NODE_COPYRIGHT", ""),
    }

_STATE_LABEL = {
    PACK_INSTALLED: "Installed",
    PACK_EULA_PENDING: "EULA pending",
}

_IMPORTABLE_SUFFIXES = (".py", ".lxpkg", ".lxext")


def block_reason(node_id: str, store: ConsentStore) -> str | None:
    """Pure (widget-free) consent check for one node id."""
    info = manager.node_info(node_id)
    if info is None or info.source == "builtin":
        return None  # built-in nodes need no consent
    try:
        if info.manifest is not None:
            return store.block_reason(info.manifest)
        return store.node_block_reason(node_id, info.eula)
    except Exception as exc:
        return f"Cannot check extension: {exc}"


def build_ui_gate(store: ConsentStore, parent: QWidget):
    """Gate usable from the GUI thread; may open the dialog to fix issues."""

    def gate(node_id: str):
        reason = block_reason(node_id, store)
        if reason is None:
            return True, None
        dlg = ExtensionsDialog(store, parent=parent)
        dlg.select_extension(node_id)
        dlg.exec()
        reason = block_reason(node_id, store)
        if reason is None:
            return True, None
        return False, reason

    return gate


def build_worker_gate(store: ConsentStore):
    """Gate for the pipeline worker thread (NO Qt objects, no dialogs)."""

    def gate(node_id: str) -> str | None:
        return block_reason(node_id, store)

    return gate


def _is_importable(path: Path) -> bool:
    if path.name == "manifest.json":
        return True
    if path.suffix.lower() in _IMPORTABLE_SUFFIXES:
        return True
    return path.is_dir() and (path / "manifest.json").exists()


# ---------------------------------------------------------------------------
# EULA view
# ---------------------------------------------------------------------------


class _EulaDialog(QDialog):
    def __init__(self, name: str, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{t('EULA')} — {name}")
        self.resize(560, 460)
        layout = QVBoxLayout(self)
        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setPlainText(text)
        layout.addWidget(self._text)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(t("Accept"))
        buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty(
            "origText_en", "Accept"
        )
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(t("Decline"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setProperty(
            "origText_en", "Decline"
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


# ---------------------------------------------------------------------------
# Background catalog worker (runs network I/O off the GUI thread)
# ---------------------------------------------------------------------------


class _CatalogWorker(QThread):
    """Run one blocking catalog callable on a worker thread.

    Emits ``(task_id, payload)`` back to a ``@Slot`` on the dialog (GUI thread)
    via ``QueuedConnection`` so widgets are never touched from a worker thread.
    """

    task_done = Signal(int, object)
    task_failed = Signal(int, str)

    def __init__(self, task_id: int, fn: Callable[[], object], parent=None):
        super().__init__(parent)
        self._task_id = task_id
        self._fn = fn

    def run(self) -> None:
        try:
            self.task_done.emit(self._task_id, self._fn())
        except Exception as exc:
            self.task_failed.emit(self._task_id, str(exc))


# ---------------------------------------------------------------------------
# Main dialog
# ---------------------------------------------------------------------------


class ExtensionsDialog(QDialog):
    def __init__(
        self,
        store: ConsentStore,
        parent=None,
        on_extensions_changed: Callable[[], None] | None = None,
        active_check: Callable[[], bool] | None = None,
        catalog_loader: Callable[[], list[CatalogEntry]] | None = None,
        catalog_installer: Callable[[CatalogEntry, Path], object] | None = None,
        initial_tab: int = 0,
        preloaded_catalog: list[CatalogEntry] | None = None,
    ):
        super().__init__(parent)
        self._store = store
        self._on_extensions_changed = on_extensions_changed
        self._active_check = active_check or (lambda: False)
        self._catalog_loader = catalog_loader or list_catalog
        self._catalog_installer = catalog_installer or (
            lambda entry, ext_dir: download_and_install(entry, ext_dir, force=True)
        )
        self._catalog_entries: list[CatalogEntry] = []
        self._catalog_loaded = False
        self._catalog_loading = False
        self._installing_ids: set[str] = set()
        self._update_queue: list[CatalogEntry] = []
        self._next_task_id = 0
        self._task_callbacks: dict[
            int, tuple[Callable[[object], None], Callable[[str], None]]
        ] = {}
        self._workers: dict[int, _CatalogWorker] = {}
        self._closing = False

        self.setWindowTitle(t("Extensions"))
        self.setProperty("origWinTitle_en", "Extensions")
        self.setModal(False)
        # One-shot dialog: destroyed on close so reopening never stacks
        # language_changed connections on dead instances.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setAcceptDrops(True)
        self.resize(760, 560)

        root = QVBoxLayout(self)

        self._tabs = QTabWidget()
        self._tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self._tabs, 1)

        # --- Tab 0: Installed ---
        installed_tab = QWidget()
        installed_lay = QVBoxLayout(installed_tab)
        installed_lay.setContentsMargins(6, 8, 6, 6)
        installed_lay.setSpacing(8)

        # search (name / author / id)
        self._search = QLineEdit()
        self._search.setClearButtonEnabled(True)
        self._search.setProperty("origPh_en", "Search extensions...")
        self._search.setPlaceholderText(t("Search extensions..."))
        self._search.textChanged.connect(self._apply_filter)
        installed_lay.addWidget(self._search)

        # extensions list (compact rows in a column)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._list_host = QWidget()
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.addStretch(1)
        self._scroll.setWidget(self._list_host)
        installed_lay.addWidget(self._scroll, 1)

        self._tabs.addTab(installed_tab, t("Installed"))

        # --- Tab 1: Online catalog (privacy-first: loads only on click) ---
        catalog_tab = QWidget()
        catalog_lay = QVBoxLayout(catalog_tab)
        catalog_lay.setContentsMargins(6, 8, 6, 6)
        catalog_lay.setSpacing(8)

        cat_bar = QHBoxLayout()
        cat_bar.setContentsMargins(0, 0, 0, 0)
        cat_bar.setSpacing(8)
        self._cat_search = QLineEdit()
        self._cat_search.setClearButtonEnabled(True)
        self._cat_search.setProperty("origPh_en", "Search online catalog...")
        self._cat_search.setPlaceholderText(t("Search online catalog..."))
        self._cat_search.textChanged.connect(self._apply_catalog_filter)
        cat_bar.addWidget(self._cat_search, 1)

        self._cat_update_all_btn = QPushButton(t("Update all"))
        self._cat_update_all_btn.setObjectName("catalogUpdateAllBtn")
        self._cat_update_all_btn.setVisible(False)
        self._cat_update_all_btn.clicked.connect(
            self._update_all_catalog_entries
        )
        cat_bar.addWidget(self._cat_update_all_btn)

        self._cat_refresh_btn = QPushButton(t("Refresh"))
        self._cat_refresh_btn.setProperty("origText_en", "Refresh")
        self._cat_refresh_btn.clicked.connect(self._load_catalog)
        cat_bar.addWidget(self._cat_refresh_btn)
        catalog_lay.addLayout(cat_bar)

        self._cat_status = QLabel(
            t("Connects only when you open or refresh this tab.")
        )
        self._cat_status.setObjectName("hintLabel")
        self._cat_status.setWordWrap(True)
        catalog_lay.addWidget(self._cat_status)

        self._cat_scroll = QScrollArea()
        self._cat_scroll.setWidgetResizable(True)
        self._cat_host = QWidget()
        self._cat_list_layout = QVBoxLayout(self._cat_host)
        self._cat_list_layout.setContentsMargins(0, 0, 0, 0)
        self._cat_list_layout.addStretch(1)
        self._cat_scroll.setWidget(self._cat_host)
        catalog_lay.addWidget(self._cat_scroll, 1)

        self._tabs.addTab(catalog_tab, t("Online catalog"))

        # --- bottom actions ---
        bottom = QHBoxLayout()
        import_btn = QPushButton(t("Import extension..."))
        import_btn.setProperty("origText_en", "Import extension...")
        import_btn.setToolTip(
            t("Import a node (.py) or a package (.lxpkg / .lxext)")
        )
        import_btn.setProperty(
            "origTip_en",
            "Import a node (.py) or a package (.lxpkg / .lxext)",
        )
        import_btn.clicked.connect(self._on_import_file)
        bottom.addWidget(import_btn)
        folder_btn = QPushButton(t("Import pack folder..."))
        folder_btn.setProperty("origText_en", "Import pack folder...")
        folder_btn.setToolTip(t("Import a folder containing a manifest.json"))
        folder_btn.setProperty(
            "origTip_en", "Import a folder containing a manifest.json"
        )
        folder_btn.clicked.connect(self._on_import_folder)
        bottom.addWidget(folder_btn)
        refresh_btn = QPushButton(t("Refresh"))
        refresh_btn.setProperty("origText_en", "Refresh")
        refresh_btn.clicked.connect(self._rebuild)
        bottom.addWidget(refresh_btn)
        bottom.addStretch(1)
        close_btn = QPushButton(t("Close"))
        close_btn.setProperty("origText_en", "Close")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

        from lynceus.ui.translate import language_changed

        language_changed.connect(self._on_language_changed)

        self._row_entries: dict[str, dict] = {}
        self._cat_row_map: dict[str, CatalogEntry] = {}
        self._rebuild()
        if preloaded_catalog is not None:
            self._catalog_entries = list(preloaded_catalog)
            self._catalog_loaded = True
            self._cat_status.setText(
                f"{len(self._catalog_entries)} {t('available')}  ·  "
                f"{t('Signed catalog verified')}"
            )
            self._rebuild_catalog()
        if initial_tab and 0 <= initial_tab < self._tabs.count():
            self._tabs.setCurrentIndex(initial_tab)

    def closeEvent(self, event) -> None:
        self._closing = True
        self._task_callbacks.clear()
        for worker in list(self._workers.values()):
            if worker.isRunning():
                worker.wait(500)
        super().closeEvent(event)

    def _on_language_changed(self, _code: str) -> None:
        """Re-render the open dialog in the new language.

        Rows rebuild with fresh t() (construction-time strings are always
        current); chrome follows via the translate pass on pinned sources.
        """
        from lynceus.ui.translate import translate_widget

        translate_widget(self)
        self._tabs.setTabText(0, t("Installed"))
        self._tabs.setTabText(1, t("Online catalog"))
        self._rebuild()
        if self._catalog_loaded:
            self._rebuild_catalog()

    # -- import -------------------------------------------------------------

    def _on_import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            t("Import extension"),
            "",
            "Package (*.lxpkg *.lxext);;Node (*.py);;Manifest (manifest.json)",
        )
        if path:
            self._import_paths([Path(path)])

    def _on_import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, t("Import pack folder"), ""
        )
        if folder:
            self._import_paths([Path(folder)])

    def _import_paths(self, paths: list[Path]) -> None:
        if self._warn_if_running():
            return
        messages: list[str] = []
        errors = 0
        for path in paths:
            try:
                result = import_extension(path, manager.extensions_dir)
                messages.append(result.message)
            except ExtensionImportError as exc:
                errors += 1
                messages.append(f"{path.name}: {exc}")
        self._after_change()
        if errors:
            show_warning(
                self,
                t("Import extension"),
                "\n".join(messages),
            )
        else:
            show_info(
                self,
                t("Import extension"),
                "\n".join(messages),
            )

    # -- drag & drop --------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            paths = [
                Path(url.toLocalFile())
                for url in event.mimeData().urls()
                if url.isLocalFile() and _is_importable(Path(url.toLocalFile()))
            ]
            if paths:
                event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile() and _is_importable(Path(url.toLocalFile()))
        ]
        if paths:
            self._import_paths(paths)

    # -- building rows ------------------------------------------------------

    def _rebuild(self) -> None:
        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._list_layout.addStretch(1)

        rows = list(self._extension_entries())
        self._row_entries = {row["node_id"]: row for row in rows}
        if not rows:
            info = QLabel(
                t(
                    "No extensions installed yet. Use \"Import extension...\" "
                    "to add a node (.py), a package (.lxpkg / .lxext) or a "
                    "pack folder, or drop the files here.\n"
                )
                + f"{t('Extensions directory')}: {manager.extensions_dir}"
            )
            info.setWordWrap(True)
            info.setObjectName("hintLabel")
            self._list_layout.insertWidget(
                self._list_layout.count() - 1, info
            )
            return

        for group_label, group_entries in self._group_entries(rows):
            section = CollapsibleSection(
                group_label, initially_expanded=True
            )
            for entry in group_entries:
                section.content_layout().addWidget(self._build_row(entry))
            self._list_layout.insertWidget(
                self._list_layout.count() - 1, section
            )
        self._apply_filter()

    @staticmethod
    def _group_entries(entries: list[dict]) -> list[tuple[str, list[dict]]]:
        """Group rows by extension kind into ordered, non-empty sections."""
        grouped: dict[str, list[dict]] = {}
        for entry in entries:
            group = entry.get("group", "node")
            grouped.setdefault(group, []).append(entry)
        order = sorted(
            grouped,
            key=lambda g: (g not in _GROUP_LABELS, _GROUP_LABELS.get(g, g)),
        )
        return [
            (t(_GROUP_LABELS.get(g, g.capitalize())), grouped[g])
            for g in order
        ]

    def _extension_entries(self) -> list[dict]:
        """Uniform rows: node files and packs (enabled and disabled), sorted by id."""
        entries: list[dict] = []
        seen: set[str] = set()
        ext_dir = manager.extensions_dir

        # --- enabled from registry (full metadata) ---
        for info in manager.list_nodes():
            if info.source != "extension":
                continue
            if info.manifest is not None:
                continue  # pack nodes are listed under their pack
            if info.node_id in seen:
                continue
            seen.add(info.node_id)
            entries.append(
                {
                    "kind": "node",
                    "group": "node",
                    "node_id": info.node_id,
                    "display_name": info.name,
                    "detail": info.node_id,
                    "author": info.author,
                    "license": info.license_label,
                    "eula": info.eula,
                    "folder": (
                        Path(info.file_path).parent if info.file_path else None
                    ),
                    "file": info.file_path,
                    "manifest": None,
                    "meta": _node_info_meta(info),
                }
            )
        for pack_id, manifest in manager.extension_manifests().items():
            if pack_id in seen:
                continue
            seen.add(pack_id)
            entries.append(
                {
                    "kind": "pack",
                    "group": manifest.kind,
                    "node_id": manifest.id,
                    "display_name": manifest.display_name,
                    "detail": f"{manifest.id}  v{manifest.version}",
                    "author": manifest.info.author,
                    "license": manifest.info.license_label,
                    "eula": manifest.info.eula,
                    "folder": manifest.root,
                    "file": None,
                    "manifest": manifest,
                    "meta": _pack_meta(manifest),
                }
            )

        # --- disabled / newly added on disk (metadata from AST/manifest) ---
        if not ext_dir.exists():
            return entries

        # Standalone node .py files (non-cache)
        for path in sorted(ext_dir.rglob("*.py")):
            rel = path.relative_to(ext_dir)
            if any(part.startswith(".") or part == "cache" for part in rel.parts[:-1]):
                continue
            meta = ast_meta(path)
            node_id = meta.get("NODE_ID")
            if not node_id or node_id in seen:
                continue
            seen.add(node_id)
            entries.append(
                {
                    "kind": "node",
                    "group": "node",
                    "node_id": node_id,
                    "display_name": meta.get("NODE_NAME") or node_id,
                    "detail": node_id,
                    "author": meta.get("NODE_AUTHOR", ""),
                    "license": meta.get("NODE_LICENSE") or DEFAULT_LICENSE,
                    "eula": meta.get("NODE_EULA", ""),
                    "folder": path.parent,
                    "file": str(path),
                    "manifest": None,
                    "meta": _ast_node_meta(meta),
                }
            )

        # Pack folders with manifest.json (non-cache)
        for path in sorted(ext_dir.rglob("manifest.json")):
            if any(part.startswith(".") or part == "cache" for part in path.parent.parts):
                continue
            try:
                manifest = ExtensionManifest.load(path)
            except ManifestError:
                continue
            if manifest.id in seen:
                continue
            seen.add(manifest.id)
            entries.append(
                {
                    "kind": "pack",
                    "group": manifest.kind,
                    "node_id": manifest.id,
                    "display_name": manifest.display_name,
                    "detail": f"{manifest.id}  v{manifest.version}",
                    "author": manifest.info.author,
                    "license": manifest.info.license_label,
                    "eula": manifest.info.eula,
                    "folder": manifest.root,
                    "file": None,
                    "manifest": manifest,
                    "meta": _pack_meta(manifest),
                }
            )

        return sorted(entries, key=lambda e: e["node_id"])

    def _build_row(self, entry: dict) -> QWidget:
        """Two-line card: status dot + name + meta on top, id/author below."""
        row = QWidget()
        row.setObjectName("extRow")
        # Plain QWidgets never paint QSS backgrounds without this.
        row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row.setProperty("node_id", entry["node_id"])
        outer = QVBoxLayout(row)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)

        status = self._entry_status(entry)
        disabled = entry["node_id"] in self._store.disabled_ids()
        if disabled:
            state, tip = "disabled", t("Disabled")
        else:
            state = ("pending"
                     if status.state == PACK_EULA_PENDING else "ok")
            tip = t(_STATE_LABEL.get(status.state, status.state))
        dot = QLabel()
        dot.setObjectName("statusDot")
        dot.setProperty("extState", state)
        dot.setFixedSize(8, 8)
        dot.setToolTip(tip)
        top.addWidget(dot, alignment=Qt.AlignmentFlag.AlignVCenter)

        name = QLabel(entry["display_name"])
        name.setObjectName("extName")
        top.addWidget(name)
        top.addStretch(1)

        meta = QLabel(entry.get("license") or "")
        meta.setObjectName("extMeta")
        top.addWidget(meta)

        check = QCheckBox()
        check.setChecked(not disabled)
        check.setToolTip(t("Enable") if disabled else t("Disable"))
        # clicked (not toggled): user gestures only, never rebuild loops.
        check.clicked.connect(
            lambda _=False, e=entry: self._toggle_enabled(e)
        )
        top.addWidget(check)

        overflow = QPushButton("\u00b7\u00b7\u00b7")
        overflow.setObjectName("extOverflow")
        overflow.setFixedSize(28, 24)
        overflow.setToolTip(t("Details"))
        overflow.setProperty("origTip_en", "Details")
        overflow.clicked.connect(
            lambda _=False, e=entry: self._row_menu(e, overflow)
        )
        top.addWidget(overflow)
        outer.addLayout(top)

        sub = entry.get("detail") or ""
        author = (entry.get("author") or "").strip()
        if author:
            sub = f"{sub}  \u00b7  {author}" if sub else author
        detail = QLabel(sub)
        detail.setObjectName("extDetail")
        outer.addWidget(detail)

        folder = entry.get("folder")
        row.setToolTip(
            f"{entry['author'] or 'Unknown'} \u00b7 {entry['license']}"
            + (f"\n{folder}" if folder else "")
        )
        return row

    def _row_menu(self, entry: dict, anchor: QWidget) -> None:
        """Overflow actions for one row (Details/EULA/Open folder/Remove)."""
        menu = QMenu(anchor)
        details_action = menu.addAction(t("Details"))
        details_action.triggered.connect(
            lambda: self._show_details(entry)
        )
        eula = entry["eula"]
        if eula and not self._store.eula_accepted_for(
            entry["node_id"], eula
        ):
            eula_action = menu.addAction(t("Review EULA"))
            eula_action.triggered.connect(
                lambda: self._accept_eula(entry)
            )
        open_action = menu.addAction(t("Open folder"))
        open_action.triggered.connect(
            lambda: self._open_folder(entry)
        )
        remove_action = menu.addAction(t("Remove"))
        remove_action.triggered.connect(
            lambda: self._remove_extension(entry)
        )
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def _show_details(self, entry: dict) -> None:
        """Modal metadata sheet for one entry (reuses the details builder)."""
        dialog = QDialog(self)
        dialog.setWindowTitle(t("Details"))
        dialog.setProperty("origWinTitle_en", "Details")
        layout = QVBoxLayout(dialog)
        layout.addWidget(self._build_details(entry))
        close_btn = QPushButton(t("Close"))
        close_btn.setProperty("origText_en", "Close")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _apply_filter(self, _text: str = "") -> None:
        """Hide rows (and emptied groups) not matching name/author/id."""
        needle = self._search.text().strip().lower()
        for idx in range(self._list_layout.count()):
            section = self._list_layout.itemAt(idx).widget()
            if not isinstance(section, CollapsibleSection):
                continue
            any_visible = False
            content = section.content_layout()
            for row_idx in range(content.count()):
                row = content.itemAt(row_idx).widget()
                if row is None or not row.property("node_id"):
                    continue
                entry = self._row_entries.get(row.property("node_id"))
                if entry is None:
                    continue
                match = (
                    not needle
                    or needle in str(entry.get("display_name", "")).lower()
                    or needle in str(entry.get("author", "")).lower()
                    or needle in str(entry.get("node_id", "")).lower()
                )
                row.setVisible(match)
                any_visible = any_visible or match
            section.setVisible(any_visible)

    def _build_details(self, entry: dict) -> QWidget:
        """Detail widget listing optional metadata (contributors, links...)."""
        meta = entry.get("meta", {})
        rows: list[tuple[str, str]] = []

        desc = meta.get("description")
        if desc:
            rows.append((t("Description"), str(desc)))
        min_app = meta.get("min_app_version")
        if min_app:
            rows.append((t("Min app version"), str(min_app)))
        contributors = meta.get("contributors")
        if contributors:
            rows.append((t("Contributors"), " · ".join(contributors)))
        copyright_line = meta.get("copyright")
        if copyright_line:
            rows.append((t("Copyright"), str(copyright_line)))
        tags = meta.get("tags")
        if tags:
            rows.append((t("Tags"), ", ".join(tags)))
        for label, key in (
            ("Homepage", "homepage"),
            ("Repository", "repository"),
            ("Issues", "issues"),
            ("Documentation", "documentation"),
            ("Donate", "donate"),
            ("Changelog", "changelog"),
        ):
            value = meta.get(key)
            if value:
                rows.append((t(label), str(value)))

        body = QWidget()
        vlay = QVBoxLayout(body)
        vlay.setContentsMargins(0, 0, 0, 0)
        vlay.setSpacing(2)
        if not rows:
            empty = QLabel(t("No additional metadata."))
            empty.setObjectName("hintLabel")
            vlay.addWidget(empty)
            return body
        for label, value in rows:
            line = QLabel(f"<b>{label}:</b> {value}")
            line.setWordWrap(True)
            line.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            line.setObjectName("hintLabel")
            vlay.addWidget(line)
        return body

    def _entry_status(self, entry: dict):
        if entry["kind"] == "node":
            return self._store.resolve_node(entry["node_id"], entry["eula"])
        info = manager.node_info(entry["node_id"])
        manifest = info.manifest if info is not None else None
        if manifest is None:
            from lynceus.plugins.store import PackStatus

            return PackStatus(PACK_INSTALLED)
        return self._store.resolve(manifest)

    # -- row actions --------------------------------------------------------

    def _toggle_enabled(self, entry: dict) -> None:
        if self._warn_if_running():
            return
        key = entry["node_id"]
        self._store.set_disabled(key, key not in self._store.disabled_ids())
        self._after_change()

    def _warn_if_running(self) -> bool:
        """Blocks extension changes while a pipeline run is active.

        Returns True when the change must be aborted (a run is in progress).
        """
        if not self._active_check():
            return False
        show_info(
            self,
            t("Run in progress"),
            t(
                "Wait for the current run to finish before changing "
                "extensions."
            ),
        )
        return True

    def _remove_extension(self, entry: dict) -> None:
        if self._warn_if_running():
            return
        if not ask_yes_no(
            self,
            t("Remove extension"),
            t(
                "This will delete the extension files from the extensions "
                "directory."
            ),
        ):
            return
        try:
            if entry["kind"] == "node" and entry.get("file"):
                remove_node_file(entry["file"])
            elif entry["kind"] == "pack" and entry.get("manifest") is not None:
                remove_pack(entry["manifest"], manager.extensions_dir)
            else:
                return
        except Exception as exc:  # keep app alive
            show_critical(
                self, t("Remove extension"), str(exc)
            )
            return
        self._store.set_disabled(entry["node_id"], False)
        self._after_change()

    def _after_change(self) -> None:
        """Rediscover and refresh everything after import/remove/toggle."""
        manager.discover()
        self._rebuild()
        if self._catalog_loaded:
            self._rebuild_catalog()
        if self._on_extensions_changed is not None:
            self._on_extensions_changed()

    # -- online catalog -----------------------------------------------------

    def _on_tab_changed(self, index: int) -> None:
        if index == 1 and not self._catalog_loaded and not self._catalog_loading:
            self._load_catalog()

    def _run_background(
        self,
        fn: Callable[[], object],
        on_done: Callable[[object], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._next_task_id += 1
        task_id = self._next_task_id
        self._task_callbacks[task_id] = (on_done, on_error)
        worker = _CatalogWorker(task_id, fn, parent=self)
        self._workers[task_id] = worker
        worker.task_done.connect(
            self._on_bg_done, Qt.ConnectionType.QueuedConnection
        )
        worker.task_failed.connect(
            self._on_bg_failed, Qt.ConnectionType.QueuedConnection
        )
        worker.finished.connect(
            self._on_worker_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.start()

    @Slot(int, object)
    def _on_bg_done(self, task_id: int, result: object) -> None:
        cbs = self._task_callbacks.pop(task_id, None)
        if cbs is not None and not self._closing:
            cbs[0](result)

    @Slot(int, str)
    def _on_bg_failed(self, task_id: int, message: str) -> None:
        cbs = self._task_callbacks.pop(task_id, None)
        if cbs is not None and not self._closing:
            cbs[1](message)

    @Slot()
    def _on_worker_finished(self) -> None:
        sender = self.sender()
        for tid, worker in list(self._workers.items()):
            if worker is sender:
                self._workers.pop(tid, None)
                worker.deleteLater()
                break

    def _load_catalog(self) -> None:
        if self._catalog_loading:
            return
        self._catalog_loading = True
        self._cat_refresh_btn.setEnabled(False)
        self._cat_status.setText(t("Loading signed catalog..."))
        self._run_background(
            self._catalog_loader,
            self._on_catalog_loaded,
            self._on_catalog_error,
        )

    def _on_catalog_loaded(self, entries: object) -> None:
        self._catalog_loading = False
        self._catalog_loaded = True
        self._cat_refresh_btn.setEnabled(True)
        self._catalog_entries = list(entries) if isinstance(entries, list) else []
        self._cat_status.setText(
            f"{len(self._catalog_entries)} {t('available')}  ·  "
            f"{t('Signed catalog verified')}"
        )
        self._rebuild_catalog()

    def _on_catalog_error(self, message: str) -> None:
        self._catalog_loading = False
        self._cat_refresh_btn.setEnabled(True)
        self._cat_status.setText(
            f"{t('Could not load online catalog')}: {message}"
        )

    def _installed_versions(self) -> dict[str, str | None]:
        """Map installed extension id -> installed version (or None if unversioned)."""
        installed: dict[str, str | None] = {}
        recorded = load_recorded_versions(manager.extensions_dir)
        for row in self._row_entries.values():
            ext_id = row["node_id"]
            manifest = row.get("manifest")
            if manifest is not None and getattr(manifest, "version", ""):
                installed[ext_id] = str(manifest.version)
            else:
                installed[ext_id] = recorded.get(ext_id)
        return installed

    def _rebuild_catalog(self) -> None:
        while self._cat_list_layout.count():
            item = self._cat_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cat_list_layout.addStretch(1)

        self._cat_row_map = {e.id: e for e in self._catalog_entries}
        if not self._catalog_entries:
            self._cat_update_all_btn.setVisible(False)
            empty = QLabel(t("No extensions found in the online catalog."))
            empty.setObjectName("hintLabel")
            empty.setWordWrap(True)
            self._cat_list_layout.insertWidget(
                self._cat_list_layout.count() - 1, empty
            )
            return

        installed_versions = self._installed_versions()
        pending_updates = find_available_updates(
            self._catalog_entries, installed_versions
        )
        if pending_updates:
            self._cat_update_all_btn.setText(
                f"{t('Update all')} ({len(pending_updates)})"
            )
            self._cat_update_all_btn.setEnabled(not self._installing_ids)
            self._cat_update_all_btn.setVisible(True)
        else:
            self._cat_update_all_btn.setVisible(False)
        grouped: dict[str, list[CatalogEntry]] = {}
        for entry in self._catalog_entries:
            grouped.setdefault(entry.kind or "node", []).append(entry)

        order = sorted(
            grouped,
            key=lambda g: (g not in _GROUP_LABELS, _GROUP_LABELS.get(g, g)),
        )
        for group_key in order:
            label = t(_GROUP_LABELS.get(group_key, group_key.capitalize()))
            section = CollapsibleSection(label, initially_expanded=True)
            for entry in grouped[group_key]:
                section.content_layout().addWidget(
                    self._build_catalog_row(entry, installed_versions)
                )
            self._cat_list_layout.insertWidget(
                self._cat_list_layout.count() - 1, section
            )
        self._apply_catalog_filter()

    def _build_catalog_row(
        self,
        entry: CatalogEntry,
        installed_versions: dict[str, str | None],
    ) -> QWidget:
        """Calm two-line catalog card matching #extRow styling."""
        row = QWidget()
        row.setObjectName("extRow")
        row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row.setProperty("catalog_id", entry.id)

        outer = QVBoxLayout(row)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)

        is_installed = entry.id in installed_versions
        inst_ver = installed_versions.get(entry.id)
        has_update = is_installed and is_newer_version(entry.version, inst_ver)

        if is_installed and not has_update:
            state, tip = "ok", t("Installed")
        elif has_update:
            state, tip = "pending", t("Update available")
        else:
            state, tip = "disabled", t("Available")

        dot = QLabel()
        dot.setObjectName("statusDot")
        dot.setProperty("extState", state)
        dot.setFixedSize(8, 8)
        dot.setToolTip(tip)
        top.addWidget(dot, alignment=Qt.AlignmentFlag.AlignVCenter)

        name = QLabel(entry.name)
        name.setObjectName("extName")
        top.addWidget(name)
        top.addStretch(1)

        meta_parts = [f"v{entry.version}", entry.size_label]
        if entry.has_eula:
            meta_parts.append("EULA")
        meta = QLabel("  ·  ".join(meta_parts))
        meta.setObjectName("extMeta")
        top.addWidget(meta)

        action_btn = QPushButton()
        action_btn.setMinimumWidth(88)
        if entry.id in self._installing_ids:
            action_btn.setText(t("Installing..."))
            action_btn.setEnabled(False)
        elif has_update:
            action_btn.setText(t("Update"))
            action_btn.clicked.connect(
                lambda _=False, e=entry: self._install_catalog_entry(e)
            )
        elif is_installed:
            action_btn.setText(t("Installed"))
            action_btn.setEnabled(False)
        else:
            action_btn.setText(t("Install"))
            action_btn.clicked.connect(
                lambda _=False, e=entry: self._install_catalog_entry(e)
            )
        top.addWidget(action_btn)
        outer.addLayout(top)

        detail_parts = []
        if entry.description:
            detail_parts.append(entry.description)
        else:
            detail_parts.append(entry.id)
        if entry.category:
            detail_parts.append(entry.category)
        detail = QLabel("  ·  ".join(detail_parts))
        detail.setObjectName("extDetail")
        detail.setWordWrap(True)
        outer.addWidget(detail)

        row.setToolTip(
            f"{entry.id}  v{entry.version}"
            + (f"  ·  {entry.author}" if entry.author else "")
            + (f"  ·  {entry.license}" if entry.license else "")
        )
        return row

    def _apply_catalog_filter(self, _text: str = "") -> None:
        needle = self._cat_search.text().strip().lower()
        for idx in range(self._cat_list_layout.count()):
            section = self._cat_list_layout.itemAt(idx).widget()
            if not isinstance(section, CollapsibleSection):
                continue
            any_visible = False
            content = section.content_layout()
            for row_idx in range(content.count()):
                row = content.itemAt(row_idx).widget()
                if row is None or not row.property("catalog_id"):
                    continue
                entry = self._cat_row_map.get(row.property("catalog_id"))
                if entry is None:
                    continue
                match = (
                    not needle
                    or needle in entry.name.lower()
                    or needle in entry.id.lower()
                    or needle in entry.description.lower()
                    or needle in entry.category.lower()
                )
                row.setVisible(match)
                any_visible = any_visible or match
            section.setVisible(any_visible)

    def _update_all_catalog_entries(self) -> None:
        if self._warn_if_running() or self._installing_ids:
            return
        pending = find_available_updates(
            self._catalog_entries, self._installed_versions()
        )
        if not pending:
            return
        self._update_queue = list(pending[1:])
        self._install_catalog_entry(pending[0])

    def _install_catalog_entry(self, entry: CatalogEntry) -> None:
        if self._warn_if_running():
            self._update_queue.clear()
            return
        if entry.id in self._installing_ids:
            return
        self._installing_ids.add(entry.id)
        self._cat_status.setText(f"{t('Installing')} {entry.name}...")
        self._rebuild_catalog()

        ext_dir = manager.extensions_dir

        def _task() -> object:
            return self._catalog_installer(entry, ext_dir)

        def _next_in_queue() -> None:
            if self._update_queue and not self._closing:
                nxt = self._update_queue.pop(0)
                self._install_catalog_entry(nxt)

        def _done(_result: object) -> None:
            self._installing_ids.discard(entry.id)
            self._after_change()
            if entry.kind == "locale":
                self._cat_status.setText(
                    f"{t('Installed')} {entry.name}  ·  "
                    f"{t('Switch language in Tools → Preferences → General')}"
                )
            else:
                self._cat_status.setText(
                    f"{t('Installed')} {entry.name}  ·  "
                    f"{t('Now available in the Node Library')}"
                )
            _next_in_queue()

        def _err(message: str) -> None:
            self._installing_ids.discard(entry.id)
            self._rebuild_catalog()
            self._cat_status.setText(f"{entry.name}: {message}")
            show_warning(self, t("Install extension"), f"{entry.name}: {message}")
            _next_in_queue()

        self._run_background(_task, _done, _err)

    def _accept_eula(self, entry: dict) -> None:
        dlg = _EulaDialog(entry["node_id"], entry["eula"], parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._store.eula_accept(entry["node_id"], entry["eula"])
        self._rebuild()

    @staticmethod
    def _open_folder(entry: dict) -> None:
        from lynceus.ui.runs_panel import open_in_file_explorer

        folder = entry.get("folder")
        if folder is None:
            return
        open_in_file_explorer(Path(str(folder)))

    # -- helpers ------------------------------------------------------------

    def select_extension(self, extension_id: str) -> None:
        """Bring a specific extension into view (used by the add-node gate)."""
        self._tabs.setCurrentIndex(0)
        self._search.setText("")
        for idx in range(self._list_layout.count()):
            item = self._list_layout.itemAt(idx)
            section = item.widget()
            if not isinstance(section, CollapsibleSection):
                continue
            content = section.content_layout()
            for row_idx in range(content.count()):
                row = content.itemAt(row_idx).widget()
                if row is not None and row.property("node_id") == extension_id:
                    if not section.is_expanded:
                        section.expand()
                    self._scroll.ensureWidgetVisible(row)
                    return
