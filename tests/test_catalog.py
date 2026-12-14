# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the signed online extensions catalog and its ExtensionsDialog tab."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PySide6.QtWidgets import QApplication, QPushButton

from lynceus.plugins.catalog import (
    CatalogEntry,
    CatalogError,
    download_and_install,
    fetch_index,
    find_available_updates,
    installed_extension_versions,
    is_newer_version,
    list_catalog,
    load_recorded_versions,
    parse_version,
    record_installed_version,
)
from lynceus.plugins.registry import manager
from lynceus.plugins.store import ConsentStore
from lynceus.ui.extensions_dialog import ExtensionsDialog


def _gen_keypair() -> tuple[Ed25519PrivateKey, bytes]:
    priv = Ed25519PrivateKey.generate()
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv, pub_pem


def _sign_doc(doc: dict, priv: Ed25519PrivateKey) -> tuple[bytes, bytes]:
    payload = json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")
    sig = base64.b64encode(priv.sign(payload)) + b"\n"
    return payload, sig


def _make_locale_lxpkg(dest: Path, lang_id: str = "zz", version: str = "0.2.0") -> bytes:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": 2,
                    "id": lang_id,
                    "version": version,
                    "kind": "locale",
                    "display_name": "LangZZ",
                    "description": "Test locale pack",
                    "author": "Test",
                    "license": "GPL-3.0-or-later",
                    "payload": {"catalog": f"{lang_id}.json"},
                }
            ),
        )
        zf.writestr(f"{lang_id}.json", json.dumps({lang_id: {"Language": "LangZZ"}}))
    return dest.read_bytes()


class CatalogDomainTests(unittest.TestCase):
    def test_parse_version_and_is_newer(self) -> None:
        self.assertGreater(parse_version("0.10.0"), parse_version("0.2.0"))
        self.assertTrue(is_newer_version("0.10.0", "0.2.0"))
        self.assertFalse(is_newer_version("0.1.0", "0.1.0"))
        self.assertFalse(is_newer_version("0.1.0", None))

    def test_verify_valid_and_reject_tampered_index(self) -> None:
        priv, pub_pem = _gen_keypair()
        doc = {
            "schema": 1,
            "key_id": "k1",
            "packs": [
                {
                    "id": "demo",
                    "name": "Demo",
                    "kind": "node",
                    "version": "0.2.0",
                    "file": "v1/packs/demo/0.2.0/demo-0.2.0.lxpkg",
                    "size": 10,
                    "sha256": "a" * 64,
                },
                {
                    "id": "demo",
                    "name": "Demo",
                    "kind": "node",
                    "version": "0.10.0",
                    "file": "v1/packs/demo/0.10.0/demo-0.10.0.lxpkg",
                    "size": 12,
                    "sha256": "b" * 64,
                },
            ],
        }
        payload, sig = _sign_doc(doc, priv)

        def fetcher(url: str, _limit: int | None) -> bytes:
            if url.endswith(".sig") or ".sig?" in url:
                return sig
            return payload

        entries = list_catalog(
            "https://example.test", public_keys={"k1": pub_pem}, fetcher=fetcher
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].version, "0.10.0")

        # Tamper 1 byte -> must fail
        tampered = payload.replace(b'"Demo"', b'"Evil"')

        def bad_fetcher(url: str, _limit: int | None) -> bytes:
            return sig if (".sig" in url) else tampered

        with self.assertRaises(CatalogError):
            fetch_index(
                "https://example.test",
                public_keys={"k1": pub_pem},
                fetcher=bad_fetcher,
            )

    def test_cache_skew_retries_with_cache_buster(self) -> None:
        priv, pub_pem = _gen_keypair()
        old_payload, _ = _sign_doc({"schema": 1, "key_id": "k1", "packs": []}, priv)
        new_doc = {"schema": 1, "key_id": "k1", "packs": [], "generated_at": "fresh"}
        new_payload, new_sig = _sign_doc(new_doc, priv)
        calls: list[str] = []

        def fetcher(url: str, _limit: int | None) -> bytes:
            calls.append(url)
            if "?cb=" in url:
                return new_sig if ".sig" in url else new_payload
            # First attempt simulates stale index + fresh sig
            return new_sig if ".sig" in url else old_payload

        doc = fetch_index(
            "https://example.test", public_keys={"k1": pub_pem}, fetcher=fetcher
        )
        self.assertEqual(doc["generated_at"], "fresh")
        self.assertEqual(len(calls), 4)

    def test_key_rotation_selects_matching_key_id(self) -> None:
        _priv1, pub1 = _gen_keypair()
        priv2, pub2 = _gen_keypair()
        payload, sig = _sign_doc({"schema": 1, "key_id": "k2", "packs": []}, priv2)

        def fetcher(url: str, _limit: int | None) -> bytes:
            return sig if ".sig" in url else payload

        doc = fetch_index(
            "https://example.test",
            public_keys={"k1": pub1, "k2": pub2},
            fetcher=fetcher,
        )
        self.assertEqual(doc["key_id"], "k2")

        with self.assertRaises(CatalogError):
            fetch_index(
                "https://example.test",
                public_keys={"k1": pub1},
                fetcher=fetcher,
            )

    def test_download_and_install_verifies_sha_and_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pkg_bytes = _make_locale_lxpkg(tmp_path / "src.lxpkg", "zz", "0.2.0")
            sha = hashlib.sha256(pkg_bytes).hexdigest()
            entry = CatalogEntry(
                id="zz",
                name="LangZZ",
                kind="locale",
                category="",
                version="0.2.0",
                description="Test locale pack",
                author="Test",
                license="GPL-3.0-or-later",
                has_eula=False,
                min_core="0.1.0b6",
                file="v1/packs/zz/0.2.0/zz-0.2.0.lxpkg",
                size=len(pkg_bytes),
                sha256=sha,
            )
            ext_dir = tmp_path / "extensions"
            ext_dir.mkdir()

            res = download_and_install(
                entry,
                ext_dir,
                base_url="https://example.test",
                fetcher=lambda _u, _l: pkg_bytes,
            )
            self.assertEqual(res.kind, "pack")
            self.assertTrue((ext_dir / "locales" / "zz" / "manifest.json").is_file())
            self.assertEqual(load_recorded_versions(ext_dir).get("zz"), "0.2.0")
            self.assertEqual(installed_extension_versions(ext_dir).get("zz"), "0.2.0")

            newer = CatalogEntry(
                id="zz",
                name="LangZZ",
                kind="locale",
                category="",
                version="0.3.0",
                description="Test locale pack",
                author="Test",
                license="GPL-3.0-or-later",
                has_eula=False,
                min_core="0.1.0b6",
                file="v1/packs/zz/0.3.0/zz-0.3.0.lxpkg",
                size=100,
                sha256="0" * 64,
            )
            self.assertEqual(
                [e.id for e in find_available_updates([entry, newer], installed_extension_versions(ext_dir))],
                ["zz"],
            )

            # Tampered bytes must fail SHA-256 check
            bad_bytes = pkg_bytes[:-1] + bytes([pkg_bytes[-1] ^ 0xFF])
            with self.assertRaises(CatalogError):
                download_and_install(
                    entry,
                    ext_dir,
                    base_url="https://example.test",
                    fetcher=lambda _u, _l: bad_bytes,
                )


class ExtensionsDialogCatalogUITests(unittest.TestCase):
    def setUp(self) -> None:
        self._app = QApplication.instance() or QApplication([])
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self._ext = tmp / "extensions"
        self._ext.mkdir()
        self._store = ConsentStore(root=str(tmp / "appdata"))
        self._old_dir = manager._extensions_dir
        self._old_provider = manager.disabled_provider
        manager._extensions_dir = self._ext.resolve()
        manager.disabled_provider = lambda: self._store.disabled_ids()
        manager.discover()

    def tearDown(self) -> None:
        manager._extensions_dir = self._old_dir
        manager.disabled_provider = self._old_provider
        manager.discover()
        self._tmp.cleanup()

    def test_no_network_on_open_and_renders_catalog_cards(self) -> None:
        calls = 0
        sample = [
            CatalogEntry(
                id="forestry.treetops",
                name="Treetops",
                kind="node",
                category="Geospatial/Forestry",
                version="0.1.4",
                description="Detect individual trees from CHM",
                author="Test",
                license="GPL-3.0-or-later",
                has_eula=True,
                min_core="0.1.0b6",
                file="v1/packs/forestry.treetops/0.1.4/forestry.treetops-0.1.4.lxpkg",
                size=12345,
                sha256="0" * 64,
            ),
        ]

        def loader() -> list[CatalogEntry]:
            nonlocal calls
            calls += 1
            return sample

        dlg = ExtensionsDialog(self._store, catalog_loader=loader)
        # Opening the dialog must NOT hit the network (privacy-first).
        self.assertEqual(calls, 0)

        # Switching to the Online catalog tab runs loader on a real QThread
        # and delivers results strictly on the GUI thread (no setParent errors).
        import time
        from PySide6.QtCore import QThread

        gui_thread = QApplication.instance().thread()
        delivered_threads = []
        orig_loaded = dlg._on_catalog_loaded

        def _spy_loaded(entries):
            delivered_threads.append(QThread.currentThread())
            orig_loaded(entries)

        dlg._on_catalog_loaded = _spy_loaded
        dlg._tabs.setCurrentIndex(1)
        deadline = time.monotonic() + 5.0
        while not dlg._catalog_loaded and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)

        self.assertTrue(dlg._catalog_loaded)
        self.assertEqual(calls, 1)
        self.assertEqual(delivered_threads, [gui_thread])

        buttons = [b.text() for b in dlg._cat_host.findChildren(QPushButton)]
        self.assertIn("Install", buttons)

        rows = [
            w for w in dlg._cat_host.findChildren(QPushButton)
            if w.text() == "Install"
        ]
        self.assertEqual(len(rows), 1)
        card = rows[0].parent()

        dlg._cat_search.setText("nonexistent")
        self.assertTrue(card.isHidden())
        dlg._cat_search.setText("treetops")
        self.assertFalse(card.isHidden())
        dlg.deleteLater()

    def test_preloaded_catalog_shows_update_all_without_network(self) -> None:
        # Install a locale pack v0.1.0 so v0.2.0 in catalog counts as an update.
        pkg_bytes = _make_locale_lxpkg(self._ext / "src.lxpkg", "zz", "0.1.0")
        entry_old = CatalogEntry(
            id="zz",
            name="LangZZ",
            kind="locale",
            category="",
            version="0.1.0",
            description="Test locale pack",
            author="Test",
            license="GPL-3.0-or-later",
            has_eula=False,
            min_core="0.1.0b6",
            file="v1/packs/zz/0.1.0/zz-0.1.0.lxpkg",
            size=len(pkg_bytes),
            sha256=hashlib.sha256(pkg_bytes).hexdigest(),
        )
        download_and_install(
            entry_old,
            self._ext,
            base_url="https://example.test",
            fetcher=lambda _u, _l: pkg_bytes,
        )
        record_installed_version(self._ext, "zz", "0.1.0")
        manager.discover()

        entry_new = CatalogEntry(
            id="zz",
            name="LangZZ",
            kind="locale",
            category="",
            version="0.2.0",
            description="Test locale pack",
            author="Test",
            license="GPL-3.0-or-later",
            has_eula=False,
            min_core="0.1.0b6",
            file="v1/packs/zz/0.2.0/zz-0.2.0.lxpkg",
            size=100,
            sha256="0" * 64,
        )

        calls = 0

        def loader() -> list[CatalogEntry]:
            nonlocal calls
            calls += 1
            return []

        dlg = ExtensionsDialog(
            self._store,
            catalog_loader=loader,
            initial_tab=1,
            preloaded_catalog=[entry_new],
        )
        self.assertEqual(calls, 0)
        self.assertTrue(dlg._catalog_loaded)
        self.assertFalse(dlg._cat_update_all_btn.isHidden())
        self.assertIn("(1)", dlg._cat_update_all_btn.text())
        dlg.deleteLater()

    def test_main_window_updates_badge_and_menu(self) -> None:
        from lynceus.ui.main_window import MainWindow

        entry = CatalogEntry(
            id="forestry.treetops",
            name="Treetops",
            kind="node",
            category="Geospatial/Forestry",
            version="0.2.0",
            description="Detect individual trees",
            author="Test",
            license="GPL-3.0-or-later",
            has_eula=False,
            min_core="0.1.0b6",
            file="v1/packs/forestry.treetops/0.2.0/forestry.treetops-0.2.0.lxpkg",
            size=100,
            sha256="0" * 64,
        )
        win = MainWindow()
        try:
            self.assertTrue(win._updates_badge.isHidden())
            win._apply_available_updates([entry])
            self.assertFalse(win._updates_badge.isHidden())
            self.assertIn("(1)", win._updates_badge.text())
            self.assertIn("(1)", win._extensions_menu.title())
            win._apply_available_updates([])
            self.assertTrue(win._updates_badge.isHidden())
            self.assertNotIn("(1)", win._extensions_menu.title())
        finally:
            win._dirty = False
            win.close()
            win.deleteLater()


if __name__ == "__main__":
    unittest.main()
