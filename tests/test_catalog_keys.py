# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Multi-key trust of the signed extensions catalog (acceptance criteria 1-8).

The signing side mirrors tools/publish.py of the LynceusScan-Worker project:
deterministic JSON (``sort_keys``) signed over the exact bytes, detached
base64 signature. Keys are generated per test; no production secret is read.
"""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from lynceus.plugins import catalog
from lynceus.plugins.catalog import (
    CatalogEntry,
    CatalogError,
    CatalogSignatureError,
    download_and_install,
    fetch_index,
    list_catalog,
)

PRIMARY_ID = "lynceus-2026-01"
BACKUP_ID = "lynceus-2026-02"
BASE = "https://example.test"


def _pem(priv: Ed25519PrivateKey) -> bytes:
    return priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def _index_bytes(key_id: str | None, **extra) -> bytes:
    doc: dict = {
        "schema": 1,
        "generated_at": "2026-12-04T00:00:00Z",
        "packs": extra.pop("packs", []),
        **extra,
    }
    if key_id is not None:
        doc["key_id"] = key_id
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _sig(payload: bytes, priv: Ed25519PrivateKey) -> bytes:
    return base64.b64encode(priv.sign(payload)) + b"\n"


class _Fetch:
    """Fetcher stub that records requested URLs."""

    def __init__(self, routes):
        self._routes = routes  # callable(url) -> bytes
        self.calls: list[str] = []

    def __call__(self, url: str, _limit: int | None = None) -> bytes:
        self.calls.append(url)
        return self._routes(url)


def _static(payload: bytes, signature: bytes) -> _Fetch:
    return _Fetch(lambda url: signature if ".sig" in url else payload)


class MultiKeyTrustTests(unittest.TestCase):
    def setUp(self) -> None:
        self.primary = Ed25519PrivateKey.generate()
        self.backup = Ed25519PrivateKey.generate()
        self.keys = {PRIMARY_ID: _pem(self.primary), BACKUP_ID: _pem(self.backup)}

    # 1
    def test_signed_with_primary_verifies(self) -> None:
        payload = _index_bytes(PRIMARY_ID)
        doc = fetch_index(
            BASE, public_keys=self.keys, fetcher=_static(payload, _sig(payload, self.primary))
        )
        self.assertEqual(doc["key_id"], PRIMARY_ID)

    # 2
    def test_signed_with_backup_verifies(self) -> None:
        payload = _index_bytes(BACKUP_ID)
        doc = fetch_index(
            BASE, public_keys=self.keys, fetcher=_static(payload, _sig(payload, self.backup))
        )
        self.assertEqual(doc["key_id"], BACKUP_ID)

    # 3
    def test_one_modified_byte_is_rejected(self) -> None:
        payload = _index_bytes(PRIMARY_ID)
        signature = _sig(payload, self.primary)
        tampered = payload.replace(b"2026-12-04", b"2026-12-05")  # still valid JSON
        self.assertNotEqual(tampered, payload)
        self.assertEqual(len(tampered), len(payload))
        with self.assertRaises(CatalogSignatureError) as ctx:
            fetch_index(
                BASE, public_keys=self.keys, fetcher=_static(tampered, signature)
            )
        self.assertIn("firma inválida", str(ctx.exception))

    # 4
    def test_unknown_key_id_is_rejected_without_retry(self) -> None:
        unknown = Ed25519PrivateKey.generate()
        payload = _index_bytes("lynceus-2027-01")
        # Mathematically valid signature, but the key is not in PUBLIC_KEYS.
        fetcher = _static(payload, _sig(payload, unknown))
        with self.assertRaises(CatalogError) as ctx:
            fetch_index(BASE, public_keys=self.keys, fetcher=fetcher)
        self.assertIn("clave desconocida", str(ctx.exception))
        self.assertNotIsInstance(ctx.exception, CatalogSignatureError)
        self.assertEqual(len(fetcher.calls), 2)  # no cache-busting retry

    # 5
    def test_key_id_primary_but_signed_with_backup_is_rejected(self) -> None:
        payload = _index_bytes(PRIMARY_ID)
        # Valid for the BACKUP key (which is trusted), but key_id names the primary.
        fetcher = _static(payload, _sig(payload, self.backup))
        with self.assertRaises(CatalogSignatureError):
            fetch_index(BASE, public_keys=self.keys, fetcher=fetcher)

    # 6
    def test_missing_key_id_is_rejected(self) -> None:
        payload = _index_bytes(None)
        with self.assertRaises(CatalogError) as ctx:
            fetch_index(
                BASE, public_keys=self.keys, fetcher=_static(payload, _sig(payload, self.primary))
            )
        self.assertIn("índice sin key_id", str(ctx.exception))

    # 8
    def test_cache_skew_new_index_old_signature_recovers_with_cb(self) -> None:
        old_payload = _index_bytes(PRIMARY_ID, generated="old")
        old_sig = _sig(old_payload, self.primary)
        new_payload = _index_bytes(BACKUP_ID, generated="new")
        new_sig = _sig(new_payload, self.backup)

        def routes(url: str) -> bytes:
            if "?cb=" in url:
                return new_sig if ".sig" in url else new_payload
            # Stale edge cache: fresh index but the previous signature.
            return old_sig if ".sig" in url else new_payload

        fetcher = _Fetch(routes)
        doc = fetch_index(BASE, public_keys=self.keys, fetcher=fetcher)
        self.assertEqual(doc["generated"], "new")
        self.assertEqual(len(fetcher.calls), 4)
        self.assertTrue(all("?cb=" in u for u in fetcher.calls[2:]))

    def test_no_index_field_is_returned_before_verification(self) -> None:
        # An index claiming a trusted key_id but forged content never yields a doc.
        forged = _index_bytes(PRIMARY_ID, packs=[{"id": "evil"}])
        legit = _index_bytes(PRIMARY_ID)
        with self.assertRaises(CatalogError):
            fetch_index(
                BASE, public_keys=self.keys, fetcher=_static(forged, _sig(legit, self.primary))
            )


class PackIntegrityTests(unittest.TestCase):
    # 7
    def test_replaced_lxpkg_content_fails_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "zz.lxpkg"
            with zipfile.ZipFile(src, "w") as zf:
                zf.writestr(
                    "manifest.json",
                    json.dumps(
                        {
                            "schema_version": 2,
                            "id": "zz",
                            "version": "0.1.0",
                            "kind": "locale",
                            "display_name": "ZZ",
                            "author": "Test",
                            "payload": {"catalog": "zz.json"},
                        }
                    ),
                )
                zf.writestr("zz.json", json.dumps({"zz": {"Language": "ZZ"}}))
            original = src.read_bytes()
            entry = CatalogEntry(
                id="zz",
                name="ZZ",
                kind="locale",
                category="",
                version="0.1.0",
                description="",
                author="Test",
                license="GPL-3.0-or-later",
                has_eula=False,
                min_core="0.1.0b6",
                file="v1/packs/zz/0.1.0/zz-0.1.0.lxpkg",
                size=len(original),
                sha256=hashlib.sha256(original).hexdigest(),
            )
            # Same length, different content: only the SHA-256 can catch it.
            swapped = bytearray(original)
            swapped[-1] ^= 0xFF
            self.assertEqual(len(swapped), entry.size)
            with self.assertRaises(CatalogError) as ctx:
                download_and_install(
                    entry,
                    Path(tmp) / "extensions",
                    base_url=BASE,
                    fetcher=lambda _u, _l: bytes(swapped),
                )
            self.assertIn("SHA-256", str(ctx.exception))


class ShippedKeysTests(unittest.TestCase):
    def test_primary_and_backup_are_embedded_distinct_ed25519(self) -> None:
        self.assertEqual(set(catalog.PUBLIC_KEYS), {PRIMARY_ID, BACKUP_ID})
        raws = set()
        for key_id in (PRIMARY_ID, BACKUP_ID):
            key = serialization.load_pem_public_key(catalog.PUBLIC_KEYS[key_id])
            self.assertIsInstance(key, Ed25519PublicKey)
            raws.add(
                key.public_bytes(
                    encoding=serialization.Encoding.Raw,
                    format=serialization.PublicFormat.Raw,
                )
            )
        self.assertEqual(len(raws), 2)

    def test_list_catalog_uses_module_keys_by_default(self) -> None:
        # Signed by a stranger: the shipped PUBLIC_KEYS must reject it.
        stranger = Ed25519PrivateKey.generate()
        payload = _index_bytes(PRIMARY_ID)
        with self.assertRaises(CatalogSignatureError):
            list_catalog(BASE, fetcher=_static(payload, _sig(payload, stranger)))


if __name__ == "__main__":
    unittest.main()
