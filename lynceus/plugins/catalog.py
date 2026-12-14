# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Signed online extensions catalog client (domain, no Qt).

Connects only when explicitly invoked by the user (consistent with PRIVACY.md):
  1. Fetch ``/v1/index.json`` (raw bytes) and ``/v1/index.json.sig`` (base64).
  2. Verify Ed25519 signature over the exact raw bytes using the embedded
     public key matching ``key_id`` (supports multi-key rotation).
  3. On signature mismatch (e.g. 5-min CDN cache skew), retry once with
     cache-busting query parameters on both index and signature.
  4. Download a selected ``.lxpkg`` to a temporary directory, verify exact
     byte size and SHA-256 digest, and import it directly via
     :func:`lynceus.plugins.importer.import_extension`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from lynceus.links import EXTENSIONS_CATALOG_BASE_URL
from lynceus.plugins.importer import (
    ExtensionImportError,
    ImportResult,
    import_extension,
)

# Embedded Ed25519 public keys indexed by ``key_id`` (multi-key trust).
# The client accepts a signature ONLY from a key listed here, even if the
# signature is mathematically valid for some other key.
#   lynceus-2026-01: primary signing key.
#   lynceus-2026-02: offline backup. If the primary private key is lost, publish
#                    with the backup (tools/publish.py --key-id lynceus-2026-02)
#                    and already-shipped clients accept it without an update.
# Rotation procedure: see tools/README.md in the LynceusScan-Worker project.
PUBLIC_KEYS: dict[str, bytes] = {
    "lynceus-2026-01": (
        b"-----BEGIN PUBLIC KEY-----\n"
        b"MCowBQYDK2VwAyEAcD5J6irEGdCDSrFFJfQWqQQKyu7PAXMEyxjkFwOmYlg=\n"
        b"-----END PUBLIC KEY-----\n"
    ),
    "lynceus-2026-02": (
        b"-----BEGIN PUBLIC KEY-----\n"
        b"MCowBQYDK2VwAyEAIfHAaw7AFvjHqbIvuWKALNV9REw05HV7eD5Syegy5M4=\n"
        b"-----END PUBLIC KEY-----\n"
    ),
}

USER_AGENT = "LynceusScan-Catalog/1.0"
DEFAULT_TIMEOUT = 20
MAX_INDEX_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap
MAX_SIG_BYTES = 1024
MAX_PACK_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
CATALOG_VERSIONS_FILE = ".catalog_versions.json"

Fetcher = Callable[[str, int | None], bytes]

_NUM_RE = re.compile(r"\d+")


class CatalogError(Exception):
    """Network, signature, schema, or integrity failure from the catalog."""


class CatalogSignatureError(CatalogError):
    """The signature does not verify (the only error worth a cache-busting retry)."""


@dataclass(frozen=True)
class CatalogEntry:
    """One verified extension package advertised by the signed catalog."""

    id: str
    name: str
    kind: str  # "node" | "locale" | "theme" | "pack"
    category: str
    version: str
    description: str
    author: str
    license: str
    has_eula: bool
    min_core: str
    file: str
    size: int
    sha256: str

    @property
    def url_path(self) -> str:
        return "/" + self.file.lstrip("/")

    @property
    def size_label(self) -> str:
        if self.size < 1024:
            return f"{self.size} B"
        if self.size < 1024 * 1024:
            return f"{self.size / 1024:.0f} KB"
        return f"{self.size / (1024 * 1024):.1f} MB"


def parse_version(version: str) -> tuple[int, ...]:
    """Extract numeric version tuple for ordering (e.g. '0.10.2' > '0.2.9')."""
    nums = tuple(int(m) for m in _NUM_RE.findall(version or ""))
    return nums or (0,)


def is_newer_version(remote: str, installed: str | None) -> bool:
    """True when `remote` is strictly newer than `installed`."""
    if not installed:
        return False
    return parse_version(remote) > parse_version(installed)


def load_recorded_versions(extensions_dir: str | Path) -> dict[str, str]:
    """Read catalog-installed versions from ``.catalog_versions.json``."""
    path = Path(extensions_dir) / CATALOG_VERSIONS_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in data.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }


def record_installed_version(
    extensions_dir: str | Path, pack_id: str, version: str
) -> None:
    """Persist the installed catalog version for `pack_id` (best-effort)."""
    if not pack_id or not version:
        return
    root = Path(extensions_dir)
    root.mkdir(parents=True, exist_ok=True)
    current = load_recorded_versions(root)
    current[str(pack_id)] = str(version)
    path = root / CATALOG_VERSIONS_FILE
    try:
        path.write_text(
            json.dumps(current, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def find_available_updates(
    entries: Iterable[CatalogEntry],
    installed_versions: Mapping[str, str | None],
) -> list[CatalogEntry]:
    """Return catalog entries strictly newer than their installed versions."""
    updates: list[CatalogEntry] = []
    for entry in entries:
        if entry.id not in installed_versions:
            continue
        if is_newer_version(entry.version, installed_versions[entry.id]):
            updates.append(entry)
    return updates


def installed_extension_versions(
    extensions_dir: str | Path,
) -> dict[str, str | None]:
    """Map every installed extension id -> its version (manifest, AST, or recorded)."""
    from lynceus.plugins.manifest import ExtensionManifest, ManifestError
    from lynceus.plugins.registry import ast_meta, manager

    ext_dir = Path(extensions_dir)
    recorded = load_recorded_versions(ext_dir)
    versions: dict[str, str | None] = {}

    for pack_id, manifest in manager.extension_manifests().items():
        versions[pack_id] = str(manifest.version) if manifest.version else recorded.get(pack_id)

    for info in manager.list_nodes():
        if info.source != "extension" or info.manifest is not None:
            continue
        ver = None
        if info.file_path:
            ver = ast_meta(Path(info.file_path)).get("NODE_VERSION") or None
        versions.setdefault(info.node_id, ver or recorded.get(info.node_id))

    if ext_dir.is_dir():
        for path in sorted(ext_dir.rglob("manifest.json")):
            if any(part.startswith(".") or part == "cache" for part in path.parent.parts):
                continue
            try:
                manifest = ExtensionManifest.load(path)
            except ManifestError:
                continue
            versions.setdefault(
                manifest.id,
                str(manifest.version) if manifest.version else recorded.get(manifest.id),
            )
        for path in sorted(ext_dir.rglob("*.py")):
            rel = path.relative_to(ext_dir)
            if any(part.startswith(".") or part == "cache" for part in rel.parts[:-1]):
                continue
            meta = ast_meta(path)
            node_id = meta.get("NODE_ID")
            if node_id:
                versions.setdefault(
                    node_id, meta.get("NODE_VERSION") or recorded.get(node_id)
                )

    return versions


def _default_fetch(url: str, limit: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT) as resp:
            if resp.status != 200:
                raise CatalogError(f"HTTP {resp.status} for {url}")
            data = resp.read(limit + 1) if limit is not None else resp.read()
    except urllib.error.HTTPError as exc:
        raise CatalogError(f"HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise CatalogError(f"Connection failed: {exc.reason}") from exc
    except OSError as exc:
        raise CatalogError(f"Network error: {exc}") from exc

    if limit is not None and len(data) > limit:
        raise CatalogError("Response exceeds maximum allowed size")
    return data


def _public_key(
    key_id: str, public_keys: dict[str, bytes] | None = None
) -> Ed25519PublicKey:
    """Embedded public key for `key_id`; never falls back to another key."""
    keys = public_keys if public_keys is not None else PUBLIC_KEYS
    pem = keys.get(key_id)
    if pem is None:
        raise CatalogError(f"clave desconocida / unknown signing key: {key_id}")
    try:
        key = serialization.load_pem_public_key(pem)
    except ValueError as exc:
        raise CatalogError(f"clave embebida inválida: {key_id}") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise CatalogError(f"la clave embebida no es Ed25519: {key_id}")
    return key


def _read_key_id(payload: bytes) -> str:
    """Parse the (still UNTRUSTED) index only to read ``key_id``.

    Nothing else from the parsed JSON is returned or used: ``key_id`` merely
    selects which embedded public key verifies the signature.
    """
    try:
        doc = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CatalogError("Catalog index is not valid JSON") from exc
    key_id = doc.get("key_id") if isinstance(doc, dict) else None
    if not isinstance(key_id, str) or not key_id.strip():
        raise CatalogError("índice sin key_id / index missing key_id")
    return key_id


def _verify_signed_payload(
    payload: bytes,
    signature_b64: bytes,
    public_keys: dict[str, bytes],
) -> dict:
    """Select the key by ``key_id``, verify over the RAW bytes, then parse.

    SECURITY: no field of the index is trusted before the signature verifies,
    except ``key_id``, which only chooses the key. The returned document is
    parsed from ``payload`` strictly AFTER verification succeeds.
    """
    key_id = _read_key_id(payload)  # (b) untrusted parse: key_id only
    pub = _public_key(key_id, public_keys)  # (c) unknown id -> CatalogError

    try:
        sig = base64.b64decode(signature_b64.strip(), validate=True)
    except Exception as exc:
        raise CatalogSignatureError("Invalid catalog signature encoding") from exc
    if len(sig) != 64:
        raise CatalogSignatureError("Invalid catalog signature length")

    try:
        pub.verify(sig, payload)  # (d) over the exact raw bytes
    except InvalidSignature as exc:
        raise CatalogSignatureError(
            "Catalog signature verification failed (firma inválida)"
        ) from exc

    # (e) only now is the content trustworthy.
    doc = json.loads(payload)
    if not isinstance(doc, dict):
        raise CatalogError("Catalog index root must be a JSON object")
    return doc


def fetch_index(
    base_url: str = EXTENSIONS_CATALOG_BASE_URL,
    *,
    public_keys: dict[str, bytes] | None = None,
    fetcher: Fetcher | None = None,
) -> dict:
    """Download, verify Ed25519 signature, and validate schema of v1/index.json."""
    keys = public_keys if public_keys is not None else PUBLIC_KEYS
    fetch = fetcher or _default_fetch
    base = base_url.rstrip("/")

    payload = fetch(f"{base}/v1/index.json", MAX_INDEX_BYTES)
    signature = fetch(f"{base}/v1/index.json.sig", MAX_SIG_BYTES)
    try:
        doc = _verify_signed_payload(payload, signature, keys)
    except CatalogSignatureError:
        # Handle transient CDN cache skew between index.json and index.json.sig.
        # Only signature failures are retried: an unknown/missing key_id or a
        # malformed index cannot be fixed by bypassing the cache.
        bust = int(time.time())
        payload = fetch(f"{base}/v1/index.json?cb={bust}", MAX_INDEX_BYTES)
        signature = fetch(f"{base}/v1/index.json.sig?cb={bust}", MAX_SIG_BYTES)
        doc = _verify_signed_payload(payload, signature, keys)

    if doc.get("schema") != 1:
        raise CatalogError(f"Unsupported catalog schema: {doc.get('schema')!r}")
    if not isinstance(doc.get("packs"), list):
        raise CatalogError("Catalog index is missing 'packs' list")
    return doc


def list_catalog(
    base_url: str = EXTENSIONS_CATALOG_BASE_URL,
    *,
    public_keys: dict[str, bytes] | None = None,
    fetcher: Fetcher | None = None,
) -> list[CatalogEntry]:
    """Return latest verified CatalogEntry per extension id, sorted cleanly."""
    doc = fetch_index(base_url, public_keys=public_keys, fetcher=fetcher)
    latest_by_id: dict[str, CatalogEntry] = {}

    for raw in doc["packs"]:
        if not isinstance(raw, dict):
            raise CatalogError(f"Invalid catalog pack entry: {raw!r}")
        try:
            entry = CatalogEntry(
                id=str(raw["id"]),
                name=str(raw.get("name") or raw["id"]),
                kind=str(raw.get("kind") or "pack"),
                category=str(raw.get("category") or ""),
                version=str(raw["version"]),
                description=str(raw.get("description") or ""),
                author=str(raw.get("author") or ""),
                license=str(raw.get("license") or ""),
                has_eula=bool(raw.get("has_eula", False)),
                min_core=str(raw.get("min_core") or ""),
                file=str(raw["file"]),
                size=int(raw["size"]),
                sha256=str(raw["sha256"]).strip().lower(),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CatalogError(f"Invalid catalog pack entry: {raw!r}") from exc

        prev = latest_by_id.get(entry.id)
        if prev is None or parse_version(entry.version) > parse_version(prev.version):
            latest_by_id[entry.id] = entry

    return sorted(
        latest_by_id.values(),
        key=lambda e: (e.kind, e.name.lower(), e.id.lower()),
    )


def download_and_install(
    entry: CatalogEntry,
    extensions_dir: str | Path,
    *,
    base_url: str = EXTENSIONS_CATALOG_BASE_URL,
    force: bool = True,
    fetcher: Fetcher | None = None,
) -> ImportResult:
    """Download an `.lxpkg`, verify size + SHA-256, and import it into LynceusScan."""
    if entry.size <= 0 or entry.size > MAX_PACK_BYTES:
        raise CatalogError(f"Invalid package size for {entry.id}: {entry.size}")
    fetch = fetcher or _default_fetch
    url = base_url.rstrip("/") + entry.url_path

    data = fetch(url, max(entry.size, MAX_PACK_BYTES))
    if len(data) != entry.size:
        raise CatalogError(
            f"Size mismatch for {entry.id}: expected {entry.size}, got {len(data)}"
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry.sha256:
        raise CatalogError(f"SHA-256 verification failed for {entry.id}")

    filename = Path(entry.file).name
    if not filename.lower().endswith(".lxpkg"):
        filename = f"{entry.id}.lxpkg"

    with tempfile.TemporaryDirectory(prefix="lynceus-cat-") as tmp:
        pkg_path = Path(tmp) / filename
        pkg_path.write_bytes(data)
        try:
            result = import_extension(pkg_path, extensions_dir, force=force)
        except ExtensionImportError as exc:
            raise CatalogError(f"Import failed for {entry.id}: {exc}") from exc
    record_installed_version(extensions_dir, entry.id, entry.version)
    return result
