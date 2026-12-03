# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Project templates (domain, no Qt).

A template is a plain ``.lynx`` project document with an embedded ``template``
metadata block (name, description, author, version, tags). Extra top-level
keys are ignored by ``project.load_project`` / canvas ``restore_graph``, so a
template stays a valid project you can also open directly.

Two sources (bundled first, then user-authored):
  - ``templates/`` next to the repo/app (shipped, read-only);
  - ``<data>/templates/`` (``%APPDATA%/LynceusScan/templates`` on Windows),
    where "Save as Template" lands.

Opening a template always starts an untitled copy: the caller must load the
document but keep ``_project_path`` empty, so the first save prompts Save As
and the template file itself is never overwritten.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from lynceus import project as project_io
from lynceus.plugins.store import data_root
from lynceus.resources import resource_path

logger = logging.getLogger(__name__)

TEMPLATE_META_KEY = "template"
USER_TEMPLATES_SUBDIR = "templates"

BUNDLED_TEMPLATES_DIR = resource_path(USER_TEMPLATES_SUBDIR)
"""Shipped read-only templates (``templates/`` at the repo/app root)."""


def user_templates_dir() -> Path:
    """Writable per-user templates dir (created on demand)."""
    return data_root() / USER_TEMPLATES_SUBDIR


def save_target_dir(
    bundled_dir: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> Path:
    """Where "Save as Template" lands: the bundled root folder when it is
    writable (dev checkout, so authored templates ship with the app),
    otherwise the per-user dir (installed app, read-only program folder)."""
    import os

    bundled = Path(bundled_dir) if bundled_dir else BUNDLED_TEMPLATES_DIR
    try:
        bundled.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    else:
        if bundled.is_dir() and os.access(bundled, os.W_OK):
            return bundled
    target = Path(user_dir) if user_dir else user_templates_dir()
    target.mkdir(parents=True, exist_ok=True)
    return target


@dataclass(frozen=True)
class TemplateInfo:
    """One discovered template: metadata + source + validation state."""

    name: str
    description: str
    author: str
    version: str
    tags: tuple = ()
    path: str = ""
    source: str = "user"  # "bundled" | "user"
    node_count: int = 0
    valid: bool = True
    error: str = ""
    loadable: bool = True


def _resolve_i18n_entry(i18n: object, active_lang: str) -> dict:
    """Return the best matching language dict from ``template.i18n``."""
    if not isinstance(i18n, dict) or not active_lang:
        return {}
    code = active_lang.strip().lower()
    if not code or code == "en":
        return {}
    by_lower = {
        k.lower(): v
        for k, v in i18n.items()
        if isinstance(k, str) and isinstance(v, dict)
    }
    if code in by_lower:
        return by_lower[code]
    if "-" in code:
        base_code = code.split("-", 1)[0]
        if base_code in by_lower:
            return by_lower[base_code]
    return {}


def template_metadata(
    doc: dict, path: Path, lang: str | None = None
) -> dict:
    """Metadata block of a template document with localization + English fallback."""
    from lynceus.plugins.locale import locale_manager

    meta = doc.get(TEMPLATE_META_KEY)
    if not isinstance(meta, dict):
        meta = {}
    base_name = str(meta.get("name") or doc.get("name") or path.stem)
    base_desc = str(meta.get("description") or "")
    author = str(meta.get("author") or "")
    version = str(meta.get("version") or "")
    raw_tags = meta.get("tags") or ()
    base_tags = tuple(t for t in raw_tags if isinstance(t, str) and t.strip())

    active_lang = (
        str(lang).strip() if lang is not None else locale_manager.language
    ) or "en"
    loc = _resolve_i18n_entry(meta.get("i18n"), active_lang)

    def _pick_text(field: str, fallback: str) -> str:
        val = loc.get(field)
        if isinstance(val, str) and val.strip():
            return val
        if fallback and lang is None and active_lang.lower() != "en":
            return locale_manager.translate(fallback)
        return fallback

    name = _pick_text("name", base_name)
    description = _pick_text("description", base_desc)
    loc_tags = loc.get("tags")
    if isinstance(loc_tags, list) and loc_tags:
        tags = tuple(t for t in loc_tags if isinstance(t, str) and t.strip()) or base_tags
    else:
        tags = base_tags

    return {
        "name": name,
        "description": description,
        "author": author,
        "version": version,
        "tags": tags,
    }


def list_templates(
    user_dir: str | Path | None = None,
    bundled_dir: str | Path | None = None,
    lang: str | None = None,
) -> list[TemplateInfo]:
    """Discover templates in both sources (bundled first, then user).

    Invalid documents are reported (valid=False) instead of raising, so the
    picker can show them with an error badge.
    """
    found: list[TemplateInfo] = []
    sources = (
        ("bundled", Path(bundled_dir) if bundled_dir else BUNDLED_TEMPLATES_DIR),
        ("user", Path(user_dir) if user_dir else user_templates_dir()),
    )
    for source, directory in sources:
        if source == "user":
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Templates dir not writable (%s): %s", directory, exc)
                continue
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f"*{project_io.PROJECT_SUFFIX}")):
            found.append(_inspect(path, source, lang=lang))
    return found


def _inspect(path: Path, source: str, lang: str | None = None) -> TemplateInfo:
    try:
        doc = project_io.load_project(path)
    except project_io.ProjectError as exc:
        return TemplateInfo(
            name=path.stem,
            description="",
            author="",
            version="",
            path=str(path),
            source=source,
            valid=False,
            error=str(exc),
            loadable=False,
        )
    meta = template_metadata(doc, path, lang=lang)
    missing = project_io.validate_nodes(doc)
    if missing:
        return TemplateInfo(
            valid=False,
            error=(
                "Missing node(s): " + ", ".join(missing[:5])
                + ("..." if len(missing) > 5 else "")
            ),
            node_count=len(doc.get("nodes", [])),
            path=str(path),
            source=source,
            **meta,
        )
    return TemplateInfo(
        node_count=len(doc.get("nodes", [])),
        path=str(path),
        source=source,
        **meta,
    )


def build_template_doc(graph: dict, meta: dict) -> dict:
    """Project document for "Save as Template": graph + metadata block."""
    tags = meta.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    doc = dict(graph)
    doc["name"] = meta.get("name") or "template"
    block = {
        "name": meta.get("name") or "template",
        "description": meta.get("description") or "",
        "author": meta.get("author") or "",
        "version": meta.get("version") or "",
        "tags": [str(t) for t in tags],
    }
    if isinstance(meta.get("i18n"), dict) and meta["i18n"]:
        block["i18n"] = dict(meta["i18n"])
    doc[TEMPLATE_META_KEY] = block
    return doc


def template_file_name(name: str) -> str:
    """Safe ``.lynx`` file name for a template title."""
    slug = "".join(c if (c.isalnum() or c in ("-", "_", " ")) else "_" for c in name)
    slug = "_".join(slug.split()).strip("_") or "template"
    return f"{slug}{project_io.PROJECT_SUFFIX}"


def _iter_doc_nodes(doc: dict):
    """Yield every node dict in ``doc``, recursing into Group subgraphs."""
    for node in doc.get("nodes", []):
        if not isinstance(node, dict):
            continue
        yield node
        cfg = node.get("config")
        if isinstance(cfg, dict) and isinstance(cfg.get("subgraph"), dict):
            yield from _iter_doc_nodes(cfg["subgraph"])


def partition_template_files(doc: dict) -> tuple[list[str], list[str]]:
    """Split the file paths referenced in a project doc (existing, missing).

    Scans every node config for the generic ``file_path``/``files`` keys the
    file-backed input widgets capture (Load LAS/LAZ, Input Raster, Input
    Table/GeoPackage). Order-stable and de-duplicated across nodes; existence
    is checked on disk. Qt-free, so it doubles as a pure testable helper for
    the "template on another machine" case (item 45).
    """
    seen: set[str] = set()
    existing: list[str] = []
    missing: list[str] = []
    for node in _iter_doc_nodes(doc):
        config = node.get("config")
        if not isinstance(config, dict):
            continue
        candidates: list[str] = []
        fp = config.get("file_path")
        if isinstance(fp, str) and fp:
            candidates.append(fp)
        files = config.get("files")
        if isinstance(files, list):
            candidates.extend(
                f for f in files if isinstance(f, str) and f
            )
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            if Path(path).is_file():
                existing.append(path)
            else:
                missing.append(path)
    return existing, missing


def strip_missing_files(doc: dict, missing: set[str]) -> int:
    """Drop missing path references from node configs; returns count removed.

    Leaves every existing path untouched so a template opened on a second
    device keeps working out of the box for whatever survived; the paths the
    operator must re-pick are emptied in the config (nodes open file-less)
    and reported by the caller in one notice.
    """
    removed = 0
    for node in _iter_doc_nodes(doc):
        config = node.get("config")
        if not isinstance(config, dict):
            continue
        fp = config.get("file_path")
        if isinstance(fp, str) and fp in missing:
            config.pop("file_path", None)
            removed += 1
        files = config.get("files")
        if isinstance(files, list):
            kept = [f for f in files if f not in missing]
            if len(kept) != len(files):
                removed += len(files) - len(kept)
                if kept:
                    config["files"] = kept
                else:
                    config.pop("files", None)
    return removed
