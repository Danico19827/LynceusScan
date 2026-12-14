# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Filesystem session discovery, badge formatting, and tile-cache helpers for RunsPanel."""

from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


def _rp_attr(name: str, default):
    """Resolve an attribute through ``runs_panel`` when loaded (test-patch safe)."""
    mod = sys.modules.get("lynceus.ui.runs_panel")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _is_session_dir(path: Path) -> bool:
    """Match the controller's session-directory discovery rule."""
    if not (path.is_dir() and path.name and path.name[0].isdigit()):
        return False
    # Tiling seeds under cache/ are not sessions.
    if "cache" in [p.lower() for p in path.parts]:
        return False
    # Per-run temp tile dirs hold per-source folders named by hash, which
    # may start with a digit: never sessions (the sweep deletes them).
    if any(p.startswith("_tiles_tmp_") for p in path.parts):
        return False
    return True


def _session_children(session: Path) -> list[Path]:
    """Child entries of a session, tolerating mid-refresh deletion."""
    try:
        return sorted(
            session.iterdir(),
            key=lambda p: (p.is_dir(), p.name.lower()),
        )
    except OSError:
        return []


def _sessions_in(folder: Path) -> list[Path]:
    """Session directories below a folder (best-effort, guarded)."""
    is_session_fn = _rp_attr("_is_session_dir", _is_session_dir)
    found: list[Path] = []
    stack = [folder]
    while stack:
        directory = stack.pop()
        try:
            children = sorted(directory.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if not child.is_dir() or child.name.startswith("."):
                    continue
                if child.name.startswith("_tiles_tmp_"):
                    continue
            except OSError:
                continue
            try:
                if is_session_fn(child):
                    found.append(child)
                else:
                    stack.append(child)
            except OSError:
                continue
    return found


def _rmtree_onerror(func, path, _exc_info) -> None:
    """rmtree retry for read-only files (Windows refuses them outright)."""
    try:
        Path(path).chmod(stat.S_IWRITE)
    except OSError:
        pass
    func(path)


def _remove_session_dir(path: Path) -> None:
    """Delete a session directory or raise with the cause."""
    shutil_mod = _rp_attr("shutil", shutil)
    onerror_fn = _rp_attr("_rmtree_onerror", _rmtree_onerror)
    shutil_mod.rmtree(path, onerror=onerror_fn)
    if Path(path).exists():
        raise OSError(f"Directory still exists after deletion: {path}")


def _tiles_cache_dirs(root: Path, max_depth: int = 4) -> list[Path]:
    """Every cache/ dir under the output root, at any nesting level."""
    found: list[Path] = []
    stack = [(root, 0)]
    while stack:
        directory, depth = stack.pop()
        try:
            children = list(directory.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if not child.is_dir() or child.name.startswith("."):
                    continue
            except OSError:
                continue
            if child.name == "cache":
                found.append(child)
            elif depth < max_depth:
                stack.append((child, depth + 1))
    return found


def _cache_size_label(size: int) -> str:
    if size >= 1024**3:
        return f"{size / 1024**3:.1f} GB"
    return f"{size / 1024**2:.1f} MB"


def _iter_cache_files(root: Path, stop=None):
    """Yield ``(path, size)`` for files under tile caches (best-effort)."""
    cache_dirs_fn = _rp_attr("_tiles_cache_dirs", _tiles_cache_dirs)
    for cache in cache_dirs_fn(root):
        try:
            children = list(cache.rglob("*"))
        except OSError:
            continue
        for path in children:
            if stop is not None and stop():
                return
            try:
                if path.is_file():
                    yield path, path.stat().st_size
            except OSError:
                continue


def _tiles_cache_size(root: Path, stop=None) -> int:
    """Total bytes under all tile caches (best-effort)."""
    iter_fn = _rp_attr("_iter_cache_files", _iter_cache_files)
    total = 0
    for _path, size in iter_fn(root, stop):
        total += size
    return total


def _unlink_cache_file(target: Path) -> tuple[bool, int]:
    """Unlink a single cached file (clearing read-only bit if needed)."""
    try:
        size = target.stat().st_size
    except OSError:
        size = 0
    try:
        target.unlink(missing_ok=True)
        return True, size
    except OSError:
        try:
            target.chmod(stat.S_IWRITE)
            target.unlink(missing_ok=True)
            return True, size
        except OSError:
            return False, 0


def _purge_cache_dirs(
    root: Path,
    stop=None,
    on_progress: Callable[[int], None] | None = None,
    run_active: Callable[[], bool] | None = None,
) -> tuple[int, int, int]:
    """Delete every tile cache dir; return ``(errors, files, bytes)``."""
    errors = files = freed = 0
    checked = 0
    cache_dirs_fn = _rp_attr("_tiles_cache_dirs", _tiles_cache_dirs)

    def _aborted() -> bool:
        try:
            if stop is not None and stop():
                return True
            return bool(run_active is not None and run_active())
        except Exception:
            return False

    for cache in cache_dirs_fn(root):
        if _aborted():
            break
        seen_dirs: list[Path] = []
        finished = True
        try:
            for dirpath, dirnames, filenames in os.walk(cache, topdown=True):
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                here = Path(dirpath)
                seen_dirs.append(here)
                for name in filenames:
                    ok, size = _unlink_cache_file(here / name)
                    if not ok:
                        errors += 1
                        continue
                    files += 1
                    freed += size
                    checked += 1
                    if checked % 512 == 0:
                        if on_progress is not None:
                            try:
                                on_progress(files)
                            except Exception:
                                pass
                        if _aborted():
                            finished = False
                            break
                if not finished:
                    break
        except OSError:
            errors += 1
        for directory in sorted(
            seen_dirs, key=lambda p: len(p.parts), reverse=True
        ):
            try:
                directory.rmdir()
            except OSError:
                pass
        try:
            if Path(cache).exists():
                errors += 1
        except OSError:
            errors += 1
    return errors, files, freed


def open_in_file_explorer(path: Path) -> None:
    """Open a path in the operating system's file explorer."""
    target = str(path)
    try:
        if sys.platform == "win32":
            os.startfile(target)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])
    except OSError:
        pass


def _open_dir(path: Path) -> None:
    is_session_fn = _rp_attr("_is_session_dir", _is_session_dir)
    open_fn = _rp_attr("open_in_file_explorer", open_in_file_explorer)
    # Opening a whole run lands directly on its products folder.
    if is_session_fn(path):
        artifacts = path / "artifacts"
        if artifacts.is_dir():
            path = artifacts
    # Open the parent directory when the target is a file.
    if path.is_file():
        open_fn(path.parent)
    else:
        open_fn(path)


def _group_origins(
    origins: dict[Path, list[Path]], root: Path
) -> list[tuple[str, list[tuple[str, list[Path]]]]]:
    """Nest origins as ``[(group, [(source, [sessions])])]`` for the tree."""
    grouped: dict[str, dict[str, list[Path]]] = {}
    for origin, sessions in origins.items():
        try:
            rel = origin.relative_to(root)
        except ValueError:
            continue
        parts = rel.parts
        if not parts:
            group, source = "", ""
        elif len(parts) == 1:
            group, source = parts[0], ""
        else:
            group, source = parts[0], parts[1]
        target = grouped.setdefault(group, {}).setdefault(source, [])
        for session in sessions:
            if session not in target:
                target.append(session)
    ordered = []
    for group in sorted(grouped, key=lambda g: (g != "", g.lower())):
        sources = sorted(grouped[group].items(), key=lambda kv: kv[0].lower())
        ordered.append((group, sources))
    return ordered


def _read_json_dict(path: Path) -> dict | None:
    """Best-effort JSON object reader; returns None on missing/invalid data."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _parse_quality_summary(session: Path) -> tuple[str | None, int | None]:
    """Extract ``(verdict, products_written)`` from ``quality_report.json``."""
    report = _read_json_dict(session / "quality_report.json")
    if report is None:
        return None, None
    verdict = (
        report["verdict"] if report.get("verdict") in ("PASS", "FAIL") else None
    )
    counts = report.get("counts") or {}
    products = (
        counts["products_written"]
        if isinstance(counts, dict)
        and isinstance(counts.get("products_written"), int)
        else None
    )
    return verdict, products


def _extract_source_names(meta: dict) -> list[str]:
    """Deduplicated source file basenames from ``session_meta.json``."""
    files: list[str] = []
    entries = meta.get("sources")
    if isinstance(entries, list):
        for entry in entries:
            name = entry.get("file") if isinstance(entry, dict) else entry
            if isinstance(name, str) and name.strip():
                base = Path(name.strip()).name
                if base and base not in files:
                    files.append(base)
    if not files:
        single = meta.get("source_file")
        if isinstance(single, str) and single.strip():
            base = Path(single.strip()).name
            if base:
                files.append(base)
    return files


def _format_source_summary(files: list[str]) -> str | None:
    """Compact source list (up to 2 names + ``+N`` overflow)."""
    if not files:
        return None
    shown = ", ".join(files[:2])
    if len(files) > 2:
        shown += f" +{len(files) - 2}"
    return shown


def _parse_meta_summary(
    session: Path, verdict: str | None
) -> tuple[str | None, str | None, bool]:
    """Extract ``(status, source_summary, cancelled)`` from ``session_meta.json``."""
    meta = _read_json_dict(session / "session_meta.json")
    if meta is None:
        return None, None, False
    cancelled = meta.get("pipeline_status") == "cancelled"
    status: str | None = None
    if verdict is None and not cancelled:
        raw = meta.get("pipeline_status")
        if isinstance(raw, str) and raw.strip():
            status = raw.strip().upper()
    source = _format_source_summary(_extract_source_names(meta))
    return status, source, cancelled


def _parse_execution_mode(session: Path) -> str | None:
    """Return ``execution_mode`` from quality_report or session_meta when present."""
    report = _read_json_dict(session / "quality_report.json")
    if report:
        execution = report.get("execution")
        if isinstance(execution, dict):
            mode = execution.get("execution_mode")
            if isinstance(mode, str) and mode.strip():
                return mode.strip()
    meta = _read_json_dict(session / "session_meta.json")
    if meta:
        mode = meta.get("execution_mode")
        if isinstance(mode, str) and mode.strip():
            return mode.strip()
    return None


def _session_project_label(session: Path, unsaved_label: str = "Unsaved project") -> str:
    """Project name recorded in ``session_meta.json`` (or fallback label)."""
    meta = _read_json_dict(session / "session_meta.json")
    if meta:
        name = str(meta.get("project_name") or "").strip()
        if name:
            return name
        ppath = str(meta.get("project_path") or "").strip()
        if ppath:
            return Path(ppath).stem or ppath
    return unsaved_label


def _session_workflow_tags(session: Path) -> list[str]:
    """Workflow domain tags from ``session_meta.json`` (inferred for legacy runs)."""
    meta = _read_json_dict(session / "session_meta.json")
    if not meta:
        return []
    raw_tags = meta.get("workflow_tags")
    if isinstance(raw_tags, list) and raw_tags:
        return [str(x) for x in raw_tags if str(x).strip()]
    mods = meta.get("nodes") or []
    tags: set[str] = set()
    for mod in mods:
        m = str(mod or "").lower()
        if ".lidar." in m:
            tags.add("LiDAR")
        elif ".raster." in m or "forestry" in m:
            tags.add("Raster")
        elif ".vector." in m:
            tags.add("Vector")
        elif ".table." in m or "open_meteo" in m:
            tags.add("Table")
        elif ".ml." in m:
            tags.add("ML")
        elif ".flow." in m:
            tags.add("Flow")
    return sorted(tags)


def _session_date_label(session: Path) -> str:
    """ISO date ``YYYY-MM-DD`` derived from session folder name or mtime."""
    name = session.name
    if len(name) >= 8 and name[:8].isdigit():
        return f"{name[:4]}-{name[4:6]}-{name[6:8]}"
    try:
        import datetime

        return datetime.date.fromtimestamp(session.stat().st_mtime).isoformat()
    except OSError:
        return "Unknown"


def _session_time_label(session: Path) -> str:
    """Compact ``HH:MM (dd/mm)`` timestamp when session name is ``YYYYMMDD_HHMMSS``."""
    name = session.name
    if len(name) >= 15 and name[:8].isdigit() and name[8] == "_" and name[9:15].isdigit():
        return f"{name[9:11]}:{name[11:13]} ({name[6:8]}/{name[4:6]})"
    return name


def _session_status_label(session: Path) -> tuple[str | None, bool]:
    """Return ``(label, is_failed)`` separating task failures from mixed-CRS notices."""
    report = _read_json_dict(session / "quality_report.json")
    verdict, _products = _parse_quality_summary(session)
    status, _source, cancelled = _parse_meta_summary(session, verdict)
    if cancelled:
        return "CANCELLED", False
    if verdict == "FAIL" and report is not None:
        perf = report.get("performance") or {}
        evaluation = report.get("evaluation") or {}
        failed_criteria = [
            k
            for k, v in evaluation.items()
            if isinstance(v, dict) and v.get("result") == "fail"
        ]
        if (
            int(perf.get("tasks_failed") or 0) == 0
            and failed_criteria == ["crs_single"]
        ):
            return "OK (mixed CRS)", False
        return "FAIL", True
    if verdict == "PASS":
        return "PASS", False
    if status == "FAILED":
        return "FAIL", True
    return status, False


def _session_matches_category(session: Path, category: str) -> bool:
    """Quick category/status filter predicate for RunsPanel."""
    cat = (category or "all").strip().lower()
    if cat in ("", "all"):
        return True
    if cat == "failed":
        _label, is_failed = _session_status_label(session)
        return is_failed
    tags = {tag.lower() for tag in _session_workflow_tags(session)}
    return cat in tags


def _group_sessions_by(
    sessions: list[Path],
    mode: str = "project",
    *,
    unsaved_label: str = "Unsaved project",
    no_source_label: str = "No LiDAR source",
) -> list[tuple[str, list[Path]]]:
    """Group flat session paths by ``project`` (default), ``source``, or ``date``."""
    buckets: dict[str, list[Path]] = {}
    for session in sessions:
        if mode == "date":
            key = _session_date_label(session)
        elif mode == "source":
            meta = _read_json_dict(session / "session_meta.json") or {}
            src = _format_source_summary(_extract_source_names(meta))
            key = src or no_source_label
        else:
            key = _session_project_label(session, unsaved_label=unsaved_label)
        buckets.setdefault(key, []).append(session)
    for items in buckets.values():
        items.sort(key=lambda p: p.name, reverse=True)
    if mode == "date":
        return sorted(buckets.items(), key=lambda kv: kv[0], reverse=True)
    return sorted(
        buckets.items(),
        key=lambda kv: (kv[0] in (unsaved_label, no_source_label), kv[0].lower()),
    )


def _session_badge(session: Path) -> str:
    """One-line session summary: status · time · workflow/source · N products."""
    _verdict, products = _parse_quality_summary(session)
    lead, _is_failed = _session_status_label(session)
    meta = _read_json_dict(session / "session_meta.json") or {}
    source = _format_source_summary(_extract_source_names(meta))
    tags = _session_workflow_tags(session)
    parts = [lead, _session_time_label(session)]
    if tags:
        parts.append("/".join(tags[:2]))
    if source:
        parts.append(source)
    if products is not None:
        parts.append(f"{products} products")
    mode = _parse_execution_mode(session)
    if mode == "cache_only":
        parts.append("cached")
    elif mode == "partial_cache":
        parts.append("partial cache")
    return " · ".join(part for part in parts if part)


def _collect_sessions_in(
    directory: Path, origins: dict[Path, list[Path]]
) -> None:
    """Register each session under its containing directory."""
    is_session_fn = _rp_attr("_is_session_dir", _is_session_dir)
    try:
        children = sorted(directory.iterdir())
    except OSError as exc:
        logger.warning("Runs collect skipped %s: %s", directory, exc)
        return
    for child in children:
        try:
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.name.startswith("_tiles_tmp_"):
                continue
            if child.name in ("cache", "artifacts"):
                continue
        except OSError:
            continue
        try:
            is_session = is_session_fn(child)
        except OSError:
            continue
        if is_session:
            origins.setdefault(directory, []).append(child)
        else:
            _collect_sessions_in(child, origins)
    sessions = origins.get(directory)
    if sessions:
        try:
            sessions.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        except OSError:
            pass
