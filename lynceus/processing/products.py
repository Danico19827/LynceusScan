# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Catalog of visualizable products produced by a run.

Flattens pipeline output payloads (``{iid: payload}``) into a list of
``OutputProduct`` records with their canonical viewer. The live gallery,
past-session reconstruction and the QGIS project exporter share this
catalog, so a product is classified exactly once.

Rules:
- Products require a known viewer (raster/vector/CSV/point cloud/JSON);
  non-file payload metadata and external input paths are discarded.
- This module is Qt-free; it only builds product records.

The UI layer performs final viewer-registry confirmation through
``viewers_for``. QGIS project generation reads the catalog from disk after
the end-of-run sweep, never from the live payloads.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import json
import os

_RASTER_EXT = {".tif", ".tiff", ".vrt"}
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
# No SHP: the viewer reads GPKG/GeoJSON with stdlib+shapely (no PROJ);
# SHP support would pull the geopandas/pyogrio stack back into the GUI
# process, which crashes natively next to rasterio's PROJ.
_VECTOR_EXT = {".gpkg", ".geojson"}
_TABLE_EXT = {".csv", ".txt"}
_POINT_CLOUD_EXT = {".las", ".laz"}
_MESH_EXT = {".glb"}
_JSON_EXT = {".json"}

VIEWER_KIND_LABELS = {
    "raster": "Raster",
    "image": "Image",
    "vector": "Vector",
    "table_csv": "Table",
    "point_cloud": "Point Cloud",
    "mesh_3d": "3D Mesh",
    "json": "JSON",
}
"""English display labels for canonical viewer ids (UI translates them)."""


def viewer_kind_label(viewer: str) -> str:
    """English label for a viewer id (falls back to the id itself)."""
    return VIEWER_KIND_LABELS.get(viewer, viewer)


# Payload keys that do NOT represent products:
# - "node"/"kind": emitter metadata
# - "source_file": original EXTERNAL path of an input (not a session artifact)
# - "warnings"/"count": barrier metadata
# - "tiles": handled separately (point cloud product)
# - "tile_id"/"output"/"result": tile-task remnants, not barrier products.
_SKIP_KEYS = {
    "node",
    "kind",
    "index",
    "area_m2",
    "source_file",
    "warnings",
    "count",
    "display_name",
    "tiles",
    "tile_id",
    "output",
    "result",
}


@dataclass(frozen=True)
class OutputProduct:
    """A final run product ready for visualization."""

    iid: str
    node_name: str
    name: str
    viewer: str
    path: str | None = None
    tiles: tuple[dict | str, ...] = ()
    size: int = 0
    payload_key: str = "file"
    qml: str | None = None  # basename of the generated .qml sidecar
    segment: str | None = None  # "Segment 1/5" when produced by a segment batch
    segment_index: int | None = None  # numeric batch index for gallery ordering
    flow: tuple = ()  # lineage segments (see compute_flow_segments)


def display_labels(
    bases: list[str], paths: list[str | None], iids: list[str]
) -> list[str]:
    """Gallery/preview label per product.

    Basename by default; products sharing a basename with a sibling show
    their path relative to the common root of that colliding group instead,
    so branch-scoped twins read as ``d1/dtm_mosaic.tif`` vs
    ``d2/dtm_mosaic.tif`` without being polluted by external source paths.
    Pathless duplicates fall back to the instance id. Paths are never
    translated.
    """
    counts = Counter(bases)
    common_by_base: dict[str, str] = {}
    for base_key, cnt in counts.items():
        if cnt < 2:
            continue
        group_paths = [
            p for b, p in zip(bases, paths, strict=False) if b == base_key and p
        ]
        try:
            common_by_base[base_key] = (
                os.path.commonpath(group_paths) if group_paths else ""
            )
        except ValueError:
            common_by_base[base_key] = ""

    labels = []
    for base, path, iid in zip(bases, paths, iids, strict=False):
        if counts[base] < 2:
            labels.append(base)
            continue
        common = common_by_base.get(base, "")
        if path and common and path != common:
            rel = os.path.relpath(path, common)
            if rel in ("", "."):
                labels.append(f"{base} — {iid}")
            elif base != Path(path).name:
                parent_str = str(Path(rel).parent)
                rel_dir = "" if parent_str in ("", ".") else parent_str
                labels.append(f"{base} ({rel_dir})" if rel_dir else f"{base} — {iid}")
            else:
                labels.append(rel)
        else:
            labels.append(f"{base} — {iid}")
    return labels


def compute_flow_segments(
    node_info: dict[str, str],
    edges: list | None = None,
    custom_labels: dict[str, str] | None = None,
    source_files: dict[str, str] | None = None,
) -> dict[str, tuple]:
    """Upstream → self → downstream lineage per instance.

    ``node_info`` maps instance ids to registry names; ``edges`` are
    ``(src_iid, dst_iid, ...)`` canvas connections. Each segment is
    ``(iid, key, filename, is_self)`` where ``key`` is the custom label
    when the user renamed the node, else the registry name, and
    ``filename`` annotates file-backed nodes (loaders/inputs) with their
    source basename. Render with :func:`render_flow`.
    """
    custom_labels = custom_labels or {}
    source_files = source_files or {}
    preds: dict[str, list[str]] = {}
    succs: dict[str, list[str]] = {}
    for edge in edges or []:
        src, dst = edge[0], edge[1]
        preds.setdefault(dst, []).append(src)
        succs.setdefault(src, []).append(dst)
        preds.setdefault(src, preds.get(src, []))
        succs.setdefault(dst, succs.get(dst, []))

    def _key(nid: str) -> str:
        return custom_labels.get(nid) or node_info.get(nid, nid)

    # Display names shared by several instances are qualified globally so
    # twin branches read apart in every chain (render_flow additionally
    # qualifies duplicates inside hand-built chains).
    shared = {
        key for key, count in Counter(_key(i) for i in node_info).items()
        if count > 1
    }

    def _walk(start: str, graph: dict[str, list[str]]) -> list[str]:
        seen: list[str] = []
        seen_set = {start}
        stack = [start]
        while stack:
            node = stack.pop()
            for nxt in graph.get(node, []):
                if nxt not in seen_set:
                    seen_set.add(nxt)
                    seen.append(nxt)
                    stack.append(nxt)
        return seen

    flows: dict[str, tuple] = {}
    for iid in node_info:
        up = _walk(iid, preds)
        down = _walk(iid, succs)
        chain = list(reversed(up)) + [iid] + down
        segments = []
        for nid in chain:
            key = _key(nid)
            if key in shared:
                key = f"{key} · {nid}"
            segments.append(
                (nid, key, source_files.get(nid), nid == iid)
            )
        flows[iid] = tuple(segments)
    return flows


def render_flow(segments: tuple, tr=None) -> str:
    """Render lineage segments as ``Load (vuelo.laz) → [Generate DTM]``.

    The producing node is bracketed; file-backed nodes carry their source
    basename; display names shared by several instances are qualified with
    the instance id so twin branches read apart. ``tr`` translates names.
    """
    tr = tr or (lambda s: s)
    keys = Counter(seg[1] for seg in segments)
    parts = []
    for nid, key, filename, is_self in segments:
        label = tr(key)
        if keys[key] > 1:
            label = f"{label} · {nid}"
        if filename:
            label = f"{label} ({filename})"
        if is_self:
            label = f"[{label}]"
        parts.append(label)
    return " → ".join(parts)


def viewer_for_path(path: str) -> str | None:
    """Resolve the canonical viewer from a file extension."""
    ext = Path(path).suffix.lower()
    if ext in _RASTER_EXT:
        return "raster"
    if ext in _IMAGE_EXT:
        return "image"
    if ext in _VECTOR_EXT:
        return "vector"
    if ext in _TABLE_EXT:
        return "table_csv"
    if ext in _POINT_CLOUD_EXT:
        return "point_cloud"
    if ext in _MESH_EXT:
        return "mesh_3d"
    if ext in _JSON_EXT:
        return "json"
    return None


def _resolve_product_display_name(
    path_obj: Path,
    payload: dict | None = None,
    custom_label: str = "",
) -> str:
    """Resolve human-readable product name, enriching spectral indices with their index code."""
    base_name = path_obj.name
    if isinstance(payload, dict):
        explicit = str(payload.get("display_name") or "").strip()
        if explicit:
            base_name = explicit
    if base_name == path_obj.name and path_obj.name.lower() == "vegetation_index.tif":
        idx_code = ""
        if isinstance(payload, dict):
            idx_code = str(payload.get("index") or "").strip()
        if not idx_code:
            for meta_cand in (
                path_obj.with_suffix(".meta.json"),
                Path(f"{path_obj}.meta.json"),
            ):
                if meta_cand.is_file():
                    idx_code = str(_read_json(meta_cand).get("index") or "").strip()
                    if idx_code:
                        break
        if not idx_code and path_obj.is_file():
            try:
                if path_obj.stat().st_size > 128:
                    import rasterio

                    with rasterio.open(str(path_obj)) as ds:
                        descs = ds.descriptions or ()
                        if descs and descs[0]:
                            idx_code = str(descs[0]).strip()
            except Exception:
                pass
        if idx_code:
            base_name = f"{idx_code.upper()} (Spectral Index)"
    if custom_label and custom_label.lower() not in base_name.lower():
        return f"{custom_label} · {base_name}"
    return base_name


def product_for_path(path: str | None, node_name: str) -> OutputProduct | None:
    """Build a previewable product for an arbitrary file (Qt-free).

    Bridge mode (File → Open Preview, past-session browsing): any existing
    file with a known viewer opens directly, with no pipeline, session, or
    copy involved. Missing files and unknown extensions yield None, following
    the same ghost rule as run products.
    """
    if not path or not isinstance(path, str):
        return None
    path_obj = Path(path)
    if not path_obj.is_file():
        return None
    viewer = viewer_for_path(path)
    if viewer is None:
        return None
    return OutputProduct(
        iid=f"external:{path}",
        node_name=node_name,
        name=_resolve_product_display_name(path_obj),
        viewer=viewer,
        path=path,
        size=_file_size(path),
        payload_key="external",
    )


def _registry_node_name(module_id: str) -> str:
    """Best-effort registry display name (module id fallback)."""
    try:
        from lynceus.plugins.registry import manager

        info = manager.node_info(module_id)
        if info is not None and getattr(info, "name", ""):
            return info.name
    except Exception:
        pass
    return module_id


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _source_maps(meta: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Session sources as (basenames for lineage, full paths for previews)."""
    source_files: dict[str, str] = {}
    source_paths: dict[str, str] = {}
    sources = meta.get("sources") if isinstance(meta, dict) else None
    if isinstance(sources, list):
        for entry in sources:
            if not isinstance(entry, dict):
                continue
            iid = entry.get("iid")
            path = entry.get("file")
            if isinstance(iid, str) and isinstance(path, str) and path:
                source_files[iid] = Path(path).name
                source_paths[iid] = path
    return source_files, source_paths


def _state_products(
    session_dir: Path,
    *,
    segment: str | None = None,
    segment_index: int | None = None,
    include_sources: bool = True,
) -> list[OutputProduct]:
    """Flatten one mini-session's state (root, segment or final)."""
    state = _read_json(session_dir / "session_state.json")
    outputs = state.get("node_outputs") or {}
    if not isinstance(outputs, dict):
        return []
    modules = state.get("node_modules") or {}
    node_info = {
        iid: _registry_node_name(mod)
        for iid, mod in modules.items()
        if isinstance(mod, str) and mod
    }
    for iid in outputs:
        node_info.setdefault(iid, str(iid))
    source_files, source_paths = _source_maps(
        _read_json(session_dir / "session_meta.json")
    )
    return flatten_outputs(
        outputs,
        node_info,
        segment=segment,
        segment_index=segment_index,
        source_files=source_files,
        source_paths=source_paths if include_sources else None,
    )


def _dedupe(products: list[OutputProduct]) -> list[OutputProduct]:
    seen: set[tuple] = set()
    unique: list[OutputProduct] = []
    for product in products:
        key = (
            product.iid,
            product.path,
            product.payload_key,
            product.segment,
            product.tiles,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(product)
    return unique


def products_from_session(session_dir: str | os.PathLike) -> list[OutputProduct]:
    """Rebuild gallery products from a past or just-finished session.

    Reads the session's own ``session_state.json`` and, for segmented
    sessions, every ``lotes/segment_*`` mini-session plus the parent final
    outputs. Parent state is preferred over ``final/`` so newly generated
    virtual mosaics (VRT) are included; old sessions without parent state
    still fall back to ``final/``. Missing/corrupt state yields []; moved or
    deleted files are skipped by the ghost rule, and canvas-only details
    (custom labels, edge lineage) are not stored in sessions, so products
    carry no flow. Nothing is executed, written, or copied.
    """
    root = Path(session_dir)
    meta = _read_json(root / "session_meta.json")
    segments = meta.get("segments") if isinstance(meta, dict) else None
    if not isinstance(segments, list) or not segments:
        return _state_products(root)

    products: list[OutputProduct] = []
    total = len(segments)
    for index, entry in enumerate(segments):
        if not isinstance(entry, dict):
            continue
        rel = entry.get("dir")
        if not isinstance(rel, str) or not rel:
            continue
        seg_dir = root / rel
        try:
            seg_dir.resolve().relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        products.extend(
            _state_products(
                seg_dir,
                segment=f"Segment {index + 1}/{total}",
                segment_index=index,
                include_sources=False,
            )
        )
    # Parent state carries the consolidated products and, in independent
    # segment mode, the final VRT mosaics. Older sessions wrote only final/
    # (or the last segment wrote the parent state), hence both fallbacks.
    final_products = _state_products(root)
    if not final_products:
        final_products = _state_products(root / "final")
    products.extend(final_products)
    return _dedupe(products)


def _file_size(path: str) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _qml_sidecar(path: str | None) -> str | None:
    """Basename of the QGIS `.qml` if it exists next to the product."""
    if not path:
        return None
    qml = Path(path).with_suffix(".qml")
    return qml.name if qml.is_file() else None


def flatten_outputs(
    outputs: dict,
    node_info: dict[str, str],
    segment: str | None = None,
    segment_index: int | None = None,
    edges: list | None = None,
    custom_labels: dict[str, str] | None = None,
    source_files: dict[str, str] | None = None,
    source_paths: dict[str, str] | None = None,
) -> list[OutputProduct]:
    """Flatten per-instance output payloads into visualizable products.

    ``node_info`` maps instance IDs to display names supplied by the UI. Only
    products with a known viewer are returned, with the primary file first.
    ``segment``/``segment_index`` tag products published incrementally by a
    segment batch so the gallery groups them per segment. ``edges``,
    ``custom_labels`` and ``source_files`` feed the per-product lineage
    (:func:`compute_flow_segments`); without them products carry no flow.
    ``source_paths`` maps file-backed instances to their full source path;
    each existing path with a known viewer is also emitted as a previewable
    ``source`` product (kept separate from ``source_files`` basenames, which
    stay display-only for the lineage).
    """
    products: list[OutputProduct] = []
    flows = compute_flow_segments(
        node_info, edges, custom_labels, source_files
    )
    for iid, payload in outputs.items():
        if not isinstance(payload, dict):
            continue
        node_name = node_info.get(iid, str(iid))

        tiles = payload.get("tiles")
        if isinstance(tiles, list) and tiles:
            products.append(
                OutputProduct(
                    iid=iid,
                    node_name=node_name,
                    name=f"Point Cloud ({len(tiles)} tiles)",
                    viewer="point_cloud",
                    tiles=tuple(tiles),
                    size=0,
                    payload_key="tiles",
                    segment=segment,
                    segment_index=segment_index,
                    flow=flows.get(iid, ()),
                )
            )

        seen_paths: set[str] = set()
        for key, value in sorted(payload.items(), key=lambda kv: kv[0] != "file"):
            if key in _SKIP_KEYS or not isinstance(value, str) or not value:
                continue
            path_obj = Path(value)
            if not path_obj.is_file():
                # Ghost payload (a barrier that advertised a file it never
                # wrote): the engine already reported it loudly; the
                # gallery must not offer a preview that can never load.
                continue
            norm_path = str(path_obj.resolve()).lower()
            if norm_path in seen_paths:
                continue
            seen_paths.add(norm_path)
            viewer = viewer_for_path(value)
            if viewer is None:
                continue
            c_label = str((custom_labels or {}).get(iid) or "").strip()
            products.append(
                OutputProduct(
                    iid=iid,
                    node_name=node_name,
                    name=_resolve_product_display_name(path_obj, payload, custom_label=c_label),
                    viewer=viewer,
                    path=value,
                    size=_file_size(value),
                    payload_key=key,
                    qml=_qml_sidecar(value),
                    segment=segment,
                    segment_index=segment_index,
                    flow=flows.get(iid, ()),
                )
            )

    for iid, path in (source_paths or {}).items():
        # File-backed sources (loaders/inputs) as previewable gallery items:
        # the point-cloud viewer resolves COPC hierarchies itself, so a
        # .copc.laz source previews without decoding the whole file. Same
        # ghost rule as products: a moved/deleted source offers no preview.
        if not isinstance(path, str) or not path:
            continue
        if not Path(path).is_file():
            continue
        viewer = viewer_for_path(path)
        if viewer is None:
            continue
        products.append(
            OutputProduct(
                iid=iid,
                node_name=node_info.get(iid, str(iid)),
                name=Path(path).name,
                viewer=viewer,
                path=path,
                size=_file_size(path),
                payload_key="source",
                segment=segment,
                segment_index=segment_index,
                flow=flows.get(iid, ()),
            )
        )

    products.sort(
        key=lambda p: (
            p.node_name.lower(),
            p.payload_key != "file",  # primary product first
            p.name.lower(),
        )
    )
    return products
