# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Qt-free pipeline session/product discovery and analytical readers for AI & MCP."""

from __future__ import annotations

import base64
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from lynceus.processing.controller import default_output_root
from lynceus.processing.products import products_from_session, viewer_for_path
from lynceus.processing.vector_table import NODATA as VECTOR_NODATA
from lynceus.processing.vector_table import read_vector_features

_TEXT_EXT = {".txt", ".md", ".log", ".qml", ".xml", ".yaml", ".yml", ".ini", ".cfg"}
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
_VECTOR_EXT = {".gpkg", ".geojson"}
_RASTER_EXT = {".tif", ".tiff", ".vrt"}
_TABLE_EXT = {".csv", ".tsv"}
_POINT_CLOUD_EXT = {".las", ".laz"}

_MAX_CSV_SCAN_ROWS = 200_000
_MAX_RASTER_FULL_CELLS = 1_000_000
_MAX_RASTER_SAMPLE_SIDE = 1024
_DEFAULT_MAX_CHARS = 24_000


def model_supports_vision(provider: str, model: str) -> bool:
    """Return True only when ``(provider, model)`` reliably accepts image inputs."""
    prov = (provider or "").strip().lower()
    mdl = (model or "").strip().lower()

    if prov == "deepseek":
        return False
    if prov == "gemini":
        if "embedding" in mdl or "imagen" in mdl:
            return False
        return True
    if prov == "anthropic":
        if not mdl:
            return True
        if any(legacy in mdl for legacy in ("claude-2", "claude-instant")):
            return False
        return "claude-" in mdl
    if prov == "openai":
        if any(
            non_vis in mdl
            for non_vis in ("o1-mini", "gpt-3.5", "text-embedding", "davinci", "curie", "babbage")
        ):
            return False
        return any(
            tok in mdl
            for tok in (
                "gpt-4o",
                "gpt-4.1",
                "gpt-4.5",
                "gpt-4-turbo",
                "gpt-4-vision",
                "gpt-5",
                "chatgpt-4o",
                "o1",
                "o3",
                "o4",
            )
        )
    if prov == "ollama":
        return any(
            tok in mdl
            for tok in (
                "llava",
                "bakllava",
                "moondream",
                "minicpm-v",
                "llama3.2-vision",
                "llama4",
                "qwen2-vl",
                "qwen2.5vl",
                "qwen2.5-vl",
                "qwen3-vl",
                "gemma3",
                "pixtral",
                "mistral-small3.1",
                "internvl",
                "granite3.2-vision",
                "-vl",
                "vision",
            )
        )
    return False


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def list_recent_sessions(
    output_root: str | Path | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """List recent pipeline output sessions ordered newest-first."""
    root = Path(str(output_root or default_output_root()))
    cap = max(1, min(100, int(limit or 20)))
    if not root.is_dir():
        return {"root": str(root), "count": 0, "sessions": []}
    candidates: list[tuple[float, Path]] = []
    for meta_path in root.rglob("session_meta.json"):
        sdir = meta_path.parent
        if sdir.parent.name == "lotes":
            continue
        try:
            mtime = meta_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        candidates.append((mtime, sdir))
    candidates.sort(key=lambda item: item[0], reverse=True)
    sessions = []
    for _mtime, sdir in candidates[:cap]:
        meta = _read_json_dict(sdir / "session_meta.json") or {}
        state = _read_json_dict(sdir / "session_state.json") or {}
        sessions.append(
            {
                "session_dir": str(sdir),
                "status": state.get("pipeline_status")
                or meta.get("pipeline_status")
                or "unknown",
                "source_file": meta.get("source_file", ""),
                "tiles": meta.get("tiles", 0),
                "total_points": meta.get("total_points", 0),
                "completed_nodes": len(state.get("completed_nodes") or []),
                "failed_nodes": len(state.get("failed_nodes") or []),
            }
        )
    return {"root": str(root), "count": len(sessions), "sessions": sessions}


def _infer_session_dir(
    session_dir: str | Path | None,
    live_products: list | None,
    output_root: str | Path | None,
) -> Path | None:
    if session_dir is not None and str(session_dir).strip():
        return Path(str(session_dir).strip())
    if live_products:
        # Prefer actual session artifact over external loader input paths.
        ordered = sorted(
            live_products,
            key=lambda p: getattr(p, "payload_key", "") == "source",
        )
        for prod in ordered:
            raw_path = getattr(prod, "path", None)
            if not raw_path:
                continue
            p = Path(raw_path)
            if not p.exists():
                continue
            for ancestor in (p.parent, *p.parent.parents):
                if (ancestor / "session_meta.json").is_file() or (
                    ancestor / "session_state.json"
                ).is_file():
                    return ancestor
                if ancestor == ancestor.parent or ancestor.name == "lotes":
                    break
        for prod in ordered:
            raw_path = getattr(prod, "path", None)
            if raw_path and Path(raw_path).is_file():
                return Path(raw_path).parent
    recent = list_recent_sessions(output_root=output_root, limit=1)
    if recent["sessions"]:
        return Path(recent["sessions"][0]["session_dir"])
    return None


def _classify_kind(path: Path, explicit_viewer: str | None = None) -> str:
    ext = path.suffix.lower()
    if ext == ".tsv":
        return "table_csv"
    if ext in _TEXT_EXT:
        return "text"
    if explicit_viewer:
        return explicit_viewer
    return viewer_for_path(str(path)) or "binary"


def _readable_as(kind: str) -> str:
    return {
        "json": "full_json",
        "table_csv": "csv_summary_and_rows",
        "text": "text_lines",
        "vector": "vector_table_and_stats",
        "raster": "raster_stats_and_metadata",
        "image": "image_stats_and_optional_vision",
        "point_cloud": "las_header",
    }.get(kind, "file_metadata")


def _find_sidecar(path: Path) -> Path | None:
    if path.name.endswith(".meta.json"):
        return None
    cand = path.with_suffix(".meta.json")
    if cand.is_file() and cand != path:
        return cand
    return None


def _norm_key(path: Path) -> str:
    try:
        return str(path.resolve()).lower()
    except OSError:
        return str(path).lower()


def _matches_kind(item_kind: str, wanted: str) -> bool:
    if not wanted:
        return True
    w = wanted.strip().lower()
    aliases = {
        "csv": "table_csv",
        "tsv": "table_csv",
        "table": "table_csv",
        "txt": "text",
        "log": "text",
        "tif": "raster",
        "tiff": "raster",
        "gpkg": "vector",
        "geojson": "vector",
        "png": "image",
        "jpg": "image",
        "las": "point_cloud",
        "laz": "point_cloud",
    }
    target = aliases.get(w, w)
    return item_kind == target or target in item_kind


def list_session_products(
    session_dir: str | Path | None = None,
    *,
    live_products: list | None = None,
    output_root: str | Path | None = None,
    kind: str = "",
    include_session_files: bool = True,
) -> dict[str, Any]:
    """List readable products for the active or latest session."""
    resolved = _infer_session_dir(session_dir, live_products, output_root)
    raw_products = list(live_products or [])
    if not raw_products and resolved is not None and resolved.is_dir():
        raw_products = products_from_session(resolved)

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    for prod in raw_products:
        raw_path = getattr(prod, "path", None)
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_file():
            continue
        nk = _norm_key(p)
        if nk in seen:
            continue
        seen.add(nk)
        item_kind = _classify_kind(p, getattr(prod, "viewer", None))
        sidecar = _find_sidecar(p)
        try:
            size = int(getattr(prod, "size", 0) or p.stat().st_size)
        except OSError:
            size = 0
        entries.append(
            {
                "name": getattr(prod, "name", "") or p.name,
                "node_name": getattr(prod, "node_name", ""),
                "kind": item_kind,
                "readable_as": _readable_as(item_kind),
                "path": str(p),
                "size_bytes": size,
                "sidecar": str(sidecar) if sidecar else None,
            }
        )

    if include_session_files and resolved is not None and resolved.is_dir():
        session_exts = {".json", ".csv", ".tsv", ".txt", ".md", ".log"}
        for child in sorted(resolved.iterdir(), key=lambda c: c.name.lower()):
            if not child.is_file():
                continue
            if child.suffix.lower() not in session_exts:
                continue
            if child.name.endswith(".meta.json"):
                continue
            nk = _norm_key(child)
            if nk in seen:
                continue
            seen.add(nk)
            item_kind = _classify_kind(child)
            sidecar = _find_sidecar(child)
            try:
                size = child.stat().st_size
            except OSError:
                size = 0
            entries.append(
                {
                    "name": child.name,
                    "node_name": "Session",
                    "kind": item_kind,
                    "readable_as": _readable_as(item_kind),
                    "path": str(child),
                    "size_bytes": size,
                    "sidecar": str(sidecar) if sidecar else None,
                }
            )

    if kind:
        entries = [e for e in entries if _matches_kind(e["kind"], kind)]

    return {
        "session_dir": str(resolved) if resolved is not None else "",
        "count": len(entries),
        "products": entries,
    }


def resolve_product_path(
    path_or_name: str,
    *,
    session_dir: str | Path | None = None,
    live_products: list | None = None,
    output_root: str | Path | None = None,
) -> Path:
    """Resolve an explicit path or product filename against the current session."""
    raw = str(path_or_name or "").strip()
    if not raw:
        raise ValueError("path is required")
    cand = Path(raw)
    if cand.is_file():
        return cand

    listing = list_session_products(
        session_dir=session_dir,
        live_products=live_products,
        output_root=output_root,
    )
    sdir = listing.get("session_dir") or ""
    if sdir:
        rel = Path(sdir) / raw
        if rel.is_file():
            return rel

    needle = raw.lower()
    products = listing["products"]
    for item in products:
        p = Path(item["path"])
        if p.name.lower() == needle or str(item["name"]).lower() == needle:
            return p

    # Also allow referencing a sibling .meta.json sidecar by basename.
    if needle.endswith(".meta.json") and sdir:
        for item in products:
            sc = item.get("sidecar")
            if sc and Path(sc).name.lower() == needle:
                return Path(sc)

    available = [Path(item["path"]).name for item in products[:15]]
    hint = f" Available: {', '.join(available)}" if available else ""
    raise FileNotFoundError(f"Product not found: {raw}.{hint}")


def _compact_sidecar(path: Path, budget: int = 4_000) -> dict[str, Any] | None:
    data = _read_json_dict(path)
    if data is None:
        return None
    text = json.dumps(data, ensure_ascii=False, default=str)
    if len(text) <= budget:
        return data
    summary: dict[str, Any] = {}
    for key in ("node_id", "version", "metrics_requested", "metrics_computed", "default_metric", "crs", "warnings"):
        if key in data:
            summary[key] = data[key]
    prov = data.get("provenance")
    if isinstance(prov, dict):
        summary["provenance"] = {
            k: prov[k]
            for k in ("schema", "system_version", "product", "parameters", "sources")
            if k in prov and k != "product"
        }
        prod = prov.get("product")
        if isinstance(prod, dict):
            summary["product_meta"] = {
                k: v for k, v in prod.items() if k != "column_definitions"
            }
            col_defs = prod.get("column_definitions")
            if isinstance(col_defs, dict):
                summary["column_definition_keys"] = sorted(col_defs.keys())
    return summary or {"keys": sorted(data.keys()), "truncated": True}


def _numeric_summary_from_list(vals: list[float], missing_count: int) -> dict[str, Any]:
    if not vals:
        return {"valid_count": 0, "missing_or_nodata": missing_count}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "valid_count": int(arr.size),
        "missing_or_nodata": int(missing_count),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "sum": round(float(np.sum(arr)), 6),
    }


def _is_missing_or_nodata(val: float) -> bool:
    if not math.isfinite(val):
        return True
    return abs(val - float(VECTOR_NODATA)) < 1e-6


def _summarize_columns(
    headers: list[str],
    col_values: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    numeric_summary: dict[str, Any] = {}
    categorical_summary: dict[str, Any] = {}
    for name in headers:
        raw_vals = col_values[name]
        nums: list[float] = []
        missing = 0
        non_numeric = False
        for cell in raw_vals:
            s = cell.strip()
            if not s or s.lower() in {"nan", "null", "none", "na", "n/a"}:
                missing += 1
                continue
            try:
                num = float(s)
            except ValueError:
                non_numeric = True
                break
            if _is_missing_or_nodata(num):
                missing += 1
            else:
                nums.append(num)
        if not non_numeric and nums:
            numeric_summary[name] = _numeric_summary_from_list(nums, missing)
        elif non_numeric:
            non_empty = [v.strip() for v in raw_vals if v.strip()]
            counts = Counter(non_empty)
            if 1 <= len(counts) <= 50:
                categorical_summary[name] = {
                    "unique": len(counts),
                    "top": [
                        {"value": k, "count": cnt}
                        for k, cnt in counts.most_common(5)
                    ],
                }
    return numeric_summary, categorical_summary


def _read_json_product(path: Path, max_chars: int) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
    except ValueError:
        return _read_text_product(path, max_chars=max_chars, max_rows=100, offset=0, search="")

    serialized = json.dumps(parsed, ensure_ascii=False, indent=2, default=str)
    if len(serialized) <= max_chars:
        return {"format": "json", "truncated": False, "data": parsed}

    structure: dict[str, Any]
    if isinstance(parsed, dict):
        structure = {
            k: (
                f"list[{len(v)}]"
                if isinstance(v, list)
                else f"dict[{len(v)}]"
                if isinstance(v, dict)
                else type(v).__name__
            )
            for k, v in parsed.items()
        }
    elif isinstance(parsed, list):
        structure = {"type": "list", "length": len(parsed)}
    else:
        structure = {"type": type(parsed).__name__}

    return {
        "format": "json",
        "truncated": True,
        "total_chars": len(serialized),
        "structure": structure,
        "preview": serialized[: max(500, max_chars - 512)],
    }


def _read_csv_product(
    path: Path,
    *,
    max_chars: int,
    max_rows: int,
    offset: int,
    search: str,
) -> dict[str, Any]:
    raw_text = ""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            raw_text = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    sample_block = raw_text[:4096]
    if path.suffix.lower() != ".tsv" and sample_block:
        try:
            dialect = csv.Sniffer().sniff(sample_block, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            pass

    reader = csv.reader(io.StringIO(raw_text), delimiter=delimiter)
    headers = next(reader, [])
    if not headers:
        return {"format": "csv", "columns": [], "total_rows": 0, "sample_rows": []}

    needle = search.strip().lower()
    col_values: dict[str, list[str]] = {h: [] for h in headers}
    matched_rows = 0
    total_rows = 0
    sample_rows: list[dict[str, str]] = []
    truncated_scan = False
    char_acc = 0

    for row in reader:
        if total_rows >= _MAX_CSV_SCAN_ROWS:
            truncated_scan = True
            break
        total_rows += 1
        padded = row[: len(headers)] + [""] * max(0, len(headers) - len(row))
        if needle and not any(needle in cell.lower() for cell in padded):
            continue
        matched_rows += 1
        for h, cell in zip(headers, padded, strict=True):
            col_values[h].append(cell)
        idx = matched_rows - 1
        if idx >= offset and len(sample_rows) < max_rows:
            rec = {h: cell for h, cell in zip(headers, padded, strict=True)}
            row_cost = sum(len(k) + len(v) for k, v in rec.items()) + 8
            if char_acc + row_cost <= max_chars or not sample_rows:
                sample_rows.append(rec)
                char_acc += row_cost

    numeric_summary, categorical_summary = _summarize_columns(headers, col_values)
    return {
        "format": "csv",
        "delimiter": delimiter,
        "columns": headers,
        "total_rows": total_rows,
        "matched_rows": matched_rows,
        "truncated_scan": truncated_scan,
        "offset": offset,
        "returned_rows": len(sample_rows),
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "sample_rows": sample_rows,
    }


def _read_text_product(
    path: Path,
    *,
    max_chars: int,
    max_rows: int,
    offset: int,
    search: str,
) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    all_lines = text.splitlines()
    needle = search.strip().lower()
    if needle:
        filtered = [ln for ln in all_lines if needle in ln.lower()]
    else:
        filtered = all_lines
    sliced = filtered[offset : offset + max(max_rows, 200)]
    joined = "\n".join(sliced)
    truncated = len(joined) > max_chars or (offset + len(sliced) < len(filtered))
    if len(joined) > max_chars:
        joined = joined[:max_chars]
    return {
        "format": "text",
        "total_lines": len(all_lines),
        "matched_lines": len(filtered),
        "offset": offset,
        "truncated": truncated,
        "content": joined,
    }


def _read_vector_product(
    path: Path,
    *,
    max_rows: int,
    offset: int,
    search: str,
) -> dict[str, Any]:
    feats = read_vector_features(path, with_geometry=False)
    numeric_summary: dict[str, Any] = {}
    categorical_summary: dict[str, Any] = {}

    for name in feats.fields:
        col = feats.columns[name]
        if name in feats.numeric:
            vals = col.astype(np.float64, copy=False)
            valid = np.isfinite(vals) & (np.abs(vals - float(VECTOR_NODATA)) >= 1e-6)
            v_arr = vals[valid]
            missing = int(vals.size - v_arr.size)
            if v_arr.size:
                numeric_summary[name] = {
                    "valid_count": int(v_arr.size),
                    "missing_or_nodata": missing,
                    "min": round(float(np.min(v_arr)), 6),
                    "max": round(float(np.max(v_arr)), 6),
                    "mean": round(float(np.mean(v_arr)), 6),
                    "median": round(float(np.median(v_arr)), 6),
                    "std": round(float(np.std(v_arr)), 6),
                }
            else:
                numeric_summary[name] = {"valid_count": 0, "missing_or_nodata": missing}
        else:
            vals = [str(v).strip() for v in col.tolist() if str(v).strip()]
            counts = Counter(vals)
            if 1 <= len(counts) <= 50:
                categorical_summary[name] = {
                    "unique": len(counts),
                    "top": [{"value": k, "count": c} for k, c in counts.most_common(5)],
                }

    needle = search.strip().lower()
    sample_rows: list[dict[str, Any]] = []
    matched = 0
    for idx in range(feats.feature_count):
        rec: dict[str, Any] = {}
        for name in feats.fields:
            raw = feats.columns[name][idx]
            val = raw.item() if hasattr(raw, "item") else raw
            if isinstance(val, float) and math.isnan(val):
                val = None
            rec[name] = val
        if needle and not any(needle in str(v).lower() for v in rec.values() if v is not None):
            continue
        matched += 1
        if matched - 1 >= offset and len(sample_rows) < max_rows:
            sample_rows.append(rec)

    return {
        "format": path.suffix.lower().lstrip("."),
        "feature_count": int(feats.feature_count),
        "matched_features": int(matched),
        "crs": feats.crs_label,
        "fields": list(feats.fields),
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "offset": offset,
        "returned_rows": len(sample_rows),
        "sample_rows": sample_rows,
    }


def _render_raster_preview(
    arr: np.ndarray,
    nodata: float | int | None,
    max_image_px: int,
) -> dict[str, str] | None:
    from PIL import Image

    if arr.ndim == 2:
        data = arr[np.newaxis, :, :]
    else:
        data = arr[:3]

    if data.shape[0] >= 3:
        rgb_planes = []
        for b in range(3):
            band = data[b].astype(np.float64)
            valid = np.isfinite(band)
            if nodata is not None:
                valid &= band != nodata
            if not valid.any():
                rgb_planes.append(np.zeros(band.shape, dtype=np.uint8))
                continue
            lo, hi = np.percentile(band[valid], [2.0, 98.0])
            span = max(hi - lo, 1e-9)
            scaled = np.clip((band - lo) / span * 255.0, 0.0, 255.0)
            scaled = np.where(valid, scaled, 0.0)
            rgb_planes.append(scaled.astype(np.uint8))
        img = Image.fromarray(np.stack(rgb_planes, axis=-1), mode="RGB")
    else:
        band = data[0].astype(np.float64)
        valid = np.isfinite(band)
        if nodata is not None:
            valid &= band != nodata
        if valid.any():
            lo, hi = np.percentile(band[valid], [2.0, 98.0])
            span = max(hi - lo, 1e-9)
            scaled = np.clip((band - lo) / span * 255.0, 0.0, 255.0)
            scaled = np.where(valid, scaled, 0.0).astype(np.uint8)
        else:
            scaled = np.zeros(band.shape, dtype=np.uint8)
        img = Image.fromarray(scaled, mode="L").convert("RGB")

    if max(img.size) > max_image_px:
        img.thumbnail((max_image_px, max_image_px), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {
        "mime_type": "image/png",
        "data_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


_MAX_RASTER_STAT_BANDS = 16


def _load_bands_sidecar_doc(path: Path) -> dict[str, Any] | None:
    for cand in (path.with_suffix(".bands.json"), Path(f"{path}.bands.json")):
        if cand.is_file() and cand != path:
            try:
                doc = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    return doc
            except Exception:
                pass
    return None


def _read_raster_product(
    path: Path,
    *,
    include_image: bool | None,
    vision_supported: bool,
    max_image_px: int,
) -> dict[str, Any]:
    import rasterio
    from rasterio.enums import Resampling

    bands_sidecar = _load_bands_sidecar_doc(path)
    sidecar_by_idx: dict[int, dict[str, Any]] = {}
    if bands_sidecar and isinstance(bands_sidecar.get("bands"), list):
        for entry in bands_sidecar["bands"]:
            if isinstance(entry, dict) and "index" in entry:
                try:
                    sidecar_by_idx[int(entry["index"])] = entry
                except (TypeError, ValueError):
                    pass

    with rasterio.open(str(path)) as src:
        height, width = int(src.height), int(src.width)
        count = int(src.count)
        stat_count = min(count, _MAX_RASTER_STAT_BANDS)
        descriptions = [str(d or "") for d in (src.descriptions or ())]
        sampled = height * width > _MAX_RASTER_FULL_CELLS
        if sampled:
            scale = _MAX_RASTER_SAMPLE_SIDE / float(max(height, width))
            out_h = max(1, int(round(height * scale)))
            out_w = max(1, int(round(width * scale)))
            data = src.read(
                indexes=list(range(1, stat_count + 1)),
                out_shape=(stat_count, out_h, out_w),
                resampling=Resampling.nearest,
            )
        else:
            data = src.read(indexes=list(range(1, stat_count + 1)))

        nodata = src.nodata
        band_stats: list[dict[str, Any]] = []
        for idx in range(data.shape[0]):
            b_num = idx + 1
            sc_entry = sidecar_by_idx.get(b_num) or {}
            b_name = str(
                sc_entry.get("name")
                or (descriptions[idx] if idx < len(descriptions) else "")
                or ""
            )
            band = data[idx].astype(np.float64, copy=False)
            valid = np.isfinite(band)
            if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
                valid &= band != nodata
            v_arr = band[valid]
            valid_pct = round(float(v_arr.size / band.size * 100.0), 2) if band.size else 0.0
            b_info: dict[str, Any] = {"band": b_num}
            if b_name:
                b_info["name"] = b_name
            if "asset" in sc_entry and sc_entry.get("asset"):
                b_info["asset"] = str(sc_entry["asset"])
            if "is_qa" in sc_entry:
                b_info["is_qa"] = bool(sc_entry["is_qa"])
            b_info["valid_cells"] = int(v_arr.size)
            b_info["valid_pct"] = valid_pct
            if v_arr.size:
                p10, p50, p90 = np.percentile(v_arr, [10.0, 50.0, 90.0])
                b_info.update(
                    {
                        "min": round(float(np.min(v_arr)), 4),
                        "max": round(float(np.max(v_arr)), 4),
                        "mean": round(float(np.mean(v_arr)), 4),
                        "std": round(float(np.std(v_arr)), 4),
                        "p10": round(float(p10), 4),
                        "p50": round(float(p50), 4),
                        "p90": round(float(p90), 4),
                    }
                )
            band_stats.append(b_info)

        payload: dict[str, Any] = {
            "format": "raster",
            "width": width,
            "height": height,
            "total_grid_cells": int(width * height),
            "band_count": count,
            "bands_truncated": count > stat_count,
            "band_descriptions": descriptions,
            "dtypes": list(src.dtypes),
            "crs": str(src.crs) if src.crs else "",
            "resolution": [round(abs(float(src.transform.a)), 6), round(abs(float(src.transform.e)), 6)],
            "bounds": [round(float(v), 4) for v in src.bounds],
            "nodata": nodata,
            "sampled_for_stats": sampled,
            "tags": dict(src.tags()),
            "bands": band_stats,
        }
        if bands_sidecar is not None:
            payload["bands_sidecar"] = bands_sidecar
        if (bands_sidecar and bands_sidecar.get("clipped_to_aoi")) or (
            band_stats and 0.0 < float(band_stats[0].get("valid_pct", 0.0)) < 99.0
        ):
            payload["coverage_note"] = (
                "valid_pct is measured over the axis-aligned rectangular bounding grid "
                "(width * height); rasters clipped to a rotated or non-rectangular AOI polygon "
                "naturally have NODATA corners outside the polygon while Zonal Statistics "
                "inside that same AOI polygon reports z_valid_pct = 100% (z_count == valid_cells)."
            )

    if include_image is True:
        if vision_supported:
            att = _render_raster_preview(data, nodata, max_image_px)
            if att is not None:
                payload["_image_attachment"] = att
                payload["vision_attached"] = True
        else:
            payload["vision_attached"] = False
            payload["vision_note"] = (
                "Active model does not support vision; analyze the band statistics instead."
            )
    else:
        payload["vision_attached"] = False
    return payload


def _read_image_product(
    path: Path,
    *,
    include_image: bool | None,
    vision_supported: bool,
    max_image_px: int,
) -> dict[str, Any]:
    from PIL import Image

    with Image.open(path) as img:
        width, height = img.size
        mode = img.mode
        fmt = img.format or path.suffix.upper().lstrip(".")
        has_alpha = "A" in img.getbands() or "transparency" in img.info

        thumb = img.copy()
        if max(thumb.size) > 512:
            thumb.thumbnail((512, 512), Image.Resampling.BILINEAR)
        rgb = np.asarray(thumb.convert("RGB"), dtype=np.float32)
        lum = np.asarray(thumb.convert("L"), dtype=np.float32)

        payload: dict[str, Any] = {
            "format": "image",
            "image_format": fmt,
            "width": int(width),
            "height": int(height),
            "mode": mode,
            "has_alpha": bool(has_alpha),
            "mean_rgb": [round(float(v), 2) for v in rgb.mean(axis=(0, 1))],
            "std_rgb": [round(float(v), 2) for v in rgb.std(axis=(0, 1))],
            "luminance": {
                "min": round(float(lum.min()), 2),
                "max": round(float(lum.max()), 2),
                "mean": round(float(lum.mean()), 2),
            },
        }

        want_img = True if include_image is None else bool(include_image)
        if want_img and vision_supported:
            out_img = img.copy()
            if max(out_img.size) > max_image_px:
                out_img.thumbnail((max_image_px, max_image_px), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            out_img.save(buf, format="PNG")
            mime = "image/png"
            raw_bytes = buf.getvalue()
            if len(raw_bytes) > 1_500_000 and not has_alpha:
                buf = io.BytesIO()
                out_img.convert("RGB").save(buf, format="JPEG", quality=85)
                raw_bytes = buf.getvalue()
                mime = "image/jpeg"
            payload["_image_attachment"] = {
                "mime_type": mime,
                "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
            }
            payload["vision_attached"] = True
        else:
            payload["vision_attached"] = False
            if not vision_supported:
                payload["vision_note"] = (
                    "Active model is text-only (no vision support); numeric channel "
                    "statistics and metadata were returned instead."
                )
    return payload


def _read_las_product(path: Path) -> dict[str, Any]:
    import laspy

    with laspy.open(str(path)) as reader:
        hdr = reader.header
        crs_text = ""
        try:
            crs_obj = hdr.parse_crs()
            if crs_obj is not None:
                crs_text = str(crs_obj)
        except Exception:
            crs_text = ""
        return {
            "format": path.suffix.lower().lstrip("."),
            "point_count": int(hdr.point_count),
            "point_format": int(hdr.point_format.id),
            "version": f"{hdr.version.major}.{hdr.version.minor}",
            "crs": crs_text,
            "bounds": {
                "x_min": round(float(hdr.mins[0]), 4),
                "y_min": round(float(hdr.mins[1]), 4),
                "z_min": round(float(hdr.mins[2]), 4),
                "x_max": round(float(hdr.maxs[0]), 4),
                "y_max": round(float(hdr.maxs[1]), 4),
                "z_max": round(float(hdr.maxs[2]), 4),
            },
            "scales": [float(v) for v in hdr.scales],
            "offsets": [float(v) for v in hdr.offsets],
            "dimensions": list(hdr.point_format.dimension_names),
        }


def read_product(
    path: str | Path,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
    max_rows: int = 50,
    offset: int = 0,
    search: str = "",
    include_sidecar: bool = True,
    include_image: bool | None = None,
    vision_supported: bool = False,
    max_image_px: int = 1024,
) -> dict[str, Any]:
    """Read and summarize a LynceusScan output product for AI/MCP analysis."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Product file not found: {target}")

    chars_cap = max(500, min(64_000, int(max_chars or _DEFAULT_MAX_CHARS)))
    rows_cap = max(1, min(200, int(max_rows or 50)))
    row_off = max(0, int(offset or 0))
    img_cap = max(128, min(1536, int(max_image_px or 1024)))
    ext = target.suffix.lower()

    if ext == ".json":
        result = _read_json_product(target, chars_cap)
    elif ext in _TABLE_EXT:
        result = _read_csv_product(
            target, max_chars=chars_cap, max_rows=rows_cap, offset=row_off, search=search
        )
    elif ext in _TEXT_EXT:
        result = _read_text_product(
            target, max_chars=chars_cap, max_rows=rows_cap, offset=row_off, search=search
        )
    elif ext in _VECTOR_EXT:
        result = _read_vector_product(
            target, max_rows=rows_cap, offset=row_off, search=search
        )
    elif ext in _RASTER_EXT:
        result = _read_raster_product(
            target,
            include_image=include_image,
            vision_supported=vision_supported,
            max_image_px=img_cap,
        )
    elif ext in _IMAGE_EXT:
        result = _read_image_product(
            target,
            include_image=include_image,
            vision_supported=vision_supported,
            max_image_px=img_cap,
        )
    elif ext in _POINT_CLOUD_EXT:
        result = _read_las_product(target)
    else:
        result = {
            "format": ext.lstrip(".") or "binary",
            "note": "Binary file; only metadata and sidecar (if available) can be inspected.",
        }

    result["file"] = str(target)
    result["name"] = target.name
    try:
        result["size_bytes"] = target.stat().st_size
    except OSError:
        result["size_bytes"] = 0

    if include_sidecar:
        sc_path = _find_sidecar(target)
        if sc_path is not None:
            sc_data = _compact_sidecar(sc_path)
            if sc_data is not None:
                result["sidecar_meta"] = sc_data
    return result
