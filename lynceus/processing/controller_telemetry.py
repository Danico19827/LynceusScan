# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Telemetry and report helpers extracted from ``controller.py``.

Every run-scoped value arrives as an explicit parameter: the controller
delegators read ``self`` at call time and this module never imports
``lynceus.processing.controller`` (see .importlinter).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from lynceus.processing import provenance as prov
from lynceus.processing.executor import _predictive_budget, _task_est_bytes

logger = logging.getLogger(__name__)


def _failure_reason(exc: BaseException) -> str:
    """One-line failure reason carrying the root cause (F0).

    Chained errors (rasterio's "Write failed. See previous exception")
    state the symptom first and hide the cause in later lines; keeping
    only the first line diagnosed nothing (Fairbanks 20261014). The
    reason keeps the first line plus the last distinct line, capped at
    400 chars total.
    """
    lines = [ln.strip() for ln in str(exc).strip().splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return "unknown error"
    first = lines[0]
    if len(lines) > 1 and lines[-1] != first:
        reason = f"{first} | caused by: {lines[-1]}"
    else:
        reason = first
    if len(reason) > 400:
        reason = reason[:400] + "…"
    return reason


def _tiling_message(p: int, t: int, rate_mps: float) -> str:
    """Rate-aware tiling progress text (motor EN, no catalog key)."""
    pct = int(p / t * 100) if t else 0
    return f"Tiling... {pct}% ({rate_mps:.1f} M pts/s)"


def _write_results(
    tile_results: list,
    session_dir: Path | None,
    modules: dict,
    node_failures: dict,
) -> None:
    """Persist per-tile results ledger (work actually executed).

    Skipped tile tasks (effectively reused roles) are omitted by
    design; reuse is counted in session state and the QA report. One
    entry per failed instance (``{"iid", "node", "error"}``, no
    ``tile_id``) closes the ledger so barrier failures — absent from
    the tile stream — survive on disk with their reason.
    """
    if not session_dir:
        return
    ledger = list(tile_results or [])
    for iid in sorted(node_failures or ()):
        ledger.append({
            "iid": iid,
            "node": (modules or {}).get(iid, iid),
            "error": node_failures[iid],
        })
    output_path = session_dir / "results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(ledger, indent=2), encoding="utf-8"
    )


def _save_run_metrics(metrics: dict, session_dir: Path | None) -> None:
    """Appends run_metrics to the existing session_meta.json."""
    if not session_dir:
        return
    meta_file = session_dir / "session_meta.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            meta = {}
    else:
        meta = {}
    meta["run_metrics"] = metrics
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _inputs_traced(
    source_paths: dict | None,
    source_fps: dict | None,
    configs: dict | None,
) -> bool | None:
    """Every external input fingerprinted (None when there are none).

    Loaders contribute size+mtime fingerprints; product inputs carry
    ``__src_fp__`` seeds resolved at run start. An empty fingerprint
    with a set path means the file vanished: untraceable.
    """
    found_any = False
    paths = source_paths or {}
    fps = source_fps or {}
    for iid, path in paths.items():
        if not path:
            continue
        found_any = True
        if not fps.get(iid):
            return False
    for cfg in (configs or {}).values():
        if not isinstance(cfg, dict):
            continue
        for key, value in cfg.items():
            if not key.startswith("__src_fp__"):
                continue
            fkey = key.split(":", 1)[1]
            if not cfg.get(fkey):
                continue
            found_any = True
            if not value:
                return False
    return True if found_any else None


def _crs_origin_warnings(source_name: str, source_path: str) -> list[str]:
    """Warn when the CRS resolved without strict OGC WKT (pure, tested).

    USGS rejects GeoTIFF/ESRI CRS dialects for PDRF 6-10; a missing
    WKT is already covered by the CRS ingest warning. Header reads
    only (no point data).
    """
    try:
        import laspy

        from lynceus.processing.tiler import (
            _crs_provenance,
            _laz_backend,
        )

        with laspy.open(str(source_path), laz_backend=_laz_backend()) as reader:
            _crs, origin = _crs_provenance(reader.header)
    except Exception:
        return []
    if origin == "geokeys":
        return [
            f"{source_name}: CRS resolved from legacy GeoTIFF keys, "
            "not strict OGC WKT; reproject or normalize the CRS for "
            "USGS deliveries using PDRF 6-10."
        ]
    return []


def _ingest_warnings(
    source_name: str,
    crs: str | None,
    point_format_id: int | None,
    version: str | None = None,
) -> list[str]:
    """Human-readable ingestion notices for one source (pure, tested).

    Missing WKT CRS and legacy point formats do not block the run
    (the engine handles rank angles and 5-bit classes), but the
    operator should know the fidelity limits.
    """
    messages: list[str] = []
    if crs is None or str(crs).strip() in ("", "Unknown"):
        messages.append(
            f"{source_name}: no CRS found (missing WKT); products "
            "carry no projection — check alignment in GIS."
        )
    try:
        pdrf = int(point_format_id) if point_format_id is not None else None
    except (TypeError, ValueError):
        pdrf = None
    if pdrf is not None and pdrf < 6:
        messages.append(
            f"{source_name}: legacy point format (PDRF {pdrf}"
            + (f", LAS {version}" if version else "")
            + "): 5-bit classes and rank angles only; processing "
            "continues with reduced fidelity."
        )
    return messages


def _flag_warnings(
    source_name: str,
    total_points: int,
    flag_counts: dict | None,
    threshold: float = 0.01,
) -> list[str]:
    """Human-readable vendor-QA-flag notices for one source.

    Pure helper (tested): withheld/overlap fractions at or above the
    threshold warn. Withheld points are auto-excluded downstream;
    overlap doubles density in overlap zones (filter those strips or
    process them separately for area metrics). Synthetic/key-point
    fractions are reported silently in the quality report only.
    """
    messages: list[str] = []
    counts = dict(flag_counts or {})
    if total_points <= 0:
        return messages
    withheld = int(counts.get("withheld", 0) or 0)
    if withheld / total_points >= threshold:
        messages.append(
            f"{source_name}: {withheld:,} points "
            f"({100 * withheld / total_points:.1f}%) carry the vendor "
            "withheld flag and are excluded from surfaces and metrics."
        )
    overlap = int(counts.get("overlap", 0) or 0)
    if overlap / total_points >= threshold:
        messages.append(
            f"{source_name}: {overlap:,} points "
            f"({100 * overlap / total_points:.1f}%) carry the overlap "
            "flag: density is doubled in overlap zones; filter those "
            "strips or process them separately for area metrics."
        )
    return messages


def _collect_product_checks(
    iids: list,
    outputs: dict,
    configs: dict | None,
    node_caps,
) -> tuple[list, list, list, int]:
    expected, written, empty = [], [], []
    for iid in iids:
        try:
            caps = node_caps(iid, configs)
        except Exception:
            continue
        if not (caps.get("barrier_task") or caps.get("consolidate_task")):
            continue
        expected.append(iid)
        payload = outputs.get(iid)
        path = payload.get("file") if isinstance(payload, dict) else None
        if isinstance(path, str) and path and Path(path).is_file():
            written.append(iid)
            try:
                if Path(path).stat().st_size == 0:
                    empty.append(Path(path).name)
            except OSError:
                pass
    n_warnings = 0
    for payload in outputs.values():
        if isinstance(payload, dict):
            warnings = payload.get("warnings")
            if isinstance(warnings, list):
                n_warnings += len(warnings)
    return expected, written, empty, n_warnings


def _aggregate_flag_counts(by_source: dict) -> dict:
    flagged = {"total_points": 0}
    for entry in by_source.values():
        if not isinstance(entry, dict):
            continue
        flagged["total_points"] += int(entry.get("total_points", 0) or 0)
        for name, num in (entry.get("flags", {}) or {}).items():
            flagged[name] = int(flagged.get(name, 0)) + int(num or 0)
    return flagged


def _resolve_footprint_area_m2(outputs: dict | None) -> float:
    """Extract true occupied point-cloud footprint area (m²) from session outputs if available."""
    if not isinstance(outputs, dict) or not outputs:
        return 0.0

    # 1. Prefer explicit area_m2 or SQLite attribute from scan_boundary.gpkg.
    for payload in outputs.values():
        if not isinstance(payload, dict):
            continue
        raw_area = payload.get("area_m2")
        if isinstance(raw_area, (int, float)) and float(raw_area) > 0.0:
            return float(raw_area)
        raw_file = payload.get("file")
        if not isinstance(raw_file, str) or not raw_file:
            continue
        fpath = Path(raw_file)
        if fpath.name.lower() == "scan_boundary.gpkg" and fpath.is_file():
            try:
                import sqlite3

                with fpath.open("rb") as fh:
                    if fh.read(16) != b"SQLite format 3\x00":
                        continue
                conn = sqlite3.connect(str(fpath))
                try:
                    trows = conn.execute(
                        "SELECT table_name FROM gpkg_contents WHERE data_type IN ('features', 'attributes')"
                    ).fetchall()
                    for (tname,) in trows:
                        quoted = '"' + str(tname).replace('"', '""') + '"'
                        cols = [
                            r[1]
                            for r in conn.execute(f"PRAGMA table_info({quoted})").fetchall()
                        ]
                        if "area_m2" in cols:
                            row = conn.execute(
                                f"SELECT SUM(area_m2) FROM {quoted} WHERE area_m2 > 0"
                            ).fetchone()
                            if row and row[0] and float(row[0]) > 0.0:
                                return float(row[0])
                finally:
                    conn.close()
            except Exception:
                pass

    # 2. Fall back to occupied-cell footprint from file_info.json if produced.
    for payload in outputs.values():
        if not isinstance(payload, dict):
            continue
        raw_file = payload.get("file")
        if not isinstance(raw_file, str) or not raw_file:
            continue
        fpath = Path(raw_file)
        if fpath.name.lower() == "file_info.json" and fpath.is_file():
            try:
                doc = json.loads(fpath.read_text(encoding="utf-8"))
                bbox_doc = ((doc.get("spatial_crs") or {}).get("bounding_box") or {})
                cov = bbox_doc.get("coverage_area_m2")
                if (
                    isinstance(cov, (int, float))
                    and float(cov) > 0.0
                    and bbox_doc.get("coverage_area_source") == "occupied_2m_cells"
                ):
                    return float(cov)
            except Exception:
                pass
    return 0.0


def _aggregate_density_counts(
    by_density: dict,
    tilings: dict | None,
    outputs: dict | None = None,
) -> dict[str, Any]:
    import math

    dens: dict[str, Any] = {
        "total_points": 0, "first_returns": 0, "area_m2": 0.0,
        "class_histogram": {}, "return_histogram": {},
    }
    bbox_area = 0.0
    for iid, entry in by_density.items():
        if not isinstance(entry, dict):
            continue
        tiling = (tilings or {}).get(iid)
        meta = getattr(tiling, "source_meta", None) or {}
        mins = meta.get("mins") or []
        maxs = meta.get("maxs") or []
        area = 0.0
        if len(mins) >= 2 and len(maxs) >= 2:
            try:
                area = max(
                    0.0,
                    (float(maxs[0]) - float(mins[0]))
                    * (float(maxs[1]) - float(mins[1])),
                )
            except (TypeError, ValueError):
                area = 0.0
        dens["total_points"] += int(getattr(tiling, "total_points", 0) or 0)
        dens["first_returns"] += int(entry.get("first_returns", 0) or 0)
        bbox_area += area
        for hist_key in ("class_histogram", "return_histogram"):
            for key, num in (entry.get(hist_key, {}) or {}).items():
                slot = dens[hist_key]
                slot[str(key)] = int(slot.get(str(key), 0)) + int(num or 0)
    footprint_area = _resolve_footprint_area_m2(outputs)
    if footprint_area > 0.0:
        dens["area_m2"] = round(footprint_area, 3)
        dens["bbox_area_m2"] = round(bbox_area, 3)
        dens["area_source"] = "scan_footprint"
    else:
        dens["area_m2"] = round(bbox_area, 3)
    if dens["area_m2"] > 0:
        dens["npd_all_pts_m2"] = round(
            dens["total_points"] / dens["area_m2"], 4
        )
        if dens["first_returns"] > 0:
            dens["npd_first_pts_m2"] = round(
                dens["first_returns"] / dens["area_m2"], 4
            )
            dens["nps_first_m"] = round(
                1.0 / math.sqrt(dens["first_returns"] / dens["area_m2"]),
                4,
            )
    return dens


def _compute_performance_duration(run_metrics: dict | None) -> dict:
    performance = dict(run_metrics or {})
    if performance.get("session_dir"):
        performance["session_dir"] = prov.normalize_path(
            performance["session_dir"]
        )
    try:
        start = datetime.fromisoformat(str(performance.get("start_iso")))
        end = datetime.fromisoformat(str(performance.get("end_iso")))
        performance["duration_s"] = round((end - start).total_seconds(), 1)
    except (TypeError, ValueError):
        pass
    return performance


_RASTER_EXTS = frozenset({".tif", ".tiff", ".vrt"})


def _valid_float_mask(arr, nodata):
    import math
    import numpy as np

    finite = np.isfinite(arr)
    if nodata is not None:
        try:
            nd = float(nodata)
        except (TypeError, ValueError):
            nd = math.nan
        if math.isfinite(nd):
            return finite & (
                ~np.isclose(arr.astype(np.float64), nd, rtol=1e-6, atol=1e-6)
            )
    return finite


def _raster_content_stats(path: Path) -> tuple[dict | None, bool]:
    """Stream raster band validity & extrema using bounded block memory."""
    try:
        import numpy as np
        import rasterio
    except ImportError:
        return None, False

    try:
        with rasterio.open(path) as ds:
            total_cells = int(ds.width) * int(ds.height)
            if total_cells <= 0 or ds.count <= 0:
                return {
                    "shape": [int(ds.height), int(ds.width)],
                    "bands": int(ds.count),
                    "valid_cells": 0,
                    "total_cells": total_cells,
                    "valid_pct": 0.0,
                }, True

            valid_cells = 0
            vmin: float | None = None
            vmax: float | None = None
            nodata = ds.nodata
            for _, window in ds.block_windows(1):
                arr = ds.read(1, window=window, masked=False)
                mask = _valid_float_mask(arr, nodata)
                n_val = int(np.count_nonzero(mask))
                if n_val > 0:
                    valid_cells += n_val
                    vals = arr[mask]
                    lo = float(np.min(vals))
                    hi = float(np.max(vals))
                    vmin = lo if vmin is None or lo < vmin else vmin
                    vmax = hi if vmax is None or hi > vmax else vmax

            if valid_cells == 0 and ds.count > 1:
                for bidx in range(2, ds.count + 1):
                    nd_b = (
                        ds.nodatavals[bidx - 1]
                        if bidx - 1 < len(ds.nodatavals)
                        else nodata
                    )
                    for _, window in ds.block_windows(bidx):
                        arr = ds.read(bidx, window=window, masked=False)
                        mask = _valid_float_mask(arr, nd_b)
                        n_val = int(np.count_nonzero(mask))
                        if n_val > 0:
                            valid_cells += n_val
                            vals = arr[mask]
                            lo = float(np.min(vals))
                            hi = float(np.max(vals))
                            vmin = lo if vmin is None or lo < vmin else vmin
                            vmax = hi if vmax is None or hi > vmax else vmax
                    if valid_cells > 0:
                        break

            res_x = abs(float(ds.transform.a))
            res_y = abs(float(ds.transform.e))
            info = {
                "shape": [int(ds.height), int(ds.width)],
                "bands": int(ds.count),
                "valid_cells": valid_cells,
                "total_cells": total_cells,
                "valid_pct": round(100.0 * valid_cells / total_cells, 2),
                "min": round(vmin, 4) if vmin is not None else None,
                "max": round(vmax, 4) if vmax is not None else None,
                "crs": str(ds.crs) if ds.crs else "",
                "resolution_m": [round(res_x, 6), round(res_y, 6)],
            }
            return info, valid_cells == 0
    except Exception:
        return None, False


def _non_raster_content_check(path: Path) -> tuple[bool, dict | None]:
    """Check non-empty semantic content for JSON, CSV, and GeoPackage files."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return True, None
        return data in (None, {}, [], ""), None
    if suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        return False, None
            return True, None
        except OSError:
            return False, None
    if suffix == ".gpkg":
        try:
            with path.open("rb") as fh:
                magic = fh.read(16)
        except OSError:
            return False, None
        # Only inspect genuine SQLite containers (leave stub/mock test files alone).
        if magic != b"SQLite format 3\x00":
            return False, None
        import sqlite3

        conn = None
        try:
            try:
                conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            except sqlite3.Error:
                conn = sqlite3.connect(str(path))
            rows = conn.execute(
                "SELECT table_name FROM gpkg_contents "
                "WHERE data_type IN ('features', 'attributes')"
            ).fetchall()
            if not rows:
                return True, {"tables": 0, "features": 0}
            total_rows = 0
            for (tname,) in rows:
                quoted = '"' + str(tname).replace('"', '""') + '"'
                cnt = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()
                total_rows += int(cnt[0] if cnt else 0)
            return total_rows == 0, {"tables": len(rows), "features": total_rows}
        except sqlite3.Error:
            return False, None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
    return False, None


def _file_non_empty(path: Path | None) -> bool:
    try:
        return path is not None and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _evaluate_declared_ports(
    iids: list,
    outputs: dict,
    configs: dict | None,
    node_caps,
    artifacts_dir: Path | None,
) -> dict:
    """Verify every barrier node with declared output ports produced >= 1 file."""
    expected: list[str] = []
    covered: list[str] = []
    missing: list[str] = []

    for iid in iids:
        try:
            caps = node_caps(iid, configs) or {}
        except Exception:
            continue
        if not (caps.get("barrier_task") or caps.get("consolidate_task")):
            continue
        payload = outputs.get(iid) if isinstance(outputs, dict) else None
        primary = (
            Path(payload["file"])
            if isinstance(payload, dict)
            and isinstance(payload.get("file"), str)
            and payload.get("file")
            else None
        )
        declared = dict(caps.get("output_files") or {})
        output_port = str(caps.get("output_port") or "")

        if "*" in declared:
            label = f"{iid}:{output_port or 'output'}"
            expected.append(label)
            if _file_non_empty(primary):
                covered.append(label)
            else:
                missing.append(label)
            continue

        if declared:
            for port_name, fname in declared.items():
                label = f"{iid}:{port_name}"
                expected.append(label)
                p_port = (
                    Path(payload[port_name])
                    if isinstance(payload, dict)
                    and isinstance(payload.get(port_name), str)
                    and payload.get(port_name)
                    else None
                )
                ok = (
                    _file_non_empty(p_port)
                    or (len(declared) == 1 and _file_non_empty(primary))
                    or (
                        primary is not None
                        and primary.name == fname
                        and _file_non_empty(primary)
                    )
                    or (
                        primary is not None
                        and _file_non_empty(primary.parent / fname)
                    )
                    or (
                        artifacts_dir is not None
                        and _file_non_empty(artifacts_dir / fname)
                    )
                )
                if ok:
                    covered.append(label)
                else:
                    missing.append(label)
            continue

        globs = tuple(caps.get("output_globs") or ())
        if output_port or globs:
            label = f"{iid}:{output_port or 'output'}"
            expected.append(label)
            ok = _file_non_empty(primary)
            if not ok and artifacts_dir is not None and artifacts_dir.is_dir():
                for pat in globs:
                    if any(_file_non_empty(m) for m in artifacts_dir.glob(pat)):
                        ok = True
                        break
            if ok:
                covered.append(label)
            else:
                missing.append(label)

    return {"expected": expected, "covered": covered, "missing": missing}


def _surface_role(iid: str, module_id: str, path: Path) -> str | None:
    tail = str(module_id).rsplit(".", 1)[-1].lower()
    fname = path.name.lower()
    if tail == "generate_dtm" or fname == "dtm_mosaic.tif":
        return "dtm"
    if tail == "generate_dsm" or fname == "dsm_mosaic.tif":
        return "dsm"
    if tail == "generate_chm" or fname == "chm_mosaic.tif":
        return "chm"
    return None


def _check_surface_alignment_and_chm(
    surface_paths: dict[str, Path],
    surface_iids: dict[str, str],
    configs: dict | None,
) -> tuple[dict, dict]:
    """Verify DTM/DSM/CHM CRS, resolution, phase, IoU, and CHM≈max(0,DSM-DTM)."""
    if len(surface_paths) < 2:
        return (
            {
                "surfaces_compared": len(surface_paths),
                "surfaces": sorted(surface_paths),
                "aligned": None,
                "detail": "fewer than two surface rasters in this batch",
            },
            {
                "evaluated": False,
                "detail": "DTM/DSM/CHM triplet not all present",
            },
        )

    try:
        import math
        import numpy as np
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        return (
            {"surfaces_compared": 0, "aligned": None, "detail": "rasterio unavailable"},
            {"evaluated": False, "detail": "rasterio unavailable"},
        )

    metas: dict[str, dict] = {}
    for role, spath in surface_paths.items():
        try:
            with rasterio.open(spath) as ds:
                metas[role] = {
                    "path": spath,
                    "crs": ds.crs,
                    "bounds": ds.bounds,
                    "res_x": abs(float(ds.transform.a)),
                    "res_y": abs(float(ds.transform.e)),
                    "width": int(ds.width),
                    "height": int(ds.height),
                    "nodata": ds.nodata,
                }
        except Exception as exc:
            return (
                {
                    "surfaces_compared": len(surface_paths),
                    "surfaces": sorted(surface_paths),
                    "aligned": False,
                    "detail": f"failed reading {role} header: {exc}",
                },
                {
                    "evaluated": False,
                    "detail": f"CHM coherence skipped ({role} unreadable)",
                },
            )

    roles = sorted(metas)
    ref = metas[roles[0]]
    ref_crs = ref["crs"]
    ref_rx = ref["res_x"]
    ref_ry = ref["res_y"]
    ref_b = ref["bounds"]

    for role in roles[1:]:
        m = metas[role]
        if (ref_crs is None) != (m["crs"] is None) or (
            ref_crs is not None and m["crs"] != ref_crs
        ):
            return (
                {
                    "surfaces_compared": len(metas),
                    "surfaces": roles,
                    "aligned": False,
                    "detail": f"CRS mismatch between {roles[0]} ({ref_crs}) and {role} ({m['crs']})",
                },
                {"evaluated": False, "detail": "CHM coherence skipped (CRS mismatch)"},
            )
        if abs(m["res_x"] - ref_rx) > 1e-6 or abs(m["res_y"] - ref_ry) > 1e-6:
            return (
                {
                    "surfaces_compared": len(metas),
                    "surfaces": roles,
                    "aligned": False,
                    "detail": (
                        f"resolution mismatch between {roles[0]} ({ref_rx:g}x{ref_ry:g}m) "
                        f"and {role} ({m['res_x']:g}x{m['res_y']:g}m)"
                    ),
                },
                {"evaluated": False, "detail": "CHM coherence skipped (resolution mismatch)"},
            )
        phase_x = abs((m["bounds"].left - ref_b.left) / ref_rx)
        phase_y = abs((m["bounds"].bottom - ref_b.bottom) / ref_ry)
        if (
            abs(phase_x - round(phase_x)) > 1e-3
            or abs(phase_y - round(phase_y)) > 1e-3
        ):
            return (
                {
                    "surfaces_compared": len(metas),
                    "surfaces": roles,
                    "aligned": False,
                    "detail": f"sub-pixel grid phase mismatch between {roles[0]} and {role}",
                },
                {"evaluated": False, "detail": "CHM coherence skipped (grid phase mismatch)"},
            )

    min_iou = 1.0
    for idx, r1 in enumerate(roles):
        b1 = metas[r1]["bounds"]
        a1 = max(0.0, (b1.right - b1.left) * (b1.top - b1.bottom))
        for r2 in roles[idx + 1 :]:
            b2 = metas[r2]["bounds"]
            a2 = max(0.0, (b2.right - b2.left) * (b2.top - b2.bottom))
            iw = max(0.0, min(b1.right, b2.right) - max(b1.left, b2.left))
            ih = max(0.0, min(b1.top, b2.top) - max(b1.bottom, b2.bottom))
            inter = iw * ih
            union = a1 + a2 - inter
            iou = (inter / union) if union > 0.0 else 0.0
            if iou < min_iou:
                min_iou = iou

    if min_iou < 0.85:
        return (
            {
                "surfaces_compared": len(metas),
                "surfaces": roles,
                "aligned": False,
                "min_iou": round(min_iou, 4),
                "detail": f"low footprint overlap between surfaces (min IoU={min_iou:.3f} < 0.85)",
            },
            {"evaluated": False, "detail": "CHM coherence skipped (misaligned footprints)"},
        )

    alignment = {
        "surfaces_compared": len(metas),
        "surfaces": roles,
        "aligned": True,
        "min_iou": round(min_iou, 4),
        "crs": str(ref_crs) if ref_crs else "",
        "resolution_m": round(ref_rx, 6),
        "detail": f"{len(metas)} surfaces aligned (res={ref_rx:g}m, min_IoU={min_iou:.3f})",
    }

    if not all(r in metas for r in ("dtm", "dsm", "chm")):
        return alignment, {
            "evaluated": False,
            "detail": "DTM/DSM/CHM triplet not all present",
        }

    inter_l = max(metas[r]["bounds"].left for r in ("dtm", "dsm", "chm"))
    inter_b = max(metas[r]["bounds"].bottom for r in ("dtm", "dsm", "chm"))
    inter_r = min(metas[r]["bounds"].right for r in ("dtm", "dsm", "chm"))
    inter_t = min(metas[r]["bounds"].top for r in ("dtm", "dsm", "chm"))
    if inter_r <= inter_l or inter_t <= inter_b:
        return alignment, {
            "evaluated": True,
            "coherent": False,
            "valid_overlap_cells": 0,
            "detail": "no overlapping region between DTM, DSM, and CHM",
        }

    cols = max(1, int(round((inter_r - inter_l) / ref_rx)))
    rows = max(1, int(round((inter_t - inter_b) / ref_ry)))
    offsets: dict[str, tuple[int, int]] = {}
    for role in ("dtm", "dsm", "chm"):
        m = metas[role]
        c0 = max(0, int(round((inter_l - m["bounds"].left) / ref_rx)))
        r0 = max(0, int(round((m["bounds"].top - inter_t) / ref_ry)))
        cols = min(cols, max(0, m["width"] - c0))
        rows = min(rows, max(0, m["height"] - r0))
        offsets[role] = (r0, c0)

    if cols <= 0 or rows <= 0:
        return alignment, {
            "evaluated": True,
            "coherent": False,
            "valid_overlap_cells": 0,
            "detail": "no pixel-aligned overlap between DTM, DSM, and CHM",
        }

    valid_overlap = 0
    max_abs = 0.0
    sample_chunks: list = []
    max_samples = 1_500_000
    sampled_count = 0

    with (
        rasterio.open(metas["dtm"]["path"]) as dtm_ds,
        rasterio.open(metas["dsm"]["path"]) as dsm_ds,
        rasterio.open(metas["chm"]["path"]) as chm_ds,
    ):
        r0_dtm, c0_dtm = offsets["dtm"]
        r0_dsm, c0_dsm = offsets["dsm"]
        r0_chm, c0_chm = offsets["chm"]
        strip = 512
        for y0 in range(0, rows, strip):
            h = min(strip, rows - y0)
            dtm_a = dtm_ds.read(1, window=Window(c0_dtm, r0_dtm + y0, cols, h))
            dsm_a = dsm_ds.read(1, window=Window(c0_dsm, r0_dsm + y0, cols, h))
            chm_a = chm_ds.read(1, window=Window(c0_chm, r0_chm + y0, cols, h))
            valid = (
                _valid_float_mask(dtm_a, dtm_ds.nodata)
                & _valid_float_mask(dsm_a, dsm_ds.nodata)
                & _valid_float_mask(chm_a, chm_ds.nodata)
            )
            if not np.any(valid):
                continue
            expected = np.maximum(
                0.0,
                dsm_a[valid].astype(np.float64) - dtm_a[valid].astype(np.float64),
            )
            diffs = np.abs(chm_a[valid].astype(np.float64) - expected)
            valid_overlap += int(diffs.size)
            chunk_max = float(np.max(diffs))
            if chunk_max > max_abs:
                max_abs = chunk_max
            remaining = max_samples - sampled_count
            if remaining > 0:
                if diffs.size <= remaining:
                    sample_chunks.append(diffs)
                    sampled_count += int(diffs.size)
                else:
                    stride = max(1, int(math.ceil(diffs.size / remaining)))
                    taken = diffs[::stride]
                    sample_chunks.append(taken)
                    sampled_count += int(taken.size)

    if valid_overlap == 0 or not sample_chunks:
        return alignment, {
            "evaluated": True,
            "coherent": False,
            "valid_overlap_cells": 0,
            "detail": "zero overlapping valid pixels across DTM, DSM, and CHM",
        }

    all_diffs = (
        sample_chunks[0] if len(sample_chunks) == 1 else np.concatenate(sample_chunks)
    )
    median_abs = float(np.median(all_diffs))
    p95_abs = float(np.percentile(all_diffs, 95))
    p99_abs = float(np.percentile(all_diffs, 99))

    chm_iid = surface_iids.get("chm", "")
    raw_sigma = ((configs or {}).get(chm_iid) or {}).get("smooth_sigma", 0.5)
    try:
        smooth_sigma = float(0.5 if raw_sigma is None else raw_sigma)
    except (TypeError, ValueError):
        smooth_sigma = 0.5

    smoothed = smooth_sigma > 0.0
    med_limit = 0.25 if smoothed else 0.05
    p95_limit = max(1.5, 4.0 * smooth_sigma) if smoothed else 0.25
    coherent = median_abs <= med_limit and p95_abs <= p95_limit

    coherence = {
        "evaluated": True,
        "coherent": coherent,
        "valid_overlap_cells": valid_overlap,
        "median_abs_diff_m": round(median_abs, 4),
        "p95_abs_diff_m": round(p95_abs, 4),
        "p99_abs_diff_m": round(p99_abs, 4),
        "max_abs_diff_m": round(max_abs, 4),
        "smooth_sigma": round(smooth_sigma, 4),
        "detail": (
            f"median|CHM-(DSM-DTM)|={median_abs:.3f}m (<= {med_limit:g}m), "
            f"p95={p95_abs:.3f}m (<= {p95_limit:g}m) over {valid_overlap:,} cells"
        ),
    }
    return alignment, coherence


def _inspect_product_quality(
    iids: list,
    outputs: dict,
    configs: dict | None,
    modules: dict,
    node_caps,
    artifacts_dir: Path | None = None,
) -> dict:
    """Inspect written barrier products for semantic content, ports, and coherence."""
    content_empty: list[str] = []
    rasters_meta: dict[str, dict] = {}
    vectors_meta: dict[str, dict] = {}
    surface_paths: dict[str, Path] = {}
    surface_iids: dict[str, str] = {}
    seen_files: set[Path] = set()

    for iid in iids:
        payload = outputs.get(iid) if isinstance(outputs, dict) else None
        if not isinstance(payload, dict):
            continue
        raw_file = payload.get("file")
        if not isinstance(raw_file, str) or not raw_file:
            continue
        path = Path(raw_file)
        if not _file_non_empty(path):
            continue
        mod_id = str(modules.get(iid, iid))
        role = _surface_role(iid, mod_id, path)
        if role is not None and role not in surface_paths:
            surface_paths[role] = path
            surface_iids[role] = iid

        resolved = path.resolve(strict=False)
        if resolved in seen_files:
            continue
        seen_files.add(resolved)

        suffix = path.suffix.lower()
        if suffix in _RASTER_EXTS:
            info, is_empty = _raster_content_stats(path)
            if info is not None:
                rasters_meta[path.name] = info
            if is_empty and path.name not in content_empty:
                content_empty.append(path.name)
        else:
            is_empty, vec_info = _non_raster_content_check(path)
            if vec_info is not None:
                vectors_meta[path.name] = vec_info
            if is_empty and path.name not in content_empty:
                content_empty.append(path.name)

    declared_ports = _evaluate_declared_ports(
        iids, outputs, configs, node_caps, artifacts_dir
    )
    surface_alignment, chm_coherence = _check_surface_alignment_and_chm(
        surface_paths, surface_iids, configs
    )
    metrics: dict[str, Any] = {}
    if rasters_meta:
        metrics["rasters"] = rasters_meta
    if vectors_meta:
        metrics["vectors"] = vectors_meta
    metrics["declared_ports"] = declared_ports
    metrics["surface_alignment"] = surface_alignment
    metrics["chm_coherence"] = chm_coherence
    return {
        "content_empty_products": content_empty,
        "declared_ports": declared_ports,
        "surface_alignment": surface_alignment,
        "chm_coherence": chm_coherence,
        "product_metrics": metrics,
    }


def _write_quality_report(
    session_dir,
    iids: list,
    outputs: dict,
    tile_results: list,
    failed: int,
    tiles: list,
    run_metrics: dict | None,
    configs: dict | None,
    *,
    modules: dict,
    node_caps,
    inputs_traced_check,
    is_cancelled,
    crs_set,
    source_paths: dict | None,
    source_fps: dict | None,
    flag_counts: dict | None,
    density_counts: dict | None,
    tilings: dict | None,
    operator: dict | None,
    execution_summary: dict | None = None,
) -> tuple[str, str]:
    """Write ``quality_report.json`` for one mini-session.

    Pure evidence sidecar: versioned spec, precomputed checks, PASS/FAIL
    verdict. Never raises (a skipped report only logs). Returns
    ``(verdict, status)``; the controller delegator stores it in
    ``_last_batch_verdict``. Cancellation and capability lookups are
    callables so they are evaluated at the same point as before.
    """
    from lynceus import __version__ as app_version
    from lynceus.processing import quality as qual

    cancelled = is_cancelled()
    status = "cancelled" if cancelled else ("failed" if failed else "completed")

    expected, written, empty, n_warnings = _collect_product_checks(
        iids, outputs, configs, node_caps
    )
    artifacts_dir = Path(session_dir) / "artifacts" if session_dir else None
    product_audit = _inspect_product_quality(
        iids, outputs, configs, modules, node_caps, artifacts_dir=artifacts_dir
    )
    checks = {
        "failed_tasks": failed,
        "expected_products": expected,
        "written_products": written,
        "crs_list": sorted(crs_set) if crs_set else None,
        "empty_products": empty,
        "content_empty_products": product_audit["content_empty_products"],
        "declared_ports": product_audit["declared_ports"],
        "surface_alignment": product_audit["surface_alignment"],
        "chm_coherence": product_audit["chm_coherence"],
        "traced_inputs": inputs_traced_check(),
        "warnings": n_warnings,
    }
    evaluation, verdict = qual.evaluate(qual.DEFAULT_SPEC, checks)
    lineage = {
        "app_version": app_version,
        "operator": operator,
        "sources": [
            {
                "iid": iid,
                "file": prov.normalize_path((source_paths or {}).get(iid, "")),
                "source_fp": (source_fps or {}).get(iid, ""),
            }
            for iid in sorted(source_paths or {})
        ],
        "nodes": [
            {"iid": iid, "module": modules.get(iid, iid)}
            for iid in iids
        ],
    }
    counts: dict[str, Any] = {
        "tiles": len(tiles),
        "points": int(sum(t.get("point_count", 0) for t in tiles)),
        "products_expected": len(expected),
        "products_written": len(written),
    }
    by_source = flag_counts or {}
    if by_source:
        counts["point_flags"] = _aggregate_flag_counts(by_source)
    by_density = density_counts or {}
    if by_density:
        counts["density"] = _aggregate_density_counts(
            by_density, tilings, outputs=outputs
        )
    performance = _compute_performance_duration(run_metrics)
    report = qual.build_quality_report(
        status=status,
        session_name=Path(session_dir).name,
        lineage=lineage,
        counts=counts,
        performance=performance,
        evaluation=evaluation,
        verdict=verdict,
        warnings=n_warnings,
        execution=execution_summary,
        product_metrics=product_audit["product_metrics"],
    )
    try:
        Path(session_dir).mkdir(parents=True, exist_ok=True)
        (Path(session_dir) / "quality_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
    except Exception as exc:
        logger.warning("Quality report skipped %s: %s", session_dir, exc)
    return verdict, status


def _write_aggregate_quality_report(
    session_dir,
    batch_verdicts: list,
    parent_meta: dict,
    tiles: list,
    run_metrics: dict | None,
    cancelled: bool,
    failed: int,
    *,
    modules: dict,
    operator: dict | None,
) -> None:
    """Write the parent-session aggregate quality report.

    Segmented runs keep one report per segment batch; the parent
    aggregates their verdicts (FAIL propagates) with run-level counts.
    """
    from lynceus import __version__ as app_version
    from lynceus.processing import quality as qual

    segments = []
    for entry in batch_verdicts:
        if not entry:
            continue
        seg_dir, verdict, _status = entry
        segments.append(
            {
                "dir": Path(seg_dir).name,
                "verdict": verdict,
            }
        )
    status = (
        "cancelled"
        if cancelled
        else ("failed" if failed else "completed")
    )
    fails = [s for s in segments if s["verdict"] == qual.VERDICT_FAIL]
    verdict = (
        qual.VERDICT_FAIL
        if (fails or status != "completed")
        else qual.VERDICT_PASS
    )
    evaluation = {
        "segments_conform": {
            "result": "pass" if not fails else "fail",
            "detail": (
                f"{len(segments) - len(fails)}/{len(segments)} "
                "segments conform"
            ),
        }
    }
    report = qual.build_quality_report(
        status=status,
        session_name=Path(session_dir).name,
        lineage={
            "app_version": app_version,
            "operator": operator,
            "nodes": [
                {"iid": iid, "module": module}
                for iid, module in modules.items()
            ],
        },
        counts={
            "tiles": len(tiles),
            "points": int(sum(t.get("point_count", 0) for t in tiles)),
            "segments": len(segments),
        },
        performance=dict(run_metrics or {}),
        evaluation=evaluation,
        verdict=verdict,
        segments=segments,
    )
    try:
        Path(session_dir).mkdir(parents=True, exist_ok=True)
        (Path(session_dir) / "quality_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
    except Exception as exc:
        logger.warning(
            "Aggregate quality report skipped %s: %s", session_dir, exc
        )


def _oom_hint(task, memory_budget_bytes: int | None) -> str:
    """Actionable suffix for out-of-memory task failures (EN, engine)."""
    try:
        import psutil

        total = psutil.virtual_memory().total
    except Exception:
        return ""
    try:
        est_mb = _task_est_bytes(task) / (1024 * 1024)
    except Exception:
        est_mb = 0.0
    budget_mb = _predictive_budget(total, memory_budget_bytes)
    budget_mb = budget_mb / (1024 * 1024)
    return (
        f" (est. working set {est_mb:.0f} MB vs {budget_mb:.0f} MB "
        "dispatch budget; run fewer products at once, lower the worker "
        "count, or raise the memory limit in Preferences > Performance)"
    )
