# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Run-closure helpers for the pipeline controller."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import NamedTuple

from lynceus.nodes._paths import fs_safe_scope
from lynceus.plugins.locale import t as translate
from lynceus.processing import provenance as prov
from lynceus.processing.raster import RASTER_CELL_SIZE
from lynceus.processing.steps import effective_node_caps

logger = logging.getLogger(__name__)


class _FinalizeResult(NamedTuple):
    """Return container for the final consolidation and VRT phase."""

    outputs: dict
    tile_results: list
    failed: int
    run_metrics: dict
    run_failed_nodes: dict
    batch_verdicts: list
    consolidated_outputs: dict


def _apply_deferred_batch(
    final_out: dict,
    final_results: list,
    final_failed: int,
    final_metrics: dict,
    outputs: dict,
    tile_results: list,
    failed: int,
    run_metrics: dict,
    run_failed_nodes: dict,
    batch_verdicts: list,
    cb,
    *,
    node_failures,
    last_batch_verdict,
) -> tuple[int, dict, dict]:
    run_failed_nodes.update(node_failures or {})
    failed += final_failed
    batch_verdicts.append(last_batch_verdict)
    if final_results:
        tile_results.extend(final_results)
    if final_metrics:
        run_metrics = final_metrics
    consolidated_outputs: dict = {}
    if final_out:
        consolidated_outputs = final_out
        outputs.update(final_out)
    if cb.on_consolidated_outputs:
        cb.on_consolidated_outputs(dict(consolidated_outputs))
    return failed, run_metrics, consolidated_outputs


def _consolidate_deferred(
    outputs: dict,
    tile_results: list,
    failed: int,
    run_metrics: dict,
    run_failed_nodes: dict,
    batch_verdicts: list,
    cancelled: bool,
    deferred: set,
    segment_output_payloads: list[dict],
    iids: list,
    edges: list,
    configs: dict,
    cb,
    session_root,
    session_dir: Path,
    batches: list,
    seg_sig: str,
    providers_by_port: dict,
    *,
    run_batch,
    get_node_failures,
    get_last_batch_verdict,
) -> tuple[int, dict, dict]:
    consolidated_outputs: dict = {}
    if not cancelled and deferred:
        if cb.on_message:
            cb.on_message(
                f"Consolidating {len(deferred)} deferred node(s) from "
                f"{len(segment_output_payloads) or 1} segment product(s)...",
                "info",
            )
        final_dir = session_dir / "final"
        final_iids = [i for i in iids if i in deferred]
        final_edges = [
            e for e in edges if e[0] in deferred and e[1] in deferred
        ]
        final_out, final_results, final_failed, _, final_metrics = run_batch(
            final_iids,
            final_edges,
            configs,
            cb,
            session_root,
            session_dir,
            final_dir,
            [],
            batch_index=len(batches),
            batch_count=len(batches),
            seg_sig=seg_sig,
            segment_outputs=segment_output_payloads or [dict(outputs)],
            providers_by_port=providers_by_port,
        )
        failed, run_metrics, consolidated_outputs = _apply_deferred_batch(
            final_out,
            final_results,
            final_failed,
            final_metrics,
            outputs,
            tile_results,
            failed,
            run_metrics,
            run_failed_nodes,
            batch_verdicts,
            cb,
            node_failures=get_node_failures(),
            last_batch_verdict=get_last_batch_verdict(),
        )
    return failed, run_metrics, consolidated_outputs


def _finalize_batches(
    outputs: dict,
    tile_results: list,
    failed: int,
    run_metrics: dict,
    run_failed_nodes: dict,
    batch_verdicts: list,
    cancelled: bool,
    deferred: set,
    segments: list | None,
    segment_output_payloads: list[dict],
    iids: list,
    edges: list,
    configs: dict,
    cb,
    session_root,
    session_dir: Path,
    batches: list,
    seg_sig: str,
    providers_by_port: dict,
    tiling_triggers: list,
    *,
    run_batch,
    get_node_failures,
    get_last_batch_verdict,
    resolve_merge_segments,
    build_segment_vrts,
) -> _FinalizeResult:
    failed, run_metrics, consolidated_outputs = _consolidate_deferred(
        outputs,
        tile_results,
        failed,
        run_metrics,
        run_failed_nodes,
        batch_verdicts,
        cancelled,
        deferred,
        segment_output_payloads,
        iids,
        edges,
        configs,
        cb,
        session_root,
        session_dir,
        batches,
        seg_sig,
        providers_by_port,
        run_batch=run_batch,
        get_node_failures=get_node_failures,
        get_last_batch_verdict=get_last_batch_verdict,
    )
    if (
        not cancelled
        and failed == 0
        and segments is not None
        and len(segments) > 1
        and not resolve_merge_segments(configs, tiling_triggers)
    ):
        build_segment_vrts(
            session_dir,
            segments,
            segment_output_payloads,
            outputs,
            configs,
            cb,
        )
    return _FinalizeResult(
        outputs,
        tile_results,
        failed,
        run_metrics,
        run_failed_nodes,
        batch_verdicts,
        consolidated_outputs,
    )


def _write_parent_state(
    session_dir: Path,
    segments: list,
    batch_verdicts: list,
    outputs: dict,
    consolidated_outputs: dict,
    run_failed_nodes: dict,
    failed: int,
    cancelled: bool,
    tiles: list,
    run_metrics: dict,
    tiling,
    session_crs,
    cb,
    *,
    modules,
    acceleration,
    write_parent_session_state,
    write_aggregate_quality_report,
) -> None:
    write_parent_session_state(
        session_dir,
        outputs,
        consolidated_outputs,
        run_failed_nodes,
        failed,
        cancelled,
    )
    parent_meta = {
        "pipeline_status": (
            "cancelled"
            if cancelled
            else ("failed" if failed else "completed")
        ),
        "segments": [
            {
                "dir": f"lotes/segment_{k:04d}",
                "tiles": len(batch_tiles),
                "points": int(
                    sum(t.get("point_count", 0) for t in batch_tiles)
                ),
            }
            for k, batch_tiles in enumerate(segments)
        ],
        "source_file": prov.normalize_path(tiling.source_file) if tiling else "",
        "crs": session_crs,
        "cell_size": RASTER_CELL_SIZE,
        "tiles": len(tiles),
        "nodes": list(modules.values()),
        "instances": [
            {"iid": iid, "module": module} for iid, module in modules.items()
        ],
        "acceleration": acceleration.as_dict(),
    }
    (session_dir / "session_meta.json").write_text(
        json.dumps(parent_meta, indent=2, default=str),
        encoding="utf-8",
    )
    write_aggregate_quality_report(
        session_dir,
        batch_verdicts,
        parent_meta,
        tiles,
        run_metrics,
        cancelled,
        failed,
    )


def _finish_run(
    cancelled: bool,
    cb,
    outputs: dict,
    tile_results: list,
    failed: int,
    tiles: list,
    run_metrics: dict,
    batches: list,
    segments: list | None,
    tiling,
    publishable_outputs,
) -> None:
    if cancelled:
        return
    if cb.on_finished:
        cb.on_finished(
            publishable_outputs(outputs),
            tile_results,
            failed,
            tiles,
            run_metrics,
        )
    if cb.on_message:
        cb.on_message(
            translate("Quality report written: {name}").format(
                name="quality_report.json"
            ),
            "info",
        )
        mode = str((run_metrics or {}).get("execution_mode") or "")
        mode_suffix = ""
        if mode == "cache_only":
            mode_suffix = " [cache_only — reused from cache, no recomputation]"
        elif mode == "partial_cache":
            n_reused = len((run_metrics or {}).get("reused_nodes") or ())
            mode_suffix = f" [partial_cache — {n_reused} node(s) reused]"
        if tiles:
            seg_text = f" in {len(batches)} segments" if segments else ""
            empty_text = ""
            if tiling and getattr(tiling, "tiles_skipped_empty", 0):
                empty_text = (
                    f" — {tiling.tiles_skipped_empty} empty cells skipped"
                )
            cb.on_message(
                f"Pipeline finished — {len(tiles)} tiles processed "
                f"({failed} with errors){seg_text}{empty_text}{mode_suffix}",
                "success" if failed == 0 else "error",
            )
        else:
            cb.on_message(
                f"Pipeline finished{mode_suffix}",
                "success" if failed == 0 else "error",
            )


def _provenance_node_entry(
    iid: str,
    artifacts: Path,
    fps: dict[str, str],
    order_set: set[str],
    node_outputs: dict,
    configs: dict,
    *,
    modules: dict[str, str],
    node_caps,
    provenance_bundle_files,
    bundle_files,
    reused_iids: set[str],
    reused_prev: dict | None,
    node_failures: dict[str, str],
    warn_glob_mismatch,
) -> dict | None:
    module_id = modules.get(iid, iid)
    caps = node_caps(iid, configs)
    if not (
        caps.get("tile_task")
        or caps.get("barrier_task")
        or caps.get("consolidate_task")
    ):
        return None
    entry = {
        "module": module_id,
        "fp": fps.get(iid, ""),
        "files": provenance_bundle_files(
            artifacts,
            module_id,
            configs.get(iid),
            iid,
            order_set,
            bundle_files=bundle_files,
            reused_iids=reused_iids,
            reused_prev=reused_prev,
        ),
        "output": node_outputs.get(iid),
    }
    if iid in node_failures:
        entry["error"] = node_failures[iid]
    elif (
        iid not in reused_iids
        and entry["output"] is None
        and not entry["files"]
    ):
        entry["incomplete"] = True
    if (
        entry["output"] is not None
        and not entry["files"]
        and caps.get("output_globs")
        and not caps.get("tile_task")
        and (
            caps.get("barrier_task")
            or caps.get("consolidate_task")
            or caps.get("input_file_key")
        )
    ):
        warn_glob_mismatch(module_id, caps["output_globs"])
    return entry


def _save_provenance(
    session_dir: Path,
    source_fps: dict[str, str] | str,
    tiles_dir: Path,
    fps: dict[str, str],
    order: list[str],
    tiles: list,
    node_outputs: dict | None = None,
    configs: dict | None = None,
    *,
    artifacts_root,
    provenance_path,
    provenance_node_entry,
) -> dict[str, dict]:
    """Persist provenance.json with the fingerprint and products of each node."""
    node_outputs = node_outputs or {}
    configs = configs or {}
    artifacts = artifacts_root(session_dir)
    order_set = set(order)
    nodes = {}
    for iid in order:
        entry = provenance_node_entry(
            iid, artifacts, fps, order_set, node_outputs, configs,
        )
        if entry is not None:
            norm_entry = dict(entry)
            if isinstance(norm_entry.get("files"), list):
                norm_entry["files"] = [
                    prov.normalize_path(f) for f in norm_entry["files"]
                ]
            if norm_entry.get("output") is not None:
                norm_entry["output"] = prov.normalize_nested_paths(
                    norm_entry["output"], relative_to=session_dir
                )
            nodes[iid] = norm_entry
    src_fps = source_fps if isinstance(source_fps, dict) else {"": source_fps}
    rel_base = session_dir.parent
    norm_tiles = []
    for t in tiles:
        td = dict(t)
        for key in ("file", "path", "source_file"):
            if td.get(key):
                td[key] = prov.normalize_path(td[key], relative_to=rel_base)
        norm_tiles.append(td)
    data = {
        "source_fp": next(iter(src_fps.values()), ""),
        "source_fps": src_fps,
        "tiles_dir": prov.normalize_path(tiles_dir, relative_to=rel_base),
        "tiles": norm_tiles,
        "nodes": nodes,
    }
    session_dir.mkdir(parents=True, exist_ok=True)
    prov_file = provenance_path(session_dir)
    prov_file.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return nodes


def _write_parent_session_state(
    session_dir: Path,
    outputs: dict,
    consolidated_outputs: dict,
    failed_nodes: dict,
    failed: int,
    cancelled: bool,
    *,
    modules: dict[str, str],
) -> None:
    """Write the segmented parent state with final-only products."""
    final_outputs: dict = {}
    for iid, payload in (consolidated_outputs or {}).items():
        if isinstance(payload, dict):
            final_outputs[iid] = dict(payload)
    for iid, payload in (outputs or {}).items():
        if not isinstance(payload, dict):
            continue
        vrts = {
            key: value for key, value in payload.items()
            if str(key).startswith("vrt_mosaic")
        }
        if vrts:
            final_outputs.setdefault(iid, {}).update(vrts)
    state = {
        "tiles": [],
        "completed_nodes": sorted(final_outputs),
        "failed_nodes": sorted(failed_nodes or {}),
        "node_outputs": final_outputs,
        "node_modules": dict(modules),
        "pipeline_status": (
            "cancelled"
            if cancelled
            else ("failed" if failed else "completed")
        ),
        "session_scope": "segments",
    }
    try:
        (session_dir / "session_state.json").write_text(
            json.dumps(state, indent=2, default=str), encoding="utf-8"
        )
    except OSError as exc:
        logger.warning(
            "Could not write parent session state %s: %s", session_dir, exc
        )


def _write_qgis_project(
    session_dir: Path | None,
    cb,
    *,
    last_metrics: dict | None,
    failure_reason,
    on_project_built=None,
) -> Path | None:
    """Export the finished session as a QGIS project (best-effort)."""
    if session_dir is None:
        return None
    session_dir = Path(session_dir)
    if (session_dir / "artifacts").is_dir() and cb.on_message:
        cb.on_message("Exporting QGIS project...", "info")
    try:
        from lynceus.processing.qgis_project import (
            MANIFEST_NAME,
            build_qgis_project,
        )

        project = build_qgis_project(session_dir)
    except Exception as exc:
        logger.warning("QGIS project export failed: %s", exc)
        if cb.on_message:
            cb.on_message(
                f"QGIS project export failed: {failure_reason(exc)}",
                "warning",
            )
        return None
    if project is None:
        return None
    if callable(on_project_built):
        on_project_built(project)
    relative_project = project.name
    try:
        state_file = session_dir / "session_state.json"
        state = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(state, dict):
            state["qgis_project"] = relative_project
            state["qgis_project_manifest"] = MANIFEST_NAME
            state_file.write_text(
                json.dumps(state, indent=2, default=str), encoding="utf-8"
            )
    except Exception as exc:
        logger.warning("Could not record QGIS project in state: %s", exc)
    if isinstance(last_metrics, dict):
        last_metrics["qgis_project"] = str(project)
    if cb.on_qgis_project:
        try:
            cb.on_qgis_project(str(project))
        except Exception:
            logger.warning("on_qgis_project callback failed", exc_info=True)
    if cb.on_message:
        cb.on_message(
            f"QGIS project ready: {relative_project}",
            "info",
        )
    return project


def _sweep_intermediates(
    tiles_tmp: Path | None,
    keep_intermediates: bool,
    main_session_dir: Path | None,
    *,
    sweep_session,
    clear_tiles_tmp=None,
) -> None:
    """Delete per-run intermediates, keeping only final products."""
    if tiles_tmp is not None:
        if callable(clear_tiles_tmp):
            clear_tiles_tmp()
        shutil.rmtree(tiles_tmp, ignore_errors=True)
    if keep_intermediates:
        return
    if main_session_dir is None:
        return
    session_dir = Path(main_session_dir)
    targets = [session_dir]
    for sub in ("lotes", "final"):
        subdir = session_dir / sub
        if subdir.is_dir():
            targets.extend(
                sorted(p for p in subdir.iterdir() if p.is_dir()))
    for target in targets:
        try:
            sweep_session(target)
        except Exception as exc:
            logger.warning(
                "Intermediate sweep skipped %s: %s", target, exc
            )


def _sweep_session(session_dir: Path, configs: dict | None = None) -> int:
    """Delete intermediate files of one mini-session; return the count."""
    try:
        data = json.loads(
            (session_dir / "provenance.json").read_text(encoding="utf-8")
        )
        entries = data.get("nodes", {})
    except (OSError, ValueError, TypeError):
        return 0
    if not isinstance(entries, dict):
        return 0
    configs = configs or {}
    entry_iids = set(entries)
    keep_rel: set[str] = set()
    for iid, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        try:
            caps = effective_node_caps(
                entry.get("module", ""), configs.get(iid)
            )
        except Exception:
            caps = {}
        if (
            caps.get("barrier_task")
            or caps.get("consolidate_task")
            or caps.get("input_file_key")
        ) and not caps.get("tile_task"):
            for rel in entry.get("files", []) or []:
                keep_rel.add(str(rel))
    artifacts = session_dir / "artifacts"
    removed = 0
    if artifacts.is_dir():
        for path in sorted(artifacts.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(artifacts).as_posix()
            if rel in keep_rel:
                continue  # pure barrier/merge/input product, anywhere
            parts = Path(rel).parts
            if len(parts) == 1:
                continue  # barrier finals live at the artifacts root
            if len(parts) == 2 and parts[0] in entry_iids:
                continue  # input copies live under their instance id
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
        # Drop dirs left empty by the sweep (bottom-up, best-effort).
        for path in sorted(
            (p for p in artifacts.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            try:
                path.rmdir()
            except OSError:
                pass
    if removed:
        logger.info(
            "Intermediate sweep: %d file(s) removed in %s",
            removed,
            session_dir,
        )
    return removed


def _update_session_meta(
    session_dir: Path | None,
    status: str,
    node_failures: dict[str, str] | None = None,
) -> None:
    """Record how the run ended in session_meta.json."""
    if not session_dir:
        return
    meta_file = session_dir / "session_meta.json"
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        meta = {}
    meta["pipeline_status"] = status
    if node_failures:
        meta["failure_reasons"] = dict(node_failures)
    meta_file.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def _stash_tiling_telemetry(
    session_dir: Path | None,
    tilings: dict | None,
) -> None:
    """Copy each source's leg file next to the session (auto record)."""
    tilings = tilings or {}
    if not tilings or not session_dir:
        return
    multi = len(tilings) > 1
    for iid, tiling in tilings.items():
        try:
            src = (
                Path(getattr(tiling, "output_dir", "")) /
                "tiling_telemetry.jsonl"
            )
        except (OSError, TypeError, ValueError):
            continue
        name = (
            f"tiling_telemetry_{fs_safe_scope(iid)}.jsonl"
            if multi
            else "tiling_telemetry.jsonl"
        )
        try:
            if src.is_file():
                shutil.copy2(src, Path(session_dir) / name)
        except OSError:
            continue


def _reject_ghost_products(
    outputs: dict,
    iids: list,
    configs: dict | None,
    cb,
    exclude: set | None = None,
    *,
    node_caps,
    node_display_name,
) -> int:
    """Drop barrier payloads advertising files that were never written."""
    excluded = exclude or set()
    rejected = 0
    for iid in list(outputs):
        if iid in excluded:
            continue
        try:
            caps = node_caps(iid, configs)
        except Exception:
            continue
        if not (caps.get("barrier_task") or caps.get("consolidate_task")):
            continue
        payload = outputs.get(iid)
        if not isinstance(payload, dict):
            continue
        advertised = payload.get("file")
        if (
            isinstance(advertised, str)
            and advertised
            and not Path(advertised).is_file()
        ):
            label = node_display_name(iid)
            if cb.on_node_status:
                cb.on_node_status(iid, "error")
            if cb.on_message:
                cb.on_message(
                    f"{label} reported '{Path(advertised).name}' but the "
                    "file was not written — check the node inputs",
                    "error",
                )
            del outputs[iid]
            rejected += 1
    return rejected


def _apply_qml(
    outputs: dict,
    cb,
    configs: dict | None = None,
    *,
    node_caps,
) -> None:
    """Generate QGIS sidecar styles for run products."""
    try:
        from lynceus.processing.qml_style import style_outputs

        qml_specs: dict[str, dict] = {}
        for iid in outputs:
            caps = node_caps(iid, configs)
            qml_specs[iid] = caps.get("qml") or {}
        n = style_outputs(outputs, qml_specs)
        if n and cb.on_message:
            cb.on_message(f"QGIS styles generated ({n} .qml)", "info")
    except Exception as exc:
        logger.warning("QML generation skipped: %s", exc)


def _emit_warnings(
    cb,
    outputs: dict,
    tile_results: list,
) -> None:
    """Forward warning lists from barriers and tile results."""
    if not cb.on_message:
        return
    seen: set[str] = set()
    for source in (*outputs.values(), *tile_results):
        for warning in source.get("warnings", []) or []:
            if not isinstance(warning, str) or warning in seen:
                continue
            seen.add(warning)
            cb.on_message(warning, "warning")
