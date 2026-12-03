# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""File-queue execution driver helpers for NodeCanvasView (GUI thread)."""

from __future__ import annotations

import copy
from pathlib import Path

from lynceus.plugins.locale import t
from lynceus.ui.nodes.node_item import STATUS_IDLE


def manage_file_queue(canvas, item) -> None:
    """Open the queue manager for one file-backed node item."""
    from lynceus.ui.nodes.widgets.file_queue_dialog import FileQueueDialog

    dialog = FileQueueDialog(
        canvas, item.file_queue(), item._queue_filters()
    )
    dialog.exec()
    item.set_file_queue(dialog.queue())


def queue_file_label(canvas) -> str:
    """Gallery/chip label of the iteration being published."""
    queue = canvas._file_queue or {}
    files = queue.get("files", [])
    index = int(queue.get("index", 0))
    name = Path(files[index]).name if index < len(files) else "?"
    total = len(files)
    return t("File {k} of {n}: {name}").format(
        k=index + 1, n=total, name=name
    )


def queue_override(canvas) -> dict:
    """Per-run file override for the current queue iteration."""
    queue = canvas._file_queue or {}
    files = queue.get("files", [])
    index = int(queue.get("index", 0))
    if not queue.get("iid") or index >= len(files):
        return {}
    return {queue["iid"]: files[index]}


def start_file_queue(
    canvas,
    item,
    nodes: list,
    edges: list,
    source_paths: dict,
    configs: dict,
    run_prefs: dict,
) -> None:
    """Begin a chained queue: one engine run per existing file."""
    from lynceus.nodes import _file_queue as fq

    existing, missing = fq.partition_existing(item.file_queue())
    order = list(item.file_queue())
    results = [
        {"file": path, "ok": False, "reason": "File not found"}
        for path in missing
    ]
    if not existing:
        canvas._emit(fq.summarize_queue(results), "warning")
        canvas._sync_toolbar_state("idle")
        canvas._clear_run_pending()
        return
    if len(existing) > 1:
        warn_queue_merge(canvas, item, nodes, edges, configs)
    canvas._file_queue = {
        "iid": item.iid,
        "files": existing,
        "index": 0,
        "results": results,
        "order": order,
        "nodes": list(nodes),
        "edges": list(edges),
        "configs": copy.deepcopy(configs),
        "source_paths": dict(source_paths),
        "prefs": dict(run_prefs),
        "stop": False,
        "got_finished": False,
    }
    canvas._queue_flat = []
    launch_queue_iteration(canvas)


def warn_queue_merge(
    canvas, item, nodes: list, edges: list, configs: dict
) -> None:
    """Heads-up when a chain re-runs a consolidation for every file."""
    from lynceus.processing.steps import effective_node_caps

    merge_iids = {
        iid
        for iid, nid in nodes or []
        if effective_node_caps(nid, configs.get(iid)).get("consolidator")
    }
    if not merge_iids:
        return
    children: dict[str, set] = {}
    for edge in edges or []:
        if len(edge) < 2:
            continue
        children.setdefault(edge[0], set()).add(edge[1])
    seen: set = set()
    stack = [item.iid]
    reachable: set = set()
    while stack:
        iid = stack.pop()
        if iid in seen:
            continue
        seen.add(iid)
        if iid in merge_iids:
            reachable.add(iid)
        stack.extend(children.get(iid, ()))
    if reachable:
        names = [
            canvas._item_by_iid.get(iid).display_name()
            for iid in sorted(reachable)
            if canvas._item_by_iid.get(iid) is not None
        ]
        canvas._emit(
            t(
                "File queue: the merge/consolidate node(s) will re-run "
                "for every queued file ({names})"
            ).format(names=", ".join(names)),
            "warning",
        )


def launch_queue_iteration(canvas) -> None:
    """Start the engine run for the current queue file (GUI thread).

    Runs on frozen run arguments (nodes/edges/configs/source_paths from
    queue start) plus the per-file override: live edits stay staged and
    never leak into later iterations. Called from the post-cleanup
    closed signal, so the previous pool is already joined.
    """
    queue = canvas._file_queue
    if queue is None:
        return
    queue["got_finished"] = False
    canvas._queue_iter = []
    # Fresh per-iteration accumulators (stashed into _queue_flat on
    # finish); node outlines pulse again from idle.
    canvas._had_segments = False
    canvas._segment_products = {}
    canvas._flat_products = []
    canvas._live_products = {}
    canvas._batch_active = False
    scope_iids = {iid for iid, _ in queue["nodes"]}
    for iid, item in canvas._item_by_iid.items():
        if iid in scope_iids:
            item.set_status(STATUS_IDLE)
    chip = getattr(canvas, "_segment_chip", None)
    if chip is not None:
        chip.setText(queue_file_label(canvas))
        chip.setVisible(True)
        canvas._position_status_chip()
    prefs = queue["prefs"]
    canvas._pipeline.set_acceleration_mode(prefs["acceleration_mode"])
    canvas._pipeline.set_acceleration_backend(
        prefs["acceleration_backend"], prefs["acceleration_device"]
    )
    canvas.pipeline_started.emit()
    canvas._pipeline.run(
        queue["nodes"],
        queue["edges"],
        queue["source_paths"],
        canvas._pipeline_callbacks(),
        session_root=canvas.session_root,
        configs=copy.deepcopy(queue["configs"]),
        max_workers=prefs["max_workers"],
        memory_budget_bytes=prefs["memory_budget_bytes"],
        operator=prefs["operator"],
        keep_intermediates=prefs["keep_intermediates"],
        file_overrides=queue_override(canvas),
    )


def record_queue_result(
    canvas, outputs: dict, failed: int, tiles: list, metrics: dict
) -> None:
    """Stash one iteration: result row + its gallery block."""
    queue = canvas._file_queue
    if queue is None:
        return
    files = queue["files"]
    index = int(queue["index"])
    path = files[index] if index < len(files) else "?"
    blocked = next(
        (
            str(key)
            for key in (metrics or {})
            if str(key).startswith("blocked_by_")
        ),
        None,
    )
    if blocked is not None:
        ok, reason = False, f"Blocked ({blocked})"
    elif failed:
        names = []
        failed_map = (
            metrics.get("failed_nodes")
            if isinstance(metrics, dict)
            else None
        )
        if isinstance(failed_map, dict) and failed_map:
            failed_iids = sorted(failed_map)
        else:
            try:
                failed_iids = canvas._pipeline.session_state.get(
                    "failed_nodes", []
                )
            except (AttributeError, RuntimeError, TypeError):
                failed_iids = []
        for iid in failed_iids:
            item = canvas._item_by_iid.get(iid)
            try:
                names.append(
                    item.display_name() if item is not None else iid
                )
            except (AttributeError, RuntimeError, TypeError):
                names.append(iid)
        detail = ", ".join(names[:3])
        if len(names) > 3:
            detail += ", …"
        reason = (
            f"{failed} failed task(s): {detail}"
            if detail
            else f"{failed} failed task(s)"
        )
        ok = False
    else:
        ok, reason = True, ""
    queue["results"].append({"file": path, "ok": ok, "reason": reason})
    queue["got_finished"] = True
    label = queue_file_label(canvas)
    per_file = list(getattr(canvas, "_queue_iter", []))
    for _iid, live in canvas._live_products.items():
        per_file.extend(live)
    if not canvas._had_segments:
        fresh = {
            iid: out
            for iid, out in outputs.items()
            if iid not in canvas._live_products
        }
        per_file.extend(
            canvas._flatten_products(
                fresh,
                segment=label,
                segment_index=index,
                file_overrides=queue_override(canvas),
            )
        )
    else:
        per_file.extend(canvas._flat_products)
    canvas._queue_flat.extend(per_file)
    canvas._queue_iter = []
    canvas._live_products = {}
    if per_file:
        canvas._maybe_show_live_notice()
    canvas.outputs_updated.emit(list(canvas._queue_flat))
    canvas._clear_node_statuses(only_processing=True)


def on_pipeline_closed(canvas) -> None:
    """Advance the file queue once the run is fully closed (GUI thread)."""
    queue = canvas._file_queue
    if queue is None:
        return
    if not queue["got_finished"]:
        # No finished signal arrived (pipeline error or cancel): record
        # the iteration before moving on so the summary stays exact.
        files = queue["files"]
        index = int(queue["index"])
        path = files[index] if index < len(files) else "?"
        reason = "Cancelled" if queue["stop"] else "Pipeline error"
        queue["results"].append({"file": path, "ok": False, "reason": reason})
    if queue["stop"] or int(queue["index"]) >= len(queue["files"]) - 1:
        finish_queue(canvas)
        return
    queue["index"] = int(queue["index"]) + 1
    launch_queue_iteration(canvas)


def finish_queue(canvas) -> None:
    """Publish the queue summary and close staging (GUI thread)."""
    from lynceus.nodes import _file_queue as fq

    queue = canvas._file_queue
    canvas._file_queue = None
    if queue is None:
        return
    order = {path: pos for pos, path in enumerate(queue["order"])}
    results = sorted(
        queue["results"],
        key=lambda row: order.get(row.get("file"), 2 ** 31),
    )
    summary = fq.summarize_queue(results, stopped=bool(queue["stop"]))
    all_ok = all(row.get("ok") for row in results)
    tray = getattr(canvas, "_notice_tray", None)
    if tray is not None:
        tray.set_run_active(False)
    canvas._emit(summary, "success" if all_ok else "warning")
    chip = getattr(canvas, "_segment_chip", None)
    if chip is not None:
        chip.hide()
    canvas._hide_live_notice()
    canvas._sync_toolbar_state("idle")
    # Staging: pending edits accumulated across the whole queue resolve
    # once, like a single run.
    canvas._ask_apply_pending()
