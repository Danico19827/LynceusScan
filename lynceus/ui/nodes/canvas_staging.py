# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Run-staging helpers: snapshot diff, pending-edits prompt, and discard."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

from lynceus.plugins.locale import t

PENDING_OPACITY = 0.45


def set_run_pending(canvas, active: bool) -> None:
    """Update staging state chip without dimming the whole canvas."""
    _ = active
    canvas._update_pending_chip()


def clear_run_pending(canvas) -> None:
    """End staging without changing the live canvas."""
    canvas._run_active = False
    canvas._graph_snapshot = None
    set_run_pending(canvas, False)
    canvas._emit_history_state()


def _strip_subgraph_views(cfg):
    """Strip transient viewport state from nested group configs for diffing."""
    if not isinstance(cfg, dict) or "subgraph" not in cfg:
        return cfg
    out = dict(cfg)
    sub = out.get("subgraph")
    if isinstance(sub, dict):
        sub_clean = {k: v for k, v in sub.items() if k != "view"}
        if isinstance(sub_clean.get("nodes"), list):
            sub_clean["nodes"] = [
                {**n, "config": _strip_subgraph_views(n.get("config"))}
                if isinstance(n, dict)
                else n
                for n in sub_clean["nodes"]
            ]
        out["subgraph"] = sub_clean
    return out


def pending_diff(canvas) -> dict:
    """Compare the live canvas with the run-start snapshot."""
    snap = canvas._graph_snapshot or {}
    snap_nodes = {n["iid"]: n for n in snap.get("nodes", [])}
    snap_edges = {
        (e["src"], e["dst"], e.get("src_out", 0), e.get("dst_in", 0))
        for e in snap.get("edges", [])
    }

    current = canvas.serialize_graph()
    cur_nodes = {n["iid"]: n for n in current["nodes"]}
    cur_edges = {
        (e["src"], e["dst"], e.get("src_out", 0), e.get("dst_in", 0))
        for e in current["edges"]
    }

    added = sorted(set(cur_nodes) - set(snap_nodes))
    removed = sorted(set(snap_nodes) - set(cur_nodes))
    added_edges = len(cur_edges - snap_edges)
    removed_edges = len(snap_edges - cur_edges)
    config_changed = [
        iid
        for iid in set(snap_nodes) & set(cur_nodes)
        if _strip_subgraph_views(snap_nodes[iid].get("config"))
        != _strip_subgraph_views(cur_nodes[iid].get("config"))
    ]

    return {
        "added_nodes": added,
        "removed_nodes": removed,
        "added_edges": added_edges,
        "removed_edges": removed_edges,
        "config_changed": config_changed,
    }


def pending_has_changes(canvas) -> bool:
    """True when the canvas differs from the run-start snapshot."""
    diff = pending_diff(canvas)
    return any(
        [
            *diff["added_nodes"],
            *diff["removed_nodes"],
            diff["added_edges"],
            diff["removed_edges"],
            *diff["config_changed"],
        ]
    )


def ask_apply_pending(canvas) -> None:
    """Ask whether to apply or discard edits made during the run."""
    diff = pending_diff(canvas)
    if not any(
        [
            *diff["added_nodes"],
            *diff["removed_nodes"],
            diff["added_edges"],
            diff["removed_edges"],
            *diff["config_changed"],
        ]
    ):
        clear_run_pending(canvas)
        return

    lines = []
    if diff["added_nodes"]:
        lines.append(t("- {n} node(s) added").format(n=len(diff["added_nodes"])))
    if diff["removed_nodes"]:
        lines.append(t("- {n} node(s) removed").format(n=len(diff["removed_nodes"])))
    if diff["added_edges"] or diff["removed_edges"]:
        lines.append(
            t("- {a} connection(s) added, {r} connection(s) removed").format(
                a=diff["added_edges"], r=diff["removed_edges"]
            )
        )
    if diff["config_changed"]:
        lines.append(
            t("- configuration changed on {n} node(s)").format(
                n=len(diff["config_changed"])
            )
        )

    box = QMessageBox(canvas)
    box.setWindowTitle(t("Run finished"))
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(
        t(
            "The run finished. While it was running you changed the canvas.\n"
            "These changes do not affect the finished session."
        )
    )
    box.setInformativeText("\n".join(lines))
    apply_btn = box.addButton(
        t("Apply changes"), QMessageBox.ButtonRole.AcceptRole
    )
    box.addButton(
        t("Discard changes"), QMessageBox.ButtonRole.DestructiveRole
    )
    box.exec()

    if box.clickedButton() is apply_btn:
        clear_run_pending(canvas)
        canvas._record_current_state("run")
    else:
        discard_pending_changes(canvas)


def discard_pending_changes(canvas) -> None:
    """Restore the canvas to its exact pre-run state."""
    snapshot = canvas._graph_snapshot or {}
    canvas._run_active = False
    canvas._graph_snapshot = None
    canvas.restore_graph(snapshot)
    set_run_pending(canvas, False)
    canvas._merge_since = None
    canvas._emit_history_state()
