# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Stacked notice tray and repeating-warning grouping for the node canvas."""

from __future__ import annotations

import re
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
)

from lynceus.plugins.locale import t
from lynceus.ui.icons import (
    ICON_CHEVRON_DOWN,
    ICON_CHEVRON_RIGHT,
    ICON_CLOSE,
    bind_themed_icon,
)

NOTICE_MARGIN = 10
NOTICE_MAX_WIDTH = 360
NOTICE_ROW_MAX_TEXT = 300
NOTICE_AUTOHIDE_MS = 7000
NOTICE_MAX_ROWS = 25
PERSISTENT_NOTICE_KINDS = ("warning", "error")
#: Longest failure reason shown per node in the end-of-run report (chars);
#: engine reasons can carry an OOM hint, the full text stays on disk.
FAILURE_REASON_MAX = 200

_NOTICE_CAP = NOTICE_MAX_ROWS
_NOTICE_EXCERPT_CHARS = NOTICE_ROW_MAX_TEXT
_NOTICE_COLLAPSED_CAP = 3
_NOTICE_SHOW_MORE_STEP = 5

# Textual progress markers ("Tiling... 14%", "DTM 3/51 | CHM 2/51"): once a
# transient row is updated with such a message it stops auto-hiding, so it
# never flickers during sparse (>autohide gap) heavy phases. It is removed
# explicitly when the run finishes/cancels. The tiling message carries a
# rate suffix ("Tiling... 14% (2.5 M pts/s)"); the optional tail keeps it
# pinned.
_PROGRESS_RE = re.compile(r"%(\s*\(.*\))?$|\d+/\d+", re.IGNORECASE)
_PCT_RE = re.compile(r"(?<!\d)(\d{1,3})%")
_RATIO_RE = re.compile(r"(?<![A-Za-z0-9_/])(\d+)/(\d+)")
_RATIO_SKIP_PREFIXES = ("segment", "part", "file", "batch")
_ELAPSED_IDLE_S = 3.0


def _extract_progress_pct(text: str) -> int | None:
    """Extract a 0..100 integer progress percentage from a status message, or None."""
    m = _PCT_RE.search(text or "")
    if m is not None:
        return max(0, min(100, int(m.group(1))))
    done_sum = 0
    total_sum = 0
    for rm in _RATIO_RE.finditer(text or ""):
        prefix = text[: rm.start()].rstrip().lower()
        if prefix.endswith(_RATIO_SKIP_PREFIXES):
            continue
        done_v = int(rm.group(1))
        total_v = int(rm.group(2))
        if total_v > 0:
            done_sum += done_v
            total_sum += total_v
    if total_sum > 0:
        return max(0, min(100, int(done_sum * 100 / total_sum)))
    return None


def _format_elapsed(seconds: float) -> str:
    """Format an elapsed duration compactly (e.g. ``12s`` or ``02:15``)."""
    secs = max(0, int(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    return f"{mins:02d}:{rem:02d}"

NOTICE_KIND_COLORS = {
    "info": "#7aa8d4",
    "action": "#d4a94e",
    "warning": "#d4a94e",
    "success": "#6ec87a",
    "error": "#d46a6a",
}
"""Kind colors, mirrored 1:1 by the noticeRow QSS rules (single
source of truth for tests; the stylesheet owns the pixels)."""

_NOTICE_FAMILY_LABELS: dict[str, str] = {
    "datum": "Ground datum missing",
    "dtm": "Outside DTM coverage",
    "ortho_coverage": "Outside orthomosaic / raster coverage",
    "grid": "CHM / metric grid misaligned",
    "withheld": "Vendor withheld flag",
    "overlap": "Vendor overlap flag",
    "resample": "Resampling to first input",
    "bounded": "Bounded (windowed) merge",
}

_TILE_PREFIX_RE = re.compile(r"^[0-9a-f]{6,}_c\d+_r\d+(?:_\d+)?:\s*", re.IGNORECASE)
_TILE_ID_RE = re.compile(r"^[0-9a-f]{6,}_c\d+_r\d+", re.IGNORECASE)


def _humanize_failure_reason(reason: str) -> str:
    """Turn raw low-level exceptions into concise, actionable English guidance."""
    text = " ".join(str(reason or "").split())
    if not text:
        return ""
    low = text.lower()
    if "read failed" in low and "retries" not in low:
        return (
            "Remote data read failed (transient network/server error). "
            "Try running again; for very large areas, use a coarser pixel size."
        )
    if "memoryerror" in low or "unable to allocate" in low:
        return (
            "Out of memory while processing this node. "
            "Try a smaller area, coarser resolution, or enabling tiling/segmentation."
        )
    if "no such file or directory" in low or "cannot open" in low:
        return f"Input file could not be opened — verify the file exists and is readable ({text})."
    if "timed out" in low or "timeout" in low:
        return "Network request timed out — check your internet connection and try again."
    return text


def failure_report_text(
    failed: int,
    failed_nodes: dict | None = None,
    names: dict | None = None,
    peak_mb=None,
    session_dir: str = "",
) -> str:
    """Durable end-of-run failure report (pure; item 44).

    Separates actual root-cause failures from downstream nodes skipped due to
    ``blocked by failed dependency`` so the user sees the real problem first
    instead of a wall of cascading dependency errors.
    """
    nodes_map = failed_nodes or {}
    root_causes: list[tuple[str, str]] = []
    skipped_count = 0
    for iid in sorted(nodes_map):
        raw_reason = " ".join(str(nodes_map[iid] or "").split())
        if raw_reason.lower() == "blocked by failed dependency":
            skipped_count += 1
            continue
        root_causes.append((iid, _humanize_failure_reason(raw_reason)))

    if root_causes and skipped_count > 0:
        lines = [
            f"{len(root_causes)} node(s) failed ({skipped_count} downstream skipped)"
        ]
    else:
        lines = [t("Run finished with {n} failed task(s)").format(n=failed)]

    for iid, reason in root_causes:
        if len(reason) > FAILURE_REASON_MAX:
            reason = reason[: FAILURE_REASON_MAX - 1].rstrip() + "…"
        label = str((names or {}).get(iid) or iid)
        lines.append(f"• {label}: {reason}" if reason else f"• {label}")
    if peak_mb:
        lines.append(
            t("peak RAM {peak} MB").format(peak=round(float(peak_mb), 1))
        )
    if session_dir:
        lines.append(t("Session folder: {path}").format(path=session_dir))
    return "\n".join(lines)


def _notice_family(
    text: str,
    kind: str | None = None,
    code: str | None = None,
) -> tuple[str, str] | None:
    """Group repeating warnings so the tray shows families, not 20 rows.

    Accepts an optional structured ``code`` in ``_NOTICE_FAMILY_LABELS``
    before falling back to substring heuristics on the warning message.
    """
    if code is None and kind in _NOTICE_FAMILY_LABELS:
        code = kind
    if code and code in _NOTICE_FAMILY_LABELS:
        return (code, _NOTICE_FAMILY_LABELS[code])
    low = text.lower()
    if (
        "without ground datum" in low
        or "without a ground datum" in low
        or "no datum to normalize" in low
        or "no ground point within" in low
        or ("no ground points in tile" in low and "no dtm" in low)
    ):
        return ("datum", _NOTICE_FAMILY_LABELS["datum"])
    if "outside orthomosaic coverage" in low or "fell outside orthomosaic" in low:
        return ("ortho_coverage", _NOTICE_FAMILY_LABELS["ortho_coverage"])
    if "outside dtm coverage" in low or "outside its coverage" in low:
        return ("dtm", _NOTICE_FAMILY_LABELS["dtm"])
    if "not aligned with the" in low and ("pixel grid" in low or "ratio" in low):
        return ("grid", _NOTICE_FAMILY_LABELS["grid"])
    if "vendor withheld flag" in low:
        return ("withheld", _NOTICE_FAMILY_LABELS["withheld"])
    if (
        "vendor overlap flag" in low
        or "carry the overlap flag" in low
        or "overlap-flagged points were excluded" in low
    ):
        return ("overlap", _NOTICE_FAMILY_LABELS["overlap"])
    if "differ in resolution" in low and "resampling" in low:
        return ("resample", _NOTICE_FAMILY_LABELS["resample"])
    if (
        "merged in chunks at full resolution" in low
        or "merged in windows" in low
        or "processed in windows" in low
    ):
        return ("bounded", _NOTICE_FAMILY_LABELS["bounded"])
    # Generic fallback for any per-tile warning ("<tile_id>: <N> ...") so
    # multi-tile runs never flood the tray with N identical rows.
    m = _TILE_PREFIX_RE.match(text)
    if m:
        body = text[m.end() :].strip()
        pattern = re.sub(r"\d+(?:\.\d+)?", "#", body)
        return (f"tile:{pattern.lower()}", re.sub(r"\d+(?:\.\d+)?\s*", "", body).strip() or body)
    return None


def _notice_node(text: str) -> str:
    """Node label from a ``"<Node>: <message>"`` prefix, or "" when absent.

    Only a short, punctuation-free prefix is trusted as a node name; generic
    or sentence-like leads (``Source has no ...``) are ignored so the family
    row never lists a whole sentence as a node.
    """
    head, sep, _rest = text.partition(": ")
    if not sep:
        return ""
    head = head.strip()
    if not head or len(head) > 40 or len(head.split()) > 4:
        return ""
    if any(ch in head for ch in ".;!?"):
        return ""
    if head.startswith("Source") or head.startswith("Merge") or _TILE_ID_RE.match(head):
        return ""
    return head


class _NoticeRow(QFrame):
    """A single notice chip of the canvas notice tray."""

    dismissed = Signal()

    def __init__(self, text: str, kind: str, autohide: bool):
        super().__init__()
        self.setObjectName("noticeRow")
        # Kind-driven QSS (no inline stylesheets): themes keep working.
        self.setProperty("noticeKind", kind)
        self._text = text
        self._live_active = False
        self._last_update_ts = time.monotonic()

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 7, 6, 7)
        outer.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        dot = QLabel("")
        dot.setObjectName("noticeDot")
        dot.setFixedSize(8, 8)
        self._body = QLabel(t(text))
        self._body.setObjectName("noticeText")
        self._body.setWordWrap(True)
        self._body.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        dismiss = QToolButton()
        dismiss.setObjectName("noticeDismiss")
        dismiss.setAutoRaise(True)
        dismiss.setFixedSize(20, 20)
        dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        dismiss.setToolTip(t("Dismiss"))
        bind_themed_icon(dismiss, ICON_CLOSE, "muted", 11)
        dismiss.clicked.connect(self.dismissed)
        top.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop)
        top.addWidget(self._body, 1)
        top.addWidget(dismiss, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(top)

        self._progress = QProgressBar(self)
        self._progress.setObjectName("noticeProgress")
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(4)
        self._progress.setRange(0, 100)
        self._progress.setVisible(False)
        outer.addWidget(self._progress)

        self._activity_timer = QTimer(self)
        self._activity_timer.setInterval(1000)
        self._activity_timer.timeout.connect(self._on_activity_tick)

        if autohide:
            # Child timer: destroyed together with the row, so it never fires
            # after the row has been removed (ex. clear_all).
            self._auto_hide = QTimer(self)
            self._auto_hide.setSingleShot(True)
            self._auto_hide.timeout.connect(self.dismissed)
            self._auto_hide.start(NOTICE_AUTOHIDE_MS)

    def text(self) -> str:
        return self._text

    def _sync_progress_bar(self) -> None:
        pct = _extract_progress_pct(self._text)
        # Keep pulsing at 100% while the run is still active (e.g. finalising
        # spilled partitions or transitioning between stages) so it never looks hung.
        if pct is not None and pct < 100:
            self._progress.setRange(0, 100)
            self._progress.setValue(pct)
        else:
            self._progress.setRange(0, 0)

    def _on_activity_tick(self) -> None:
        if not self._live_active:
            self._activity_timer.stop()
            return
        idle_s = time.monotonic() - self._last_update_ts
        if idle_s >= _ELAPSED_IDLE_S:
            self._body.setText(f"{t(self._text)}  ·  {_format_elapsed(idle_s)}")

    def set_live_progress(self, active: bool) -> None:
        """Toggle the inline activity bar and idle elapsed counter."""
        active = bool(active)
        self._live_active = active
        if active:
            self._sync_progress_bar()
            self._progress.setVisible(True)
            if not self._activity_timer.isActive():
                self._activity_timer.start()
        else:
            self._activity_timer.stop()
            self._progress.setRange(0, 100)
            self._progress.setVisible(False)
            self._body.setText(t(self._text))

    def set_text(self, text: str) -> None:
        self._text = text
        self._last_update_ts = time.monotonic()
        self._body.setText(t(text))
        if self._live_active:
            self._sync_progress_bar()

    def restart_autohide(self) -> None:
        if hasattr(self, "_auto_hide"):
            self._auto_hide.start(NOTICE_AUTOHIDE_MS)

    def pin(self) -> None:
        """Keep the row visible: cancel its auto-hide timer."""
        if hasattr(self, "_auto_hide"):
            self._auto_hide.stop()


class _NoticeTray(QFrame):
    """Stacked notices anchored to the lower-right corner of the canvas.

    Warnings/errors persist until dismissed; transient kinds auto-hide. The
    tray is fed on the GUI thread (queued signals from the worker).
    """

    def __init__(self, canvas):
        super().__init__(canvas.viewport())
        self._canvas = canvas
        self._rows: list[_NoticeRow] = []
        self._transient_row: _NoticeRow | None = None
        self._run_active = False
        self._collapsed = False
        self._show_all = False
        # Group persistent warnings by family so the tray stays readable.
        self._family_counts: dict[str, int] = {}
        self._family_rows: dict[str, _NoticeRow] = {}
        self._family_nodes: dict[str, set[str]] = {}
        self.setObjectName("noticeTray")
        self.setMaximumWidth(NOTICE_MAX_WIDTH)
        self.setVisible(False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        header = QHBoxLayout()
        header.setSpacing(4)
        self._toggle = QToolButton()
        self._toggle.setObjectName("noticeToggle")
        self._toggle.setAutoRaise(True)
        self._toggle.setFixedSize(22, 22)
        self._toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._refresh_toggle_icon = bind_themed_icon(
            self._toggle,
            lambda: ICON_CHEVRON_RIGHT if self._collapsed else ICON_CHEVRON_DOWN,
            "muted",
            12,
        )
        self._toggle.clicked.connect(self.toggle_expanded)
        self._summary = QLabel("0")
        self._summary.setObjectName("noticeSummary")
        self._summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._clear = QToolButton()
        self._clear.setObjectName("noticeClearAll")
        self._clear.setAutoRaise(True)
        self._clear.setFixedSize(22, 22)
        self._clear.setCursor(Qt.CursorShape.PointingHandCursor)
        bind_themed_icon(self._clear, ICON_CLOSE, "muted", 11)
        self._clear.setToolTip(t("Clear all notices"))
        self._clear.clicked.connect(self.clear_all)
        header.addWidget(self._toggle)
        header.addWidget(self._summary, 1)
        header.addWidget(self._clear)
        outer.addLayout(header)

        self._row_box = QVBoxLayout()
        self._row_box.setSpacing(4)
        outer.addLayout(self._row_box)

        self._more_btn = QToolButton()
        self._more_btn.setObjectName("noticeShowMore")
        self._more_btn.setAutoRaise(True)
        self._more_btn.setVisible(False)
        self._more_btn.clicked.connect(self._toggle_show_all)
        outer.addWidget(self._more_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self._update_toggle()

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    def add_notice(
        self, text: str, kind: str, code: str | None = None
    ) -> None:
        if kind in PERSISTENT_NOTICE_KINDS:
            family = _notice_family(text, kind, code=code)
            if family is not None:
                key, label = family
                count = self._family_counts.get(key, 0) + 1
                self._family_counts[key] = count
                node = _notice_node(text)
                nodes = self._family_nodes.get(key, set())
                if node:
                    nodes.add(node)
                self._family_nodes[key] = nodes
                summary = f"{label} — {count} occurrence(s)"
                if nodes:
                    summary += f" ({', '.join(sorted(nodes))})"
                # A lone warning keeps its full, informative text; only a
                # repeated family collapses into the count summary.
                display = summary if count > 1 else text
                row = self._family_rows.get(key)
                if row is not None and row in self._rows:
                    row.set_text(display)
                    self._refit()
                    return
                row = _NoticeRow(display, kind, autohide=False)
                row.setProperty("noticeFamily", key)
                row.dismissed.connect(lambda r=row: self._remove_family(r))
                self._rows.append(row)
                self._family_rows[key] = row
                self._row_box.insertWidget(0, row)
            else:
                for row in self._rows:
                    if row.text() == text:
                        return
                row = _NoticeRow(text, kind, autohide=False)
                row.dismissed.connect(lambda: self._remove_row(row))
                self._rows.append(row)
                self._row_box.insertWidget(0, row)
        else:
            # Transient kinds coalesce into a single live chip: each progress
            # update ("CHM 12/35", "CHM 13/35", ...) replaces the text instead
            # of stacking a row per tile. Active runs or progress-shaped updates
            # pin the row (no auto-hide) and animate a slim activity bar.
            is_live = self._run_active or bool(_PROGRESS_RE.search(text))
            if self._transient_row is not None:
                self._transient_row.set_text(text)
                if is_live:
                    self._transient_row.pin()
                else:
                    self._transient_row.restart_autohide()
                self._transient_row.set_live_progress(self._run_active)
                self._refit()
                return
            row = _NoticeRow(text, kind, autohide=not is_live)
            if self._run_active:
                row.set_live_progress(True)
            row.dismissed.connect(lambda: self._remove_row(row))
            self._rows.append(row)
            self._row_box.insertWidget(0, row)
            self._transient_row = row
        if len(self._rows) > NOTICE_MAX_ROWS:
            oldest = self._rows.pop()
            oldest.set_live_progress(False)
            if oldest is self._transient_row:
                self._transient_row = None
            self._purge_family(oldest)
            self._row_box.removeWidget(oldest)
            oldest.deleteLater()
        self._refit()

    def set_run_active(self, active: bool) -> None:
        """Enable or disable live progress bar/elapsed indicator on transient rows."""
        self._run_active = bool(active)
        if self._transient_row is not None:
            if self._run_active:
                self._transient_row.pin()
                self._transient_row.set_live_progress(True)
            else:
                self._transient_row.set_live_progress(False)
            self._refit()

    def _purge_family(self, row: _NoticeRow) -> None:
        """Drop a row's family bookkeeping (never touches the row list)."""
        family_key = row.property("noticeFamily")
        if family_key and family_key in self._family_counts:
            del self._family_counts[family_key]
            del self._family_nodes[family_key]
            self._family_rows.pop(family_key, None)

    def _remove_family(self, row: _NoticeRow) -> None:
        """Dismiss a family row: purge it, then remove it once."""
        self._purge_family(row)
        self._remove_row(row)

    def clear_all(self) -> None:
        while self._rows:
            row = self._rows.pop()
            row.set_live_progress(False)
            self._purge_family(row)
            self._row_box.removeWidget(row)
            row.deleteLater()
        self._transient_row = None
        self._show_all = False
        self._refit()

    def discard(self, text: str) -> None:
        """Remove persistent rows matching text (run-scoped notices)."""
        for row in [r for r in self._rows if r.text() == text]:
            self._remove_row(row)

    def remove_transient(self) -> None:
        """Drop the live progress chip, keeping persistent warnings/errors."""
        if self._transient_row is not None:
            self._remove_row(self._transient_row)

    def toggle_expanded(self) -> None:
        self._collapsed = not self._collapsed
        self._update_toggle()
        self._refit()

    def _toggle_show_all(self) -> None:
        self._show_all = not self._show_all
        self._refit()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _remove_row(self, row: _NoticeRow) -> None:
        if row not in self._rows:
            return
        row.set_live_progress(False)
        self._rows.remove(row)
        if row is self._transient_row:
            self._transient_row = None
        self._row_box.removeWidget(row)
        self._purge_family(row)
        row.deleteLater()
        self._refit()

    def _update_toggle(self) -> None:
        self._refresh_toggle_icon()
        self._toggle.setToolTip(
            t("Expand notices") if self._collapsed else t("Collapse notices")
        )

    def _refit(self) -> None:
        self._summary.setText(str(len(self._rows)))
        expanded = bool(self._rows) and not self._collapsed
        hidden_count = 0
        if expanded and not self._show_all and len(self._rows) > _NOTICE_COLLAPSED_CAP:
            visible_rows = set(self._rows[-_NOTICE_COLLAPSED_CAP:])
            hidden_count = len(self._rows) - _NOTICE_COLLAPSED_CAP
        else:
            visible_rows = set(self._rows) if expanded else set()
        for row in self._rows:
            row.setVisible(row in visible_rows)
        if expanded and (hidden_count > 0 or (self._show_all and len(self._rows) > _NOTICE_COLLAPSED_CAP)):
            self._more_btn.setText(
                t("Show fewer")
                if self._show_all
                else t("+{n} more…").format(n=hidden_count)
            )
            self._more_btn.setVisible(True)
        else:
            self._more_btn.setVisible(False)
        if self._rows:
            if not self._collapsed:
                # Expanded: fixed width so every row fills the tray evenly and
                # wraps to the exact same width before measuring heights.
                self.setMinimumWidth(NOTICE_MAX_WIDTH)
                self.setMaximumWidth(NOTICE_MAX_WIDTH)
                inner_w = NOTICE_MAX_WIDTH - 20
                for row in self._rows:
                    if row.isVisible():
                        row.setMinimumHeight(0)
                        rlay = row.layout()
                        if rlay is not None:
                            row_h = (
                                rlay.totalHeightForWidth(inner_w)
                                if rlay.hasHeightForWidth()
                                else row.sizeHint().height()
                            )
                            row.setMinimumHeight(max(row.minimumSizeHint().height(), row_h))
                            rlay.activate()
            else:
                # Collapsed: shrink to the header only.
                self.setMinimumWidth(0)
                self.setMaximumWidth(NOTICE_MAX_WIDTH)
            self.setVisible(True)
            lay = self.layout()
            if lay is not None:
                lay.activate()
            target_h = (
                lay.totalHeightForWidth(NOTICE_MAX_WIDTH)
                if (not self._collapsed and lay is not None and lay.hasHeightForWidth())
                else self.sizeHint().height()
            )
            self.resize(
                self.sizeHint().width() if self._collapsed else NOTICE_MAX_WIDTH,
                max(self.minimumSizeHint().height(), target_h),
            )
            self._canvas._position_notice_tray()
        else:
            self.setMinimumWidth(0)
            self.setMaximumWidth(NOTICE_MAX_WIDTH)
            self.setVisible(False)
