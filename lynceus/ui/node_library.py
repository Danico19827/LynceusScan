# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Populate the node library dynamically using a QTreeWidget.

The catalog comes from PluginManager: built-in and installed extension nodes.
Metadata is read through the AST without executing code; a module is imported
only when the user drops a node onto the canvas.

The tree supports arbitrary-depth nested hierarchies: both ``NODE_CATEGORY``
and ``NODE_SUBCATEGORY`` may contain ``"/"``-separated paths (or tuples),
building ``Category -> Sub1 -> Sub2 -> ... -> Node`` recursively. Nodes without
a subcategory hang directly under their category.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass, field

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem

from lynceus.nodes.ports import get_spec, port_metadata
from lynceus.plugins.locale import t
from lynceus.plugins.registry import manager

logger = logging.getLogger(__name__)

TOP_CATEGORY_ORDER = ("Flow", "Table", "Geospatial")
"""Canonical top-level root order: domain-agnostic ETL roots first,
followed by vertical domains and any installed extensions alphabetically."""

SUBGROUP_ORDER = (
    "Source",
    "Input",
    "Cleaning",
    "Preprocess",
    "Transform",
    "QA & Topology",
    "Geometry",
    "QA",
    "Terrain",
    "Indices",
    "Operations",
    "Analysis",
    "Concatenate",
    "Export",
    "LiDAR",
    "Imagery",
    "Raster",
    "Vector",
    "Forestry",
    "Weather",
)
"""Canonical subcategory/sub-branch order across categories; unknown
branches sort alphabetically afterwards. Keys are English metadata,
not translated labels."""


@dataclass
class _Branch:
    """Recursive trie node for building N-level node library hierarchies."""

    children: dict[str, _Branch] = field(default_factory=dict)
    leaves: list[tuple[str, str]] = field(default_factory=list)


def _split_segments(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, (tuple, list)):
        parts: list[str] = []
        for item in value:
            parts.extend(_split_segments(item))
        return parts
    return [seg.strip() for seg in str(value).split("/") if seg.strip()]


def parse_hierarchy_path(category, subcategory="") -> tuple[str, ...]:
    """Parse ``NODE_CATEGORY`` and ``NODE_SUBCATEGORY`` into a path tuple.

    Supports arbitrary nesting via ``"/"``-separated strings or tuples/lists
    (e.g. ``category="Satellite/Sentinel-2", subcategory="Indices/Veg"``).
    """
    return tuple(_split_segments(category) + _split_segments(subcategory))


def _discover_nodes() -> list[tuple[tuple[str, ...], str, str]]:
    """Return raw (hierarchy_path, name, id) registry entries."""
    found = []
    for info in manager.list_nodes():
        if info.name and info.category:
            path = parse_hierarchy_path(info.category, info.subcategory or "")
            if path:
                found.append((path, info.name, info.node_id))
    return found


def _top_category_sort_key(category: str) -> tuple:
    if category in TOP_CATEGORY_ORDER:
        return (0, TOP_CATEGORY_ORDER.index(category))
    if category:
        return (1, category.lower(), category)
    return (2, "", "")


def _subcategory_sort_key(subcategory: str) -> tuple:
    if subcategory in SUBGROUP_ORDER:
        return (0, SUBGROUP_ORDER.index(subcategory))
    if subcategory:
        return (1, subcategory.lower(), subcategory)
    return (2, "", "")


_PARAGRAPH_BREAK_RE = re.compile(
    r"(?i)<\s*br\s*/?\s*>\s*<\s*br\s*/?\s*>"
)
_BR_RE = re.compile(r"(?i)<\s*br\s*/?\s*>")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def extract_summary_text(description: str, max_chars: int = 220) -> str:
    """Extract a crisp plain-text 1-2 sentence summary from a node guide."""
    if not description:
        return ""
    raw = str(description).strip()
    parts = [p.strip() for p in _PARAGRAPH_BREAK_RE.split(raw) if p.strip()]
    if not parts:
        parts = [p.strip() for p in raw.split("\n\n") if p.strip()]
    if not parts:
        return ""
    first = parts[0]
    first_lower = first.lower()
    if (
        len(parts) > 1
        and (first_lower.startswith("<b>") or first_lower.startswith("<b "))
        and ("--" in first or "\u2014" in first or "\u2013" in first)
    ):
        chosen = parts[1]
    else:
        chosen = first
    text = _BR_RE.sub(" ", chosen)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if max_chars > 0 and len(text) > max_chars:
        cutoff = text.rfind(". ", 0, max_chars)
        if cutoff >= int(max_chars * 0.45):
            return text[: cutoff + 1]
        space = text.rfind(" ", 0, max(1, max_chars - 3))
        if space > 0:
            return f"{text[:space].rstrip()}..."
        return f"{text[: max_chars - 3].rstrip()}..."
    return text


def _format_port_labels(ports_raw, *, is_input: bool) -> list[str]:
    """Format a tuple of port specs into translated human labels."""
    labels: list[str] = []
    for port in ports_raw or ():
        pdef = port_metadata(port)
        pid = (
            pdef.port_type.value
            if hasattr(pdef.port_type, "value")
            else str(pdef.port_type)
        )
        spec = get_spec(pid)
        base = t(spec.display_name) if spec is not None else pid
        pname = (pdef.name or "").strip()
        if pname and (
            spec is None or pname.lower() != spec.display_name.lower()
        ):
            label = f"{base} ({t(pname)})"
        else:
            label = base
        if is_input and not pdef.required:
            label = f"{label} [{t('optional')}]"
        labels.append(label)
    return labels


_ONLINE_ICON_CACHE: QIcon | None = None


def _network_icon() -> QIcon:
    """Crisp sky-blue globe icon for nodes requiring internet/API access."""
    global _ONLINE_ICON_CACHE
    if _ONLINE_ICON_CACHE is not None:
        return _ONLINE_ICON_CACHE
    pm = QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor("#67c8f7"), 1.35)
    p.setPen(pen)
    p.drawEllipse(QRectF(2.0, 2.0, 12.0, 12.0))
    p.drawEllipse(QRectF(5.2, 2.0, 5.6, 12.0))
    p.drawLine(2, 8, 14, 8)
    p.end()
    _ONLINE_ICON_CACHE = QIcon(pm)
    return _ONLINE_ICON_CACHE


def _node_item(
    display: str, node_id: str, english: str, description: str = ""
) -> QTreeWidgetItem:
    item = QTreeWidgetItem([display])
    item.setData(0, Qt.ItemDataRole.UserRole, node_id)
    # English name alongside the translated label: the search matches the
    # translated label, the English name and the id alike.
    item.setData(0, Qt.ItemDataRole.UserRole + 1, english)
    info = manager.node_info(node_id)
    requires_network = bool(
        getattr(info, "requires_network", False) if info is not None else False
    )
    item.setData(0, Qt.ItemDataRole.UserRole + 2, requires_network)
    if requires_network:
        item.setIcon(0, _network_icon())
    if not description:
        description = getattr(info, "description", "") if info is not None else ""
    summary = extract_summary_text(t(description) if description else "")
    in_raw, out_raw = manager.load_ports(node_id)
    in_ports = _format_port_labels(in_raw, is_input=True)
    out_ports = _format_port_labels(out_raw, is_input=False)
    tip_lines = [display]
    if requires_network:
        tip_lines.append(f"[{t('Requires internet connection')}]")
    if summary:
        tip_lines.append(summary)
    if in_ports:
        tip_lines.append(f"{t('Inputs')}: {', '.join(in_ports)}")
    if out_ports:
        tip_lines.append(f"{t('Outputs')}: {', '.join(out_ports)}")
    item.setToolTip(0, "\n".join(tip_lines))
    return item


def node_matches(
    query: str,
    translated: str,
    english: str,
    node_id: str,
    *,
    requires_network: bool = False,
) -> bool:
    """Pure search predicate (Qt-free): substring over names, id, or online tag."""
    needle = (query or "").strip().lower()
    if not needle:
        return True
    if requires_network and needle in ("online", "internet", "web", "api"):
        return True
    return (
        needle in (translated or "").lower()
        or needle in (english or "").lower()
        or needle in (node_id or "").lower()
    )


def _filter_tree_item(item: QTreeWidgetItem, text: str) -> tuple[bool, int]:
    """Recursively filter a tree branch or leaf; return ``(visible, leaf_count)``."""
    node_id = item.data(0, Qt.ItemDataRole.UserRole)
    if node_id is not None and item.childCount() == 0:
        match = node_matches(
            text,
            item.text(0),
            str(item.data(0, Qt.ItemDataRole.UserRole + 1) or ""),
            str(node_id),
            requires_network=bool(item.data(0, Qt.ItemDataRole.UserRole + 2)),
        )
        item.setHidden(not match)
        return match, (1 if match else 0)

    any_visible = False
    visible_leaves = 0
    for idx in range(item.childCount()):
        child_visible, child_count = _filter_tree_item(item.child(idx), text)
        any_visible = any_visible or child_visible
        visible_leaves += child_count
    item.setHidden(not any_visible)
    return any_visible, visible_leaves


def apply_library_filter(tree: QTreeWidget, text: str) -> int:
    """Show only nodes matching the search; return visible leaf count.

    Empty queries restore the full collapsed tree. Non-empty queries expand
    everything so matches are reachable; branches at any nesting depth
    without a visible leaf hide.
    """
    visible = 0
    for ci in range(tree.topLevelItemCount()):
        _branch_visible, count = _filter_tree_item(tree.topLevelItem(ci), text)
        visible += count
    if (text or "").strip():
        tree.expandAll()
    else:
        tree.collapseAll()
    return visible


def _populate_branch(parent_item: QTreeWidgetItem, branch: _Branch) -> None:
    """Recursively attach sorted sub-branches and leaf nodes to ``parent_item``."""
    for seg in sorted(branch.children, key=_subcategory_sort_key):
        sub_item = QTreeWidgetItem([t(seg)])
        _populate_branch(sub_item, branch.children[seg])
        parent_item.addChild(sub_item)
    for name, node_id in sorted(branch.leaves):
        parent_item.addChild(_node_item(t(name), node_id, name))


def populate_library(tree: QTreeWidget) -> None:
    """Build the N-level tree hierarchy from the available nodes.

    Categories and nested subcategories are created dynamically from
    ``"/"``-delimited paths; labels are translated while grouping/order is
    decided on the raw English metadata.
    """
    tree.clear()

    root = _Branch()
    for path, name, node_id in _discover_nodes():
        cur = root
        for seg in path:
            cur = cur.children.setdefault(seg, _Branch())
        cur.leaves.append((name, node_id))

    for category in sorted(root.children, key=_top_category_sort_key):
        category_item = QTreeWidgetItem([t(category)])
        font = category_item.font(0)
        font.setBold(True)
        category_item.setFont(0, font)
        _populate_branch(category_item, root.children[category])
        tree.addTopLevelItem(category_item)
        category_item.setExpanded(False)
