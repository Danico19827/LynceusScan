# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Hierarchical node data contracts for the Qt-free domain layer.

Defines port types, inheritance/trait compatibility, polymorphic union sockets
(``accepts``), and generic type propagation (``type_var``). The UI and DAG
share this single source of truth so valid connections stay consistent as new
ETL domains and raster/tabular formats are added.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum


class PortType(Enum):
    """Data-model types flowing between nodes and defining connection contracts."""

    DATA = "data"                  # Domain-agnostic supertype (Data).
    POINT_CLOUD = "point_cloud"    # 3D point cloud (LAS/LAZ).
    RASTER = "raster"              # Single- or multi-band georeferenced grid.
    IMAGERY = "imagery"            # Optical/satellite multiband raster + .bands.json.
    VECTOR = "vector"              # Vector geometry + attribute layer.
    TABLE = "table"                # Tabular dataset (CSV / GeoPackage table).


ANY_PORT_ID = "__any__"


@dataclass(frozen=True, slots=True)
class PortSpec:
    """Specification for one port type in the inheritance/trait graph.

    ``parent`` declares nominal is-a inheritance (e.g. ``imagery -> raster -> data``).
    ``traits`` declare orthogonal capabilities / safe coercions (e.g. ``vector``
    carries ``table`` so tabular operations accept GeoPackages seamlessly).
    ``compatible`` preserves any explicit direct edges beyond ``parent``/``traits``.
    """

    port_id: str
    display_name: str
    color: str
    parent: str | None = None
    traits: tuple[str, ...] = ()
    compatible: tuple[str, ...] = ()
    viewer_kind: str | None = None


@dataclass(frozen=True, slots=True)
class PortDef:
    """Declaration of a node input or output port.

    - ``required`` and ``group`` are enforced by the canvas/controller contract.
    - ``accepts`` optionally restricts or widens accepted types beyond ``port_type``
      while keeping ``port_type`` as the visual primary identity (e.g. an ``Imagery``
      cyan socket that also accepts generic ``Raster``).
    - ``type_var`` binds inputs and outputs sharing the same variable name (e.g.
      ``"T"``) so generic pass-through nodes automatically specialize to the wired
      upstream subtype without requiring per-type Strategy variants.
    - ``dynamic`` allows an optional trailing input slot to clone automatically as
      more connections are wired.
    """

    port_type: PortType | str
    name: str | None = None
    required: bool = True
    group: str | None = None
    accepts: tuple[PortType | str, ...] | None = None
    type_var: str | None = None
    dynamic: bool = False


_PORT_SPECS: dict[str, PortSpec] = {}
_REACHABLE_CACHE: dict[str, frozenset[str]] = {}
_ANCESTOR_CACHE: dict[str, tuple[str, ...]] = {}


def register_spec(spec: PortSpec) -> None:
    """Register or replace a port specification and clear derived caches."""
    _PORT_SPECS[spec.port_id] = spec
    _REACHABLE_CACHE.clear()
    _ANCESTOR_CACHE.clear()


def get_spec(port_id: str) -> PortSpec | None:
    return _PORT_SPECS.get(port_id)


def all_specs() -> tuple[PortSpec, ...]:
    return tuple(_PORT_SPECS.values())


def _normalize_id(port) -> str:
    """Normalize a PortType or string to its canonical string ID."""
    if isinstance(port, PortType):
        return port.value
    return str(port)


def port_metadata(item) -> PortDef:
    """Normalize an INPUTS/OUTPUTS declaration to PortDef.

    Accepted forms are PortType, string, ``(type, label)``, and PortDef.
    """
    if isinstance(item, PortDef):
        return item
    if isinstance(item, tuple) and len(item) == 2:
        return PortDef(port_type=item[0], name=item[1])
    return PortDef(port_type=item)


def _seed_core_etl_ports() -> None:
    """Seed domain-agnostic ETL port specifications (data root, tables, wildcard)."""
    specs = (
        PortSpec("data", "Data", "#8a93a6"),
        PortSpec("table", "Table", "#b98c6b", parent="data"),
        PortSpec("ml_model", "ML Model", "#d946ef", parent="data", viewer_kind="json_tree"),
        PortSpec(ANY_PORT_ID, "Add port", "#8a93a6"),
    )
    for spec in specs:
        register_spec(spec)


def _seed_geospatial_ports() -> None:
    """Seed geospatial port specifications (point cloud, raster, imagery, vector)."""
    specs = (
        PortSpec("point_cloud", "Point Cloud", "#e8a33d", parent="data"),
        PortSpec(
            "raster",
            "Raster",
            "#4caf6d",
            parent="data",
            viewer_kind="raster",
        ),
        PortSpec(
            "imagery",
            "Imagery",
            "#3cb4c8",
            parent="raster",
            viewer_kind="raster",
        ),
        PortSpec(
            "vector",
            "Vector",
            "#4a90d9",
            parent="data",
            traits=("table",),
        ),
    )
    for spec in specs:
        register_spec(spec)


def _seed_builtin_specs() -> None:
    """Seed built-in port specifications grouped by domain."""
    _seed_core_etl_ports()
    _seed_geospatial_ports()


_seed_builtin_specs()


def _reachable_targets(port_id: str) -> frozenset[str]:
    """Transitive closure of supertypes/traits/compatible targets for ``port_id``."""
    cached = _REACHABLE_CACHE.get(port_id)
    if cached is not None:
        return cached
    visited: set[str] = set()
    queue: deque[str] = deque([port_id])
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        spec = get_spec(cur)
        if spec is None:
            continue
        if spec.parent and spec.parent not in visited:
            queue.append(spec.parent)
        for tr in spec.traits:
            if tr not in visited:
                queue.append(tr)
        for comp in spec.compatible:
            if comp not in visited:
                queue.append(comp)
    res = frozenset(visited)
    _REACHABLE_CACHE[port_id] = res
    return res


def ancestor_chain(port_id: str) -> tuple[str, ...]:
    """Ordered specificity chain from ``port_id`` up through parents then traits."""
    port_id = _normalize_id(port_id)
    cached = _ANCESTOR_CACHE.get(port_id)
    if cached is not None:
        return cached

    ordered: list[str] = []
    seen: set[str] = set()

    cur: str | None = port_id
    while cur and cur not in seen:
        seen.add(cur)
        ordered.append(cur)
        spec = get_spec(cur)
        cur = spec.parent if spec is not None else None

    queue: deque[str] = deque(ordered)
    while queue:
        cid = queue.popleft()
        spec = get_spec(cid)
        if spec is None:
            continue
        for nxt in (*spec.traits, *spec.compatible):
            if nxt in seen or nxt == ANY_PORT_ID:
                continue
            seen.add(nxt)
            ordered.append(nxt)
            queue.append(nxt)
            nspec = get_spec(nxt)
            p = nspec.parent if nspec is not None else None
            while p and p not in seen:
                seen.add(p)
                ordered.append(p)
                queue.append(p)
                ps = get_spec(p)
                p = ps.parent if ps is not None else None

    res = tuple(ordered)
    _ANCESTOR_CACHE[port_id] = res
    return res


def can_connect(output_port: PortType | str, input_port: PortType | str) -> bool:
    """Return whether an output port type can feed an input port type."""
    out_id = _normalize_id(output_port)
    in_id = _normalize_id(input_port)
    if out_id == ANY_PORT_ID or in_id == ANY_PORT_ID:
        return True
    if get_spec(out_id) is None and out_id != in_id:
        return False
    return in_id in _reachable_targets(out_id)


def can_connect_port(output_port: PortType | str, input_port_def) -> bool:
    """Return whether ``output_port`` satisfies a full ``PortDef`` (incl. ``accepts``)."""
    out_id = _normalize_id(output_port)
    meta = port_metadata(input_port_def)
    in_id = _normalize_id(meta.port_type)
    if out_id == ANY_PORT_ID or in_id == ANY_PORT_ID:
        return True
    if meta.accepts:
        return any(can_connect(out_id, acc) for acc in meta.accepts)
    return can_connect(out_id, in_id)


def is_subtype(child_port: PortType | str, ancestor_port: PortType | str) -> bool:
    """Return whether ``child_port`` is ``ancestor_port`` or one of its subtypes."""
    c_id = _normalize_id(child_port)
    a_id = _normalize_id(ancestor_port)
    if c_id == ANY_PORT_ID or a_id == ANY_PORT_ID:
        return False
    return can_connect(c_id, a_id)


def lowest_common_supertype(type_ids: tuple[str, ...] | list[str]) -> str:
    """Deepest shared supertype across ``type_ids`` (exact id when unanimous)."""
    clean = [_normalize_id(t) for t in type_ids if _normalize_id(t) and _normalize_id(t) != ANY_PORT_ID]
    if not clean:
        return PortType.DATA.value
    unique = tuple(dict.fromkeys(clean))
    if len(unique) == 1:
        return unique[0]

    chains = [ancestor_chain(tid) for tid in unique]
    common = set(chains[0])
    for ch in chains[1:]:
        common &= set(ch)
    if not common:
        return PortType.DATA.value

    # Maximal specificity: drop any candidate C that is a proper supertype of
    # another candidate D (so `table` wins over `data`, `raster` over `data`).
    maximal = [
        cand
        for cand in common
        if not any(
            other != cand and can_connect(other, cand)
            for other in common
        )
    ] or list(common)

    def _score(cand: str) -> tuple[int, int]:
        pos_sum = sum(ch.index(cand) for ch in chains)
        return (len(chains[0]) if cand == chains[0][0] else 0, -pos_sum)

    return max(maximal, key=lambda c: (_score(c)[1], 1 if c != PortType.DATA.value else 0))


def accepted_input_specs(input_port) -> tuple[PortSpec, ...]:
    """All concrete registered specs compatible with ``input_port`` (or ``PortDef``)."""
    meta = port_metadata(input_port)
    in_id = _normalize_id(meta.port_type)
    if in_id == ANY_PORT_ID:
        return ()

    out: list[PortSpec] = []
    seen: set[str] = set()
    preferred = (
        tuple(_normalize_id(a) for a in meta.accepts)
        if meta.accepts
        else (in_id,)
    )
    for pid in preferred:
        if pid in (ANY_PORT_ID, PortType.DATA.value) or pid in seen:
            continue
        spec = get_spec(pid)
        if spec is not None and can_connect_port(pid, meta):
            seen.add(pid)
            out.append(spec)

    for spec in _PORT_SPECS.values():
        if spec.port_id in (ANY_PORT_ID, PortType.DATA.value) or spec.port_id in seen:
            continue
        if can_connect_port(spec.port_id, meta):
            seen.add(spec.port_id)
            out.append(spec)
    return tuple(out)


def accepted_input_types(input_port) -> tuple[str, ...]:
    """Display names of distinct subtypes compatible with ``input_port``."""
    meta = port_metadata(input_port)
    in_id = _normalize_id(meta.port_type)
    out: list[str] = []
    for spec in accepted_input_specs(meta):
        if spec.port_id != in_id:
            out.append(spec.display_name)
    return tuple(out)


def is_polymorphic_input(input_port) -> bool:
    """True only for genuinely generic/multi-type union inputs (diamond socket)."""
    meta = port_metadata(input_port)
    base_id = _normalize_id(meta.port_type)
    if base_id in (ANY_PORT_ID, PortType.DATA.value):
        return True
    if meta.type_var is not None:
        return True
    if meta.accepts and len({_normalize_id(a) for a in meta.accepts}) > 1:
        return True
    return False


def resolve_generic_ports(
    inputs: tuple,
    outputs: tuple,
    connected_input_types: dict[int, str],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    """Infer concrete port types for ``type_var`` ports from wired upstream outputs."""
    by_var: dict[str, list[str]] = {}
    upper_by_var: dict[str, str] = {}
    in_metas = [port_metadata(p) for p in inputs]
    out_metas = [port_metadata(p) for p in outputs]

    for idx, meta in enumerate(in_metas):
        if meta.type_var:
            upper_by_var.setdefault(meta.type_var, _normalize_id(meta.port_type))
            conn_t = connected_input_types.get(idx)
            if conn_t:
                by_var.setdefault(meta.type_var, []).append(_normalize_id(conn_t))

    bindings: dict[str, str] = {}
    for var, types in by_var.items():
        if not types:
            continue
        bound = lowest_common_supertype(types)
        upper = upper_by_var.get(var, PortType.DATA.value)
        if not can_connect(bound, upper) and can_connect(upper, bound):
            bound = upper
        elif bound == PortType.DATA.value and upper != PortType.DATA.value:
            bound = upper
        bindings[var] = bound

    resolved_in = tuple(
        bindings[m.type_var] if (m.type_var and m.type_var in bindings) else _normalize_id(m.port_type)
        for m in in_metas
    )
    resolved_out = tuple(
        bindings[m.type_var] if (m.type_var and m.type_var in bindings) else _normalize_id(m.port_type)
        for m in out_metas
    )
    return resolved_in, resolved_out, bindings


def get_display_name(port: PortType | str) -> str:
    """Return the display name for a port type."""
    port_id = _normalize_id(port)
    spec = get_spec(port_id)
    if spec is not None:
        return spec.display_name
    return port_id.replace("_", " ").title()


def get_port_color(port: PortType | str) -> str:
    """Return the hex color associated with a port type."""
    port_id = _normalize_id(port)
    spec = get_spec(port_id)
    if spec is not None:
        return spec.color
    return "#888888"
