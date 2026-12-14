# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Connectable node-port model used by the UI.

Data contracts (PortType, inheritance/traits, accepts unions, and type_var)
live in the domain layer; this module bridges the port model and canvas items.
"""

from __future__ import annotations

from lynceus.nodes.ports import (
    ANY_PORT_ID,
    PortDef,
    PortType,
    _normalize_id,
    accepted_input_specs,
    all_specs,
    can_connect_port,
    get_port_color,
    is_polymorphic_input,
)


class Port:
    """Pure node-port model without widget dependencies.

    ``declared_type_id`` holds the static declared contract (used for accept checks
    and generic unbinding), while ``port_type_id`` holds the live active/specialized
    type (updated automatically for ``type_var`` ports when upstream edges bind).
    """

    def __init__(
        self,
        node,
        kind: str,
        name: str,
        port_type: PortType | str,
        max_connections: int | None = 1,
        name_en: str | None = None,
        required: bool = True,
        group: str | None = None,
        accepts: tuple[PortType | str, ...] | None = None,
        type_var: str | None = None,
        dynamic: bool = False,
        auto_typed: bool = False,
        dynamic_slot: int | None = None,
    ):
        self.node = node              # owner NodeItem
        self.kind = kind              # "input" | "output"
        self.name = name              # readable name (e.g. "Point Cloud")
        self.name_en = name_en        # English source if translatable; None = custom
        self.port_type = port_type
        self.declared_type_id: str = _normalize_id(port_type)
        self.port_type_id: str = self.declared_type_id
        self.accepts: tuple[str, ...] | None = (
            tuple(_normalize_id(a) for a in accepts) if accepts else None
        )
        self.type_var: str | None = type_var
        self.dynamic: bool = bool(dynamic)
        self.specialized: bool = False
        self.auto_typed: bool = bool(auto_typed)
        self.dynamic_slot: int | None = dynamic_slot
        self.max_connections = max_connections  # None means unlimited.
        self.required = required      # Required inputs block execution when loose.
        self.group = group            # Mutual-exclusion group, or None.
        self.connections: list = []   # Connection objects managed by the canvas.

    def input_def(self) -> PortDef:
        """Domain contract of this socket for compatibility and tooltip checks."""
        return PortDef(
            port_type=self.declared_type_id,
            required=self.required,
            group=self.group,
            accepts=self.accepts,
            type_var=self.type_var,
            dynamic=self.dynamic,
        )

    def is_polymorphic(self) -> bool:
        """True when socket renders as a diamond (polymorphic / unbound generic)."""
        if self.type_var is not None:
            if not self.specialized:
                return True
            return self.port_type_id == PortType.DATA.value
        if self.kind == "output":
            return False
        if self.declared_type_id == ANY_PORT_ID:
            return True
        return is_polymorphic_input(self.input_def())

    def cycle_colors(self) -> tuple[str, ...]:
        """Concrete format colors to cycle while this multi-format port has no wire."""
        if self.connections:
            return ()
        if self.kind == "output":
            if not self.is_polymorphic():
                return ()
            specs = [
                s
                for s in all_specs()
                if s.port_id not in (ANY_PORT_ID, PortType.DATA.value)
            ]
        else:
            specs = list(accepted_input_specs(self.input_def()))
            if not specs and self.is_polymorphic():
                specs = [
                    s
                    for s in all_specs()
                    if s.port_id not in (ANY_PORT_ID, PortType.DATA.value)
                ]
        colors: list[str] = []
        for spec in specs:
            if spec.color and spec.color not in colors:
                colors.append(spec.color)
        return tuple(colors) if len(colors) >= 2 else ()

    def active_display_color(self, cycle_step: int = 0) -> str:
        """Display hex color: fixed to connected format when wired, else cycling."""
        if self.connections:
            conn = self.connections[-1]
            peer = conn.source if self.kind == "input" else conn.target
            if self.kind == "input":
                return get_port_color(peer.port_type_id)
        cols = self.cycle_colors()
        if cols:
            return cols[int(cycle_step) % len(cols)]
        return get_port_color(self.port_type_id)

    def is_full(self) -> bool:
        if self.max_connections is None or self.max_connections <= 0:
            return False
        return len(self.connections) >= self.max_connections

    def can_connect_to(self, other: Port) -> bool:
        """Return whether this port can connect to another port."""
        if self.kind == other.kind or self.node is other.node:
            return False
        out_p, in_p = (self, other) if self.kind == "output" else (other, self)
        if out_p.port_type_id == ANY_PORT_ID or in_p.port_type_id == ANY_PORT_ID:
            return True
        if out_p.accepts is not None:
            return any(can_connect_port(a, in_p.input_def()) for a in out_p.accepts)
        return can_connect_port(out_p.port_type_id, in_p.input_def())

    def group_conflict(self) -> Port | None:
        """Return a connected input that conflicts with this exclusive group."""
        if self.kind != "input" or self.group is None:
            return None
        for other in self.node.inputs():
            if other is not self and other.group == self.group and other.connections:
                return other
        return None

    def __repr__(self) -> str:
        return f"Port({self.kind}, {self.name}, {self.port_type_id})"
