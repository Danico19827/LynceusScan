# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Lightweight PROJ-free GeoPackage introspection via stdlib ``sqlite3``.

The GUI process must never import ``geopandas``, ``pyproj``, or ``pyogrio``
because their bundled PROJ binary conflicts with ``rasterio``'s PROJ build.
Every metadata, CRS, geometry-type, and table-schema lookup on ``.gpkg``
files goes through this module using deterministic read-only connections.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import re
import sqlite3

_SAFE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_GEOM_COLS = frozenset({"geom", "geometry", "geometrie"})
_GPKG_META_PREFIXES = ("gpkg_", "rtree_", "sqlite_")


@contextmanager
def open_gpkg_ro(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a GeoPackage read-only and guarantee deterministic connection close."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        yield con
    finally:
        con.close()


def gpkg_user_tables(path: str | Path) -> list[str]:
    """Return validated user attribute/feature table names in a GeoPackage."""
    with open_gpkg_ro(path) as con:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'gpkg_%' AND name NOT LIKE 'sqlite_%' "
            "AND name NOT LIKE 'rtree_%' ORDER BY name"
        ).fetchall()
    return [row[0] for row in rows if row[0] and _SAFE_IDENT_RE.fullmatch(row[0])]


def gpkg_first_user_table(path: str | Path) -> str | None:
    """Return the first validated user table in a GeoPackage, or ``None``."""
    tables = gpkg_user_tables(path)
    return tables[0] if tables else None


def gpkg_first_feature_table(con: sqlite3.Connection) -> str | None:
    """Return the first feature table name in an open GeoPackage connection."""
    try:
        row = con.execute(
            "SELECT table_name FROM gpkg_contents "
            "WHERE data_type = 'features' ORDER BY table_name LIMIT 1"
        ).fetchone()
        if row and row[0]:
            return str(row[0])
    except sqlite3.Error:
        pass
    try:
        for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ):
            if not str(name).lower().startswith(_GPKG_META_PREFIXES):
                return str(name)
    except sqlite3.Error:
        pass
    return None


def gpkg_dropped_columns(path: str | Path, table: str) -> set[str]:
    """Return non-attribute (geometry) column names of a GeoPackage table."""
    dropped = set(_DEFAULT_GEOM_COLS)
    with open_gpkg_ro(path) as con:
        try:
            rows = con.execute(
                "SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?",
                (table,),
            ).fetchall()
            for row in rows:
                if row[0]:
                    dropped.add(row[0])
        except sqlite3.Error:
            pass
    return dropped


def gpkg_geometry_column(
    con: sqlite3.Connection, table: str
) -> tuple[str | None, int | None]:
    """Return ``(geometry_column_name, srs_id)`` for ``table``."""
    try:
        row = con.execute(
            "SELECT column_name, srs_id FROM gpkg_geometry_columns "
            "WHERE table_name = ?",
            (table,),
        ).fetchone()
        if row:
            srs = row[1]
            return str(row[0]), int(srs) if srs is not None else None
    except sqlite3.Error:
        pass
    return None, None


def gpkg_crs_from_srs_id(
    con: sqlite3.Connection, srs_id: int | None, *, include_wkt: bool = False
) -> str:
    """Resolve ``ORG:CODE`` (or optionally WKT definition) for ``srs_id``."""
    if srs_id is None:
        return ""
    try:
        row = con.execute(
            "SELECT organization, organization_coordsys_id, definition "
            "FROM gpkg_spatial_ref_sys WHERE srs_id = ?",
            (srs_id,),
        ).fetchone()
    except sqlite3.Error:
        return ""
    if not row:
        return ""
    org, code, definition = row[0], row[1], row[2]
    org_clean = str(org or "").strip()
    if org_clean and org_clean.upper() not in ("NONE", "UNDEFINED"):
        if code is None:
            return org_clean
        try:
            return f"{org_clean}:{int(code)}"
        except (TypeError, ValueError):
            pass
    if include_wkt and definition:
        wkt = str(definition).strip()
        if wkt and wkt.lower() != "undefined":
            return wkt
    return ""


def gpkg_crs_label(path: str | Path) -> str | None:
    """Read CRS identifier (e.g. ``'EPSG:2154'`` or WKT) from a GeoPackage."""
    try:
        with open_gpkg_ro(path) as con:
            srs_id: int | None = None
            table = gpkg_first_feature_table(con)
            if table is not None:
                _col, srs_id = gpkg_geometry_column(con, table)
            if srs_id is None:
                row = con.execute(
                    "SELECT srs_id FROM gpkg_contents "
                    "WHERE srs_id IS NOT NULL ORDER BY table_name LIMIT 1"
                ).fetchone()
                if row and row[0] is not None:
                    srs_id = int(row[0])
            label = gpkg_crs_from_srs_id(con, srs_id, include_wkt=True)
            return label or None
    except (sqlite3.Error, OSError, ValueError):
        return None


def gpkg_geometry_type(path: str | Path) -> str | None:
    """Read declared geometry type name (e.g. ``'POLYGON'``) from a GeoPackage."""
    try:
        with open_gpkg_ro(path) as con:
            row = con.execute(
                "SELECT geometry_type_name FROM gpkg_geometry_columns LIMIT 1"
            ).fetchone()
        if row and row[0]:
            return str(row[0])
    except (sqlite3.Error, OSError):
        pass
    return None
