# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Join Tables (bounded-RAM SQLite-indexed join; preserves Vector geometry)."""

from __future__ import annotations

import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.join_tables"
NODE_NAME = "Join Tables"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Join Tables</b> -- Merge Attributes by Matching ID<br><br>"
    "Combines columns from a <b>Left Table</b> (CSV table or Vector layer) and a "
    "<b>Right Table</b> (CSV or GeoPackage attribute table) wherever rows share a "
    "matching ID column such as <code>plot_id</code>, <code>fid</code>, or "
    "<code>tree_id</code>.<br><br>"
    "<b>How it works:</b> When <b>Left Table</b> is a Vector layer, feature "
    "geometries and CRS are preserved and written to a GeoPackage; when it is a "
    "CSV table, a combined CSV table is written.<br><br>"
    "<b>Tips:</b> Leave <b>Right key column</b> empty when both inputs use the "
    "same key column name."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        name="Left Table",
        accepts=(PortType.VECTOR, PortType.TABLE),
        type_var="T",
    ),
    PortDef(PortType.TABLE, name="Right Table"),
)
OUTPUTS = (PortDef(PortType.DATA, type_var="T"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_join_tables",
    "input_ports": ("data", "table"),
    "output_files": {
        "vector": "joined.gpkg",
        "table": "joined_table.csv",
        "*": "joined_table.csv",
    },
    "output_port": "table",
    "output_globs": ("joined_table.csv", "joined.gpkg"),
    "qml": {"joined.gpkg": {"self_styled": True}},
    "memory_factor": 1.0,
    "config_schema": {
        "left_key": {
            "type": "str",
            "default": "",
            "label": "Key column in Left Table",
            "description": "Exact ID column name in the Left Table (for example: plot_id or cell_id).",
            "impact": "Required to match rows between the two inputs.",
            "group": "Join",
        },
        "right_key": {
            "type": "str",
            "default": "",
            "label": "Key column in Right Table (blank = same)",
            "description": "ID column name in the Right Table (leave blank if both inputs use the same column name).",
            "impact": "When different from the left key name, both ID columns are preserved in the output.",
            "group": "Join",
        },
        "join_type": {
            "type": "str",
            "default": "inner",
            "label": "Unmatched row handling",
            "options": [
                ("Inner join (matches only)", "inner"),
                ("Left join (keep all Left Table rows)", "left"),
                ("Full outer join (keep all rows)", "outer"),
            ],
            "option_hints": {
                "inner": "Keeps only rows present in both tables (tightest clean match).",
                "left": "Keeps every row from Left Table and leaves Right columns blank when no match exists (best when enriching parcels or trees).",
                "outer": "Keeps every row from both Left and Right Tables, filling blanks where a partner is missing.",
            },
            "description": "Which unmatched rows stay in the joined output.",
            "impact": "Use Left join to enrich map plots without losing unmatched features, or Inner join to keep complete pairs only.",
            "group": "Join",
        },
        "right_suffix": {
            "type": "str",
            "default": "_right",
            "label": "Suffix for duplicate column names",
            "description": "Text appended to Right Table column names if Left Table already has a column with the same name.",
            "impact": "Prevents duplicate column headers in the joined output.",
            "group": "Join",
            "advanced": True,
        },
        "delimiter": {
            "type": "str",
            "default": ",",
            "label": "CSV column separator",
            "options": [
                ("Comma (,)", ","),
                ("Semicolon (;)", ";"),
                ("Tab", "\t"),
            ],
            "option_hints": {
                ",": "Standard international CSV comma separator.",
                ";": "Semicolon separator common in European and Latin American Excel exports.",
                "\t": "Tab-separated columns (TSV).",
            },
            "description": "Separator character used when reading and writing CSV files.",
            "impact": "Must match CSV input files; GeoPackage layers read automatically.",
            "group": "Output",
        },
    },
}

_VECTOR_SUFFIXES = frozenset({".gpkg", ".geojson", ".json", ".shp", ".fgb"})
_JOIN_TYPES = frozenset({"inner", "left", "outer"})
_SQLITE_BATCH_ROWS = 10_000


def _has_spatial_geometry(path: Path) -> bool:
    if path.suffix.lower() not in _VECTOR_SUFFIXES:
        return False
    try:
        import pyogrio

        raw_layers = pyogrio.list_layers(str(path))
        return any(row[1] not in (None, "", "None") for row in raw_layers)
    except Exception:
        return False


def _left_is_vector(ctx: dict, left_path: Path) -> bool:
    in0_type = str(ctx.get("in0_type") or "").strip().lower()
    if in0_type == PortType.VECTOR.value:
        return True
    if in0_type == PortType.TABLE.value:
        return False
    return _has_spatial_geometry(left_path)


def _normalize_key(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        if val.is_integer():
            return str(int(val))
        return str(val)
    text = str(val).strip()
    return text if text != "" else None


def _coerce_column_values(values: list[str | None]) -> list[Any]:
    """Convert a joined string column to int/float when all non-empty entries parse cleanly."""
    non_empty = [v for v in values if v is not None and v != ""]
    if not non_empty:
        return [None for _ in values]

    all_int = True
    for v in non_empty:
        try:
            int(v)
        except ValueError:
            all_int = False
            break
    if all_int:
        return [None if (v is None or v == "") else int(v) for v in values]

    all_float = True
    for v in non_empty:
        try:
            fv = float(v)
            if not math.isfinite(fv):
                all_float = False
                break
        except ValueError:
            all_float = False
            break
    if all_float:
        return [None if (v is None or v == "") else float(v) for v in values]

    return [None if (v is None or v == "") else v for v in values]


def _resolve_join_names(
    left_cols: list[str],
    right_headers: list[str],
    left_key: str,
    right_key: str,
    right_suffix: str,
) -> tuple[list[str], list[str]]:
    """Return ``(rhs_payload_src_names, rhs_payload_out_names)`` without collisions."""
    drop_rkey = right_key == left_key
    rhs_payload = [c for c in right_headers if not (drop_rkey and c == right_key)]
    used = set(left_cols)
    suffix = str(right_suffix or "_right")
    out_names: list[str] = []
    for col in rhs_payload:
        name = col
        if name in used:
            cand = f"{col}{suffix}"
            idx = 2
            while cand in used:
                cand = f"{col}{suffix}_{idx}"
                idx += 1
            name = cand
        used.add(name)
        out_names.append(name)
    return rhs_payload, out_names


def _join_vector_left(
    ctx: dict,
    left_path: Path,
    right_path: Path,
    *,
    left_key: str,
    right_key: str,
    join_type: str,
    right_suffix: str,
    delimiter: str,
) -> dict[str, Any]:
    """Perform a SQLite-indexed join preserving Left vector geometries and CRS in GPKG."""
    import geopandas as gpd
    import pyogrio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import iter_table_rows, table_headers_fast

    jtype = str(join_type or "inner").strip().lower()
    if jtype not in _JOIN_TYPES:
        raise RuntimeError(
            f"Join Tables: unsupported join_type {join_type!r} "
            "(expected inner, left, or outer)"
        )

    raw_layers = pyogrio.list_layers(str(left_path))
    geom_layers = [str(r[0]) for r in raw_layers if r[1] not in (None, "", "None")]
    layer_name = geom_layers[0] if geom_layers else "joined"

    lkey = str(left_key or "").strip()
    gdf = pyogrio.read_dataframe(str(left_path), layer=layer_name)
    if lkey == "fid" and "fid" not in gdf.columns:
        gdf = pyogrio.read_dataframe(str(left_path), layer=layer_name, fid_as_index=True)
        gdf = gdf.reset_index()

    geom_col = gdf.geometry.name
    left_attr_cols = [c for c in gdf.columns if c != geom_col]
    if not lkey or lkey not in left_attr_cols:
        raise RuntimeError(
            f"Join Tables: left key {lkey!r} not found in {left_path.name}. "
            f"Available columns: {', '.join(left_attr_cols) or '(none)'}"
        )

    right_headers = table_headers_fast(right_path, delimiter=delimiter)
    rkey = str(right_key or "").strip() or lkey
    if rkey not in right_headers:
        raise RuntimeError(
            f"Join Tables: right key {rkey!r} not found in {right_path.name}. "
            f"Available columns: {', '.join(right_headers) or '(none)'}"
        )

    rhs_src_cols, rhs_out_cols = _resolve_join_names(
        left_attr_cols, right_headers, lkey, rkey, right_suffix
    )
    drop_rkey = rkey == lkey

    out_path = Path(scoped_file(ctx, "joined.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    left_records = gdf[left_attr_cols].to_dict(orient="records")
    left_geoms = list(gdf.geometry)

    out_left_rows: list[dict[str, Any]] = []
    out_rhs_cols: dict[str, list[str | None]] = {name: [] for name in rhs_out_cols}
    out_geoms: list[Any] = []
    right_rows = 0

    with tempfile.TemporaryDirectory(
        dir=str(out_path.parent), prefix="lynceus_vjoin_"
    ) as tmp_dir:
        db_path = Path(tmp_dir) / "vjoin.sqlite"
        con = sqlite3.connect(str(db_path))
        try:
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA journal_mode=MEMORY")
            con.execute("PRAGMA temp_store=FILE")

            col_defs = ", ".join(f"c{i} TEXT" for i in range(len(rhs_src_cols)))
            cols_sql = f", {col_defs}" if col_defs else ""
            con.execute(
                f"CREATE TABLE rhs(__rid INTEGER PRIMARY KEY AUTOINCREMENT, __k TEXT{cols_sql})"
            )
            placeholders = ", ".join(["?"] * (1 + len(rhs_src_cols)))
            insert_sql = (
                f"INSERT INTO rhs(__k{''.join(f', c{i}' for i in range(len(rhs_src_cols)))}) "
                f"VALUES ({placeholders})"
            )

            batch: list[tuple[Any, ...]] = []
            for rrow in iter_table_rows(right_path, delimiter=delimiter):
                right_rows += 1
                kval = _normalize_key(rrow.get(rkey, ""))
                vals = [rrow.get(c, "") for c in rhs_src_cols]
                batch.append((kval, *vals))
                if len(batch) >= _SQLITE_BATCH_ROWS:
                    con.executemany(insert_sql, batch)
                    batch.clear()
            if batch:
                con.executemany(insert_sql, batch)
                batch.clear()

            con.execute("CREATE INDEX idx_rhs_k ON rhs(__k)")
            if jtype == "outer":
                con.execute("CREATE TABLE matched(__rid INTEGER PRIMARY KEY)")
            con.commit()

            select_cols = "".join(f", c{i}" for i in range(len(rhs_src_cols)))
            select_sql = f"SELECT __rid{select_cols} FROM rhs WHERE __k = ?"
            matched_ids: list[tuple[int]] = []

            for lrec, geom in zip(left_records, left_geoms, strict=True):
                lk = _normalize_key(lrec.get(lkey))
                matches = (
                    con.execute(select_sql, (lk,)).fetchall() if lk is not None else []
                )
                if matches:
                    for match in matches:
                        if jtype == "outer":
                            matched_ids.append((int(match[0]),))
                        out_left_rows.append(dict(lrec))
                        out_geoms.append(geom)
                        for name, val in zip(rhs_out_cols, match[1:], strict=True):
                            out_rhs_cols[name].append(val)
                elif jtype in ("left", "outer"):
                    out_left_rows.append(dict(lrec))
                    out_geoms.append(geom)
                    for name in rhs_out_cols:
                        out_rhs_cols[name].append(None)

            if jtype == "outer":
                if matched_ids:
                    con.executemany(
                        "INSERT OR IGNORE INTO matched(__rid) VALUES (?)", matched_ids
                    )
                    con.commit()
                unmatched_sql = (
                    f"SELECT __k{select_cols} FROM rhs "
                    "WHERE __rid NOT IN (SELECT __rid FROM matched) ORDER BY __rid"
                )
                for mrow in con.execute(unmatched_sql):
                    blank_l = {c: None for c in left_attr_cols}
                    if drop_rkey:
                        blank_l[lkey] = mrow[0]
                    out_left_rows.append(blank_l)
                    out_geoms.append(None)
                    for name, val in zip(rhs_out_cols, mrow[1:], strict=True):
                        out_rhs_cols[name].append(val)
        finally:
            con.close()

    data: dict[str, Any] = {}
    for col in left_attr_cols:
        data[col] = [rec.get(col) for rec in out_left_rows]
    for name in rhs_out_cols:
        data[name] = _coerce_column_values(out_rhs_cols[name])

    out_gdf = gpd.GeoDataFrame(data, geometry=out_geoms, crs=gdf.crs)

    tmp = out_path.with_name(out_path.stem + ".tmp.gpkg")
    try:
        pyogrio.write_dataframe(out_gdf, str(tmp), driver="GPKG", layer=layer_name)
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    src_qml = left_path.with_suffix(".qml")
    if src_qml.is_file():
        try:
            out_path.with_suffix(".qml").write_bytes(src_qml.read_bytes())
        except OSError:
            pass
    else:
        try:
            from lynceus.processing.qml_style import style_vector_file

            style_vector_file(str(out_path))
        except Exception:
            pass

    prov_doc = provenance.build_provenance(ctx, out_path.name)
    provenance.embed_gpkg_metadata(out_path, prov_doc, table_name=layer_name)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "left_rows": len(gdf),
            "right_rows": right_rows,
            "rows_out": len(out_gdf),
            "columns": left_attr_cols + rhs_out_cols,
        },
    )
    return {
        "file": str(out_path),
        "kind": "Joined Vector",
        "node": NODE_ID,
        "count": len(out_gdf),
    }


def barrier_join_tables(ctx: dict) -> dict:
    """Join two inputs by key; preserve geometry/CRS in GPKG when Left is Vector."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import sqlite_join_tables

    session = Path(ctx["session_dir"])
    left_raw = ctx.get("in0_path") or ctx.get("vector_path") or ""
    right_raw = ctx.get("in1_path") or ""
    left_path = Path(left_raw) if left_raw else session / "left.csv"
    right_path = Path(right_raw) if right_raw else session / "right.csv"
    if not left_path.is_file() or not right_path.is_file():
        raise RuntimeError(
            "Join Tables requires two tables (Left Table and Right Table)"
        )

    delimiter = str(ctx.get("delimiter", ",") or ",")

    if _left_is_vector(ctx, left_path):
        return _join_vector_left(
            ctx,
            left_path,
            right_path,
            left_key=str(ctx.get("left_key", "")),
            right_key=str(ctx.get("right_key", "")),
            join_type=str(ctx.get("join_type", "inner")),
            right_suffix=str(ctx.get("right_suffix", "_right")),
            delimiter=delimiter,
        )

    out_path = Path(scoped_file(ctx, "joined_table.csv"))
    prov_doc = provenance.build_provenance(ctx, "joined_table.csv")

    stats = sqlite_join_tables(
        left_path,
        right_path,
        out_path,
        left_key=str(ctx.get("left_key", "")),
        right_key=str(ctx.get("right_key", "")),
        join_type=str(ctx.get("join_type", "inner")),
        right_suffix=str(ctx.get("right_suffix", "_right")),
        delimiter=delimiter,
        out_delimiter=delimiter,
        scratch_dir=out_path.parent,
    )
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "left_rows": stats["left_rows"],
            "right_rows": stats["right_rows"],
            "rows_out": stats["rows_out"],
            "columns": stats["columns"],
        },
    )
    return {
        "file": str(out_path),
        "kind": "Joined Table",
        "node": NODE_ID,
        "count": stats["rows_out"],
    }
