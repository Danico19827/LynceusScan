# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Group By / Aggregate Table (bounded-RAM SQLite streaming aggregation)."""

from __future__ import annotations

import csv
import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.table.group_by"
NODE_NAME = "Group By / Aggregate Table"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Group By / Aggregate Table</b> -- Summarize Rows by Category<br><br>"
    "Groups rows from any CSV table or GeoPackage vector attribute table by one "
    "or more key columns and computes summary statistics: row <code>count</code>, "
    "<code>sum</code>, <code>mean</code>, <code>min</code>, <code>max</code>, "
    "<code>std</code>, and <code>% of total</code>.<br><br>"
    "<b>How it works:</b> Streams input rows into an indexed temporary SQLite "
    "database on disk so arbitrarily large tables aggregate with bounded memory.<br><br>"
    "<b>Tips:</b> Set <b>Value column</b> with stats like "
    "<code>count,sum,mean,min,max,std,pct_total</code>, or specify multi-column "
    "pairs directly in <b>Aggregations</b> such as "
    "<code>area_ha:sum,height:mean,height:std</code>."
)

INPUTS = (PortType.TABLE,)
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_group_by",
    "input_ports": ("table",),
    "output_files": {"table": "grouped_table.csv"},
    "output_port": "table",
    "output_globs": ("grouped_table.csv",),
    "memory_factor": 1.0,
    "config_schema": {
        "group_columns": {
            "type": "str",
            "default": "",
            "label": "Group by column(s)",
            "description": (
                "Comma-separated key column names to group rows by (e.g. 'species' "
                "or 'stand_id,species'). Leave blank to summarize the entire table into one row."
            ),
            "impact": "Produces one output row per unique key combination.",
            "group": "Grouping",
        },
        "value_column": {
            "type": "str",
            "default": "",
            "label": "Value column to aggregate",
            "description": (
                "Numeric column summarized by sum, mean, min, max, std, and pct_total "
                "(optional when using count-only or explicit col:stat pairs)."
            ),
            "impact": "Empty or non-numeric cells are excluded from numeric statistics.",
            "group": "Aggregations",
        },
        "aggregations": {
            "type": "str",
            "default": "count,sum,mean,min,max,std,pct_total",
            "label": "Aggregations",
            "description": (
                "Comma-separated statistics: count, sum, mean, min, max, std, pct_total "
                "(or multi-column pairs like 'area_ha:sum,height:mean,height:std')."
            ),
            "impact": "Each aggregation creates a column in the summarized CSV output.",
            "group": "Aggregations",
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
            "impact": "GeoPackage/vector inputs ignore this setting.",
            "group": "Output",
        },
    },
}

_SQLITE_BATCH_ROWS = 10_000
_STAT_ALIASES = {
    "count": "count",
    "sum": "sum",
    "mean": "mean",
    "avg": "mean",
    "min": "min",
    "max": "max",
    "std": "std",
    "stddev": "std",
    "stdev": "std",
    "pct_total": "pct_total",
    "pct": "pct_total",
    "percent": "pct_total",
    "pct_of_total": "pct_total",
    "%": "pct_total",
}
_NUMERIC_STATS = frozenset({"sum", "mean", "min", "max", "std"})


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
    except (ValueError, TypeError):
        return None
    return val if math.isfinite(val) else None


def _parse_aggregations(
    raw_aggs: str,
    default_value_col: str,
    available: list[str],
) -> tuple[list[tuple[str | None, str, str]], list[str]]:
    """Parse aggregation specs into ``[(col_or_none, stat, out_name), ...]`` and value cols."""
    avail_set = set(available)
    vcol = str(default_value_col or "").strip()
    if vcol and vcol not in avail_set:
        raise RuntimeError(
            f"Group By: value column {vcol!r} not found. "
            f"Available columns: {', '.join(available) or '(none)'}"
        )

    tokens = [tok.strip() for tok in str(raw_aggs or "").split(",") if tok.strip()]
    if not tokens:
        tokens = ["count"]

    specs: list[tuple[str | None, str, str]] = []
    value_cols: list[str] = []
    seen_out: set[str] = set()

    for tok in tokens:
        if ":" in tok:
            col_part, stat_part = tok.split(":", 1)
            col_name: str | None = col_part.strip()
            stat_raw = stat_part.strip().lower()
        else:
            col_name = None
            stat_raw = tok.lower()

        stat = _STAT_ALIASES.get(stat_raw)
        if stat is None:
            raise RuntimeError(
                f"Group By: unsupported aggregation {tok!r}. "
                "Supported: count, sum, mean, min, max, std, pct_total"
            )

        if col_name is not None:
            if col_name not in avail_set:
                raise RuntimeError(
                    f"Group By: aggregation column {col_name!r} not found. "
                    f"Available columns: {', '.join(available) or '(none)'}"
                )
            target_col: str | None = col_name
            out_name = f"{col_name}_{stat}"
        elif stat == "count":
            target_col = None
            out_name = "count"
        elif stat == "pct_total":
            target_col = vcol or None
            out_name = f"{vcol}_pct_total" if vcol else "pct_total"
        else:
            if not vcol:
                raise RuntimeError(
                    f"Group By: aggregation {stat!r} requires a 'Value column' "
                    "(or use explicit 'column:stat' syntax)"
                )
            target_col = vcol
            out_name = f"{vcol}_{stat}"

        if target_col is not None and target_col not in value_cols:
            value_cols.append(target_col)
        if out_name not in seen_out:
            seen_out.add(out_name)
            specs.append((target_col, stat, out_name))

    return specs, value_cols


def _fmt_stat(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return ""
        return str(round(val, 10))
    return str(val)


def sqlite_group_by_table(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    group_columns: str = "",
    value_column: str = "",
    aggregations: str = "count,sum,mean,min,max,std,pct_total",
    delimiter: str = ",",
    out_delimiter: str = ",",
    scratch_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stream-aggregate a CSV/GPKG table on disk using a temporary SQLite DB."""
    from lynceus.processing.tabular_io import iter_table_rows, table_headers_fast

    src = Path(src_path)
    dst = Path(dst_path)
    available = table_headers_fast(src, delimiter=delimiter)
    if not available:
        raise RuntimeError(
            f"Group By: source table has no header columns ({src.name})"
        )

    avail_set = set(available)
    grp_cols: list[str] = []
    for tok in str(group_columns or "").split(","):
        col = tok.strip()
        if not col:
            continue
        if col not in avail_set:
            raise RuntimeError(
                f"Group By: group column {col!r} not found in {src.name}. "
                f"Available columns: {', '.join(available)}"
            )
        if col not in grp_cols:
            grp_cols.append(col)

    specs, value_cols = _parse_aggregations(aggregations, value_column, available)

    g_sql_names = [f"g{i}" for i in range(len(grp_cols))]
    v_sql_names = [f"v{i}" for i in range(len(value_cols))]
    v_index = {col: f"v{i}" for i, col in enumerate(value_cols)}

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst.with_name(dst.name + ".tmp")

    with tempfile.TemporaryDirectory(
        dir=str(scratch_dir) if scratch_dir else None,
        prefix="lynceus_groupby_",
    ) as tmp_dir:
        db_path = Path(tmp_dir) / "groupby.sqlite"
        con = sqlite3.connect(str(db_path))
        try:
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA journal_mode=MEMORY")
            con.execute("PRAGMA temp_store=FILE")
            con.execute("PRAGMA cache_size=-32000")

            col_defs = [f"{g} TEXT NOT NULL" for g in g_sql_names] + [
                f"{v} REAL" for v in v_sql_names
            ]
            if not col_defs:
                col_defs = ["__one INTEGER NOT NULL"]
            con.execute(f"CREATE TABLE src_rows({', '.join(col_defs)})")

            insert_cols = g_sql_names + v_sql_names
            if insert_cols:
                placeholders = ", ".join(["?"] * len(insert_cols))
                insert_sql = (
                    f"INSERT INTO src_rows({', '.join(insert_cols)}) "
                    f"VALUES ({placeholders})"
                )
            else:
                insert_sql = "INSERT INTO src_rows(__one) VALUES (?)"

            rows_in = 0
            batch: list[tuple[Any, ...]] = []
            for row in iter_table_rows(src, delimiter=delimiter):
                rows_in += 1
                if insert_cols:
                    g_vals = [
                        "" if row.get(c) is None else str(row.get(c, ""))
                        for c in grp_cols
                    ]
                    v_vals = [_parse_finite_float(row.get(c)) for c in value_cols]
                    batch.append((*g_vals, *v_vals))
                else:
                    batch.append((1,))
                if len(batch) >= _SQLITE_BATCH_ROWS:
                    con.executemany(insert_sql, batch)
                    batch.clear()
            if batch:
                con.executemany(insert_sql, batch)
                batch.clear()

            if g_sql_names:
                con.execute(
                    f"CREATE INDEX idx_grp ON src_rows({', '.join(g_sql_names)})"
                )
            con.commit()

            # Compute grand totals for pct_total.
            grand_count = int(con.execute("SELECT COUNT(*) FROM src_rows").fetchone()[0])
            grand_sums: dict[str, float] = {}
            for col in value_cols:
                vname = v_index[col]
                s_val = con.execute(f"SELECT SUM({vname}) FROM src_rows").fetchone()[0]
                grand_sums[col] = float(s_val) if s_val is not None else 0.0

            # Precompute per-group variance via two-pass SQLite join for numerical stability.
            std_cols = [col for col, stat, _ in specs if stat == "std" and col is not None]
            std_tables: dict[str, str] = {}
            for idx, col in enumerate(dict.fromkeys(std_cols)):
                vname = v_index[col]
                mean_tbl = f"means_{idx}"
                var_tbl = f"vars_{idx}"
                if g_sql_names:
                    g_list = ", ".join(g_sql_names)
                    join_cond = " AND ".join(
                        f"s.{g} = m.{g}" for g in g_sql_names
                    )
                    con.execute(
                        f"CREATE TABLE {mean_tbl} AS "
                        f"SELECT {g_list}, AVG({vname}) AS mu FROM src_rows GROUP BY {g_list}"
                    )
                    con.execute(
                        f"CREATE INDEX idx_{mean_tbl} ON {mean_tbl}({g_list})"
                    )
                    con.execute(
                        f"CREATE TABLE {var_tbl} AS "
                        f"SELECT {', '.join('s.' + g for g in g_sql_names)}, "
                        f"COUNT(s.{vname}) AS n_valid, "
                        f"SUM((s.{vname} - m.mu) * (s.{vname} - m.mu)) AS sse "
                        f"FROM src_rows s JOIN {mean_tbl} m ON {join_cond} "
                        f"WHERE s.{vname} IS NOT NULL "
                        f"GROUP BY {', '.join('s.' + g for g in g_sql_names)}"
                    )
                    con.execute(
                        f"CREATE INDEX idx_{var_tbl} ON {var_tbl}({g_list})"
                    )
                else:
                    mu = con.execute(f"SELECT AVG({vname}) FROM src_rows").fetchone()[0]
                    if mu is None:
                        con.execute(
                            f"CREATE TABLE {var_tbl}(n_valid INTEGER, sse REAL)"
                        )
                        con.execute(f"INSERT INTO {var_tbl} VALUES (0, NULL)")
                    else:
                        con.execute(
                            f"CREATE TABLE {var_tbl} AS "
                            f"SELECT COUNT({vname}) AS n_valid, "
                            f"SUM(({vname} - {float(mu)!r}) * ({vname} - {float(mu)!r})) AS sse "
                            f"FROM src_rows WHERE {vname} IS NOT NULL"
                        )
                std_tables[col] = var_tbl

            # Build base aggregation table.
            select_parts: list[str] = [f"{g}" for g in g_sql_names]
            select_parts.append("COUNT(*) AS __row_count")
            for col in value_cols:
                vname = v_index[col]
                select_parts.extend([
                    f"COUNT({vname}) AS {vname}_cnt",
                    f"SUM({vname}) AS {vname}_sum",
                    f"AVG({vname}) AS {vname}_avg",
                    f"MIN({vname}) AS {vname}_min",
                    f"MAX({vname}) AS {vname}_max",
                ])

            if g_sql_names:
                g_list = ", ".join(g_sql_names)
                con.execute(
                    f"CREATE TABLE agg_base AS "
                    f"SELECT {', '.join(select_parts)} FROM src_rows "
                    f"GROUP BY {g_list} ORDER BY {g_list}"
                )
            else:
                con.execute(
                    f"CREATE TABLE agg_base AS SELECT {', '.join(select_parts)} FROM src_rows"
                )

            # Build final SELECT joining any std tables cleanly.
            final_select: list[str] = [f"b.{g}" for g in g_sql_names]
            final_select.append("b.__row_count")
            for col in value_cols:
                vname = v_index[col]
                final_select.extend([
                    f"b.{vname}_cnt",
                    f"b.{vname}_sum",
                    f"b.{vname}_avg",
                    f"b.{vname}_min",
                    f"b.{vname}_max",
                ])
            joins: list[str] = []
            std_alias_order: list[str] = []
            for idx, (col, vtbl) in enumerate(std_tables.items()):
                alias = f"st{idx}"
                std_alias_order.append(col)
                final_select.extend([f"{alias}.n_valid", f"{alias}.sse"])
                if g_sql_names:
                    on_clause = " AND ".join(
                        f"b.{g} = {alias}.{g}" for g in g_sql_names
                    )
                    joins.append(f"LEFT JOIN {vtbl} {alias} ON {on_clause}")
                else:
                    joins.append(f"LEFT JOIN {vtbl} {alias} ON 1 = 1")

            order_sql = (
                f" ORDER BY {', '.join('b.' + g for g in g_sql_names)}"
                if g_sql_names
                else ""
            )
            query = (
                f"SELECT {', '.join(final_select)} FROM agg_base b "
                + " ".join(joins)
                + order_sql
            )

            out_headers = list(grp_cols) + [out_name for _, _, out_name in specs]
            rows_out = 0
            try:
                with tmp_out.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle, delimiter=out_delimiter)
                    writer.writerow(out_headers)
                    if rows_in > 0:
                        for rec in con.execute(query):
                            pos = 0
                            g_out = list(rec[pos : pos + len(grp_cols)])
                            pos += len(grp_cols)
                            row_cnt = int(rec[pos])
                            pos += 1
                            v_metrics: dict[str, dict[str, Any]] = {}
                            for col in value_cols:
                                v_metrics[col] = {
                                    "count": int(rec[pos]),
                                    "sum": rec[pos + 1],
                                    "mean": rec[pos + 2],
                                    "min": rec[pos + 3],
                                    "max": rec[pos + 4],
                                }
                                pos += 5
                            std_vals: dict[str, float | None] = {}
                            for col in std_alias_order:
                                n_val = rec[pos]
                                sse = rec[pos + 1]
                                pos += 2
                                if n_val and int(n_val) > 0 and sse is not None:
                                    std_vals[col] = math.sqrt(max(0.0, float(sse) / int(n_val)))
                                else:
                                    std_vals[col] = None

                            stat_out: list[str] = []
                            for col, stat, _out_name in specs:
                                if stat == "count":
                                    val = v_metrics[col]["count"] if col is not None else row_cnt
                                elif stat in ("sum", "mean", "min", "max"):
                                    assert col is not None
                                    val = v_metrics[col][stat]
                                elif stat == "std":
                                    assert col is not None
                                    val = std_vals.get(col)
                                elif stat == "pct_total":
                                    if col is not None:
                                        gsum = v_metrics[col]["sum"]
                                        total = grand_sums.get(col, 0.0)
                                        if gsum is None or total == 0.0:
                                            val = 0.0
                                        else:
                                            val = (float(gsum) / total) * 100.0
                                    else:
                                        val = (
                                            (row_cnt / grand_count) * 100.0
                                            if grand_count > 0
                                            else 0.0
                                        )
                                else:
                                    val = None
                                stat_out.append(_fmt_stat(val))
                            writer.writerow(g_out + stat_out)
                            rows_out += 1
                tmp_out.replace(dst)
            finally:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)
        finally:
            con.close()

    return {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "group_columns": grp_cols,
        "columns": out_headers,
    }


def barrier_group_by(ctx: dict) -> dict:
    """Aggregate a wired CSV/GeoPackage table using on-disk SQLite grouping."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    src_raw = ctx.get("table_path") or ctx.get("vector_path") or ctx.get("in0_path") or ""
    src_path = Path(src_raw) if src_raw else Path(ctx["session_dir"]) / "table.csv"
    if not src_path.is_file():
        raise RuntimeError("Group By requires a table or vector input wired to Table")

    out_path = Path(scoped_file(ctx, "grouped_table.csv"))
    delimiter = str(ctx.get("delimiter", ",") or ",")
    prov_doc = provenance.build_provenance(ctx, out_path.name)

    stats = sqlite_group_by_table(
        src_path,
        out_path,
        group_columns=str(ctx.get("group_columns", "")),
        value_column=str(ctx.get("value_column", "")),
        aggregations=str(
            ctx.get("aggregations", "count,sum,mean,min,max,std,pct_total")
        ),
        delimiter=delimiter,
        out_delimiter=delimiter,
        scratch_dir=out_path.parent,
    )
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "rows_in": stats["rows_in"],
            "rows_out": stats["rows_out"],
            "group_columns": stats["group_columns"],
            "columns": stats["columns"],
        },
    )
    return {
        "file": str(out_path),
        "kind": "Grouped Table",
        "node": NODE_ID,
        "count": stats["rows_out"],
    }
