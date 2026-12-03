# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Unified, encoding-resilient tabular I/O for CSV and GeoPackage attribute tables.

Provides streaming and batch readers for CSV and GeoPackage tables without
pulling heavy geospatial libraries (geopandas/pyogrio) at import time. CSV
files are decoded with ``utf-8-sig`` first and transparently fall back to
``cp1252`` / ``latin-1`` when field surveys exported from spreadsheet tools
contain legacy 8-bit characters (accents, ``ñ``, degree symbols).
"""

from __future__ import annotations

import codecs
from collections.abc import Iterator
from contextlib import contextmanager
import csv
import math
from pathlib import Path
import sqlite3
import tempfile
from typing import TextIO

from lynceus.processing.gpkg_sqlite import (
    gpkg_dropped_columns as gpkg_dropped_columns,
    gpkg_first_user_table as gpkg_first_user_table,
    gpkg_user_tables as gpkg_user_tables,
    open_gpkg_ro,
)


def detect_csv_encoding(path: str | Path) -> str:
    """Detect a text encoding for ``path`` ('utf-8-sig', 'cp1252', or 'latin-1')."""
    csv_path = Path(path)
    for encoding in ("utf-8-sig", "cp1252"):
        decoder = codecs.getincrementaldecoder(encoding)()
        try:
            with csv_path.open("rb") as raw:
                while chunk := raw.read(65536):
                    decoder.decode(chunk, final=False)
                decoder.decode(b"", final=True)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


@contextmanager
def open_csv_text(path: str | Path) -> Iterator[TextIO]:
    """Open a CSV file with automatic UTF-8 / CP1252 / Latin-1 fallback."""
    encoding = detect_csv_encoding(path)
    with Path(path).open("r", newline="", encoding=encoding) as handle:
        yield handle


def table_headers(path: str | Path, delimiter: str = ",") -> list[str]:
    """Return union-able column headers of a CSV or GeoPackage table."""
    if str(path).lower().endswith(".gpkg"):
        table = gpkg_first_user_table(path)
        if table is None:
            return []
        dropped = gpkg_dropped_columns(path, table)
        with open_gpkg_ro(path) as con:
            return [
                info[1]
                for info in con.execute(f'PRAGMA table_info("{table}")').fetchall()
                if info[1] not in dropped
            ]
    with open_csv_text(path) as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fields = list(reader.fieldnames or [])
        for record in reader:
            for key in record:
                if key is not None and key not in fields:
                    fields.append(key)
        return fields


def iter_table_rows(path: str | Path, delimiter: str = ",") -> Iterator[dict[str, str]]:
    """Yield string row dicts from a CSV or GeoPackage table (geometry dropped)."""
    if str(path).lower().endswith(".gpkg"):
        table = gpkg_first_user_table(path)
        if table is None:
            return
        dropped = gpkg_dropped_columns(path, table)
        with open_gpkg_ro(path) as con:
            con.row_factory = sqlite3.Row
            cursor = con.execute(f'SELECT * FROM "{table}"')
            cols = [d[0] for d in cursor.description if d[0] not in dropped]
            for record in cursor:
                yield {
                    k: ("" if record[k] is None else str(record[k]))
                    for k in cols
                }
        return
    with open_csv_text(path) as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for record in reader:
            yield record


_FILTER_OPERATORS = frozenset({
    "eq",
    "ne",
    "gt",
    "ge",
    "lt",
    "le",
    "contains",
    "not_contains",
    "starts_with",
    "is_empty",
    "not_empty",
})

_JOIN_TYPES = frozenset({"inner", "left", "outer"})
_SQLITE_BATCH_ROWS = 10_000


def table_headers_fast(path: str | Path, delimiter: str = ",") -> list[str]:
    """Return column headers of a CSV or GeoPackage table without a full scan."""
    if str(path).lower().endswith(".gpkg"):
        return table_headers(path, delimiter=delimiter)
    with open_csv_text(path) as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        header = next(reader, [])
    return [col for col in header if col is not None]


def parse_column_selection(raw: str, available: list[str]) -> list[str]:
    """Parse a comma-separated column subset/order against ``available``."""
    requested = [c.strip() for c in str(raw or "").split(",") if c.strip()]
    if not requested:
        return list(available)
    avail_set = set(available)
    missing = [c for c in requested if c not in avail_set]
    if missing:
        raise RuntimeError(
            f"Unknown column(s): {', '.join(missing)}. "
            f"Available columns: {', '.join(available) or '(none)'}"
        )
    ordered: list[str] = []
    seen: set[str] = set()
    for col in requested:
        if col not in seen:
            seen.add(col)
            ordered.append(col)
    return ordered


def _parse_finite_float(raw: str) -> float | None:
    """Parse ``raw`` into a finite float, or None if empty/non-numeric."""
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
    except (ValueError, TypeError):
        return None
    return val if math.isfinite(val) else None


def _build_filter_predicate(operator: str, value: str, case_sensitive: bool):
    """Return a fast per-row predicate ``fn(cell: str) -> bool``."""
    if operator not in _FILTER_OPERATORS:
        raise RuntimeError(
            f"Unsupported filter operator {operator!r}; expected one of "
            + ", ".join(sorted(_FILTER_OPERATORS))
        )
    target_str = str(value or "")
    target_cmp = target_str if case_sensitive else target_str.lower()
    target_num = _parse_finite_float(target_str)

    if operator == "is_empty":
        return lambda cell: str(cell).strip() == ""
    if operator == "not_empty":
        return lambda cell: str(cell).strip() != ""

    if operator in ("contains", "not_contains", "starts_with"):
        negate = operator == "not_contains"
        starts = operator == "starts_with"

        def _text_pred(cell: str) -> bool:
            s = str(cell) if case_sensitive else str(cell).lower()
            hit = s.startswith(target_cmp) if starts else (target_cmp in s)
            return (not hit) if negate else hit

        return _text_pred

    def _cmp_pred(cell: str) -> bool:
        cell_str = str(cell)
        if target_num is not None:
            cell_num = _parse_finite_float(cell_str)
            if cell_num is not None:
                if operator == "eq":
                    return cell_num == target_num
                if operator == "ne":
                    return cell_num != target_num
                if operator == "gt":
                    return cell_num > target_num
                if operator == "ge":
                    return cell_num >= target_num
                if operator == "lt":
                    return cell_num < target_num
                return cell_num <= target_num
            if operator in ("gt", "ge", "lt", "le"):
                return False
        cell_cmp = cell_str if case_sensitive else cell_str.lower()
        if operator == "eq":
            return cell_cmp == target_cmp
        if operator == "ne":
            return cell_cmp != target_cmp
        if operator == "gt":
            return cell_cmp > target_cmp
        if operator == "ge":
            return cell_cmp >= target_cmp
        if operator == "lt":
            return cell_cmp < target_cmp
        return cell_cmp <= target_cmp

    return _cmp_pred


def stream_filter_table(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    column: str,
    operator: str,
    value: str = "",
    select_columns: str = "",
    case_sensitive: bool = False,
    delimiter: str = ",",
    out_delimiter: str = ",",
    encoding: str = "utf-8",
) -> dict:
    """Filter rows from a CSV/GPKG table in O(1) RAM via atomic CSV streaming."""
    src = Path(src_path)
    dst = Path(dst_path)
    col_name = str(column or "").strip()
    available = table_headers_fast(src, delimiter=delimiter)
    if not available:
        raise RuntimeError(f"Filter Table: source table has no header columns ({src.name})")
    if not col_name or col_name not in available:
        raise RuntimeError(
            f"Filter Table: column {col_name!r} not found in {src.name}. "
            f"Available columns: {', '.join(available)}"
        )
    out_cols = parse_column_selection(select_columns, available)
    predicate = _build_filter_predicate(str(operator), value, bool(case_sensitive))

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    rows_in = 0
    rows_out = 0
    try:
        with tmp.open("w", newline="", encoding=encoding) as out_handle:
            writer = csv.writer(out_handle, delimiter=out_delimiter)
            writer.writerow(out_cols)
            for row in iter_table_rows(src, delimiter=delimiter):
                rows_in += 1
                cell = row.get(col_name, "")
                if predicate("" if cell is None else str(cell)):
                    writer.writerow([row.get(c, "") for c in out_cols])
                    rows_out += 1
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return {"rows_in": rows_in, "rows_out": rows_out, "columns": out_cols}


def _resolve_join_schema(
    left_headers: list[str],
    right_headers: list[str],
    left_key: str,
    right_key: str,
    right_suffix: str,
) -> tuple[list[str], list[str]]:
    """Build disambiguated output columns and right payload columns."""
    drop_rkey = right_key == left_key
    rhs_payload = [c for c in right_headers if not (drop_rkey and c == right_key)]
    out_cols = list(left_headers)
    used = set(out_cols)
    suffix = str(right_suffix or "_right")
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
        out_cols.append(name)
    return out_cols, rhs_payload


def sqlite_join_tables(
    left_path: str | Path,
    right_path: str | Path,
    dst_path: str | Path,
    *,
    left_key: str,
    right_key: str = "",
    join_type: str = "inner",
    right_suffix: str = "_right",
    delimiter: str = ",",
    out_delimiter: str = ",",
    encoding: str = "utf-8",
    scratch_dir: str | Path | None = None,
) -> dict:
    """Out-of-core bounded-RAM equi-join backed by a temporary indexed SQLite DB."""
    left = Path(left_path)
    right = Path(right_path)
    dst = Path(dst_path)

    jtype = str(join_type or "inner").strip().lower()
    if jtype not in _JOIN_TYPES:
        raise RuntimeError(
            f"Join Tables: unsupported join_type {join_type!r} "
            "(expected inner, left, or outer)"
        )

    left_headers = table_headers_fast(left, delimiter=delimiter)
    right_headers = table_headers_fast(right, delimiter=delimiter)
    lkey = str(left_key or "").strip()
    if not lkey or lkey not in left_headers:
        raise RuntimeError(
            f"Join Tables: left key {lkey!r} not found in {left.name}. "
            f"Available columns: {', '.join(left_headers) or '(none)'}"
        )
    rkey = str(right_key or "").strip() or lkey
    if rkey not in right_headers:
        raise RuntimeError(
            f"Join Tables: right key {rkey!r} not found in {right.name}. "
            f"Available columns: {', '.join(right_headers) or '(none)'}"
        )

    out_cols, rhs_payload = _resolve_join_schema(
        left_headers, right_headers, lkey, rkey, right_suffix
    )
    blank_right = [""] * len(rhs_payload)
    blank_left = [""] * len(left_headers)
    drop_rkey = rkey == lkey
    lkey_idx = left_headers.index(lkey)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst.with_name(dst.name + ".tmp")

    with tempfile.TemporaryDirectory(
        dir=str(scratch_dir) if scratch_dir else None, prefix="lynceus_join_"
    ) as tmp_dir:
        db_path = Path(tmp_dir) / "join.sqlite"
        con = sqlite3.connect(str(db_path))
        try:
            con.execute("PRAGMA synchronous=OFF")
            con.execute("PRAGMA journal_mode=MEMORY")
            con.execute("PRAGMA temp_store=FILE")
            con.execute("PRAGMA cache_size=-32000")

            col_defs = ", ".join(f"c{i} TEXT" for i in range(len(rhs_payload)))
            cols_def_sql = f", {col_defs}" if col_defs else ""
            con.execute(
                f"CREATE TABLE rhs(__rid INTEGER PRIMARY KEY AUTOINCREMENT, __k TEXT{cols_def_sql})"
            )

            placeholders = ", ".join(["?"] * (1 + len(rhs_payload)))
            insert_sql = f"INSERT INTO rhs(__k{''.join(f', c{i}' for i in range(len(rhs_payload)))}) VALUES ({placeholders})"

            right_rows = 0
            batch: list[tuple] = []
            for rrow in iter_table_rows(right, delimiter=delimiter):
                right_rows += 1
                raw_k = rrow.get(rkey, "")
                key_val = None if raw_k is None or str(raw_k) == "" else str(raw_k)
                vals = [rrow.get(c, "") for c in rhs_payload]
                batch.append((key_val, *vals))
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

            select_cols = "".join(f", c{i}" for i in range(len(rhs_payload)))
            select_sql = f"SELECT __rid{select_cols} FROM rhs WHERE __k = ?"

            left_rows = 0
            rows_out = 0
            matched_buf: list[tuple[int]] = []

            try:
                with tmp_out.open("w", newline="", encoding=encoding) as out_handle:
                    writer = csv.writer(out_handle, delimiter=out_delimiter)
                    writer.writerow(out_cols)

                    for lrow in iter_table_rows(left, delimiter=delimiter):
                        left_rows += 1
                        l_vals = [lrow.get(c, "") for c in left_headers]
                        raw_lk = lrow.get(lkey, "")
                        if raw_lk is None or str(raw_lk) == "":
                            matches = []
                        else:
                            matches = con.execute(select_sql, (str(raw_lk),)).fetchall()

                        if matches:
                            for match in matches:
                                if jtype == "outer":
                                    matched_buf.append((int(match[0]),))
                                writer.writerow(l_vals + list(match[1:]))
                                rows_out += 1
                            if jtype == "outer" and len(matched_buf) >= _SQLITE_BATCH_ROWS:
                                con.executemany(
                                    "INSERT OR IGNORE INTO matched(__rid) VALUES (?)",
                                    matched_buf,
                                )
                                matched_buf.clear()
                        elif jtype in ("left", "outer"):
                            writer.writerow(l_vals + blank_right)
                            rows_out += 1

                    if jtype == "outer":
                        if matched_buf:
                            con.executemany(
                                "INSERT OR IGNORE INTO matched(__rid) VALUES (?)",
                                matched_buf,
                            )
                            matched_buf.clear()
                        con.commit()
                        unmatched_sql = (
                            f"SELECT IFNULL(__k, ''){select_cols} FROM rhs "
                            "WHERE __rid NOT IN (SELECT __rid FROM matched) "
                            "ORDER BY __rid"
                        )
                        cur = con.execute(unmatched_sql)
                        for mrow in cur:
                            l_pad = list(blank_left)
                            if drop_rkey:
                                l_pad[lkey_idx] = mrow[0]
                            writer.writerow(l_pad + list(mrow[1:]))
                            rows_out += 1

                tmp_out.replace(dst)
            finally:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)
        finally:
            con.close()

    return {
        "left_rows": left_rows,
        "right_rows": right_rows,
        "rows_out": rows_out,
        "columns": out_cols,
    }


def stream_export_table(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    select_columns: str = "",
    delimiter: str = ",",
    out_delimiter: str = ",",
    encoding: str = "utf-8-sig",
    include_header: bool = True,
) -> dict:
    """Export any CSV/GPKG table to formatted CSV in O(1) RAM via atomic streaming."""
    src = Path(src_path)
    dst = Path(dst_path)
    available = table_headers_fast(src, delimiter=delimiter)
    if not available:
        raise RuntimeError(f"Export Table: source table has no header columns ({src.name})")
    out_cols = parse_column_selection(select_columns, available)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    rows_out = 0
    try:
        with tmp.open("w", newline="", encoding=encoding) as out_handle:
            writer = csv.writer(out_handle, delimiter=out_delimiter)
            if include_header:
                writer.writerow(out_cols)
            for row in iter_table_rows(src, delimiter=delimiter):
                writer.writerow([row.get(c, "") for c in out_cols])
                rows_out += 1
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return {"rows_out": rows_out, "columns": out_cols}
