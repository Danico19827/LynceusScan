# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Export Table (formatted CSV, Excel .xlsx, or Parquet .parquet output)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.table.export_table"
NODE_NAME = "Export Table"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Export"

NODE_DESCRIPTION = (
    "<b>Export Table</b> -- Save Formatted CSV, Excel, or Parquet<br><br>"
    "Exports any workflow table or GeoPackage attribute table as a formatted "
    "CSV spreadsheet, Excel workbook (<code>.xlsx</code>), or columnar Apache "
    "Parquet file (<code>.parquet</code>) with column selection.<br><br>"
    "<b>How it works:</b> Streams rows cleanly (automatically dropping raw "
    "GeoPackage geometry columns so spreadsheets open without clutter).<br><br>"
    "<b>Tips:</b> Keep <b>CSV</b> with <b>UTF-8 with BOM (Excel)</b> for "
    "maximum compatibility, or switch <b>Output format</b> to <code>.xlsx</code> "
    "or <code>.parquet</code> when optional packages are installed."
)

INPUTS = (PortType.TABLE,)
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_export_table",
    "input_ports": ("table",),
    "output_files": {"table": "exported_table.csv"},
    "output_port": "table",
    "output_globs": (
        "exported_table.csv",
        "exported_table.xlsx",
        "exported_table.parquet",
    ),
    "memory_factor": 1.0,
    "config_schema": {
        "format": {
            "type": "str",
            "default": "csv",
            "label": "Output format",
            "options": [
                ("CSV (.csv)", "csv"),
                ("Excel (.xlsx)", "xlsx"),
                ("Parquet (.parquet)", "parquet"),
            ],
            "option_hints": {
                "csv": "Universal delimited text spreadsheet (default, zero extra dependencies).",
                "xlsx": "Native Microsoft Excel workbook (requires optional package 'openpyxl').",
                "parquet": "Compact typed columnar format for BI/analytics (requires optional package 'pyarrow').",
            },
            "description": "File format for the exported table.",
            "impact": "CSV works everywhere; Excel and Parquet require their optional Python package.",
            "group": "Output",
        },
        "sheet_name": {
            "type": "str",
            "default": "Data",
            "label": "Excel sheet name",
            "description": "Worksheet tab name when exporting to .xlsx format.",
            "impact": "Applied only to Excel (.xlsx) exports.",
            "group": "Output",
            "visible_when": {"format": ["xlsx"]},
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
                ",": "Standard international CSV format.",
                ";": "Recommended for Spanish, French, German, or Portuguese Excel locales where numbers use commas.",
                "\t": "Tab-separated columns (TSV) useful when cell text contains commas or semicolons.",
            },
            "description": "Separator character written between columns in the exported CSV.",
            "impact": "Ensures columns split cleanly when opened in Excel, LibreOffice, or R/Python.",
            "group": "Output",
            "visible_when": {"format": ["csv"]},
        },
        "encoding": {
            "type": "str",
            "default": "utf-8-sig",
            "label": "Text encoding",
            "options": [
                ("UTF-8 with BOM (recommended for Excel)", "utf-8-sig"),
                ("UTF-8 (standard web / scripts)", "utf-8"),
                ("Windows-1252 (legacy Windows apps)", "cp1252"),
            ],
            "option_hints": {
                "utf-8-sig": "Adds an invisible marker so Microsoft Excel automatically reads accents and special symbols.",
                "utf-8": "Clean standard UTF-8 without byte-order header (ideal for Python, R, and databases).",
                "cp1252": "Legacy Western European Windows encoding for older software.",
            },
            "description": "Character encoding of the exported CSV file.",
            "impact": "Prevents garbled accents or symbols when opening deliverables on other computers.",
            "group": "Output",
            "visible_when": {"format": ["csv"]},
        },
        "select_columns": {
            "type": "str",
            "default": "",
            "label": "Columns to export (blank = all)",
            "description": "Optional comma-separated column names in the exact order you want to export.",
            "impact": "Lets you produce clean client reports containing only key summary columns.",
            "group": "Output",
        },
        "include_header": {
            "type": "bool",
            "default": True,
            "label": "Include column header row",
            "description": "Write column names as the first row of the exported CSV.",
            "impact": "Keep enabled for spreadsheets and humans; turn off only for scripts expecting headerless data.",
            "group": "Output",
            "advanced": True,
            "visible_when": {"format": ["csv"]},
        },
    },
}


def _coerce_excel_cell(raw: Any) -> Any:
    if raw is None:
        return None
    text = str(raw)
    stripped = text.strip()
    if stripped == "":
        return None
    try:
        iv = int(stripped)
        if str(iv) == stripped:
            return iv
    except ValueError:
        pass
    try:
        fv = float(stripped)
        if math.isfinite(fv):
            return fv
    except ValueError:
        pass
    return text


def _export_xlsx(
    src_path: Path,
    out_path: Path,
    *,
    select_columns: str,
    sheet_name: str,
) -> dict[str, Any]:
    if importlib.util.find_spec("openpyxl") is None:
        raise RuntimeError(
            "Export Table: writing .xlsx Excel files requires the optional package "
            "'openpyxl'. Install it with: pip install openpyxl"
        )
    import openpyxl

    from lynceus.processing.tabular_io import (
        iter_table_rows,
        parse_column_selection,
        table_headers_fast,
    )

    available = table_headers_fast(src_path)
    if not available:
        raise RuntimeError(
            f"Export Table: source table has no header columns ({src_path.name})"
        )
    out_cols = parse_column_selection(select_columns, available)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.xlsx")
    rows_out = 0
    try:
        wb = openpyxl.Workbook(write_only=True)
        ws = wb.create_sheet(title=(sheet_name or "Data")[:31])
        ws.append(out_cols)
        for row in iter_table_rows(src_path):
            ws.append([_coerce_excel_cell(row.get(c, "")) for c in out_cols])
            rows_out += 1
        wb.save(str(tmp))
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return {"rows_out": rows_out, "columns": out_cols}


def _export_parquet(
    src_path: Path,
    out_path: Path,
    *,
    select_columns: str,
) -> dict[str, Any]:
    if importlib.util.find_spec("pyarrow") is None:
        raise RuntimeError(
            "Export Table: writing .parquet files requires the optional package "
            "'pyarrow'. Install it with: pip install pyarrow"
        )
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lynceus.processing.tabular_io import (
        iter_table_rows,
        parse_column_selection,
        table_headers_fast,
    )

    available = table_headers_fast(src_path)
    if not available:
        raise RuntimeError(
            f"Export Table: source table has no header columns ({src_path.name})"
        )
    out_cols = parse_column_selection(select_columns, available)

    col_data: dict[str, list[str | None]] = {c: [] for c in out_cols}
    rows_out = 0
    for row in iter_table_rows(src_path):
        rows_out += 1
        for c in out_cols:
            v = row.get(c, "")
            col_data[c].append(None if (v is None or str(v) == "") else str(v))

    arrays: dict[str, list[Any]] = {}
    for c, vals in col_data.items():
        non_empty = [v for v in vals if v is not None]
        if non_empty:
            try:
                int_vals = [None if v is None else int(v) for v in vals]
                arrays[c] = int_vals
                continue
            except ValueError:
                pass
            try:
                flt_vals = [None if v is None else float(v) for v in vals]
                if all(v is None or math.isfinite(v) for v in flt_vals):
                    arrays[c] = flt_vals
                    continue
            except ValueError:
                pass
        arrays[c] = vals

    table = pa.table(arrays)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.parquet")
    try:
        pq.write_table(table, str(tmp))
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return {"rows_out": rows_out, "columns": out_cols}


def barrier_export_table(ctx: dict) -> dict:
    """Export a wired table to CSV (default), Excel (.xlsx), or Parquet (.parquet)."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import stream_export_table

    src_raw = ctx.get("table_path") or ctx.get("vector_path") or ctx.get("in0_path") or ""
    src_path = Path(src_raw) if src_raw else Path(ctx["session_dir"]) / "table.csv"
    if not src_path.is_file():
        raise RuntimeError("Export Table requires a table input wired to Table")

    fmt = str(ctx.get("format", "csv") or "csv").strip().lower()
    select_columns = str(ctx.get("select_columns", ""))

    if fmt == "csv":
        out_path = Path(scoped_file(ctx, "exported_table.csv"))
        prov_doc = provenance.build_provenance(ctx, "exported_table.csv")
        stats = stream_export_table(
            src_path,
            out_path,
            select_columns=select_columns,
            out_delimiter=str(ctx.get("delimiter", ",") or ","),
            encoding=str(ctx.get("encoding", "utf-8-sig") or "utf-8-sig"),
            include_header=bool(ctx.get("include_header", True)),
        )
    elif fmt == "xlsx":
        out_path = Path(scoped_file(ctx, "exported_table.xlsx"))
        prov_doc = provenance.build_provenance(ctx, "exported_table.xlsx")
        stats = _export_xlsx(
            src_path,
            out_path,
            select_columns=select_columns,
            sheet_name=str(ctx.get("sheet_name", "Data") or "Data"),
        )
    elif fmt == "parquet":
        out_path = Path(scoped_file(ctx, "exported_table.parquet"))
        prov_doc = provenance.build_provenance(ctx, "exported_table.parquet")
        stats = _export_parquet(
            src_path,
            out_path,
            select_columns=select_columns,
        )
    else:
        raise RuntimeError(
            f"Export Table: unsupported format {fmt!r} (expected csv, xlsx, or parquet)"
        )

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "format": fmt,
            "rows_out": stats["rows_out"],
            "columns": stats["columns"],
        },
    )
    return {
        "file": str(out_path),
        "kind": "Exported Table",
        "node": NODE_ID,
        "count": stats["rows_out"],
    }
