# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node - Input Table (import CSV, Excel .xlsx, or Parquet .parquet tables)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

from lynceus.nodes._product_input import barrier_input_file
from lynceus.nodes.ports import PortType
from lynceus.nodes.table._input_targets import INPUT_TARGETS

NODE_ID = "lynceus.nodes.table.input_table"
NODE_NAME = "Input Table"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>Input Table</b> -- Import a CSV, Excel, or Parquet Table<br><br>"
    "Loads an existing tabular dataset from disk (<code>.csv</code>, "
    "<code>.xlsx</code>, or <code>.parquet</code>: field inventories, plot data, "
    "species lookup tables, or external measurements) into your workflow.<br><br>"
    "<b>How it works:</b> Validates readable headers and rows and stages the "
    "table into the session so downstream nodes can filter, group, join, or "
    "combine it seamlessly.<br><br>"
    "<b>Tips:</b> Click the Browse button on the node to choose a "
    "<code>.csv</code>, <code>.xlsx</code>, or <code>.parquet</code> file, then "
    "wire it into <i>Filter Table</i>, <i>Group By</i>, or <i>Join Tables</i>."
)

INPUTS = ()
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_input_table",
    "output_port": "table",
    "output_globs": ("*/table.csv",),
    "input_file_key": "file_path",
    "session_file": "table.csv",
    "config_schema": {
        "sheet_name": {
            "type": "str",
            "default": "",
            "label": "Excel sheet name (blank = first sheet)",
            "description": "Worksheet name to read when importing an .xlsx Excel workbook.",
            "impact": "Ignored for CSV and Parquet inputs; raises an error if the named sheet does not exist.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _import_xlsx_to_csv(src: Path, dst: Path, sheet_name: str) -> dict:
    """Stream an Excel .xlsx sheet into canonical UTF-8 CSV via openpyxl."""
    if importlib.util.find_spec("openpyxl") is None:
        raise RuntimeError(
            "Input Table: reading .xlsx Excel files requires the optional package "
            "'openpyxl'. Install it with: pip install openpyxl"
        )
    import openpyxl

    wb = openpyxl.load_workbook(str(src), read_only=True, data_only=True)
    try:
        if sheet_name:
            if sheet_name not in wb.sheetnames:
                avail = ", ".join(wb.sheetnames)
                raise RuntimeError(
                    f"Input Table: Excel sheet {sheet_name!r} not found in {src.name}. "
                    f"Available sheets: {avail}"
                )
            ws = wb[sheet_name]
            chosen_sheet = sheet_name
        else:
            ws = wb.active
            chosen_sheet = ws.title if ws is not None else ""

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        rows_out = 0
        headers: list[str] = []
        try:
            with tmp.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                row_iter = ws.iter_rows(values_only=True)
                raw_header = next(row_iter, None)
                if raw_header is not None:
                    headers = [
                        "" if h is None else str(h) for h in raw_header
                    ]
                    writer.writerow(headers)
                    for r in row_iter:
                        vals = ["" if v is None else str(v) for v in r]
                        if not any(vals):
                            continue
                        writer.writerow(vals)
                        rows_out += 1
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    finally:
        wb.close()

    return {
        "rows_out": rows_out,
        "columns": headers,
        "sheet": chosen_sheet,
    }


def _import_parquet_to_csv(src: Path, dst: Path) -> dict:
    """Load a Parquet table via pyarrow and stage it as canonical UTF-8 CSV."""
    if importlib.util.find_spec("pyarrow") is None:
        raise RuntimeError(
            "Input Table: reading .parquet files requires the optional package "
            "'pyarrow'. Install it with: pip install pyarrow"
        )
    import pyarrow.parquet as pq

    table = pq.read_table(str(src))
    headers = list(table.column_names)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    rows_out = 0
    try:
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            for batch in table.to_batches():
                cols = [col.to_pylist() for col in batch.columns]
                for row_vals in zip(*cols, strict=True):
                    writer.writerow(["" if v is None else str(v) for v in row_vals])
                    rows_out += 1
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return {"rows_out": rows_out, "columns": headers}


def barrier_input_table(ctx: dict) -> dict:
    """Import an existing CSV, Excel (.xlsx), or Parquet (.parquet) table."""
    src_raw = ctx.get("file_path", "") or ""
    src = Path(src_raw)
    suffix = src.suffix.lower()

    if suffix in (".xlsx", ".xlsm", ".parquet"):
        from lynceus.nodes._paths import node_dir_name
        from lynceus.processing import provenance

        if not src_raw or not src.is_file():
            raise RuntimeError(
                f"{NODE_NAME}: file not found: {src_raw or '(none selected)'}"
            )

        session = Path(ctx["session_dir"])
        dst = session / node_dir_name(ctx) / "table.csv"
        if suffix == ".parquet":
            stats = _import_parquet_to_csv(src, dst)
            source_fmt = "parquet"
        else:
            stats = _import_xlsx_to_csv(
                src, dst, str(ctx.get("sheet_name", "") or "").strip()
            )
            source_fmt = "xlsx"

        prov_doc = provenance.build_provenance(ctx, str(dst.name))
        provenance.write_sidecar(
            dst,
            prov_doc,
            {
                "source_file": str(src),
                "source_format": source_fmt,
                "rows": stats["rows_out"],
                "columns": stats["columns"],
            },
        )
        return {
            "file": str(dst),
            "kind": "Table",
            "node": NODE_ID,
            "source_file": str(src),
            "count": stats["rows_out"],
        }

    return barrier_input_file(ctx, INPUT_TARGETS[NODE_ID])
