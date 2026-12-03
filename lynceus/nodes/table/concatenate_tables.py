# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Concatenate Tables (stack two tables into one CSV).

Barrier-only combination node (F2): merges two tables (CSV or GeoPackage)
by concatenating their rows. Columns are the union of both headers; missing
cells are empty. Geometry columns of a GeoPackage are dropped from the CSV
output. Both inputs share the generic `table` port type, so the two paths
arrive positionally as `ctx["in0_path"]` and `ctx["in1_path"]`.
"""

from __future__ import annotations

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.concatenate_tables"
NODE_NAME = "Concatenate Tables"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Concatenate Tables</b> -- Stack Rows from Two Tables<br><br>"
    "Appends all rows from <b>Table A</b> and <b>Table B</b> (CSV or GeoPackage "
    "attribute tables) into a single combined CSV spreadsheet.<br><br>"
    "<b>How it works:</b> Aligns columns with matching names automatically and "
    "keeps columns present in only one table (leaving cells empty in the other "
    "table's rows; geometry columns are omitted).<br><br>"
    "<b>Tips:</b> Ideal for stacking survey sheets from different blocks, dates, "
    "or field plots into one master dataset."
)

INPUTS = (
    PortDef(PortType.TABLE, name="Table A"),
    PortDef(PortType.TABLE, name="Table B"),
)
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_concatenate_tables",
    "input_ports": ("table", "table"),
    "output_files": {"table": "concatenated.csv"},
    "output_port": "table",
    "output_globs": ("concatenated.csv",),
    "config_schema": {
        "delimiter": {
            "type": "str",
            "default": ",",
            "label": "CSV column separator",
            "description": "Separator character used between columns in the combined CSV output.",
            "impact": "Use ',' for standard CSV, ';' for Excel locales using comma decimals, or '\\t' for tab-separated files.",
            "group": "Output",
        },
    },
}


def barrier_concatenate_tables(ctx: dict) -> dict:
    """Concatenate two tables into `concatenated.csv` under the session artifacts."""
    import csv
    from pathlib import Path

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import iter_table_rows, table_headers

    session = Path(ctx["session_dir"])
    delimiter = ctx.get("delimiter", ",")
    prov_doc = provenance.build_provenance(ctx, "concatenated.csv")
    a_path = Path(ctx.get("in0_path", str(session / "table.csv")))
    b_path = Path(ctx.get("in1_path", str(session / "rows.gpkg")))
    if not a_path.is_file() or not b_path.is_file():
        raise RuntimeError(
            "Concatenate Tables requires two tables (Table A and Table B)"
        )
    out_path = Path(scoped_file(ctx, "concatenated.csv"))

    # Concatenation stacks schemas: the header is the union of both file
    # headers (A order, then B-only columns), so header-only inputs still
    # produce a valid header row. Rows stream file by file, never
    # accumulating, so arbitrarily large tables concatenate.
    headers: list[str] = []
    seen: set[str] = set()
    for key in table_headers(a_path, delimiter) + table_headers(b_path, delimiter):
        if key not in seen:
            seen.add(key)
            headers.append(key)

    total = 0
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        if headers:
            writer = csv.DictWriter(handle, fieldnames=headers,
                                    extrasaction="ignore", delimiter=delimiter)
            writer.writeheader()
            for path in (a_path, b_path):
                for row in iter_table_rows(path, delimiter):
                    for key in row:
                        if key is not None and key not in seen:
                            seen.add(key)
                            headers.append(key)
                    writer.writerow({k: row.get(k, "") for k in headers})
                    total += 1
        else:
            handle.write("")

    provenance.write_sidecar(out_path, prov_doc, {"delimiter": delimiter})
    payload = {
        "file": str(out_path),
        "kind": "Table",
        "node": NODE_ID,
        "rows": total,
    }
    if total == 0:
        payload.setdefault("warnings", []).append(
            "Both input tables have no data rows; concatenated table is empty."
        )
    return payload