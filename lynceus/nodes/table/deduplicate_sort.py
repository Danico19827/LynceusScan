# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Deduplicate / Sort / Top-N (polymorphic VECTOR | TABLE)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.deduplicate_sort"
NODE_NAME = "Deduplicate / Sort / Top-N"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Deduplicate / Sort / Top-N</b> -- Clean Duplicates &amp; Rank Records<br><br>"
    "Removes duplicate rows (by key columns and/or normalized geometry), sorts "
    "records by one or more columns, and optionally keeps only the <b>Top-N</b> "
    "rows globally or per group (for example, the 3 tallest trees per plot).<br><br>"
    "<b>How it works:</b> Preserves feature geometries and CRS when wired to a "
    "Vector layer, or outputs a clean CSV table when wired to a Table.<br><br>"
    "<b>Tips:</b> Sort descending before deduplicating with <b>Keep first</b> to "
    "retain the highest-priority or most recent duplicate."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        accepts=(PortType.VECTOR, PortType.TABLE),
        type_var="T",
    ),
)
OUTPUTS = (PortDef(PortType.DATA, type_var="T"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_deduplicate_sort",
    "input_ports": ("data",),
    "output_files": {
        "vector": "dedup_sorted.gpkg",
        "table": "dedup_sorted_table.csv",
        "*": "dedup_sorted_table.csv",
    },
    "output_port": "table",
    "output_globs": ("dedup_sorted.gpkg", "dedup_sorted_table.csv"),
    "qml": {"dedup_sorted.gpkg": {"self_styled": True}},
    "memory_factor": 1.5,
    "config_schema": {
        "sort_by": {
            "type": "str",
            "default": "",
            "label": "Sort columns (col:asc|desc, comma-separated)",
            "description": "Ordering applied before deduplication and Top-N (e.g. 'height_m:desc, id:asc').",
            "impact": "Controls both final order and which record survives deduplication.",
            "group": "Sort",
        },
        "dedup_columns": {
            "type": "str",
            "default": "",
            "label": "Deduplicate by columns (comma-separated, blank = skip)",
            "description": "Subset of columns defining uniqueness (or '*' for exact full-row duplicates).",
            "impact": "Removes redundant rows sharing identical key values.",
            "group": "Deduplicate",
        },
        "dedup_geometry": {
            "type": "bool",
            "default": False,
            "label": "Deduplicate by normalized geometry (Vector)",
            "description": "Drop duplicate vector shapes with identical normalized geometry.",
            "impact": "Catches spatially duplicate features even if attribute IDs differ.",
            "group": "Deduplicate",
        },
        "keep": {
            "type": "str",
            "default": "first",
            "label": "Duplicate record to keep",
            "options": [
                ("Keep first match", "first"),
                ("Keep last match", "last"),
            ],
            "description": "Which matching record survives deduplication.",
            "impact": "Combine with Sort columns to retain the best or newest duplicate.",
            "group": "Deduplicate",
        },
        "top_n": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 10000000,
            "label": "Top-N rows to keep (0 = keep all)",
            "description": "Maximum rows kept (globally or inside each Group By bucket).",
            "impact": "Set e.g. 5 with Group By='plot_id' to extract top 5 records per plot.",
            "group": "Top-N",
        },
        "group_by": {
            "type": "str",
            "default": "",
            "label": "Group By columns for Top-N (optional)",
            "description": "Partition Top-N separately for each distinct group value.",
            "impact": "Ignored when Top-N is 0.",
            "group": "Top-N",
        },
    },
}


def barrier_deduplicate_sort(ctx: dict) -> dict:
    """Sort, deduplicate, and/or filter Top-N rows on Vector or Table."""
    import pandas as pd
    import pyogrio
    import shapely

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import open_csv_text

    in_raw = str(
        ctx.get("in0_path") or ctx.get("vector_path") or ctx.get("table_path") or ctx.get("data_path") or ""
    ).strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a Vector or Table input")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input file not found: {src_path}")

    in_type = str(ctx.get("in0_type") or "").strip().lower()
    is_vec = in_type == "vector" or (not in_type and src_path.suffix.lower() in {".gpkg", ".geojson", ".json", ".shp", ".fgb"})

    if is_vec:
        df = pyogrio.read_dataframe(str(src_path))
        geom_col = df.geometry.name
    else:
        with open_csv_text(src_path) as fh:
            df = pd.read_csv(fh)
        geom_col = None

    sort_raw = str(ctx.get("sort_by", "") or "").strip()
    if sort_raw and not df.empty:
        sort_cols: list[str] = []
        sort_asc: list[bool] = []
        for item in sort_raw.split(","):
            tok = item.strip()
            if not tok:
                continue
            if ":" in tok:
                col, direction = tok.split(":", 1)
                col = col.strip()
                asc = direction.strip().lower() != "desc"
            else:
                col, asc = tok, True
            if col not in df.columns:
                raise RuntimeError(f"{NODE_NAME}: unknown sort column {col!r}")
            sort_cols.append(col)
            sort_asc.append(asc)
        if sort_cols:
            df = df.sort_values(by=sort_cols, ascending=sort_asc, kind="mergesort").reset_index(drop=True)

    keep = str(ctx.get("keep", "first") or "first").strip().lower()
    if keep not in {"first", "last"}:
        keep = "first"

    dedup_raw = str(ctx.get("dedup_columns", "") or "").strip()
    if dedup_raw == "*":
        subset = [c for c in df.columns if c != geom_col]
        if subset:
            df = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    elif dedup_raw:
        cols = [c.strip() for c in dedup_raw.split(",") if c.strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"{NODE_NAME}: unknown dedup column(s): {', '.join(missing)}")
        df = df.drop_duplicates(subset=cols, keep=keep).reset_index(drop=True)

    if is_vec and bool(ctx.get("dedup_geometry", False)) and not df.empty:
        wkb_keys = [
            shapely.to_wkb(shapely.normalize(g)) if (g is not None and not g.is_empty) else b""
            for g in df[geom_col].tolist()
        ]
        df = df.assign(_lyn_geom_wkb=wkb_keys).drop_duplicates(subset=["_lyn_geom_wkb"], keep=keep).drop(columns=["_lyn_geom_wkb"]).reset_index(drop=True)

    top_n = int(ctx.get("top_n", 0) or 0)
    group_raw = [c.strip() for c in str(ctx.get("group_by", "") or "").split(",") if c.strip()]
    if top_n > 0 and not df.empty:
        if group_raw:
            missing_g = [c for c in group_raw if c not in df.columns]
            if missing_g:
                raise RuntimeError(f"{NODE_NAME}: unknown group_by column(s): {', '.join(missing_g)}")
            df = df.groupby(group_raw, dropna=False, sort=False).head(top_n).reset_index(drop=True)
        else:
            df = df.head(top_n).reset_index(drop=True)

    if is_vec:
        out_path = Path(scoped_file(ctx, "dedup_sorted.gpkg"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pyogrio.write_dataframe(df, str(out_path), driver="GPKG", layer="dedup_sorted")
        prov_doc = provenance.build_provenance(ctx, "dedup_sorted.gpkg")
        provenance.embed_gpkg_metadata(out_path, prov_doc)
    else:
        out_path = Path(scoped_file(ctx, "dedup_sorted_table.csv"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(str(out_path), index=False, encoding="utf-8-sig")
        prov_doc = provenance.build_provenance(ctx, "dedup_sorted_table.csv")

    provenance.write_sidecar(out_path, prov_doc, {"rows": len(df)})
    return {
        "file": str(out_path),
        "kind": "Vector" if is_vec else "Table",
        "node": NODE_ID,
        "rows": len(df),
    }
