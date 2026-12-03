# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Schema Mapper (rename, cast types, reorder, drop, defaults; polymorphic VECTOR | TABLE)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.schema_mapper"
NODE_NAME = "Schema Mapper"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Schema Mapper</b> -- Rename, Cast, Reorder &amp; Clean Attributes<br><br>"
    "Transforms the attribute schema of any <b>Table</b> or <b>Vector</b> layer "
    "without losing geometries or CRS: rename fields, cast types "
    "(<code>int</code>/<code>float</code>/<code>str</code>/<code>bool</code>), "
    "fill missing values with defaults, keep/reorder specific columns, or drop "
    "unwanted columns.<br><br>"
    "<b>How it works:</b> Reads <code>old:new</code> rename rules and <code>col:dtype</code> "
    "casts declaratively, preserves GeoPackage geometries when fed a Vector layer, "
    "and writes CSV when fed a Table.<br><br>"
    "<b>Tips:</b> Ideal before <i>Join Tables</i>, <i>Export Vector</i> (especially "
    "10-char Shapefile limits), or client database loads."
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
    "barrier_task": "barrier_schema_mapper",
    "input_ports": ("data",),
    "output_files": {
        "vector": "mapped.gpkg",
        "table": "mapped_table.csv",
        "*": "mapped_table.csv",
    },
    "output_port": "table",
    "output_globs": ("mapped.gpkg", "mapped_table.csv"),
    "qml": {"mapped.gpkg": {"self_styled": True}},
    "memory_factor": 1.5,
    "config_schema": {
        "rename_map": {
            "type": "str",
            "default": "",
            "label": "Rename columns (old:new, comma-separated)",
            "description": "Mapping rules such as 'old_col:new_col, z_mean:mean_height'.",
            "impact": "Renames matching columns before keeping/dropping/casting.",
            "group": "Schema",
        },
        "cast_map": {
            "type": "str",
            "default": "",
            "label": "Cast types (col:int|float|str|bool)",
            "description": "Type conversions such as 'plot_id:int, area_ha:float, name:str'.",
            "impact": "Coerces column types cleanly for downstream exports and SQL.",
            "group": "Schema",
        },
        "default_values": {
            "type": "str",
            "default": "",
            "label": "Fill null defaults (col=value, comma-separated)",
            "description": "Fallback values written wherever a cell is empty/NaN (e.g. 'species=Unknown, count=0').",
            "impact": "Eliminates missing values prior to reporting.",
            "group": "Schema",
        },
        "keep_columns": {
            "type": "str",
            "default": "",
            "label": "Keep & reorder columns (blank = all)",
            "description": "Comma-separated output column order (applied after rename_map).",
            "impact": "Drops unlisted columns and reorders the rest.",
            "group": "Columns",
        },
        "drop_columns": {
            "type": "str",
            "default": "",
            "label": "Drop columns (comma-separated)",
            "description": "Columns to remove from the output schema.",
            "impact": "Removes intermediate helper columns.",
            "group": "Columns",
        },
        "strict_schema": {
            "type": "bool",
            "default": False,
            "label": "Fail if expected columns are missing",
            "description": "Raise an error when a column referenced in rename_map or keep_columns does not exist.",
            "impact": "Acts as a strict contract check in automated pipelines.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _parse_kv_pairs(raw: str, sep: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in str(raw or "").split(","):
        tok = item.strip()
        if not tok:
            continue
        if sep not in tok:
            raise RuntimeError(f"{NODE_NAME}: invalid mapping rule {tok!r}; expected 'key{sep}val'")
        k, v = tok.split(sep, 1)
        out.append((k.strip(), v.strip()))
    return out


def barrier_schema_mapper(ctx: dict) -> dict:
    """Rename, cast, fill defaults, reorder, and drop columns on Vector or Table."""
    import pandas as pd
    import pyogrio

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
    strict = bool(ctx.get("strict_schema", False))

    if is_vec:
        df = pyogrio.read_dataframe(str(src_path))
        geom_col = df.geometry.name
    else:
        with open_csv_text(src_path) as fh:
            df = pd.read_csv(fh)
        geom_col = None

    renames = dict(_parse_kv_pairs(str(ctx.get("rename_map", "") or ""), ":"))
    if strict:
        missing_r = [k for k in renames if k not in df.columns]
        if missing_r:
            raise RuntimeError(f"{NODE_NAME}: missing rename source column(s): {', '.join(missing_r)}")
    valid_renames = {k: v for k, v in renames.items() if k in df.columns and k != geom_col}
    if valid_renames:
        df = df.rename(columns=valid_renames)

    for col, val in _parse_kv_pairs(str(ctx.get("default_values", "") or ""), "="):
        if col not in df.columns or col == geom_col:
            if strict and col not in df.columns:
                raise RuntimeError(f"{NODE_NAME}: missing column {col!r} in default_values")
            continue
        series = df[col]
        blank_mask = series.isna() | (series.astype(str).str.strip() == "")
        df.loc[blank_mask, col] = val

    for col, dtype_name in _parse_kv_pairs(str(ctx.get("cast_map", "") or ""), ":"):
        if col not in df.columns or col == geom_col:
            if strict and col not in df.columns:
                raise RuntimeError(f"{NODE_NAME}: missing column {col!r} in cast_map")
            continue
        dt = dtype_name.lower()
        if dt in {"float", "float64"}:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        elif dt in {"int", "int64"}:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        elif dt in {"str", "string"}:
            df[col] = df[col].fillna("").astype(str)
        elif dt in {"bool", "boolean"}:
            df[col] = df[col].astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y", "si", "sí"})
        else:
            raise RuntimeError(f"{NODE_NAME}: unsupported cast target {dtype_name!r}")

    drop_cols = [c.strip() for c in str(ctx.get("drop_columns", "") or "").split(",") if c.strip() and c.strip() != geom_col]
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    keep_cols = [c.strip() for c in str(ctx.get("keep_columns", "") or "").split(",") if c.strip()]
    if keep_cols:
        if strict:
            missing_k = [c for c in keep_cols if c not in df.columns]
            if missing_k:
                raise RuntimeError(f"{NODE_NAME}: missing keep_columns: {', '.join(missing_k)}")
        ordered = [c for c in keep_cols if c in df.columns and c != geom_col]
        if geom_col and geom_col in df.columns:
            ordered.append(geom_col)
        df = df[ordered].copy()

    if is_vec:
        out_path = Path(scoped_file(ctx, "mapped.gpkg"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pyogrio.write_dataframe(df, str(out_path), driver="GPKG", layer="mapped")
        prov_doc = provenance.build_provenance(ctx, "mapped.gpkg")
        provenance.embed_gpkg_metadata(out_path, prov_doc)
    else:
        out_path = Path(scoped_file(ctx, "mapped_table.csv"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(str(out_path), index=False, encoding="utf-8-sig")
        prov_doc = provenance.build_provenance(ctx, "mapped_table.csv")

    provenance.write_sidecar(out_path, prov_doc, {"rows": len(df), "columns": len(df.columns)})
    return {
        "file": str(out_path),
        "kind": "Vector" if is_vec else "Table",
        "node": NODE_ID,
        "rows": len(df),
    }
