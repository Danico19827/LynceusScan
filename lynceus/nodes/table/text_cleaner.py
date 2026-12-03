# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Text & Regex Cleaner (polymorphic VECTOR | TABLE)."""

from __future__ import annotations

from pathlib import Path
import re
import unicodedata

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.text_cleaner"
NODE_NAME = "Text & Regex Cleaner"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Text &amp; Regex Cleaner</b> -- Clean Codes, Labels &amp; Strings<br><br>"
    "Standardizes messy text columns across any <b>Table</b> or <b>Vector</b> "
    "layer: trim whitespace, normalize case, strip accents, apply regex find/replace "
    "or capture extraction, split composite codes into new columns, or zero-pad IDs.<br><br>"
    "<b>How it works:</b> Applies declarative text rules safely without writing Python, "
    "preserving GeoPackage geometries and CRS when wired to Vector.<br><br>"
    "<b>Tips:</b> Normalize parcel IDs or species names before <i>Join Tables</i> or "
    "<i>Group By</i> to eliminate silent mismatches."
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
    "barrier_task": "barrier_text_cleaner",
    "input_ports": ("data",),
    "output_files": {
        "vector": "text_cleaned.gpkg",
        "table": "text_cleaned_table.csv",
        "*": "text_cleaned_table.csv",
    },
    "output_port": "table",
    "output_globs": ("text_cleaned.gpkg", "text_cleaned_table.csv"),
    "qml": {"text_cleaned.gpkg": {"self_styled": True}},
    "memory_factor": 1.5,
    "config_schema": {
        "columns": {
            "type": "str",
            "default": "",
            "label": "Target text columns (comma-separated)",
            "description": "Columns to clean (required).",
            "impact": "Every listed column receives the configured text normalization rules.",
            "group": "Target",
        },
        "trim": {
            "type": "bool",
            "default": True,
            "label": "Trim leading/trailing whitespace & collapse spaces",
            "description": "Strip outer whitespace and collapse repeated internal spaces.",
            "impact": "Fixes invisible trailing spaces that break joins.",
            "group": "Normalize",
        },
        "case_mode": {
            "type": "str",
            "default": "none",
            "label": "Case transform",
            "options": [
                ("Keep original case", "none"),
                ("lowercase", "lower"),
                ("UPPERCASE", "upper"),
                ("Title Case", "title"),
            ],
            "description": "Letter casing rule applied to target columns.",
            "impact": "Standardizes inconsistent capitalization.",
            "group": "Normalize",
        },
        "strip_accents": {
            "type": "bool",
            "default": False,
            "label": "Remove diacritics / accents (NFKD -> ASCII)",
            "description": "Convert accented letters (á, ñ, ü) to plain base characters.",
            "impact": "Helpful for ASCII codes and cross-system joins.",
            "group": "Normalize",
        },
        "regex_pattern": {
            "type": "str",
            "default": "",
            "label": "Regex pattern (optional)",
            "description": "Regular expression for replacement or group extraction.",
            "impact": "Leave blank to skip regex processing.",
            "group": "Regex",
        },
        "regex_mode": {
            "type": "str",
            "default": "replace",
            "label": "Regex action",
            "options": [
                ("Replace matches", "replace"),
                ("Extract first match/group to new column", "extract"),
            ],
            "description": "Replace matches inside target columns or extract into '<col>_extract'.",
            "impact": "Extract preserves original column and appends '<col>_extract'.",
            "group": "Regex",
        },
        "regex_replace": {
            "type": "str",
            "default": "",
            "label": "Regex replacement text",
            "description": "Replacement string when Regex action is Replace.",
            "impact": "Used as replacement in re.sub.",
            "group": "Regex",
            "visible_when": {"regex_mode": "replace"},
        },
        "split_delimiter": {
            "type": "str",
            "default": "",
            "label": "Split delimiter (optional)",
            "description": "Optional delimiter to split target column into '<col>_1', '<col>_2', ...",
            "impact": "Splits composite IDs like 'A-102' into two columns.",
            "group": "Split & Pad",
        },
        "pad_zeros": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 64,
            "label": "Zero-pad width (0 = disabled)",
            "description": "Left-pad strings with '0' up to this character width (zfill).",
            "impact": "Standardizes cadastral or plot IDs like '42' -> '00042'.",
            "group": "Split & Pad",
        },
    },
}


def _strip_accents_str(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def barrier_text_cleaner(ctx: dict) -> dict:
    """Clean, normalize, regex-transform, split, or zero-pad text columns."""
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

    cols = [c.strip() for c in str(ctx.get("columns", "") or "").split(",") if c.strip()]
    if not cols:
        raise RuntimeError(f"{NODE_NAME}: specify at least one column in 'columns'")

    in_type = str(ctx.get("in0_type") or "").strip().lower()
    is_vec = in_type == "vector" or (not in_type and src_path.suffix.lower() in {".gpkg", ".geojson", ".json", ".shp", ".fgb"})

    if is_vec:
        df = pyogrio.read_dataframe(str(src_path))
        geom_col = df.geometry.name
    else:
        with open_csv_text(src_path) as fh:
            df = pd.read_csv(fh)
        geom_col = None

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{NODE_NAME}: unknown column(s): {', '.join(missing)}")

    do_trim = bool(ctx.get("trim", True))
    case_mode = str(ctx.get("case_mode", "none") or "none").strip().lower()
    do_accents = bool(ctx.get("strip_accents", False))
    pattern_s = str(ctx.get("regex_pattern", "") or "")
    regex_mode = str(ctx.get("regex_mode", "replace") or "replace").strip().lower()
    repl_s = str(ctx.get("regex_replace", "") or "")
    split_delim = str(ctx.get("split_delimiter", "") or "")
    pad_zeros = int(ctx.get("pad_zeros", 0) or 0)
    compiled = re.compile(pattern_s) if pattern_s else None

    for col in cols:
        if col == geom_col:
            continue
        vals = df[col].fillna("").astype(str).tolist()
        cleaned: list[str] = []
        extracted: list[str] = []
        for s in vals:
            if do_trim:
                s = " ".join(s.split())
            if do_accents:
                s = _strip_accents_str(s)
            if case_mode == "lower":
                s = s.lower()
            elif case_mode == "upper":
                s = s.upper()
            elif case_mode == "title":
                s = s.title()
            if compiled is not None:
                if regex_mode == "extract":
                    m = compiled.search(s)
                    extracted.append(m.group(1) if (m and m.lastindex) else (m.group(0) if m else ""))
                else:
                    s = compiled.sub(repl_s, s)
            if pad_zeros > 0 and s:
                s = s.zfill(pad_zeros)
            cleaned.append(s)

        df[col] = cleaned
        if compiled is not None and regex_mode == "extract":
            df[f"{col}_extract"] = extracted
        if split_delim:
            parts_list = [s.split(split_delim) for s in cleaned]
            max_parts = max((len(p) for p in parts_list), default=0)
            for idx in range(max_parts):
                df[f"{col}_{idx + 1}"] = [p[idx] if idx < len(p) else "" for p in parts_list]

    if is_vec:
        out_path = Path(scoped_file(ctx, "text_cleaned.gpkg"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pyogrio.write_dataframe(df, str(out_path), driver="GPKG", layer="text_cleaned")
        prov_doc = provenance.build_provenance(ctx, "text_cleaned.gpkg")
        provenance.embed_gpkg_metadata(out_path, prov_doc)
    else:
        out_path = Path(scoped_file(ctx, "text_cleaned_table.csv"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(str(out_path), index=False, encoding="utf-8-sig")
        prov_doc = provenance.build_provenance(ctx, "text_cleaned_table.csv")

    provenance.write_sidecar(out_path, prov_doc, {"columns": cols, "rows": len(df)})
    return {
        "file": str(out_path),
        "kind": "Vector" if is_vec else "Table",
        "node": NODE_ID,
        "rows": len(df),
    }
