# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Filter Table (streaming row predicate, compound AST filter, Vector-preserving)."""

from __future__ import annotations

import ast
import csv
import math
import re
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.filter_table"
NODE_NAME = "Filter Table"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Filter Table</b> -- Filter Rows &amp; Pick Columns<br><br>"
    "Keeps only the rows matching your condition from any CSV table or Vector "
    "layer, and optionally keeps or reorders specific columns.<br><br>"
    "<b>How it works:</b> Supports both simple single-column rules and compound "
    "boolean expressions (<code>AND</code>, <code>OR</code>, <code>NOT</code>, "
    "<code>IN (...)</code>, parentheses). Preserves feature geometries and CRS "
    "in GeoPackage format when fed a Vector layer, or streams CSV for Tables.<br><br>"
    "<b>Tips:</b> Leave <b>Compound filter expression</b> blank to use the simple "
    "Column/Rule/Value controls, or enter a compound filter such as "
    "<code>(score &gt; 10 AND species IN ('Pine', 'Oak')) OR NOT status == 'bad'</code>."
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
    "barrier_task": "barrier_filter_table",
    "input_ports": ("data",),
    "output_files": {
        "vector": "filtered.gpkg",
        "table": "filtered_table.csv",
        "*": "filtered_table.csv",
    },
    "output_port": "table",
    "output_globs": ("filtered_table.csv", "filtered.gpkg"),
    "qml": {"filtered.gpkg": {"self_styled": True}},
    "memory_factor": 1.0,
    "config_schema": {
        "column": {
            "type": "str",
            "default": "",
            "label": "Column name to test",
            "description": "Exact header name of the column checked on every row.",
            "impact": "Must match an existing column name in your input table (ignored when a compound expression is set).",
            "group": "Filter",
        },
        "operator": {
            "type": "str",
            "default": "eq",
            "label": "Filter rule",
            "options": [
                ("Equals (=)", "eq"),
                ("Not equals (!=)", "ne"),
                ("Greater than (>)", "gt"),
                ("Greater or equal (>=)", "ge"),
                ("Less than (<)", "lt"),
                ("Less or equal (<=)", "le"),
                ("Contains text", "contains"),
                ("Does not contain text", "not_contains"),
                ("Starts with", "starts_with"),
                ("Is empty", "is_empty"),
                ("Is not empty", "not_empty"),
            ],
            "option_hints": {
                "eq": "Keeps rows equal to the value (compares numbers numerically or strings cleanly).",
                "ne": "Keeps rows not equal to the value.",
                "gt": "Numeric comparison: keeps rows strictly greater than the target number.",
                "ge": "Numeric comparison: keeps rows greater than or equal to the target number.",
                "lt": "Numeric comparison: keeps rows strictly less than the target number.",
                "le": "Numeric comparison: keeps rows less than or equal to the target number.",
                "contains": "Text search: keeps rows containing the text anywhere in the cell.",
                "not_contains": "Text search: removes rows whose cell contains this text.",
                "starts_with": "Text search: keeps rows starting with the target prefix.",
                "is_empty": "Keeps rows where the cell is blank/empty.",
                "not_empty": "Drops blank cells and keeps only populated rows.",
            },
            "description": "Condition used to decide which rows pass through.",
            "impact": "Numeric operators (<, <=, >, >=) evaluate finite numbers and skip non-numeric cells.",
            "group": "Filter",
        },
        "value": {
            "type": "str",
            "default": "",
            "label": "Comparison value",
            "description": "Number or text value compared against each row.",
            "impact": "Determines which rows match the chosen rule and continue downstream.",
            "group": "Filter",
            "visible_when": {
                "operator": [
                    "eq",
                    "ne",
                    "gt",
                    "ge",
                    "lt",
                    "le",
                    "contains",
                    "not_contains",
                    "starts_with",
                ]
            },
        },
        "expression": {
            "type": "str",
            "default": "",
            "label": "Compound filter expression (optional)",
            "description": (
                "Optional safe boolean filter supporting AND, OR, NOT, IN (...), "
                "parentheses, and comparisons (e.g. \"(score > 10 AND label IN "
                "('Alpha', 'Delta')) OR NOT score == 5\"). Overrides the simple rule when set."
            ),
            "impact": "Evaluated via an allowlisted AST parser with no arbitrary code execution.",
            "group": "Filter",
        },
        "case_sensitive": {
            "type": "bool",
            "default": False,
            "label": "Match uppercase/lowercase strictly",
            "description": "Distinguish uppercase and lowercase letters during text comparisons.",
            "impact": "Leave off so 'Pine' matches 'pine'; turn on only when exact capitalization matters.",
            "group": "Filter",
            "visible_when": {
                "operator": ["eq", "ne", "contains", "not_contains", "starts_with"]
            },
        },
        "select_columns": {
            "type": "str",
            "default": "",
            "label": "Columns to keep (blank = all)",
            "description": "Optional comma-separated column names to keep in order (for example: plot_id,mean_h,species).",
            "impact": "Drops extra columns cleanly from the output without altering the original file.",
            "group": "Output",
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
                "\t": "Tab-separated columns (TSV) compatible with text and spreadsheet imports.",
            },
            "description": "Separator character used when reading and writing CSV files.",
            "impact": "Set to match your CSV file format (GeoPackage/Vector inputs ignore this setting).",
            "group": "Output",
        },
    },
}

_VECTOR_SUFFIXES = frozenset({".gpkg", ".geojson", ".json", ".shp", ".fgb"})
_STRING_OR_CODE_RE = re.compile(r"""('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")""")
_KW_RE = re.compile(r"\b(AND|OR|NOT|IN|NULL)\b", re.IGNORECASE)
_SINGLE_EQ_RE = re.compile(r"(?<![!<>=])=(?!=)")

_ALLOWED_CMP = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)
_ALLOWED_BIN = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)
_ALLOWED_UNARY = (ast.Not, ast.UAdd, ast.USub)
_ALLOWED_BOOL = (ast.And, ast.Or)


def _normalize_filter_expression(expr: str) -> str:
    """Translate SQL-like boolean keywords outside quoted strings to Python AST syntax."""
    parts = _STRING_OR_CODE_RE.split(expr)
    out: list[str] = []
    for idx, chunk in enumerate(parts):
        if idx % 2 == 1:
            # Inside string literal: preserve verbatim.
            out.append(chunk)
            continue
        c = chunk.replace("<>", "!=")
        c = re.sub(r"\bIS\s+NOT\s+(?:NULL|EMPTY)\b", "!= None", c, flags=re.IGNORECASE)
        c = re.sub(r"\bIS\s+(?:NULL|EMPTY)\b", "== None", c, flags=re.IGNORECASE)
        c = _KW_RE.sub(
            lambda m: "None" if m.group(1).upper() == "NULL" else m.group(1).lower(),
            c,
        )
        c = _SINGLE_EQ_RE.sub("==", c)
        out.append(c)
    return "".join(out)


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    text = str(val).strip()
    if not text:
        return None
    try:
        fv = float(text)
    except (ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


def _validate_filter_ast(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Expression,
                ast.Load,
                ast.Tuple,
                ast.List,
                ast.Set,
                ast.operator,
                ast.unaryop,
                ast.boolop,
                ast.cmpop,
            ),
        ):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool, type(None))):
                raise RuntimeError(
                    f"Filter Table: unsupported literal type {type(node.value).__name__}"
                )
            continue
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise RuntimeError(
                    f"Filter Table: disallowed identifier {node.id!r}"
                )
            names.add(node.id)
            continue
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOL):
                raise RuntimeError(
                    f"Filter Table: disallowed boolean op {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARY):
                raise RuntimeError(
                    f"Filter Table: disallowed unary op {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BIN):
                raise RuntimeError(
                    f"Filter Table: disallowed binary op {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMP):
                    raise RuntimeError(
                        f"Filter Table: disallowed comparison {type(op).__name__}"
                    )
            continue
        raise RuntimeError(
            f"Filter Table: disallowed syntax in filter expression ({type(node).__name__})"
        )
    return names


def _compare_values(
    op: ast.cmpop, left: Any, right: Any, *, case_sensitive: bool
) -> bool:
    if isinstance(op, (ast.In, ast.NotIn)):
        if not isinstance(right, (tuple, list, set, frozenset, str)):
            return False
        if isinstance(right, str):
            ls = "" if left is None else str(left)
            hit = (ls in right) if case_sensitive else (ls.lower() in right.lower())
            return (not hit) if isinstance(op, ast.NotIn) else hit
        lnum = _to_finite_float(left)
        lcmp = (
            "" if left is None else (str(left) if case_sensitive else str(left).lower())
        )
        hit = False
        for item in right:
            inum = _to_finite_float(item)
            if lnum is not None and inum is not None:
                if lnum == inum:
                    hit = True
                    break
            elif left is None and item is None:
                hit = True
                break
            elif left is not None and item is not None:
                icmp = str(item) if case_sensitive else str(item).lower()
                if lcmp == icmp:
                    hit = True
                    break
        return (not hit) if isinstance(op, ast.NotIn) else hit

    if left is None or right is None:
        l_empty = left is None or (isinstance(left, str) and left.strip() == "")
        r_empty = right is None or (isinstance(right, str) and right.strip() == "")
        if isinstance(op, ast.Eq):
            return l_empty and r_empty
        if isinstance(op, ast.NotEq):
            return not (l_empty and r_empty)
        return False

    lnum = _to_finite_float(left)
    rnum = _to_finite_float(right)
    if lnum is not None and rnum is not None:
        if isinstance(op, ast.Eq):
            return lnum == rnum
        if isinstance(op, ast.NotEq):
            return lnum != rnum
        if isinstance(op, ast.Lt):
            return lnum < rnum
        if isinstance(op, ast.LtE):
            return lnum <= rnum
        if isinstance(op, ast.Gt):
            return lnum > rnum
        if isinstance(op, ast.GtE):
            return lnum >= rnum
        return False

    # If one side is an explicit number and the other is non-numeric text,
    # ordering comparisons must be False cleanly (same as simple numeric filter).
    if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and (
        isinstance(left, (int, float)) or isinstance(right, (int, float))
    ):
        return False

    lstr = str(left) if case_sensitive else str(left).lower()
    rstr = str(right) if case_sensitive else str(right).lower()
    if isinstance(op, ast.Eq):
        return lstr == rstr
    if isinstance(op, ast.NotEq):
        return lstr != rstr
    if isinstance(op, ast.Lt):
        return lstr < rstr
    if isinstance(op, ast.LtE):
        return lstr <= rstr
    if isinstance(op, ast.Gt):
        return lstr > rstr
    if isinstance(op, ast.GtE):
        return lstr >= rstr
    return False


def _eval_filter_node(
    node: ast.AST, row: dict[str, Any], *, case_sensitive: bool
) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_filter_node(node.body, row, case_sensitive=case_sensitive)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        raw = row.get(node.id)
        if raw is None:
            return None
        if isinstance(raw, float) and not math.isfinite(raw):
            return None
        if isinstance(raw, str) and raw.strip() == "":
            return None
        return raw
    if isinstance(node, ast.Tuple):
        return tuple(
            _eval_filter_node(e, row, case_sensitive=case_sensitive) for e in node.elts
        )
    if isinstance(node, ast.List):
        return [
            _eval_filter_node(e, row, case_sensitive=case_sensitive) for e in node.elts
        ]
    if isinstance(node, ast.Set):
        return {
            _eval_filter_node(e, row, case_sensitive=case_sensitive) for e in node.elts
        }
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for v in node.values:
                if not bool(_eval_filter_node(v, row, case_sensitive=case_sensitive)):
                    return False
            return True
        for v in node.values:
            if bool(_eval_filter_node(v, row, case_sensitive=case_sensitive)):
                return True
        return False
    if isinstance(node, ast.UnaryOp):
        val = _eval_filter_node(node.operand, row, case_sensitive=case_sensitive)
        if isinstance(node.op, ast.Not):
            return not bool(val)
        num = _to_finite_float(val)
        if num is None:
            return None
        return +num if isinstance(node.op, ast.UAdd) else -num
    if isinstance(node, ast.BinOp):
        lnum = _to_finite_float(
            _eval_filter_node(node.left, row, case_sensitive=case_sensitive)
        )
        rnum = _to_finite_float(
            _eval_filter_node(node.right, row, case_sensitive=case_sensitive)
        )
        if lnum is None or rnum is None:
            return None
        if isinstance(node.op, ast.Add):
            return lnum + rnum
        if isinstance(node.op, ast.Sub):
            return lnum - rnum
        if isinstance(node.op, ast.Mult):
            return lnum * rnum
        if isinstance(node.op, ast.Div):
            return None if rnum == 0.0 else lnum / rnum
        if isinstance(node.op, ast.Mod):
            return None if rnum == 0.0 else lnum % rnum
        return None
    if isinstance(node, ast.Compare):
        left = _eval_filter_node(node.left, row, case_sensitive=case_sensitive)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval_filter_node(comp, row, case_sensitive=case_sensitive)
            if not _compare_values(op, left, right, case_sensitive=case_sensitive):
                return False
            left = right
        return True
    raise RuntimeError(f"Filter Table: unsupported node {type(node).__name__}")


def compile_filter_expression(
    expression: str,
    available_columns: list[str] | tuple[str, ...],
    *,
    case_sensitive: bool = False,
):
    """Compile a compound filter expression into a fast safe row predicate."""
    normalized = _normalize_filter_expression(str(expression or "").strip())
    if not normalized:
        raise RuntimeError("Filter Table: compound expression cannot be empty")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise RuntimeError(
            f"Filter Table: invalid compound expression syntax: {exc.msg}"
        ) from exc
    refs = _validate_filter_ast(tree)
    avail = set(available_columns)
    missing = sorted(c for c in refs if c not in avail)
    if missing:
        raise RuntimeError(
            f"Filter Table: unknown column(s) in expression: {', '.join(missing)}. "
            f"Available columns: {', '.join(available_columns) or '(none)'}"
        )

    def _pred(row: dict[str, Any]) -> bool:
        return bool(_eval_filter_node(tree, row, case_sensitive=case_sensitive))

    return _pred


def _has_spatial_geometry(path: Path) -> bool:
    if path.suffix.lower() not in _VECTOR_SUFFIXES:
        return False
    try:
        import pyogrio

        layers = pyogrio.list_layers(str(path))
        return any(row[1] not in (None, "", "None") for row in layers)
    except Exception:
        return False


def _is_vector_input(ctx: dict, src_path: Path) -> bool:
    in_type = str(ctx.get("in0_type") or "").strip().lower()
    if in_type == PortType.VECTOR.value:
        return True
    if in_type == PortType.TABLE.value:
        return False
    return _has_spatial_geometry(src_path)


def _filter_vector(ctx: dict, src_path: Path) -> dict[str, Any]:
    """Filter a vector layer preserving geometry and CRS into filtered.gpkg."""
    import pyogrio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import (
        _build_filter_predicate,
        parse_column_selection,
    )

    raw_layers = pyogrio.list_layers(str(src_path))
    geom_layers = [str(r[0]) for r in raw_layers if r[1] not in (None, "", "None")]
    layer_name = geom_layers[0] if geom_layers else "filtered"

    gdf = pyogrio.read_dataframe(str(src_path), layer=layer_name)
    geom_col = gdf.geometry.name
    attr_cols = [c for c in gdf.columns if c != geom_col]

    expression = str(ctx.get("expression", "") or "").strip()
    case_sensitive = bool(ctx.get("case_sensitive", False))
    select_columns = str(ctx.get("select_columns", "") or "")
    out_attr_cols = parse_column_selection(select_columns, attr_cols)

    rows_in = len(gdf)
    if expression:
        row_pred = compile_filter_expression(
            expression, attr_cols, case_sensitive=case_sensitive
        )
        mask = [
            row_pred(rec) for rec in gdf[attr_cols].to_dict(orient="records")
        ]
    else:
        col_name = str(ctx.get("column", "") or "").strip()
        if not col_name or col_name not in attr_cols:
            raise RuntimeError(
                f"Filter Table: column {col_name!r} not found in {src_path.name}. "
                f"Available columns: {', '.join(attr_cols)}"
            )
        cell_pred = _build_filter_predicate(
            str(ctx.get("operator", "eq")),
            str(ctx.get("value", "")),
            case_sensitive,
        )
        mask = [
            cell_pred("" if val is None or (isinstance(val, float) and math.isnan(val)) else str(val))
            for val in gdf[col_name].tolist()
        ]

    filtered = gdf.loc[mask, [*out_attr_cols, geom_col]].copy()
    filtered = filtered.set_geometry(geom_col)
    if gdf.crs is not None:
        filtered = filtered.set_crs(gdf.crs, allow_override=True)

    out_path = Path(scoped_file(ctx, "filtered.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.gpkg")
    try:
        pyogrio.write_dataframe(filtered, str(tmp), driver="GPKG", layer=layer_name)
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    src_qml = src_path.with_suffix(".qml")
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
            "rows_in": rows_in,
            "rows_out": len(filtered),
            "columns": out_attr_cols,
        },
    )
    return {
        "file": str(out_path),
        "kind": "Filtered Vector",
        "node": NODE_ID,
        "count": len(filtered),
    }


def barrier_filter_table(ctx: dict) -> dict:
    """Filter a wired Table or Vector input using simple or compound rules."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import (
        iter_table_rows,
        parse_column_selection,
        stream_filter_table,
        table_headers_fast,
    )

    src_raw = (
        ctx.get("table_path")
        or ctx.get("vector_path")
        or ctx.get("data_path")
        or ctx.get("in0_path")
        or ""
    )
    src_path = Path(src_raw) if src_raw else Path(ctx["session_dir"]) / "table.csv"
    if not src_path.is_file():
        raise RuntimeError("Filter Table requires a table input wired to Table")

    if _is_vector_input(ctx, src_path):
        return _filter_vector(ctx, src_path)

    out_path = Path(scoped_file(ctx, "filtered_table.csv"))
    delimiter = str(ctx.get("delimiter", ",") or ",")
    prov_doc = provenance.build_provenance(ctx, "filtered_table.csv")
    expression = str(ctx.get("expression", "") or "").strip()

    if not expression:
        stats = stream_filter_table(
            src_path,
            out_path,
            column=str(ctx.get("column", "")),
            operator=str(ctx.get("operator", "eq")),
            value=str(ctx.get("value", "")),
            select_columns=str(ctx.get("select_columns", "")),
            case_sensitive=bool(ctx.get("case_sensitive", False)),
            delimiter=delimiter,
            out_delimiter=delimiter,
        )
    else:
        available = table_headers_fast(src_path, delimiter=delimiter)
        if not available:
            raise RuntimeError(
                f"Filter Table: source table has no header columns ({src_path.name})"
            )
        out_cols = parse_column_selection(
            str(ctx.get("select_columns", "")), available
        )
        row_pred = compile_filter_expression(
            expression,
            available,
            case_sensitive=bool(ctx.get("case_sensitive", False)),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        rows_in = 0
        rows_out = 0
        try:
            with tmp.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, delimiter=delimiter)
                writer.writerow(out_cols)
                for row in iter_table_rows(src_path, delimiter=delimiter):
                    rows_in += 1
                    if row_pred(row):
                        writer.writerow([row.get(c, "") for c in out_cols])
                        rows_out += 1
            tmp.replace(out_path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        stats = {"rows_in": rows_in, "rows_out": rows_out, "columns": out_cols}

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "rows_in": stats["rows_in"],
            "rows_out": stats["rows_out"],
            "columns": stats["columns"],
        },
    )
    return {
        "file": str(out_path),
        "kind": "Filtered Table",
        "node": NODE_ID,
        "count": stats["rows_out"],
    }
