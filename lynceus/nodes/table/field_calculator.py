# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Field Calculator & Geometry Attributes (polymorphic VECTOR | TABLE)."""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.table.field_calculator"
NODE_NAME = "Field Calculator & Geometry Attributes"
NODE_CATEGORY = "Table"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Field Calculator &amp; Geometry Attributes</b> -- Compute New Columns &amp; "
    "Geometry Metrics<br><br>"
    "Creates or updates an attribute column using a safe math/logic expression over "
    "existing fields, and optionally calculates feature geometry metrics "
    "(<code>area_m2</code>, <code>area_ha</code>, <code>perimeter_m</code>, "
    "<code>length_m</code>, <code>centroid_x</code>, <code>centroid_y</code>) "
    "when wired to a Vector layer.<br><br>"
    "<b>How it works:</b> Evaluates formulas safely through an allowlisted AST "
    "evaluator (no arbitrary code execution). Preserves feature geometries and CRS "
    "in GeoPackage format when fed a Vector layer, or streams CSV when fed a Table.<br><br>"
    "<b>Tips:</b> Geometry attributes are computed first, so your formula can use "
    "them immediately in the same step (for example: <code>where(area_ha &gt; 1, "
    "biomass / area_ha, 0)</code>)."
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
    "barrier_task": "barrier_field_calculator",
    "output_files": {
        "vector": "calculated.gpkg",
        "table": "calculated_table.csv",
        "*": "calculated_table.csv",
    },
    "output_port": "table",
    "output_globs": ("calculated.gpkg", "calculated_table.csv"),
    "qml": {"calculated.gpkg": {"self_styled": True}},
    "memory_factor": 1.5,
    "config_schema": {
        "output_column": {
            "type": "str",
            "default": "",
            "label": "Output column name",
            "description": (
                "Column name to create or overwrite with the formula result "
                "(leave blank if only adding geometry attributes)."
            ),
            "impact": "Adds or updates this column in the output table or vector layer.",
            "group": "Formula",
        },
        "expression": {
            "type": "str",
            "default": "",
            "label": "Formula expression",
            "description": (
                "Safe arithmetic/logic expression over existing columns "
                "(e.g. 'height * 0.5 + 1.2', 'where(score >= 10, 1, 0)', "
                "'round(sqrt(area_m2), 2)'). Supports +, -, *, /, //, %, **, "
                "comparisons, and abs, round, min, max, sqrt, log, where."
            ),
            "impact": "Evaluated row by row via a safe AST evaluator.",
            "group": "Formula",
        },
        "geometry_attributes": {
            "type": "str",
            "default": "area_ha, perimeter_m",
            "label": "Geometry attributes (Vector only)",
            "description": (
                "Optional comma-separated geometry metrics to add on Vector inputs: "
                "area_m2, area_ha, perimeter_m, length_m, centroid_x, centroid_y, or 'all'."
            ),
            "impact": (
                "Computed from each feature geometry before evaluating the formula, "
                "preserving geometry and CRS in GeoPackage output."
            ),
            "group": "Geometry",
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
            "impact": "Ignored for Vector inputs, which output a GeoPackage.",
            "group": "Output",
        },
    },
}

GEOMETRY_ATTRIBUTE_NAMES = (
    "area_m2",
    "area_ha",
    "perimeter_m",
    "length_m",
    "centroid_x",
    "centroid_y",
)
_GEOM_ATTR_SET = frozenset(GEOMETRY_ATTRIBUTE_NAMES)
_VECTOR_SUFFIXES = frozenset({".gpkg", ".geojson", ".json", ".shp", ".fgb"})
_MAX_EXPONENT = 1000.0


# ---------------------------------------------------------------------------
# Safe AST expression evaluator
# ---------------------------------------------------------------------------

def _to_number(val: Any) -> float | None:
    """Convert numeric or numeric-string value to finite float, else None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    text = str(val).strip()
    if not text:
        return None
    try:
        fval = float(text)
    except (ValueError, TypeError):
        return None
    return fval if math.isfinite(fval) else None


def _fn_abs(val: Any) -> float | None:
    num = _to_number(val)
    return abs(num) if num is not None else None


def _fn_round(val: Any, ndigits: Any = None) -> float | int | None:
    num = _to_number(val)
    if num is None:
        return None
    if ndigits is None:
        return round(num)
    digits = _to_number(ndigits)
    if digits is None:
        return None
    return round(num, int(digits))


def _fn_min(*args: Any) -> Any:
    cleaned = [a for a in args if a is not None and not (isinstance(a, float) and math.isnan(a))]
    if not cleaned:
        return None
    nums = [_to_number(a) for a in cleaned]
    if all(n is not None for n in nums):
        return min(n for n in nums if n is not None)
    return min(str(a) for a in cleaned)


def _fn_max(*args: Any) -> Any:
    cleaned = [a for a in args if a is not None and not (isinstance(a, float) and math.isnan(a))]
    if not cleaned:
        return None
    nums = [_to_number(a) for a in cleaned]
    if all(n is not None for n in nums):
        return max(n for n in nums if n is not None)
    return max(str(a) for a in cleaned)


def _fn_sqrt(val: Any) -> float | None:
    num = _to_number(val)
    if num is None or num < 0.0:
        return None
    return math.sqrt(num)


def _fn_log(val: Any, base: Any = None) -> float | None:
    num = _to_number(val)
    if num is None or num <= 0.0:
        return None
    if base is None:
        return math.log(num)
    bnum = _to_number(base)
    if bnum is None or bnum <= 0.0 or bnum == 1.0:
        return None
    return math.log(num, bnum)


def _fn_where(cond: Any, when_true: Any, when_false: Any) -> Any:
    return when_true if bool(cond) else when_false


def _fn_coalesce(*args: Any) -> Any:
    for arg in args:
        if arg is None:
            continue
        if isinstance(arg, float) and math.isnan(arg):
            continue
        if isinstance(arg, str) and arg.strip() == "":
            continue
        return arg
    return None


def _fn_lower(val: Any) -> str:
    return "" if val is None else str(val).lower()


def _fn_upper(val: Any) -> str:
    return "" if val is None else str(val).upper()


def _fn_len(val: Any) -> int:
    return 0 if val is None else len(str(val))


_SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": _fn_abs,
    "round": _fn_round,
    "min": _fn_min,
    "max": _fn_max,
    "sqrt": _fn_sqrt,
    "log": _fn_log,
    "where": _fn_where,
    "coalesce": _fn_coalesce,
    "lower": _fn_lower,
    "upper": _fn_upper,
    "len": _fn_len,
}

_ALLOWED_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Not)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)
_ALLOWED_CMPOPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


def _validate_ast(tree: ast.AST) -> set[str]:
    """Validate an AST against a strict allowlist; return referenced column names."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool, type(None))):
                raise RuntimeError(
                    f"Field Calculator: unsupported constant type {type(node.value).__name__}"
                )
            continue
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise RuntimeError(
                    f"Field Calculator: disallowed identifier {node.id!r}"
                )
            if node.id not in _SAFE_FUNCTIONS and node.id != "col":
                names.add(node.id)
            continue
        if isinstance(node, (ast.Load, ast.Tuple, ast.List)):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise RuntimeError(
                    f"Field Calculator: disallowed operator {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise RuntimeError(
                    f"Field Calculator: disallowed unary operator {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOLOPS):
                raise RuntimeError(
                    f"Field Calculator: disallowed boolean operator {type(node.op).__name__}"
                )
            continue
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMPOPS):
                    raise RuntimeError(
                        f"Field Calculator: disallowed comparison {type(op).__name__}"
                    )
            continue
        if isinstance(node, ast.IfExp):
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise RuntimeError(
                    "Field Calculator: only direct calls to safe functions are allowed"
                )
            fname = node.func.id
            if fname not in _SAFE_FUNCTIONS and fname != "col":
                allowed = ", ".join(sorted(_SAFE_FUNCTIONS))
                raise RuntimeError(
                    f"Field Calculator: disallowed function {fname!r}. "
                    f"Allowed functions: {allowed}"
                )
            if node.keywords:
                raise RuntimeError(
                    "Field Calculator: keyword arguments are not supported in expressions"
                )
            continue
        if isinstance(
            node,
            (
                ast.operator,
                ast.unaryop,
                ast.boolop,
                ast.cmpop,
            ),
        ):
            continue
        raise RuntimeError(
            f"Field Calculator: disallowed expression syntax ({type(node).__name__})"
        )
    return names


def _compare_pair(op: ast.cmpop, left: Any, right: Any) -> bool:
    if isinstance(op, (ast.In, ast.NotIn)):
        if not isinstance(right, (tuple, list, str)):
            return False
        if isinstance(right, str):
            hit = ("" if left is None else str(left)) in right
        else:
            hit = left in right
            if not hit and left is not None:
                lnum = _to_number(left)
                if lnum is not None:
                    hit = any(_to_number(item) == lnum for item in right)
        return (not hit) if isinstance(op, ast.NotIn) else hit

    lnum = _to_number(left)
    rnum = _to_number(right)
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

    if isinstance(op, ast.Eq):
        return left == right
    if isinstance(op, ast.NotEq):
        return left != right
    if left is None or right is None:
        return False
    lstr, rstr = str(left), str(right)
    if isinstance(op, ast.Lt):
        return lstr < rstr
    if isinstance(op, ast.LtE):
        return lstr <= rstr
    if isinstance(op, ast.Gt):
        return lstr > rstr
    if isinstance(op, ast.GtE):
        return lstr >= rstr
    return False


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(el, env) for el in node.elts)
    if isinstance(node, ast.List):
        return [_eval_node(el, env) for el in node.elts]
    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, env)
        if isinstance(node.op, ast.Not):
            return not bool(val)
        num = _to_number(val)
        if num is None:
            return None
        return +num if isinstance(node.op, ast.UAdd) else -num
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            result: Any = True
            for val_node in node.values:
                result = _eval_node(val_node, env)
                if not result:
                    return result
            return result
        result = False
        for val_node in node.values:
            result = _eval_node(val_node, env)
            if result:
                return result
        return result
    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, env)
        return _eval_node(node.body, env) if cond else _eval_node(node.orelse, env)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval_node(comp, env)
            if not _compare_pair(op, left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, ast.Add) and (
            isinstance(left, str) or isinstance(right, str)
        ):
            lnum = _to_number(left)
            rnum = _to_number(right)
            if lnum is None or rnum is None:
                return ("" if left is None else str(left)) + (
                    "" if right is None else str(right)
                )
        lnum = _to_number(left)
        rnum = _to_number(right)
        if lnum is None or rnum is None:
            return None
        if isinstance(node.op, ast.Add):
            out = lnum + rnum
        elif isinstance(node.op, ast.Sub):
            out = lnum - rnum
        elif isinstance(node.op, ast.Mult):
            out = lnum * rnum
        elif isinstance(node.op, ast.Div):
            if rnum == 0.0:
                return None
            out = lnum / rnum
        elif isinstance(node.op, ast.FloorDiv):
            if rnum == 0.0:
                return None
            out = lnum // rnum
        elif isinstance(node.op, ast.Mod):
            if rnum == 0.0:
                return None
            out = lnum % rnum
        elif isinstance(node.op, ast.Pow):
            if abs(rnum) > _MAX_EXPONENT:
                return None
            try:
                out = lnum**rnum
            except (OverflowError, ValueError, ZeroDivisionError):
                return None
            if isinstance(out, complex):
                return None
        else:
            return None
        return out if isinstance(out, (int, float)) and math.isfinite(out) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        args = [_eval_node(a, env) for a in node.args]
        if fname == "col":
            if len(args) != 1:
                raise RuntimeError("Field Calculator: col() expects exactly 1 column name")
            return env.get(str(args[0]))
        fn = _SAFE_FUNCTIONS[fname]
        return fn(*args)
    raise RuntimeError(f"Field Calculator: cannot evaluate {type(node).__name__}")


def compile_safe_expression(
    expression: str,
    available_columns: set[str] | list[str] | tuple[str, ...],
) -> ast.Expression:
    """Parse and strictly validate a formula expression against available columns."""
    raw = str(expression or "").strip()
    if not raw:
        raise RuntimeError("Field Calculator: expression cannot be empty")
    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as exc:
        raise RuntimeError(
            f"Field Calculator: invalid expression syntax: {exc.msg}"
        ) from exc
    referenced = _validate_ast(tree)
    avail = set(available_columns)
    missing = sorted(c for c in referenced if c not in avail)
    if missing:
        raise RuntimeError(
            f"Field Calculator: unknown column(s) in expression: {', '.join(missing)}. "
            f"Available columns: {', '.join(sorted(avail)) or '(none)'}"
        )
    return tree


def evaluate_safe_expression(tree: ast.Expression, row_env: dict[str, Any]) -> Any:
    """Evaluate a pre-validated AST expression over one row environment."""
    return _eval_node(tree, row_env)


def _normalize_cell_for_eval(raw: Any) -> Any:
    """Convert raw CSV/DataFrame cell to numeric when cleanly parseable, else str/None."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return None
        return raw
    text = str(raw).strip()
    if not text:
        return None
    try:
        fval = float(text)
        if math.isfinite(fval):
            return fval
    except ValueError:
        pass
    return str(raw)


def _format_csv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, float):
        if not math.isfinite(val):
            return ""
        return f"{val:g}" if abs(val) >= 1e12 else str(val)
    return str(val)


def _parse_geometry_attributes(raw: str) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    tokens = [tok.strip().lower() for tok in text.split(",") if tok.strip()]
    if "all" in tokens:
        return list(GEOMETRY_ATTRIBUTE_NAMES)
    invalid = [tok for tok in tokens if tok not in _GEOM_ATTR_SET]
    if invalid:
        raise RuntimeError(
            f"Field Calculator: unknown geometry attribute(s): {', '.join(invalid)}. "
            f"Supported: {', '.join(GEOMETRY_ATTRIBUTE_NAMES)}, all"
        )
    ordered: list[str] = []
    for tok in tokens:
        if tok not in ordered:
            ordered.append(tok)
    return ordered


def _has_spatial_geometry(path: Path) -> bool:
    """Return True if ``path`` is a readable vector dataset with a geometry layer."""
    if path.suffix.lower() not in _VECTOR_SUFFIXES:
        return False
    try:
        import pyogrio

        raw_layers = pyogrio.list_layers(str(path))
        return any(row[1] not in (None, "", "None") for row in raw_layers)
    except Exception:
        return False


def _is_vector_input(ctx: dict, src_path: Path) -> bool:
    in_type = str(ctx.get("in0_type") or "").strip().lower()
    if in_type == PortType.VECTOR.value:
        return True
    if in_type == PortType.TABLE.value:
        return False
    return _has_spatial_geometry(src_path)


def _compute_geometry_metrics(gdf: Any, attrs: list[str]) -> None:
    """Populate requested geometry attributes in place on a GeoDataFrame."""
    is_geo = bool(gdf.crs is not None and gdf.crs.is_geographic)
    geod = None
    if is_geo and any(a in attrs for a in ("area_m2", "area_ha", "perimeter_m", "length_m")):
        from pyproj import Geod

        geod = Geod(ellps="WGS84")

    need_area = "area_m2" in attrs or "area_ha" in attrs
    need_perim = "perimeter_m" in attrs
    need_len = "length_m" in attrs
    need_cx = "centroid_x" in attrs
    need_cy = "centroid_y" in attrs

    areas: list[float] = []
    perims: list[float] = []
    lengths: list[float] = []
    cxs: list[float] = []
    cys: list[float] = []

    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            if need_area:
                areas.append(float("nan"))
            if need_perim:
                perims.append(float("nan"))
            if need_len:
                lengths.append(float("nan"))
            if need_cx:
                cxs.append(float("nan"))
            if need_cy:
                cys.append(float("nan"))
            continue

        if geod is not None and (need_area or need_perim or need_len):
            g_area, g_perim = geod.geometry_area_perimeter(geom)
            if need_area:
                areas.append(abs(float(g_area)))
            if need_perim:
                perims.append(abs(float(g_perim)))
            if need_len:
                if geom.geom_type in ("LineString", "MultiLineString"):
                    lengths.append(abs(float(geod.geometry_length(geom))))
                else:
                    lengths.append(abs(float(g_perim)))
        else:
            if need_area:
                areas.append(float(geom.area))
            if need_perim:
                perims.append(float(geom.length))
            if need_len:
                lengths.append(float(geom.length))

        if need_cx or need_cy:
            cent = geom.centroid
            if need_cx:
                cxs.append(float(cent.x))
            if need_cy:
                cys.append(float(cent.y))

    if "area_m2" in attrs:
        gdf["area_m2"] = areas
    if "area_ha" in attrs:
        gdf["area_ha"] = [a / 10_000.0 if math.isfinite(a) else float("nan") for a in areas]
    if "perimeter_m" in attrs:
        gdf["perimeter_m"] = perims
    if "length_m" in attrs:
        gdf["length_m"] = lengths
    if "centroid_x" in attrs:
        gdf["centroid_x"] = cxs
    if "centroid_y" in attrs:
        gdf["centroid_y"] = cys


def barrier_field_calculator(ctx: dict) -> dict:
    """Compute formula column and/or geometry attributes, preserving Vector or Table type."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import iter_table_rows, table_headers_fast

    src_raw = (
        ctx.get("in0_path")
        or ctx.get("vector_path")
        or ctx.get("table_path")
        or ctx.get("data_path")
        or ""
    )
    src_path = Path(src_raw) if src_raw else Path(ctx["session_dir"]) / "table.csv"
    if not src_path.is_file():
        raise RuntimeError(
            "Field Calculator requires a Table or Vector input connected to its input port"
        )

    expr = str(ctx.get("expression", "") or "").strip()
    out_col = str(ctx.get("output_column", "") or "").strip()
    geom_raw = ctx.get("geometry_attributes")
    if geom_raw is None:
        geom_raw = "area_ha, perimeter_m"
    geom_attrs = _parse_geometry_attributes(str(geom_raw or ""))

    is_vector = _is_vector_input(ctx, src_path)
    warnings: list[str] = []

    if expr and not out_col:
        out_col = "calculated"
        warnings.append(
            "Field Calculator: 'Output column name' was empty; using 'calculated'."
        )
    if not expr and (not is_vector or not geom_attrs):
        if is_vector:
            geom_attrs = ["area_ha", "perimeter_m"]
            warnings.append(
                "Field Calculator: no expression or attributes specified; "
                "defaulted to area_ha, perimeter_m."
            )
        else:
            raise RuntimeError(
                "Field Calculator: provide a formula expression for Table inputs"
            )

    if is_vector:
        import pyogrio

        raw_layers = pyogrio.list_layers(str(src_path))
        geom_layers = [str(r[0]) for r in raw_layers if r[1] not in (None, "", "None")]
        layer_name = geom_layers[0] if geom_layers else "features"
        gdf = pyogrio.read_dataframe(str(src_path), layer=layer_name)
        geom_col = gdf.geometry.name

        if geom_attrs:
            _compute_geometry_metrics(gdf, geom_attrs)

        if expr:
            attr_cols = [c for c in gdf.columns if c != geom_col]
            tree = compile_safe_expression(expr, attr_cols)
            computed: list[Any] = []
            for row_dict in gdf[attr_cols].to_dict(orient="records"):
                env = {k: _normalize_cell_for_eval(v) for k, v in row_dict.items()}
                computed.append(evaluate_safe_expression(tree, env))
            gdf[out_col] = computed

        out_path = Path(scoped_file(ctx, "calculated.gpkg"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.stem + ".tmp.gpkg")
        try:
            pyogrio.write_dataframe(gdf, str(tmp), driver="GPKG", layer=layer_name)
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
                "rows_out": len(gdf),
                "output_column": out_col,
                "geometry_attributes": geom_attrs,
                "columns": [c for c in gdf.columns if c != geom_col],
            },
        )
        payload: dict[str, Any] = {
            "file": str(out_path),
            "kind": "Calculated Vector",
            "node": NODE_ID,
            "count": len(gdf),
        }
        if warnings:
            payload["warnings"] = warnings
        return payload

    # Table (CSV) path.
    if geom_attrs and not expr:
        raise RuntimeError(
            "Field Calculator: geometry attributes require a Vector input (got a Table without geometry)"
        )
    if geom_attrs:
        warnings.append(
            "Geometry attributes were skipped because the connected input is a non-spatial Table."
        )

    delimiter = str(ctx.get("delimiter", ",") or ",")
    available = table_headers_fast(src_path, delimiter=delimiter)
    if not available:
        raise RuntimeError(
            f"Field Calculator: source table has no header columns ({src_path.name})"
        )
    tree = compile_safe_expression(expr, available)
    out_cols = list(available)
    if out_col not in out_cols:
        out_cols.append(out_col)

    out_path = Path(scoped_file(ctx, "calculated_table.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    rows_out = 0
    try:
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter=delimiter)
            writer.writerow(out_cols)
            for row in iter_table_rows(src_path, delimiter=delimiter):
                env = {k: _normalize_cell_for_eval(row.get(k, "")) for k in available}
                val = evaluate_safe_expression(tree, env)
                out_row = {c: row.get(c, "") for c in available}
                out_row[out_col] = _format_csv_value(val)
                writer.writerow([out_row.get(c, "") for c in out_cols])
                rows_out += 1
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, out_path.name)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "rows_out": rows_out,
            "output_column": out_col,
            "columns": out_cols,
        },
    )
    payload = {
        "file": str(out_path),
        "kind": "Calculated Table",
        "node": NODE_ID,
        "count": rows_out,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
