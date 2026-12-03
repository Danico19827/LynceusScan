# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Raster Calculator (windowed pixel-wise map algebra with safe AST)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.raster_calculator"
NODE_NAME = "Raster Calculator"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Raster Calculator</b> -- Pixel-Wise Map Algebra (A..H)<br><br>"
    "Evaluates custom mathematical and logical formulas pixel by pixel across "
    "up to 8 wired rasters (<code>A</code> through <code>H</code>) in bounded "
    "2048x2048 windows.<br><br>"
    "<b>How it works:</b> Inputs <code>B..H</code> are automatically aligned "
    "onto <code>A</code>'s grid and CRS when they differ. Supports arithmetic "
    "(<code>+ - * / **</code>), comparisons (<code>&lt; &lt;= &gt; &gt;= == !=</code>), "
    "boolean logic (<code>&amp; | ~</code>), and functions (<code>where</code>, "
    "<code>clip</code>, <code>abs</code>, <code>sqrt</code>, <code>log</code>, "
    "<code>log10</code>, <code>exp</code>, <code>minimum</code>, "
    "<code>maximum</code>, <code>sin</code>, <code>cos</code>).<br><br>"
    "<b>Tips:</b> Example formulas: <code>(A - B) / (A + B)</code>, "
    "<code>where(A &gt; 2.0, B * 1.5, 0)</code>, or <code>clip(A, 0, 100)</code>."
)

MAX_CALC_INPUTS = 8
_VAR_NAMES = ("A", "B", "C", "D", "E", "F", "G", "H")
_CALC_BLOCK = 2048

INPUTS = (
    PortDef(PortType.RASTER, name="Raster 1", dynamic=True),
    PortDef(PortType.RASTER, name="Raster 2", required=False, dynamic=True),
)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_raster_calculator",
    "output_ports": ("raster",),
    "output_files": {"raster": "raster_calc.tif"},
    "output_port": "raster",
    "output_globs": ("raster_calc.tif",),
    "qml": {"raster_calc.tif": "generic"},
    "memory_factor": 3.0,
    "merge_copies": 3.0,
    "merge_cell_bytes": 8,
    "config_schema": {
        "expression": {
            "type": "str",
            "default": "A",
            "label": "Formula (variables A..H)",
            "description": (
                "Map-algebra expression referencing inputs A..H (in port order). "
                "Supports + - * / **, comparisons, &, |, ~, and where/clip/abs/sqrt/log/log10/exp/minimum/maximum/sin/cos."
            ),
            "impact": "Computed pixel-by-pixel on Raster 1's grid in 2048px streaming windows.",
            "group": "Formula",
        },
        "bands": {
            "type": "str",
            "default": "1",
            "label": "Band per input (1-based, comma-separated)",
            "description": "Single band index applied to all inputs (e.g. '1') or comma-separated list matching A,B,C...",
            "impact": "Allows combining specific channels from multi-band rasters or satellite stacks.",
            "group": "Input",
        },
        "resampling": {
            "type": "str",
            "default": "bilinear",
            "label": "Grid alignment resampling",
            "options": [
                ("Bilinear (smooth surfaces, recommended)", "bilinear"),
                ("Nearest Neighbor (exact classes / masks)", "nearest"),
                ("Cubic (high-detail terrain)", "cubic"),
            ],
            "option_hints": {
                "bilinear": "Smooth 4-neighbor interpolation for continuous elevation or index layers.",
                "nearest": "Preserves exact integer codes for classified maps and binary masks.",
                "cubic": "Higher-order interpolation for smooth continuous terrain.",
            },
            "description": "Resampling kernel used when aligning rasters B..H onto Raster A's grid.",
            "impact": "Skipped automatically when inputs already share A's CRS, transform, and dimensions.",
            "group": "Alignment",
        },
        "nodata_policy": {
            "type": "str",
            "default": "propagate",
            "label": "No-data handling",
            "options": [
                ("Propagate NoData from any referenced input", "propagate"),
                ("Pass NoData as NaN into formula (for gap filling)", "nan"),
            ],
            "option_hints": {
                "propagate": "Any pixel missing in a referenced input stays empty (NoData) in the output.",
                "nan": "Passes NaN into the expression so formulas like where(A == A, A, B) can fill voids.",
            },
            "description": "Controls how empty pixels in referenced inputs propagate into the result.",
            "impact": "Use Propagate for standard map algebra; switch to NaN only when writing explicit gap-fill expressions.",
            "group": "Formula",
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker written for empty or non-finite pixels.",
            "impact": "Keep -9999.0 for compatibility with QGIS and standard GIS software.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}

_ALLOWED_FUNCS: dict[str, int] = {
    "where": 3,
    "clip": 3,
    "abs": 1,
    "sqrt": 1,
    "log": 1,
    "log10": 1,
    "exp": 1,
    "minimum": 2,
    "maximum": 2,
    "sin": 1,
    "cos": 1,
}

_CONSTANTS: dict[str, float | bool] = {
    "pi": math.pi,
    "e": math.e,
    "nan": float("nan"),
    "true": True,
    "false": False,
}

_ALLOWED_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Invert)
_ALLOWED_CMPOPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _canonical_var(name: str) -> str | None:
    up = name.upper()
    if up in _VAR_NAMES:
        return up
    return None


def parse_calculator_expression(expr: str) -> tuple[ast.Expression, list[str]]:
    """Parse and strictly validate a map-algebra expression AST.

    Returns ``(ast_tree, referenced_var_names)`` where referenced variable names
    are sorted in ``A..H`` order. Raises ``RuntimeError`` on any unsupported
    syntax, function, or identifier.
    """
    text = str(expr or "").strip()
    if not text:
        raise RuntimeError("Raster Calculator: expression cannot be empty")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise RuntimeError(
            f"Raster Calculator: invalid expression syntax ({exc.msg})"
        ) from exc

    referenced: set[str] = set()

    def _validate(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _validate(node.body)
            return
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool)):
                raise RuntimeError(
                    f"Raster Calculator: unsupported literal {node.value!r}"
                )
            return
        if isinstance(node, ast.Name):
            cvar = _canonical_var(node.id)
            if cvar is not None:
                referenced.add(cvar)
                return
            if node.id.lower() in _CONSTANTS:
                return
            raise RuntimeError(
                f"Raster Calculator: unknown identifier {node.id!r} "
                "(use A..H or constants pi, e, nan)"
            )
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise RuntimeError(
                    f"Raster Calculator: unsupported unary operator {type(node.op).__name__}"
                )
            _validate(node.operand)
            return
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise RuntimeError(
                    f"Raster Calculator: unsupported operator {type(node.op).__name__}"
                )
            _validate(node.left)
            _validate(node.right)
            return
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise RuntimeError(
                    f"Raster Calculator: unsupported boolean operator {type(node.op).__name__}"
                )
            for v in node.values:
                _validate(v)
            return
        if isinstance(node, ast.Compare):
            _validate(node.left)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if not isinstance(op, _ALLOWED_CMPOPS):
                    raise RuntimeError(
                        f"Raster Calculator: unsupported comparison {type(op).__name__}"
                    )
                _validate(comp)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise RuntimeError(
                    "Raster Calculator: only direct whitelisted function calls are allowed"
                )
            fname = node.func.id.lower()
            if fname not in _ALLOWED_FUNCS:
                raise RuntimeError(
                    f"Raster Calculator: function {node.func.id!r} is not allowed"
                )
            if node.keywords:
                raise RuntimeError(
                    f"Raster Calculator: keyword arguments are not supported in {fname}()"
                )
            expected = _ALLOWED_FUNCS[fname]
            if len(node.args) != expected:
                raise RuntimeError(
                    f"Raster Calculator: {fname}() expects {expected} argument(s), got {len(node.args)}"
                )
            for arg in node.args:
                _validate(arg)
            return
        raise RuntimeError(
            f"Raster Calculator: disallowed expression construct {type(node).__name__}"
        )

    _validate(tree)
    ordered_vars = [v for v in _VAR_NAMES if v in referenced]
    return tree, ordered_vars


def evaluate_calculator_ast(tree: ast.Expression, env: dict[str, object]):
    """Safely evaluate a validated AST against NumPy arrays in ``env``."""
    import numpy as np

    func_map = {
        "where": np.where,
        "clip": np.clip,
        "abs": np.abs,
        "sqrt": np.sqrt,
        "log": np.log,
        "log10": np.log10,
        "exp": np.exp,
        "minimum": np.minimum,
        "maximum": np.maximum,
        "sin": np.sin,
        "cos": np.cos,
    }

    def _eval(node: ast.AST):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            cvar = _canonical_var(node.id)
            if cvar is not None:
                return env[cvar]
            return _CONSTANTS[node.id.lower()]
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.Invert):
                return np.logical_not(np.asarray(val, dtype=bool))
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return np.power(left, right)
            if isinstance(node.op, ast.BitAnd):
                return np.logical_and(
                    np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
                )
            if isinstance(node.op, ast.BitOr):
                return np.logical_or(
                    np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
                )
        if isinstance(node, ast.BoolOp):
            vals = [np.asarray(_eval(v), dtype=bool) for v in node.values]
            acc = vals[0]
            op_fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            for nxt in vals[1:]:
                acc = op_fn(acc, nxt)
            return acc
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            acc = None
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = _eval(comp)
                if isinstance(op, ast.Lt):
                    step = left < right
                elif isinstance(op, ast.LtE):
                    step = left <= right
                elif isinstance(op, ast.Gt):
                    step = left > right
                elif isinstance(op, ast.GtE):
                    step = left >= right
                elif isinstance(op, ast.Eq):
                    step = left == right
                else:
                    step = left != right
                acc = step if acc is None else np.logical_and(acc, step)
                left = right
            return acc
        if isinstance(node, ast.Call):
            fname = node.func.id.lower()  # type: ignore[union-attr]
            args = [_eval(a) for a in node.args]
            return func_map[fname](*args)
        raise RuntimeError(f"Raster Calculator: unexpected AST node {type(node).__name__}")

    with np.errstate(all="ignore"):
        return _eval(tree)


def _wired_rasters(ctx: dict) -> list[Path]:
    paths: list[Path] = []
    for pos in range(MAX_CALC_INPUTS):
        raw = str(ctx.get(f"in{pos}_path") or "").strip()
        if raw:
            p = Path(raw)
            if not p.is_file():
                raise RuntimeError(
                    f"Raster Calculator: input {_VAR_NAMES[pos]} file not found: {raw}"
                )
            paths.append(p)
    if not paths:
        single = str(ctx.get("raster_path") or ctx.get("imagery_path") or "").strip()
        if single:
            p = Path(single)
            if not p.is_file():
                raise RuntimeError(
                    f"Raster Calculator: input A file not found: {single}"
                )
            paths.append(p)
    return paths


def _parse_band_list(raw: str, count: int) -> list[int]:
    text = str(raw or "1").strip()
    if not text:
        return [1] * count
    tokens = [tok.strip() for tok in text.split(",") if tok.strip()]
    if not tokens:
        return [1] * count
    try:
        vals = [int(tok) for tok in tokens]
    except ValueError as exc:
        raise RuntimeError(
            f"Raster Calculator: bands must be positive integers, got {raw!r}"
        ) from exc
    if any(v < 1 for v in vals):
        raise RuntimeError("Raster Calculator: band indices must be >= 1")
    if len(vals) == 1:
        return [vals[0]] * count
    if len(vals) < count:
        return vals + [vals[-1]] * (count - len(vals))
    return vals[:count]


def _same_grid(src_a, src_b) -> bool:
    if int(src_a.width) != int(src_b.width) or int(src_a.height) != int(src_b.height):
        return False
    if src_a.crs != src_b.crs:
        return False
    return bool(src_a.transform.almost_equals(src_b.transform, precision=1e-6))


def _valid_float_mask(arr, src_nodata):
    import numpy as np

    mask = np.isfinite(arr)
    if src_nodata is not None and not (
        isinstance(src_nodata, float) and math.isnan(src_nodata)
    ):
        mask &= arr != float(src_nodata)
    return mask


def barrier_raster_calculator(ctx: dict) -> dict:
    """Evaluate a safe map-algebra formula across 1..8 rasters in 2048px blocks."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _open_tiled_output, _stamp_provenance_tag

    rasters = _wired_rasters(ctx)
    if not rasters:
        raise RuntimeError("Raster Calculator requires at least one raster wired to A")

    expr = str(ctx.get("expression", "A") or "A").strip()
    tree, ref_vars = parse_calculator_expression(expr)

    for var in ref_vars:
        idx = _VAR_NAMES.index(var)
        if idx >= len(rasters):
            raise RuntimeError(
                f"Raster Calculator: formula references {var} but only {len(rasters)} raster(s) are wired"
            )

    bands = _parse_band_list(str(ctx.get("bands", "1")), len(rasters))
    nodata = float(ctx.get("nodata_value", -9999.0))
    nodata_policy = str(ctx.get("nodata_policy", "propagate") or "propagate").strip().lower()
    if nodata_policy not in {"propagate", "nan"}:
        raise RuntimeError(
            f"Raster Calculator: unsupported nodata_policy {nodata_policy!r}"
        )

    resampling_key = str(ctx.get("resampling", "bilinear") or "bilinear").strip().lower()
    resamp_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    if resampling_key not in resamp_map:
        raise RuntimeError(
            f"Raster Calculator: unsupported resampling {resampling_key!r}"
        )
    resamp = resamp_map[resampling_key]

    out_tif = Path(scoped_file(ctx, "raster_calc.tif"))
    tmp_tif = out_tif.with_name(out_tif.name + ".tmp")
    prov_doc = provenance.build_provenance(ctx, "raster_calc.tif")
    warnings: list[str] = []

    opened_srcs = []
    vrts = []
    written_valid = False

    try:
        src_a = rasterio.open(str(rasters[0]))
        opened_srcs.append(src_a)
        if bands[0] > src_a.count:
            raise RuntimeError(
                f"Raster Calculator: Raster A has {src_a.count} band(s), requested band {bands[0]}"
            )
        out_w, out_h = int(src_a.width), int(src_a.height)
        out_transform = src_a.transform
        out_crs = src_a.crs

        # Map each referenced variable to (reader, band_index, nodata_cmp)
        var_readers: dict[str, tuple[object, int, float | None]] = {}
        if "A" in ref_vars:
            var_readers["A"] = (src_a, bands[0], src_a.nodata)

        for var in ref_vars:
            if var == "A":
                continue
            idx = _VAR_NAMES.index(var)
            src_i = rasterio.open(str(rasters[idx]))
            opened_srcs.append(src_i)
            b_idx = bands[idx]
            if b_idx > src_i.count:
                raise RuntimeError(
                    f"Raster Calculator: Raster {var} has {src_i.count} band(s), requested band {b_idx}"
                )
            if (src_a.crs is None) != (src_i.crs is None):
                raise RuntimeError(
                    f"Raster Calculator: Raster A and Raster {var} disagree on CRS presence"
                )
            if _same_grid(src_a, src_i):
                var_readers[var] = (src_i, b_idx, src_i.nodata)
            else:
                vrt = WarpedVRT(
                    src_i,
                    crs=out_crs,
                    transform=out_transform,
                    width=out_w,
                    height=out_h,
                    resampling=resamp,
                    dtype="float64",
                    src_nodata=src_i.nodata,
                    nodata=np.nan,
                )
                vrts.append(vrt)
                var_readers[var] = (vrt, b_idx, None)

        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with _open_tiled_output(
            tmp_tif,
            out_w,
            out_h,
            out_transform,
            out_crs,
            nodata,
            1,
            "float32",
        ) as dst:
            _stamp_provenance_tag(dst, prov_doc)
            dst.set_band_description(1, "raster_calc")

            for r0 in range(0, out_h, _CALC_BLOCK):
                bh = min(_CALC_BLOCK, out_h - r0)
                for c0 in range(0, out_w, _CALC_BLOCK):
                    bw = min(_CALC_BLOCK, out_w - c0)
                    win = Window(c0, r0, bw, bh)

                    env: dict[str, object] = {}
                    all_valid = np.ones((bh, bw), dtype=bool)
                    any_input_valid = False

                    for var in ref_vars:
                        reader, b_idx, nd_cmp = var_readers[var]
                        blk = reader.read(b_idx, window=win).astype(np.float64, copy=False)  # type: ignore[attr-defined]
                        v_mask = _valid_float_mask(blk, nd_cmp)
                        if v_mask.any():
                            any_input_valid = True
                        all_valid &= v_mask
                        env[var] = np.where(v_mask, blk, np.nan)

                    if ref_vars and nodata_policy == "propagate" and not all_valid.any():
                        continue
                    if ref_vars and nodata_policy == "nan" and not any_input_valid:
                        # Still evaluate constant fallback if expression can produce finite values from NaN
                        pass

                    raw_res = evaluate_calculator_ast(tree, env)
                    res_arr = np.broadcast_to(
                        np.asarray(raw_res, dtype=np.float64), (bh, bw)
                    )
                    if nodata_policy == "propagate" and ref_vars:
                        out_valid = all_valid & np.isfinite(res_arr)
                    else:
                        out_valid = np.isfinite(res_arr)

                    if not out_valid.any():
                        continue

                    out_blk = np.full((bh, bw), nodata, dtype=np.float32)
                    out_blk[out_valid] = res_arr[out_valid].astype(np.float32)
                    dst.write(out_blk, 1, window=win)
                    written_valid = True

        tmp_tif.replace(out_tif)
    finally:
        for vrt in vrts:
            try:
                vrt.close()
            except Exception:
                pass
        for src in opened_srcs:
            try:
                src.close()
            except Exception:
                pass
        if tmp_tif.exists():
            tmp_tif.unlink(missing_ok=True)

    if not written_valid:
        warnings.append(
            "Raster Calculator: expression produced no valid finite pixels (all NODATA)"
        )

    provenance.write_sidecar(
        out_tif,
        prov_doc,
        {
            "expression": expr,
            "inputs": {
                _VAR_NAMES[i]: str(p) for i, p in enumerate(rasters)
            },
            "referenced": ref_vars,
            "nodata_policy": nodata_policy,
        },
    )

    payload: dict = {
        "file": str(out_tif),
        "kind": "Raster Calculator",
        "node": NODE_ID,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
