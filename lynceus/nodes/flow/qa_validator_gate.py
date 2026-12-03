# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Schema & QA Validator Gate (pre-delivery quality gate with audit CSV)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
from typing import Any

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.flow.qa_validator_gate"
NODE_NAME = "Schema & QA Validator Gate"
NODE_CATEGORY = "Flow"
NODE_SUBCATEGORY = "QA"

NODE_DESCRIPTION = (
    "<b>Schema &amp; QA Validator Gate</b> -- Pre-Delivery Quality Gate<br><br>"
    "Audits any <b>Vector</b>, <b>Table</b>, or <b>Raster / Imagery</b> product "
    "against configurable quality rules (required CRS, non-empty rows, mandatory "
    "columns, non-null checks, numeric bounds, geometry validity, max raster NoData %) "
    "and emits an auditable <code>qa_report.csv</code>.<br><br>"
    "<b>How it works:</b> Can <b>Abort</b> the workflow on any failed check (hard QA gate) "
    "or <b>Warn &amp; Pass Through</b> with all findings logged in warnings and the report.<br><br>"
    "<b>Tips:</b> Place right before <i>Export Vector</i>, <i>Export Raster</i>, or "
    "<i>Report Generator</i> in production CLI workflows."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        name="Input",
        accepts=(PortType.VECTOR, PortType.TABLE, PortType.RASTER),
        type_var="T",
    ),
)
OUTPUTS = (PortDef(PortType.DATA, name="Validated Output", type_var="T"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_qa_validator_gate",
    "input_ports": ("data",),
    "output_files": {
        "vector": "qa_validated.gpkg",
        "raster": "qa_validated.tif",
        "imagery": "qa_validated.tif",
        "table": "qa_validated_table.csv",
        "*": "qa_validated_table.csv",
    },
    "output_port": "data",
    "output_globs": (
        "qa_validated.gpkg",
        "qa_validated.tif",
        "qa_validated_table.csv",
        "qa_report.csv",
    ),
    "qml": {"qa_validated.gpkg": {"self_styled": True}, "qa_validated.tif": {"self_styled": True}},
    "memory_factor": 1.5,
    "config_schema": {
        "fail_mode": {
            "type": "str",
            "default": "abort",
            "label": "On QA failure",
            "options": [
                ("Abort workflow with QA error (hard gate)", "abort"),
                ("Warn and pass through with QA report", "warn"),
            ],
            "description": "Action taken when one or more QA rules fail.",
            "impact": "Abort prevents bad deliverables from reaching exports.",
            "group": "Gate",
        },
        "require_crs": {
            "type": "bool",
            "default": True,
            "label": "Require valid CRS (Vector / Raster)",
            "description": "Verify that spatial inputs declare a Coordinate Reference System.",
            "impact": "Catches missing .prj or ungeoreferenced grids before delivery.",
            "group": "Spatial Rules",
        },
        "expected_crs": {
            "type": "str",
            "default": "",
            "label": "Expected CRS code (optional, e.g. EPSG:32719)",
            "description": "Require spatial input to match a specific CRS.",
            "impact": "Fails QA when datasets arrive in an unexpected projection.",
            "group": "Spatial Rules",
        },
        "require_non_empty": {
            "type": "bool",
            "default": True,
            "label": "Require non-empty dataset",
            "description": "Fail QA if vector/table has 0 rows or raster has 0 valid pixels.",
            "impact": "Prevents empty deliverables.",
            "group": "General Rules",
        },
        "required_columns": {
            "type": "str",
            "default": "",
            "label": "Required columns (comma-separated, Vector/Table)",
            "description": "Column names that must exist in the attribute schema.",
            "impact": "Catches schema drift from upstream sources.",
            "group": "Schema Rules",
        },
        "non_null_columns": {
            "type": "str",
            "default": "",
            "label": "Non-null columns (comma-separated, Vector/Table)",
            "description": "Columns that must contain no missing/blank values.",
            "impact": "Catches incomplete IDs or measurements.",
            "group": "Schema Rules",
        },
        "numeric_range": {
            "type": "str",
            "default": "",
            "label": "Numeric bounds (col:min:max, comma-separated)",
            "description": "Optional range checks such as 'height:0:80, area_ha:0.01:10000'.",
            "impact": "Flags out-of-range attribute values.",
            "group": "Schema Rules",
        },
        "check_valid_geometry": {
            "type": "bool",
            "default": True,
            "label": "Check GEOS geometry validity (Vector)",
            "description": "Fail QA if any vector geometry fails is_valid.",
            "impact": "Prevents invalid polygons from passing downstream.",
            "group": "Spatial Rules",
        },
        "max_nodata_pct": {
            "type": "float",
            "default": 95.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Max allowed NoData % (Raster)",
            "description": "Fail QA if empty/NoData pixels exceed this percentage.",
            "impact": "Catches nearly blank satellite scenes or clipped rasters.",
            "group": "Spatial Rules",
        },
    },
}


def _check(checks: list[dict[str, Any]], rule: str, passed: bool, detail: str) -> None:
    checks.append({"rule": rule, "status": "PASS" if passed else "FAIL", "detail": detail})


def barrier_qa_validator_gate(ctx: dict) -> dict:
    """Validate Vector, Table, or Raster product against QA rules and pass through."""
    import numpy as np
    import pandas as pd
    import pyogrio
    import pyproj
    import rasterio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import open_csv_text

    in_raw = str(
        ctx.get("in0_path")
        or ctx.get("vector_path")
        or ctx.get("table_path")
        or ctx.get("raster_path")
        or ctx.get("imagery_path")
        or ctx.get("data_path")
        or ""
    ).strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires an input wired to Input")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input file not found: {src_path}")

    in_type = str(ctx.get("in0_type") or "").strip().lower()
    if not in_type:
        suf = src_path.suffix.lower()
        if suf in {".tif", ".tiff", ".vrt"}:
            in_type = "raster"
        elif suf in {".gpkg", ".geojson", ".json", ".shp", ".fgb"}:
            in_type = "vector"
        else:
            in_type = "table"

    fail_mode = str(ctx.get("fail_mode", "abort") or "abort").strip().lower()
    require_crs = bool(ctx.get("require_crs", True))
    expected_crs = str(ctx.get("expected_crs", "") or "").strip()
    require_non_empty = bool(ctx.get("require_non_empty", True))
    req_cols = [c.strip() for c in str(ctx.get("required_columns", "") or "").split(",") if c.strip()]
    nn_cols = [c.strip() for c in str(ctx.get("non_null_columns", "") or "").split(",") if c.strip()]
    bounds_raw = [c.strip() for c in str(ctx.get("numeric_range", "") or "").split(",") if c.strip()]
    check_geom = bool(ctx.get("check_valid_geometry", True))
    max_nodata_pct = float(ctx.get("max_nodata_pct", 95.0) if ctx.get("max_nodata_pct") is not None else 95.0)

    checks: list[dict[str, Any]] = []

    if in_type in {"raster", "imagery"}:
        out_name = "qa_validated.tif"
        out_path = Path(scoped_file(ctx, out_name))
        with rasterio.open(str(src_path)) as ds:
            if require_crs:
                _check(checks, "require_crs", ds.crs is not None, f"CRS={ds.crs.to_string() if ds.crs else 'None'}")
            if expected_crs:
                exp_obj = pyproj.CRS.from_user_input(expected_crs)
                crs_ok = ds.crs is not None and pyproj.CRS.from_user_input(ds.crs) == exp_obj
                _check(checks, "expected_crs", crs_ok, f"expected={expected_crs}, got={ds.crs.to_string() if ds.crs else 'None'}")
            band1 = ds.read(1)
            valid = np.isfinite(band1)
            if ds.nodata is not None and math.isfinite(float(ds.nodata)):
                valid &= band1 != float(ds.nodata)
            total = int(band1.size)
            n_valid = int(valid.sum())
            nodata_pct = 100.0 * (1.0 - (n_valid / total)) if total > 0 else 100.0
            if require_non_empty:
                _check(checks, "non_empty", n_valid > 0, f"valid_pixels={n_valid}/{total}")
            _check(checks, "max_nodata_pct", nodata_pct <= max_nodata_pct, f"nodata={nodata_pct:.2f}% (limit {max_nodata_pct:.2f}%)")
        shutil.copyfile(str(src_path), str(out_path))
        side_bands = src_path.with_suffix(".bands.json")
        if side_bands.is_file():
            shutil.copyfile(str(side_bands), str(out_path.with_suffix(".bands.json")))
    else:
        is_vec = in_type == "vector"
        out_name = "qa_validated.gpkg" if is_vec else "qa_validated_table.csv"
        out_path = Path(scoped_file(ctx, out_name))
        if is_vec:
            df = pyogrio.read_dataframe(str(src_path))
            if require_crs:
                _check(checks, "require_crs", df.crs is not None, f"CRS={df.crs.to_string() if df.crs else 'None'}")
            if expected_crs:
                exp_obj = pyproj.CRS.from_user_input(expected_crs)
                crs_ok = df.crs is not None and pyproj.CRS.from_user_input(df.crs) == exp_obj
                _check(checks, "expected_crs", crs_ok, f"expected={expected_crs}, got={df.crs.to_string() if df.crs else 'None'}")
            if check_geom and not df.empty:
                bad_n = int((~df.geometry.is_valid | df.geometry.is_empty | df.geometry.isna()).sum())
                _check(checks, "valid_geometry", bad_n == 0, f"invalid_or_empty={bad_n}/{len(df)}")
        else:
            with open_csv_text(src_path) as fh:
                df = pd.read_csv(fh)

        if require_non_empty:
            _check(checks, "non_empty", len(df) > 0, f"rows={len(df)}")

        if req_cols:
            missing = [c for c in req_cols if c not in df.columns]
            _check(checks, "required_columns", not missing, f"missing={missing or 'none'}")

        for col in nn_cols:
            if col not in df.columns:
                _check(checks, f"non_null:{col}", False, "column missing")
            else:
                bad = int((df[col].isna() | (df[col].astype(str).str.strip() == "")).sum())
                _check(checks, f"non_null:{col}", bad == 0, f"null_or_blank={bad}")

        for spec in bounds_raw:
            parts = [p.strip() for p in spec.split(":")]
            if len(parts) != 3:
                raise RuntimeError(f"{NODE_NAME}: invalid numeric_range spec {spec!r}; expected col:min:max")
            col, lo_s, hi_s = parts
            lo, hi = float(lo_s), float(hi_s)
            if col not in df.columns:
                _check(checks, f"range:{col}", False, "column missing")
            else:
                nums = pd.to_numeric(df[col], errors="coerce")
                out_of_bounds = int(((nums < lo) | (nums > hi)).sum())
                _check(checks, f"range:{col}", out_of_bounds == 0, f"out_of_range[{lo},{hi}]={out_of_bounds}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(src_path), str(out_path))

    report_path = Path(scoped_file(ctx, "qa_report.csv"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["rule", "status", "detail"])
        writer.writeheader()
        for row in checks:
            writer.writerow(row)

    failed = [c for c in checks if c["status"] == "FAIL"]
    if failed and fail_mode == "abort":
        summary = "; ".join(f"{c['rule']} ({c['detail']})" for c in failed)
        raise RuntimeError(f"{NODE_NAME} failed QA: {summary}")

    prov_doc = provenance.build_provenance(ctx, out_name)
    if out_path.suffix.lower() == ".gpkg":
        provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(out_path, prov_doc, {"passed": len(checks) - len(failed), "failed": len(failed)})

    payload: dict = {
        "file": str(out_path),
        "kind": f"QA Validated ({in_type})",
        "node": NODE_ID,
        "qa_report": str(report_path),
    }
    if failed:
        payload["warnings"] = [f"{NODE_NAME}: {c['rule']} FAILED ({c['detail']})" for c in failed]
    return payload
