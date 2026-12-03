# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Dissolve Vector (merge features globally or by attribute columns)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.transform.dissolve_vector"
NODE_NAME = "Dissolve Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Dissolve Vector</b> -- Merge Geometries &amp; Aggregate Attributes<br><br>"
    "Unifies geometries that share identical values in one or more attribute "
    "columns (or dissolves the entire layer into one geometry when no columns "
    "are specified), aggregating non-grouping attributes with your chosen "
    "statistic.<br><br>"
    "<b>How it works:</b> Groups features by the listed column names, unions "
    "their geometries, and computes <code>first</code>, <code>sum</code>, "
    "<code>mean</code>, or <code>count</code> across each group.<br><br>"
    "<b>Tips:</b> Leave <b>Dissolve by columns</b> blank to merge an entire "
    "layer into a single outer footprint, or enter a column like <code>zone</code> "
    "to combine fragmented polygons per management zone."
)

INPUTS = (PortType.VECTOR,)
OUTPUTS = (PortType.VECTOR,)

_AGGFUNCS = ("first", "sum", "mean", "count")

PROCESSING_SPECS = {
    "barrier_task": "barrier_dissolve_vector",
    "input_ports": ("vector",),
    "output_files": {"vector": "dissolved_vector.gpkg"},
    "output_port": "vector",
    "output_globs": ("dissolved_vector.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "by_columns": {
            "type": "str",
            "default": "",
            "label": "Dissolve by columns (blank = dissolve all)",
            "description": "Comma-separated attribute column name(s) used to group features before merging geometries.",
            "impact": "When blank, every feature in the input layer is merged into a single feature.",
            "group": "Dissolve",
        },
        "aggfunc": {
            "type": "str",
            "default": "first",
            "label": "Attribute aggregation",
            "options": [
                ("First value", "first"),
                ("Sum (numeric columns)", "sum"),
                ("Mean (numeric columns)", "mean"),
                ("Count (non-null values)", "count"),
            ],
            "option_hints": {
                "first": "Keeps the first encountered value for every attribute column in each group.",
                "sum": "Sums numeric attribute columns per group (keeps first value for text columns).",
                "mean": "Averages numeric attribute columns per group (keeps first value for text columns).",
                "count": "Counts non-null attribute entries per group.",
            },
            "description": "Statistical rule applied to non-grouping attribute columns when multiple features merge.",
            "impact": "Controls how tabular fields are summarized across dissolved features.",
            "group": "Dissolve",
        },
        "add_count_column": {
            "type": "bool",
            "default": True,
            "label": "Add merged feature_count column",
            "description": "Append a feature_count column recording how many input features formed each dissolved geometry.",
            "impact": "Useful for auditing how many polygons or parts were merged per group.",
            "group": "Output",
        },
        "dropna": {
            "type": "bool",
            "default": False,
            "label": "Drop null group keys",
            "description": "Exclude features whose grouping column is null/empty instead of grouping nulls together.",
            "impact": "Enable to ignore unclassified features when dissolving by a category column.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _parse_columns(raw: str) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    cols: list[str] = []
    for part in text.split(","):
        tok = part.strip()
        if tok and tok not in cols:
            cols.append(tok)
    return cols


def barrier_dissolve_vector(ctx: dict) -> dict:
    """Dissolve vector features globally or by specified attribute columns."""
    import pandas as pd
    import pyogrio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    src_raw = str(ctx.get("vector_path") or ctx.get("in0_path") or "").strip()
    if not src_raw:
        raise RuntimeError("Dissolve Vector requires a vector layer wired to Vector")
    src_path = Path(src_raw)
    if not src_path.is_file():
        raise RuntimeError(f"Dissolve Vector: input vector file not found: {src_path}")

    by_cols = _parse_columns(str(ctx.get("by_columns", "")))
    aggfunc = str(ctx.get("aggfunc", "first") or "first").strip().lower()
    if aggfunc not in _AGGFUNCS:
        raise RuntimeError(
            f"Dissolve Vector: unsupported aggfunc {aggfunc!r}; "
            f"expected one of {', '.join(_AGGFUNCS)}"
        )
    add_count = bool(ctx.get("add_count_column", True))
    dropna = bool(ctx.get("dropna", False))

    gdf = pyogrio.read_dataframe(str(src_path))
    if gdf.empty:
        raise RuntimeError("Dissolve Vector: input vector layer contains 0 features")

    geom_col = gdf.geometry.name
    attr_cols = [c for c in gdf.columns if c != geom_col]
    missing = [c for c in by_cols if c not in attr_cols]
    if missing:
        raise RuntimeError(
            f"Dissolve Vector: column(s) not found: {', '.join(missing)}. "
            f"Available columns: {', '.join(attr_cols) or '(none)'}"
        )

    other_cols = [c for c in attr_cols if c not in by_cols]
    warnings: list[str] = []
    agg_spec: dict[str, str] = {}
    for col in other_cols:
        if aggfunc in ("sum", "mean"):
            if pd.api.types.is_numeric_dtype(gdf[col]) and not pd.api.types.is_bool_dtype(gdf[col]):
                agg_spec[col] = aggfunc
            else:
                agg_spec[col] = "first"
        else:
            agg_spec[col] = aggfunc

    work = gdf.copy()
    count_col = "__lynceus_dissolve_n__"
    if add_count:
        work[count_col] = 1
        agg_spec[count_col] = "sum"

    by_arg = by_cols if by_cols else None
    dissolved = work.dissolve(
        by=by_arg,
        aggfunc=agg_spec if agg_spec else "first",
        as_index=False,
        dropna=dropna,
    )
    if add_count and count_col in dissolved.columns:
        target_name = "feature_count"
        if target_name in dissolved.columns and target_name != count_col:
            dissolved = dissolved.drop(columns=[target_name])
        dissolved = dissolved.rename(columns={count_col: target_name})
        dissolved[target_name] = dissolved[target_name].astype(int)

    dissolved = dissolved.reset_index(drop=True)
    if dissolved.empty:
        warnings.append("Dissolve Vector: result contains 0 features after dropna filtering.")

    out_path = Path(scoped_file(ctx, "dissolved_vector.gpkg"))
    tmp_path = out_path.with_name("dissolved_vector.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            dissolved, str(tmp_path), driver="GPKG", layer="dissolved_vector"
        )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "dissolved_vector.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_vector": str(src_path),
            "by_columns": by_cols,
            "aggfunc": aggfunc,
            "input_features": len(gdf),
            "feature_count": len(dissolved),
            "crs": str(dissolved.crs) if dissolved.crs else None,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Dissolved Vector",
        "node": NODE_ID,
        "count": len(dissolved),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
