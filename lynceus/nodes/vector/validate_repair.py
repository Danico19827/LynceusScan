# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Validate & Repair Geometry (auditable GEOS geometry QA)."""

from __future__ import annotations

import csv
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.validate_repair"
NODE_NAME = "Validate & Repair Geometry"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "QA & Topology"

NODE_DESCRIPTION = (
    "<b>Validate &amp; Repair Geometry</b> -- Audit &amp; Fix Vector Validity<br><br>"
    "Checks every vector feature for GEOS topology issues (self-intersections, "
    "unclosed or misoriented rings, empty/null geometries, duplicate vertices) "
    "and either validates or repairs them automatically.<br><br>"
    "<b>How it works:</b> Tags each feature with <code>qa_valid</code> and "
    "<code>qa_reason</code> (via <code>is_valid_reason</code>), optionally repairs "
    "invalid shapes with <code>make_valid</code> + repeated-point cleanup, and "
    "outputs a clean GeoPackage plus an auditable QA CSV report (and an "
    "<code>invalid_features.gpkg</code> file whenever errors are found).<br><br>"
    "<b>Tips:</b> Run before <i>Overlay Vector</i>, <i>Dissolve Vector</i>, or "
    "client deliverables to catch corrupt digitized polygons early."
)

INPUTS = (PortDef(PortType.VECTOR, name="Vector"),)
OUTPUTS = (
    PortDef(PortType.VECTOR, name="Valid Vector"),
    PortDef(PortType.TABLE, name="QA Report"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_validate_repair",
    "input_ports": ("vector",),
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "validated_vector.gpkg",
        "table": "geometry_qa_report.csv",
    },
    "output_port": "vector",
    "output_globs": ("validated_vector.gpkg", "qa_errors.gpkg", "geometry_qa_report.csv"),
    "memory_factor": 2.0,
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "repair",
            "label": "QA action",
            "options": [
                ("Validate and repair invalid geometries", "repair"),
                ("Validate only (filter out invalid features)", "validate_filter"),
                ("Validate only (keep all, tag qa_valid / qa_reason)", "validate_tag"),
            ],
            "description": "Whether invalid geometries are repaired, dropped, or tagged in place.",
            "impact": "Repair fixes self-intersections with shapely.make_valid.",
            "group": "QA",
        },
        "remove_duplicates": {
            "type": "bool",
            "default": True,
            "label": "Remove repeated consecutive vertices",
            "description": "Strip duplicate consecutive vertices using the tolerance below.",
            "impact": "Cleans redundant coordinates produced by digitization or format conversions.",
            "group": "Repair",
        },
        "vertex_tolerance": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Vertex cleanup tolerance",
            "description": "Tolerance in CRS units for removing consecutive duplicate points (0 = exact duplicates).",
            "impact": "Only applied when Remove repeated vertices is enabled.",
            "group": "Repair",
        },
        "drop_empty": {
            "type": "bool",
            "default": True,
            "label": "Drop null and empty geometries",
            "description": "Remove rows whose geometry is missing or empty after cleanup.",
            "impact": "Guarantees every exported feature has a valid spatial geometry.",
            "group": "QA",
        },
    },
}


def barrier_validate_repair(ctx: dict) -> dict:
    """Audit vector validity, optionally repair geometries, and emit QA report."""
    import pyogrio
    import shapely

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    in_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a vector layer wired to Vector")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input file not found: {src_path}")

    mode = str(ctx.get("mode", "repair") or "repair").strip().lower()
    remove_dups = bool(ctx.get("remove_duplicates", True))
    tol = float(ctx.get("vertex_tolerance", 0.0) or 0.0)
    drop_empty = bool(ctx.get("drop_empty", True))

    gdf = pyogrio.read_dataframe(str(src_path))
    geom_col = gdf.geometry.name

    report_rows: list[dict] = []
    out_gdf = gdf.copy()
    valid_flags: list[bool] = []
    reasons: list[str] = []
    repaired_flags: list[bool] = []
    new_geoms: list = []

    for idx, geom in enumerate(out_gdf[geom_col].tolist()):
        if geom is None or geom.is_empty:
            valid_flags.append(False)
            reasons.append("Null or empty geometry")
            repaired_flags.append(False)
            new_geoms.append(geom)
            report_rows.append({"feature_index": idx, "status": "invalid", "repaired": False, "reason": "Null or empty geometry"})
            continue

        is_ok = bool(geom.is_valid)
        reason = "Valid Geometry" if is_ok else str(shapely.is_valid_reason(geom))
        work = geom
        did_repair = False

        if remove_dups:
            try:
                cleaned = shapely.remove_repeated_points(work, tolerance=tol)
                if not cleaned.is_empty:
                    work = cleaned
            except Exception:
                pass

        if mode == "repair" and not is_ok:
            fixed = shapely.make_valid(work)
            if fixed is not None and not fixed.is_empty and fixed.is_valid:
                work = fixed
                did_repair = True
            elif remove_dups:
                did_repair = bool(work.is_valid)

        final_valid = bool(work is not None and not work.is_empty and work.is_valid)
        valid_flags.append(final_valid)
        reasons.append(reason)
        repaired_flags.append(did_repair)
        new_geoms.append(work)
        if not is_ok or did_repair:
            report_rows.append(
                {
                    "feature_index": idx,
                    "status": "repaired" if did_repair else ("valid" if final_valid else "invalid"),
                    "repaired": did_repair,
                    "reason": reason,
                }
            )

    invalid_gdf = out_gdf.loc[[not flag for flag in valid_flags]].copy()
    out_gdf[geom_col] = new_geoms
    out_gdf["qa_valid"] = valid_flags
    out_gdf["qa_repaired"] = repaired_flags
    out_gdf["qa_reason"] = reasons

    if mode == "validate_filter":
        out_gdf = out_gdf[out_gdf["qa_valid"]].copy()
    elif drop_empty:
        mask_nonempty = out_gdf[geom_col].notna() & ~out_gdf[geom_col].is_empty
        out_gdf = out_gdf[mask_nonempty].copy()

    out_vec = Path(scoped_file(ctx, "validated_vector.gpkg"))
    err_vec = Path(scoped_file(ctx, "qa_errors.gpkg"))
    out_csv = Path(scoped_file(ctx, "geometry_qa_report.csv"))
    out_vec.parent.mkdir(parents=True, exist_ok=True)

    pyogrio.write_dataframe(out_gdf, str(out_vec), driver="GPKG", layer="validated_vector")
    if not invalid_gdf.empty:
        invalid_gdf["qa_reason"] = [r for ok, r in zip(valid_flags, reasons, strict=True) if not ok]
        pyogrio.write_dataframe(invalid_gdf, str(err_vec), driver="GPKG", layer="qa_errors")

    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["feature_index", "status", "repaired", "reason"])
        writer.writeheader()
        for row in report_rows:
            writer.writerow(row)
        if not report_rows:
            writer.writerow({"feature_index": "-", "status": "all_valid", "repaired": False, "reason": "0 topology issues"})

    prov_doc = provenance.build_provenance(ctx, "validated_vector.gpkg")
    provenance.embed_gpkg_metadata(out_vec, prov_doc)
    provenance.write_sidecar(
        out_vec,
        prov_doc,
        {
            "mode": mode,
            "total_input": len(gdf),
            "repaired": sum(1 for r in repaired_flags if r),
            "remaining_invalid": sum(1 for v in valid_flags if not v),
        },
    )
    payload: dict = {
        "file": str(out_vec),
        "kind": "Validated Vector",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
    remaining = sum(1 for v in valid_flags if not v)
    if remaining:
        payload["warnings"] = [f"{NODE_NAME}: {remaining} invalid feature(s) could not be repaired automatically."]
    return payload
