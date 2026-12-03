# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Overlay Vector (intersection, difference, union, symmetric difference)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.transform.overlay_vector"
NODE_NAME = "Overlay Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Overlay Vector</b> -- Spatial Set Operations (A &amp; B)<br><br>"
    "Combines two vector layers using standard GIS overlay operations: "
    "<code>Intersection</code>, <code>Difference</code>, <code>Union</code>, "
    "or <code>Symmetric Difference</code>.<br><br>"
    "<b>How it works:</b> Reprojects <b>Layer B</b> to match <b>Layer A</b> "
    "automatically, repairs invalid geometries when enabled, and computes the "
    "geometric overlay along with combined attribute tables.<br><br>"
    "<b>Tips:</b> Use <b>Difference</b> to subtract exclusion areas (waterways, "
    "roads, buildings) from treatment zones, or <b>Intersection</b> to combine "
    "soil types with management boundaries."
)

INPUTS = (
    PortDef(PortType.VECTOR, name="Layer A"),
    PortDef(PortType.VECTOR, name="Layer B"),
)
OUTPUTS = (PortType.VECTOR,)

_OPERATIONS = ("intersection", "difference", "union", "symmetric_difference")

PROCESSING_SPECS = {
    "barrier_task": "barrier_overlay_vector",
    "input_ports": ("vector", "vector"),
    "output_files": {"vector": "overlay_vector.gpkg"},
    "output_port": "vector",
    "output_globs": ("overlay_vector.gpkg",),
    "memory_factor": 2.5,
    "config_schema": {
        "operation": {
            "type": "str",
            "default": "intersection",
            "label": "Overlay operation",
            "options": [
                ("Intersection (A and B)", "intersection"),
                ("Difference (A minus B)", "difference"),
                ("Union (A or B)", "union"),
                ("Symmetric Difference (A xor B)", "symmetric_difference"),
            ],
            "option_hints": {
                "intersection": "Keeps only the overlapping areas shared by both Layer A and Layer B, combining attributes from both.",
                "difference": "Subtracts Layer B from Layer A (punches holes or removes excluded regions).",
                "union": "Keeps every area from Layer A and Layer B, splitting overlaps into separate pieces with combined attributes.",
                "symmetric_difference": "Keeps only the non-overlapping areas belonging exclusively to Layer A or exclusively to Layer B.",
            },
            "description": "Geometric set operation applied between Layer A and Layer B.",
            "impact": "Determines which overlapping and non-overlapping regions remain in the output GeoPackage.",
            "group": "Overlay",
        },
        "keep_geom_type": {
            "type": "bool",
            "default": True,
            "label": "Keep primary geometry type only",
            "description": "Filter out degenerate lower-dimension slivers (points/lines produced where polygon boundaries merely touch).",
            "impact": "Recommended for clean GeoPackage layers without mixed GeometryCollection features.",
            "group": "Overlay",
        },
        "make_valid": {
            "type": "bool",
            "default": True,
            "label": "Repair invalid geometries first",
            "description": "Fix self-intersecting rings before executing the overlay.",
            "impact": "Avoids GEOS topology exceptions on complex polygons.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _sanitize_fid_column(gdf):
    """Rename any literal 'fid' column so GeoPackage primary-key export never clashes."""
    geom_col = gdf.geometry.name
    renames = {
        col: f"src_{col}"
        for col in gdf.columns
        if col != geom_col and str(col).lower() == "fid"
    }
    return gdf.rename(columns=renames) if renames else gdf


def barrier_overlay_vector(ctx: dict) -> dict:
    """Compute geometric overlay between Layer A and Layer B."""
    import geopandas as gpd
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    a_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    b_raw = str(ctx.get("in1_path") or "").strip()
    if not a_raw:
        raise RuntimeError("Overlay Vector requires a vector layer wired to Layer A")
    if not b_raw:
        raise RuntimeError("Overlay Vector requires a vector layer wired to Layer B")

    a_path = Path(a_raw)
    b_path = Path(b_raw)
    if not a_path.is_file():
        raise RuntimeError(f"Overlay Vector: Layer A file not found: {a_path}")
    if not b_path.is_file():
        raise RuntimeError(f"Overlay Vector: Layer B file not found: {b_path}")

    operation = str(ctx.get("operation", "intersection") or "intersection").strip().lower()
    if operation not in _OPERATIONS:
        raise RuntimeError(
            f"Overlay Vector: unsupported operation {operation!r}; "
            f"expected one of {', '.join(_OPERATIONS)}"
        )
    keep_geom_type = bool(ctx.get("keep_geom_type", True))
    make_valid = bool(ctx.get("make_valid", True))

    gdf_a = pyogrio.read_dataframe(str(a_path))
    gdf_b = pyogrio.read_dataframe(str(b_path))
    if gdf_a.empty:
        raise RuntimeError("Overlay Vector: Layer A contains 0 features")
    if gdf_b.empty:
        raise RuntimeError("Overlay Vector: Layer B contains 0 features")

    warnings: list[str] = []
    if gdf_a.crs is not None and gdf_b.crs is not None:
        crs_a = pyproj.CRS.from_user_input(gdf_a.crs)
        crs_b = pyproj.CRS.from_user_input(gdf_b.crs)
        if crs_a != crs_b:
            gdf_b = gdf_b.to_crs(crs_a)
    elif gdf_a.crs is not None and gdf_b.crs is None:
        warnings.append(
            "Overlay Vector: Layer B has no CRS; assuming same coordinate system as Layer A."
        )
        gdf_b = gdf_b.set_crs(gdf_a.crs)
    elif gdf_a.crs is None and gdf_b.crs is not None:
        warnings.append(
            "Overlay Vector: Layer A has no CRS; assuming same coordinate system as Layer B."
        )
        gdf_b = gdf_b.set_crs(None, allow_override=True)

    result = gpd.overlay(
        gdf_a,
        gdf_b,
        how=operation,
        keep_geom_type=keep_geom_type,
        make_valid=make_valid,
    )
    result = result.loc[(~result.geometry.isna()) & (~result.geometry.is_empty)].copy()
    result = _sanitize_fid_column(result).reset_index(drop=True)
    if result.empty:
        warnings.append(
            f"Overlay Vector ({operation}): produced 0 non-empty features; wrote empty layer."
        )

    out_path = Path(scoped_file(ctx, "overlay_vector.gpkg"))
    tmp_path = out_path.with_name("overlay_vector.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            result, str(tmp_path), driver="GPKG", layer="overlay_vector"
        )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "overlay_vector.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_a": str(a_path),
            "source_b": str(b_path),
            "operation": operation,
            "keep_geom_type": keep_geom_type,
            "feature_count": len(result),
            "crs": str(result.crs) if result.crs else None,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": f"Vector Overlay ({operation.replace('_', ' ').title()})",
        "node": NODE_ID,
        "count": len(result),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
