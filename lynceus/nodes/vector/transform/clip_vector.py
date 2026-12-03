# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Clip Vector (clip a target vector layer by a mask vector layer)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.transform.clip_vector"
NODE_NAME = "Clip Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Clip Vector</b> -- Cookie-Cut Vector Features by Mask Polygon<br><br>"
    "Trims points, lines, or polygons from <b>Target Vector</b> so only the "
    "portions falling inside <b>Clip Mask</b> remain, preserving all target "
    "attributes intact.<br><br>"
    "<b>How it works:</b> Automatically reprojects the Clip Mask to match the "
    "Target Vector CRS when they differ, optionally repairs invalid geometries, "
    "and clips every target feature to the mask boundary.<br><br>"
    "<b>Tips:</b> Wire a study area or parcel boundary into <b>Clip Mask</b> "
    "to extract only roads, trees, or zones inside your project footprint."
)

INPUTS = (
    PortDef(PortType.VECTOR, name="Target Vector"),
    PortDef(PortType.VECTOR, name="Clip Mask"),
)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_clip_vector",
    "input_ports": ("vector", "vector"),
    "output_files": {"vector": "clipped_vector.gpkg"},
    "output_port": "vector",
    "output_globs": ("clipped_vector.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "keep_geom_type": {
            "type": "bool",
            "default": False,
            "label": "Keep original geometry type only",
            "description": "Drop degenerate lower-dimension slivers (for example lines or points created when polygon edges touch the mask).",
            "impact": "Enable to guarantee clean polygon-only outputs when clipping polygon layers.",
            "group": "Clip",
        },
        "make_valid": {
            "type": "bool",
            "default": True,
            "label": "Repair invalid geometries first",
            "description": "Automatically fix self-intersections in target and mask layers before clipping.",
            "impact": "Prevents topology errors on digitized or external polygons.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _clean_geometries(gdf, make_valid: bool):
    import shapely

    if not make_valid or gdf.empty:
        return gdf
    invalid = ~gdf.geometry.is_valid
    if bool(invalid.any()):
        out = gdf.copy()
        out.loc[invalid, out.geometry.name] = shapely.make_valid(
            out.loc[invalid, out.geometry.name].to_numpy()
        )
        return out
    return gdf


def barrier_clip_vector(ctx: dict) -> dict:
    """Clip Target Vector by Clip Mask with automatic CRS alignment."""
    import geopandas as gpd
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    target_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    mask_raw = str(ctx.get("in1_path") or "").strip()
    if not target_raw:
        raise RuntimeError(
            "Clip Vector requires a vector layer wired to Target Vector"
        )
    if not mask_raw:
        raise RuntimeError("Clip Vector requires a vector layer wired to Clip Mask")

    target_path = Path(target_raw)
    mask_path = Path(mask_raw)
    if not target_path.is_file():
        raise RuntimeError(
            f"Clip Vector: Target Vector file not found: {target_path}"
        )
    if not mask_path.is_file():
        raise RuntimeError(f"Clip Vector: Clip Mask file not found: {mask_path}")

    keep_geom_type = bool(ctx.get("keep_geom_type", False))
    make_valid = bool(ctx.get("make_valid", True))

    target_gdf = pyogrio.read_dataframe(str(target_path))
    mask_gdf = pyogrio.read_dataframe(str(mask_path))
    if target_gdf.empty:
        raise RuntimeError("Clip Vector: Target Vector contains 0 features")
    if mask_gdf.empty:
        raise RuntimeError("Clip Vector: Clip Mask contains 0 features")

    warnings: list[str] = []
    if target_gdf.crs is not None and mask_gdf.crs is not None:
        t_crs = pyproj.CRS.from_user_input(target_gdf.crs)
        m_crs = pyproj.CRS.from_user_input(mask_gdf.crs)
        if t_crs != m_crs:
            mask_gdf = mask_gdf.to_crs(t_crs)
    elif target_gdf.crs is not None and mask_gdf.crs is None:
        warnings.append(
            "Clip Vector: Clip Mask has no CRS; assuming same coordinate system as Target Vector."
        )
        mask_gdf = mask_gdf.set_crs(target_gdf.crs)
    elif target_gdf.crs is None and mask_gdf.crs is not None:
        warnings.append(
            "Clip Vector: Target Vector has no CRS; assuming same coordinate system as Clip Mask."
        )
        mask_gdf = mask_gdf.set_crs(None, allow_override=True)

    target_gdf = _clean_geometries(target_gdf, make_valid)
    mask_gdf = _clean_geometries(mask_gdf, make_valid)

    clipped = gpd.clip(target_gdf, mask_gdf, keep_geom_type=keep_geom_type)
    clipped = clipped.loc[(~clipped.geometry.isna()) & (~clipped.geometry.is_empty)].copy()
    clipped = clipped.reset_index(drop=True)
    if clipped.empty:
        warnings.append(
            "Clip Vector: no Target Vector features intersect the Clip Mask; wrote empty layer."
        )

    out_path = Path(scoped_file(ctx, "clipped_vector.gpkg"))
    tmp_path = out_path.with_name("clipped_vector.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            clipped, str(tmp_path), driver="GPKG", layer="clipped_vector"
        )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "clipped_vector.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_target": str(target_path),
            "source_mask": str(mask_path),
            "keep_geom_type": keep_geom_type,
            "feature_count": len(clipped),
            "crs": str(clipped.crs) if clipped.crs else None,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Clipped Vector",
        "node": NODE_ID,
        "count": len(clipped),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
