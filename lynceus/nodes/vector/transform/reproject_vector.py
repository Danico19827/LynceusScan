# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Reproject Vector (transform vector geometries to a target CRS)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.transform.reproject_vector"
NODE_NAME = "Reproject Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Reproject Vector</b> -- Transform Coordinate Reference System<br><br>"
    "Transforms every geometry in a vector layer to a new Coordinate Reference "
    "System (EPSG code, WKT, or PROJ string) while preserving all attributes.<br><br>"
    "<b>How it works:</b> Reads the input layer CRS (or applies an optional "
    "source CRS override when the file lacks projection metadata) and transforms "
    "coordinates accurately using PROJ.<br><br>"
    "<b>Tips:</b> Reproject WGS84 layers (<code>EPSG:4326</code>) to your local "
    "UTM zone (for example <code>EPSG:32719</code> or <code>EPSG:32614</code>) "
    "before computing meter-based buffers or interpolation grids."
)

INPUTS = (PortType.VECTOR,)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_reproject_vector",
    "input_ports": ("vector",),
    "output_files": {"vector": "reprojected_vector.gpkg"},
    "output_port": "vector",
    "output_globs": ("reprojected_vector.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "target_crs": {
            "type": "str",
            "default": "EPSG:4326",
            "label": "Target CRS (EPSG or WKT)",
            "description": "Destination Coordinate Reference System, such as EPSG:4326, EPSG:32719, or a full WKT string.",
            "impact": "All feature coordinates are transformed into this projection.",
            "group": "Projection",
        },
        "source_crs_override": {
            "type": "str",
            "default": "",
            "label": "Assign / override source CRS (optional)",
            "description": "Optional CRS assigned to the input layer before reprojecting (useful when an external file has no CRS metadata).",
            "impact": "Leave blank to trust the input file's embedded CRS.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def barrier_reproject_vector(ctx: dict) -> dict:
    """Reproject a vector layer to the requested EPSG/WKT CRS."""
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    src_raw = str(ctx.get("vector_path") or ctx.get("in0_path") or "").strip()
    if not src_raw:
        raise RuntimeError("Reproject Vector requires a vector layer wired to Vector")
    src_path = Path(src_raw)
    if not src_path.is_file():
        raise RuntimeError(
            f"Reproject Vector: input vector file not found: {src_path}"
        )

    target_crs_str = str(ctx.get("target_crs", "") or "").strip()
    if not target_crs_str:
        raise RuntimeError("Reproject Vector: Target CRS cannot be blank")
    try:
        dst_crs = pyproj.CRS.from_user_input(target_crs_str)
    except Exception as exc:
        raise RuntimeError(
            f"Reproject Vector: invalid target_crs {target_crs_str!r} ({exc})"
        ) from exc

    override_str = str(ctx.get("source_crs_override", "") or "").strip()
    gdf = pyogrio.read_dataframe(str(src_path))
    if gdf.empty:
        raise RuntimeError("Reproject Vector: input vector layer contains 0 features")

    warnings: list[str] = []
    if override_str:
        try:
            src_crs = pyproj.CRS.from_user_input(override_str)
        except Exception as exc:
            raise RuntimeError(
                f"Reproject Vector: invalid source_crs_override {override_str!r} ({exc})"
            ) from exc
        gdf = gdf.set_crs(src_crs, allow_override=True)
    elif gdf.crs is None:
        raise RuntimeError(
            "Reproject Vector: input vector has no CRS. Set 'Assign / override source CRS' "
            "or provide a georeferenced layer."
        )

    src_crs_obj = pyproj.CRS.from_user_input(gdf.crs)
    if src_crs_obj != dst_crs:
        out_gdf = gdf.to_crs(dst_crs)
    else:
        out_gdf = gdf.copy()
        warnings.append(
            f"Reproject Vector: input already uses {dst_crs.to_string()}; copied without reprojection."
        )

    out_path = Path(scoped_file(ctx, "reprojected_vector.gpkg"))
    tmp_path = out_path.with_name("reprojected_vector.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            out_gdf, str(tmp_path), driver="GPKG", layer="reprojected_vector"
        )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "reprojected_vector.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_vector": str(src_path),
            "source_crs": src_crs_obj.to_string(),
            "target_crs": dst_crs.to_string(),
            "feature_count": len(out_gdf),
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Reprojected Vector",
        "node": NODE_ID,
        "count": len(out_gdf),
        "crs": dst_crs.to_string(),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
