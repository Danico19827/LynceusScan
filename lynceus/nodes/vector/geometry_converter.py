# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Geometry Type Converter (Polygons <-> Lines, Centroids, Vertices, Points -> Line)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.geometry_converter"
NODE_NAME = "Geometry Type Converter"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Geometry"

NODE_DESCRIPTION = (
    "<b>Geometry Type Converter</b> -- Transform Vector Geometry Types<br><br>"
    "Converts vector geometries cleanly between types: extract polygon boundaries "
    "as lines, polygonize closed line networks, derive centroids or guaranteed "
    "interior label points (<code>point_on_surface</code>), extract numbered vertices, "
    "or connect ordered points into trajectories/lines.<br><br>"
    "<b>How it works:</b> Applies exact GEOS/Shapely conversions while carrying "
    "feature attributes forward into a GeoPackage.<br><br>"
    "<b>Tips:</b> Use <b>Point on Surface</b> instead of Centroid when labeling "
    "concave or crescent-shaped parcels so label points never land outside."
)

INPUTS = (PortDef(PortType.VECTOR, name="Vector"),)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_geometry_converter",
    "input_ports": ("vector",),
    "output_files": {"vector": "converted_geometry.gpkg"},
    "output_port": "vector",
    "output_globs": ("converted_geometry.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "operation": {
            "type": "str",
            "default": "centroids",
            "label": "Conversion operation",
            "options": [
                ("Geometries -> Centroids", "centroids"),
                ("Geometries -> Point on Surface (guaranteed inside)", "point_on_surface"),
                ("Polygons -> Boundary Lines", "polygon_to_lines"),
                ("Lines -> Polygons (Polygonize closed loops)", "lines_to_polygons"),
                ("Geometries -> Vertices (Points with vertex_idx)", "extract_vertices"),
                ("Points -> LineString (grouped & ordered)", "points_to_line"),
            ],
            "description": "Geometric conversion applied to the input vector layer.",
            "impact": "Changes the output geometry dimension while preserving attributes where 1:1.",
            "group": "Conversion",
        },
        "group_by": {
            "type": "str",
            "default": "",
            "label": "Group column (Points -> Line)",
            "description": "Optional attribute column grouping points into separate lines.",
            "impact": "Leave blank to connect all points into one line.",
            "group": "Points to Line",
            "visible_when": {"operation": "points_to_line"},
        },
        "order_by": {
            "type": "str",
            "default": "",
            "label": "Order column (Points -> Line)",
            "description": "Optional timestamp or sequence column defining vertex order.",
            "impact": "Sorts points inside each group before building the LineString.",
            "group": "Points to Line",
            "visible_when": {"operation": "points_to_line"},
        },
    },
}


def barrier_geometry_converter(ctx: dict) -> dict:
    """Convert vector features between point, line, and polygon geometry types."""
    import geopandas as gpd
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

    op = str(ctx.get("operation", "centroids") or "centroids").strip().lower()
    gdf = pyogrio.read_dataframe(str(src_path))
    geom_col = gdf.geometry.name

    if op == "centroids":
        out_gdf = gdf.copy()
        out_gdf[geom_col] = out_gdf.geometry.centroid
    elif op == "point_on_surface":
        out_gdf = gdf.copy()
        out_gdf[geom_col] = shapely.point_on_surface(out_gdf.geometry.to_numpy())
    elif op == "polygon_to_lines":
        out_gdf = gdf.copy()
        out_gdf[geom_col] = out_gdf.geometry.boundary
        out_gdf = out_gdf[~out_gdf.geometry.is_empty].copy()
    elif op == "lines_to_polygons":
        lines = [g for g in gdf.geometry.tolist() if g is not None and not g.is_empty]
        polys = list(shapely.polygonize(lines).geoms) if lines else []
        out_gdf = gpd.GeoDataFrame(
            {"polygon_id": list(range(len(polys)))},
            geometry=polys,
            crs=gdf.crs,
        )
    elif op == "extract_vertices":
        attr_cols = [c for c in gdf.columns if c != geom_col]
        rows = []
        for src_idx, row in gdf.iterrows():
            geom = row[geom_col]
            if geom is None or geom.is_empty:
                continue
            coords = shapely.get_coordinates(geom, include_z=shapely.has_z(geom))
            base_attrs = {c: row[c] for c in attr_cols}
            for v_idx, c in enumerate(coords):
                rec = dict(base_attrs)
                rec["source_fid"] = src_idx
                rec["vertex_idx"] = v_idx
                rec[geom_col] = shapely.Point(*c)
                rows.append(rec)
        out_gdf = gpd.GeoDataFrame(rows, geometry=geom_col, crs=gdf.crs) if rows else gdf.iloc[0:0].copy()
    elif op == "points_to_line":
        group_col = str(ctx.get("group_by", "") or "").strip()
        order_col = str(ctx.get("order_by", "") or "").strip()
        if group_col and group_col not in gdf.columns:
            raise RuntimeError(f"{NODE_NAME}: unknown group_by column {group_col!r}")
        if order_col and order_col not in gdf.columns:
            raise RuntimeError(f"{NODE_NAME}: unknown order_by column {order_col!r}")
        work = gdf.sort_values(order_col, kind="mergesort") if order_col else gdf
        groups = work.groupby(group_col, dropna=False, sort=False) if group_col else [(None, work)]
        line_rows = []
        for key, sub in groups:
            pts = [
                (float(g.x), float(g.y)) if not shapely.has_z(g) else (float(g.x), float(g.y), float(g.z))
                for g in sub.geometry.tolist()
                if g is not None and not g.is_empty and g.geom_type == "Point"
            ]
            if len(pts) < 2:
                continue
            rec = {"vertex_count": len(pts), geom_col: shapely.LineString(pts)}
            if group_col:
                rec[group_col] = key
            line_rows.append(rec)
        out_gdf = gpd.GeoDataFrame(line_rows, geometry=geom_col, crs=gdf.crs) if line_rows else gdf.iloc[0:0].copy()
    else:
        raise RuntimeError(f"{NODE_NAME}: unsupported operation {op!r}")

    out_path = Path(scoped_file(ctx, "converted_geometry.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(out_gdf, str(out_path), driver="GPKG", layer="converted_geometry")

    prov_doc = provenance.build_provenance(ctx, "converted_geometry.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(out_path, prov_doc, {"operation": op, "features": len(out_gdf)})
    return {
        "file": str(out_path),
        "kind": f"Converted Geometry ({op})",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
