# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Multipart <-> Singlepart (Explode islands or Collect into Multi*)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.multipart_singlepart"
NODE_NAME = "Multipart <-> Singlepart"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Geometry"

NODE_DESCRIPTION = (
    "<b>Multipart &lt;-&gt; Singlepart</b> -- Explode Islands or Collect Groups<br><br>"
    "Converts multi-part geometries (<code>MultiPolygon</code>, <code>MultiLineString</code>, "
    "<code>MultiPoint</code>) into individual single-part rows (<b>Explode</b>), or "
    "groups single-part geometries sharing an attribute key into multi-part features "
    "without dissolving shared boundaries (<b>Collect</b>).<br><br>"
    "<b>How it works:</b> Preserves attribute columns and CRS into a clean GeoPackage.<br><br>"
    "<b>Tips:</b> Use <b>Explode</b> right after <i>Dissolve Vector</i> or "
    "<i>Polygonize Raster</i> to measure or filter disconnected islands individually."
)

INPUTS = (PortDef(PortType.VECTOR, name="Vector"),)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_multipart_singlepart",
    "input_ports": ("vector",),
    "output_files": {"vector": "multipart_singlepart.gpkg"},
    "output_port": "vector",
    "output_globs": ("multipart_singlepart.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "explode",
            "label": "Conversion mode",
            "options": [
                ("Explode Multipart -> Singlepart rows", "explode"),
                ("Collect Singlepart -> Multipart by key", "collect"),
            ],
            "description": "Split multi-part shapes into separate features or group features by key.",
            "impact": "Explode expands row count; Collect collapses rows without merging boundaries.",
            "group": "Geometry",
        },
        "group_by": {
            "type": "str",
            "default": "",
            "label": "Group column(s) (blank = all into one)",
            "description": "Comma-separated attribute column(s) used to group geometries in Collect mode.",
            "impact": "Leave blank to collect the entire layer into one multi-geometry feature.",
            "group": "Collect",
            "visible_when": {"mode": "collect"},
        },
    },
}


def barrier_multipart_singlepart(ctx: dict) -> dict:
    """Explode multipart geometries to singlepart or collect by attribute key."""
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

    mode = str(ctx.get("mode", "explode") or "explode").strip().lower()
    gdf = pyogrio.read_dataframe(str(src_path))
    geom_col = gdf.geometry.name

    if mode == "collect":
        raw_cols = [c.strip() for c in str(ctx.get("group_by", "") or "").split(",") if c.strip()]
        missing = [c for c in raw_cols if c not in gdf.columns]
        if missing:
            raise RuntimeError(f"{NODE_NAME}: unknown group_by column(s): {', '.join(missing)}")
        if raw_cols:
            records = []
            for keys, sub in gdf.groupby(raw_cols, dropna=False, sort=False):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                row = dict(zip(raw_cols, keys, strict=True))
                valid_geoms = [g for g in sub[geom_col].tolist() if g is not None and not g.is_empty]
                if not valid_geoms:
                    continue
                row[geom_col] = shapely.geometrycollections(valid_geoms) if len({g.geom_type for g in valid_geoms}) > 1 else _collect_same_family(valid_geoms, shapely)
                records.append(row)
            out_gdf = gpd.GeoDataFrame(records, geometry=geom_col, crs=gdf.crs) if records else gdf.iloc[0:0].copy()
        else:
            valid_geoms = [g for g in gdf[geom_col].tolist() if g is not None and not g.is_empty]
            coll = _collect_same_family(valid_geoms, shapely) if valid_geoms else None
            out_gdf = gpd.GeoDataFrame(
                {"part_count": [len(valid_geoms)]},
                geometry=[coll] if coll is not None else [],
                crs=gdf.crs,
            ) if coll is not None else gdf.iloc[0:0].copy()
    else:
        out_gdf = gdf.explode(index_parts=True, ignore_index=False).reset_index(drop=True)

    out_path = Path(scoped_file(ctx, "multipart_singlepart.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(out_gdf, str(out_path), driver="GPKG", layer="multipart_singlepart")

    prov_doc = provenance.build_provenance(ctx, "multipart_singlepart.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(out_path, prov_doc, {"mode": mode, "features": len(out_gdf)})
    return {
        "file": str(out_path),
        "kind": f"Vector ({mode})",
        "node": NODE_ID,
        "count": len(out_gdf),
    }


def _collect_same_family(geoms: list, shapely_mod):
    flat = []
    for g in geoms:
        if hasattr(g, "geoms"):
            flat.extend(list(g.geoms))
        else:
            flat.append(g)
    types = {g.geom_type for g in flat}
    if types <= {"Point"}:
        return shapely_mod.multipoints(flat)
    if types <= {"LineString"}:
        return shapely_mod.multilinestrings(flat)
    if types <= {"Polygon"}:
        return shapely_mod.multipolygons(flat)
    return shapely_mod.geometrycollections(flat)
