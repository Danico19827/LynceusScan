# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Edit Vector (interactive satellite-map editor for existing vector layers)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType
from lynceus.nodes.vector.draw_polygons import (
    feature_area_m2,
    normalize_feature_collection,
    resolve_target_crs,
)

NODE_ID = "lynceus.nodes.vector.edit_vector"
NODE_NAME = "Edit Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Geometry"

NODE_DESCRIPTION = (
    "<b>Edit Vector</b> -- Visually Edit, Filter, &amp; Cut Existing Polygons<br><br>"
    "Connect any upstream vector layer (such as an imported Shapefile, GeoPackage "
    "of provinces/parcels, or filtered OGC download) and click <b>Edit on Map...</b> "
    "to inspect, delete unwanted polygons, move or insert vertices, smooth curves, "
    "or split polygons on a satellite basemap.<br><br>"
    "<b>How it works:</b> If you haven't edited on the map yet, the upstream vector "
    "passes cleanly through; once you apply edits in the map editor, the modified "
    "polygons and their original attributes are saved as a GeoPackage."
)

INPUTS = (PortDef(PortType.VECTOR, name="Vector", required=True),)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_edit_vector",
    "input_ports": ("vector",),
    "output_files": {"vector": "edited_vector.gpkg"},
    "output_port": "vector",
    "output_globs": ("edited_vector.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "basemap": {
            "type": "str",
            "default": "satellite",
            "label": "Basemap layer",
            "options": [
                ("Satellite Hi-Res (Esri)", "satellite"),
                ("Satellite 10m (EOX Sentinel-2)", "satellite_eox"),
                ("Satellite Daily (NASA VIIRS)", "satellite_daily"),
                ("Streets (OpenStreetMap)", "osm"),
                ("Topographic (OpenTopoMap)", "topo"),
                ("Terrain & Paths (CyclOSM)", "cyclosm"),
            ],
            "description": "Default background imagery shown when opening the map editor.",
            "group": "Map",
        },
        "group_by_label": {
            "type": "bool",
            "default": False,
            "label": "Group polygons by label",
            "description": "Dissolve polygons sharing the same label into a single MultiPolygon feature.",
            "group": "Output",
        },
        "target_crs": {
            "type": "str",
            "default": "match",
            "label": "Output CRS ('match' = keep input, 'auto' = UTM)",
            "description": (
                "Leave as 'match' to preserve the connected input vector CRS, use 'auto' "
                "for local WGS 84 / UTM, or enter an explicit EPSG code (e.g. EPSG:4326)."
            ),
            "group": "Output",
        },
    },
}

_RESERVED_PROP_KEYS = {"geometry", "fid", "ogc_fid"}


def barrier_edit_vector(ctx: dict) -> dict:
    """Materialize manually edited polygons or pass through the upstream vector."""
    import geopandas as gpd
    import pyogrio
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    src_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    fc = normalize_feature_collection(ctx.get("features_geojson"))
    feats = fc["features"]

    dst = Path(scoped_file(ctx, "edited_vector.gpkg"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("edited_vector.tmp.gpkg")

    if not feats:
        if not src_raw or not Path(src_raw).is_file():
            raise RuntimeError(
                f"{NODE_NAME}: connected Vector input file not found and no polygons edited."
            )
        gdf = pyogrio.read_dataframe(str(src_raw))
        raw_crs = str(ctx.get("target_crs", "match") or "match").strip()
        if raw_crs.lower() not in ("match", "auto", ""):
            if gdf.crs is not None:
                gdf = gdf.to_crs(raw_crs)
        pyogrio.write_dataframe(gdf, str(tmp), driver="GPKG", layer="edited_vector")
        tmp.replace(dst)

        prov_doc = provenance.build_provenance(ctx, "edited_vector.gpkg")
        provenance.embed_gpkg_metadata(dst, prov_doc)
        provenance.write_sidecar(
            dst,
            prov_doc,
            {
                "layer": "edited_vector",
                "features": len(gdf),
                "edited": False,
                "source": str(src_raw),
            },
        )
        return {"file": str(dst), "kind": "Vector", "node": NODE_ID}

    src_crs_str = ""
    if src_raw and Path(src_raw).is_file():
        try:
            info = pyogrio.read_info(str(src_raw))
            src_crs_str = str(info.get("crs") or "").strip()
        except Exception:
            src_crs_str = ""

    raw_crs = str(ctx.get("target_crs", "match") or "match").strip()
    if raw_crs.lower() == "match":
        target_crs = src_crs_str or resolve_target_crs(fc, "auto")
    else:
        target_crs = resolve_target_crs(fc, raw_crs)

    rows: list[dict] = []
    warnings: list[str] = []
    for idx, feat in enumerate(feats, start=1):
        geom = shape(feat["geometry"])
        if not geom.is_valid:
            geom = geom.buffer(0)
            warnings.append(f"Polygon #{idx} had self-intersections and was repaired.")
        if geom.is_empty:
            continue
        props = dict(feat.get("properties") or {})
        clean_row: dict = {}
        for k, v in props.items():
            kl = str(k).lower()
            if kl in _RESERVED_PROP_KEYS:
                continue
            clean_row[str(k)] = v
        label = str(props.get("label") or props.get("name") or f"Polygon {idx}").strip()
        area_m2 = feature_area_m2(feat)
        clean_row["label"] = label
        clean_row["area_m2"] = round(area_m2, 2)
        clean_row["area_ha"] = round(area_m2 / 10_000.0, 4)
        clean_row["geometry"] = geom
        rows.append(clean_row)

    if not rows:
        raise RuntimeError(f"{NODE_NAME}: all edited polygons were empty.")

    if bool(ctx.get("group_by_label", False)):
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row["label"], []).append(row)
        merged_rows: list[dict] = []
        for label, group_items in grouped.items():
            union_geom = unary_union([r["geometry"] for r in group_items])
            total_m2 = sum(r["area_m2"] for r in group_items)
            base = {k: v for k, v in group_items[0].items() if k != "geometry"}
            base["label"] = label
            base["parts"] = len(group_items)
            base["area_m2"] = round(total_m2, 2)
            base["area_ha"] = round(total_m2 / 10_000.0, 4)
            base["geometry"] = union_geom
            merged_rows.append(base)
        rows = merged_rows

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    if target_crs and target_crs.upper() != "EPSG:4326":
        import numpy as np
        import shapely

        gdf_proj = gdf.to_crs(target_crs)
        if np.isfinite(shapely.get_coordinates(gdf_proj.geometry)).all():
            gdf = gdf_proj
        else:
            warnings.append(
                f"Reprojection to {target_crs} produced non-finite coordinates; kept EPSG:4326."
            )
            target_crs = "EPSG:4326"

    pyogrio.write_dataframe(gdf, str(tmp), driver="GPKG", layer="edited_vector")
    tmp.replace(dst)

    prov_doc = provenance.build_provenance(ctx, "edited_vector.gpkg")
    provenance.embed_gpkg_metadata(dst, prov_doc)
    provenance.write_sidecar(
        dst,
        prov_doc,
        {
            "layer": "edited_vector",
            "features": len(gdf),
            "edited": True,
            "group_by_label": bool(ctx.get("group_by_label", False)),
            "target_crs": target_crs or "EPSG:4326",
        },
    )
    payload: dict = {"file": str(dst), "kind": "Vector", "node": NODE_ID}
    if warnings:
        payload["warnings"] = warnings
    return payload
