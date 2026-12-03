# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Input DXF (CAD vector and text annotation import)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.input_dxf"
NODE_NAME = "Input DXF (CAD)"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>Input DXF (CAD)</b> -- Import AutoCAD DXF Drawings<br><br>"
    "Imports geometry layers (<code>LINE</code>, <code>LWPOLYLINE</code>, "
    "<code>POLYLINE</code>, <code>CIRCLE</code>, <code>ARC</code>, <code>POINT</code>, "
    "<code>3DFACE</code>, exploded <code>INSERT</code> blocks) and text annotations "
    "(<code>TEXT</code>/<code>MTEXT</code>) from <code>.dxf</code> CAD files.<br><br>"
    "<b>How it works:</b> Preserves 3D Z coordinates, CAD layer names, colors, and "
    "block references on the Geometry output, while extracting text labels into a "
    "companion Annotations table.<br><br>"
    "<b>Tips:</b> Assign your project CRS (e.g. <code>EPSG:32719</code>) because DXF "
    "files rarely store coordinate system metadata."
)

INPUTS = ()
OUTPUTS = (
    PortDef(PortType.VECTOR, name="Geometries"),
    PortDef(PortType.TABLE, name="Annotations"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_input_dxf",
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "dxf_geometries.gpkg",
        "table": "dxf_annotations.csv",
    },
    "output_port": "vector",
    "output_globs": ("*/dxf_geometries.gpkg", "dxf_geometries.gpkg", "dxf_annotations.csv"),
    "input_file_key": "file_path",
    "session_file": "dxf_geometries.gpkg",
    "file_filters": "AutoCAD DXF files (*.dxf)",
    "memory_factor": 2.0,
    "config_schema": {
        "layer_filter": {
            "type": "str",
            "default": "",
            "label": "Filter CAD layers (comma-separated, blank = all)",
            "description": "Optional list of DXF layer names to keep (case-insensitive).",
            "impact": "Extracts only relevant drafting layers such as contours, parcels, or utilities.",
            "group": "CAD Filter",
        },
        "explode_blocks": {
            "type": "bool",
            "default": True,
            "label": "Explode CAD blocks (INSERT)",
            "description": "Expand block references into their underlying lines/polygons while tagging block_name.",
            "impact": "Recommended so survey symbols and standard CAD blocks become visible geometries.",
            "group": "CAD Options",
        },
        "assign_crs": {
            "type": "str",
            "default": "",
            "label": "Assign CRS (e.g. EPSG:32719)",
            "description": "Optional Coordinate Reference System assigned to the imported geometries.",
            "impact": "Allows CAD drawings without embedded projection tags to align cleanly in QGIS and overlays.",
            "group": "Projection",
        },
    },
}


def _dxf_entity_to_geom(entity, shapely_mod):
    etype = entity.dxftype()
    dxf = entity.dxf
    if etype == "POINT":
        loc = dxf.location
        return shapely_mod.Point(float(loc.x), float(loc.y), float(getattr(loc, "z", 0.0)))
    if etype == "LINE":
        s, e = dxf.start, dxf.end
        return shapely_mod.LineString([
            (float(s.x), float(s.y), float(getattr(s, "z", 0.0))),
            (float(e.x), float(e.y), float(getattr(e, "z", 0.0))),
        ])
    if etype == "LWPOLYLINE":
        elev = float(getattr(dxf, "elevation", 0.0) or 0.0)
        pts = [(float(p[0]), float(p[1]), elev) for p in entity.get_points("xy")]
        if len(pts) < 2:
            return None
        if entity.closed and len(pts) >= 3:
            if pts[0][:2] != pts[-1][:2]:
                pts.append(pts[0])
            return shapely_mod.Polygon(pts)
        return shapely_mod.LineString(pts)
    if etype == "POLYLINE":
        pts = [
            (float(v.dxf.location.x), float(v.dxf.location.y), float(getattr(v.dxf.location, "z", 0.0)))
            for v in entity.vertices
        ]
        if len(pts) < 2:
            return None
        if getattr(entity, "is_closed", False) and len(pts) >= 3:
            if pts[0][:2] != pts[-1][:2]:
                pts.append(pts[0])
            return shapely_mod.Polygon(pts)
        return shapely_mod.LineString(pts)
    if etype in {"3DFACE", "SOLID", "TRACE"}:
        corners = []
        for idx in range(4):
            pt = dxf.get(f"vtx{idx}", None)
            if pt is not None:
                corners.append((float(pt.x), float(pt.y), float(getattr(pt, "z", 0.0))))
        if len(corners) >= 3:
            return shapely_mod.Polygon(corners)
        return None
    if etype in {"CIRCLE", "ARC", "ELLIPSE", "SPLINE"}:
        try:
            pts = [
                (float(p.x), float(p.y), float(getattr(p, "z", 0.0)))
                for p in entity.flattening(0.05)
            ]
        except Exception:
            return None
        if len(pts) < 2:
            return None
        if etype == "CIRCLE" and len(pts) >= 3:
            if pts[0][:2] != pts[-1][:2]:
                pts.append(pts[0])
            return shapely_mod.Polygon(pts)
        return shapely_mod.LineString(pts)
    return None


def _parse_with_ezdxf(
    src: Path,
    allowed_layers: set[str],
    explode_blocks: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import ezdxf
    import shapely

    doc = ezdxf.readfile(str(src))
    msp = doc.modelspace()
    feat_rows: list[dict[str, Any]] = []
    ann_rows: list[dict[str, Any]] = []

    def _visit(ent, block_name: str = "") -> None:
        etype = ent.dxftype()
        layer = str(getattr(ent.dxf, "layer", "0") or "0")
        if allowed_layers and layer.lower() not in allowed_layers:
            if not (explode_blocks and etype == "INSERT"):
                return

        if etype == "INSERT" and explode_blocks:
            bname = str(getattr(ent.dxf, "name", "") or "")
            try:
                for sub in ent.virtual_entities():
                    _visit(sub, block_name=bname or block_name)
            except Exception:
                pass
            return

        if etype in {"TEXT", "MTEXT", "ATTRIB"}:
            ins = getattr(ent.dxf, "insert", None)
            x = float(ins.x) if ins is not None else 0.0
            y = float(ins.y) if ins is not None else 0.0
            z = float(getattr(ins, "z", 0.0)) if ins is not None else 0.0
            raw_text = (
                ent.plain_text()
                if hasattr(ent, "plain_text")
                else str(getattr(ent.dxf, "text", "") or "")
            )
            ann_rows.append(
                {
                    "x": round(x, 6),
                    "y": round(y, 6),
                    "z": round(z, 6),
                    "cad_layer": layer,
                    "entity_type": etype,
                    "text": raw_text.strip(),
                    "height": float(getattr(ent.dxf, "height", getattr(ent.dxf, "char_height", 0.0)) or 0.0),
                    "rotation": float(getattr(ent.dxf, "rotation", 0.0) or 0.0),
                    "block_name": block_name,
                }
            )
            return

        geom = _dxf_entity_to_geom(ent, shapely)
        if geom is None or geom.is_empty:
            return
        z_val = float(getattr(ent.dxf, "elevation", 0.0) or 0.0)
        if z_val == 0.0 and shapely.has_z(geom):
            coords = shapely.get_coordinates(geom, include_z=True)
            if coords.size > 0:
                z_val = float(coords[0, 2])
        feat_rows.append(
            {
                "cad_layer": layer,
                "entity_type": etype,
                "color": int(getattr(ent.dxf, "color", 256) or 256),
                "elevation": z_val,
                "block_name": block_name,
                "geometry": geom,
            }
        )

    for entity in msp:
        _visit(entity)
    return feat_rows, ann_rows


def barrier_input_dxf(ctx: dict) -> dict:
    """Import a DXF drawing into canonical GeoPackage geometries and annotations CSV."""
    import geopandas as gpd
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import node_dir_name, scoped_file
    from lynceus.processing import provenance

    src_raw = str(ctx.get("file_path", "") or "").strip()
    src = Path(src_raw)
    if not src_raw or not src.is_file():
        raise RuntimeError(f"{NODE_NAME}: file not found: {src_raw or '(none selected)'}")

    layer_filter_raw = str(ctx.get("layer_filter", "") or "").strip()
    allowed_layers = {s.strip().lower() for s in layer_filter_raw.split(",") if s.strip()}
    explode_blocks = bool(ctx.get("explode_blocks", True))
    assign_crs_str = str(ctx.get("assign_crs", "") or "").strip()

    crs_obj = None
    if assign_crs_str:
        crs_obj = pyproj.CRS.from_user_input(assign_crs_str)

    warnings: list[str] = []
    ann_rows: list[dict[str, Any]] = []

    if importlib.util.find_spec("ezdxf") is not None:
        feat_rows, ann_rows = _parse_with_ezdxf(src, allowed_layers, explode_blocks)
        if feat_rows:
            gdf = gpd.GeoDataFrame(feat_rows, geometry="geometry", crs=crs_obj)
        else:
            gdf = gpd.GeoDataFrame(
                {"cad_layer": [], "entity_type": [], "color": [], "elevation": [], "block_name": []},
                geometry=[],
                crs=crs_obj,
            )
            warnings.append(f"{NODE_NAME}: no supported vector entities found in {src.name}.")
    else:
        warnings.append(
            "Optional package 'ezdxf' is not installed; fell back to GDAL DXF reader (blocks/annotations may be limited)."
        )
        gdf = pyogrio.read_dataframe(str(src))
        if allowed_layers and "Layer" in gdf.columns:
            gdf = gdf[gdf["Layer"].astype(str).str.lower().isin(allowed_layers)].copy()
        if crs_obj is not None:
            gdf = gdf.set_crs(crs_obj, allow_override=True)

    session = Path(ctx["session_dir"])
    scoped_vec = session / node_dir_name(ctx) / "dxf_geometries.gpkg"
    root_vec = Path(scoped_file(ctx, "dxf_geometries.gpkg"))
    ann_path = Path(scoped_file(ctx, "dxf_annotations.csv"))

    for target_gpkg in ({scoped_vec, root_vec}):
        target_gpkg.parent.mkdir(parents=True, exist_ok=True)
        pyogrio.write_dataframe(gdf, str(target_gpkg), driver="GPKG", layer="dxf_geometries")

    ann_cols = ["x", "y", "z", "cad_layer", "entity_type", "text", "height", "rotation", "block_name"]
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    with ann_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=ann_cols)
        writer.writeheader()
        for row in ann_rows:
            writer.writerow(row)

    prov_doc = provenance.build_provenance(ctx, "dxf_geometries.gpkg")
    provenance.embed_gpkg_metadata(root_vec, prov_doc)
    provenance.write_sidecar(
        root_vec,
        prov_doc,
        {
            "source_file": str(src),
            "features": len(gdf),
            "annotations": len(ann_rows),
        },
    )

    payload: dict = {
        "file": str(root_vec),
        "kind": "Vector (CAD DXF)",
        "node": NODE_ID,
        "count": len(gdf),
        "annotations_file": str(ann_path),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
