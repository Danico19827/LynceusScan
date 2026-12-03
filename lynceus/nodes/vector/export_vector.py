# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Export Vector (GeoPackage, GeoJSON, Shapefile, FlatGeobuf, AutoCAD DXF)."""

from __future__ import annotations

import math
from pathlib import Path
import re

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.export_vector"
NODE_NAME = "Export Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Export"

NODE_DESCRIPTION = (
    "<b>Export Vector</b> -- Save GIS &amp; CAD Vector Files<br><br>"
    "Exports any vector layer (contour lines, tree crowns, canopy gaps, sample "
    "plots, or zonal statistics) to <code>GeoPackage (.gpkg)</code>, "
    "<code>GeoJSON (.geojson)</code>, <code>ESRI Shapefile (.shp)</code>, "
    "<code>FlatGeobuf (.fgb)</code>, or <code>AutoCAD DXF (.dxf)</code>.<br><br>"
    "<b>How it works:</b> Optionally reprojects geometries to a new coordinate "
    "system and writes the chosen file format. When saving <code>AutoCAD DXF</code>, "
    "it can organize entities into CAD layers by attribute and lift 2D contours "
    "into 3D polylines using an elevation column.<br><br>"
    "<b>Tips:</b> Leave <b>Target CRS</b> blank to keep the source coordinate "
    "system. Pick <code>GeoPackage</code> for QGIS work or <code>AutoCAD DXF</code> "
    "for CAD and civil drafting."
)

INPUTS = (PortType.VECTOR,)
OUTPUTS = ()

_FORMAT_DRIVERS = {
    "gpkg": ("GPKG", ".gpkg"),
    "geojson": ("GeoJSON", ".geojson"),
    "shp": ("ESRI Shapefile", ".shp"),
    "fgb": ("FlatGeobuf", ".fgb"),
    "dxf": ("DXF", ".dxf"),
    "parquet": ("Parquet", ".parquet"),
    "kml": ("KML", ".kml"),
    "kmz": ("KMZ", ".kmz"),
    "gpx": ("GPX", ".gpx"),
    "gdb": ("OpenFileGDB", ".gdb"),
}

_DXF_SUPPORTED_COLS = ("PaperSpace", "SubClasses", "Linetype", "EntityHandle", "Text")

PROCESSING_SPECS = {
    "barrier_task": "barrier_export_vector",
    "input_ports": ("vector",),
    "output_globs": ("vector_exports/**/*.*",),
    "memory_factor": 2.0,
    "config_schema": {
        "format": {
            "type": "str",
            "default": "gpkg",
            "label": "Output file format",
            "options": [
                ("GeoPackage (.gpkg)", "gpkg"),
                ("GeoJSON (.geojson)", "geojson"),
                ("ESRI Shapefile (.shp)", "shp"),
                ("FlatGeobuf (.fgb)", "fgb"),
                ("GeoParquet (.parquet)", "parquet"),
                ("KML (.kml)", "kml"),
                ("Google Earth KMZ (.kmz)", "kmz"),
                ("GPS Exchange GPX (.gpx)", "gpx"),
                ("Esri FileGDB (.gdb)", "gdb"),
                ("AutoCAD DXF (.dxf)", "dxf"),
            ],
            "option_hints": {
                "gpkg": "Modern single-file GIS standard supporting full attribute names, styles, and large layers (recommended for QGIS).",
                "geojson": "Human-readable text format for web maps and APIs (stores coordinates in meters/degrees as configured).",
                "shp": "Legacy multi-file GIS format; truncates long column names to 10 characters.",
                "fgb": "Compact, cloud-friendly binary GIS format with fast spatial indexing.",
                "parquet": "Cloud-native GeoParquet columnar format for DuckDB, QGIS 3.34+, and analytics (requires 'pyarrow').",
                "kml": "Keyhole Markup Language for Google Earth and field stakeholders.",
                "kmz": "Compressed Google Earth KMZ bundle containing doc.kml.",
                "gpx": "GPS Exchange format for Garmin devices, QField, and mobile tracks/waypoints (auto-projected to WGS84).",
                "gdb": "Esri File Geodatabase (.gdb) folder compatible with ArcGIS Pro / Desktop.",
                "dxf": "CAD exchange format for AutoCAD and BricsCAD with optional 3D contour Z heights and CAD layer grouping.",
            },
            "description": "Target vector file format to write.",
            "impact": "Controls compatibility with QGIS, ArcGIS, web maps, GPS devices, or CAD software.",
            "group": "Output",
        },
        "output_name": {
            "type": "str",
            "default": "exported_vector",
            "label": "Output filename (without extension)",
            "description": "Base filename used for the exported file (extension is added automatically).",
            "impact": "Helps distinguish multiple vector exports in the session outputs folder.",
            "group": "Output",
        },
        "layer_name": {
            "type": "str",
            "default": "features",
            "label": "Layer name",
            "description": "Layer name inside GeoPackage files, or fallback CAD Layer name in DXF.",
            "impact": "Helps keep multi-layer GIS projects and CAD drawings organized.",
            "group": "Output",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = keep current)",
            "description": "Optional destination Coordinate Reference System (for example EPSG:4326 or EPSG:32719).",
            "impact": "Reprojects all coordinates before exporting; leave blank to keep the input CRS.",
            "group": "Projection",
        },
        "dxf_layer_field": {
            "type": "str",
            "default": "",
            "label": "CAD layer attribute column",
            "description": "Attribute column whose values define separate AutoCAD Layer names.",
            "impact": "When blank or missing in the data, every entity goes onto the default Layer name.",
            "group": "CAD (DXF)",
            "visible_when": {"format": "dxf"},
        },
        "dxf_elevation_field": {
            "type": "str",
            "default": "elevation",
            "label": "Elevation Z column (for 3D contours)",
            "description": "Numeric attribute column used to assign 3D Z elevation coordinates in DXF.",
            "impact": "Turns 2D elevation contours from Contour Lines into true 3D AutoCAD polylines.",
            "group": "CAD (DXF)",
            "visible_when": {"format": "dxf"},
        },
    },
}


def _sanitize_stem(raw: str, fallback: str) -> str:
    stem = Path(str(raw or "").strip()).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or fallback


def _prepare_dxf_dataframe(
    gdf,
    *,
    default_layer: str,
    layer_field: str,
    elevation_field: str,
    warnings: list[str],
):
    """Project arbitrary vector attributes to GDAL's strict DXF schema."""
    import geopandas as gpd
    import shapely

    geom_col = gdf.geometry.name
    geoms = list(gdf.geometry.tolist())

    if elevation_field and elevation_field in gdf.columns and elevation_field != geom_col:
        elev_vals = gdf[elevation_field].tolist()
        lifted = []
        skipped_bad = 0
        for geom, z_raw in zip(geoms, elev_vals, strict=False):
            if geom is None or geom.is_empty or shapely.has_z(geom):
                lifted.append(geom)
                continue
            try:
                z_val = float(z_raw)
            except (TypeError, ValueError):
                z_val = float("nan")
            if math.isfinite(z_val):
                lifted.append(shapely.force_3d(geom, z=z_val))
            else:
                skipped_bad += 1
                lifted.append(geom)
        geoms = lifted
        if skipped_bad:
            warnings.append(
                f"Export Vector (DXF): {skipped_bad} feature(s) had non-numeric elevation and remained 2D"
            )

    if layer_field and layer_field in gdf.columns and layer_field != geom_col:
        layers = [
            (str(v).strip() or default_layer) if v is not None else default_layer
            for v in gdf[layer_field].tolist()
        ]
    else:
        layers = [default_layer] * len(geoms)

    dxf_cols: dict[str, list] = {"Layer": layers}
    for col in _DXF_SUPPORTED_COLS:
        if col in gdf.columns and col != geom_col:
            dxf_cols[col] = gdf[col].tolist()

    return gpd.GeoDataFrame(dxf_cols, geometry=geoms, crs=gdf.crs)


def barrier_export_vector(ctx: dict) -> dict:
    """Export a wired vector dataset to GPKG, GeoJSON, Shapefile, FlatGeobuf, or DXF."""
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_dir
    from lynceus.processing import provenance

    in_raw = str(ctx.get("vector_path") or ctx.get("in0_path") or "").strip()
    if not in_raw:
        raise RuntimeError("Export Vector requires a vector layer wired to Vector")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"Export Vector: input vector file not found: {src_path}")

    fmt = str(ctx.get("format", "gpkg") or "gpkg").strip().lower()
    if fmt not in _FORMAT_DRIVERS:
        raise RuntimeError(f"Export Vector: unsupported format {fmt!r}")
    driver, ext = _FORMAT_DRIVERS[fmt]

    safe_name = _sanitize_stem(str(ctx.get("output_name", "exported_vector")), "exported_vector")
    safe_layer = _sanitize_stem(str(ctx.get("layer_name", "features")), "features")
    target_crs_str = str(ctx.get("target_crs", "") or "").strip()
    dxf_layer_field = str(ctx.get("dxf_layer_field", "") or "").strip()
    dxf_elev_field = str(ctx.get("dxf_elevation_field", "elevation") or "").strip()

    gdf = pyogrio.read_dataframe(str(src_path))
    if gdf.empty:
        raise RuntimeError("Export Vector: input vector layer contains 0 features")

    warnings: list[str] = []
    if target_crs_str:
        if gdf.crs is None:
            raise RuntimeError(
                f"Export Vector: input vector has no CRS and cannot reproject to {target_crs_str!r}"
            )
        try:
            dst_crs = pyproj.CRS.from_user_input(target_crs_str)
        except Exception as exc:
            raise RuntimeError(
                f"Export Vector: invalid target_crs {target_crs_str!r} ({exc})"
            ) from exc
        if pyproj.CRS.from_user_input(gdf.crs) != dst_crs:
            gdf = gdf.to_crs(dst_crs)

    out_dir = scoped_dir(ctx, "vector_exports")
    out_path = out_dir / f"{safe_name}{ext}"

    if fmt == "shp":
        for side_ext in (".shp", ".dbf", ".shx", ".prj", ".cpg"):
            out_path.with_suffix(side_ext).unlink(missing_ok=True)
        geom_col = gdf.geometry.name
        long_cols = [c for c in gdf.columns if c != geom_col and len(str(c)) > 10]
        if long_cols:
            warnings.append(
                f"ESRI Shapefile truncates attribute names longer than 10 characters: {', '.join(long_cols)}"
            )
        pyogrio.write_dataframe(gdf, str(out_path), driver=driver)
    elif fmt == "gpkg":
        out_path.unlink(missing_ok=True)
        pyogrio.write_dataframe(gdf, str(out_path), driver=driver, layer=safe_layer)
    elif fmt == "dxf":
        out_path.unlink(missing_ok=True)
        dxf_gdf = _prepare_dxf_dataframe(
            gdf,
            default_layer=safe_layer,
            layer_field=dxf_layer_field,
            elevation_field=dxf_elev_field,
            warnings=warnings,
        )
        pyogrio.write_dataframe(dxf_gdf, str(out_path), driver=driver)
    elif fmt == "parquet":
        import importlib.util

        if importlib.util.find_spec("pyarrow") is None:
            raise RuntimeError(
                "Export Vector: GeoParquet export requires optional package 'pyarrow'. "
                "Install it with: pip install pyarrow"
            )
        out_path.unlink(missing_ok=True)
        gdf.to_parquet(str(out_path))
    elif fmt == "kmz":
        import tempfile
        import zipfile

        out_path.unlink(missing_ok=True)
        export_gdf = gdf
        if export_gdf.crs is not None:
            wgs = pyproj.CRS.from_epsg(4326)
            if pyproj.CRS.from_user_input(export_gdf.crs) != wgs:
                export_gdf = export_gdf.to_crs(wgs)
        with tempfile.TemporaryDirectory(prefix="lynceus_kmz_out_") as td:
            doc_kml = Path(td) / "doc.kml"
            pyogrio.write_dataframe(export_gdf, str(doc_kml), driver="KML", layer=safe_layer)
            with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(doc_kml, arcname="doc.kml")
    elif fmt in {"kml", "gpx"}:
        out_path.unlink(missing_ok=True)
        export_gdf = gdf
        if export_gdf.crs is not None:
            wgs = pyproj.CRS.from_epsg(4326)
            if pyproj.CRS.from_user_input(export_gdf.crs) != wgs:
                export_gdf = export_gdf.to_crs(wgs)
                warnings.append(f"Export Vector ({fmt.upper()}): reprojected features to EPSG:4326 as required by {fmt.upper()}.")
        if fmt == "gpx":
            gtypes = set(export_gdf.geometry.geom_type.dropna().unique())
            if any("Polygon" in gt for gt in gtypes):
                export_gdf = export_gdf.copy()
                poly_mask = export_gdf.geometry.geom_type.astype(str).str.contains("Polygon")
                export_gdf.loc[poly_mask, export_gdf.geometry.name] = export_gdf.loc[poly_mask].geometry.boundary
                warnings.append("Export Vector (GPX): converted polygon rings to boundary lines for GPX compatibility.")
            # Keep only GPX-compatible fields (name, desc, ele) or coerce to standard OGR schema.
            geom_col = export_gdf.geometry.name
            keep_gpx = [c for c in ("name", "desc", "ele", "time") if c in export_gdf.columns and c != geom_col]
            export_gdf = export_gdf[keep_gpx + [geom_col]].copy()
        pyogrio.write_dataframe(export_gdf, str(out_path), driver=driver, layer=safe_layer if fmt == "kml" else None)
    elif fmt == "gdb":
        import shutil

        if out_path.is_dir():
            shutil.rmtree(out_path, ignore_errors=True)
        elif out_path.exists():
            out_path.unlink(missing_ok=True)
        pyogrio.write_dataframe(gdf, str(out_path), driver=driver, layer=safe_layer)
    else:
        out_path.unlink(missing_ok=True)
        pyogrio.write_dataframe(gdf, str(out_path), driver=driver)

    prov_doc = provenance.build_provenance(ctx, out_path.name)
    if fmt == "gpkg":
        provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_vector": str(src_path),
            "format": fmt,
            "driver": driver,
            "feature_count": len(gdf),
            "crs": str(gdf.crs) if gdf.crs else None,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": f"Exported Vector ({ext.lstrip('.').upper()})",
        "node": NODE_ID,
        "count": len(gdf),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
