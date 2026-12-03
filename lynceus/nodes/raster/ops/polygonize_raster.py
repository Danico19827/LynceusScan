# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Polygonize Raster (categorical/integer raster to GPKG polygons)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.raster.ops.polygonize_raster"
NODE_NAME = "Polygonize Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Polygonize Raster</b> -- Convert Categorical Raster to Polygons<br><br>"
    "Vectorizes contiguous pixel patches of a classified or integer raster into "
    "clean GeoPackage polygons with optional speckle removal (<i>sieve</i>), "
    "minimum area filtering, and topology-preserving simplification.<br><br>"
    "<b>How it works:</b> Groups connected pixels sharing the same class value "
    "into polygon features carrying the class attribute, area, and perimeter.<br><br>"
    "<b>Tips:</b> Set <b>Minimum polygon area</b> or <b>Sieve minimum pixels</b> "
    "to remove isolated single-pixel noise before exporting to QGIS or CAD."
)

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_polygonize_raster",
    "input_ports": ("raster",),
    "output_ports": ("vector",),
    "output_files": {"vector": "polygonized.gpkg"},
    "output_port": "vector",
    "output_globs": ("polygonized.gpkg",),
    "memory_factor": 3.0,
    "merge_copies": 3.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Input band number",
            "description": "1-based band number of the categorical raster to vectorize.",
            "impact": "Use 1 for single-band class or mask rasters.",
            "group": "Input",
        },
        "value_field": {
            "type": "str",
            "default": "class_id",
            "label": "Attribute field name",
            "description": "Column name storing the raster class/value in the output GeoPackage.",
            "impact": "Used for styling, joins, and filtering downstream.",
            "group": "Output",
        },
        "connectivity": {
            "type": "str",
            "default": "4",
            "label": "Pixel connectivity",
            "options": [
                ("4-connected (orthogonal edges)", "4"),
                ("8-connected (include diagonals)", "8"),
            ],
            "option_hints": {
                "4": "Pixels join only across shared sides; produces clean non-pinched polygons.",
                "8": "Pixels also join across diagonal corners; merges thin diagonal features.",
            },
            "description": "Neighborhood rule deciding which same-value pixels form one polygon.",
            "impact": "4-connected is standard GIS behavior; 8-connected merges diagonal specks.",
            "group": "Vectorization",
        },
        "sieve_min_pixels": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 1000000,
            "label": "Sieve minimum patch size (pixels)",
            "description": "Replaces isolated patches smaller than this pixel count with their largest neighbor before polygonizing (0 = disabled).",
            "impact": "Eliminates salt-and-pepper noise without leaving holes between adjacent classes.",
            "group": "Filtering",
        },
        "min_area_m2": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1e12,
            "label": "Minimum polygon area (m²)",
            "description": "Drops polygons smaller than this area and applies matching pixel sieve when CRS is projected (0 = keep all).",
            "impact": "Useful for removing tiny sliver polygons below operational or cartographic scale.",
            "group": "Filtering",
        },
        "simplify_tol_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 10000.0,
            "label": "Simplify tolerance (map units)",
            "description": "Douglas-Peucker simplification tolerance preserving polygon topology (0 = exact pixel staircases).",
            "impact": "Reduces vertex count and softens pixel stair-stepping for cleaner GIS/CAD vectors.",
            "group": "Geometry",
        },
        "dissolve_by_value": {
            "type": "bool",
            "default": False,
            "label": "Dissolve polygons sharing same value",
            "description": "Combines all polygons with the same class value into a single MultiPolygon feature.",
            "impact": "Reduces feature count to one row per class; leave off to keep individual patches separate.",
            "group": "Output",
        },
        "round_floats": {
            "type": "bool",
            "default": True,
            "label": "Round floating-point rasters to integers",
            "description": "Rounds floating-point pixel values to nearest int32 before sieving and vectorizing.",
            "impact": "Required when applying sieve to float-stored class rasters; disable only for exact float32 constants.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def barrier_polygonize_raster(ctx: dict) -> dict:
    """Convert a categorical/integer raster into GeoPackage polygons."""
    import geopandas as gpd
    import numpy as np
    import pyogrio
    import rasterio
    from rasterio.features import shapes, sieve
    import shapely
    from shapely.geometry import shape as geom_from_geojson

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    in_raw = str(ctx.get("raster_path") or ctx.get("in0_path") or "").strip()
    in_path = Path(in_raw) if in_raw else Path(ctx["session_dir"]) / "raster.tif"
    if not in_path.is_file():
        raise RuntimeError("Polygonize Raster requires an input raster wired to Raster")

    band = int(ctx.get("band", 1) or 1)
    value_field = str(ctx.get("value_field", "class_id") or "class_id").strip()
    if not value_field:
        value_field = "class_id"
    conn = int(str(ctx.get("connectivity", "4") or "4").strip())
    if conn not in (4, 8):
        raise RuntimeError(f"Polygonize Raster: connectivity must be 4 or 8, got {conn}")
    sieve_min_pixels = max(0, int(ctx.get("sieve_min_pixels", 0) or 0))
    min_area_m2 = float(ctx.get("min_area_m2", 0.0) or 0.0)
    if min_area_m2 < 0.0 or not math.isfinite(min_area_m2):
        raise RuntimeError("Polygonize Raster: min_area_m2 must be >= 0")
    simplify_tol = float(ctx.get("simplify_tol_m", 0.0) or 0.0)
    if simplify_tol < 0.0 or not math.isfinite(simplify_tol):
        raise RuntimeError("Polygonize Raster: simplify_tol_m must be >= 0")
    dissolve_by_value = bool(ctx.get("dissolve_by_value", False))
    round_floats = bool(ctx.get("round_floats", True))

    warnings: list[str] = []

    with rasterio.open(str(in_path)) as src:
        if band < 1 or band > src.count:
            raise RuntimeError(
                f"Polygonize Raster: requested band {band} exceeds band count ({src.count})"
            )
        raw = src.read(band)
        transform = src.transform
        crs = src.crs
        src_nodata = src.nodata

        is_float = np.issubdtype(raw.dtype, np.floating)
        valid = np.isfinite(raw) if is_float else np.ones(raw.shape, dtype=bool)
        if src_nodata is not None and not (
            isinstance(src_nodata, float) and math.isnan(src_nodata)
        ):
            valid &= raw != src_nodata

        pixel_area = abs(
            float(transform.a) * float(transform.e)
            - float(transform.b) * float(transform.d)
        )
        is_geographic = bool(crs is not None and crs.is_geographic)
        if is_geographic and min_area_m2 > 0.0:
            warnings.append(
                "Polygonize Raster: input CRS is geographic (degrees); min_area_m2 is evaluated in CRS squared units."
            )

        eff_sieve_px = sieve_min_pixels
        if min_area_m2 > 0.0 and pixel_area > 0.0 and not is_geographic:
            area_px = int(math.floor(min_area_m2 / pixel_area))
            if area_px >= 2:
                eff_sieve_px = max(eff_sieve_px, area_px)

        use_int = (not is_float) or round_floats or (eff_sieve_px >= 2)
        if not valid.any():
            warnings.append("Polygonize Raster: input raster has no valid pixels")
            geoms: list = []
            vals: list = []
        else:
            if use_int:
                sentinel = np.int32(-2147483648)
                if is_float:
                    work = np.where(valid, np.rint(np.where(valid, raw, 0.0)), sentinel).astype(np.int32)
                else:
                    work = np.where(valid, raw.astype(np.int32, copy=False), sentinel)
                if eff_sieve_px >= 2:
                    work = sieve(
                        work,
                        size=eff_sieve_px,
                        mask=valid.astype(np.uint8),
                        connectivity=conn,
                    )
            else:
                work = raw.astype(np.float32, copy=False)

            geoms = []
            vals = []
            for geom_dict, raw_val in shapes(
                work,
                mask=valid.astype(np.uint8),
                connectivity=conn,
                transform=transform,
            ):
                geom = geom_from_geojson(geom_dict)
                if geom is None or geom.is_empty:
                    continue
                if not geom.is_valid:
                    geom = shapely.make_valid(geom)
                if geom.is_empty:
                    continue
                if min_area_m2 > 0.0 and float(geom.area) < min_area_m2:
                    continue
                if simplify_tol > 0.0:
                    geom = geom.simplify(simplify_tol, preserve_topology=True)
                    if not geom.is_valid:
                        geom = shapely.make_valid(geom)
                    if geom.is_empty:
                        continue
                geoms.append(geom)
                vals.append(int(round(raw_val)) if use_int else float(raw_val))

    if geoms:
        gdf = gpd.GeoDataFrame(
            {value_field: vals},
            geometry=geoms,
            crs=crs,
        )
        if dissolve_by_value:
            gdf = gdf.dissolve(by=value_field, as_index=False)
        gdf["area_m2"] = gdf.geometry.area.astype(float)
        gdf["perimeter_m"] = gdf.geometry.length.astype(float)
    else:
        gdf = gpd.GeoDataFrame(
            {value_field: [], "area_m2": [], "perimeter_m": []},
            geometry=gpd.GeoSeries([], crs=crs),
            crs=crs,
        )

    out_gpkg = Path(scoped_file(ctx, "polygonized.gpkg"))
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    tmp_gpkg = out_gpkg.with_name("polygonized.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            gdf, str(tmp_gpkg), driver="GPKG", layer=out_gpkg.stem
        )
        tmp_gpkg.replace(out_gpkg)
    finally:
        if tmp_gpkg.exists():
            tmp_gpkg.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "polygonized.gpkg")
    provenance.embed_gpkg_metadata(out_gpkg, prov_doc)
    provenance.write_sidecar(
        out_gpkg,
        prov_doc,
        {
            "source_raster": str(in_path),
            "band": band,
            "connectivity": conn,
            "sieve_min_pixels": sieve_min_pixels,
            "min_area_m2": min_area_m2,
            "simplify_tol_m": simplify_tol,
            "feature_count": len(gdf),
        },
    )

    payload: dict = {
        "file": str(out_gpkg),
        "kind": "Polygonized Raster",
        "node": NODE_ID,
        "count": len(gdf),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
