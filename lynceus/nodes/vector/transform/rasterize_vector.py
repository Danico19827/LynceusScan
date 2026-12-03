# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Rasterize Vector (burn vector attributes or binary mask to GeoTIFF)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.transform.rasterize_vector"
NODE_NAME = "Rasterize Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Rasterize Vector</b> -- Burn Vector Features into a GeoTIFF Grid<br><br>"
    "Converts polygons, lines, or points into a georeferenced float32 GeoTIFF "
    "either as a binary/constant mask or by burning numeric values from an "
    "attribute column.<br><br>"
    "<b>How it works:</b> When an optional <b>Reference Raster</b> is wired, the "
    "output matches its exact extent, pixel size, alignment, and CRS "
    "(reprojecting the vector automatically if needed). Without a reference "
    "raster, a clean grid is created from the vector bounds at your chosen "
    "<b>Resolution</b>.<br><br>"
    "<b>Tips:</b> Leave <b>Attribute column</b> blank to produce a <code>0/1</code> "
    "mask for raster algebra, or pick a numeric column (such as zone ID or "
    "application rate) to burn values directly."
)

INPUTS = (
    PortDef(PortType.VECTOR, name="Vector"),
    PortDef(PortType.RASTER, name="Reference Raster", required=False),
)
OUTPUTS = (PortType.RASTER,)

_MAX_GRID_CELLS = 100_000_000

PROCESSING_SPECS = {
    "barrier_task": "barrier_rasterize_vector",
    "input_ports": ("vector", "raster"),
    "output_files": {"raster": "rasterized_vector.tif"},
    "output_port": "raster",
    "output_globs": ("rasterized_vector.tif",),
    "memory_factor": 2.5,
    "config_schema": {
        "attribute_field": {
            "type": "str",
            "default": "",
            "label": "Attribute column (blank = constant mask)",
            "description": "Numeric attribute column whose values are burned into covered pixels.",
            "impact": "Leave blank to burn the fixed Burn value (creating a binary or constant mask).",
            "group": "Burn Values",
        },
        "burn_value": {
            "type": "float",
            "default": 1.0,
            "minimum": -1_000_000_000.0,
            "maximum": 1_000_000_000.0,
            "label": "Constant burn value",
            "description": "Numeric value written to covered pixels when Attribute column is blank.",
            "impact": "Use 1.0 with Fill value 0.0 for standard binary masks.",
            "group": "Burn Values",
        },
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 1e-6,
            "maximum": 100_000.0,
            "label": "Pixel resolution (CRS units)",
            "description": "Cell size in CRS units when no Reference Raster is connected.",
            "impact": "Ignored when Reference Raster is wired (the reference grid alignment is used instead).",
            "group": "Grid",
        },
        "fill_value": {
            "type": "float",
            "default": 0.0,
            "minimum": -1_000_000_000.0,
            "maximum": 1_000_000_000.0,
            "label": "Background fill value",
            "description": "Value assigned to pixels not covered by any vector feature.",
            "impact": "Set equal to No-data value (-9999.0) if uncovered pixels should be transparent in QGIS.",
            "group": "Grid",
        },
        "all_touched": {
            "type": "bool",
            "default": False,
            "label": "Burn all touched pixels",
            "description": "Rasterize every pixel touched by a geometry edge instead of only pixels whose center lies inside.",
            "impact": "Recommended for thin lines, narrow corridors, or very small polygons.",
            "group": "Grid",
        },
        "merge_alg": {
            "type": "str",
            "default": "replace",
            "label": "Overlap merge rule",
            "options": [
                ("Replace (last feature wins)", "replace"),
                ("Add (sum overlapping values)", "add"),
            ],
            "option_hints": {
                "replace": "Later features overwrite earlier values where geometries overlap.",
                "add": "Sums burned values where multiple geometries overlap (useful for density counts).",
            },
            "description": "How values combine when multiple vector features cover the same pixel.",
            "impact": "Use Replace for categorical zones/masks or Add for overlap accumulation.",
            "group": "Advanced",
            "advanced": True,
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -1_000_000_000.0,
            "maximum": 1_000_000_000.0,
            "label": "GeoTIFF No-data tag",
            "description": "NoData value stamped into the output GeoTIFF header.",
            "impact": "Pixels matching this value display as transparent in QGIS and are skipped by downstream statistics.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def barrier_rasterize_vector(ctx: dict) -> dict:
    """Rasterize vector features onto a reference raster or resolution-defined grid."""
    from affine import Affine
    import numpy as np
    import pyogrio
    import pyproj
    import rasterio
    from rasterio.enums import MergeAlg
    from rasterio.features import rasterize

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import write_geotiff

    vec_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    if not vec_raw:
        raise RuntimeError(
            "Rasterize Vector requires a vector layer wired to Vector"
        )
    vec_path = Path(vec_raw)
    if not vec_path.is_file():
        raise RuntimeError(
            f"Rasterize Vector: input vector file not found: {vec_path}"
        )

    ref_raw = str(ctx.get("in1_path") or ctx.get("raster_path") or "").strip()
    ref_path = Path(ref_raw) if ref_raw else None
    if ref_path is not None and not ref_path.is_file():
        raise RuntimeError(
            f"Rasterize Vector: Reference Raster file not found: {ref_path}"
        )

    attr_field = str(ctx.get("attribute_field", "") or "").strip()
    burn_value = float(ctx.get("burn_value", 1.0))
    resolution = float(ctx.get("resolution", 1.0))
    fill_value = float(ctx.get("fill_value", 0.0))
    nodata_value = float(ctx.get("nodata_value", -9999.0))
    all_touched = bool(ctx.get("all_touched", False))
    merge_key = str(ctx.get("merge_alg", "replace") or "replace").strip().lower()
    if merge_key not in ("replace", "add"):
        raise RuntimeError(
            f"Rasterize Vector: unsupported merge_alg {merge_key!r}"
        )
    merge_alg = MergeAlg.add if merge_key == "add" else MergeAlg.replace

    gdf = pyogrio.read_dataframe(str(vec_path))
    if gdf.empty:
        raise RuntimeError("Rasterize Vector: input vector layer contains 0 features")

    geom_col = gdf.geometry.name
    if attr_field and (attr_field not in gdf.columns or attr_field == geom_col):
        avail = [c for c in gdf.columns if c != geom_col]
        raise RuntimeError(
            f"Rasterize Vector: attribute column {attr_field!r} not found. "
            f"Available columns: {', '.join(avail) or '(none)'}"
        )

    warnings: list[str] = []
    if ref_path is not None:
        with rasterio.open(str(ref_path)) as ref:
            width = int(ref.width)
            height = int(ref.height)
            transform = ref.transform
            out_crs = str(ref.crs) if ref.crs else None
            if ref.crs is not None and gdf.crs is not None:
                r_crs = pyproj.CRS.from_user_input(ref.crs)
                v_crs = pyproj.CRS.from_user_input(gdf.crs)
                if r_crs != v_crs:
                    gdf = gdf.to_crs(r_crs)
            elif ref.crs is not None and gdf.crs is None:
                warnings.append(
                    "Rasterize Vector: vector layer has no CRS; assuming Reference Raster CRS."
                )
    else:
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise RuntimeError(
                f"Rasterize Vector: resolution must be positive (got {resolution!r})"
            )
        valid_geoms = gdf.loc[(~gdf.geometry.isna()) & (~gdf.geometry.is_empty)]
        if valid_geoms.empty:
            raise RuntimeError(
                "Rasterize Vector: input vector contains no non-empty geometries"
            )
        minx, miny, maxx, maxy = (float(v) for v in valid_geoms.total_bounds)
        if maxx <= minx:
            minx -= resolution * 0.5
            maxx += resolution * 0.5
        if maxy <= miny:
            miny -= resolution * 0.5
            maxy += resolution * 0.5
        width = max(1, int(math.ceil((maxx - minx) / resolution)))
        height = max(1, int(math.ceil((maxy - miny) / resolution)))
        transform = Affine.translation(minx, maxy) * Affine.scale(
            resolution, -resolution
        )
        out_crs = str(gdf.crs) if gdf.crs is not None else None

    if width * height > _MAX_GRID_CELLS:
        raise RuntimeError(
            f"Rasterize Vector: target grid {width}x{height} ({width * height:,} cells) "
            f"exceeds limit ({_MAX_GRID_CELLS:,}); increase Resolution or wire a Reference Raster."
        )

    shapes: list[tuple[object, float]] = []
    skipped_attr = 0
    geoms = gdf.geometry.tolist()
    if attr_field:
        vals = gdf[attr_field].tolist()
        for geom, raw_val in zip(geoms, vals, strict=True):
            if geom is None or geom.is_empty:
                continue
            try:
                fval = float(raw_val)
            except (TypeError, ValueError):
                skipped_attr += 1
                continue
            if not math.isfinite(fval):
                skipped_attr += 1
                continue
            shapes.append((geom, fval))
        if skipped_attr:
            warnings.append(
                f"Rasterize Vector: skipped {skipped_attr} feature(s) with non-numeric "
                f"or missing {attr_field!r} value."
            )
    else:
        for geom in geoms:
            if geom is None or geom.is_empty:
                continue
            shapes.append((geom, burn_value))

    if shapes:
        raster = rasterize(
            shapes,
            out_shape=(height, width),
            fill=fill_value,
            transform=transform,
            all_touched=all_touched,
            merge_alg=merge_alg,
            dtype="float32",
        )
    else:
        raster = np.full((height, width), fill_value, dtype=np.float32)
        warnings.append(
            "Rasterize Vector: no valid shapes to burn; wrote constant background raster."
        )

    out_path = Path(scoped_file(ctx, "rasterized_vector.tif"))
    prov_doc = provenance.build_provenance(ctx, "rasterized_vector.tif")
    write_geotiff(
        out_path,
        raster,
        transform,
        crs=out_crs,
        nodata=nodata_value,
        metadata=prov_doc,
    )
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_vector": str(vec_path),
            "reference_raster": str(ref_path) if ref_path else None,
            "attribute_field": attr_field or None,
            "burn_value": burn_value,
            "fill_value": fill_value,
            "width": width,
            "height": height,
            "shapes_burned": len(shapes),
            "crs": out_crs,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Rasterized Vector",
        "node": NODE_ID,
        "width": width,
        "height": height,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
