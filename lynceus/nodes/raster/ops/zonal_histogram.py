# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Zonal Histogram (discrete class area & percentage breakdown per polygon)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.zonal_histogram"
NODE_NAME = "Zonal Histogram"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Zonal Histogram</b> -- Discrete Class Area &amp; Share per Polygon<br><br>"
    "Counts pixels, area in hectares (<code>area_ha</code>), and percentage "
    "share (<code>pct</code>) of every discrete integer class inside each zone "
    "polygon from a classified raster (land cover, management zones, flood mask, "
    "or reclassified terrain).<br><br>"
    "<b>How it works:</b> Reprojects polygons to match the raster CRS when needed, "
    "tallies pixel counts per class per zone, and outputs both a normalized long-format "
    "CSV table and an enriched GeoPackage with wide per-class columns.<br><br>"
    "<b>Tips:</b> Pair with <i>Management Zones</i>, <i>Reclassify Raster</i>, or "
    "<i>SAR Water &amp; Flood Detection</i> to report hectares per class per parcel."
)

INPUTS = (
    PortDef(PortType.RASTER, name="Classified Raster"),
    PortDef(PortType.VECTOR, name="Zones"),
)
OUTPUTS = (
    PortDef(PortType.VECTOR, name="Zonal Vector"),
    PortDef(PortType.TABLE, name="Histogram Table"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_zonal_histogram",
    "input_ports": ("raster", "vector"),
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "zonal_histogram.gpkg",
        "table": "zonal_histogram.csv",
    },
    "output_port": "vector",
    "output_globs": ("zonal_histogram.gpkg", "zonal_histogram.csv"),
    "memory_factor": 2.0,
    "config_schema": {
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Raster band index (1-based)",
            "description": "Band containing discrete integer class values.",
            "impact": "Use 1 for standard classified GeoTIFF outputs.",
            "group": "Raster",
        },
        "zone_id_field": {
            "type": "str",
            "default": "",
            "label": "Zone ID column (blank = row index)",
            "description": "Optional attribute column identifying each zone polygon in the CSV table.",
            "impact": "Makes long-format histogram rows easy to read and join.",
            "group": "Zones",
        },
        "all_touched": {
            "type": "bool",
            "default": False,
            "label": "Include edge-touched pixels",
            "description": "Count boundary pixels touched by polygon outlines in addition to pixel centers inside.",
            "impact": "Helpful for thin polygons or corridors.",
            "group": "Zones",
        },
        "col_prefix": {
            "type": "str",
            "default": "cls_",
            "label": "Vector column prefix",
            "description": "Prefix for per-class percentage columns added to the GeoPackage output.",
            "impact": "Creates columns like cls_1_pct, cls_2_pct, and cls_1_ha.",
            "group": "Output",
        },
    },
}


def barrier_zonal_histogram(ctx: dict) -> dict:
    """Compute per-polygon class counts, area_ha, and % breakdown."""
    import numpy as np
    import pandas as pd
    import pyogrio
    import pyproj
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    r_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    v_raw = str(ctx.get("in1_path") or ctx.get("vector_path") or "").strip()
    if not r_raw or not v_raw:
        raise RuntimeError(f"{NODE_NAME} requires both Classified Raster and Zones inputs")
    r_path, v_path = Path(r_raw), Path(v_raw)
    if not r_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: raster not found: {r_path}")
    if not v_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: vector not found: {v_path}")

    band = max(1, int(ctx.get("band", 1) or 1))
    zone_col = str(ctx.get("zone_id_field", "") or "").strip()
    all_touched = bool(ctx.get("all_touched", False))
    prefix = str(ctx.get("col_prefix", "cls_") or "cls_").strip()

    gdf = pyogrio.read_dataframe(str(v_path))
    if gdf.empty:
        raise RuntimeError(f"{NODE_NAME}: Zones vector contains 0 features")
    if zone_col and zone_col not in gdf.columns:
        raise RuntimeError(f"{NODE_NAME}: zone_id_field {zone_col!r} not found")

    long_rows: list[dict] = []
    per_zone_stats: list[dict[int, tuple[int, float, float]]] = []
    all_classes: set[int] = set()

    with rasterio.open(str(r_path)) as src:
        if band < 1 or band > src.count:
            raise RuntimeError(f"{NODE_NAME}: band {band} out of range (1..{src.count})")
        work_gdf = gdf
        if gdf.crs is not None and src.crs is not None:
            if pyproj.CRS.from_user_input(gdf.crs) != pyproj.CRS.from_user_input(src.crs):
                work_gdf = gdf.to_crs(src.crs)
        px_area_ha = (abs(float(src.transform.a)) * abs(float(src.transform.e))) / 10000.0
        nodata = src.nodata
        full_win = rasterio.windows.Window(0, 0, src.width, src.height)

        for idx, row in work_gdf.iterrows():
            geom = row[work_gdf.geometry.name]
            zid = row[zone_col] if zone_col else idx
            stats_map: dict[int, tuple[int, float, float]] = {}
            per_zone_stats.append(stats_map)
            if geom is None or geom.is_empty:
                continue
            try:
                win = from_bounds(*geom.bounds, transform=src.transform).round_offsets().round_lengths()
                win = win.intersection(full_win)
            except Exception:
                continue
            if win.width <= 0 or win.height <= 0:
                continue
            arr = src.read(band, window=win)
            w_tr = src.window_transform(win)
            inside = ~geometry_mask([geom], out_shape=arr.shape, transform=w_tr, all_touched=all_touched, invert=False)
            valid = inside & np.isfinite(arr)
            if nodata is not None and math.isfinite(float(nodata)):
                valid &= arr != float(nodata)
            vals = np.rint(arr[valid]).astype(np.int64)
            total_px = int(vals.size)
            if total_px == 0:
                continue
            classes, counts = np.unique(vals, return_counts=True)
            for cls_val, cnt in zip(classes.tolist(), counts.tolist(), strict=True):
                area_ha = cnt * px_area_ha
                pct = 100.0 * cnt / total_px
                all_classes.add(int(cls_val))
                stats_map[int(cls_val)] = (int(cnt), round(area_ha, 6), round(pct, 4))
                long_rows.append(
                    {
                        "zone_id": zid,
                        "class_value": int(cls_val),
                        "pixel_count": int(cnt),
                        "area_ha": round(area_ha, 6),
                        "pct": round(pct, 4),
                    }
                )

    out_gdf = gdf.copy()
    for cls_val in sorted(all_classes):
        out_gdf[f"{prefix}{cls_val}_ha"] = [
            z.get(cls_val, (0, 0.0, 0.0))[1] for z in per_zone_stats
        ]
        out_gdf[f"{prefix}{cls_val}_pct"] = [
            z.get(cls_val, (0, 0.0, 0.0))[2] for z in per_zone_stats
        ]

    out_vec = Path(scoped_file(ctx, "zonal_histogram.gpkg"))
    out_csv = Path(scoped_file(ctx, "zonal_histogram.csv"))
    out_vec.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(out_gdf, str(out_vec), driver="GPKG", layer="zonal_histogram")

    tab_df = pd.DataFrame(
        long_rows,
        columns=["zone_id", "class_value", "pixel_count", "area_ha", "pct"],
    )
    tab_df.to_csv(str(out_csv), index=False, encoding="utf-8-sig")

    prov_doc = provenance.build_provenance(ctx, "zonal_histogram.gpkg")
    provenance.embed_gpkg_metadata(out_vec, prov_doc)
    provenance.write_sidecar(out_vec, prov_doc, {"zones": len(gdf), "classes": sorted(all_classes)})
    return {
        "file": str(out_vec),
        "kind": "Zonal Histogram",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
