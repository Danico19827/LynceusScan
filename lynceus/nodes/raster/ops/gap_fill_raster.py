# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Gap-Fill / Inpaint Raster (IDW fillnodata, nearest fill, or Reference merge)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.gap_fill_raster"
NODE_NAME = "Gap-Fill / Inpaint Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Gap-Fill / Inpaint Raster</b> -- Repair Voids, Cloud Gaps &amp; Holes<br><br>"
    "Fills missing (<code>NoData</code>) pixels in any raster using spatial "
    "interpolation (GDAL IDW <b>fillnodata</b>), fast <b>Nearest Valid Cell</b>, "
    "or by patching voids from an optional <b>Reference Raster</b> (for example "
    "filling LiDAR/cloud holes from Copernicus 30 m DEM or a secondary scene).<br><br>"
    "<b>How it works:</b> Leaves all originally valid pixels untouched and fills "
    "only empty pixels up to the configured search distance (or from the Reference).<br><br>"
    "<b>Tips:</b> Connect a clean secondary image or global DEM into <b>Reference</b> "
    "and choose <b>Patch from Reference</b> to mend large cloudy zones."
)

INPUTS = (
    PortDef(PortType.RASTER, name="Raster"),
    PortDef(PortType.RASTER, name="Reference", required=False),
)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_gap_fill_raster",
    "input_ports": ("raster", "raster"),
    "output_files": {"raster": "gap_filled.tif"},
    "output_port": "raster",
    "output_globs": ("gap_filled.tif",),
    "qml": {"gap_filled.tif": "generic"},
    "memory_factor": 3.0,
    "config_schema": {
        "method": {
            "type": "str",
            "default": "idw",
            "label": "Gap-fill method",
            "options": [
                ("Inverse Distance Weighting (GDAL fillnodata)", "idw"),
                ("Nearest valid neighbor (fast Euclidean)", "nearest"),
                ("Patch gaps from Reference Raster", "reference_patch"),
            ],
            "description": "Algorithm used to populate missing NoData pixels.",
            "impact": "IDW interpolates smoothly across small gaps; Reference replaces voids with aligned values from Reference.",
            "group": "Gap Fill",
        },
        "max_search_distance_px": {
            "type": "float",
            "default": 50.0,
            "minimum": 1.0,
            "maximum": 5000.0,
            "label": "Max fill search distance (pixels)",
            "description": "Maximum distance in pixels from valid data to interpolate across gaps.",
            "impact": "Large values bridge wide clouds/voids; smaller values avoid over-extrapolating at scan borders.",
            "group": "Gap Fill",
            "visible_when": {"method": ["idw", "nearest"]},
        },
        "smoothing_iterations": {
            "type": "int",
            "default": 1,
            "minimum": 0,
            "maximum": 10,
            "label": "IDW smoothing passes",
            "description": "Post-fill smoothing iterations applied only to interpolated pixels.",
            "impact": "Softens sharp ridges inside filled holes.",
            "group": "Gap Fill",
            "visible_when": {"method": "idw"},
        },
    },
}


def barrier_gap_fill_raster(ctx: dict) -> dict:
    """Fill NoData gaps via GDAL IDW fillnodata, nearest distance, or Reference raster."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.fill import fillnodata
    from rasterio.vrt import WarpedVRT

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _build_geotiff_overviews
    from lynceus.processing.terrain_ops import fill_holes

    in_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a raster wired to Raster")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input raster not found: {src_path}")

    method = str(ctx.get("method", "idw") or "idw").strip().lower()
    max_dist_px = max(1.0, float(ctx.get("max_search_distance_px", 50.0) or 50.0))
    smooth_iters = max(0, int(ctx.get("smoothing_iterations", 1) or 0))
    ref_raw = str(ctx.get("in1_path") or "").strip()

    if method == "reference_patch" and (not ref_raw or not Path(ref_raw).is_file()):
        raise RuntimeError(
            f"{NODE_NAME}: method='reference_patch' requires a Reference raster wired to Reference"
        )

    out_path = Path(scoped_file(ctx, "gap_filled.tif"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov_doc = provenance.build_provenance(ctx, "gap_filled.tif")

    with rasterio.open(str(src_path)) as src:
        h, w = int(src.height), int(src.width)
        count = int(src.count)
        nd = src.nodata if src.nodata is not None else -9999.0
        out_bands: list[np.ndarray] = []

        ref_arr = None
        if method == "reference_patch":
            with rasterio.open(ref_raw) as ref_ds:
                ref_nd = ref_ds.nodata
                same_grid = (
                    int(ref_ds.width) == w
                    and int(ref_ds.height) == h
                    and ref_ds.crs == src.crs
                    and ref_ds.transform.almost_equals(src.transform, precision=1e-6)
                )
                if same_grid:
                    ref_arr = ref_ds.read(1).astype(np.float32)
                else:
                    if src.crs is None or ref_ds.crs is None:
                        raise RuntimeError(f"{NODE_NAME}: both rasters must declare a CRS for Reference patching")
                    with WarpedVRT(
                        ref_ds,
                        crs=src.crs,
                        transform=src.transform,
                        width=w,
                        height=h,
                        resampling=Resampling.bilinear,
                    ) as vrt:
                        ref_arr = vrt.read(1).astype(np.float32)
                ref_valid = np.isfinite(ref_arr)
                if ref_nd is not None and math.isfinite(float(ref_nd)):
                    ref_valid &= ref_arr != float(ref_nd)

        filled_pixels = 0
        for b in range(1, count + 1):
            arr = src.read(b).astype(np.float32)
            valid = np.isfinite(arr)
            if nd is not None and math.isfinite(float(nd)):
                valid &= arr != float(nd)
            if valid.all():
                out_bands.append(arr)
                continue
            if method == "reference_patch" and ref_arr is not None:
                patch_mask = (~valid) & ref_valid
                filled_pixels += int(patch_mask.sum())
                out = np.where(valid, arr, np.where(patch_mask, ref_arr, nd)).astype(np.float32)
                out_bands.append(out)
            elif method == "nearest":
                work = np.where(valid, arr, float(nd))
                res = fill_holes(work, 1.0, max_dist_px, nodata=float(nd), valid=valid).astype(np.float32)
                filled_pixels += int(((res != float(nd)) & ~valid).sum())
                out_bands.append(res)
            else:
                work = np.where(valid, arr, np.nan).astype(np.float32)
                res = fillnodata(
                    work,
                    mask=valid.astype(np.uint8),
                    max_search_distance=max_dist_px,
                    smoothing_iterations=smooth_iters,
                )
                res_valid = np.isfinite(res)
                filled_pixels += int((res_valid & ~valid).sum())
                out_bands.append(np.where(res_valid, res, float(nd)).astype(np.float32))

        tiled = w >= 256 and h >= 256
        profile = {
            "driver": "GTiff",
            "height": h,
            "width": w,
            "count": count,
            "dtype": "float32",
            "crs": src.crs,
            "transform": src.transform,
            "nodata": float(nd),
            "tiled": tiled,
            "compress": "deflate",
        }
        if tiled:
            profile.update({"blockxsize": 256, "blockysize": 256})
        with rasterio.open(str(out_path), "w", **profile) as dst:
            dst.write(np.stack(out_bands, axis=0))
            _build_geotiff_overviews(dst, w, h)
            dst.update_tags(lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True))

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {"method": method, "filled_pixels": filled_pixels},
    )
    return {
        "file": str(out_path),
        "kind": f"Gap-Filled Raster ({method})",
        "node": NODE_ID,
        "filled_pixels": filled_pixels,
    }
