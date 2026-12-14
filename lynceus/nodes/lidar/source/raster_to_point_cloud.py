# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Raster to Point Cloud (generate georeferenced LAZ from DEM/DSM + optional RGB)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.source.raster_to_point_cloud"
NODE_NAME = "Raster to Point Cloud"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Raster to Point Cloud</b> -- Convert Elevation Raster to LAZ<br><br>"
    "Generates a georeferenced 3D point cloud (<code>.laz</code>) from any "
    "elevation raster (DTM, DSM, CHM, or Copernicus DEM), placing one 3D point "
    "at each valid pixel center.<br><br>"
    "<b>How it works:</b> Reads valid (non-NoData) elevation cells, transforms "
    "pixel centers into map coordinates with CRS metadata, and optionally "
    "samples RGB colors from a connected <b>Color Imagery</b> or orthomosaic.<br><br>"
    "<b>Tips:</b> Use this bridge when you only have photogrammetry or satellite "
    "elevation rasters and want to run LiDAR tools or 3D point-cloud viewers."
)

INPUTS = (
    PortDef(PortType.RASTER, "Elevation Raster"),
    PortDef(PortType.IMAGERY, "Color Imagery", required=False),
)
OUTPUTS = (PortDef(PortType.POINT_CLOUD, "Point Cloud"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_raster_to_point_cloud",
    "output_files": {"point_cloud": "raster_cloud.laz"},
    "output_port": "point_cloud",
    "output_globs": ("raster_cloud.laz",),
    "config_schema": {
        "sample_step": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 50,
            "label": "Pixel stride (1 = every pixel)",
            "description": "Sample every N-th pixel along X and Y (increase for very large rasters to reduce point count).",
            "group": "Sampling",
        },
        "z_scale": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.001,
            "maximum": 1000.0,
            "label": "Elevation scale factor",
            "description": "Multiplier applied to raster elevation values before writing Z coordinates.",
            "group": "Elevation",
            "advanced": True,
        },
        "z_offset": {
            "type": "float",
            "default": 0.0,
            "minimum": -10000.0,
            "maximum": 10000.0,
            "label": "Elevation offset (m)",
            "description": "Constant vertical shift added to Z after scaling.",
            "group": "Elevation",
            "advanced": True,
        },
        "classification_code": {
            "type": "int",
            "default": 2,
            "minimum": 0,
            "maximum": 255,
            "label": "ASPRS classification code",
            "description": "Classification tag assigned to generated points (2 = Ground, 1 = Unclassified).",
            "group": "Attributes",
            "advanced": True,
        },
    },
}


def _sample_rgb_for_points(
    img_path: str,
    xs,
    ys,
    src_crs,
) -> tuple | None:
    """Sample RGB uint16 (0..65535) at `(xs, ys)` from an imagery/raster file."""
    import numpy as np
    import rasterio
    from rasterio.vrt import WarpedVRT

    with rasterio.open(img_path) as raw_ds:
        if raw_ds.count < 3:
            return None
        need_warp = bool(src_crs and raw_ds.crs and raw_ds.crs != src_crs)
        ds_ctx = (
            WarpedVRT(raw_ds, crs=src_crs)
            if need_warp
            else None
        )
        ds = ds_ctx if ds_ctx is not None else raw_ds
        try:
            inv = ~ds.transform
            cols_f, rows_f = inv * (xs, ys)
            cols = np.floor(cols_f).astype(np.int64)
            rows = np.floor(rows_f).astype(np.int64)
            inside = (rows >= 0) & (rows < ds.height) & (cols >= 0) & (cols < ds.width)
            if not np.any(inside):
                return None

            r0 = int(rows[inside].min())
            r1 = int(rows[inside].max()) + 1
            c0 = int(cols[inside].min())
            c1 = int(cols[inside].max()) + 1
            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            rgb_win = ds.read([1, 2, 3], window=win).astype(np.float64)

            n_pts = len(xs)
            out_rgb = np.zeros((3, n_pts), dtype=np.uint16)
            rr = rows[inside] - r0
            cc = cols[inside] - c0
            nd = ds.nodata
            for b in range(3):
                vals = rgb_win[b, rr, cc]
                ok = np.isfinite(vals)
                if nd is not None and math.isfinite(float(nd)):
                    ok &= vals != float(nd)
                v_ok = vals[ok]
                if len(v_ok) == 0:
                    continue
                hi = float(np.percentile(v_ok, 99.0))
                lo = float(np.percentile(v_ok, 1.0))
                if hi <= lo:
                    hi = lo + 1.0
                if hi <= 255.0 and lo >= 0.0 and str(ds.dtypes[b]) == "uint8":
                    scaled = np.clip(vals, 0.0, 255.0) * 257.0
                else:
                    scaled = np.clip((vals - lo) / (hi - lo), 0.0, 1.0) * 65535.0
                scaled = np.where(ok, scaled, 0.0)
                out_rgb[b, inside] = scaled.astype(np.uint16)
            return out_rgb[0], out_rgb[1], out_rgb[2]
        finally:
            if ds_ctx is not None:
                ds_ctx.close()


def barrier_raster_to_point_cloud(ctx: dict) -> dict:
    """Convert an elevation raster (+ optional RGB imagery) into raster_cloud.laz."""
    import laspy
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling

    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    in_raster = str(ctx.get("in0_path") or "").strip()
    if not in_raster or not Path(in_raster).is_file():
        raise RuntimeError("Raster to Point Cloud: no valid Elevation Raster input connected")

    in_imagery = str(ctx.get("in1_path") or "").strip()
    step = max(1, int(ctx.get("sample_step", 1) or 1))
    z_scale = float(ctx.get("z_scale", 1.0) or 1.0)
    z_offset = float(ctx.get("z_offset", 0.0) or 0.0)
    cls_code = max(0, min(255, int(ctx.get("classification_code", 2) or 2)))

    out_dir = Path(str(ctx.get("session_dir") or ".")) / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "raster_cloud.laz"

    with rasterio.open(in_raster) as src:
        src_crs = src.crs
        if step > 1:
            out_w = max(1, src.width // step)
            out_h = max(1, src.height // step)
            tr = src.transform * src.transform.scale(src.width / out_w, src.height / out_h)
            elev = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.nearest).astype(np.float64)
        else:
            tr = src.transform
            elev = src.read(1).astype(np.float64)
        nd = src.nodata

    valid = np.isfinite(elev)
    if nd is not None and math.isfinite(float(nd)):
        valid &= elev != float(nd)

    rows, cols = np.where(valid)
    if len(rows) == 0:
        raise RuntimeError("Raster to Point Cloud: input raster contains no valid (non-NoData) pixels")

    xs, ys = rasterio.transform.xy(tr, rows, cols, offset="center")
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    zs = elev[rows, cols] * z_scale + z_offset

    rgb = None
    if in_imagery and Path(in_imagery).is_file():
        rgb = _sample_rgb_for_points(in_imagery, xs, ys, src_crs)

    has_rgb = rgb is not None
    header = laspy.LasHeader(version="1.4", point_format=2 if has_rgb else 0)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    header.offsets = np.array(
        [math.floor(float(xs.min())), math.floor(float(ys.min())), math.floor(float(zs.min()))],
        dtype=np.float64,
    )
    if src_crs is not None:
        try:
            import pyproj

            header.add_crs(pyproj.CRS.from_user_input(src_crs))
        except Exception:
            pass

    prov_doc = ctx.get("_provenance")
    provenance.fill_las_header(header, prov_doc)

    rec = laspy.ScaleAwarePointRecord.zeros(
        len(xs),
        point_format=header.point_format,
        scales=header.scales,
        offsets=header.offsets,
    )
    rec.x = xs
    rec.y = ys
    rec.z = zs
    rec.classification = np.full(len(xs), cls_code, dtype=np.uint8)
    if has_rgb:
        rec.red, rec.green, rec.blue = rgb

    with laspy.open(str(out_path), mode="w", header=header, laz_backend=_laz_backend()) as writer:
        writer.write_points(rec)

    provenance.write_sidecar(out_path, prov_doc)
    return {
        "file": str(out_path),
        "kind": "Point Cloud",
        "node": NODE_ID,
        "point_count": int(len(xs)),
    }
