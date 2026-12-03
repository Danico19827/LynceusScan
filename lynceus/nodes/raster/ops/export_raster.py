# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Export Raster (COG, GeoTIFF, Esri ASCII Grid, PNG, JPEG)."""

from __future__ import annotations

import math
from pathlib import Path
import re

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.export_raster"
NODE_NAME = "Export Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Export"

NODE_DESCRIPTION = (
    "<b>Export Raster</b> -- Save COG, GeoTIFF, ASCII Grid &amp; Preview Images<br><br>"
    "Exports any single-band or multi-band raster/imagery product as a "
    "<b>Cloud Optimized GeoTIFF (COG)</b> with internal tiling and overviews, "
    "a standard tiled <b>GeoTIFF</b>, an <b>Esri ASCII Grid (.asc)</b>, or a "
    "rendered <b>PNG / JPEG</b> quicklook.<br><br>"
    "<b>How it works:</b> Optionally reprojects to a target CRS before writing "
    "in the requested format and compression codec.<br><br>"
    "<b>Tips:</b> Choose <b>Cloud Optimized GeoTIFF (COG)</b> with <code>ZSTD</code> "
    "or <code>DEFLATE</code> compression for fast streaming in QGIS and cloud object storage."
)

INPUTS = (PortDef(PortType.RASTER, name="Raster"),)
OUTPUTS = ()

_FORMAT_META = {
    "cog": ("COG", ".tif"),
    "gtiff": ("GTiff", ".tif"),
    "asc": ("AAIGrid", ".asc"),
    "png": ("PNG", ".png"),
    "jpeg": ("JPEG", ".jpg"),
}

PROCESSING_SPECS = {
    "barrier_task": "barrier_export_raster",
    "input_ports": ("raster",),
    "output_globs": ("raster_exports/**/*.*",),
    "memory_factor": 2.0,
    "config_schema": {
        "format": {
            "type": "str",
            "default": "cog",
            "label": "Output file format",
            "options": [
                ("Cloud Optimized GeoTIFF (.tif)", "cog"),
                ("Standard Tiled GeoTIFF (.tif)", "gtiff"),
                ("Esri ASCII Grid (.asc)", "asc"),
                ("Rendered PNG (.png)", "png"),
                ("Rendered JPEG (.jpg)", "jpeg"),
            ],
            "option_hints": {
                "cog": "Internal 512x512 tiling + power-of-2 overviews ready for web/S3/QGIS fast streaming.",
                "gtiff": "Classic tiled GeoTIFF with internal overviews for desktop GIS.",
                "asc": "Plain-text Esri ASCII Grid (band 1) for legacy hydraulic and geotechnical tools.",
                "png": "Lossless 8-bit rendered image with automatic contrast stretch and world file.",
                "jpeg": "Compact 8-bit rendered image suitable for previews and web embeds.",
            },
            "description": "Target raster format to export.",
            "impact": "Controls compression, pyramids, and compatibility with cloud viewers or legacy tools.",
            "group": "Output",
        },
        "compression": {
            "type": "str",
            "default": "DEFLATE",
            "label": "Compression codec",
            "options": [
                ("DEFLATE (universal, lossless)", "DEFLATE"),
                ("ZSTD (fast, smaller COG)", "ZSTD"),
                ("LZW (broad legacy support)", "LZW"),
                ("NONE (uncompressed)", "NONE"),
            ],
            "option_hints": {
                "DEFLATE": "Highest compatibility across GDAL, QGIS, and ArcGIS.",
                "ZSTD": "Faster decompression and smaller COG files on modern GIS clients.",
                "LZW": "Widely supported legacy TIFF compression.",
                "NONE": "Uncompressed output for maximum compatibility when file size is unimportant.",
            },
            "description": "Compression codec used for COG or GeoTIFF outputs.",
            "impact": "Ignored for ASCII Grid, PNG, and JPEG formats.",
            "group": "Output",
            "visible_when": {"format": ["cog", "gtiff"]},
        },
        "output_name": {
            "type": "str",
            "default": "exported_raster",
            "label": "Output filename (without extension)",
            "description": "Base filename used in the session exports directory.",
            "impact": "Distinguishes multiple exported rasters cleanly.",
            "group": "Output",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = keep source)",
            "description": "Optional destination CRS (e.g. EPSG:4326 or EPSG:32719).",
            "impact": "Reprojects via WarpedVRT before writing; leave blank to keep native grid.",
            "group": "Projection",
        },
        "resampling": {
            "type": "str",
            "default": "bilinear",
            "label": "Reprojection resampling",
            "options": [
                ("Bilinear (continuous surfaces)", "bilinear"),
                ("Nearest Neighbor (categorical / classes)", "nearest"),
                ("Cubic (smooth terrain)", "cubic"),
            ],
            "description": "Resampling kernel used only when Target CRS differs from the input CRS.",
            "impact": "Preserves class codes with Nearest or smooth elevation with Bilinear.",
            "group": "Projection",
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -999999.0,
            "maximum": 999999.0,
            "label": "Fallback NoData value (when unset)",
            "description": "NoData value assigned if the source raster does not declare one.",
            "impact": "Used for GeoTIFF/COG/ASC NoData tagging.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _sanitize_stem(raw: str, fallback: str) -> str:
    stem = Path(str(raw or "").strip()).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or fallback


def _stretch_band_u8(arr, nodata: float | None) -> tuple:
    import numpy as np

    work = np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(work)
    if nodata is not None and math.isfinite(float(nodata)):
        valid &= work != float(nodata)
    out = np.zeros(work.shape, dtype=np.uint8)
    if not valid.any():
        return out, valid
    vals = work[valid]
    lo, hi = np.percentile(vals, [2.0, 98.0])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        out[valid] = 128
        return out, valid
    norm = np.clip((work[valid] - lo) / (hi - lo), 0.0, 1.0)
    out[valid] = np.rint(norm * 255.0).astype(np.uint8)
    return out, valid


def _write_rendered_image(src, out_path: Path, fmt: str, fallback_nodata: float) -> None:
    import numpy as np
    from PIL import Image

    from lynceus.processing.imagery import band_map_for_raster

    nodata = src.nodata if src.nodata is not None else fallback_nodata
    count = int(src.count)
    bmap = band_map_for_raster(src.name)
    r_idx = bmap.get("red")
    g_idx = bmap.get("green")
    b_idx = bmap.get("blue")

    if count >= 3:
        if (
            r_idx
            and g_idx
            and b_idx
            and 1 <= r_idx <= count
            and 1 <= g_idx <= count
            and 1 <= b_idx <= count
        ):
            r_arr, vr = _stretch_band_u8(src.read(r_idx), nodata)
            g_arr, vg = _stretch_band_u8(src.read(g_idx), nodata)
            b_arr, vb = _stretch_band_u8(src.read(b_idx), nodata)
        else:
            r_arr, vr = _stretch_band_u8(src.read(1), nodata)
            g_arr, vg = _stretch_band_u8(src.read(2), nodata)
            b_arr, vb = _stretch_band_u8(src.read(3), nodata)
        valid = vr & vg & vb
        rgb = np.stack([r_arr, g_arr, b_arr], axis=-1)
    else:
        gray, valid = _stretch_band_u8(src.read(1), nodata)
        rgb = np.stack([gray, gray, gray], axis=-1)

    if fmt == "png":
        alpha = np.where(valid, 255, 0).astype(np.uint8)
        rgba = np.dstack([rgb, alpha])
        Image.fromarray(rgba, mode="RGBA").save(str(out_path), format="PNG")
    else:
        Image.fromarray(rgb, mode="RGB").save(str(out_path), format="JPEG", quality=92)


def barrier_export_raster(ctx: dict) -> dict:
    """Export a raster/imagery product to COG, GeoTIFF, ASCII Grid, PNG, or JPEG."""
    import json
    from contextlib import nullcontext

    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.shutil import copy as rio_copy
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_dir
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _build_geotiff_overviews

    in_raw = str(
        ctx.get("in0_path") or ctx.get("raster_path") or ctx.get("imagery_path") or ""
    ).strip()
    if not in_raw:
        raise RuntimeError("Export Raster requires a raster or imagery layer wired to Raster")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"Export Raster: input raster file not found: {src_path}")

    fmt = str(ctx.get("format", "cog") or "cog").strip().lower()
    if fmt not in _FORMAT_META:
        raise RuntimeError(f"Export Raster: unsupported format {fmt!r}")
    _driver, ext = _FORMAT_META[fmt]

    compression = str(ctx.get("compression", "DEFLATE") or "DEFLATE").strip().upper()
    if compression not in {"DEFLATE", "ZSTD", "LZW", "NONE"}:
        compression = "DEFLATE"

    safe_name = _sanitize_stem(str(ctx.get("output_name", "exported_raster")), "exported_raster")
    target_crs_str = str(ctx.get("target_crs", "") or "").strip()
    resamp_name = str(ctx.get("resampling", "bilinear") or "bilinear").strip().lower()
    resampling = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }.get(resamp_name, Resampling.bilinear)
    fallback_nodata = float(ctx.get("nodata_value", -9999.0))

    out_dir = scoped_dir(ctx, "raster_exports")
    out_path = out_dir / f"{safe_name}{ext}"
    out_path.unlink(missing_ok=True)
    warnings: list[str] = []

    with rasterio.open(str(src_path)) as base_src:
        dst_crs = None
        if target_crs_str:
            if base_src.crs is None:
                raise RuntimeError(
                    f"Export Raster: input raster has no CRS and cannot reproject to {target_crs_str!r}"
                )
            dst_crs = CRS.from_user_input(target_crs_str)
            need_warp = base_src.crs != dst_crs
        else:
            need_warp = False

        src_ctx = (
            WarpedVRT(base_src, crs=dst_crs, resampling=resampling)
            if need_warp and dst_crs is not None
            else nullcontext(base_src)
        )
        with src_ctx as src:
            nodata = src.nodata if src.nodata is not None else fallback_nodata
            width, height = int(src.width), int(src.height)
            count = int(src.count)
            dtype = src.dtypes[0]
            prov_doc = provenance.build_provenance(ctx, out_path.name)

            if fmt in {"png", "jpeg"}:
                _write_rendered_image(src, out_path, fmt, fallback_nodata)
            elif fmt == "asc":
                if count > 1:
                    warnings.append(
                        f"Export Raster (ASC): Esri ASCII Grid writes band 1 only (input had {count} bands)."
                    )
                arr = src.read(1).astype(np.float32)
                profile = {
                    "driver": "AAIGrid",
                    "height": height,
                    "width": width,
                    "count": 1,
                    "dtype": "float32",
                    "crs": src.crs,
                    "transform": src.transform,
                    "nodata": nodata,
                }
                with rasterio.open(str(out_path), "w", **profile) as dst:
                    dst.write(arr, 1)
            elif fmt == "cog":
                tmp_gtiff = out_dir / f".{safe_name}.tmp.tif"
                tmp_gtiff.unlink(missing_ok=True)
                try:
                    tiled = width >= 256 and height >= 256
                    profile = {
                        "driver": "GTiff",
                        "height": height,
                        "width": width,
                        "count": count,
                        "dtype": dtype,
                        "crs": src.crs,
                        "transform": src.transform,
                        "nodata": nodata,
                        "tiled": tiled,
                    }
                    if tiled:
                        profile.update({"blockxsize": 256, "blockysize": 256})
                    with rasterio.open(str(tmp_gtiff), "w", **profile) as tmp_ds:
                        if src.scales:
                            tmp_ds.scales = src.scales
                        if src.offsets:
                            tmp_ds.offsets = src.offsets
                        for b in range(1, count + 1):
                            if src.descriptions and src.descriptions[b - 1]:
                                tmp_ds.set_band_description(b, src.descriptions[b - 1])
                        for r0 in range(0, height, 1024):
                            bh = min(1024, height - r0)
                            for c0 in range(0, width, 1024):
                                bw = min(1024, width - c0)
                                win = Window(c0, r0, bw, bh)
                                tmp_ds.write(src.read(window=win), window=win)
                        tmp_ds.update_tags(
                            lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True)
                        )
                        _build_geotiff_overviews(tmp_ds, width, height)
                    rio_copy(
                        str(tmp_gtiff),
                        str(out_path),
                        driver="COG",
                        COMPRESS=compression,
                        BLOCKSIZE="512" if (width >= 512 and height >= 512) else "256",
                        OVERVIEWS="IGNORE_EXISTING",
                    )
                finally:
                    tmp_gtiff.unlink(missing_ok=True)
            else:
                tiled = width >= 256 and height >= 256
                profile = {
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "count": count,
                    "dtype": dtype,
                    "crs": src.crs,
                    "transform": src.transform,
                    "nodata": nodata,
                    "tiled": tiled,
                }
                if tiled:
                    profile.update({"blockxsize": 256, "blockysize": 256})
                if compression != "NONE":
                    profile["compress"] = compression.lower()
                    profile["predictor"] = 3 if np.dtype(dtype).kind == "f" else 2
                with rasterio.open(str(out_path), "w", **profile) as dst:
                    if src.scales:
                        dst.scales = src.scales
                    if src.offsets:
                        dst.offsets = src.offsets
                    for b in range(1, count + 1):
                        if src.descriptions and src.descriptions[b - 1]:
                            dst.set_band_description(b, src.descriptions[b - 1])
                    for r0 in range(0, height, 1024):
                        bh = min(1024, height - r0)
                        for c0 in range(0, width, 1024):
                            bw = min(1024, width - c0)
                            win = Window(c0, r0, bw, bh)
                            dst.write(src.read(window=win), window=win)
                    _build_geotiff_overviews(dst, width, height)
                    dst.update_tags(
                        lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True)
                    )

    provenance.write_sidecar(
        out_path,
        provenance.build_provenance(ctx, out_path.name),
        {"format": fmt, "compression": compression, "source_file": str(src_path)},
    )
    payload: dict = {
        "file": str(out_path),
        "kind": f"Exported Raster ({fmt.upper()})",
        "node": NODE_ID,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
