# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared windowed barrier machinery for the Clip / Mask Raster strategy family.

This module is NOT a node (no NODE_ID): variant modules call
``run_clip_raster`` with their product port contract. Every read and write
streams in fixed 2048x2048 blocks so multi-hundred-megapixel rasters clip in
bounded RAM while preserving band count, dtype, CRS, band descriptions, and
`.bands.json` imagery sidecars when present.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil

CLIP_FAMILY_ID = "lynceus.nodes.raster.ops.clip_raster"
_CLIP_BLOCK = 2048

CLIP_CONFIG_SCHEMA = {
    "crop": {
        "type": "bool",
        "default": True,
        "label": "Shrink bounds to mask",
        "description": "Crop the output extent tightly around the clipped polygon area.",
        "impact": "Keep on to trim away empty borders and reduce file size; turn off to keep the original image dimensions with outside pixels left empty.",
        "group": "Clip",
        "visible_when": {"invert": False},
    },
    "invert": {
        "type": "bool",
        "default": False,
        "label": "Exclude area inside polygon (invert)",
        "description": "Remove pixels inside the polygon and keep everything outside it.",
        "impact": "Ideal for punching out buildings, water bodies, roads, or masked exclusion zones.",
        "group": "Clip",
    },
    "all_touched": {
        "type": "bool",
        "default": False,
        "label": "Include edge-touched pixels",
        "description": "Include every pixel touched by the polygon border instead of only pixels whose center lies inside.",
        "impact": "Produces a slightly wider mask along angled boundaries; useful for narrow corridors or streams.",
        "group": "Clip",
    },
    "buffer_m": {
        "type": "float",
        "default": 0.0,
        "minimum": -10000.0,
        "maximum": 10000.0,
        "label": "Mask buffer distance (m)",
        "description": "Expand (positive) or shrink (negative) the mask boundary before clipping, in raster CRS units.",
        "impact": "Adds an extra safety margin around parcels or trims edge artifacts inward.",
        "group": "Clip",
    },
    "polygon_wkt": {
        "type": "str",
        "default": "",
        "label": "Manual polygon outline (WKT fallback)",
        "description": "Polygon boundary in Well-Known Text format used only when no Vector layer is connected.",
        "impact": "Interpreted in the raster's own coordinate system; ignored whenever a Vector mask layer is connected.",
        "group": "Area",
    },
}


def _resolve_nodata(src) -> float | int:
    """Resolve a sensible NODATA fill value matching ``src.dtypes[0]``."""
    import numpy as np

    if src.nodata is not None:
        return src.nodata
    dtype_obj = np.dtype(src.dtypes[0])
    if dtype_obj.kind == "f":
        return -9999.0
    if dtype_obj.kind == "i":
        return -9999 if dtype_obj.itemsize >= 2 else -128
    return 0


def _nodata_fill_value(nodata, dtype_obj):
    """Typed scalar suitable for numpy assignment into an array of ``dtype_obj``."""
    if isinstance(nodata, float) and math.isnan(nodata):
        return float("nan")
    return dtype_obj.type(nodata)


def _load_mask_geometries(ctx: dict, target_crs, buffer_m: float) -> list:
    """Load, optionally reproject, and buffer mask geometries (fail-loud)."""
    import pyogrio
    import pyproj
    import shapely

    vector_path = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    if vector_path:
        vpath = Path(vector_path)
        if not vpath.is_file():
            raise RuntimeError(
                f"Clip / Mask Raster: wired mask vector not found: {vector_path}"
            )
        gdf = pyogrio.read_dataframe(str(vpath))
        if gdf.empty:
            raise RuntimeError("Clip / Mask Raster: mask vector layer has 0 features")
        valid = gdf.geometry.notna() & ~gdf.geometry.is_empty
        gdf = gdf.loc[valid]
        if gdf.empty:
            raise RuntimeError(
                "Clip / Mask Raster: mask vector contains only empty geometries"
            )
        if target_crs is not None and gdf.crs is not None:
            src_crs = pyproj.CRS.from_user_input(gdf.crs)
            dst_crs = pyproj.CRS.from_user_input(target_crs)
            if src_crs != dst_crs:
                gdf = gdf.to_crs(dst_crs)
        geoms = list(gdf.geometry.tolist())
    else:
        wkt = str(ctx.get("polygon_wkt", "") or "").strip()
        if not wkt:
            raise RuntimeError(
                "Clip / Mask Raster requires a wired Mask vector or a non-empty polygon_wkt"
            )
        try:
            geom = shapely.from_wkt(wkt)
        except Exception as exc:
            raise RuntimeError(
                f"Clip / Mask Raster: invalid polygon_wkt ({exc})"
            ) from exc
        if geom.is_empty:
            raise RuntimeError("Clip / Mask Raster: polygon_wkt is empty")
        geoms = [geom]

    if buffer_m and float(buffer_m) != 0.0:
        dist = float(buffer_m)
        geoms = [shapely.buffer(g, dist) for g in geoms]

    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        raise RuntimeError(
            "Clip / Mask Raster: mask geometry became empty after buffering"
        )
    return geoms


def run_clip_raster(
    ctx: dict,
    *,
    input_port: str,
    session_file: str,
    kind_label: str,
    display_label: str,
    module_id: str,
) -> dict:
    """Clip or mask a wired raster against a vector/WKT polygon in 2048px windows."""
    import numpy as np
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window, from_bounds
    import shapely

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import _open_tiled_output

    in_raw = str(
        ctx.get("in0_path") or ctx.get(f"{input_port}_path") or ctx.get("raster_path") or ""
    ).strip()
    in_path = Path(in_raw) if in_raw else Path(ctx["session_dir"]) / f"{input_port}.tif"
    if not in_path.is_file():
        raise RuntimeError(
            f"Clip / Mask {display_label} requires an input {display_label} raster"
        )

    crop = bool(ctx.get("crop", True))
    invert = bool(ctx.get("invert", False))
    all_touched = bool(ctx.get("all_touched", False))
    buffer_m = float(ctx.get("buffer_m", 0.0) or 0.0)

    out_path = Path(scoped_file(ctx, session_file))
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    prov_doc = provenance.build_provenance(ctx, session_file)
    warnings: list[str] = []

    written_valid = False
    with rasterio.open(str(in_path)) as src:
        geoms = _load_mask_geometries(ctx, src.crs, buffer_m)
        mask_union = shapely.unary_union(geoms)
        mx0, my0, mx1, my1 = mask_union.bounds
        sbounds = src.bounds

        if crop and not invert:
            ix0 = max(float(sbounds.left), float(mx0))
            iy0 = max(float(sbounds.bottom), float(my0))
            ix1 = min(float(sbounds.right), float(mx1))
            iy1 = min(float(sbounds.top), float(my1))
            if ix1 <= ix0 or iy1 <= iy0:
                raise RuntimeError(
                    f"Clip / Mask {display_label}: mask polygon does not overlap raster bounds"
                )
            win = from_bounds(ix0, iy0, ix1, iy1, transform=src.transform)
            base_col0 = max(0, int(math.floor(win.col_off)))
            base_row0 = max(0, int(math.floor(win.row_off)))
            base_col1 = min(src.width, int(math.ceil(win.col_off + win.width)))
            base_row1 = min(src.height, int(math.ceil(win.row_off + win.height)))
            if base_col1 <= base_col0 or base_row1 <= base_row0:
                raise RuntimeError(
                    f"Clip / Mask {display_label}: mask polygon does not overlap raster cells"
                )
        else:
            base_col0, base_row0 = 0, 0
            base_col1, base_row1 = int(src.width), int(src.height)

        out_w = base_col1 - base_col0
        out_h = base_row1 - base_row0
        base_win = Window(base_col0, base_row0, out_w, out_h)
        out_transform = src.window_transform(base_win)

        dtype_str = str(src.dtypes[0])
        dtype_obj = np.dtype(dtype_str)
        nodata = _resolve_nodata(src)
        nodata_fill = _nodata_fill_value(nodata, dtype_obj)
        count = int(src.count)
        descriptions = tuple(src.descriptions or ())

        prepared_geoms = [shapely.prepare(g) or g for g in geoms]
        del prepared_geoms
        tree = shapely.STRtree(geoms)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with _open_tiled_output(
                tmp_path,
                out_w,
                out_h,
                out_transform,
                src.crs,
                nodata,
                count,
                dtype_str,
                metadata=prov_doc,
            ) as dst:
                for band_idx, desc in enumerate(descriptions, start=1):
                    if desc:
                        dst.set_band_description(band_idx, desc)

                for br0 in range(0, out_h, _CLIP_BLOCK):
                    bh = min(_CLIP_BLOCK, out_h - br0)
                    for bc0 in range(0, out_w, _CLIP_BLOCK):
                        bw = min(_CLIP_BLOCK, out_w - bc0)
                        src_win = Window(base_col0 + bc0, base_row0 + br0, bw, bh)
                        dst_win = Window(bc0, br0, bw, bh)

                        bx0, by0, bx1, by1 = src.window_bounds(src_win)
                        block_box = shapely.box(bx0, by0, bx1, by1)
                        hit_idxs = tree.query(block_box, predicate="intersects")

                        if len(hit_idxs) == 0:
                            if invert:
                                data = src.read(window=src_win)
                                dst.write(data, window=dst_win)
                                written_valid = True
                            continue

                        hit_geoms = [geoms[int(i)] for i in hit_idxs]
                        blk_transform = src.window_transform(src_win)
                        mask_arr = rasterize(
                            [(g, 1) for g in hit_geoms],
                            out_shape=(bh, bw),
                            transform=blk_transform,
                            fill=0,
                            dtype=np.uint8,
                            all_touched=all_touched,
                        )
                        drop_mask = (mask_arr == 1) if invert else (mask_arr == 0)
                        if bool(np.all(drop_mask)):
                            continue

                        data = src.read(window=src_win)
                        data[:, drop_mask] = nodata_fill
                        dst.write(data, window=dst_win)
                        written_valid = True

            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    if not written_valid:
        warnings.append(
            f"Clip / Mask {display_label}: no unmasked cells fell inside the selection (all cells are NODATA)"
        )
    else:
        from lynceus.processing.qml_style import style_passthrough_raster

        style_passthrough_raster(out_path, in_path=in_path, in_type=input_port)

    bands_sidecar = in_path.with_suffix(".bands.json")
    if bands_sidecar.is_file():
        shutil.copy2(str(bands_sidecar), str(out_path.with_suffix(".bands.json")))

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_raster": str(in_path),
            "crop": crop,
            "invert": invert,
            "all_touched": all_touched,
            "buffer_m": buffer_m,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": kind_label,
        "node": module_id,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
