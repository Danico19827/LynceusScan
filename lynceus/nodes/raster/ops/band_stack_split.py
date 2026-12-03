# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Band Stack & Split (assemble multiband Imagery or extract a single band)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.band_stack_split"
NODE_NAME = "Band Stack & Split"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Band Stack &amp; Split</b> -- Build Multiband Stacks or Extract Bands<br><br>"
    "Combines 1 to 8 single/multi-band rasters onto Raster 1's grid with a clean "
    "<code>.bands.json</code> spectral sidecar (<b>Stack</b> mode), or extracts a "
    "single band by 1-based index from a multiband Imagery/Raster stack "
    "(<b>Split</b> mode).<br><br>"
    "<b>How it works:</b> Automatically reprojects and aligns extra inputs onto "
    "Raster 1's CRS, transform, and pixel grid when stacking, and inherits band "
    "metadata on output.<br><br>"
    "<b>Tips:</b> Stack custom Red/Green/Blue/NIR GeoTIFF bands into an "
    "<b>Imagery</b> layer for <i>Vegetation Index</i>, or extract one band from a "
    "satellite stack to feed terrain/raster math."
)

MAX_STACK_INPUTS = 8

INPUTS = (
    PortDef(PortType.RASTER, name="Raster 1", dynamic=True),
    PortDef(PortType.RASTER, name="Raster 2", required=False, dynamic=True),
)
OUTPUTS = (PortType.IMAGERY,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_band_stack_split",
    "input_ports": ("raster",),
    "output_files": {"imagery": "band_output.tif", "raster": "band_output.tif"},
    "output_port": "imagery",
    "output_globs": ("band_output.tif", "band_output.bands.json"),
    "qml": {"band_output.tif": {"self_styled": True}},
    "memory_factor": 2.5,
    "config_schema": {
        "mode": {
            "type": "str",
            "default": "stack",
            "label": "Operation mode",
            "options": [
                ("Stack connected rasters into multiband Imagery", "stack"),
                ("Split / extract one band from Raster 1", "split"),
            ],
            "description": "Combine inputs into a multiband stack or extract a single band.",
            "impact": "Stack accepts 1..8 rasters; Split extracts a single band by index.",
            "group": "Bands",
        },
        "band_names": {
            "type": "str",
            "default": "",
            "label": "Band names (comma-separated, blank = auto)",
            "description": "Optional canonical names matching output bands (e.g. 'red, green, blue, nir').",
            "impact": "Enables automatic band lookup in Vegetation Index and RGB composites.",
            "group": "Stack",
            "visible_when": {"mode": "stack"},
        },
        "band_index": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band index to extract (1-based)",
            "description": "1-based band index read from Raster 1 in Split mode.",
            "impact": "Extracts that channel into a clean single-band GeoTIFF.",
            "group": "Split",
            "visible_when": {"mode": "split"},
        },
        "resampling": {
            "type": "str",
            "default": "bilinear",
            "label": "Alignment resampling (Stack)",
            "options": [
                ("Bilinear (continuous bands)", "bilinear"),
                ("Nearest Neighbor (masks / discrete)", "nearest"),
                ("Cubic", "cubic"),
            ],
            "description": "Resampling kernel used when aligning rasters 2..8 onto Raster 1.",
            "impact": "Skipped automatically if all inputs already share the exact same grid.",
            "group": "Alignment",
            "visible_when": {"mode": "stack"},
        },
    },
}


def barrier_band_stack_split(ctx: dict) -> dict:
    """Stack 1..8 rasters into multiband Imagery or extract one band from Raster 1."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.imagery import normalize_band_name, read_bands_sidecar, write_bands_sidecar
    from lynceus.processing.raster_io import _build_geotiff_overviews

    inputs: list[Path] = []
    seen: set[Path] = set()
    for pos in range(MAX_STACK_INPUTS):
        raw = ctx.get(f"in{pos}_path")
        if raw:
            p = Path(str(raw))
            if p.is_file() and p not in seen:
                seen.add(p)
                inputs.append(p)
    if not inputs:
        raw = ctx.get("raster_path") or ctx.get("imagery_path")
        if raw and Path(str(raw)).is_file():
            inputs.append(Path(str(raw)))
    if not inputs:
        raise RuntimeError(f"{NODE_NAME} requires at least Raster 1 connected")

    mode = str(ctx.get("mode", "stack") or "stack").strip().lower()
    out_path = Path(scoped_file(ctx, "band_output.tif"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov_doc = provenance.build_provenance(ctx, "band_output.tif")

    if mode == "split":
        bidx = max(1, int(ctx.get("band_index", 1) or 1))
        src_path = inputs[0]
        src_sidecar = read_bands_sidecar(src_path) or {}
        with rasterio.open(str(src_path)) as src:
            if bidx > src.count:
                raise RuntimeError(f"{NODE_NAME}: band_index {bidx} out of range (1..{src.count})")
            arr = src.read(bidx).astype(np.float32)
            nd = src.nodata if src.nodata is not None else -9999.0
            desc = (src.descriptions[bidx - 1] if src.descriptions and bidx <= len(src.descriptions) else None) or f"band_{bidx}"
            if src_sidecar and isinstance(src_sidecar.get("bands"), list):
                for entry in src_sidecar["bands"]:
                    if isinstance(entry, dict) and entry.get("index") == bidx and entry.get("name"):
                        desc = str(entry["name"])
            h, w = arr.shape
            tiled = w >= 256 and h >= 256
            profile = {
                "driver": "GTiff",
                "height": h,
                "width": w,
                "count": 1,
                "dtype": "float32",
                "crs": src.crs,
                "transform": src.transform,
                "nodata": nd,
                "tiled": tiled,
                "compress": "deflate",
            }
            if tiled:
                profile.update({"blockxsize": 256, "blockysize": 256})
            with rasterio.open(str(out_path), "w", **profile) as dst:
                dst.write(arr, 1)
                dst.set_band_description(1, desc)
                _build_geotiff_overviews(dst, w, h)
                dst.update_tags(lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True))
        write_bands_sidecar(
            out_path,
            {"sensor": "split", "bands": [{"index": 1, "name": normalize_band_name(desc) or desc, "is_qa": False}]},
        )
        provenance.write_sidecar(out_path, prov_doc, {"mode": "split", "band_index": bidx, "band_name": desc})
        return {"file": str(out_path), "kind": f"Band {bidx} ({desc})", "node": NODE_ID}

    # Stack mode
    resamp_name = str(ctx.get("resampling", "bilinear") or "bilinear").strip().lower()
    resamp = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }.get(resamp_name, Resampling.bilinear)
    custom_names = [c.strip() for c in str(ctx.get("band_names", "") or "").split(",") if c.strip()]

    bands_data: list[np.ndarray] = []
    band_labels: list[str] = []

    with rasterio.open(str(inputs[0])) as ref_ds:
        ref_crs = ref_ds.crs
        ref_tr = ref_ds.transform
        ref_w, ref_h = int(ref_ds.width), int(ref_ds.height)
        out_nd = -9999.0

        for in_idx, rp in enumerate(inputs):
            sidecar = read_bands_sidecar(rp) or {}
            sc_names = {
                int(e["index"]): str(e.get("name") or "")
                for e in (sidecar.get("bands") or [])
                if isinstance(e, dict) and "index" in e
            }
            with rasterio.open(str(rp)) as ds:
                same_grid = (
                    int(ds.width) == ref_w
                    and int(ds.height) == ref_h
                    and ds.crs == ref_crs
                    and ds.transform.almost_equals(ref_tr, precision=1e-6)
                )
                src_nd = ds.nodata
                if same_grid:
                    cube = ds.read().astype(np.float32)
                else:
                    if ref_crs is None or ds.crs is None:
                        raise RuntimeError(
                            f"{NODE_NAME}: cannot align {rp.name} onto {inputs[0].name} because one lacks CRS"
                        )
                    with WarpedVRT(
                        ds,
                        crs=ref_crs,
                        transform=ref_tr,
                        width=ref_w,
                        height=ref_h,
                        resampling=resamp,
                    ) as vrt:
                        cube = vrt.read().astype(np.float32)
                for b_i in range(cube.shape[0]):
                    arr = cube[b_i]
                    valid = np.isfinite(arr)
                    if src_nd is not None and math.isfinite(float(src_nd)):
                        valid &= arr != float(src_nd)
                    bands_data.append(np.where(valid, arr, out_nd).astype(np.float32))
                    raw_desc = (
                        sc_names.get(b_i + 1)
                        or (ds.descriptions[b_i] if ds.descriptions and b_i < len(ds.descriptions) else "")
                        or f"{rp.stem}_b{b_i + 1}" if ds.count > 1 else rp.stem
                    )
                    custom = custom_names[len(band_labels)] if len(band_labels) < len(custom_names) else ""
                    band_labels.append(normalize_band_name(custom or raw_desc) or (custom or raw_desc or f"band_{in_idx + 1}_{b_i + 1}"))

    stacked = np.stack(bands_data, axis=0)
    tiled = ref_w >= 256 and ref_h >= 256
    profile = {
        "driver": "GTiff",
        "height": ref_h,
        "width": ref_w,
        "count": stacked.shape[0],
        "dtype": "float32",
        "crs": ref_crs,
        "transform": ref_tr,
        "nodata": out_nd,
        "tiled": tiled,
        "compress": "deflate",
    }
    if tiled:
        profile.update({"blockxsize": 256, "blockysize": 256})
    with rasterio.open(str(out_path), "w", **profile) as dst:
        dst.write(stacked)
        for idx, bname in enumerate(band_labels, start=1):
            dst.set_band_description(idx, bname)
        _build_geotiff_overviews(dst, ref_w, ref_h)
        dst.update_tags(lynceus_provenance=json.dumps(prov_doc, ensure_ascii=True))

    write_bands_sidecar(
        out_path,
        {
            "sensor": "stack",
            "bands": [
                {"index": idx, "name": bname, "is_qa": False}
                for idx, bname in enumerate(band_labels, start=1)
            ],
        },
    )
    provenance.write_sidecar(out_path, prov_doc, {"mode": "stack", "bands": band_labels})
    return {"file": str(out_path), "kind": "Stacked Imagery", "node": NODE_ID}
