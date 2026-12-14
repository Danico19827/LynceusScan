# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Band Composite (RGB false-color & thematic satellite visualizations)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.imagery.band_composite"
NODE_NAME = "Band Composite (RGB)"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Indices"

NODE_DESCRIPTION = (
    "<b>Band Composite (RGB)</b> -- Thematic False-Color &amp; Visual Satellite Composites<br><br>"
    "Combines three spectral bands into a contrast-stretched, ready-to-view 8-bit RGB GeoTIFF "
    "to highlight specific phenomena: <b>Active Fire</b>, <b>Smoke Penetration</b>, "
    "<b>Agriculture</b>, <b>Geology &amp; Minerals</b>, <b>Land / Water</b>, "
    "<b>False Color Vegetation</b>, or <b>True Color</b>.<br><br>"
    "<b>Tips:</b> Connect the output directly to <i>Terrain Mesh 3D</i> (Overlay port) to drape "
    "active fire, smoke-penetrating, or agricultural composites over 3D terrain."
)

INPUTS = (
    PortDef(
        PortType.IMAGERY,
        name="Imagery",
        accepts=(PortType.IMAGERY, PortType.RASTER),
    ),
)
OUTPUTS = (PortDef(PortType.RASTER, name="RGB Composite"),)

COMPOSITE_PRESETS: dict[str, tuple[str, str, str]] = {
    "true_color": ("red", "green", "blue"),
    "false_color": ("nir", "red", "green"),
    "active_fire": ("swir22", "swir16", "red"),
    "smoke_penetration": ("swir22", "swir16", "nir"),
    "agriculture": ("swir16", "nir", "blue"),
    "geology": ("swir22", "swir16", "blue"),
    "land_water": ("nir", "swir16", "red"),
    "swir": ("swir16", "nir", "red"),
}

PROCESSING_SPECS = {
    "barrier_task": "barrier_band_composite",
    "input_ports": ("imagery",),
    "output_files": {"raster": "rgb_composite.tif"},
    "output_port": "raster",
    "output_globs": ("rgb_composite.tif",),
    "qml": {"rgb_composite.tif": "rgb"},
    "memory_factor": 2.0,
    "config_schema": {
        "preset": {
            "type": "str",
            "default": "active_fire",
            "label": "RGB Composite preset",
            "options": [
                ("Active Fire & Urban (SWIR-2 / SWIR-1 / Red)", "active_fire"),
                ("Smoke Penetration (SWIR-2 / SWIR-1 / NIR)", "smoke_penetration"),
                ("False Color Vegetation (NIR / Red / Green)", "false_color"),
                ("Agriculture (SWIR-1 / NIR / Blue)", "agriculture"),
                ("Geology & Minerals (SWIR-2 / SWIR-1 / Blue)", "geology"),
                ("Land / Water (NIR / SWIR-1 / Red)", "land_water"),
                ("SWIR Composite (SWIR-1 / NIR / Red)", "swir"),
                ("True Color (Red / Green / Blue)", "true_color"),
            ],
            "option_hints": {
                "active_fire": "RGB = (SWIR-2, SWIR-1, Red) stretched 2-98% + gamma. Highlights active fires and hotspots in bright orange/red even through smoke, and urban areas in purple/white.",
                "smoke_penetration": "RGB = (SWIR-2, SWIR-1, NIR) stretched 2-98% + gamma. Shortwave infrared penetrates dense wildfire smoke and haze to reveal burn scars and terrain underneath.",
                "false_color": "RGB = (NIR, Red, Green) stretched 2-98% + gamma. Healthy vegetation appears vivid red/crimson, bare soil cyan/tan, and water dark blue/black.",
                "agriculture": "RGB = (SWIR-1, NIR, Blue) stretched 2-98% + gamma. Vigorous crops glow bright green, bare fields magenta/pink, and open water deep blue.",
                "geology": "RGB = (SWIR-2, SWIR-1, Blue) stretched 2-98% + gamma. Separates clay minerals, iron oxides, salt flats (salares), and rock formations cleanly.",
                "land_water": "RGB = (NIR, SWIR-1, Red) stretched 2-98% + gamma. Maximizes contrast between open water/flooded zones (dark blue) and dry land/vegetation.",
                "swir": "RGB = (SWIR-1, NIR, Red) stretched 2-98% + gamma. Highlights moisture stress, burned terrain, and land-cover boundaries.",
                "true_color": "RGB = (Red, Green, Blue) stretched 2-98% + gamma. Natural-color satellite image stretched cleanly to 8-bit RGB.",
            },
            "description": "Thematic 3-band RGB combination to generate from the input satellite stack.",
            "group": "Composite",
        },
        "gamma": {
            "type": "float",
            "default": 1.15,
            "minimum": 0.4,
            "maximum": 2.5,
            "step": 0.05,
            "label": "Gamma brightness",
            "description": "Gamma curve applied after 2%-98% percentile stretch (>1 brightens midtones).",
            "group": "Appearance",
        },
    },
}


def barrier_band_composite(ctx: dict) -> dict:
    """Build a contrast-stretched 3-band uint8 RGB GeoTIFF for a thematic preset."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.imagery import (
        band_map_for_raster,
        band_scale_offsets,
        write_bands_sidecar,
    )
    from lynceus.processing.raster_io import _open_tiled_output

    session = Path(ctx["session_dir"])
    src_raw = str(
        ctx.get("imagery_path")
        or ctx.get("in0_path")
        or ctx.get("raster_path")
        or ""
    ).strip()
    src = Path(src_raw) if src_raw else session / "satellite_imagery.tif"
    if not src.is_file() and src.name:
        # Fallback when an upstream cached node was reused at session root
        # before a second instance of the same node introduced scoping.
        alt = session / src.name
        if alt.is_file():
            src = alt
    if not src.is_file():
        raise RuntimeError(
            f"{NODE_NAME}: requires a multiband imagery raster input (looked for {src})."
        )

    preset = str(ctx.get("preset", "active_fire") or "active_fire").strip().lower()
    if preset not in COMPOSITE_PRESETS:
        raise RuntimeError(f"{NODE_NAME}: unknown composite preset {preset!r}")

    gamma = max(0.2, min(4.0, float(ctx.get("gamma", 1.15) or 1.15)))
    need_names = COMPOSITE_PRESETS[preset]
    bmap = band_map_for_raster(src)

    missing = [name for name in need_names if name not in bmap]
    if missing:
        raise RuntimeError(
            f"{NODE_NAME}: preset '{preset}' requires band(s) {', '.join(missing)} "
            f"which were not found in {src.name}. In Fetch Satellite Imagery, switch "
            "'Bands to download' to 'Full vegetation set (RGB, Red Edge, NIR, SWIR + QA)'."
        )
    band_indices = [int(bmap[name]) for name in need_names]

    out_path = Path(scoped_file(ctx, "rgb_composite.tif"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    prov_doc = provenance.build_provenance(ctx, "rgb_composite.tif")
    block = 2048

    with rasterio.open(str(src)) as ds:
        w, h = int(ds.width), int(ds.height)
        src_nd = float(ds.nodata) if ds.nodata is not None else None
        scale_offsets = band_scale_offsets(src, band_indices)

        # Pass 1: estimate 2%-98% stretch limits from a fast decimated sample
        # instead of loading multi-gigabyte bands into RAM.
        scale = max(1.0, max(w, h) / 1024.0)
        sample_w = max(1, int(round(w / scale)))
        sample_h = max(1, int(round(h / scale)))
        sample = ds.read(
            band_indices,
            out_shape=(3, sample_h, sample_w),
            resampling=Resampling.nearest,
        ).astype(np.float32, copy=False)
        s_valid = np.ones((sample_h, sample_w), dtype=bool)
        for ch_i, (sc, off) in enumerate(scale_offsets):
            ch = sample[ch_i]
            s_valid &= np.isfinite(ch)
            if src_nd is not None and np.isfinite(src_nd):
                s_valid &= ch != np.float32(src_nd)
            if sc != 1.0 or off != 0.0:
                sample[ch_i] = ch * np.float32(sc) + np.float32(off)

        limits: list[tuple[float, float]] = [(0.0, 1.0)] * 3
        if s_valid.any():
            for ch_i in range(3):
                vals = sample[ch_i][s_valid]
                lo = float(np.nanpercentile(vals, 2))
                hi = float(np.nanpercentile(vals, 98))
                if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                    lo = float(np.nanmin(vals))
                    hi = float(np.nanmax(vals))
                limits[ch_i] = (lo, max(hi - lo, 1e-6))

        crs_out = str(ds.crs) if ds.crs else None
        inv_gamma = np.float32(1.0 / gamma)
        apply_gamma = abs(gamma - 1.0) > 1e-3

        # Pass 2: stream 2048x2048 windows in bounded memory.
        try:
            with _open_tiled_output(
                tmp_path,
                w,
                h,
                ds.transform,
                crs_out,
                0,
                3,
                "uint8",
                metadata=prov_doc,
                blocksize=512,
                zlevel=1,
            ) as dst:
                for idx_1, b_label in enumerate(("Red", "Green", "Blue"), start=1):
                    dst.set_band_description(
                        idx_1, f"{b_label} ({need_names[idx_1 - 1]})"
                    )
                for r0 in range(0, h, block):
                    bh = min(block, h - r0)
                    for c0 in range(0, w, block):
                        bw = min(block, w - c0)
                        win = Window(c0, r0, bw, bh)
                        raw = ds.read(band_indices, window=win).astype(
                            np.float32, copy=False
                        )
                        valid = np.ones((bh, bw), dtype=bool)
                        for ch_i in range(3):
                            ch = raw[ch_i]
                            valid &= np.isfinite(ch)
                            if src_nd is not None and np.isfinite(src_nd):
                                valid &= ch != np.float32(src_nd)
                        if not valid.any():
                            continue
                        out_u8 = np.zeros((3, bh, bw), dtype=np.uint8)
                        for ch_i, (sc, off) in enumerate(scale_offsets):
                            ch = raw[ch_i]
                            if sc != 1.0 or off != 0.0:
                                ch = ch * np.float32(sc) + np.float32(off)
                            lo, span = limits[ch_i]
                            norm = np.clip(
                                (ch[valid] - np.float32(lo)) / np.float32(span),
                                0.0,
                                1.0,
                            )
                            if apply_gamma:
                                norm = np.power(norm, inv_gamma)
                            out_u8[ch_i, valid] = np.clip(
                                np.round(norm * 254.0) + 1.0, 1.0, 255.0
                            ).astype(np.uint8)
                        dst.write(out_u8, window=win)
            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    write_bands_sidecar(
        out_path,
        {
            "bands": [
                {"index": 1, "name": "red", "source_band": need_names[0]},
                {"index": 2, "name": "green", "source_band": need_names[1]},
                {"index": 3, "name": "blue", "source_band": need_names[2]},
            ],
            "preset": preset,
            "gamma": gamma,
        },
    )
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "preset": preset,
            "bands": list(need_names),
            "gamma": gamma,
        },
    )
    _PRESET_LABELS = {
        "active_fire": "Active Fire (RGB)",
        "smoke_penetration": "Smoke Penetration (RGB)",
        "false_color": "False Color Vegetation (RGB)",
        "agriculture": "Agriculture (RGB)",
        "geology": "Geology & Minerals (RGB)",
        "land_water": "Land / Water (RGB)",
        "swir": "SWIR Composite (RGB)",
        "true_color": "True Color (RGB)",
    }
    return {
        "file": str(out_path),
        "kind": f"RGB Composite ({preset})",
        "node": NODE_ID,
        "display_name": _PRESET_LABELS.get(preset, f"{preset.upper()} (RGB)"),
    }
