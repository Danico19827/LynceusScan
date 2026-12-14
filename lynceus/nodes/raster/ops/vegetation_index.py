# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Spectral Index (streaming vegetation, water, burn & built-up indices).

Preserves ``NODE_ID = 'lynceus.nodes.raster.ops.vegetation_index'`` and
``barrier_vegetation_index`` for backwards project compatibility while running
in bounded 2048x2048 windows and auto-resolving semantic band metadata from
``.bands.json`` / GDAL descriptions when available.
"""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import clean_crs
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.vegetation_index"
NODE_NAME = "Spectral Index"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Indices"

NODE_DESCRIPTION = (
    "<b>Spectral Index</b> -- Vegetation, Water, Moisture &amp; Burn Maps<br><br>"
    "Calculates standard plant health, water, moisture, burn severity, and "
    "built-up indices from satellite or drone imagery (<code>NDVI</code>, "
    "<code>NDRE</code>, <code>GNDVI</code>, <code>SAVI</code>, <code>EVI</code>, "
    "<code>NDWI</code>, <code>NDMI</code>, <code>NBR</code>, <code>NDBI</code>, "
    "<code>VARI</code>, <code>GLI</code>, or <code>Custom</code>).<br><br>"
    "<b>How it works:</b> Automatically picks the right color and infrared bands "
    "when imagery metadata is present (or uses your manual band numbers for plain "
    "GeoTIFFs). Results stay between -1 and 1 with a matching QGIS color scale "
    "ready for Zonal Statistics.<br><br>"
    "<b>Tips:</b> Use <code>NDVI</code> or <code>NDRE</code> for crop and forest "
    "vigor, <code>NDWI</code> for open water, and <code>VARI</code> or "
    "<code>GLI</code> for regular RGB drone photos without infrared bands."
)

INPUTS = (
    PortDef(PortType.IMAGERY, accepts=(PortType.IMAGERY, PortType.RASTER)),
)
OUTPUTS = (PortType.RASTER,)

_INDEX_BLOCK = 2048

PROCESSING_SPECS = {
    "barrier_task": "barrier_vegetation_index",
    "input_ports": ("raster",),
    "output_files": {"raster": "vegetation_index.tif"},
    "output_port": "raster",
    "output_globs": (
        "vegetation_index.tif",
        "vegetation_index.qml",
        "vegetation_index.meta.json",
    ),
    "qml": {"vegetation_index.tif": {"self_styled": True}},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 8,
    "config_schema": {
        "index": {
            "type": "str",
            "default": "ndvi",
            "label": "Spectral index formula",
            "options": [
                ("NDVI -- Plant Vigor & Biomass (NIR / Red)", "ndvi"),
                ("NDRE -- Chlorophyll & Nitrogen (NIR / Red Edge)", "ndre"),
                ("CIre -- Chlorophyll Red-Edge Index (NIR / Red Edge)", "cire"),
                ("GNDVI -- Canopy Greenness (NIR / Green)", "gndvi"),
                ("SAVI -- Soil-Adjusted Vegetation (sparse cover)", "savi"),
                ("MSAVI2 -- Self-Adjusting Soil Vegetation (crops)", "msavi2"),
                ("EVI -- Dense Canopy Vigor (Blue / Red / NIR)", "evi"),
                ("NDWI -- Open Water Bodies (Green / NIR)", "ndwi"),
                ("MNDWI -- Modified Water Index (Green / SWIR-1)", "mndwi"),
                ("NDTI -- Water Turbidity & Sediments (Red / Green)", "ndti"),
                ("NDSI -- Snow & Ice Cover (Green / SWIR-1)", "ndsi"),
                ("NDMI -- Vegetation Moisture Stress (NIR / SWIR-1)", "ndmi"),
                ("NBR -- Burn Severity & Fire Scars (NIR / SWIR-2)", "nbr"),
                ("NBR2 -- Post-Fire Moisture & Recovery (SWIR-1 / SWIR-2)", "nbr2"),
                ("BAI -- Burned Area / Fresh Ash (Red / NIR)", "bai"),
                ("NDBI -- Urban & Built-Up Surfaces (SWIR-1 / NIR)", "ndbi"),
                ("BSI -- Bare Soil & Erosion (SWIR-1 / Red / NIR / Blue)", "bsi"),
                ("SI -- Salinity & Salt Flats (Blue / Red)", "si"),
                ("Clay Minerals -- Hydrothermal Alteration (SWIR-1 / SWIR-2)", "clay"),
                ("Iron Oxide -- Lithology & Ferric Soil (Red / Blue)", "iron_oxide"),
                ("VARI -- RGB Visible Greenness (no NIR)", "vari"),
                ("GLI -- Green Leaf Index (RGB drones)", "gli"),
                ("Custom -- Normalized (NIR - Red) / (NIR + Red)", "custom"),
            ],
            "option_hints": {
                "ndvi": "Formula: (NIR - Red) / (NIR + Red). Standard vegetation health index (-1 to 1): high on dense green plants, near 0 on bare soil, negative on water.",
                "ndre": "Formula: (NIR - RedEdge) / (NIR + RedEdge). Sensitive to chlorophyll and nitrogen in dense crops or forests where NDVI saturates.",
                "cire": "Formula: (NIR / RedEdge) - 1. Quantifies canopy chlorophyll linearly without saturating in dense crops.",
                "gndvi": "Formula: (NIR - Green) / (NIR + Green). Uses Green instead of Red; responds strongly to chlorophyll concentration in mature canopies.",
                "savi": "Formula: ((NIR - Red) / (NIR + Red + L)) * (1 + L). Corrects NDVI for exposed bare soil beneath young or sparse vegetation using L.",
                "msavi2": "Formula: (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2. Self-adjusting Soil-Adjusted Vegetation Index for emerging crops.",
                "evi": "Formula: 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1). Resists soil background and haze in dense canopies (expects 0-1 reflectance).",
                "ndwi": "Formula: (Green - NIR) / (Green + NIR). McFeeters Water Index: highlights lakes, rivers, and flooded areas cleanly (> 0 suggests water).",
                "mndwi": "Formula: (Green - SWIR1) / (Green + SWIR1). Modified NDWI: suppresses urban rooftop and mountain-shadow false positives.",
                "ndti": "Formula: (Red - Green) / (Red + Green). Normalized Difference Turbidity Index: highlights suspended sediments and muddy plumes.",
                "ndsi": "Formula: (Green - SWIR1) / (Green + SWIR1). Normalized Difference Snow Index: cleanly separates snow and glaciers from clouds.",
                "ndmi": "Formula: (NIR - SWIR1) / (NIR + SWIR1). Measures leaf water content and drought stress in forests or irrigated fields.",
                "nbr": "Formula: (NIR - SWIR2) / (NIR + SWIR2). Normalized Burn Ratio: maps fire scars and burn severity across forested landscapes.",
                "nbr2": "Formula: (SWIR1 - SWIR2) / (SWIR1 + SWIR2). Modified Burn Ratio: highlights post-fire soil moisture and vegetation recovery.",
                "bai": "Formula: 1 / ((0.1 - Red)^2 + (0.06 - NIR)^2). Burned Area Index: highlights fresh charcoal and ash immediately after wildfires.",
                "ndbi": "Formula: (SWIR1 - NIR) / (SWIR1 + NIR). Highlights rooftops, pavement, and exposed non-vegetated soil.",
                "bsi": "Formula: ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue)). Bare Soil Index: isolates exposed soil, erosion, and dirt roads.",
                "si": "Formula: sqrt(Blue * Red). Salinity Index: highlights salt crusts, salares, and saline soils in arid basins.",
                "clay": "Formula: SWIR1 / SWIR2. Clay Minerals Ratio: highlights clay-rich hydrothermal alteration zones and lithology.",
                "iron_oxide": "Formula: Red / Blue. Iron Oxide Ratio: highlights ferric iron-rich rocks, outcrops, and oxidized soils.",
                "vari": "Formula: (Green - Red) / (Green + Red - Blue). Measures plant greenness from regular RGB camera photos with no infrared sensor.",
                "gli": "Formula: (2*Green - Red - Blue) / (2*Green + Red + Blue). Separates green foliage from bare ground and shadow on RGB orthomosaics.",
                "custom": "Formula: (Band_A - Band_B) / (Band_A + Band_B) using the NIR (A) and Red (B) channel overrides below.",
            },
            "description": "Which spectral index formula to compute across every pixel.",
            "impact": "Selects the spectral bands used and assigns a matching QGIS color palette automatically.",
            "group": "Index",
        },
        "stretch_mode": {
            "type": "str",
            "default": "parcel",
            "label": "QGIS color contrast scale",
            "options": [
                ("Parcel contrast (2-98% stretch)", "parcel"),
                ("Fixed scale (-1 to 1)", "fixed"),
                ("Vegetation focus (0 to 1)", "positive"),
            ],
            "option_hints": {
                "parcel": "Adapts colors to the central 96% of values in your area so subtle field vigor differences stand out.",
                "fixed": "Locks the full -1 to 1 color range so maps keep identical colors across different dates or plots.",
                "positive": "Spreads color detail over the 0 to 1 living-vegetation range.",
            },
            "description": "How colors map onto index values in QGIS and the 2D viewer (does not change pixel numbers).",
            "impact": "Visual styling only: use Parcel contrast for scouting within one field, or Fixed scale for multi-date comparisons.",
            "group": "Index",
        },
        "auto_bands": {
            "type": "bool",
            "default": True,
            "label": "Auto-detect band numbers",
            "description": "Looks up Red, NIR, Green, Blue, Red Edge, and SWIR bands automatically from imagery metadata.",
            "impact": "Turn off only when loading a plain untagged GeoTIFF and specifying exact 1-based band channels yourself.",
            "group": "Bands",
        },
        "red_band": {
            "type": "int",
            "default": 3,
            "minimum": 1,
            "maximum": 32,
            "label": "Red band number",
            "description": "1-based channel number containing the Red band.",
            "impact": "Used by NDVI, SAVI, EVI, VARI, GLI, and Custom when Auto-detect is off.",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "nir_band": {
            "type": "int",
            "default": 5,
            "minimum": 1,
            "maximum": 32,
            "label": "Near-Infrared (NIR) band number",
            "description": "1-based channel number containing the Near-Infrared band.",
            "impact": "Required for NDVI, NDRE, GNDVI, SAVI, EVI, NDWI, NDMI, NBR, NDBI, and Custom.",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "rededge_band": {
            "type": "int",
            "default": 4,
            "minimum": 1,
            "maximum": 32,
            "label": "Red Edge band number (NDRE)",
            "description": "1-based channel number containing the Red Edge band (~705-740 nm).",
            "impact": "Used only when computing NDRE.",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "green_band": {
            "type": "int",
            "default": 2,
            "minimum": 1,
            "maximum": 32,
            "label": "Green band number",
            "description": "1-based channel number containing the Green band.",
            "impact": "Used by GNDVI, NDWI, VARI, and GLI when Auto-detect is off.",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "blue_band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 32,
            "label": "Blue band number",
            "description": "1-based channel number containing the Blue band.",
            "impact": "Used by EVI, VARI, and GLI when Auto-detect is off.",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "swir1_band": {
            "type": "int",
            "default": 6,
            "minimum": 1,
            "maximum": 32,
            "label": "SWIR-1 band number (~1.6 um)",
            "description": "1-based channel number containing Short-Wave Infrared 1 (~1.6 micrometers).",
            "impact": "Used by NDMI moisture stress and NDBI built-up indices.",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "swir2_band": {
            "type": "int",
            "default": 7,
            "minimum": 1,
            "maximum": 32,
            "label": "SWIR-2 band number (~2.2 um)",
            "description": "1-based channel number containing Short-Wave Infrared 2 (~2.2 micrometers).",
            "impact": "Used by the Normalized Burn Ratio (NBR).",
            "group": "Bands",
            "visible_when": {"auto_bands": False},
        },
        "soil_brightness_L": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.0,
            "maximum": 1.0,
            "label": "Soil brightness factor L (SAVI)",
            "description": "Adjusts how strongly SAVI suppresses bare-soil background signal (0 = dense forest, 1 = very sparse cover).",
            "impact": "Keep 0.5 for mixed cover; raise toward 1.0 over arid/row crops, or lower toward 0.0 under closed canopies.",
            "group": "Index",
            "visible_when": {"index": "savi"},
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker written where input bands are empty or masked.",
            "impact": "Keep -9999.0 for compatibility with QGIS and standard GIS software.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}

_INDEX_BANDS: dict[str, tuple[str, ...]] = {
    "ndvi": ("nir_band", "red_band"),
    "ndre": ("nir_band", "rededge_band"),
    "cire": ("nir_band", "rededge_band"),
    "gndvi": ("nir_band", "green_band"),
    "savi": ("nir_band", "red_band"),
    "msavi2": ("nir_band", "red_band"),
    "evi": ("nir_band", "red_band", "blue_band"),
    "ndwi": ("green_band", "nir_band"),
    "mndwi": ("green_band", "swir1_band"),
    "ndti": ("red_band", "green_band"),
    "ndsi": ("green_band", "swir1_band"),
    "ndmi": ("nir_band", "swir1_band"),
    "nbr": ("nir_band", "swir2_band"),
    "nbr2": ("swir1_band", "swir2_band"),
    "bai": ("red_band", "nir_band"),
    "ndbi": ("swir1_band", "nir_band"),
    "bsi": ("swir1_band", "red_band", "nir_band", "blue_band"),
    "si": ("blue_band", "red_band"),
    "clay": ("swir1_band", "swir2_band"),
    "iron_oxide": ("red_band", "blue_band"),
    "vari": ("green_band", "red_band", "blue_band"),
    "gli": ("green_band", "red_band", "blue_band"),
    "custom": ("nir_band", "red_band"),
}

_PARAM_TO_CANONICAL: dict[str, str] = {
    "red_band": "red",
    "nir_band": "nir",
    "rededge_band": "rededge",
    "green_band": "green",
    "blue_band": "blue",
    "swir1_band": "swir16",
    "swir2_band": "swir22",
}

_BAND_DEFAULTS: dict[str, int] = {
    "red_band": 3,
    "nir_band": 5,
    "rededge_band": 4,
    "green_band": 2,
    "blue_band": 1,
    "swir1_band": 6,
    "swir2_band": 7,
}

_INDEX_TO_RAMP: dict[str, str] = {
    "ndmi": "ndmi",
    "ndre": "ndre",
    "cire": "ndre",
    "ndwi": "ndwi",
    "mndwi": "ndwi",
    "ndti": "ndti",
    "ndsi": "ndsi",
    "nbr": "nbr",
    "nbr2": "nbr",
    "bai": "bai",
    "ndbi": "ndbi",
    "bsi": "bsi",
    "si": "si",
    "clay": "clay",
    "iron_oxide": "iron_oxide",
}

_RATIO_CLAMPS: dict[str, tuple[float, float]] = {
    "bai": (0.0, 2000.0),
    "cire": (-1.0, 15.0),
    "si": (0.0, 10.0),
    "clay": (0.0, 10.0),
    "iron_oxide": (0.0, 10.0),
}


def barrier_vegetation_index(ctx: dict) -> dict:
    """Compute the selected spectral index in 2048px streaming windows."""
    import math

    import numpy as np
    import rasterio
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.imagery import band_map_for_raster, band_scale_offsets
    from lynceus.processing.raster_io import _open_tiled_output

    prov_doc = provenance.build_provenance(ctx, "vegetation_index.tif")
    session = Path(ctx["session_dir"])
    src = Path(
        ctx.get("imagery_path")
        or ctx.get("raster_path")
        or ctx.get("in0_path", "")
        or str(session / "multispectral.tif")
    )
    if not src.is_file():
        raise RuntimeError(
            "Spectral Index requires a multiband raster wired to its input"
        )

    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = Path(scoped_file(ctx, "vegetation_index.tif"))

    preset = str(ctx.get("index", "ndvi") or "ndvi").lower()
    if preset not in _INDEX_BANDS:
        raise RuntimeError(
            f"Unknown spectral index '{preset}' "
            f"(expected {', '.join(sorted(_INDEX_BANDS))})"
        )

    band_keys = _INDEX_BANDS[preset]
    auto_bands = bool(ctx.get("auto_bands", True))
    bmap = band_map_for_raster(src) if auto_bands else {}

    band_numbers: list[int] = []
    for key in band_keys:
        canon = _PARAM_TO_CANONICAL[key]
        if auto_bands and canon in bmap:
            band_numbers.append(int(bmap[canon]))
        else:
            band_numbers.append(int(ctx.get(key, _BAND_DEFAULTS[key])))

    warnings: list[str] = []
    any_valid = False
    evi_uncalibrated = False
    total_valid_cells = 0
    neg_input_cells = 0
    saturated_ratio_cells = 0
    L = float(ctx.get("soil_brightness_L", 0.5))
    stretch_mode = str(ctx.get("stretch_mode", "parcel") or "parcel").strip().lower()
    if stretch_mode not in ("parcel", "fixed", "positive"):
        stretch_mode = "parcel"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    with rasterio.open(str(src)) as ds:
        for bnum in band_numbers:
            if bnum < 1 or bnum > ds.count:
                raise RuntimeError(
                    f"Band {bnum} out of range (1..{ds.count}) for {src.name}"
                )
        src_nd = float(ds.nodata) if ds.nodata is not None else None
        scale_offsets = band_scale_offsets(src, band_numbers)
        crs_out = clean_crs(ctx.get("crs")) or (str(ds.crs) if ds.crs else None)
        sample_step = max(
            1, int(math.sqrt(max(1, (int(ds.width) * int(ds.height)) / 250_000)))
        )
        sample_chunks: list[np.ndarray] = []

        try:
            with _open_tiled_output(
                tmp_path,
                int(ds.width),
                int(ds.height),
                ds.transform,
                crs_out,
                nodata,
                1,
                "float32",
                metadata=prov_doc,
                blocksize=512,
                zlevel=1,
            ) as dst:
                dst.set_band_description(1, preset.upper())

                for r0 in range(0, int(ds.height), _INDEX_BLOCK):
                    bh = min(_INDEX_BLOCK, int(ds.height) - r0)
                    for c0 in range(0, int(ds.width), _INDEX_BLOCK):
                        bw = min(_INDEX_BLOCK, int(ds.width) - c0)
                        win = Window(c0, r0, bw, bh)
                        bands = ds.read(band_numbers, window=win).astype(
                            np.float32, copy=False
                        )

                        valid = np.ones((bh, bw), dtype=bool)
                        for b_arr in bands:
                            valid &= np.isfinite(b_arr)
                            valid &= b_arr != np.float32(nodata)
                            if src_nd is not None and math.isfinite(src_nd):
                                valid &= b_arr != np.float32(src_nd)

                        if not valid.any():
                            continue

                        for b_i, (sc, off) in enumerate(scale_offsets):
                            if sc != 1.0 or off != 0.0:
                                bands[b_i, valid] = (
                                    bands[b_i, valid] * np.float32(sc)
                                    + np.float32(off)
                                )

                        if preset == "evi" and not evi_uncalibrated:
                            if float(np.max(bands[0][valid])) > 2.0 or float(np.max(bands[1][valid])) > 2.0:
                                evi_uncalibrated = True

                        neg_mask = np.zeros((bh, bw), dtype=bool)
                        for b_arr in bands:
                            neg_mask |= valid & (b_arr < np.float32(-0.01))

                        if preset in ("vari", "gli"):
                            g, r, b = bands[0], bands[1], bands[2]
                            if preset == "vari":
                                top, bottom = g - r, g + r - b
                            else:
                                top, bottom = np.float32(2.0) * g - r - b, np.float32(2.0) * g + r + b
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(valid & (bottom != 0.0), top / bottom, np.nan)
                        elif preset == "evi":
                            nir, red, blue = bands[0], bands[1], bands[2]
                            top = np.float32(2.5) * (nir - red)
                            bottom = (
                                nir
                                + np.float32(6.0) * red
                                - np.float32(7.5) * blue
                                + np.float32(1.0)
                            )
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(valid & (bottom != 0.0), top / bottom, np.nan)
                        elif preset == "bsi":
                            swir1, red, nir, blue = bands[0], bands[1], bands[2], bands[3]
                            top = (swir1 + red) - (nir + blue)
                            bottom = (swir1 + red) + (nir + blue)
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(valid & (bottom != 0.0), top / bottom, np.nan)
                        elif preset == "msavi2":
                            nir, red = bands[0], bands[1]
                            two = np.float32(2.0)
                            one = np.float32(1.0)
                            inner = np.maximum(
                                (two * nir + one) ** 2 - np.float32(8.0) * (nir - red),
                                np.float32(0.0),
                            )
                            ratio = np.where(
                                valid,
                                np.float32(0.5) * (two * nir + one - np.sqrt(inner)),
                                np.nan,
                            )
                        elif preset == "bai":
                            red, nir = bands[0], bands[1]
                            denom = (
                                (np.float32(0.1) - red) ** 2
                                + (np.float32(0.06) - nir) ** 2
                            )
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(
                                    valid & (denom > np.float32(1e-8)),
                                    np.float32(1.0) / denom,
                                    np.nan,
                                )
                        elif preset == "cire":
                            nir, re_b = bands[0], bands[1]
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(
                                    valid & (re_b > np.float32(1e-6)),
                                    (nir / re_b) - np.float32(1.0),
                                    np.nan,
                                )
                        elif preset == "si":
                            blue, red = bands[0], bands[1]
                            ratio = np.where(
                                valid,
                                np.sqrt(np.maximum(blue * red, np.float32(0.0))),
                                np.nan,
                            )
                        elif preset in ("clay", "iron_oxide"):
                            num, den = bands[0], bands[1]
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(
                                    valid & (den > np.float32(1e-6)), num / den, np.nan
                                )
                        else:
                            a, b = bands[0], bands[1]
                            top, bottom = a - b, a + b
                            if preset == "savi":
                                L32 = np.float32(L)
                                bottom = bottom + L32
                                top = top * (np.float32(1.0) + L32)
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ratio = np.where(valid & (bottom != 0.0), top / bottom, np.nan)

                        finite = np.isfinite(ratio)
                        if not finite.any():
                            continue

                        any_valid = True
                        total_valid_cells += int(np.count_nonzero(finite))
                        neg_input_cells += int(np.count_nonzero(neg_mask & finite))
                        lo_clip, hi_clip = _RATIO_CLAMPS.get(preset, (-1.0, 1.0))
                        if preset not in _RATIO_CLAMPS:
                            saturated_ratio_cells += int(
                                np.count_nonzero(finite & (np.abs(ratio) > 1.0001))
                            )
                        clipped = np.clip(
                            ratio[finite],
                            np.float32(lo_clip),
                            np.float32(hi_clip),
                        ).astype(np.float32)
                        out_blk = np.full((bh, bw), nodata, dtype=np.float32)
                        out_blk[finite] = clipped
                        dst.write(out_blk, 1, window=win)
                        if stretch_mode == "parcel":
                            sub_v = out_blk[::sample_step, ::sample_step]
                            sub_m = finite[::sample_step, ::sample_step]
                            if sub_m.any():
                                sample_chunks.append(sub_v[sub_m])

            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    ramp_key = _INDEX_TO_RAMP.get(preset, "ndvi")
    if any_valid:
        from lynceus.processing.qml_style import RAMPS, generate_qml

        base_ramp = RAMPS[ramp_key]
        ramp_prefix = str(base_ramp["name"]).split(" (")[0]
        style_entry = {
            "name": f"{ramp_prefix} ({preset.upper()})",
            "stops": base_ramp["stops"],
        }
        if stretch_mode == "fixed":
            style_entry["min"] = -1.0
            style_entry["max"] = 1.0
        elif stretch_mode == "positive":
            style_entry["min"] = 0.0
            style_entry["max"] = 1.0
        else:
            pcts = base_ramp.get("stretch", (2.0, 98.0))
            style_entry["stretch"] = pcts
            if sample_chunks:
                sample_arr = np.concatenate(sample_chunks)
                if sample_arr.size:
                    p_lo, p_hi = np.percentile(
                        sample_arr, (float(pcts[0]), float(pcts[1]))
                    )
                    if math.isfinite(float(p_lo)) and math.isfinite(float(p_hi)) and p_hi > p_lo:
                        style_entry["min"] = float(p_lo)
                        style_entry["max"] = float(p_hi)
        generate_qml(str(out_path), entry=style_entry)

    if not any_valid:
        warnings.append(
            "Multispectral input has no valid data; index written as all-NODATA"
        )
    if evi_uncalibrated:
        warnings.append(
            "EVI expects calibrated reflectance in [0, 1]; input values above 2.0 may distort the +1.0 canopy soil term."
        )
    if total_valid_cells > 0 and (
        neg_input_cells / total_valid_cells >= 0.05
        or (
            neg_input_cells > 0
            and saturated_ratio_cells / total_valid_cells >= 0.05
        )
    ):
        neg_pct = 100.0 * neg_input_cells / total_valid_cells
        sat_pct = 100.0 * saturated_ratio_cells / total_valid_cells
        warnings.append(
            f"{preset.upper()} input has negative reflectance pixels "
            f"({neg_pct:.1f}% < -0.01; {sat_pct:.1f}% saturated outside [-1, 1] before clipping). "
            "Verify radiometric/BOA offset calibration of the source imagery."
        )

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_raster": str(src),
            "index": preset,
            "formula": PROCESSING_SPECS["config_schema"]["index"]["option_hints"].get(preset, ""),
            "bands": band_numbers,
            "band_names": [_PARAM_TO_CANONICAL[k] for k in band_keys],
            "stretch_mode": stretch_mode,
            "ramp": ramp_key,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Spectral Index",
        "node": NODE_ID,
        "index": preset,
        "display_name": f"{preset.upper()} (Spectral Index)",
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
