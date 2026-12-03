# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Input Imagery (import local multiband GeoTIFF, Sentinel-2 .SAFE, or Landsat C2)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.imagery.input_imagery"
NODE_NAME = "Input Imagery"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Input Imagery</b> -- Import Satellite or Multiband Imagery<br><br>"
    "Loads satellite or drone optical imagery into your workflow with its band "
    "names (Red, Green, Blue, NIR, Red Edge, SWIR) ready for vegetation indices "
    "and cloud masking.<br><br>"
    "<b>How it works:</b> Reads GeoTIFF/COG orthomosaics, Sentinel-2 L2A "
    "<code>.SAFE</code> folders or <code>.zip</code> bundles, and Landsat "
    "Collection 2 folders onto a unified raster grid, aligning band resolutions "
    "and converting raw sensor counts to surface reflectance when enabled.<br><br>"
    "<b>Tips:</b> Point to a Sentinel-2 <code>.SAFE</code> folder (or "
    "<code>MTD_MSIL2A.xml</code>), a Landsat <code>_MTL.json</code> / "
    "<code>_SR_B*.TIF</code> folder, or any multiband GeoTIFF."
)

INPUTS = ()
OUTPUTS = (PortType.IMAGERY,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_input_imagery",
    "output_port": "imagery",
    "output_globs": ("*/imagery.tif", "*/imagery.bands.json"),
    "input_file_key": "file_path",
    "session_file": "imagery.tif",
    "file_filters": "Imagery files (*.tif *.tiff *.jp2 *.vrt *.xml *.json *.zip)",
    "qml": {"imagery.tif": "rgb"},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "sensor_preset": {
            "type": "str",
            "default": "auto",
            "label": "Band layout (for plain GeoTIFF)",
            "options": [
                ("Auto-detect from file (recommended)", "auto"),
                ("Standard RGB (Red, Green, Blue)", "rgb"),
                ("5-band Drone (Blue, Green, Red, Red Edge, NIR)", "bgr_re_nir"),
                ("Sentinel-2 band order", "sentinel2"),
                ("Landsat band order", "landsat"),
            ],
            "option_hints": {
                "auto": "Reads embedded band names and wavelengths if present; falls back to band count.",
                "rgb": "Treats bands 1, 2, 3 as Red, Green, Blue (ideal for drone RGB orthomosaics).",
                "bgr_re_nir": "Maps 5-band multispectral drone stacks (e.g. MicaSense / DJI Multispectral) in Blue-Green-Red-RedEdge-NIR order.",
                "sentinel2": "Assumes Sentinel-2 band ordering on pre-stacked GeoTIFF exports.",
                "landsat": "Assumes Landsat Collection 2 band ordering on pre-stacked GeoTIFF exports.",
            },
            "description": "Tells LynceusScan which color/spectral band is stored in each channel of a plain GeoTIFF.",
            "impact": "Only used for plain GeoTIFFs without metadata; Sentinel-2 .SAFE and Landsat folders always map bands automatically.",
            "group": "Imagery",
        },
        "band_preset": {
            "type": "str",
            "default": "all",
            "label": "Bands to include",
            "options": [
                ("All available bands (including SWIR & QA)", "all"),
                ("RGB + Near-Infrared (+ QA)", "rgb_nir"),
                ("Full vegetation set (RGB, Red Edge, NIR, SWIR + QA)", "vegetation_full"),
                ("True Color only (Red, Green, Blue)", "rgb"),
            ],
            "option_hints": {
                "all": "Imports every spectral and quality band available in the scene.",
                "rgb_nir": "Compact 4-band stack plus quality mask: supports True Color, NDVI, GNDVI, SAVI, EVI, and NDWI.",
                "vegetation_full": "Includes Red Edge and SWIR bands needed for NDRE, NDMI, NBR, and NDBI.",
                "rgb": "Fastest and smallest output (Red, Green, Blue only); sufficient for visual inspection and VARI.",
            },
            "description": "Subset of bands to extract from Sentinel-2 .SAFE or Landsat scenes.",
            "impact": "Choosing a smaller band set speeds up import and reduces output file size.",
            "group": "Imagery",
        },
        "resolution_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 500.0,
            "label": "Output pixel size (m, 0 = native)",
            "description": "Target ground pixel size in meters (0 keeps the sensor's native resolution).",
            "impact": "Values above 0 resample every band to that grid spacing (e.g. set 20 for smaller files or 10 to match Sentinel-2 RGB/NIR).",
            "group": "Imagery",
            "advanced": True,
        },
        "calibrate_reflectance": {
            "type": "bool",
            "default": True,
            "label": "Convert to surface reflectance (0-1)",
            "description": "Scales raw Sentinel-2 and Landsat integer numbers into physical reflectance values (0.0 to 1.0).",
            "impact": "Essential for accurate vegetation indices and cloud-masked comparisons across dates; leaves quality bands untouched.",
            "group": "Calibration",
        },
    },
}


def barrier_input_imagery(ctx: dict) -> dict:
    """Ingest a local multiband image, Sentinel-2 .SAFE, or Landsat C2 scene."""
    from lynceus.processing import provenance
    from lynceus.processing.imagery import ingest_local_imagery

    session = Path(ctx["session_dir"])
    src_raw = str(ctx.get("file_path", "") or "").strip()
    if not src_raw or not Path(src_raw).exists():
        raise RuntimeError(
            f"{NODE_NAME}: file or directory not found: {src_raw or '(none selected)'}"
        )

    from lynceus.nodes._paths import node_dir_name

    dst = session / node_dir_name(ctx) / "imagery.tif"
    prov_doc = provenance.build_provenance(ctx, "imagery.tif")
    res = ingest_local_imagery(
        src_raw,
        dst,
        sensor_preset=str(ctx.get("sensor_preset", "auto") or "auto"),
        band_preset=str(ctx.get("band_preset", "all") or "all"),
        resolution_m=float(ctx.get("resolution_m", 0.0) or 0.0),
        calibrate_reflectance=bool(ctx.get("calibrate_reflectance", True)),
        metadata=prov_doc,
    )
    provenance.write_sidecar(
        dst,
        prov_doc,
        {"source_file": src_raw, "sensor": res["sensor"], "bands": res["bands"]},
    )
    payload: dict = {
        "file": str(dst),
        "kind": "Imagery",
        "node": NODE_ID,
        "source_file": src_raw,
    }
    if res.get("warnings"):
        payload["warnings"] = list(res["warnings"])
    return payload
