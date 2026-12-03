# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Cloud & Shadow Mask (mask clouds, cirrus, and cloud shadows using QA bands)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.imagery.cloud_mask"
NODE_NAME = "Cloud & Shadow Mask"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Preprocess"

NODE_DESCRIPTION = (
    "<b>Cloud & Shadow Mask</b> -- Clean Clouds & Shadows from Imagery<br><br>"
    "Removes clouds, cloud shadows, thin cirrus haze, snow, and defective pixels "
    "from satellite imagery by marking them as empty (no data) across every "
    "spectral band.<br><br>"
    "<b>How it works:</b> Reads the image's quality classification band "
    "(Sentinel-2 <code>SCL</code> or Landsat <code>QA_PIXEL</code>) and clears "
    "every pixel matching the selected artifacts, while keeping the quality band "
    "and band metadata intact for vegetation indices and zonal statistics.<br><br>"
    "<b>Tips:</b> Leave <b>Quality band</b> at <code>0</code> so LynceusScan "
    "finds <code>SCL</code> or <code>QA_PIXEL</code> automatically. Keep "
    "<i>Mask snow and ice</i> off in alpine or winter scenes unless snow would "
    "distort your vegetation study."
)

INPUTS = (PortType.IMAGERY,)
OUTPUTS = (PortType.IMAGERY,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_cloud_mask",
    "input_ports": ("imagery",),
    "output_files": {"imagery": "imagery_cloud_masked.tif"},
    "output_port": "imagery",
    "output_globs": (
        "imagery_cloud_masked.tif",
        "imagery_cloud_masked.bands.json",
    ),
    "qml": {"imagery_cloud_masked.tif": "rgb"},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "sensor": {
            "type": "str",
            "default": "auto",
            "label": "Quality band standard",
            "options": [
                ("Auto-detect from imagery metadata (recommended)", "auto"),
                ("Sentinel-2 Scene Classification (SCL)", "sentinel2_scl"),
                ("Landsat Collection 2 (QA_PIXEL)", "landsat_qa"),
            ],
            "option_hints": {
                "auto": "Detects Sentinel-2 SCL or Landsat QA_PIXEL automatically from the imagery band metadata.",
                "sentinel2_scl": "Interprets ESA Sentinel-2 L2A Scene Classification classes (clouds, shadows, cirrus, snow, saturated).",
                "landsat_qa": "Interprets USGS Landsat Collection 2 pixel-quality bit flags.",
            },
            "description": "Standard used to read the pixel-quality band.",
            "impact": "Auto-detect works for all imported .SAFE, Landsat, and fetched scenes; choose manually only for plain GeoTIFF stacks without band metadata.",
            "group": "Cloud Mask",
        },
        "qa_band": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 64,
            "label": "Quality band number (0 = auto)",
            "description": "1-based band number containing the quality mask, or 0 to detect it automatically.",
            "impact": "Only set a band number manually if you imported an untagged GeoTIFF and know which band holds SCL or QA_PIXEL.",
            "group": "Cloud Mask",
            "advanced": True,
        },
        "mask_clouds": {
            "type": "bool",
            "default": True,
            "label": "Mask clouds",
            "description": "Hide opaque, medium/high-probability, and dilated cloud pixels.",
            "impact": "Clears all spectral bands over clouds so bright white pixels do not skew reflectance or indices.",
            "group": "Cloud Mask",
        },
        "mask_shadows": {
            "type": "bool",
            "default": True,
            "label": "Mask cloud shadows",
            "description": "Hide dark pixels darkened by cloud shadows.",
            "impact": "Prevents low shadow values from causing false stressed-vegetation readings.",
            "group": "Cloud Mask",
        },
        "mask_cirrus": {
            "type": "bool",
            "default": True,
            "label": "Mask thin cirrus haze",
            "description": "Hide high-altitude thin cirrus clouds.",
            "impact": "Reduces atmospheric haze distortion over crops, forests, and bare soil.",
            "group": "Cloud Mask",
        },
        "mask_snow": {
            "type": "bool",
            "default": False,
            "label": "Mask snow and ice",
            "description": "Hide pixels flagged as snow or ice.",
            "impact": "Enable for growing-season vegetation analysis; leave off when studying glaciers or winter cover.",
            "group": "Cloud Mask",
        },
        "mask_saturated": {
            "type": "bool",
            "default": True,
            "label": "Mask defective / saturated pixels",
            "description": "Hide sensor-saturated or corrupted detector pixels.",
            "impact": "Drops unusable sensor pixels before calculating indices or statistics.",
            "group": "Cloud Mask",
        },
    },
}


def barrier_cloud_mask(ctx: dict) -> dict:
    """Apply quality-band cloud/shadow mask in bounded 2048px windows."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.imagery import mask_clouds_windowed

    in_raw = str(ctx.get("imagery_path") or ctx.get("in0_path") or "").strip()
    in_path = Path(in_raw) if in_raw else Path(ctx["session_dir"]) / "imagery.tif"
    if not in_path.is_file():
        raise RuntimeError(
            "Cloud & Shadow Mask requires an imagery input wired to Imagery"
        )

    out_path = Path(scoped_file(ctx, "imagery_cloud_masked.tif"))
    prov_doc = provenance.build_provenance(ctx, "imagery_cloud_masked.tif")
    stats = mask_clouds_windowed(
        in_path,
        out_path,
        sensor=str(ctx.get("sensor", "auto") or "auto"),
        qa_band=int(ctx.get("qa_band", 0) or 0),
        mask_clouds=bool(ctx.get("mask_clouds", True)),
        mask_shadows=bool(ctx.get("mask_shadows", True)),
        mask_cirrus=bool(ctx.get("mask_cirrus", True)),
        mask_snow=bool(ctx.get("mask_snow", False)),
        mask_saturated=bool(ctx.get("mask_saturated", True)),
        metadata=prov_doc,
    )
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_imagery": str(in_path),
            "sensor": stats["sensor"],
            "masked_pixels": stats["masked_pixels"],
            "masked_pct": round(stats["masked_pct"], 2),
        },
    )
    return {
        "file": str(out_path),
        "kind": "Cloud Masked Imagery",
        "node": NODE_ID,
        "count": stats["masked_pixels"],
    }
