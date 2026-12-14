# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Fetch Satellite Imagery (open STAC search + windowed COG download)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.imagery.fetch_satellite"
NODE_NAME = "Fetch Satellite Imagery"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Fetch Satellite Imagery</b> -- Download Open Satellite &amp; DEM Data<br><br>"
    "Searches public satellite catalogs (Earth Search, Microsoft Planetary "
    "Computer, or a custom STAC server) and downloads only the imagery cutting "
    "through your area of interest.<br><br>"
    "<b>How it works:</b> Reads your study area from an optional connected "
    "<b>AOI</b> layer (such as a LiDAR <i>Scan Area &amp; Perimeter</i>) or manual "
    "coordinates below, picks the most recent clear scene by default (or clearest "
    "single date / cloud-free median composite), caches it locally, and outputs calibrated bands.<br><br>"
    "<b>Tips:</b> Leave <b>Target pixel size</b> at <code>0</code> for native "
    "resolution (10 m Sentinel-2, 30 m Landsat/DEM)."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        name="AOI",
        required=False,
        accepts=(PortType.VECTOR, PortType.RASTER),
    ),
)
OUTPUTS = (PortType.IMAGERY,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_fetch_satellite",
    "requires_network": True,
    "input_ports": ("data",),
    "output_files": {"imagery": "satellite_imagery.tif"},
    "output_port": "imagery",
    "output_globs": (
        "satellite_imagery.tif",
        "satellite_imagery.bands.json",
        "stac_items.json",
    ),
    "qml": {"satellite_imagery.tif": {"self_styled": True}},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "provider": {
            "type": "str",
            "default": "earth_search",
            "label": "Satellite catalog provider",
            "options": [
                ("Element 84 Earth Search (AWS, open access)", "earth_search"),
                ("Microsoft Planetary Computer (open access)", "planetary_computer"),
                ("Custom STAC API server", "custom_stac"),
            ],
            "option_hints": {
                "earth_search": "Fast public AWS catalog for Sentinel-2 L2A and Copernicus DEM; no account or API key needed.",
                "planetary_computer": "Public Microsoft catalog hosting Sentinel-2 L2A, Landsat C2 L2, and Copernicus DEM; no account needed.",
                "custom_stac": "Connects to your organization's own private or institutional STAC API server.",
            },
            "description": "Public or custom catalog service used to search satellite imagery.",
            "impact": "Both Earth Search and Planetary Computer work immediately without accounts or API keys.",
            "group": "Source",
        },
        "custom_stac_url": {
            "type": "str",
            "default": "",
            "label": "Custom STAC API URL",
            "description": "Root URL of your custom STAC catalog endpoint.",
            "impact": "Used only when Custom STAC API server is selected above.",
            "group": "Source",
            "visible_when": {"provider": "custom_stac"},
        },
        "collection": {
            "type": "str",
            "default": "sentinel-2-l2a",
            "label": "Satellite or elevation dataset",
            "options": [
                ("Sentinel-2 L2A (10 m optical imagery)", "sentinel-2-l2a"),
                ("Sentinel-1 RTC SAR (10 m radar, cloud-free)", "sentinel-1-rtc"),
                ("HLS Sentinel-2 (30 m native, fast regional)", "hls2-s30"),
                ("HLS Landsat (30 m native, fast regional)", "hls2-l30"),
                ("Landsat C2 L2 (30 m optical imagery)", "landsat-c2-l2"),
                ("Copernicus DEM GLO-30 (30 m global terrain)", "cop-dem-glo-30"),
            ],
            "option_hints": {
                "sentinel-2-l2a": "ESA 10 m multispectral satellite imagery (includes Red Edge, SWIR, and cloud mask SCL); ~5-day revisit.",
                "sentinel-1-rtc": "ESA 10 m C-band SAR Radiometric Terrain Corrected (VV + VH linear backscatter, penetrates 100% cloud cover). Available on Microsoft Planetary Computer.",
                "hls2-s30": "NASA Harmonized Landsat Sentinel-2 at native 30 m (RGB, Red Edge, NIR, SWIR, and Fmask) — ideal for fast provincial/regional cubes on Planetary Computer.",
                "hls2-l30": "NASA Harmonized Landsat-8/9 at native 30 m (RGB, NIR, SWIR, and Fmask) — ideal for fast regional time series on Planetary Computer.",
                "landsat-c2-l2": "USGS/NASA 30 m multispectral archive (Surface Reflectance + QA_PIXEL cloud mask); select Planetary Computer if needed.",
                "cop-dem-glo-30": "Global 30 m terrain elevation model useful for regional relief context where LiDAR is unavailable.",
            },
            "description": "Satellite mission or global terrain dataset to download.",
            "impact": "Determines native pixel size, spectral bands available, and date range applicability.",
            "group": "Source",
        },
        "date_start": {
            "type": "str",
            "default": "",
            "label": "Start date (YYYY-MM-DD, blank = recent)",
            "description": "Earliest satellite acquisition date (UTC). Leave both dates blank to automatically fetch the most recent available imagery.",
            "impact": "Tight seasonal dates give more consistent vegetation growth comparisons.",
            "group": "Query",
            "visible_when": {"collection": ["sentinel-2-l2a", "sentinel-1-rtc", "hls2-s30", "hls2-l30", "landsat-c2-l2"]},
        },
        "date_end": {
            "type": "str",
            "default": "",
            "label": "End date (YYYY-MM-DD, blank = today)",
            "description": "Latest satellite acquisition date (UTC). Leave blank for today.",
            "impact": "Widen the date range if cloudy weather leaves too few clear images.",
            "group": "Query",
            "visible_when": {"collection": ["sentinel-2-l2a", "sentinel-1-rtc", "hls2-s30", "hls2-l30", "landsat-c2-l2"]},
        },
        "max_cloud_cover": {
            "type": "float",
            "default": 20.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Maximum cloud cover (%)",
            "description": "Reject satellite scenes with higher total cloud percentage (0-100).",
            "impact": "Raise toward 40-60% in cloudy regions, especially when using median compositing to fill cloud gaps.",
            "group": "Query",
            "visible_when": {"collection": ["sentinel-2-l2a", "hls2-s30", "hls2-l30", "landsat-c2-l2"]},
        },
        "compositing": {
            "type": "str",
            "default": "most_recent",
            "label": "Multi-scene selection",
            "options": [
                ("Most recent clear scene", "most_recent"),
                ("Least cloudy single scene", "least_cloudy"),
                ("Cloud-free median composite", "median_composite"),
            ],
            "option_hints": {
                "most_recent": "Picks the newest available scene(s) within your cloud-cover limit -- fastest download and always up to date.",
                "least_cloudy": "Picks the clearest single date in your range -- fastest download and preserves an exact capture date.",
                "median_composite": "Combines multiple dates after removing clouds and shadows, taking the median per pixel to fill cloudy patches.",
            },
            "description": "How candidate satellite scenes over your date range are combined.",
            "impact": "Median compositing removes persistent clouds at the cost of averaging values across several dates.",
            "group": "Compositing",
            "visible_when": {"collection": ["sentinel-2-l2a", "sentinel-1-rtc", "hls2-s30", "hls2-l30", "landsat-c2-l2"]},
        },
        "max_scenes": {
            "type": "int",
            "default": 5,
            "minimum": 1,
            "maximum": 20,
            "label": "Scenes to combine (median mode)",
            "description": "Maximum number of clear scenes blended when building a cloud-free median composite.",
            "impact": "More scenes fill stubborn cloud shadows better, with proportionally longer download time.",
            "group": "Compositing",
            "visible_when": {
                "collection": ["sentinel-2-l2a", "sentinel-1-rtc", "hls2-s30", "hls2-l30", "landsat-c2-l2"],
                "compositing": "median_composite",
            },
        },
        "band_preset": {
            "type": "str",
            "default": "rgb_nir",
            "label": "Bands to download",
            "options": [
                ("RGB + Near-Infrared (+ QA)", "rgb_nir"),
                ("Full vegetation set (RGB, Red Edge, NIR, SWIR + QA)", "vegetation_full"),
                ("True Color only (Red, Green, Blue)", "rgb"),
            ],
            "option_hints": {
                "rgb_nir": "Compact 10 m Sentinel-2 stack: supports True Color, NDVI, GNDVI, SAVI, EVI, and NDWI.",
                "vegetation_full": "Adds Red Edge and SWIR bands required for NDRE, NDMI moisture, NBR burn, and NDBI built-up maps.",
                "rgb": "Fastest download with Red, Green, and Blue bands only; works with True Color and VARI/GLI.",
            },
            "description": "Set of spectral bands to fetch from each scene.",
            "impact": "Downloading only needed bands cuts transfer size and processing time substantially.",
            "group": "Bands",
            "visible_when": {"collection": ["sentinel-2-l2a", "hls2-s30", "hls2-l30", "landsat-c2-l2"]},
        },
        "sharpen_20m": {
            "type": "bool",
            "default": True,
            "label": "Sharpen 20 m Sentinel-2 bands to 10 m",
            "description": "Sharpens Sentinel-2's 20 m Red Edge and SWIR bands using high-resolution 10 m bands while preserving true reflectance.",
            "impact": "Gives crisp 10 m NDRE, NDMI, NBR, and NDBI detail instead of blocky 20 m edges.",
            "group": "Bands",
            "visible_when": {"collection": "sentinel-2-l2a"},
        },
        "resolution_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1000.0,
            "label": "Target pixel size (m, 0 = native)",
            "description": "Requested ground pixel size in meters (0 uses the satellite's native resolution).",
            "impact": "Increasing pixel size reduces download volume for regional views; 0 keeps 10 m Sentinel-2 or 30 m Landsat/DEM.",
            "group": "Grid",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = auto UTM)",
            "description": "Optional output Coordinate Reference System such as EPSG:32719 (leave blank to match connected AOI or local UTM).",
            "impact": "Reprojects remote cloud imagery automatically into your project's metric coordinate system.",
            "group": "Grid",
        },
        "aoi_wkt": {
            "type": "str",
            "default": "",
            "label": "Manual study area (WKT or lon/lat bbox)",
            "description": "Manual WGS84 bounding box (min_lon,min_lat,max_lon,max_lat) or WKT polygon used when no AOI layer is connected.",
            "impact": "Automatically ignored whenever an AOI Vector or AOI Raster layer is connected.",
            "group": "Area",
        },
        "clip_to_aoi": {
            "type": "bool",
            "default": True,
            "label": "Clip strictly to AOI outline",
            "description": "Clear pixels outside the connected AOI polygon or valid (non-NoData) raster footprint rather than keeping the full enclosing rectangle.",
            "impact": "Produces clean parcel- or canopy-shaped imagery when an AOI polygon or masked raster (e.g. filtered CHM) is connected.",
            "group": "Area",
        },
        "min_aoi_coverage_pct": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Minimum raster AOI coverage (%)",
            "description": "When clipping with a fine masked raster (such as a 0.3 m CHM), require at least this percentage of valid AOI pixels inside each coarser output pixel (0 = keep center-valid pixels).",
            "impact": "Set to 50% to exclude coarse 10 m / 30 m satellite cells that only touch tiny canopy edges or narrow roads.",
            "group": "Area",
            "advanced": True,
        },
        "calibrate_reflectance": {
            "type": "bool",
            "default": True,
            "label": "Convert to surface reflectance (0-1)",
            "description": "Scales raw satellite counts into physical surface reflectance (0.0 to 1.0).",
            "impact": "Recommended so indices such as EVI and multi-date comparisons remain physically consistent.",
            "group": "Calibration",
            "advanced": True,
        },
        "use_cache": {
            "type": "bool",
            "default": True,
            "label": "Reuse local download cache",
            "description": "Stores fetched imagery locally so re-running identical parameters finishes offline without re-downloading.",
            "impact": "Saves bandwidth and makes experimentation instant; disable only if forcing a fresh catalog download.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def barrier_fetch_satellite(ctx: dict) -> dict:
    """Query open STAC catalog and write AOI-clipped satellite imagery + sidecars."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.imagery import fetch_stac_imagery
    from lynceus.processing.qml_style import generate_qml

    collection = str(ctx.get("collection", "sentinel-2-l2a") or "sentinel-2-l2a").strip()
    out_path = Path(scoped_file(ctx, "satellite_imagery.tif"))
    prov_doc = provenance.build_provenance(ctx, "satellite_imagery.tif")
    res = fetch_stac_imagery(ctx, out_path=out_path, metadata=prov_doc)
    generate_qml(
        str(out_path),
        ramp_key="dtm" if collection == "cop-dem-glo-30" else "rgb",
    )
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "provider": str(ctx.get("provider", "earth_search")),
            "collection": collection,
            "acquired_date": res.get("acquired_date") or "",
            "cache_hit": bool(res.get("cache_hit")),
            "scenes_used": res.get("scenes_used"),
            "clipped_to_aoi": bool(res.get("clipped_to_aoi")),
            "sharpened_20m": bool(res.get("sharpened_20m")),
            "timings": res.get("timings"),
        },
    )
    return {
        "file": str(out_path),
        "kind": "Elevation DEM" if collection == "cop-dem-glo-30" else "Satellite Imagery",
        "node": NODE_ID,
    }
