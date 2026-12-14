# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Satellite & multiband imagery ingestion, STAC/COG streaming, and cloud masking.

Strictly Qt-free and free of top-level PROJ/geopandas/pyogrio imports so the GUI
process honors the Single PROJ Stack rule when inspecting raster band metadata
for composite display. Worker-only CRS transforms lazy-import pyogrio/pyproj/shapely.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from lynceus.processing.raster_io import _open_tiled_output

logger = logging.getLogger(__name__)

IMAGERY_BLOCK = 2048
IMAGERY_NODATA = -9999.0
IMAGERY_UINT16_NODATA = 65535
IMAGERY_REFLECTANCE_SCALE = 0.0001
IMAGERY_REFLECTANCE_OFFSET = 0.0
STAC_MAX_WORKERS = 32

STAC_PROVIDERS: dict[str, str] = {
    "earth_search": "https://earth-search.aws.element84.com/v1",
    "planetary_computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
}

_BAND_ALIASES: dict[str, str] = {
    "blue": "blue",
    "b02": "blue",
    "b2": "blue",
    "sr_b2": "blue",
    "green": "green",
    "b03": "green",
    "b3": "green",
    "sr_b3": "green",
    "red": "red",
    "b04": "red",
    "b4": "red",
    "sr_b4": "red",
    "rededge": "rededge",
    "rededge1": "rededge",
    "red_edge": "rededge",
    "re1": "rededge",
    "b05": "rededge",
    "b5": "rededge",
    "rededge2": "rededge2",
    "re2": "rededge2",
    "b06": "rededge2",
    "b6": "rededge2",
    "rededge3": "rededge3",
    "re3": "rededge3",
    "b07": "rededge3",
    "b7": "rededge3",
    "nir": "nir",
    "nir08": "nir",
    "b08": "nir",
    "b8": "nir",
    "b8a": "nir",
    "sr_b5": "nir",
    "swir16": "swir16",
    "swir1": "swir16",
    "b11": "swir16",
    "sr_b6": "swir16",
    "swir22": "swir22",
    "swir2": "swir22",
    "b12": "swir22",
    "sr_b7": "swir22",
    "scl": "scl",
    "scene_classification": "scl",
    "qa_pixel": "qa_pixel",
    "qa": "qa_pixel",
    "pixel_qa": "qa_pixel",
    "fmask": "fmask",
    "data": "elevation",
    "dem": "elevation",
    "elevation": "elevation",
    "vv": "vv",
    "vh": "vh",
}

_QA_CANONICAL_BANDS = frozenset({"scl", "qa_pixel", "fmask"})
_S2_GUIDE_10M_BANDS = frozenset({"blue", "green", "red", "nir"})
_S2_TARGET_20M_BANDS = frozenset(
    {"rededge", "rededge2", "rededge3", "swir16", "swir22"}
)

# Ordered specs: (canonical_name, (stac_asset_candidates, ...), is_qa)
_S2_BAND_TABLE: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("blue", ("blue", "B02", "b02"), False),
    ("green", ("green", "B03", "b03"), False),
    ("red", ("red", "B04", "b04"), False),
    ("rededge", ("rededge1", "B05", "b05"), False),
    ("rededge2", ("rededge2", "B06", "b06"), False),
    ("rededge3", ("rededge3", "B07", "b07"), False),
    ("nir", ("nir", "B08", "b08", "nir08", "B8A"), False),
    ("swir16", ("swir16", "B11", "b11"), False),
    ("swir22", ("swir22", "B12", "b12"), False),
    ("scl", ("scl", "SCL"), True),
)

_L8_BAND_TABLE: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("blue", ("blue", "SR_B2", "sr_b2"), False),
    ("green", ("green", "SR_B3", "sr_b3"), False),
    ("red", ("red", "SR_B4", "sr_b4"), False),
    ("nir", ("nir08", "SR_B5", "sr_b5", "nir"), False),
    ("swir16", ("swir16", "SR_B6", "sr_b6"), False),
    ("swir22", ("swir22", "SR_B7", "sr_b7"), False),
    ("qa_pixel", ("qa_pixel", "QA_PIXEL"), True),
)

_HLS_S30_BAND_TABLE: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("blue", ("B02", "blue", "b02"), False),
    ("green", ("B03", "green", "b03"), False),
    ("red", ("B04", "red", "b04"), False),
    ("rededge", ("B05", "rededge1", "b05"), False),
    ("rededge2", ("B06", "rededge2", "b06"), False),
    ("rededge3", ("B07", "rededge3", "b07"), False),
    ("nir", ("B8A", "nir08", "nir", "b8a"), False),
    ("swir16", ("B11", "swir16", "b11"), False),
    ("swir22", ("B12", "swir22", "b12"), False),
    ("fmask", ("Fmask", "fmask", "FMASK"), True),
)

_HLS_L30_BAND_TABLE: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("blue", ("B02", "blue", "b02"), False),
    ("green", ("B03", "green", "b03"), False),
    ("red", ("B04", "red", "b04"), False),
    ("nir", ("B05", "nir08", "nir", "b05"), False),
    ("swir16", ("B06", "swir16", "b06"), False),
    ("swir22", ("B07", "swir22", "b07"), False),
    ("fmask", ("Fmask", "fmask", "FMASK"), True),
)

_COPDEM_BAND_TABLE: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("elevation", ("data", "elevation", "dem"), False),
)

_S1_RTC_BAND_TABLE: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("vv", ("vv", "VV"), False),
    ("vh", ("vh", "VH"), False),
)

_COLLECTION_PRESETS: dict[str, tuple[str, ...]] = {
    "rgb": ("red", "green", "blue"),
    "rgb_nir": ("blue", "green", "red", "nir", "scl", "qa_pixel", "fmask"),
    "vegetation_full": (
        "blue",
        "green",
        "red",
        "rededge",
        "rededge2",
        "rededge3",
        "nir",
        "swir16",
        "swir22",
        "scl",
        "qa_pixel",
        "fmask",
    ),
    "all": (
        "blue",
        "green",
        "red",
        "rededge",
        "rededge2",
        "rededge3",
        "nir",
        "swir16",
        "swir22",
        "scl",
        "qa_pixel",
        "fmask",
    ),
}


def normalize_band_name(name: str | None) -> str:
    """Normalize a sensor/asset/description name into a canonical band token."""
    raw = str(name or "").strip().lower()
    if not raw:
        return ""
    if raw in _BAND_ALIASES:
        return _BAND_ALIASES[raw]
    cleaned = raw.replace("-", "_").replace(" ", "_")
    if cleaned in _BAND_ALIASES:
        return _BAND_ALIASES[cleaned]
    for token in cleaned.split("_"):
        if token in _BAND_ALIASES:
            return _BAND_ALIASES[token]
    return raw


def bands_sidecar_path(raster_path: str | Path) -> Path:
    """Path to the `.bands.json` sidecar accompanying a GeoTIFF."""
    return Path(raster_path).with_suffix(".bands.json")


def read_bands_sidecar(raster_path: str | Path) -> dict | None:
    """Read `<stem>.bands.json` if present and valid."""
    sidecar = bands_sidecar_path(raster_path)
    if not sidecar.is_file():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_bands_sidecar(raster_path: str | Path, meta: dict) -> Path:
    """Atomically write `<stem>.bands.json` next to ``raster_path``."""
    sidecar = bands_sidecar_path(raster_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    try:
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(sidecar)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return sidecar


def band_map_for_raster(raster_path: str | Path) -> dict[str, int]:
    """Return `{canonical_band: 1-based index}` from sidecar or GDAL descriptions."""
    mapping: dict[str, int] = {}
    sidecar = read_bands_sidecar(raster_path)
    if sidecar and isinstance(sidecar.get("bands"), list):
        for entry in sidecar["bands"]:
            if not isinstance(entry, dict):
                continue
            try:
                idx = int(entry["index"])
            except (KeyError, TypeError, ValueError):
                continue
            canon = normalize_band_name(entry.get("name"))
            if canon and idx >= 1 and canon not in mapping:
                mapping[canon] = idx
    if mapping:
        return mapping
    try:
        with rasterio.open(str(raster_path)) as src:
            for idx, desc in enumerate(src.descriptions or (), start=1):
                canon = normalize_band_name(desc)
                if canon and canon not in mapping:
                    mapping[canon] = idx
    except Exception:
        pass
    return mapping


def resolve_band_index(
    raster_path: str | Path, canonical_name: str, fallback: int | None = None
) -> int | None:
    """Resolve a 1-based band index for ``canonical_name`` or return ``fallback``."""
    mapping = band_map_for_raster(raster_path)
    target = normalize_band_name(canonical_name)
    if target in mapping:
        return mapping[target]
    return fallback


def band_scale_offsets(
    raster_path: str | Path, band_indices: list[int] | tuple[int, ...]
) -> list[tuple[float, float]]:
    """Return ``[(scale, offset), ...]`` for 1-based bands from GeoTIFF or `.bands.json`."""
    sidecar = read_bands_sidecar(raster_path)
    sidecar_map: dict[int, tuple[float, float]] = {}
    if sidecar and isinstance(sidecar.get("bands"), list):
        for entry in sidecar["bands"]:
            if not isinstance(entry, dict) or "index" not in entry:
                continue
            try:
                b_idx = int(entry["index"])
                sc = float(entry.get("scale", 1.0))
                off = float(entry.get("offset", 0.0))
                sidecar_map[b_idx] = (sc, off)
            except (TypeError, ValueError):
                continue

    scales_tup: tuple = ()
    offsets_tup: tuple = ()
    try:
        with rasterio.open(str(raster_path)) as src:
            scales_tup = tuple(src.scales or ())
            offsets_tup = tuple(src.offsets or ())
    except Exception:
        pass

    result: list[tuple[float, float]] = []
    for raw_idx in band_indices:
        idx = int(raw_idx)
        sc = float(scales_tup[idx - 1]) if 1 <= idx <= len(scales_tup) else 1.0
        off = float(offsets_tup[idx - 1]) if 1 <= idx <= len(offsets_tup) else 0.0
        if sc == 1.0 and off == 0.0 and idx in sidecar_map:
            sc, off = sidecar_map[idx]
        result.append((sc, off))
    return result


def detect_rgb_composites(
    raster_path: str | Path,
) -> list[tuple[str, str, tuple[int, int, int] | None]]:
    """Return viewer composite options `(key, label, (r, g, b) | None)`.

    Single-PROJ safe for the GUI process (reads only rasterio headers + JSON).
    Returns `[]` for 1- or 2-band rasters so the viewer UI stays unchanged.
    """
    try:
        with rasterio.open(str(raster_path)) as src:
            count = int(src.count)
    except Exception:
        return []
    if count < 3:
        return []

    bmap = band_map_for_raster(raster_path)
    r = bmap.get("red")
    g = bmap.get("green")
    b = bmap.get("blue")
    nir = bmap.get("nir")
    swir16 = bmap.get("swir16")
    swir22 = bmap.get("swir22")

    def _valid_triplet(*vals: int | None) -> bool:
        return all(v is not None and 1 <= int(v) <= count for v in vals)

    if _valid_triplet(r, g, b):
        true_rgb = (int(r), int(g), int(b))
    else:
        true_rgb = (1, 2, 3)

    options: list[tuple[str, str, tuple[int, int, int] | None]] = [
        ("true_color", "True Color (RGB)", true_rgb)
    ]
    if _valid_triplet(nir, r, g):
        options.append(
            ("false_color", "False Color Vegetation (NIR-R-G)", (int(nir), int(r), int(g)))
        )
    if _valid_triplet(swir22, swir16, r):
        options.append(
            ("active_fire", "Active Fire & Urban (SWIR2-SWIR1-R)", (int(swir22), int(swir16), int(r)))
        )
    if _valid_triplet(swir22, swir16, nir):
        options.append(
            ("smoke_penetration", "Smoke Penetration (SWIR2-SWIR1-NIR)", (int(swir22), int(swir16), int(nir)))
        )
    if _valid_triplet(swir16, nir, b):
        options.append(
            ("agriculture", "Agriculture (SWIR1-NIR-B)", (int(swir16), int(nir), int(b)))
        )
    if _valid_triplet(swir22, swir16, b):
        options.append(
            ("geology", "Geology & Minerals (SWIR2-SWIR1-B)", (int(swir22), int(swir16), int(b)))
        )
    if _valid_triplet(nir, swir16, r):
        options.append(
            ("land_water", "Land / Water (NIR-SWIR1-R)", (int(nir), int(swir16), int(r)))
        )
    if _valid_triplet(swir16, nir, r):
        options.append(
            ("swir", "SWIR Composite (SWIR1-NIR-R)", (int(swir16), int(nir), int(r)))
        )
    options.append(("single_band", "Single Band (Band 1)", None))
    return options


# ---------------------------------------------------------------------------
# Local Satellite / Multiband Ingestion
# ---------------------------------------------------------------------------

def _safe_extract_zip(zip_path: Path, target_dir: Path) -> Path:
    root_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(
                    f"Input Imagery: unsafe zip path entry rejected: {member.filename}"
                )
            dest = (root_resolved / member_path).resolve()
            dest.relative_to(root_resolved)
        zf.extractall(root_resolved)
    return root_resolved


def _find_sentinel2_safe_root(src: Path) -> tuple[Path, Path | None] | None:
    """Locate a Sentinel-2 L2A root folder and optional MTD_MSIL2A.xml."""
    if src.is_file():
        if src.name.upper() == "MTD_MSIL2A.XML":
            return src.parent, src
        return None
    if not src.is_dir():
        return None
    mtds = sorted(src.rglob("MTD_MSIL2A.xml"))
    if mtds:
        return src, mtds[0]
    b02 = list(src.rglob("*_B02_*.jp2")) + list(src.rglob("*_B02_*.tif"))
    b04 = list(src.rglob("*_B04_*.jp2")) + list(src.rglob("*_B04_*.tif"))
    if b02 and b04:
        return src, None
    return None


def _parse_s2_mtd(mtd_path: Path | None) -> tuple[float, float, str]:
    """Return `(boa_add_offset, quantification_value, iso_date)` from MTD_MSIL2A.xml."""
    boa_offset = 0.0
    quant = 10000.0
    date_str = ""
    if mtd_path is None or not mtd_path.is_file():
        return boa_offset, quant, date_str
    try:
        tree = ET.parse(str(mtd_path))
        root = tree.getroot()
    except (OSError, ET.ParseError):
        return boa_offset, quant, date_str
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].upper()
        text = (elem.text or "").strip()
        if not text:
            continue
        if tag == "BOA_ADD_OFFSET" and boa_offset == 0.0:
            try:
                boa_offset = float(text)
            except ValueError:
                pass
        elif tag == "QUANTIFICATION_VALUE":
            try:
                q_val = float(text)
                if q_val > 0:
                    quant = q_val
            except ValueError:
                pass
        elif tag == "PRODUCT_START_TIME" and not date_str:
            date_str = text[:10]
    return boa_offset, quant, date_str


def _discover_s2_band_files(safe_root: Path) -> dict[str, Path]:
    """Map canonical band names to the highest-resolution local S2 band file."""
    token_order = (
        ("blue", ("_B02_10m", "_B02_20m", "_B02_60m", "_B02")),
        ("green", ("_B03_10m", "_B03_20m", "_B03_60m", "_B03")),
        ("red", ("_B04_10m", "_B04_20m", "_B04_60m", "_B04")),
        ("rededge", ("_B05_20m", "_B05_60m", "_B05")),
        ("rededge2", ("_B06_20m", "_B06_60m", "_B06")),
        ("rededge3", ("_B07_20m", "_B07_60m", "_B07")),
        ("nir", ("_B08_10m", "_B08", "_B8A_20m", "_B8A_60m", "_B8A")),
        ("swir16", ("_B11_20m", "_B11_60m", "_B11")),
        ("swir22", ("_B12_20m", "_B12_60m", "_B12")),
        ("scl", ("_SCL_20m", "_SCL_60m", "_SCL")),
    )
    all_files = sorted(
        p for p in safe_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jp2", ".tif", ".tiff")
    )
    found: dict[str, Path] = {}
    for canon, patterns in token_order:
        for pat in patterns:
            pat_low = pat.lower()
            matches = [p for p in all_files if pat_low in p.stem.lower()]
            if matches:
                found[canon] = matches[0]
                break
    return found


def _find_landsat_c2_root(src: Path) -> dict[str, Path] | None:
    """Discover Landsat C2 L2 `*_SR_B*.TIF` and `*_QA_PIXEL.TIF` band files."""
    search_dir = src.parent if src.is_file() else src
    if not search_dir.is_dir():
        return None
    if src.is_file() and not (
        "_SR_B" in src.stem.upper()
        or src.name.upper().endswith("_MTL.JSON")
        or src.name.upper().endswith("_MTL.TXT")
    ):
        return None
    all_tifs = sorted(
        p for p in search_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    )
    patterns = (
        ("blue", "_SR_B2"),
        ("green", "_SR_B3"),
        ("red", "_SR_B4"),
        ("nir", "_SR_B5"),
        ("swir16", "_SR_B6"),
        ("swir22", "_SR_B7"),
        ("qa_pixel", "_QA_PIXEL"),
    )
    found: dict[str, Path] = {}
    for canon, token in patterns:
        tok_low = token.lower()
        hits = [p for p in all_tifs if p.stem.lower().endswith(tok_low) or tok_low in p.stem.lower()]
        if hits:
            found[canon] = hits[0]
    if "red" in found and "nir" in found:
        return found
    return None


def _compute_target_grid(ref_path: Path, resolution_m: float):
    """Compute target `(width, height, transform, crs)` from a reference raster."""
    with rasterio.open(str(ref_path)) as ref:
        bounds = ref.bounds
        crs = ref.crs
        if resolution_m and float(resolution_m) > 0.0:
            res = float(resolution_m)
            width = max(1, int(math.ceil((bounds.right - bounds.left) / res)))
            height = max(1, int(math.ceil((bounds.top - bounds.bottom) / res)))
            transform = Affine.translation(bounds.left, bounds.top) * Affine.scale(res, -res)
        else:
            width = int(ref.width)
            height = int(ref.height)
            transform = ref.transform
    return width, height, transform, crs


def _stream_stack_to_geotiff(
    band_specs: list[dict],
    out_path: Path,
    *,
    width: int,
    height: int,
    transform: Affine,
    crs,
    nodata: float = IMAGERY_NODATA,
    metadata: dict | None = None,
    sensor: str = "",
    date: str = "",
    calibrated: bool = False,
) -> Path:
    """Stream N single-band inputs through WarpedVRT in 2048px blocks into one GeoTIFF."""
    count = len(band_specs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    opened_srcs = []
    vrts = []
    try:
        for spec in band_specs:
            src = rasterio.open(str(spec["path"]))
            opened_srcs.append(src)
            src_idx = int(spec.get("src_band", 1))
            resamp = Resampling.nearest if spec["is_qa"] else Resampling.bilinear
            src_nodata = spec.get("src_nodata", src.nodata)
            vrt = WarpedVRT(
                src,
                crs=crs,
                transform=transform,
                width=width,
                height=height,
                resampling=resamp,
                src_nodata=src_nodata,
                nodata=np.nan,
                dtype="float32",
            )
            vrts.append((vrt, src_idx, spec))

        with _open_tiled_output(
            tmp_path,
            width,
            height,
            transform,
            crs,
            nodata,
            count,
            "float32",
            metadata=metadata,
        ) as dst:
            for band_i, spec in enumerate(band_specs, start=1):
                dst.set_band_description(band_i, spec["name"])

            for r0 in range(0, height, IMAGERY_BLOCK):
                bh = min(IMAGERY_BLOCK, height - r0)
                for c0 in range(0, width, IMAGERY_BLOCK):
                    bw = min(IMAGERY_BLOCK, width - c0)
                    win = Window(c0, r0, bw, bh)
                    block_cube = np.full((count, bh, bw), nodata, dtype=np.float32)
                    any_valid = False
                    for b_idx, (vrt, src_idx, spec) in enumerate(vrts):
                        raw = vrt.read(src_idx, window=win).astype(np.float32, copy=False)
                        valid = np.isfinite(raw)
                        if spec.get("zero_is_nodata"):
                            valid &= raw != 0.0
                        if spec.get("raw_nodata") is not None and math.isfinite(
                            float(spec["raw_nodata"])
                        ):
                            valid &= raw != float(spec["raw_nodata"])
                        if not valid.any():
                            continue
                        any_valid = True
                        if calibrated and not spec["is_qa"]:
                            scale = float(spec.get("scale", 1.0))
                            offset = float(spec.get("offset", 0.0))
                            vals = raw.astype(np.float64) * scale + offset
                            out_band = block_cube[b_idx]
                            out_band[valid] = vals[valid].astype(np.float32)
                        else:
                            out_band = block_cube[b_idx]
                            out_band[valid] = raw[valid]
                    if any_valid:
                        dst.write(block_cube, window=win)

        tmp_path.replace(out_path)
    finally:
        for vrt, _, _ in vrts:
            try:
                vrt.close()
            except Exception:
                pass
        for src in opened_srcs:
            try:
                src.close()
            except Exception:
                pass
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    write_bands_sidecar(
        out_path,
        {
            "sensor": sensor,
            "date": date,
            "calibrated": bool(calibrated),
            "nodata": float(nodata),
            "bands": [
                {
                    "index": idx,
                    "name": spec["name"],
                    "asset": spec.get("asset", spec["name"]),
                    "is_qa": bool(spec["is_qa"]),
                }
                for idx, spec in enumerate(band_specs, start=1)
            ],
        },
    )
    return out_path


def _generic_band_names(
    src_path: Path, count: int, descriptions: tuple, sensor_preset: str
) -> list[str]:
    """Infer ordered canonical band names for a generic multiband GeoTIFF."""
    preset = str(sensor_preset or "auto").strip().lower()
    preset_maps: dict[str, tuple[str, ...]] = {
        "rgb": ("red", "green", "blue"),
        "bgr_re_nir": ("blue", "green", "red", "rededge", "nir"),
        "landsat": ("blue", "green", "red", "nir", "swir16", "swir22", "qa_pixel"),
    }
    if preset == "sentinel2":
        if count <= 4:
            seq = ("blue", "green", "red", "nir")
        elif count == 5:
            seq = ("blue", "green", "red", "nir", "scl")
        else:
            seq = (
                "blue",
                "green",
                "red",
                "rededge",
                "nir",
                "swir16",
                "swir22",
                "scl",
            )
        return [seq[i] if i < len(seq) else f"band_{i + 1}" for i in range(count)]
    if preset in preset_maps:
        seq = preset_maps[preset]
        return [seq[i] if i < len(seq) else f"band_{i + 1}" for i in range(count)]

    sidecar = read_bands_sidecar(src_path)
    if sidecar and isinstance(sidecar.get("bands"), list):
        by_idx = {}
        for entry in sidecar["bands"]:
            if isinstance(entry, dict) and "index" in entry and "name" in entry:
                by_idx[int(entry["index"])] = normalize_band_name(entry["name"])
        if len(by_idx) >= count:
            return [by_idx.get(i, f"band_{i}") for i in range(1, count + 1)]

    names: list[str] = []
    for i in range(1, count + 1):
        raw_desc = descriptions[i - 1] if i <= len(descriptions) else ""
        canon = normalize_band_name(raw_desc)
        names.append(canon if canon else f"band_{i}")
    return names


def _select_preset_bands(found: dict[str, Path], band_preset: str) -> list[str]:
    preset_key = str(band_preset or "all").strip().lower()
    preferred = _COLLECTION_PRESETS.get(preset_key, _COLLECTION_PRESETS["all"])
    selected = [name for name in preferred if name in found]
    if not selected:
        selected = list(found.keys())
    return selected


def ingest_local_imagery(
    src_path: str | Path,
    out_path: str | Path,
    *,
    sensor_preset: str = "auto",
    band_preset: str = "all",
    resolution_m: float = 0.0,
    calibrate_reflectance: bool = True,
    metadata: dict | None = None,
) -> dict:
    """Ingest local multiband raster, Sentinel-2 .SAFE (.zip/dir), or Landsat C2 L2."""
    src = Path(src_path)
    out = Path(out_path)
    if not src.exists():
        raise RuntimeError(f"Input Imagery: path not found: {src_path}")

    with tempfile.TemporaryDirectory(prefix="lynceus_img_") as tmp_dir:
        work_src = src
        if src.is_file() and src.suffix.lower() == ".zip":
            work_src = _safe_extract_zip(src, Path(tmp_dir))

        s2_info = _find_sentinel2_safe_root(work_src)
        if s2_info is not None:
            safe_root, mtd_path = s2_info
            found = _discover_s2_band_files(safe_root)
            if not found:
                raise RuntimeError(
                    f"Input Imagery: no Sentinel-2 band files discovered under {safe_root}"
                )
            boa_offset, quant, date_str = _parse_s2_mtd(mtd_path)
            chosen = _select_preset_bands(found, band_preset)
            ref_key = "red" if "red" in found else chosen[0]
            width, height, transform, crs = _compute_target_grid(found[ref_key], resolution_m)
            scale = 1.0 / quant if calibrate_reflectance else 1.0
            offset = (boa_offset / quant) if calibrate_reflectance else 0.0
            band_specs = [
                {
                    "name": name,
                    "path": found[name],
                    "src_band": 1,
                    "is_qa": name in _QA_CANONICAL_BANDS,
                    "scale": scale,
                    "offset": offset,
                    "zero_is_nodata": name not in _QA_CANONICAL_BANDS,
                }
                for name in chosen
            ]
            _stream_stack_to_geotiff(
                band_specs,
                out,
                width=width,
                height=height,
                transform=transform,
                crs=crs,
                nodata=IMAGERY_NODATA,
                metadata=metadata,
                sensor="sentinel-2-l2a",
                date=date_str,
                calibrated=calibrate_reflectance,
            )
            return {
                "file": str(out),
                "sensor": "sentinel-2-l2a",
                "bands": chosen,
                "warnings": [],
            }

        l8_found = _find_landsat_c2_root(work_src)
        if l8_found is not None:
            chosen = _select_preset_bands(l8_found, band_preset)
            ref_key = "red" if "red" in l8_found else chosen[0]
            width, height, transform, crs = _compute_target_grid(l8_found[ref_key], resolution_m)
            band_specs = [
                {
                    "name": name,
                    "path": l8_found[name],
                    "src_band": 1,
                    "is_qa": name in _QA_CANONICAL_BANDS,
                    "scale": 0.0000275 if calibrate_reflectance else 1.0,
                    "offset": -0.2 if calibrate_reflectance else 0.0,
                    "zero_is_nodata": name not in _QA_CANONICAL_BANDS,
                }
                for name in chosen
            ]
            _stream_stack_to_geotiff(
                band_specs,
                out,
                width=width,
                height=height,
                transform=transform,
                crs=crs,
                nodata=IMAGERY_NODATA,
                metadata=metadata,
                sensor="landsat-c2-l2",
                date="",
                calibrated=calibrate_reflectance,
            )
            return {
                "file": str(out),
                "sensor": "landsat-c2-l2",
                "bands": chosen,
                "warnings": [],
            }

        if not work_src.is_file():
            raise RuntimeError(
                f"Input Imagery: directory {src.name} is neither Sentinel-2 .SAFE nor Landsat C2 L2"
            )

        warnings: list[str] = []
        with rasterio.open(str(work_src)) as ds:
            if ds.crs is None:
                warnings.append(
                    "Imported imagery has no coordinate reference system (CRS); "
                    "alignment with other layers may fail."
                )
            if ds.transform == Affine.identity():
                warnings.append(
                    "Imported imagery has no geotransform; pixels cannot be projected to ground coordinates."
                )
            count = int(ds.count)
            descriptions = tuple(ds.descriptions or ())
            band_names = _generic_band_names(work_src, count, descriptions, sensor_preset)
            src_nodata = ds.nodata
            src_crs = ds.crs
            src_dtype = str(ds.dtypes[0])

            if resolution_m and float(resolution_m) > 0.0:
                width, height, transform, _ = _compute_target_grid(work_src, resolution_m)
                resamp_spec = [
                    {
                        "name": band_names[i],
                        "path": work_src,
                        "src_band": i + 1,
                        "is_qa": band_names[i] in _QA_CANONICAL_BANDS,
                        "scale": 1.0,
                        "offset": 0.0,
                        "zero_is_nodata": False,
                        "raw_nodata": src_nodata,
                    }
                    for i in range(count)
                ]
                _stream_stack_to_geotiff(
                    resamp_spec,
                    out,
                    width=width,
                    height=height,
                    transform=transform,
                    crs=src_crs,
                    nodata=IMAGERY_NODATA,
                    metadata=metadata,
                    sensor=sensor_preset,
                    calibrated=False,
                )
                return {
                    "file": str(out),
                    "sensor": sensor_preset,
                    "bands": band_names,
                    "warnings": warnings,
                }

            out.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out.with_name(out.name + ".tmp")
            nodata_out = (
                src_nodata
                if src_nodata is not None
                else (IMAGERY_NODATA if np.dtype(src_dtype).kind == "f" else 0)
            )
            try:
                with _open_tiled_output(
                    tmp_out,
                    int(ds.width),
                    int(ds.height),
                    ds.transform,
                    src_crs,
                    nodata_out,
                    count,
                    src_dtype,
                    metadata=metadata,
                ) as dst:
                    for band_i, bname in enumerate(band_names, start=1):
                        dst.set_band_description(band_i, bname)
                    for r0 in range(0, int(ds.height), IMAGERY_BLOCK):
                        bh = min(IMAGERY_BLOCK, int(ds.height) - r0)
                        for c0 in range(0, int(ds.width), IMAGERY_BLOCK):
                            bw = min(IMAGERY_BLOCK, int(ds.width) - c0)
                            win = Window(c0, r0, bw, bh)
                            dst.write(ds.read(window=win), window=win)
                tmp_out.replace(out)
            finally:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)

        write_bands_sidecar(
            out,
            {
                "sensor": sensor_preset,
                "date": "",
                "calibrated": False,
                "nodata": nodata_out if nodata_out is None or math.isfinite(float(nodata_out)) else None,
                "bands": [
                    {
                        "index": i + 1,
                        "name": band_names[i],
                        "asset": band_names[i],
                        "is_qa": band_names[i] in _QA_CANONICAL_BANDS,
                    }
                    for i in range(count)
                ],
            },
        )
        return {
            "file": str(out),
            "sensor": sensor_preset,
            "bands": band_names,
            "warnings": warnings,
        }


# ---------------------------------------------------------------------------
# Cloud & Shadow Masking
# ---------------------------------------------------------------------------

def mask_clouds_windowed(
    in_path: str | Path,
    out_path: str | Path,
    *,
    sensor: str = "auto",
    qa_band: int = 0,
    mask_clouds: bool = True,
    mask_shadows: bool = True,
    mask_cirrus: bool = True,
    mask_snow: bool = False,
    mask_saturated: bool = True,
    metadata: dict | None = None,
) -> dict:
    """Apply Sentinel-2 SCL or Landsat QA_PIXEL cloud mask in 2048px windows."""
    src_path = Path(in_path)
    dst_path = Path(out_path)
    if not src_path.is_file():
        raise RuntimeError(f"Cloud & Shadow Mask: input imagery not found: {in_path}")

    bmap = band_map_for_raster(src_path)
    detected_sensor = str(sensor or "auto").strip().lower()
    qa_idx = int(qa_band or 0)

    if qa_idx <= 0:
        if detected_sensor in ("auto", "sentinel2_scl") and "scl" in bmap:
            qa_idx = int(bmap["scl"])
            detected_sensor = "sentinel2_scl"
        elif detected_sensor in ("auto", "landsat_qa") and "qa_pixel" in bmap:
            qa_idx = int(bmap["qa_pixel"])
            detected_sensor = "landsat_qa"
        elif detected_sensor in ("auto", "hls_fmask") and "fmask" in bmap:
            qa_idx = int(bmap["fmask"])
            detected_sensor = "hls_fmask"
        elif "scl" in bmap:
            qa_idx = int(bmap["scl"])
            detected_sensor = "sentinel2_scl"
        elif "qa_pixel" in bmap:
            qa_idx = int(bmap["qa_pixel"])
            detected_sensor = "landsat_qa"
        elif "fmask" in bmap:
            qa_idx = int(bmap["fmask"])
            detected_sensor = "hls_fmask"

    if qa_idx <= 0:
        raise RuntimeError(
            "Cloud & Shadow Mask: no SCL, QA_PIXEL, or Fmask band found in metadata; "
            "specify qa_band (1-based) and sensor manually."
        )
    if detected_sensor == "auto":
        if "qa_pixel" in bmap:
            detected_sensor = "landsat_qa"
        elif "fmask" in bmap:
            detected_sensor = "hls_fmask"
        else:
            detected_sensor = "sentinel2_scl"

    scl_bad: set[int] = set()
    l8_mask_bits = 0
    fmask_bits = 0
    if detected_sensor == "sentinel2_scl":
        if mask_saturated:
            scl_bad.update((0, 1))
        if mask_shadows:
            scl_bad.add(3)
        if mask_clouds:
            scl_bad.update((8, 9))
        if mask_cirrus:
            scl_bad.add(10)
        if mask_snow:
            scl_bad.add(11)
    elif detected_sensor == "landsat_qa":
        l8_mask_bits |= 1  # Fill bit
        if mask_clouds:
            l8_mask_bits |= (1 << 1) | (1 << 3)
        if mask_cirrus:
            l8_mask_bits |= 1 << 2
        if mask_shadows:
            l8_mask_bits |= 1 << 4
        if mask_snow:
            l8_mask_bits |= 1 << 5
    elif detected_sensor == "hls_fmask":
        if mask_cirrus:
            fmask_bits |= 1 << 0
        if mask_clouds:
            fmask_bits |= (1 << 1) | (1 << 2)
        if mask_shadows:
            fmask_bits |= 1 << 3
        if mask_snow:
            fmask_bits |= 1 << 4
    else:
        raise RuntimeError(f"Cloud & Shadow Mask: unsupported sensor {sensor!r}")

    masked_pixels = 0
    valid_pixels = 0
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")

    with rasterio.open(str(src_path)) as src:
        if qa_idx < 1 or qa_idx > src.count:
            raise RuntimeError(
                f"Cloud & Shadow Mask: qa_band {qa_idx} exceeds band count ({src.count})"
            )
        dtype_str = str(src.dtypes[0])
        dtype_obj = np.dtype(dtype_str)
        nodata = src.nodata
        if nodata is None:
            nodata = IMAGERY_NODATA if dtype_obj.kind == "f" else 0
        nodata_fill = (
            float("nan")
            if isinstance(nodata, float) and math.isnan(nodata)
            else dtype_obj.type(nodata)
        )
        nodata_f = float(nodata) if nodata is not None else None
        count = int(src.count)
        descriptions = tuple(src.descriptions or ())
        src_scales = tuple(src.scales or ())
        src_offsets = tuple(src.offsets or ())
        src_tags = dict(src.tags() or {})

        try:
            with _open_tiled_output(
                tmp_path,
                int(src.width),
                int(src.height),
                src.transform,
                src.crs,
                nodata,
                count,
                dtype_str,
                metadata=metadata,
                blocksize=512 if dtype_str in ("uint16", "int16") else 256,
            ) as dst:
                for b_i, desc in enumerate(descriptions, start=1):
                    if desc:
                        dst.set_band_description(b_i, desc)
                if len(src_scales) == count:
                    dst.scales = src_scales
                if len(src_offsets) == count:
                    dst.offsets = src_offsets
                tag_copy = {
                    k: v
                    for k, v in src_tags.items()
                    if k in ("scale_factor", "offset")
                }
                if tag_copy:
                    dst.update_tags(**tag_copy)

                for r0 in range(0, int(src.height), IMAGERY_BLOCK):
                    bh = min(IMAGERY_BLOCK, int(src.height) - r0)
                    for c0 in range(0, int(src.width), IMAGERY_BLOCK):
                        bw = min(IMAGERY_BLOCK, int(src.width) - c0)
                        win = Window(c0, r0, bw, bh)
                        cube = src.read(window=win)
                        qa_arr = cube[qa_idx - 1].astype(np.float64, copy=False)
                        qa_valid = np.isfinite(qa_arr)
                        if nodata_f is not None and math.isfinite(nodata_f):
                            qa_valid &= qa_arr != nodata_f

                        if detected_sensor == "sentinel2_scl":
                            qa_int = np.where(qa_valid, np.rint(qa_arr), -1).astype(np.int64)
                            cloud_mask = qa_valid & np.isin(qa_int, list(scl_bad))
                        elif detected_sensor == "hls_fmask":
                            qa_bits = np.where(qa_valid, np.rint(qa_arr), 0).astype(np.int64)
                            cloud_mask = qa_valid & ((qa_bits & fmask_bits) != 0)
                        else:
                            qa_bits = np.where(qa_valid, np.rint(qa_arr), 0).astype(np.int64)
                            cloud_mask = qa_valid & ((qa_bits & l8_mask_bits) != 0)

                        masked_pixels += int(cloud_mask.sum())
                        valid_pixels += int((qa_valid & ~cloud_mask).sum())

                        if cloud_mask.any():
                            for band_0 in range(count):
                                if band_0 == qa_idx - 1:
                                    continue
                                cube[band_0, cloud_mask] = nodata_fill
                        dst.write(cube, window=win)

            tmp_path.replace(dst_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    sidecar = read_bands_sidecar(src_path)
    if sidecar:
        sidecar_copy = dict(sidecar)
        sidecar_copy["cloud_masked"] = True
        write_bands_sidecar(dst_path, sidecar_copy)

    total_seen = masked_pixels + valid_pixels
    masked_pct = (100.0 * masked_pixels / total_seen) if total_seen > 0 else 0.0
    return {
        "file": str(dst_path),
        "sensor": detected_sensor,
        "masked_pixels": masked_pixels,
        "valid_pixels": valid_pixels,
        "masked_pct": masked_pct,
    }


# ---------------------------------------------------------------------------
# STAC + Windowed COG Client
# ---------------------------------------------------------------------------

def _utm_crs_from_lonlat(lon: float, lat: float) -> str:
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    epsg = (32600 + zone) if lat >= 0.0 else (32700 + zone)
    return f"EPSG:{epsg}"


def _extract_clip_polygons(geoms: list) -> list:
    """Extract valid polygons (or closed-ring perimeters) for AOI silhouette clipping."""
    import shapely

    polys: list = []

    def _collect_polys(geom, out: list, *, fixed: bool = False) -> None:
        if geom is None or geom.is_empty:
            return
        gtype = geom.geom_type
        if gtype == "Polygon":
            if not fixed and not geom.is_valid:
                _collect_polys(shapely.make_valid(geom), out, fixed=True)
                return
            if geom.area > 0.0:
                out.append(geom)
        elif gtype in ("MultiPolygon", "GeometryCollection"):
            for part in geom.geoms:
                _collect_polys(part, out, fixed=fixed)

    for g in geoms:
        _collect_polys(g, polys)
    if polys:
        return polys

    closed_rings: list = []

    def _collect_rings(geom) -> None:
        if geom is None or geom.is_empty:
            return
        gtype = geom.geom_type
        if gtype in ("LineString", "LinearRing"):
            if geom.is_ring and len(geom.coords) >= 4:
                closed_rings.append(geom)
        elif gtype in ("MultiLineString", "GeometryCollection"):
            for part in geom.geoms:
                _collect_rings(part)

    for g in geoms:
        _collect_rings(g)
    if not closed_rings:
        return []

    ring_polys: list = []
    for ring in closed_rings:
        poly = shapely.Polygon(ring.coords)
        _collect_polys(poly, ring_polys)
    if not ring_polys:
        return []

    merged = None
    for p in ring_polys:
        merged = p if merged is None else shapely.symmetric_difference(merged, p)
    ring_out: list = []
    _collect_polys(merged, ring_out, fixed=True)
    return ring_out


def _reproject_geoms(geoms: list, src_crs_in, dst_crs_str: str) -> list:
    """Reproject polygonal geometries to ``dst_crs_str`` cleanly (worker-only)."""
    if not geoms or src_crs_in is None:
        return list(geoms)
    import numpy as np
    import pyproj
    import shapely
    from shapely.ops import transform as shapely_transform

    src_crs = pyproj.CRS.from_user_input(src_crs_in)
    dst_crs = pyproj.CRS.from_user_input(dst_crs_str)
    if src_crs == dst_crs:
        return list(geoms)

    tr = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    is_merc = dst_crs.to_epsg() == 3857
    reprojected: list = []
    for geom in geoms:
        tg = shapely_transform(tr.transform, geom)
        if tg is None or tg.is_empty:
            continue
        if not np.isfinite(shapely.get_coordinates(tg)).all():
            if is_merc and src_crs.to_epsg() == 4326:
                clipped = geom.intersection(shapely.box(-180.0, -85.0, 180.0, 85.0))
                if clipped is None or clipped.is_empty:
                    continue
                tg = shapely_transform(tr.transform, clipped)
            if tg is None or tg.is_empty or not np.isfinite(shapely.get_coordinates(tg)).all():
                continue
        if not tg.is_valid:
            tg = shapely.make_valid(tg)
        reprojected.extend(_extract_clip_polygons([tg]))
    return reprojected


def _resolve_aoi_raster_path(ctx: dict) -> str:
    """Return the wired AOI raster path if present, else empty string."""
    in0_raw = str(ctx.get("in0_path") or "").strip()
    in0_type = str(ctx.get("in0_type") or "").strip().lower()
    vector_raw = str(ctx.get("vector_path") or "").strip()
    raster_raw = str(
        ctx.get("raster_path")
        or ctx.get("imagery_path")
        or ctx.get("in1_path")
        or ""
    ).strip()
    if in0_raw and not vector_raw and not raster_raw:
        if in0_type in ("raster", "imagery") or Path(in0_raw).suffix.lower() in {
            ".tif",
            ".tiff",
            ".vrt",
            ".jp2",
        }:
            return in0_raw
    return raster_raw


def _raster_aoi_coverage_mask(
    raster_path: str,
    dst_transform,
    dst_shape: tuple[int, int],
    dst_crs: str,
    min_cov_pct: float,
) -> np.ndarray | None:
    """Return a uint8 mask (1 where valid-pixel fraction >= min_cov_pct/100)."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    if min_cov_pct <= 0.0 or not raster_path or not Path(raster_path).is_file():
        return None
    open_kw: dict = {}
    with rasterio.open(raster_path) as probe:
        if probe.overviews(1):
            open_kw["OVERVIEW_LEVEL"] = "NONE"
    with rasterio.open(raster_path, **open_kw) as src:
        if src.crs is None:
            return None
        b1 = src.read(1)
        valid = np.isfinite(b1)
        if src.nodata is not None and math.isfinite(float(src.nodata)):
            valid &= b1 != float(src.nodata)
        cov = np.zeros(dst_shape, dtype=np.float32)
        reproject(
            valid.astype(np.float32),
            cov,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.average,
        )
    thresh = min(1.0, max(0.0, float(min_cov_pct) / 100.0))
    return (cov >= thresh).astype(np.uint8)


def _resolve_stac_aoi(
    ctx: dict,
) -> tuple[list[float], str, list[float] | None, list | None]:
    """Return `(wgs84_bbox, target_crs, optional_native_target_bounds, clip_geoms)`."""
    import pyogrio
    import pyproj
    import shapely

    target_crs = str(ctx.get("target_crs", "") or "").strip()
    in0_raw = str(ctx.get("in0_path") or "").strip()
    in0_type = str(ctx.get("in0_type") or "").strip().lower()
    vector_raw = str(ctx.get("vector_path") or "").strip()
    raster_raw = str(
        ctx.get("raster_path")
        or ctx.get("imagery_path")
        or ctx.get("in1_path")
        or ""
    ).strip()
    if in0_raw and not vector_raw and not raster_raw:
        if in0_type in ("raster", "imagery") or Path(in0_raw).suffix.lower() in {
            ".tif",
            ".tiff",
            ".vrt",
            ".jp2",
        }:
            raster_raw = in0_raw
        else:
            vector_raw = in0_raw
    aoi_text = str(ctx.get("aoi_wkt", "") or "").strip()

    def _transform_bounds(bounds_4, src_crs_in):
        if src_crs_in is None:
            return (
                list(bounds_4),
                target_crs
                or _utm_crs_from_lonlat(
                    0.5 * (bounds_4[0] + bounds_4[2]),
                    0.5 * (bounds_4[1] + bounds_4[3]),
                ),
                None,
            )
        src_crs = pyproj.CRS.from_user_input(src_crs_in)
        wgs84 = pyproj.CRS.from_epsg(4326)
        if src_crs != wgs84:
            tr = pyproj.Transformer.from_crs(src_crs, wgs84, always_xy=True)
            xs, ys = tr.transform(
                [bounds_4[0], bounds_4[2], bounds_4[0], bounds_4[2]],
                [bounds_4[1], bounds_4[1], bounds_4[3], bounds_4[3]],
            )
            bbox = [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
        else:
            bbox = [float(v) for v in bounds_4]
        if target_crs:
            chosen_crs = target_crs
        elif src_crs.is_projected:
            chosen_crs = src_crs.to_string()
        elif (bbox[2] - bbox[0]) > 12.0 or bbox[1] <= -80.0 or bbox[3] >= 84.0:
            if bbox[3] <= -60.0:
                chosen_crs = "EPSG:3031"
            elif bbox[1] >= 60.0:
                chosen_crs = "EPSG:3413"
            else:
                chosen_crs = "EPSG:3857"
        else:
            chosen_crs = _utm_crs_from_lonlat(
                0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
            )
        dst_crs = pyproj.CRS.from_user_input(chosen_crs)
        native_bounds = (
            [float(v) for v in bounds_4] if src_crs == dst_crs else None
        )
        return bbox, chosen_crs, native_bounds

    if vector_raw and Path(vector_raw).is_file():
        gdf = pyogrio.read_dataframe(vector_raw)
        valid = gdf.geometry.notna() & ~gdf.geometry.is_empty
        gdf = gdf.loc[valid]
        if gdf.empty:
            raise RuntimeError("Fetch Satellite Imagery: wired AOI Vector has no valid features")
        if not np.isfinite(shapely.get_coordinates(gdf.geometry)).all():
            raise RuntimeError(
                "AOI Vector contains non-finite (NaN/Inf) coordinates. "
                "Re-save the vector with Target CRS = EPSG:4326 or a CRS covering its extent."
            )
        bbox, chosen_crs, native_bounds = _transform_bounds(gdf.total_bounds, gdf.crs)
        polys = _extract_clip_polygons(list(gdf.geometry.tolist()))
        clip_geoms: list = []
        if polys:
            clip_geoms = _reproject_geoms(polys, gdf.crs or "EPSG:4326", chosen_crs)
            if clip_geoms and not all(
                np.isfinite(shapely.get_coordinates(g)).all() for g in clip_geoms
            ):
                raise RuntimeError(
                    f"AOI Vector reprojection to {chosen_crs} produced non-finite (NaN/Inf) coordinates. "
                    "Set Target CRS to EPSG:4326 or EPSG:3857 for wide-extent vectors."
                )
            if clip_geoms and native_bounds is None:
                native_bounds = [
                    float(v) for v in shapely.unary_union(clip_geoms).bounds
                ]
        return bbox, chosen_crs, native_bounds, (clip_geoms or None)

    if raster_raw and Path(raster_raw).is_file():
        from rasterio.enums import Resampling
        from rasterio.features import shapes as raster_shapes
        from shapely.geometry import shape as shapely_shape

        open_kw: dict = {}
        with rasterio.open(raster_raw) as probe:
            if probe.overviews(1):
                open_kw["OVERVIEW_LEVEL"] = "NONE"

        with rasterio.open(raster_raw, **open_kw) as ds:
            b = ds.bounds
            max_dim = 1024
            scale = max(ds.width / max_dim, ds.height / max_dim, 1.0)
            ov_w = max(1, int(round(ds.width / scale)))
            ov_h = max(1, int(round(ds.height / scale)))
            ov_tr = ds.transform * ds.transform.scale(ds.width / ov_w, ds.height / ov_h)
            valid_mask = (
                ds.read_masks(1, out_shape=(ov_h, ov_w), resampling=Resampling.nearest) > 0
            )
            band1 = ds.read(1, out_shape=(ov_h, ov_w), resampling=Resampling.nearest)
            valid_mask &= np.isfinite(band1)
            if ds.nodata is not None and math.isfinite(float(ds.nodata)):
                valid_mask &= band1 != float(ds.nodata)
            if not valid_mask.any():
                raise RuntimeError(
                    "Fetch Satellite Imagery: wired AOI Raster has no valid (non-NoData) pixels"
                )
            clip_geoms: list = []
            bounds_4 = (b.left, b.bottom, b.right, b.top)
            if not valid_mask.all():
                raw_polys = [
                    shapely_shape(geom_dict)
                    for geom_dict, val in raster_shapes(
                        valid_mask.astype("uint8"), mask=valid_mask, transform=ov_tr
                    )
                    if int(val) == 1
                ]
                polys = _extract_clip_polygons(raw_polys)
                if polys:
                    union_src = shapely.unary_union(polys)
                    if not union_src.is_empty:
                        bounds_4 = tuple(float(v) for v in union_src.bounds)
                bbox, chosen_crs, native_bounds = _transform_bounds(bounds_4, ds.crs)
                if polys:
                    clip_geoms = _reproject_geoms(polys, ds.crs or "EPSG:4326", chosen_crs)
                    if clip_geoms and native_bounds is None:
                        native_bounds = [
                            float(v) for v in shapely.unary_union(clip_geoms).bounds
                        ]
                return bbox, chosen_crs, native_bounds, (clip_geoms or None)
            bbox, chosen_crs, native_bounds = _transform_bounds(bounds_4, ds.crs)
            return bbox, chosen_crs, native_bounds, None

    if not aoi_text:
        raise RuntimeError(
            "Fetch Satellite Imagery requires a wired AOI Vector / AOI Raster or a manual aoi_wkt / bbox"
        )

    parts = [p.strip() for p in aoi_text.split(",")]
    if len(parts) == 4:
        try:
            minx, miny, maxx, maxy = (float(p) for p in parts)
            if minx < maxx and miny < maxy:
                chosen = target_crs or _utm_crs_from_lonlat(
                    0.5 * (minx + maxx), 0.5 * (miny + maxy)
                )
                return [minx, miny, maxx, maxy], chosen, None, None
        except ValueError:
            pass

    try:
        geom = shapely.from_wkt(aoi_text)
    except Exception as exc:
        raise RuntimeError(f"Fetch Satellite Imagery: invalid aoi_wkt ({exc})") from exc
    if geom.is_empty:
        raise RuntimeError("Fetch Satellite Imagery: aoi_wkt is empty")
    bbox, chosen_crs, native_bounds = _transform_bounds(geom.bounds, "EPSG:4326")
    polys = _extract_clip_polygons([geom])
    clip_geoms = _reproject_geoms(polys, "EPSG:4326", chosen_crs) if polys else []
    if clip_geoms and native_bounds is None:
        native_bounds = [float(v) for v in shapely.unary_union(clip_geoms).bounds]
    return bbox, chosen_crs, native_bounds, (clip_geoms or None)


def _compute_target_grid_from_wgs84_bbox(
    bbox_wgs84: list[float],
    target_crs_str: str,
    resolution_m: float,
    native_target_bounds: list[float] | None = None,
):
    """Build target_crs grid `(width, height, transform, crs)` without roundtrip drift."""
    import pyproj

    dst_crs = pyproj.CRS.from_user_input(target_crs_str)
    if native_target_bounds is not None:
        west, south, east, north = (float(v) for v in native_target_bounds)
    else:
        wgs84 = pyproj.CRS.from_epsg(4326)
        tr = pyproj.Transformer.from_crs(wgs84, dst_crs, always_xy=True)
        x0, y0, x1, y1 = bbox_wgs84
        xs, ys = tr.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
        west, east = float(min(xs)), float(max(xs))
        south, north = float(min(ys)), float(max(ys))

    if dst_crs.is_geographic and resolution_m > 1.0:
        # Fallback safeguard if user explicitly sets EPSG:4326 with meter resolution.
        step = float(resolution_m) / 111320.0
    else:
        step = float(resolution_m)
    width = max(1, int(math.ceil((east - west) / step - 1e-6)))
    height = max(1, int(math.ceil((north - south) / step - 1e-6)))
    transform = Affine.translation(west, north) * Affine.scale(step, -step)
    return width, height, transform, target_crs_str


def _stac_http_json(
    url: str,
    *,
    payload: dict | None = None,
    max_retries: int = 4,
    base_delay: float = 1.0,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"User-Agent": "LynceusScan", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    retryable_codes = {429, 500, 502, 503, 504}
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                charset = resp.headers.get_content_charset() or "utf-8"
                return json.loads(resp.read().decode(charset))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read(512).decode("utf-8", errors="ignore")
            except Exception:
                pass
            if exc.code in retryable_codes and attempt < max_retries:
                retry_after = (
                    exc.headers.get("Retry-After") if exc.headers else None
                )
                try:
                    wait_s = (
                        float(retry_after)
                        if retry_after
                        else (base_delay * (2**attempt))
                    )
                except ValueError:
                    wait_s = base_delay * (2**attempt)
                wait_s = min(max(0.1, wait_s), 30.0)
                logger.warning(
                    "[STAC] HTTP %s for %s; retrying in %.1fs (%d/%d)",
                    exc.code,
                    url,
                    wait_s,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait_s)
                continue
            raise RuntimeError(
                f"STAC request HTTP {exc.code} for {url}: {body or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < max_retries:
                wait_s = min(base_delay * (2**attempt), 30.0)
                logger.warning(
                    "[STAC] Transient error for %s (%s); retrying in %.1fs (%d/%d)",
                    url,
                    exc,
                    wait_s,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"STAC request failed for {url}: {exc}") from exc
    raise RuntimeError(f"STAC request exhausted retries for {url}")


def _run_with_backoff(
    fn: Callable[[], object],
    *,
    retries: int = 3,
    base_delay: float = 0.5,
):
    """Execute a transient-prone COG I/O operation with exponential backoff."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            transient = any(
                tok in msg
                for tok in (
                    "429",
                    "502",
                    "503",
                    "504",
                    "timeout",
                    "timed out",
                    "connection",
                    "reset",
                    "temporarily",
                    "vsicurl",
                    "read failed",
                    "i/o error",
                    "curl",
                    "http",
                    "ssl",
                    "eof",
                )
            )
            if transient and attempt < retries:
                time.sleep(min(base_delay * (2**attempt), 15.0))
                continue
            raise


def _resolve_item_asset(assets: dict, candidates: tuple[str, ...]) -> tuple[str, dict] | None:
    lower_map = {k.lower(): (k, v) for k, v in assets.items() if isinstance(v, dict)}
    for cand in candidates:
        if cand in assets and isinstance(assets[cand], dict):
            return cand, assets[cand]
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _sign_planetary_computer_token(collection: str) -> str:
    token_url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{urllib.parse.quote(collection)}"
    doc = _stac_http_json(token_url)
    return str(doc.get("token", "") or "")


def _apply_sas_token(href: str, sas_token: str) -> str:
    if not sas_token or not href.lower().startswith(("http://", "https://")):
        return href
    parsed = urllib.parse.urlparse(href)
    if "sig=" in parsed.query or "se=" in parsed.query:
        return href
    sep = "&" if parsed.query else "?"
    return f"{href}{sep}{sas_token.lstrip('?')}"


def _open_asset_uri(href: str) -> str:
    if href.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(href)
        path = urllib.parse.unquote(parsed.path)
        if len(path) >= 3 and path[0] == "/" and path[2] == ":":
            path = path[1:]
        return path
    return href


def _asset_scale_offset(
    asset: dict, item_props: dict, collection: str, is_qa: bool, calibrate: bool
) -> tuple[float, float, bool]:
    """Return `(scale, offset, zero_is_nodata)` for a STAC asset.

    Note: Element 84 Earth Search (`sentinel-2-l2a`) pre-subtracts the PB04+
    `-1000` BOA offset when generating its `uint16` COGs and flags this with
    `earthsearch:boa_offset_applied = True` in item properties, even though its
    STAC `raster:bands` metadata still lists `"offset": -0.1`. Applying `-0.1`
    again shifts all reflectances down by `-0.1` (producing negative Blue/Red
    reflectance and saturating NDVI to `1.0`). When `earthsearch:boa_offset_applied`
    is true, `offset` must be `0.0`.
    """
    if is_qa or not calibrate or collection in ("cop-dem-glo-30", "sentinel-1-rtc"):
        return 1.0, 0.0, False
    is_hls = collection in ("hls2-s30", "hls2-l30")
    props = item_props or {}
    boa_already_applied = (
        collection == "sentinel-2-l2a"
        and bool(props.get("earthsearch:boa_offset_applied"))
    )
    rbands = asset.get("raster:bands")
    if isinstance(rbands, list) and rbands and isinstance(rbands[0], dict):
        rb = rbands[0]
        if "scale" in rb or "offset" in rb:
            scale = float(rb.get("scale", 1.0))
            offset = 0.0 if boa_already_applied else float(rb.get("offset", 0.0))
            return scale, offset, (False if is_hls else True)
    if is_hls:
        return 0.0001, 0.0, False
    if collection == "landsat-c2-l2":
        return 0.0000275, -0.2, True
    if collection == "sentinel-2-l2a":
        pb = str(props.get("s2:processing_baseline", "") or "")
        if pb >= "04.00" and not boa_already_applied:
            return 0.0001, -0.1, True
        return 0.0001, 0.0, True
    return 1.0, 0.0, False


def _collection_band_table(collection: str) -> tuple[tuple[str, tuple[str, ...], bool], ...]:
    if collection == "sentinel-2-l2a":
        return _S2_BAND_TABLE
    if collection == "hls2-s30":
        return _HLS_S30_BAND_TABLE
    if collection == "hls2-l30":
        return _HLS_L30_BAND_TABLE
    if collection == "landsat-c2-l2":
        return _L8_BAND_TABLE
    if collection == "cop-dem-glo-30":
        return _COPDEM_BAND_TABLE
    if collection == "sentinel-1-rtc":
        return _S1_RTC_BAND_TABLE
    raise RuntimeError(f"Fetch Satellite Imagery: unsupported collection {collection!r}")


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink ``src`` to ``dst`` atomically, falling back to copy across volumes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        if tmp.exists():
            tmp.unlink()
        try:
            os.link(str(src), str(tmp))
        except OSError:
            shutil.copyfile(str(src), str(tmp))
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _quantize_cube_uint16(
    cube: np.ndarray,
    band_entries: list[dict],
    *,
    calibrate: bool,
    scale_val: float,
    offset_val: float,
) -> np.ndarray:
    """Quantize a `(C, H, W)` float32 cube into `uint16` with NoData=65535."""
    out = np.full(cube.shape, IMAGERY_UINT16_NODATA, dtype=np.uint16)
    max_dn = IMAGERY_UINT16_NODATA - 1
    for b_i, entry in enumerate(band_entries):
        band_f = cube[b_i]
        valid = np.isfinite(band_f) & (band_f != IMAGERY_NODATA)
        if not valid.any():
            continue
        if calibrate and not entry["is_qa"]:
            scaled = np.rint(
                (band_f[valid].astype(np.float64) - offset_val) / scale_val
            )
            out[b_i, valid] = np.clip(scaled, 0, max_dn).astype(np.uint16)
        else:
            out[b_i, valid] = np.clip(
                np.rint(band_f[valid].astype(np.float64)), 0, max_dn
            ).astype(np.uint16)
    return out


def _write_stac_outputs_atomic(
    *,
    out_path: Path,
    band_entries: list[dict],
    items_meta: list[dict],
    collection: str,
    width: int,
    height: int,
    transform: Affine,
    target_crs: str,
    calibrate: bool,
    compositing: str,
    block_reader: Callable[[int, int, int, int], np.ndarray | None],
    metadata: dict | None,
    sharpened_20m: bool = False,
    clipped_to_aoi: bool = False,
    quantize_uint16: bool = True,
) -> dict:
    count = len(band_entries)
    out_dtype = "uint16" if quantize_uint16 else "float32"
    out_nodata: float | int = IMAGERY_UINT16_NODATA if quantize_uint16 else IMAGERY_NODATA
    scale_val = IMAGERY_REFLECTANCE_SCALE if (quantize_uint16 and calibrate) else 1.0
    offset_val = IMAGERY_REFLECTANCE_OFFSET if (quantize_uint16 and calibrate) else 0.0
    band_scales = [
        1.0 if (entry["is_qa"] or not quantize_uint16 or not calibrate) else scale_val
        for entry in band_entries
    ]
    band_offsets = [
        0.0 if (entry["is_qa"] or not quantize_uint16 or not calibrate) else offset_val
        for entry in band_entries
    ]

    blocks_written = 0
    blocks_skipped = 0
    write_s = 0.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        with _open_tiled_output(
            tmp_path,
            width,
            height,
            transform,
            target_crs,
            out_nodata,
            count,
            out_dtype,
            metadata=metadata,
            blocksize=512,
            zlevel=1,
        ) as dst:
            dst.scales = tuple(band_scales)
            dst.offsets = tuple(band_offsets)
            dst.update_tags(
                scale_factor=str(scale_val),
                offset=str(offset_val),
            )
            for band_i, entry in enumerate(band_entries, start=1):
                dst.set_band_description(band_i, entry["name"])
                dst.update_tags(
                    band_i,
                    scale_factor=str(band_scales[band_i - 1]),
                    offset=str(band_offsets[band_i - 1]),
                )
            block_coords = [
                (c0, r0, min(IMAGERY_BLOCK, width - c0), min(IMAGERY_BLOCK, height - r0))
                for r0 in range(0, height, IMAGERY_BLOCK)
                for c0 in range(0, width, IMAGERY_BLOCK)
            ]

            def _write_block(c0: int, r0: int, bw: int, bh: int, cube: np.ndarray | None) -> None:
                nonlocal blocks_written, blocks_skipped, write_s
                if cube is None:
                    blocks_skipped += 1
                    return
                t_w0 = time.perf_counter()
                if quantize_uint16:
                    out_arr = _quantize_cube_uint16(
                        cube,
                        band_entries,
                        calibrate=calibrate,
                        scale_val=scale_val,
                        offset_val=offset_val,
                    )
                else:
                    out_arr = cube
                dst.write(out_arr, window=Window(c0, r0, bw, bh))
                write_s += time.perf_counter() - t_w0
                blocks_written += 1

            if len(block_coords) <= 1:
                for c0, r0, bw, bh in block_coords:
                    _write_block(c0, r0, bw, bh, block_reader(c0, r0, bw, bh))
            else:
                # Overlap remote COG reads of upcoming blocks with quantization/disk writes.
                from collections import deque

                prefetch_n = min(8, len(block_coords))
                with ThreadPoolExecutor(max_workers=prefetch_n) as prefetch_exec:
                    pending = deque()
                    idx_next = 0
                    while idx_next < len(block_coords) and len(pending) < prefetch_n:
                        bc = block_coords[idx_next]
                        pending.append((bc, prefetch_exec.submit(block_reader, *bc)))
                        idx_next += 1
                    while pending:
                        (c0, r0, bw, bh), fut = pending.popleft()
                        if idx_next < len(block_coords):
                            bc = block_coords[idx_next]
                            pending.append((bc, prefetch_exec.submit(block_reader, *bc)))
                            idx_next += 1
                        _write_block(c0, r0, bw, bh, fut.result())
        t_rep0 = time.perf_counter()
        tmp_path.replace(out_path)
        write_s += time.perf_counter() - t_rep0
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    first_date = str(items_meta[0].get("datetime") or "")[:10] if items_meta else ""
    write_bands_sidecar(
        out_path,
        {
            "sensor": collection,
            "date": first_date,
            "calibrated": bool(calibrate),
            "compositing": compositing,
            "sharpened_20m": bool(sharpened_20m),
            "clipped_to_aoi": bool(clipped_to_aoi),
            "dtype": out_dtype,
            "nodata": out_nodata,
            "scale_factor": scale_val,
            "offset": offset_val,
            "bands": [
                {
                    "index": idx,
                    "name": entry["name"],
                    "asset": entry["asset"],
                    "is_qa": bool(entry["is_qa"]),
                    "scale": band_scales[idx - 1],
                    "offset": band_offsets[idx - 1],
                }
                for idx, entry in enumerate(band_entries, start=1)
            ],
        },
    )
    items_path = out_path.with_name("stac_items.json")
    tmp_items = items_path.with_name(items_path.name + ".tmp")
    try:
        tmp_items.write_text(
            json.dumps({"collection": collection, "items": items_meta}, indent=2),
            encoding="utf-8",
        )
        tmp_items.replace(items_path)
    finally:
        if tmp_items.exists():
            tmp_items.unlink(missing_ok=True)

    out_mb = out_path.stat().st_size / (1024.0 * 1024.0) if out_path.is_file() else 0.0
    return {
        "blocks_written": blocks_written,
        "blocks_skipped": blocks_skipped,
        "write_s": round(write_s, 3),
        "output_mb": round(out_mb, 2),
    }


def _stac_cache_key(parts: dict) -> str:
    canonical = json.dumps(parts, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _qa_bad_mask_for_collection(qa_vals: np.ndarray, valid: np.ndarray, collection: str) -> np.ndarray:
    if collection == "sentinel-2-l2a":
        scl_int = np.where(valid, np.rint(qa_vals), -1).astype(np.int64)
        return valid & np.isin(scl_int, [0, 1, 3, 8, 9, 10])
    if collection == "landsat-c2-l2":
        bits = np.where(valid, np.rint(qa_vals), 0).astype(np.int64)
        return valid & ((bits & ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4))) != 0)
    if collection in ("hls2-s30", "hls2-l30"):
        bits = np.where(valid, np.rint(qa_vals), 0).astype(np.int64)
        return valid & ((bits & ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3))) != 0)
    return np.zeros_like(valid, dtype=bool)


def _nodata_gaussian(arr: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized Gaussian convolution ignoring NODATA/non-finite cells."""
    from scipy.ndimage import gaussian_filter

    vals = np.where(valid, arr, 0.0).astype(np.float64, copy=False)
    wts = valid.astype(np.float64)
    num = gaussian_filter(vals, sigma=sigma, mode="nearest")
    den = gaussian_filter(wts, sigma=sigma, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)


def _sharpen_20m_cube(
    cube: np.ndarray,
    band_entries: list[dict],
    *,
    res_m: float,
    calibrated: bool,
) -> None:
    """Sharpen 20 m Sentinel-2 bands in-place via Multi-Band High-Pass Injection (MB-HPI)."""
    guide_indices = [
        idx
        for idx, entry in enumerate(band_entries)
        if not entry["is_qa"] and entry["name"] in _S2_GUIDE_10M_BANDS
    ]
    target_indices = [
        idx
        for idx, entry in enumerate(band_entries)
        if not entry["is_qa"] and entry["name"] in _S2_TARGET_20M_BANDS
    ]
    if not guide_indices or not target_indices:
        return

    sigma = max(0.5, 0.45 * (20.0 / max(float(res_m), 1.0)))
    guide_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for g_idx in guide_indices:
        g_arr = cube[g_idx]
        g_valid = np.isfinite(g_arr) & (g_arr != IMAGERY_NODATA)
        if not g_valid.any():
            return
        g_low = _nodata_gaussian(g_arr, g_valid, sigma)
        g_hp = np.where(g_valid & np.isfinite(g_low), g_arr.astype(np.float64) - g_low, 0.0)
        guide_data.append((g_valid, g_low, g_hp))

    all_guides_valid = np.logical_and.reduce([g_valid for g_valid, _, _ in guide_data])
    min_samples = max(16, len(guide_data) + 4)

    for t_idx in target_indices:
        t_arr = cube[t_idx]
        t_valid = np.isfinite(t_arr) & (t_arr != IMAGERY_NODATA)
        fit_mask = t_valid & all_guides_valid
        ys, xs = np.nonzero(fit_mask)
        if ys.size < min_samples:
            continue

        if ys.size > 65536:
            step = max(2, ys.size // 65536)
            ys_sub = ys[::step]
            xs_sub = xs[::step]
        else:
            ys_sub = ys
            xs_sub = xs

        X_feat = np.column_stack(
            [g_low[ys_sub, xs_sub] for _, g_low, _ in guide_data]
        )
        y_vec = t_arr[ys_sub, xs_sub].astype(np.float64)
        finite_samples = np.all(np.isfinite(X_feat), axis=1) & np.isfinite(y_vec)
        if int(finite_samples.sum()) < min_samples:
            continue
        X_feat = X_feat[finite_samples]
        y_vec = y_vec[finite_samples]

        y_mean = float(np.mean(y_vec))
        y_centered = y_vec - y_mean
        ss_tot = float(np.dot(y_centered, y_centered))
        if ss_tot / max(len(y_vec), 1) < 1e-10:
            continue

        x_mean = np.mean(X_feat, axis=0)
        x_std = np.std(X_feat, axis=0)
        active_cols = x_std > 1e-8
        if not np.any(active_cols):
            continue

        X_act = (X_feat[:, active_cols] - x_mean[active_cols]) / x_std[active_cols]
        n_samples, n_active = X_act.shape
        lam = max(1e-3 * n_samples, 1e-6)
        gram = X_act.T @ X_act + lam * np.eye(n_active, dtype=np.float64)
        rhs = X_act.T @ y_centered
        try:
            beta = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            continue

        pred = X_act @ beta
        resid = y_centered - pred
        ss_res = float(np.dot(resid, resid))
        r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))
        if r2 < 0.05:
            continue

        gain = min(1.0, r2 / 0.5)
        weights = np.zeros(len(guide_data), dtype=np.float64)
        weights[active_cols] = (beta / x_std[active_cols]) * gain

        delta = np.zeros_like(t_arr, dtype=np.float64)
        for w, (_, _, g_hp) in zip(weights, guide_data, strict=True):
            if w != 0.0:
                delta += float(w) * g_hp

        t_min, t_max = float(np.min(y_vec)), float(np.max(y_vec))
        span = max(t_max - t_min, 1e-6)
        lo_clamp = t_min - 0.15 * span
        if calibrated and t_min >= 0.0:
            lo_clamp = max(0.0, lo_clamp)
        hi_clamp = t_max + 0.15 * span

        sharpened = np.clip(t_arr.astype(np.float64) + delta, lo_clamp, hi_clamp)
        out_band = t_arr.copy()
        out_band[fit_mask] = sharpened[fit_mask].astype(np.float32)
        cube[t_idx] = out_band


def _feature_footprint_wgs84(feat: dict):
    """Return a valid WGS84 shapely footprint geometry for a STAC item, or None."""
    import shapely

    geom_obj = feat.get("geometry")
    if isinstance(geom_obj, dict):
        try:
            geom = shapely.from_geojson(json.dumps(geom_obj))
            if not geom.is_valid:
                geom = shapely.make_valid(geom)
            if not geom.is_empty and float(geom.area) > 0.0:
                return geom
        except Exception:
            pass
    bbox = feat.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            if len(bbox) == 6:
                minx, miny, maxx, maxy = (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[3]),
                    float(bbox[4]),
                )
            else:
                minx, miny, maxx, maxy = (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                )
            if minx < maxx and miny < maxy:
                return shapely.box(minx, miny, maxx, maxy)
        except (TypeError, ValueError):
            pass
    return None


def _resolve_stac_date_range(
    raw_start: str,
    raw_end: str,
    *,
    today: date | None = None,
    lookback_days: int = 90,
) -> tuple[str, str, bool]:
    """Resolve explicit or blank STAC date bounds into ``(start, end, auto_start)``."""
    ref_today = today or datetime.now(UTC).date()
    s = str(raw_start or "").strip()
    e = str(raw_end or "").strip()
    auto_start = not s
    if not e:
        end_str = ref_today.isoformat()
        end_d = ref_today
    else:
        end_str = e
        try:
            end_d = date.fromisoformat(e[:10])
        except ValueError:
            end_d = ref_today
    start_str = (
        s if s else (end_d - timedelta(days=max(1, int(lookback_days)))).isoformat()
    )
    return start_str, end_str, auto_start


def _feature_datetime_epoch(dt_str: str) -> float:
    """Parse an ISO-8601 STAC datetime into a POSIX timestamp (0.0 on failure)."""
    s = str(dt_str or "").strip()
    if not s:
        return 0.0
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _stac_search_features(
    stac_url: str,
    *,
    collection: str,
    bbox_wgs84: list[float],
    date_start: str,
    date_end: str,
    max_cloud: float,
    aoi_geom_wgs84,
    max_pages: int | None = None,
    page_limit: int = 200,
    sort_newest: bool = False,
) -> list[dict]:
    """Query a STAC `/search` endpoint with server-side cloud filter and pagination."""
    import shapely

    deg2 = abs(float(bbox_wgs84[2]) - float(bbox_wgs84[0])) * abs(
        float(bbox_wgs84[3]) - float(bbox_wgs84[1])
    )
    eff_max_pages = (
        max(1, int(max_pages))
        if max_pages is not None
        else (100 if deg2 > 5.0 else 25)
    )

    search_url = f"{stac_url}/search"
    search_body: dict = {
        "collections": [collection],
        "bbox": bbox_wgs84,
        "limit": page_limit,
    }
    if collection != "cop-dem-glo-30":
        search_body["datetime"] = f"{date_start}T00:00:00Z/{date_end}T23:59:59Z"
        if collection != "sentinel-1-rtc":
            search_body["query"] = {"eo:cloud_cover": {"lte": max_cloud}}
        if sort_newest:
            search_body["sortby"] = [
                {"field": "properties.datetime", "direction": "desc"}
            ]

    try:
        resp = _stac_http_json(search_url, payload=search_body)
    except RuntimeError as exc:
        if "HTTP 400" in str(exc) and ("sortby" in search_body or "query" in search_body):
            if "sortby" in search_body:
                retry_body = {k: v for k, v in search_body.items() if k != "sortby"}
                try:
                    resp = _stac_http_json(search_url, payload=retry_body)
                    search_body = retry_body
                except RuntimeError as exc2:
                    if "query" in retry_body and "HTTP 400" in str(exc2):
                        search_body = {
                            k: v for k, v in retry_body.items() if k != "query"
                        }
                        resp = _stac_http_json(search_url, payload=search_body)
                    else:
                        raise
            else:
                search_body = {k: v for k, v in search_body.items() if k != "query"}
                resp = _stac_http_json(search_url, payload=search_body)
        else:
            raise

    all_features: list[dict] = []
    seen_ids: set[str] = set()
    cov_geoms: list = []
    aoi_area = float(getattr(aoi_geom_wgs84, "area", 0.0) or 0.0)

    for page in range(1, eff_max_pages + 1):
        feats = resp.get("features") or []
        if not isinstance(feats, list):
            feats = []
        for feat in feats:
            if not isinstance(feat, dict):
                continue
            fid = feat.get("id")
            if fid is not None:
                fid_s = str(fid)
                if fid_s in seen_ids:
                    continue
                seen_ids.add(fid_s)
            if collection not in ("cop-dem-glo-30", "sentinel-1-rtc"):
                cc = (feat.get("properties") or {}).get("eo:cloud_cover")
                if cc is not None and float(cc) > max_cloud:
                    continue
            all_features.append(feat)
            if aoi_geom_wgs84 is not None and aoi_area > 0.0:
                fp = _feature_footprint_wgs84(feat)
                if fp is not None and fp.intersects(aoi_geom_wgs84):
                    cov_geoms.append(fp.intersection(aoi_geom_wgs84))

        links = resp.get("links") or []
        nxt = next(
            (
                lk
                for lk in links
                if isinstance(lk, dict) and lk.get("rel") == "next" and lk.get("href")
            ),
            None,
        )
        if nxt is None or page >= eff_max_pages or len(all_features) >= page_limit * eff_max_pages:
            break
        if cov_geoms and aoi_area > 0.0:
            cov_ratio = float(shapely.unary_union(cov_geoms).area) / aoi_area
            if cov_ratio >= 0.995:
                break

        method = str(nxt.get("method", "GET") or "GET").upper()
        next_href = str(nxt["href"])
        if method == "POST":
            raw_body = nxt.get("body")
            next_body = (
                dict(raw_body) if isinstance(raw_body, dict) else dict(search_body)
            )
            if nxt.get("merge", False):
                next_body = {**search_body, **next_body}
            resp = _stac_http_json(next_href, payload=next_body)
        else:
            resp = _stac_http_json(next_href, payload=None)

    return all_features


def _select_mosaic_features(
    features: list[dict],
    *,
    aoi_geom_wgs84,
    compositing: str,
    max_scenes: int,
    collection: str,
    desired_names: tuple[str, ...],
    band_table: tuple[tuple[str, tuple[str, ...], bool], ...],
) -> list[dict]:
    """Select an optimal multi-tile mosaic covering ``aoi_geom_wgs84``.

    Uses K-pass greedy quality-weighted set cover over intersecting scene
    footprints so multi-tile regions (e.g. provinces, countries, or continents)
    receive complete spatial coverage without letting tiny slivers or low-cloud
    corner strips exclude the rest of the AOI.
    """
    desired_specs = [
        (cname, cands, is_qa)
        for cname, cands, is_qa in band_table
        if cname in desired_names
    ]
    core_specs = [spec for spec in desired_specs if not spec[2]] or desired_specs
    asset_matched = [
        feat
        for feat in features
        if any(
            _resolve_item_asset(feat.get("assets") or {}, cands) is not None
            for _cn, cands, _qa in core_specs
        )
    ]
    pool = asset_matched if asset_matched else features

    footprints = [_feature_footprint_wgs84(feat) for feat in pool]
    has_any_fp = any(fp is not None for fp in footprints)
    candidates: list[tuple[int, dict, object, float, str]] = []
    for idx, (feat, fp) in enumerate(zip(pool, footprints, strict=True)):
        if has_any_fp and fp is not None:
            clipped = fp.intersection(aoi_geom_wgs84)
            if clipped.is_empty or float(clipped.area) <= 0.0:
                continue
        else:
            clipped = aoi_geom_wgs84
        props = feat.get("properties") or {}
        cc = props.get("eo:cloud_cover")
        cc_val = float(cc) if cc is not None else 0.0
        dt = str(props.get("datetime") or "")
        candidates.append((idx, feat, clipped, cc_val, dt))

    if not candidates:
        fallback = []
        for idx, feat in enumerate(pool):
            props = feat.get("properties") or {}
            cc = props.get("eo:cloud_cover")
            cc_val = float(cc) if cc is not None else 0.0
            dt = str(props.get("datetime") or "")
            ts = _feature_datetime_epoch(dt)
            key = (
                (-ts, cc_val, idx)
                if compositing == "most_recent"
                else (cc_val, dt, idx)
            )
            fallback.append((key, feat))
        fallback.sort(key=lambda item: item[0])
        cap = (
            1
            if (
                compositing in ("most_recent", "least_cloudy")
                or collection == "cop-dem-glo-30"
            )
            else max(1, int(max_scenes))
        )
        return [entry[1] for entry in fallback[:cap]]

    total_area = max(float(aoi_geom_wgs84.area), 1e-12)
    single_layer = (
        compositing in ("most_recent", "least_cloudy")
        or collection == "cop-dem-glo-30"
    )
    num_layers = 1 if single_layer else max(1, int(max_scenes))
    newest_ts = max(
        (_feature_datetime_epoch(cand[4]) for cand in candidates),
        default=0.0,
    )

    used_idxs: set[int] = set()
    chosen: list[tuple[int, dict, object, float, str]] = []
    layer0_count = 0
    for layer in range(num_layers):
        rem = aoi_geom_wgs84
        layer_added = 0
        layer_cap = (
            4096
            if layer == 0
            else max(64, layer0_count * num_layers, int(max_scenes) * 48)
        )
        while (not rem.is_empty) and (float(rem.area) / total_area) > 0.0005:
            if len(chosen) >= layer_cap:
                break
            best_cand = None
            best_key = None
            for cand in candidates:
                idx, _feat, clipped, cc_val, dt = cand
                if idx in used_idxs or not clipped.intersects(rem):
                    continue
                gain = float(clipped.intersection(rem).area)
                if gain <= 0.0:
                    continue
                if layer_added > 0 and (gain / total_area) < 0.0002:
                    continue
                if compositing == "most_recent":
                    dt_ts = _feature_datetime_epoch(dt)
                    age_days = (
                        max(0.0, (newest_ts - dt_ts) / 86400.0)
                        if (newest_ts > 0.0 and dt_ts > 0.0)
                        else 3650.0
                    )
                    recency_q = 0.5 ** (age_days / 10.0)
                    score = gain * recency_q
                    cand_key = (-round(score, 12), -dt_ts, cc_val, idx)
                else:
                    cloud_q = (
                        max(0.05, 1.0 - min(max(cc_val, 0.0), 100.0) / 100.0) ** 2
                    )
                    score = gain * cloud_q
                    cand_key = (-round(score, 12), cc_val, dt, idx)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_cand = cand
            if best_cand is None:
                break
            used_idxs.add(best_cand[0])
            chosen.append(best_cand)
            layer_added += 1
            rem = rem.difference(best_cand[2])
        if layer == 0:
            layer0_count = len(chosen)
        if layer_added == 0:
            break

    if compositing == "most_recent":
        chosen.sort(
            key=lambda item: (-_feature_datetime_epoch(item[4]), item[3], item[0])
        )
    elif compositing == "least_cloudy":
        chosen.sort(key=lambda item: (item[3], item[4], item[0]))
    return [item[1] for item in chosen]


class _ThreadLocalCogPool:
    """Shared checkout pool of `(src, WarpedVRT)` handles across worker threads.

    Checking handles out per `(uri, is_qa)` avoids re-opening the same remote
    COG over HTTPS when different threads process adjacent blocks, and caches
    resolved overview levels globally to avoid double-opens.
    """

    def __init__(
        self,
        *,
        gdal_env: dict[str, object],
        res_m: float,
        target_crs: str,
        out_transform: Affine,
        width: int,
        height: int,
        max_handles_per_thread: int = 16,
        sas_refresher: Callable[[], str] | None = None,
    ) -> None:
        self._gdal_env = dict(gdal_env)
        self._res_m = float(res_m)
        self._target_crs = target_crs
        self._out_transform = out_transform
        self._width = int(width)
        self._height = int(height)
        self._max_per_thread = max(4, int(max_handles_per_thread))
        self._lock = threading.Lock()
        self._local = threading.local()
        self._ovr_cache: dict[str, int | None] = {}
        self._all_handles: set[tuple[object, object]] = set()
        self._sas_refresher = sas_refresher
        self._sas_token: str = ""
        self._sas_refreshed_at: float = 0.0

    def _thread_cache(self) -> OrderedDict[tuple[str, bool], tuple[object, object, object]]:
        cache = getattr(self._local, "cache", None)
        if cache is None:
            cache = OrderedDict()
            self._local.cache = cache
        return cache

    def _close_entry(self, entry: tuple[object, object, object]) -> None:
        src, vrt, _nd = entry
        with self._lock:
            self._all_handles.discard((vrt, src))
        try:
            vrt.close()
        except Exception:
            pass
        try:
            src.close()
        except Exception:
            pass

    def _active_uri(self, uri: str) -> str:
        with self._lock:
            token = self._sas_token
        if not token or "?" not in uri:
            return uri
        base = uri.split("?", 1)[0]
        return f"{base}?{token.lstrip('?')}"

    def _maybe_refresh_sas(self) -> None:
        if self._sas_refresher is None:
            return
        now = time.monotonic()
        with self._lock:
            if now - self._sas_refreshed_at < 60.0:
                return
            self._sas_refreshed_at = now
        try:
            fresh = self._sas_refresher()
            if fresh:
                with self._lock:
                    self._sas_token = fresh
                logger.info("[Fetch Satellite] Refreshed Planetary Computer SAS token mid-download")
        except Exception as exc:
            logger.warning("[Fetch Satellite] SAS token refresh failed: %s", exc)

    def _open_for_res(self, uri: str):
        with self._lock:
            has_cached = uri in self._ovr_cache
            cached_lvl = self._ovr_cache.get(uri)
        if has_cached:
            if cached_lvl is not None:
                return rasterio.open(uri, overview_level=cached_lvl)
            return rasterio.open(uri)

        src = rasterio.open(uri)
        best_lvl: int | None = None
        try:
            if (
                self._res_m > 0.0
                and src.crs is not None
                and not src.crs.is_geographic
            ):
                src_res = max(
                    abs(float(src.transform.a)),
                    abs(float(src.transform.e)),
                )
                ovrs = src.overviews(1) if src.count >= 1 else []
                if src_res > 0.0 and ovrs:
                    ratio = self._res_m / src_res
                    for lvl, factor in enumerate(ovrs):
                        if float(factor) <= ratio:
                            best_lvl = lvl
        except Exception:
            best_lvl = None
        with self._lock:
            self._ovr_cache[uri] = best_lvl
        if best_lvl is not None:
            try:
                src.close()
            except Exception:
                pass
            return rasterio.open(uri, overview_level=best_lvl)
        return src

    def _checkout(
        self, uri: str, is_qa: bool, *, force_fresh: bool = False
    ) -> tuple[object, object, object]:
        eff_uri = self._active_uri(uri)
        key = (eff_uri, bool(is_qa))
        cache = self._thread_cache()
        if force_fresh:
            stale = cache.pop(key, None)
            if stale is not None:
                self._close_entry(stale)
        else:
            existing = cache.pop(key, None)
            if existing is not None:
                return existing

        src = self._open_for_res(eff_uri)
        try:
            vrt = WarpedVRT(
                src,
                crs=self._target_crs,
                transform=self._out_transform,
                width=self._width,
                height=self._height,
                resampling=Resampling.nearest if is_qa else Resampling.bilinear,
                src_nodata=src.nodata,
                nodata=np.nan,
                dtype="float32",
            )
        except Exception:
            try:
                src.close()
            except Exception:
                pass
            raise

        entry = (src, vrt, src.nodata)
        with self._lock:
            self._all_handles.add((vrt, src))
        return entry

    def _checkin(
        self, uri: str, is_qa: bool, entry: tuple[object, object, object]
    ) -> None:
        eff_uri = self._active_uri(uri)
        key = (eff_uri, bool(is_qa))
        cache = self._thread_cache()
        old = cache.pop(key, None)
        if old is not None and old is not entry:
            self._close_entry(old)
        cache[key] = entry
        while len(cache) > self._max_per_thread:
            _ev_key, ev_entry = cache.popitem(last=False)
            self._close_entry(ev_entry)

    def get(self, uri: str, is_qa: bool):
        entry = self._checkout(uri, is_qa)
        self._checkin(uri, is_qa, entry)
        return entry

    def read_window(
        self, uri: str, is_qa: bool, sub_win: Window
    ) -> tuple[np.ndarray, object]:
        attempt_box = [0]

        def _do():
            attempt = attempt_box[0]
            attempt_box[0] += 1
            if attempt > 0:
                self._maybe_refresh_sas()
            entry = self._checkout(uri, is_qa, force_fresh=(attempt > 0))
            ok = False
            try:
                _src, vrt, raw_nd = entry
                arr = vrt.read(1, window=sub_win).astype(np.float32, copy=False)
                ok = True
                return arr, raw_nd
            except Exception as exc:
                if attempt < 5:
                    logger.warning(
                        "[Fetch Satellite] COG read attempt %d failed (%s); retrying fresh handle",
                        attempt + 1,
                        exc,
                    )
                raise
            finally:
                if ok:
                    self._checkin(uri, is_qa, entry)
                else:
                    self._close_entry(entry)

        try:
            return _run_with_backoff(_do, retries=5, base_delay=1.0)
        except Exception as exc:
            low = str(exc).lower()
            if any(k in low for k in ("read failed", "vsicurl", "timeout", "timed out", "curl", "connection")):
                raise RuntimeError(
                    "Remote satellite server read failed after retries (transient network/server timeout). "
                    "Re-running usually succeeds; for very large areas, try a coarser Target pixel size (e.g. 30 m) or HLS 30 m."
                ) from exc
            raise

    def close_all(self) -> None:
        with self._lock:
            handles = list(self._all_handles)
            self._all_handles.clear()
        for vrt, src in handles:
            try:
                vrt.close()
            except Exception:
                pass
            try:
                src.close()
            except Exception:
                pass


def fetch_stac_imagery(ctx: dict, *, out_path: Path, metadata: dict | None = None) -> dict:
    """Query STAC catalog and stream AOI-clipped COGs in parallel into scaled GeoTIFF."""
    import shapely

    t0 = time.perf_counter()
    bbox_wgs84, target_crs, native_bounds, clip_geoms = _resolve_stac_aoi(ctx)

    provider = str(ctx.get("provider", "earth_search") or "earth_search").strip().lower()
    if provider == "custom_stac":
        stac_url = str(ctx.get("custom_stac_url", "") or "").strip().rstrip("/")
        if not stac_url:
            raise RuntimeError(
                "Fetch Satellite Imagery: custom_stac_url is required when provider='custom_stac'"
            )
    elif provider in STAC_PROVIDERS:
        stac_url = STAC_PROVIDERS[provider]
    else:
        raise RuntimeError(f"Fetch Satellite Imagery: unsupported provider {provider!r}")

    collection = str(ctx.get("collection", "sentinel-2-l2a") or "sentinel-2-l2a").strip()
    band_table = _collection_band_table(collection)

    native_res = 10.0 if collection in ("sentinel-2-l2a", "sentinel-1-rtc") else 30.0
    req_res = float(ctx.get("resolution_m", 0.0) or 0.0)
    res_m = req_res if req_res > 0.0 else native_res

    width, height, out_transform, target_crs = _compute_target_grid_from_wgs84_bbox(
        bbox_wgs84, target_crs, res_m, native_bounds
    )

    raw_start = str(ctx.get("date_start") or "").strip()
    raw_end = str(ctx.get("date_end") or "").strip()
    date_start, date_end, auto_start = _resolve_stac_date_range(raw_start, raw_end)
    max_cloud = float(ctx.get("max_cloud_cover", 20.0) if ctx.get("max_cloud_cover") is not None else 20.0)
    compositing = str(ctx.get("compositing", "most_recent") or "most_recent").strip().lower()
    if compositing not in ("most_recent", "least_cloudy", "median_composite"):
        raise RuntimeError(f"Fetch Satellite Imagery: unsupported compositing {compositing!r}")
    max_scenes = max(1, int(ctx.get("max_scenes", 5) or 5))
    band_preset = str(ctx.get("band_preset", "rgb_nir") or "rgb_nir").strip().lower()
    calibrate = bool(ctx.get("calibrate_reflectance", True))
    clip_to_aoi = bool(ctx.get("clip_to_aoi", True))
    min_cov_pct = float(ctx.get("min_aoi_coverage_pct", 0.0) or 0.0)
    min_cov_pct = max(0.0, min(100.0, min_cov_pct))
    aoi_raster_path = _resolve_aoi_raster_path(ctx) if clip_to_aoi else ""
    sharpen_20m = bool(ctx.get("sharpen_20m", True))
    use_cache = bool(ctx.get("use_cache", True))
    quantize_uint16 = collection not in ("cop-dem-glo-30", "sentinel-1-rtc")

    active_clip_geoms = clip_geoms if (clip_to_aoi and clip_geoms) else None
    clip_geom_hash = (
        ""
        if active_clip_geoms is None
        else hashlib.sha256(
            shapely.to_wkb(shapely.normalize(shapely.unary_union(active_clip_geoms)))
        ).hexdigest()[:16]
    )

    cache_root = Path(
        str(ctx.get("_stac_cache_dir") or (Path.home() / ".lynceusscan" / "cache" / "stac"))
    )
    cache_key = _stac_cache_key({
        "calibration_version": 4,
        "stac_url": stac_url,
        "collection": collection,
        "bbox": [round(v, 6) for v in bbox_wgs84],
        "target_crs": target_crs,
        "resolution_m": res_m,
        "date_start": date_start,
        "date_end": date_end,
        "max_cloud": max_cloud,
        "compositing": compositing,
        "max_scenes": max_scenes,
        "band_preset": band_preset,
        "calibrate": calibrate,
        "quantize_uint16": quantize_uint16,
        "clip_to_aoi": bool(active_clip_geoms is not None),
        "clip_geom_hash": clip_geom_hash,
        "min_aoi_coverage_pct": round(min_cov_pct, 2),
        "sharpen_20m": bool(
            sharpen_20m and collection == "sentinel-2-l2a" and res_m < 20.0
        ),
    })
    cache_dir = cache_root / cache_key
    cached_tif = cache_dir / "satellite_imagery.tif"
    cached_bands = cache_dir / "satellite_imagery.bands.json"
    cached_items = cache_dir / "stac_items.json"

    if use_cache and cached_tif.is_file() and cached_bands.is_file():
        _link_or_copy(cached_tif, out_path)
        _link_or_copy(cached_bands, bands_sidecar_path(out_path))
        scenes_used: int | None = None
        if cached_items.is_file():
            _link_or_copy(cached_items, out_path.with_name("stac_items.json"))
            try:
                items_doc = json.loads(cached_items.read_text(encoding="utf-8"))
                if isinstance(items_doc, dict) and isinstance(items_doc.get("items"), list):
                    scenes_used = len(items_doc["items"])
            except Exception:
                scenes_used = None
        cached_meta = read_bands_sidecar(out_path) or {}
        total_s = round(time.perf_counter() - t0, 4)
        logger.info("[Fetch Satellite] Cache hit (%s) in %.3fs", cache_key, total_s)
        return {
            "file": str(out_path),
            "cache_hit": True,
            "stac_items": str(out_path.with_name("stac_items.json")),
            "scenes_used": scenes_used,
            "acquired_date": str(cached_meta.get("date") or ""),
            "clipped_to_aoi": bool(
                cached_meta.get("clipped_to_aoi", active_clip_geoms is not None)
            ),
            "sharpened_20m": bool(cached_meta.get("sharpened_20m", False)),
            "timings": {"cache_hit": True, "total_s": total_s},
        }

    from lynceus.processing.download_progress import report_download_progress

    report_download_progress(
        ctx,
        f"{collection} ({res_m:g} m)",
        0,
        1,
        unit="STAC search",
        force=True,
    )

    if collection == "cop-dem-glo-30":
        desired_names: tuple[str, ...] = ("elevation",)
    elif collection == "sentinel-1-rtc":
        desired_names = ("vv", "vh")
    else:
        desired_names = _COLLECTION_PRESETS.get(band_preset, _COLLECTION_PRESETS["rgb_nir"])

    aoi_geom_wgs84 = None
    if active_clip_geoms is not None:
        aoi_wgs84_polys = _reproject_geoms(active_clip_geoms, target_crs, "EPSG:4326")
        if aoi_wgs84_polys:
            aoi_union = shapely.unary_union(aoi_wgs84_polys)
            if shapely.get_num_coordinates(aoi_union) > 250:
                aoi_union = aoi_union.simplify(0.0005, preserve_topology=True)
            if not aoi_union.is_valid:
                aoi_union = shapely.make_valid(aoi_union)
            if not aoi_union.is_empty and float(aoi_union.area) > 0.0:
                aoi_geom_wgs84 = aoi_union
    if aoi_geom_wgs84 is None:
        aoi_geom_wgs84 = shapely.box(*bbox_wgs84)

    sort_newest = compositing == "most_recent"
    features = _stac_search_features(
        stac_url,
        collection=collection,
        bbox_wgs84=bbox_wgs84,
        date_start=date_start,
        date_end=date_end,
        max_cloud=max_cloud,
        aoi_geom_wgs84=aoi_geom_wgs84,
        sort_newest=sort_newest,
    )
    if not features and auto_start and collection != "cop-dem-glo-30":
        wide_start, wide_end, _ = _resolve_stac_date_range(
            "", raw_end, lookback_days=365
        )
        if wide_start != date_start:
            date_start, date_end = wide_start, wide_end
            features = _stac_search_features(
                stac_url,
                collection=collection,
                bbox_wgs84=bbox_wgs84,
                date_start=date_start,
                date_end=date_end,
                max_cloud=max_cloud,
                aoi_geom_wgs84=aoi_geom_wgs84,
                sort_newest=sort_newest,
            )
    if not features:
        if date_start == date_end:
            raise RuntimeError(
                f"No {collection} satellite pass found on {date_start} (cloud <= {max_cloud:g}%). "
                "Satellites revisit every ~5-16 days — widen the date range by ±5 days or raise "
                "Max cloud cover (60-80% for smoky or cloudy scenes)."
            )
        raise RuntimeError(
            f"No {collection} scenes found between {date_start} and {date_end} "
            f"(cloud <= {max_cloud:g}%). Try widening the date range or raising Max cloud cover."
        )

    chosen_features = _select_mosaic_features(
        features,
        aoi_geom_wgs84=aoi_geom_wgs84,
        compositing=compositing,
        max_scenes=max_scenes,
        collection=collection,
        desired_names=desired_names,
        band_table=band_table,
    )

    sas_token = (
        _sign_planetary_computer_token(collection)
        if provider == "planetary_computer"
        else ""
    )
    search_s = time.perf_counter() - t0

    first_assets = chosen_features[0].get("assets") or {}
    selected_band_specs: list[tuple[str, tuple[str, ...], bool, str]] = []
    for cname, cands, is_qa in band_table:
        if cname not in desired_names:
            continue
        hit = _resolve_item_asset(first_assets, cands)
        if hit is not None:
            selected_band_specs.append((cname, cands, is_qa, hit[0]))

    if not selected_band_specs:
        raise RuntimeError(
            f"Fetch Satellite Imagery: STAC item {chosen_features[0].get('id')} lacks matching assets for preset {band_preset!r}"
        )

    band_entries = [
        {"name": cname, "asset": asset_key, "is_qa": is_qa}
        for cname, _cands, is_qa, asset_key in selected_band_specs
    ]
    items_meta = [
        {
            "id": feat.get("id", ""),
            "datetime": (feat.get("properties") or {}).get("datetime", ""),
            "cloud_cover": (feat.get("properties") or {}).get("eo:cloud_cover"),
        }
        for feat in chosen_features
    ]

    from rasterio.warp import transform_bounds
    from rasterio.windows import bounds as window_bounds
    from rasterio.windows import from_bounds as window_from_bounds

    from lynceus.network import gdal_proxy_env

    gdal_env: dict[str, object] = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.ovr",
        "GDAL_INGESTED_BYTES_AT_OPEN": "1048576",
        "CPL_VSIL_CURL_CHUNK_SIZE": "4194304",
        "VSI_CACHE": "TRUE",
        "VSI_CACHE_SIZE": "67108864",
        "GDAL_CACHEMAX": 256 * 1024 * 1024,
        "GDAL_NUM_THREADS": "1",
        "GDAL_HTTP_MULTIRANGE": "NO",
        "GDAL_HTTP_MULTIPLEX": "NO",
        "GDAL_HTTP_VERSION": "1.1",
        "GDAL_HTTP_MERGE_CONSECUTIVE_REQUESTS": "YES",
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_CONNECTTIMEOUT": "20",
        "GDAL_HTTP_MAX_RETRY": "6",
        "GDAL_HTTP_RETRY_DELAY": "2",
        **gdal_proxy_env(),
    }

    open_plan: list[tuple[dict, list[tuple[str, float, float, bool, bool, str]]]] = []
    for feat in chosen_features:
        props = feat.get("properties") or {}
        assets = feat.get("assets") or {}
        scene_plan: list[tuple[str, float, float, bool, bool, str]] = []
        for cname, cands, is_qa, _ in selected_band_specs:
            hit = _resolve_item_asset(assets, cands)
            if hit is None:
                raise RuntimeError(
                    f"Fetch Satellite Imagery: scene {feat.get('id')} missing asset for band {cname!r}"
                )
            _akey, asset_obj = hit
            raw_href = str(asset_obj.get("href", "") or "")
            signed = _apply_sas_token(raw_href, sas_token)
            uri = _open_asset_uri(signed)
            scale, offset, zero_is_nodata = _asset_scale_offset(
                asset_obj, props, collection, is_qa, calibrate
            )
            scene_plan.append((uri, scale, offset, zero_is_nodata, is_qa, cname))
        open_plan.append((feat, scene_plan))

    workers = max(
        1,
        min(
            32,
            int(
                ctx.get("max_workers")
                or min(STAC_MAX_WORKERS, max(24, (os.cpu_count() or 4) * 3))
            ),
        ),
    )
    sas_refresher = (
        (lambda: _sign_planetary_computer_token(collection))
        if provider == "planetary_computer"
        else None
    )
    cog_pool = _ThreadLocalCogPool(
        gdal_env=gdal_env,
        res_m=res_m,
        target_crs=target_crs,
        out_transform=out_transform,
        width=width,
        height=height,
        sas_refresher=sas_refresher,
    )

    logger.info(
        "[Fetch Satellite] Selected %d scene(s) (%d bands, workers=%d, search=%.2fs) for %dx%d grid",
        len(chosen_features),
        len(selected_band_specs),
        workers,
        search_s,
        width,
        height,
    )

    try:
        scene_entries: list[
            tuple[tuple[float, float, float, float] | None, Window | None, list[tuple]]
        ] = []
        for feat, scene_plan in open_plan:
            fp = _feature_footprint_wgs84(feat)
            scene_bounds: tuple[float, float, float, float] | None = None
            if fp is not None:
                try:
                    sb = transform_bounds(
                        "EPSG:4326", target_crs, *fp.bounds, densify_pts=8
                    )
                    pad = 2.0 * float(res_m)
                    scene_bounds = (
                        sb[0] - pad,
                        sb[1] - pad,
                        sb[2] + pad,
                        sb[3] + pad,
                    )
                except Exception:
                    scene_bounds = None
            elif scene_plan:
                try:
                    with rasterio.Env(**gdal_env):
                        src0, _vrt0, _nd0 = cog_pool.get(
                            scene_plan[0][0], scene_plan[0][4]
                        )
                        if src0.crs is not None:
                            sb = transform_bounds(
                                src0.crs, target_crs, *src0.bounds, densify_pts=8
                            )
                            pad = 2.0 * float(res_m)
                            scene_bounds = (
                                sb[0] - pad,
                                sb[1] - pad,
                                sb[2] + pad,
                                sb[3] + pad,
                            )
                except Exception:
                    scene_bounds = None

            scene_win: Window | None = None
            if scene_bounds is not None:
                try:
                    sw_f = window_from_bounds(*scene_bounds, transform=out_transform)
                    c_lo = max(0, int(math.floor(sw_f.col_off)))
                    r_lo = max(0, int(math.floor(sw_f.row_off)))
                    c_hi = min(width, int(math.ceil(sw_f.col_off + sw_f.width)))
                    r_hi = min(height, int(math.ceil(sw_f.row_off + sw_f.height)))
                    if c_hi > c_lo and r_hi > r_lo:
                        scene_win = Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
                except Exception:
                    scene_win = None
            scene_entries.append((scene_bounds, scene_win, scene_plan))

        qa_pos = next(
            (idx for idx, entry in enumerate(band_entries) if entry["is_qa"]), None
        )

        from lynceus.processing.download_progress import report_download_progress

        clip_union = (
            shapely.unary_union(active_clip_geoms)
            if active_clip_geoms is not None
            else None
        )
        active_block_pixels = 0
        active_blocks = 0
        for r0_blk in range(0, height, IMAGERY_BLOCK):
            bh_blk = min(IMAGERY_BLOCK, height - r0_blk)
            for c0_blk in range(0, width, IMAGERY_BLOCK):
                bw_blk = min(IMAGERY_BLOCK, width - c0_blk)
                bx0, by0, bx1, by1 = window_bounds(
                    Window(c0_blk, r0_blk, bw_blk, bh_blk), out_transform
                )
                if clip_union is not None and not clip_union.intersects(
                    shapely.box(bx0, by0, bx1, by1)
                ):
                    continue
                if scene_entries and not any(
                    sb is None
                    or not (sb[2] <= bx0 or sb[0] >= bx1 or sb[3] <= by0 or sb[1] >= by1)
                    for sb, _sw, _sp in scene_entries
                ):
                    continue
                active_blocks += 1
                active_block_pixels += int(bw_blk) * int(bh_blk)

        total_blocks = max(1, active_blocks)
        total_band_reads = max(1, total_blocks * len(band_entries))
        # Realistic COG/DEFLATE compression factor (~0.45 for uint16 optical, ~0.65 for float32)
        compress_ratio = 0.45 if quantize_uint16 else 0.65
        bytes_per_px = (2 if quantize_uint16 else 4) * compress_ratio
        est_bytes_total = max(
            1,
            int(
                (active_block_pixels or (int(width) * int(height)))
                * len(band_entries)
                * bytes_per_px
            ),
        )
        dl_label = f"{collection} ({res_m:g} m)"
        dl_lock = threading.Lock()
        dl_state = {"bands": 0, "bytes": 0}
        report_download_progress(
            ctx,
            dl_label,
            0,
            total_band_reads,
            unit="bands",
            bytes_done=0,
            bytes_total=est_bytes_total,
            force=True,
        )

        def _read_cog_tracked(uri: str, is_qa: bool, sub_win: Window):
            res = cog_pool.read_window(uri, is_qa, sub_win)
            b_bytes = int(int(sub_win.width) * int(sub_win.height) * bytes_per_px)
            with dl_lock:
                dl_state["bands"] += 1
                dl_state["bytes"] += b_bytes
                done_b = min(dl_state["bands"], total_band_reads)
                done_bytes = min(dl_state["bytes"], est_bytes_total)
            report_download_progress(
                ctx,
                dl_label,
                done_b,
                total_band_reads,
                unit="bands",
                bytes_done=done_bytes,
                bytes_total=est_bytes_total,
            )
            return res

        with rasterio.Env(**gdal_env), ThreadPoolExecutor(max_workers=workers) as pool_exec:
            def _active_scenes_for_window(
                c0: int, r0: int, bw: int, bh: int
            ) -> list[tuple[Window, list[tuple]]]:
                win = Window(c0, r0, bw, bh)
                bx0, by0, bx1, by1 = window_bounds(win, out_transform)
                out: list[tuple[Window, list[tuple]]] = []
                for sb, sw, s_plan in scene_entries:
                    if sb is not None and (
                        sb[2] <= bx0 or sb[0] >= bx1 or sb[3] <= by0 or sb[1] >= by1
                    ):
                        continue
                    if sw is not None:
                        sc0 = max(c0, int(sw.col_off))
                        sr0 = max(r0, int(sw.row_off))
                        sc1 = min(c0 + bw, int(sw.col_off + sw.width))
                        sr1 = min(r0 + bh, int(sw.row_off + sw.height))
                        if sc1 <= sc0 or sr1 <= sr0:
                            continue
                        out.append((Window(sc0, sr0, sc1 - sc0, sr1 - sr0), s_plan))
                    else:
                        out.append((win, s_plan))
                return out

            def _read_least_cloudy(c0: int, r0: int, bw: int, bh: int) -> np.ndarray | None:
                active = _active_scenes_for_window(c0, r0, bw, bh)
                if not active:
                    return None
                n_bands = len(band_entries)
                if len(active) == 1:
                    sub_win, f_bands = active[0]
                    dr = int(sub_win.row_off) - r0
                    dc = int(sub_win.col_off) - c0
                    sh = int(sub_win.height)
                    sw_w = int(sub_win.width)
                    cube = np.full((n_bands, bh, bw), IMAGERY_NODATA, dtype=np.float32)
                    futs = [
                        pool_exec.submit(_read_cog_tracked, fb[0], fb[4], sub_win)
                        for fb in f_bands
                    ]
                    raws = [f.result() for f in futs]
                    any_valid = False
                    for b_idx, (
                        (_uri, scale, offset, z_nodata, _is_qa, _cname),
                        (raw, raw_nd),
                    ) in enumerate(zip(f_bands, raws, strict=True)):
                        valid = np.isfinite(raw)
                        if z_nodata:
                            valid &= raw != 0.0
                        if raw_nd is not None and math.isfinite(float(raw_nd)):
                            valid &= raw != float(raw_nd)
                        if not valid.any():
                            continue
                        any_valid = True
                        vals = raw[valid].astype(np.float64) * scale + offset
                        cube[b_idx, dr : dr + sh, dc : dc + sw_w][valid] = vals.astype(
                            np.float32
                        )
                    return cube if any_valid else None

                cube = np.full((n_bands, bh, bw), IMAGERY_NODATA, dtype=np.float32)
                filled = np.zeros((bh, bw), dtype=bool)
                has_optical = any(not entry["is_qa"] for entry in band_entries)
                for sub_win, f_bands in active:
                    if filled.all():
                        break
                    dr = int(sub_win.row_off) - r0
                    dc = int(sub_win.col_off) - c0
                    sh = int(sub_win.height)
                    sw_w = int(sub_win.width)
                    sub_need = ~filled[dr : dr + sh, dc : dc + sw_w]
                    if not sub_need.any():
                        continue

                    opt_indices = [
                        b_idx
                        for b_idx, fb in enumerate(f_bands)
                        if not (fb[4] and has_optical)
                    ]
                    qa_indices = (
                        [b_idx for b_idx, fb in enumerate(f_bands) if fb[4]]
                        if has_optical
                        else []
                    )
                    opt_futs = [
                        pool_exec.submit(
                            _read_cog_tracked,
                            f_bands[bi][0],
                            f_bands[bi][4],
                            sub_win,
                        )
                        for bi in opt_indices
                    ]
                    qa_futs = [
                        pool_exec.submit(
                            _read_cog_tracked,
                            f_bands[bi][0],
                            True,
                            sub_win,
                        )
                        for bi in qa_indices
                    ]
                    opt_raws = [f.result() for f in opt_futs]

                    scene_opt_valid = np.zeros((sh, sw_w), dtype=bool)
                    for b_idx, (raw, raw_nd) in zip(opt_indices, opt_raws, strict=True):
                        _uri, scale, offset, z_nodata, _is_qa, _cname = f_bands[
                            b_idx
                        ]
                        valid = np.isfinite(raw)
                        if z_nodata:
                            valid &= raw != 0.0
                        if raw_nd is not None and math.isfinite(float(raw_nd)):
                            valid &= raw != float(raw_nd)
                        take = valid & sub_need
                        if not take.any():
                            continue
                        vals = raw[take].astype(np.float64) * scale + offset
                        cube[b_idx, dr : dr + sh, dc : dc + sw_w][take] = vals.astype(
                            np.float32
                        )
                        scene_opt_valid |= take

                    if qa_indices and scene_opt_valid.any():
                        for b_idx, qfut in zip(qa_indices, qa_futs, strict=True):
                            _uri, scale, offset, z_nodata, _is_qa, _cname = f_bands[
                                b_idx
                            ]
                            raw, raw_nd = qfut.result()
                            valid = np.isfinite(raw)
                            if z_nodata:
                                valid &= raw != 0.0
                            if raw_nd is not None and math.isfinite(float(raw_nd)):
                                valid &= raw != float(raw_nd)
                            qa_take = valid & scene_opt_valid
                            if not qa_take.any():
                                continue
                            vals = raw[qa_take].astype(np.float64) * scale + offset
                            cube[b_idx, dr : dr + sh, dc : dc + sw_w][
                                qa_take
                            ] = vals.astype(np.float32)

                    filled[dr : dr + sh, dc : dc + sw_w] |= scene_opt_valid
                return cube if filled.any() else None

            def _read_median_composite(c0: int, r0: int, bw: int, bh: int) -> np.ndarray | None:
                active = _active_scenes_for_window(c0, r0, bw, bh)
                if not active:
                    return None
                n_scenes = len(active)
                n_bands = len(band_entries)
                scene_bad_list: list[np.ndarray] = []
                if qa_pos is not None:
                    qa_futs = [
                        pool_exec.submit(
                            _read_cog_tracked, fb[qa_pos][0], True, sw
                        )
                        for sw, fb in active
                    ]
                    qa_raws = [f.result() for f in qa_futs]
                    for (_sw, f_bands), (q_arr, q_rawnd) in zip(
                        active, qa_raws, strict=True
                    ):
                        _q_uri, _, _, q_znod, _, _ = f_bands[qa_pos]
                        q_raw = q_arr.astype(np.float64, copy=False)
                        q_valid = np.isfinite(q_raw)
                        if q_znod:
                            q_valid &= q_raw != 0.0
                        if q_rawnd is not None and math.isfinite(float(q_rawnd)):
                            q_valid &= q_raw != float(q_rawnd)
                        scene_bad_list.append(
                            (~q_valid)
                            | _qa_bad_mask_for_collection(q_raw, q_valid, collection)
                        )
                else:
                    scene_bad_list = [
                        np.zeros((int(sw.height), int(sw.width)), dtype=bool)
                        for sw, _fb in active
                    ]

                opt_futs: dict[tuple[int, int], object] = {}
                for b_idx, entry in enumerate(band_entries):
                    if entry["is_qa"]:
                        continue
                    for s_idx, (sw, fb) in enumerate(active):
                        opt_futs[(b_idx, s_idx)] = pool_exec.submit(
                            _read_cog_tracked, fb[b_idx][0], False, sw
                        )

                cube = np.full((n_bands, bh, bw), IMAGERY_NODATA, dtype=np.float32)
                any_valid_pixel = np.zeros((bh, bw), dtype=bool)
                for b_idx, entry in enumerate(band_entries):
                    if entry["is_qa"]:
                        continue
                    stack = np.full((n_scenes, bh, bw), np.nan, dtype=np.float32)
                    band_has_data = False
                    for s_idx, (sub_win, f_bands) in enumerate(active):
                        raw, raw_nd = opt_futs[(b_idx, s_idx)].result()
                        _uri, scale, offset, z_nodata, _is_qa, _cn = f_bands[
                            b_idx
                        ]
                        valid = np.isfinite(raw) & ~scene_bad_list[s_idx]
                        if z_nodata:
                            valid &= raw != 0.0
                        if raw_nd is not None and math.isfinite(float(raw_nd)):
                            valid &= raw != float(raw_nd)
                        if not valid.any():
                            continue
                        band_has_data = True
                        dr = int(sub_win.row_off) - r0
                        dc = int(sub_win.col_off) - c0
                        sh = int(sub_win.height)
                        sw_w = int(sub_win.width)
                        any_valid_pixel[dr : dr + sh, dc : dc + sw_w] |= valid
                        vals = raw[valid].astype(np.float64) * scale + offset
                        stack[s_idx, dr : dr + sh, dc : dc + sw_w][
                            valid
                        ] = vals.astype(np.float32)
                    if not band_has_data:
                        continue
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        med = np.nanmedian(stack, axis=0)
                    fin = np.isfinite(med)
                    cube[b_idx, fin] = med[fin].astype(np.float32)

                if not any_valid_pixel.any():
                    return None
                clear_code = 4.0 if collection == "sentinel-2-l2a" else 0.0
                for b_idx, entry in enumerate(band_entries):
                    if entry["is_qa"]:
                        cube[b_idx, any_valid_pixel] = clear_code
                return cube

            base_reader = (
                _read_least_cloudy
                if compositing in ("most_recent", "least_cloudy")
                else _read_median_composite
            )

            has_10m_guide = any(
                not e["is_qa"] and e["name"] in _S2_GUIDE_10M_BANDS
                for e in band_entries
            )
            has_20m_target = any(
                not e["is_qa"] and e["name"] in _S2_TARGET_20M_BANDS
                for e in band_entries
            )
            do_sharpen = (
                sharpen_20m
                and collection == "sentinel-2-l2a"
                and res_m < 20.0
                and has_10m_guide
                and has_20m_target
            )

            clip_tree = (
                shapely.STRtree(active_clip_geoms)
                if active_clip_geoms is not None
                else None
            )
            if clip_tree is not None:
                from rasterio.features import rasterize
            if do_sharpen:
                halo = max(
                    4,
                    int(math.ceil(3.0 * max(0.5, 0.45 * (20.0 / max(res_m, 1.0))))),
                )
            else:
                halo = 0

            def _read_window_processed(
                c0: int, r0: int, bw: int, bh: int
            ) -> np.ndarray | None:
                clip_mask = None
                if clip_tree is not None and active_clip_geoms is not None:
                    blk_win = Window(c0, r0, bw, bh)
                    bx0, by0, bx1, by1 = window_bounds(blk_win, out_transform)
                    hit_idxs = clip_tree.query(
                        shapely.box(bx0, by0, bx1, by1), predicate="intersects"
                    )
                    if len(hit_idxs) == 0:
                        return None
                    blk_transform = out_transform * Affine.translation(c0, r0)
                    hit_geoms = [active_clip_geoms[int(i)] for i in hit_idxs]
                    clip_mask = rasterize(
                        [(g, 1) for g in hit_geoms],
                        out_shape=(bh, bw),
                        transform=blk_transform,
                        fill=0,
                        dtype=np.uint8,
                        all_touched=False,
                    )
                    if min_cov_pct > 0.0 and aoi_raster_path:
                        cov_mask = _raster_aoi_coverage_mask(
                            aoi_raster_path,
                            blk_transform,
                            (bh, bw),
                            target_crs,
                            min_cov_pct,
                        )
                        if cov_mask is not None:
                            clip_mask &= cov_mask
                    if not np.any(clip_mask == 1):
                        return None

                if do_sharpen:
                    pad_c0 = max(0, c0 - halo)
                    pad_r0 = max(0, r0 - halo)
                    pad_c1 = min(width, c0 + bw + halo)
                    pad_r1 = min(height, r0 + bh + halo)
                    pad_bw = pad_c1 - pad_c0
                    pad_bh = pad_r1 - pad_r0
                    padded_cube = base_reader(pad_c0, pad_r0, pad_bw, pad_bh)
                    if padded_cube is None:
                        return None
                    _sharpen_20m_cube(
                        padded_cube,
                        band_entries,
                        res_m=res_m,
                        calibrated=calibrate,
                    )
                    dr = r0 - pad_r0
                    dc = c0 - pad_c0
                    cube = padded_cube[:, dr : dr + bh, dc : dc + bw].copy()
                else:
                    cube = base_reader(c0, r0, bw, bh)
                    if cube is None:
                        return None

                if clip_mask is not None:
                    cube[:, clip_mask == 0] = IMAGERY_NODATA
                    if not np.any((cube != IMAGERY_NODATA) & np.isfinite(cube)):
                        return None
                return cube

            t_stream0 = time.perf_counter()
            write_stats = _write_stac_outputs_atomic(
                out_path=out_path,
                band_entries=band_entries,
                items_meta=items_meta,
                collection=collection,
                width=width,
                height=height,
                transform=out_transform,
                target_crs=target_crs,
                calibrate=calibrate,
                compositing=compositing,
                block_reader=_read_window_processed,
                metadata=metadata,
                sharpened_20m=do_sharpen,
                clipped_to_aoi=bool(active_clip_geoms is not None),
                quantize_uint16=quantize_uint16,
            )
            stream_elapsed = time.perf_counter() - t_stream0
    finally:
        from lynceus.processing.download_progress import clear_download_progress

        clear_download_progress(ctx)
        cog_pool.close_all()

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy(out_path, cached_tif)
        _link_or_copy(bands_sidecar_path(out_path), cached_bands)
        items_file = out_path.with_name("stac_items.json")
        if items_file.is_file():
            _link_or_copy(items_file, cached_items)

    total_s = time.perf_counter() - t0
    dl_s = max(0.0, stream_elapsed - float(write_stats["write_s"]))
    timings = {
        "search_s": round(search_s, 3),
        "download_and_mosaic_s": round(dl_s, 3),
        "write_s": write_stats["write_s"],
        "total_s": round(total_s, 3),
        "output_mb": write_stats["output_mb"],
        "blocks_written": write_stats["blocks_written"],
        "blocks_skipped": write_stats["blocks_skipped"],
        "total_blocks": total_blocks,
        "bytes_downloaded": dl_state["bytes"],
        "bytes_total_est": est_bytes_total,
    }
    logger.info(
        "[Fetch Satellite] Finished %s (%d scenes, %.2f MB) in %.2fs "
        "(search=%.2fs, download+mosaic=%.2fs, write=%.2fs)",
        collection,
        len(chosen_features),
        timings["output_mb"],
        timings["total_s"],
        timings["search_s"],
        timings["download_and_mosaic_s"],
        timings["write_s"],
    )

    acquired_date = max(
        (str(it.get("datetime") or "")[:10] for it in items_meta if it.get("datetime")),
        default="",
    )
    return {
        "file": str(out_path),
        "cache_hit": False,
        "stac_items": str(out_path.with_name("stac_items.json")),
        "scenes_used": len(chosen_features),
        "acquired_date": acquired_date,
        "clipped_to_aoi": bool(active_clip_geoms is not None),
        "sharpened_20m": do_sharpen,
        "timings": timings,
    }
