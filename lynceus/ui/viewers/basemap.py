# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Georeferenced XYZ basemap loader and EPSG:3857 -> project-CRS warper.

Provides open-source / zero-API-key XYZ tile basemaps (OpenStreetMap,
OpenTopoMap, EOX Sentinel-2 Cloudless, CyclOSM, Esri World Imagery)
reprojected on the fly from Web Mercator (EPSG:3857) into the active
layer's coordinate reference system.

Pure Python/NumPy/PIL/Rasterio — never touches Qt GUI objects so it is
100% thread-safe inside worker pools.
"""

from __future__ import annotations

import hashlib
import io
import math
import tempfile
import threading
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_WEBMERCATOR_HALF = 20037508.342789244
_TILE_SIZE = 256
_MAX_TILES_PER_REQUEST = 36
_USER_AGENT = "LynceusScan/1.0 (LiDAR 2D Layered Viewer)"
_MEM_CACHE_CAP = 256
_MEM_CACHE: OrderedDict[str, bytes] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_WARP_LOCK = threading.Lock()


@dataclass(frozen=True)
class BasemapPreset:
    id: str
    label: str
    url_template: str
    attribution: str


BASEMAP_PRESETS: tuple[BasemapPreset, ...] = (
    BasemapPreset("none", "None (Solid)", "", ""),
    BasemapPreset(
        "osm",
        "Streets (OpenStreetMap)",
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "© OpenStreetMap contributors",
    ),
    BasemapPreset(
        "topo",
        "Topographic (OpenTopoMap)",
        "https://tile.opentopomap.org/{z}/{x}/{y}.png",
        "© OpenTopoMap (CC-BY-SA)",
    ),
    BasemapPreset(
        "satellite_eox",
        "Satellite (EOX Sentinel-2 Open)",
        "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg",
        "Sentinel-2 cloudless by EOX (CC BY 4.0)",
    ),
    BasemapPreset(
        "cyclosm",
        "Terrain & Paths (CyclOSM)",
        "https://a.tile-cyclosm.openstreetmap.fr/cyclosm/{z}/{x}/{y}.png",
        "© CyclOSM, © OpenStreetMap",
    ),
    BasemapPreset(
        "satellite",
        "Satellite Hi-Res (Esri)",
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "Esri World Imagery",
    ),
)

_PRESETS_BY_ID: dict[str, BasemapPreset] = {p.id: p for p in BASEMAP_PRESETS}


def get_basemap_preset(preset_id: str) -> BasemapPreset:
    return _PRESETS_BY_ID.get(preset_id, BASEMAP_PRESETS[0])


def normalize_valid_crs(raw) -> str | None:
    """Return a valid PROJ-parseable CRS string, or None for undefined/local CRS."""
    if not raw:
        return None
    text = str(raw).strip()
    low = text.lower()
    if not text or low in ("gdal:99999", "epsg:99999", "undefined", "none") or "undefined" in low:
        return None
    try:
        from rasterio.crs import CRS

        parsed = CRS.from_user_input(text)
        epsg = parsed.to_epsg()
        return f"EPSG:{epsg}" if epsg else parsed.to_wkt()
    except Exception:
        return None


def read_layer_crs(path: str) -> str | None:
    """Read CRS string (e.g. 'EPSG:2154') from a raster or vector file."""
    if not path:
        return None
    low = path.lower()
    try:
        if low.endswith((".tif", ".tiff")):
            import rasterio

            with rasterio.open(path) as src:
                if src.crs is not None:
                    epsg = src.crs.to_epsg()
                    return f"EPSG:{epsg}" if epsg else src.crs.to_wkt()
        elif low.endswith(".gpkg"):
            from lynceus.processing.gpkg_sqlite import gpkg_crs_label

            return normalize_valid_crs(gpkg_crs_label(path))
    except Exception:
        return None
    return None


def _lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    lat_clamped = max(-85.05112878, min(85.05112878, lat))
    n = 1 << zoom
    tx = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat_clamped)
    ty = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    tx = max(0, min(n - 1, tx))
    ty = max(0, min(n - 1, ty))
    return tx, ty


def _tile_bounds_3857(tx: int, ty: int, zoom: int) -> tuple[float, float, float, float]:
    n = float(1 << zoom)
    world = 2.0 * _WEBMERCATOR_HALF
    res = world / n
    minx = -_WEBMERCATOR_HALF + tx * res
    maxx = minx + res
    maxy = _WEBMERCATOR_HALF - ty * res
    miny = maxy - res
    return minx, miny, maxx, maxy


def choose_zoom(
    merc_bounds: tuple[float, float, float, float],
    target_px: tuple[int, int],
    lonlat_bounds: tuple[float, float, float, float],
) -> int:
    """Pick highest Web Mercator zoom whose tile count stays within budget."""
    mx0, my0, mx1, my1 = merc_bounds
    span_m = max(abs(mx1 - mx0), abs(my1 - my0), 1.0)
    px_max = max(256, int(max(target_px[0], target_px[1])))
    mpp = span_m / px_max
    z_ideal = int(round(math.log2((2.0 * _WEBMERCATOR_HALF / _TILE_SIZE) / max(mpp, 1e-3))))
    z = max(1, min(18, z_ideal))

    lon0, lat0, lon1, lat1 = lonlat_bounds
    while z > 1:
        x0, y1 = _lonlat_to_tile(lon0, lat0, z)
        x1, y0 = _lonlat_to_tile(lon1, lat1, z)
        count = (abs(x1 - x0) + 1) * (abs(y1 - y0) + 1)
        if count <= _MAX_TILES_PER_REQUEST:
            break
        z -= 1
    return z


def _disk_cache_path(url: str) -> Path:
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
    cache_dir = Path(tempfile.gettempdir()) / "lynceus_basemap_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{digest}.tile"


def _fetch_tile_bytes(url: str, cancelled: threading.Event | None = None) -> bytes | None:
    if cancelled is not None and cancelled.is_set():
        return None
    with _CACHE_LOCK:
        cached = _MEM_CACHE.get(url)
        if cached is not None:
            _MEM_CACHE.move_to_end(url)
            return cached

    dpath = _disk_cache_path(url)
    if dpath.exists():
        try:
            data = dpath.read_bytes()
            if data:
                with _CACHE_LOCK:
                    _MEM_CACHE[url] = data
                    if len(_MEM_CACHE) > _MEM_CACHE_CAP:
                        _MEM_CACHE.popitem(last=False)
                return data
        except OSError:
            pass

    if cancelled is not None and cancelled.is_set():
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = resp.read()
        if not data:
            return None
        try:
            dpath.write_bytes(data)
        except OSError:
            pass
        with _CACHE_LOCK:
            _MEM_CACHE[url] = data
            if len(_MEM_CACHE) > _MEM_CACHE_CAP:
                _MEM_CACHE.popitem(last=False)
        return data
    except Exception:
        return None


def _decode_tile_rgba(raw: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgba = im.convert("RGBA")
            return np.asarray(rgba, dtype=np.uint8)
    except Exception:
        return None


def render_basemap(
    preset_id: str,
    crs_str: str,
    bounds: tuple[float, float, float, float],
    target_px: tuple[int, int] = (1024, 1024),
    cancelled: threading.Event | None = None,
    tile_fetcher=None,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Fetch XYZ tiles for *bounds* in *crs_str* and warp to an RGBA uint8 array."""
    preset = get_basemap_preset(preset_id)
    if not preset.url_template or not crs_str:
        return None

    from affine import Affine
    from rasterio.warp import Resampling, reproject, transform_bounds

    minx, miny, maxx, maxy = (float(v) for v in bounds)
    if maxx <= minx or maxy <= miny:
        return None

    with _WARP_LOCK:
        lonlat_bounds = transform_bounds(crs_str, "EPSG:4326", minx, miny, maxx, maxy, densify_pts=8)
        merc_bounds = transform_bounds(crs_str, "EPSG:3857", minx, miny, maxx, maxy, densify_pts=8)

    out_w = max(128, min(1400, int(target_px[0])))
    out_h = max(128, min(1400, int(target_px[1])))
    zoom = choose_zoom(merc_bounds, (out_w, out_h), lonlat_bounds)

    tx0, ty_max = _lonlat_to_tile(lonlat_bounds[0], lonlat_bounds[1], zoom)
    tx1, ty_min = _lonlat_to_tile(lonlat_bounds[2], lonlat_bounds[3], zoom)
    tx_min, tx_max = min(tx0, tx1), max(tx0, tx1)
    ty_min, ty_max = min(ty_min, ty_max), max(ty_min, ty_max)

    nx = tx_max - tx_min + 1
    ny = ty_max - ty_min + 1
    if nx * ny > _MAX_TILES_PER_REQUEST:
        return None

    fetcher = tile_fetcher or _fetch_tile_bytes
    coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]

    def _load_one(coord: tuple[int, int]):
        tx, ty = coord
        if cancelled is not None and cancelled.is_set():
            return coord, None
        url = preset.url_template.format(z=zoom, x=tx, y=ty)
        raw = fetcher(url, cancelled)
        if not raw:
            return coord, None
        return coord, _decode_tile_rgba(raw)

    mosaic = np.zeros((ny * _TILE_SIZE, nx * _TILE_SIZE, 4), dtype=np.uint8)
    any_tile = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (tx, ty), tile_arr in pool.map(_load_one, coords):
            if cancelled is not None and cancelled.is_set():
                return None
            if tile_arr is None:
                continue
            any_tile = True
            col = tx - tx_min
            row = ty - ty_min
            th, tw = tile_arr.shape[:2]
            mosaic[
                row * _TILE_SIZE : row * _TILE_SIZE + min(th, _TILE_SIZE),
                col * _TILE_SIZE : col * _TILE_SIZE + min(tw, _TILE_SIZE),
            ] = tile_arr[:_TILE_SIZE, :_TILE_SIZE]

    if not any_tile:
        return None

    m_minx, _, _, m_maxy = _tile_bounds_3857(tx_min, ty_min, zoom)
    _, m_miny, m_maxx, _ = _tile_bounds_3857(tx_max, ty_max, zoom)
    src_tr = Affine(
        (m_maxx - m_minx) / mosaic.shape[1],
        0.0,
        m_minx,
        0.0,
        -(m_maxy - m_miny) / mosaic.shape[0],
        m_maxy,
    )

    geo_w = maxx - minx
    geo_h = maxy - miny
    if geo_w >= geo_h:
        dst_w = out_w
        dst_h = max(64, int(round(out_w * (geo_h / geo_w))))
    else:
        dst_h = out_h
        dst_w = max(64, int(round(out_h * (geo_w / geo_h))))

    dst_tr = Affine(geo_w / dst_w, 0.0, minx, 0.0, -geo_h / dst_h, maxy)
    src_bands = np.ascontiguousarray(mosaic.transpose(2, 0, 1))
    dst_bands = np.zeros((4, dst_h, dst_w), dtype=np.uint8)

    with _WARP_LOCK:
        reproject(
            source=src_bands,
            destination=dst_bands,
            src_transform=src_tr,
            src_crs="EPSG:3857",
            dst_transform=dst_tr,
            dst_crs=crs_str,
            resampling=Resampling.bilinear,
            src_nodata=0,
            dst_nodata=0,
        )

    rgba = np.ascontiguousarray(dst_bands.transpose(1, 2, 0))
    return rgba, (minx, miny, maxx, maxy)
