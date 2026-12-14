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
import http.client
import io
import json
import math
import re
import ssl
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date as _date, timedelta as _timedelta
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

EOX_MIN_YEAR = 2018
EOX_MAX_YEAR = 2024
EOX_DEFAULT_YEAR = 2024
WAYBACK_CONFIG_URL = (
    "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
)
_WAYBACK_TTL_SEC = 86400.0
_WAYBACK_RELEASES: list[tuple[str, str, str]] | None = None
_WAYBACK_LOADED_AT = 0.0


@dataclass(frozen=True)
class BasemapPreset:
    id: str
    label: str
    url_template: str
    attribution: str
    max_zoom: int = 18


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
        f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-{EOX_DEFAULT_YEAR}_3857/default/GoogleMapsCompatible/{{z}}/{{y}}/{{x}}.jpg",
        "Sentinel-2 cloudless by EOX (CC BY 4.0)",
    ),
    BasemapPreset(
        "satellite_daily",
        "Satellite Daily (NASA VIIRS)",
        "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_SNPP_CorrectedReflectance_TrueColor/default/{date}/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg",
        "NASA GIBS VIIRS True Color (Daily)",
        max_zoom=9,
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


def basemap_supports_date(preset_id: str) -> bool:
    """Return True if the basemap preset supports historical date/year selection."""
    return str(preset_id or "").strip() in (
        "satellite",
        "satellite_eox",
        "satellite_daily",
    )


def _parse_wayback_json(raw: bytes | str) -> list[tuple[str, str, str]]:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    data = json.loads(text)
    if not isinstance(data, dict):
        return []
    releases: list[tuple[str, str, str]] = []
    for rel_id, info in data.items():
        if not isinstance(info, dict):
            continue
        title = str(info.get("itemTitle") or "")
        url = str(info.get("itemURL") or "").strip()
        if not url:
            continue
        m = re.search(r"(\d{4}-\d{2}-\d{2})", title)
        if not m:
            continue
        date_iso = m.group(1)
        url_tpl = (
            url.replace("{level}", "{z}")
            .replace("{row}", "{y}")
            .replace("{col}", "{x}")
        )
        releases.append((date_iso, str(rel_id), url_tpl))
    releases.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return releases


def load_wayback_releases(fetcher=None) -> list[tuple[str, str, str]]:
    """Load Esri World Imagery Wayback releases sorted newest-first.

    Returns ``[(date_iso, release_id, url_template), ...]``. Fails silently to
    ``[]`` if offline or malformed.
    """
    global _WAYBACK_RELEASES, _WAYBACK_LOADED_AT

    if fetcher is not None:
        try:
            raw = fetcher(WAYBACK_CONFIG_URL)
            return _parse_wayback_json(raw) if raw else []
        except Exception:
            return []

    now = time.time()
    with _CACHE_LOCK:
        if (
            _WAYBACK_RELEASES is not None
            and (now - _WAYBACK_LOADED_AT) < _WAYBACK_TTL_SEC
        ):
            return list(_WAYBACK_RELEASES)

    cache_path = Path(tempfile.gettempdir()) / "lynceus_basemap_cache" / "wayback_index.json"
    if cache_path.is_file():
        try:
            age = now - cache_path.stat().st_mtime
            if age < _WAYBACK_TTL_SEC:
                parsed = _parse_wayback_json(cache_path.read_bytes())
                if parsed:
                    with _CACHE_LOCK:
                        _WAYBACK_RELEASES = parsed
                        _WAYBACK_LOADED_AT = now
                    return list(parsed)
        except Exception:
            pass

    try:
        req = urllib.request.Request(
            WAYBACK_CONFIG_URL, headers={"User-Agent": _USER_AGENT}
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            raw = resp.read()
        parsed = _parse_wayback_json(raw)
        if parsed:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(raw)
            except OSError:
                pass
            with _CACHE_LOCK:
                _WAYBACK_RELEASES = parsed
                _WAYBACK_LOADED_AT = now
        return list(parsed)
    except Exception:
        return []


def normalize_basemap_date(date_str: str) -> str:
    """Normalize YYYY, YYYY-MM, or YYYY-MM-DD into a valid ISO date string or ''."""
    s = str(date_str or "").strip()
    if not s or s.lower() in ("latest", "none", "auto"):
        return ""
    if re.fullmatch(r"\d{4}", s):
        y = int(s)
        if 1900 <= y <= 2100:
            return f"{y:04d}-12-31"
        return ""
    m_ym = re.fullmatch(r"(\d{4})-(\d{1,2})", s)
    if m_ym:
        y, mo = int(m_ym.group(1)), int(m_ym.group(2))
        if 1900 <= y <= 2100 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-28"
        return ""
    m_ymd = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m_ymd:
        y, mo, d = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        try:
            return _date(y, mo, d).isoformat()
        except ValueError:
            return ""
    return ""


def resolve_basemap_template(
    preset_id: str,
    date_str: str = "",
    *,
    wayback_releases: list[tuple[str, str, str]] | None = None,
) -> tuple[str, str]:
    """Resolve ``(url_template, attribution)`` for a basemap preset and optional date."""
    preset = get_basemap_preset(preset_id)
    if not preset.url_template:
        return "", ""

    raw_date = str(date_str or "").strip()
    if preset.id == "satellite_eox":
        year = EOX_DEFAULT_YEAR
        m_year = re.search(r"(\d{4})", raw_date)
        if m_year:
            year = max(EOX_MIN_YEAR, min(EOX_MAX_YEAR, int(m_year.group(1))))
        url = (
            f"https://tiles.maps.eox.at/wmts/1.0.0/"
            f"s2cloudless-{year}_3857/default/GoogleMapsCompatible/{{z}}/{{y}}/{{x}}.jpg"
        )
        return url, f"Sentinel-2 cloudless {year} by EOX (CC BY 4.0)"

    if preset.id == "satellite_daily":
        today_iso = _date.today().isoformat()
        target_date = normalize_basemap_date(raw_date)
        if not target_date:
            target_date = (_date.today() - _timedelta(days=2)).isoformat()
        target_date = max("2015-11-24", min(today_iso, target_date))
        return (
            preset.url_template.replace("{date}", target_date),
            f"NASA GIBS VIIRS ({target_date})",
        )

    if preset.id == "satellite":
        target_date = normalize_basemap_date(raw_date)
        if not target_date:
            return preset.url_template, preset.attribution
        releases = (
            load_wayback_releases()
            if wayback_releases is None
            else sorted(list(wayback_releases), key=lambda r: (r[0], r[1]), reverse=True)
        )
        if not releases:
            return preset.url_template, f"{preset.attribution} (latest — Wayback unavailable)"
        chosen = None
        for rel in releases:
            if rel[0] <= target_date:
                chosen = rel
                break
        if chosen is None:
            chosen = releases[-1]
        rel_date, _rel_id, rel_url = chosen
        return rel_url, f"Esri World Imagery (Wayback {rel_date})"

    return preset.url_template, preset.attribution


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
    max_zoom: int = 18,
) -> int:
    """Pick highest Web Mercator zoom whose tile count stays within budget."""
    mx0, my0, mx1, my1 = merc_bounds
    span_m = max(abs(mx1 - mx0), abs(my1 - my0), 1.0)
    px_max = max(256, int(max(target_px[0], target_px[1])))
    mpp = span_m / px_max
    z_ideal = int(round(math.log2((2.0 * _WEBMERCATOR_HALF / _TILE_SIZE) / max(mpp, 1e-3))))
    z = max(1, min(int(max_zoom), z_ideal))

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


class KeepAliveTileClient:
    """Thread-safe HTTP/1.1 Keep-Alive tile fetcher using stdlib sockets.

    Reuses persistent TLS/TCP connections per worker thread when connecting
    directly, and falls back to ``urllib.request.urlopen`` when a corporate
    HTTP(S) proxy is configured in ``lynceus.network``.
    """

    def __init__(self, timeout: float = 8.0) -> None:
        self._timeout = float(timeout)
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._all_conns: list[http.client.HTTPConnection] = []
        self._ssl_ctx: ssl.SSLContext | None = None

    def __enter__(self) -> KeepAliveTileClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _ssl_context(self) -> ssl.SSLContext:
        if self._ssl_ctx is None:
            from lynceus.network import _build_ssl_context, active_network_config

            cfg = active_network_config()
            self._ssl_ctx = _build_ssl_context(cfg.ca_bundle)
        return self._ssl_ctx

    @staticmethod
    def _proxy_active() -> bool:
        from lynceus.network import active_network_config

        cfg = active_network_config()
        mode = (cfg.mode or "system").strip().lower()
        if mode == "manual" and (cfg.http_proxy.strip() or cfg.https_proxy.strip()):
            return True
        if mode == "system" and bool(urllib.request.getproxies()):
            return True
        return False

    def _get_conn(self, scheme: str, host: str, port: int) -> http.client.HTTPConnection:
        conns = getattr(self._tls, "conns", None)
        if conns is None:
            conns = {}
            self._tls.conns = conns
        key = (scheme, host, port)
        conn = conns.get(key)
        if conn is None:
            if scheme == "https":
                conn = http.client.HTTPSConnection(
                    host, port=port, timeout=self._timeout, context=self._ssl_context()
                )
            else:
                conn = http.client.HTTPConnection(host, port=port, timeout=self._timeout)
            conns[key] = conn
            with self._lock:
                self._all_conns.append(conn)
        return conn

    def _drop_conn(self, scheme: str, host: str, port: int) -> None:
        conns = getattr(self._tls, "conns", None)
        if not conns:
            return
        conn = conns.pop((scheme, host, port), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if getattr(self._tls, "conns", None):
            self._tls.conns.clear()

    def fetch(self, url: str, cancelled: threading.Event | None = None) -> bytes | None:
        if cancelled is not None and cancelled.is_set():
            return None
        if self._proxy_active():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    data = resp.read()
                return data or None
            except Exception:
                return None

        cur_url = url
        for _hop in range(4):
            if cancelled is not None and cancelled.is_set():
                return None
            parsed = urllib.parse.urlsplit(cur_url)
            scheme = parsed.scheme.lower()
            host = parsed.hostname
            if not host or scheme not in ("http", "https"):
                return None
            port = parsed.port or (443 if scheme == "https" else 80)
            target = parsed.path or "/"
            if parsed.query:
                target = f"{target}?{parsed.query}"

            redirected = False
            for attempt in range(2):
                conn = self._get_conn(scheme, host, port)
                try:
                    conn.request(
                        "GET",
                        target,
                        headers={
                            "User-Agent": _USER_AGENT,
                            "Connection": "keep-alive",
                        },
                    )
                    resp = conn.getresponse()
                    data = resp.read()
                    if resp.getheader("Connection", "").lower() == "close":
                        self._drop_conn(scheme, host, port)
                    if resp.status == 200:
                        return data or None
                    if resp.status in (301, 302, 303, 307, 308):
                        loc = resp.getheader("Location")
                        if not loc:
                            return None
                        cur_url = urllib.parse.urljoin(cur_url, loc)
                        redirected = True
                        break
                    return None
                except (http.client.HTTPException, OSError):
                    self._drop_conn(scheme, host, port)
                    if attempt == 1:
                        return None
            if not redirected:
                return None
        return None


_SHARED_HTTP_CLIENT = KeepAliveTileClient(timeout=8.0)


def _fetch_tile_bytes(
    url: str,
    cancelled: threading.Event | None = None,
    *,
    use_disk_cache: bool = True,
    http_client: KeepAliveTileClient | None = None,
) -> bytes | None:
    if cancelled is not None and cancelled.is_set():
        return None
    if use_disk_cache:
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
    client = http_client or _SHARED_HTTP_CLIENT
    data = client.fetch(url, cancelled)
    if not data:
        return None
    if use_disk_cache:
        dpath = _disk_cache_path(url)
        try:
            dpath.write_bytes(data)
        except OSError:
            pass
        with _CACHE_LOCK:
            _MEM_CACHE[url] = data
            if len(_MEM_CACHE) > _MEM_CACHE_CAP:
                _MEM_CACHE.popitem(last=False)
    return data


def _decode_tile_rgb(raw: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            return np.array(rgb, dtype=np.uint8, copy=True)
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
    date_str: str = "",
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Fetch XYZ tiles for *bounds* in *crs_str* and warp to an RGBA uint8 array."""
    url_template, _attr = resolve_basemap_template(preset_id, date_str)
    if not url_template or not crs_str:
        return None

    from affine import Affine
    from rasterio.warp import Resampling, reproject, transform_bounds

    minx, miny, maxx, maxy = (float(v) for v in bounds)
    if maxx <= minx or maxy <= miny:
        return None

    with _WARP_LOCK:
        lonlat_bounds = transform_bounds(crs_str, "EPSG:4326", minx, miny, maxx, maxy, densify_pts=8)
        merc_bounds = transform_bounds(crs_str, "EPSG:3857", minx, miny, maxx, maxy, densify_pts=8)

    preset = get_basemap_preset(preset_id)
    out_w = max(128, min(1400, int(target_px[0])))
    out_h = max(128, min(1400, int(target_px[1])))
    zoom = choose_zoom(merc_bounds, (out_w, out_h), lonlat_bounds, max_zoom=preset.max_zoom)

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
        url = url_template.format(z=zoom, x=tx, y=ty)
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
