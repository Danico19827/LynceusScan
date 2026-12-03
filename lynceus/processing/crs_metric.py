# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Smart metric CRS planning and fast XY chunk reprojection (pure domain).

Detects distorted projected CRSs (Web/World Mercator such as EPSG:3857) and
geographic degree CRSs (such as EPSG:4326), selects the local UTM zone when a
survey fits cleanly within a single zone, and transforms LAS/LAZ point chunks
in-place across worker threads without disturbing Z or other attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading

import numpy as np

CRS_MODE_AUTO_UTM = "auto_utm"
CRS_MODE_SOURCE = "source"
CRS_MODE_CUSTOM = "custom"
VALID_REPROJECT_MODES = (
    CRS_MODE_AUTO_UTM,
    CRS_MODE_SOURCE,
    CRS_MODE_CUSTOM,
)

MAX_SINGLE_UTM_LON_SPAN_DEG = 6.5
UTM_LAT_MIN = -80.0
UTM_LAT_MAX = 84.0

_MERCATOR_EPSGS = frozenset({3857, 900913, 3785, 3395})
_PROJECTION_VLR_RECORD_IDS = frozenset({2111, 2112, 34735, 34736, 34737})
_PROJECTION_VLR_USER_IDS = frozenset({"lasf_projection", "liblas"})
_REPROJECT_SLICE_SIZE = 250_000
_INT32_LIMIT = 2_147_483_647

_TLS = threading.local()


@dataclass(frozen=True)
class MetricCrsPlan:
    """Resolved coordinate-system plan for one LiDAR source."""

    active: bool
    mode: str
    source_crs: str
    target_crs: str
    reason: str
    source_is_geographic: bool = False
    target_is_geographic: bool = False
    linear_scale: float = 1.0
    area_scale: float = 1.0
    target_bounds: tuple[float, float, float, float] | None = None
    lon_span_deg: float = 0.0
    center_lat: float | None = None
    center_lon: float | None = None


def normalize_reproject_mode(mode: str | None) -> str:
    """Normalize a loader ``reproject_mode`` config value."""
    val = str(mode or CRS_MODE_AUTO_UTM).strip().lower()
    return val if val in VALID_REPROJECT_MODES else CRS_MODE_AUTO_UTM


def utm_epsg_for_lonlat(lon: float, lat: float) -> int:
    """Return the WGS 84 UTM EPSG code (326xx / 327xx) for ``(lon, lat)``."""
    norm_lon = ((float(lon) + 180.0) % 360.0) - 180.0
    lat_f = float(lat)
    zone = min(60, max(1, int(math.floor((norm_lon + 180.0) / 6.0)) + 1))
    # Norway southwest coast zone 32V exception.
    if 56.0 <= lat_f < 64.0 and 3.0 <= norm_lon < 12.0:
        zone = 32
    # Svalbard zones X exceptions.
    elif 72.0 <= lat_f < 84.0:
        if 0.0 <= norm_lon < 9.0:
            zone = 31
        elif 9.0 <= norm_lon < 21.0:
            zone = 33
        elif 21.0 <= norm_lon < 33.0:
            zone = 35
        elif 33.0 <= norm_lon < 42.0:
            zone = 37
    return (32600 + zone) if lat_f >= 0.0 else (32700 + zone)


def _horizontal_sub_crs(crs_obj):
    """Unwrap compound CRSs to their horizontal component when available."""
    subs = getattr(crs_obj, "sub_crs_list", None) or ()
    if getattr(crs_obj, "is_compound", False) and subs:
        return subs[0]
    return crs_obj


def is_distorted_mercator(crs_obj) -> bool:
    """True when ``crs_obj`` is Web/World Mercator (not Transverse/Oblique TM)."""
    if crs_obj is None:
        return False
    horiz = _horizontal_sub_crs(crs_obj)
    for candidate in (crs_obj, horiz):
        try:
            epsg = candidate.to_epsg()
            if epsg is None:
                epsg = candidate.to_epsg(min_confidence=70)
            if epsg in _MERCATOR_EPSGS:
                return True
        except Exception:
            pass
        op = getattr(candidate, "coordinate_operation", None)
        method_name = str(getattr(op, "method_name", "") or "").lower()
        if "mercator" in method_name and not any(
            ok in method_name for ok in ("transverse", "oblique", "hotine")
        ):
            return True
        try:
            projjson = candidate.to_json_dict() or {}
            conv = projjson.get("conversion") or {}
            method = str((conv.get("method") or {}).get("name", "") or "").lower()
            if "mercator" in method and not any(
                ok in method for ok in ("transverse", "oblique", "hotine")
            ):
                return True
        except Exception:
            pass
    return False


def _parse_crs(text: str | None):
    raw = str(text or "").strip()
    if not raw or raw.lower() == "unknown":
        return None
    import pyproj

    try:
        return pyproj.CRS.from_user_input(raw)
    except Exception:
        return None


def _canonical_crs_label(crs_obj, fallback: str = "") -> str:
    if crs_obj is None:
        return str(fallback or "").strip()
    try:
        epsg = crs_obj.to_epsg()
        if epsg is None:
            epsg = crs_obj.to_epsg(min_confidence=70)
        if epsg is not None:
            return f"EPSG:{int(epsg)}"
    except Exception:
        pass
    name = str(getattr(crs_obj, "name", "") or "").strip()
    if name:
        return name
    raw = str(fallback or "").strip()
    if raw:
        return raw
    try:
        return crs_obj.to_string()
    except Exception:
        return ""


def _sample_bounds_grid(
    bounds: tuple[float, float, float, float], n: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    gx, gy = np.meshgrid(xs, ys)
    return gx.ravel(), gy.ravel()


def _transform_bounds(
    src_crs, dst_crs, bounds: tuple[float, float, float, float]
) -> tuple[float, float, float, float] | None:
    if bounds is None or len(bounds) < 4:
        return None
    x0, y0, x1, y1 = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        return None
    if x1 < x0 or y1 < y0:
        return None
    import pyproj

    try:
        transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        gx, gy = _sample_bounds_grid((x0, y0, x1, y1))
        tx, ty = transformer.transform(gx, gy)
        tx_arr = np.asarray(tx, dtype=np.float64)
        ty_arr = np.asarray(ty, dtype=np.float64)
        if not (np.isfinite(tx_arr).all() and np.isfinite(ty_arr).all()):
            return None
        return (
            float(tx_arr.min()),
            float(ty_arr.min()),
            float(tx_arr.max()),
            float(ty_arr.max()),
        )
    except Exception:
        return None


def _crs_is_geographic(crs_obj) -> bool:
    if crs_obj is None:
        return False
    horiz = _horizontal_sub_crs(crs_obj)
    return bool(getattr(crs_obj, "is_geographic", False) or getattr(horiz, "is_geographic", False))


def _mercator_distortion(src_crs, bounds: tuple[float, float, float, float] | None) -> tuple[float, float, float | None, float | None]:
    if bounds is None or not is_distorted_mercator(src_crs):
        return 1.0, 1.0, None, None
    lonlat = _transform_bounds(src_crs, "EPSG:4326", bounds)
    if lonlat is None:
        return 1.0, 1.0, None, None
    clon = 0.5 * (lonlat[0] + lonlat[2])
    clat = 0.5 * (lonlat[1] + lonlat[3])
    cos_lat = max(1e-6, math.cos(math.radians(clat)))
    lin = 1.0 / cos_lat
    return lin, lin * lin, clat, clon


def plan_metric_crs(
    source_crs_text: str | None,
    bounds: tuple[float, float, float, float] | None,
    *,
    mode: str = CRS_MODE_AUTO_UTM,
    custom_crs: str = "",
    strict: bool = False,
) -> MetricCrsPlan:
    """Decide whether and how to reproject a LiDAR source into a metric CRS."""
    norm_mode = normalize_reproject_mode(mode)
    target_text = str(custom_crs or "").strip()
    src_crs = _parse_crs(source_crs_text)
    src_label = _canonical_crs_label(src_crs, str(source_crs_text or ""))
    src_geo = _crs_is_geographic(src_crs)

    if norm_mode == CRS_MODE_SOURCE:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="source_mode",
            source_is_geographic=src_geo,
        )

    if norm_mode == CRS_MODE_CUSTOM:
        if not target_text:
            if strict:
                raise ValueError(
                    "Custom reprojection requires a target CRS (e.g. EPSG:32606)."
                )
            return MetricCrsPlan(
                active=False,
                mode=norm_mode,
                source_crs=src_label,
                target_crs="",
                reason="invalid_custom",
                source_is_geographic=src_geo,
            )
        import pyproj

        try:
            dst_crs = pyproj.CRS.from_user_input(target_text)
        except Exception as exc:
            if strict:
                raise ValueError(
                    f"Invalid target CRS {target_text!r}: {exc}"
                ) from exc
            return MetricCrsPlan(
                active=False,
                mode=norm_mode,
                source_crs=src_label,
                target_crs="",
                reason="invalid_custom",
                source_is_geographic=src_geo,
            )
        if src_crs is None:
            if strict:
                raise ValueError(
                    "Cannot reproject to custom CRS: source file has no CRS metadata."
                )
            return MetricCrsPlan(
                active=False,
                mode=norm_mode,
                source_crs="",
                target_crs="",
                reason="no_crs",
            )
        if src_crs.equals(dst_crs):
            return MetricCrsPlan(
                active=False,
                mode=norm_mode,
                source_crs=src_label,
                target_crs="",
                reason="same_crs",
                source_is_geographic=src_geo,
                target_is_geographic=_crs_is_geographic(dst_crs),
            )
        t_bounds = _transform_bounds(src_crs, dst_crs, bounds) if bounds is not None else None
        lin, area, clat, clon = _mercator_distortion(src_crs, bounds)
        return MetricCrsPlan(
            active=True,
            mode=norm_mode,
            source_crs=src_label,
            target_crs=_canonical_crs_label(dst_crs, target_text),
            reason="custom",
            source_is_geographic=src_geo,
            target_is_geographic=_crs_is_geographic(dst_crs),
            linear_scale=lin,
            area_scale=area,
            target_bounds=t_bounds,
            center_lat=clat,
            center_lon=clon,
        )

    # CRS_MODE_AUTO_UTM
    if src_crs is None:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs="",
            target_crs="",
            reason="no_crs",
        )
    is_merc = is_distorted_mercator(src_crs)
    if not (src_geo or is_merc):
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="already_metric",
            source_is_geographic=False,
        )
    if bounds is None:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="no_bounds",
            source_is_geographic=src_geo,
        )

    lonlat = (
        (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        if src_geo
        else _transform_bounds(src_crs, "EPSG:4326", bounds)
    )
    if lonlat is None:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="no_bounds",
            source_is_geographic=src_geo,
        )
    lon0, lat0, lon1, lat1 = lonlat
    if not (
        math.isfinite(lon0) and math.isfinite(lat0) and math.isfinite(lon1) and math.isfinite(lat1)
    ):
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="no_bounds",
            source_is_geographic=src_geo,
        )
    clon = 0.5 * (lon0 + lon1)
    clat = 0.5 * (lat0 + lat1)
    lon_span = max(0.0, lon1 - lon0)
    if is_merc:
        cos_lat = max(1e-6, math.cos(math.radians(clat)))
        lin = 1.0 / cos_lat
        area = lin * lin
    else:
        lin, area = 1.0, 1.0

    if clat < UTM_LAT_MIN or clat > UTM_LAT_MAX:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="polar",
            source_is_geographic=src_geo,
            linear_scale=lin,
            area_scale=area,
            lon_span_deg=lon_span,
            center_lat=clat,
            center_lon=clon,
        )
    if lon_span > MAX_SINGLE_UTM_LON_SPAN_DEG:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="multi_zone",
            source_is_geographic=src_geo,
            linear_scale=lin,
            area_scale=area,
            lon_span_deg=lon_span,
            center_lat=clat,
            center_lon=clon,
        )

    target_epsg = utm_epsg_for_lonlat(clon, clat)
    target_str = f"EPSG:{target_epsg}"
    import pyproj

    dst_crs = pyproj.CRS.from_epsg(target_epsg)
    t_bounds = _transform_bounds(src_crs, dst_crs, bounds)
    if t_bounds is None:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs=src_label,
            target_crs="",
            reason="no_bounds",
            source_is_geographic=src_geo,
            linear_scale=lin,
            area_scale=area,
            lon_span_deg=lon_span,
            center_lat=clat,
            center_lon=clon,
        )
    return MetricCrsPlan(
        active=True,
        mode=norm_mode,
        source_crs=src_label,
        target_crs=target_str,
        reason="geographic" if src_geo else "web_mercator",
        source_is_geographic=src_geo,
        target_is_geographic=False,
        linear_scale=lin,
        area_scale=area,
        target_bounds=t_bounds,
        lon_span_deg=lon_span,
        center_lat=clat,
        center_lon=clon,
    )


def _header_crs_from_laspy(source_path: Path) -> str:
    """Rare header-only laspy CRS fallback (e.g. ESRI WKT VLR 2111)."""
    try:
        import laspy

        with laspy.open(str(source_path)) as reader:
            crs = reader.header.parse_crs()
            if crs is not None:
                return str(crs)
    except Exception:
        pass
    return ""


def resolve_source_reproject_plan(
    source_path: str | Path,
    *,
    mode: str = CRS_MODE_AUTO_UTM,
    custom_crs: str = "",
    strict: bool = False,
) -> MetricCrsPlan:
    """Resolve the metric reprojection plan from LAS/LAZ headers only."""
    from lynceus.processing.point_counts import read_header

    path = Path(source_path)
    norm_mode = normalize_reproject_mode(mode)
    if norm_mode == CRS_MODE_SOURCE:
        return MetricCrsPlan(
            active=False,
            mode=norm_mode,
            source_crs="",
            target_crs="",
            reason="source_mode",
        )
    info = read_header(path)
    if info is None:
        return plan_metric_crs(
            "", None, mode=norm_mode, custom_crs=custom_crs, strict=strict
        )
    crs_text = str(info.get("crs_wkt") or "").strip()
    if not crs_text and info.get("crs_epsg") is not None:
        crs_text = f"EPSG:{int(info['crs_epsg'])}"
    if not crs_text and int(info.get("vlr_count") or 0) > 0:
        crs_text = _header_crs_from_laspy(path)
    raw_bounds = info.get("raw_bounds")
    return plan_metric_crs(
        crs_text, raw_bounds, mode=norm_mode, custom_crs=custom_crs, strict=strict
    )


def compute_target_scales_offsets(
    src_scales: tuple[float, float, float],
    src_offsets: tuple[float, float, float],
    target_bounds: tuple[float, float, float, float],
    *,
    src_is_geographic: bool = False,
    target_is_geographic: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute safe int32 LAS scales/offsets for reprojected X/Y, keeping Z exact."""
    dst_sz = float(src_scales[2])
    dst_oz = float(src_offsets[2])
    tx0, ty0, tx1, ty1 = (
        float(target_bounds[0]),
        float(target_bounds[1]),
        float(target_bounds[2]),
        float(target_bounds[3]),
    )
    dst_ox = float(math.floor(tx0))
    dst_oy = float(math.floor(ty0))
    max_span = max(abs(tx1 - dst_ox), abs(ty1 - dst_oy), 1.0)
    if target_is_geographic:
        cand = 1e-7
    else:
        src_xy = min(float(src_scales[0]), float(src_scales[1]))
        cand = (
            0.001
            if (src_is_geographic or src_xy <= 0.0)
            else min(0.001, max(1e-4, src_xy))
        )
    while (max_span / cand) > 1_500_000_000.0:
        cand *= 10.0
    return (cand, cand, dst_sz), (dst_ox, dst_oy, dst_oz)


def _get_transformer(src_crs_str: str, dst_crs_str: str):
    """Thread-local cached ``pyproj.Transformer`` (C handle is thread-affine)."""
    cache = getattr(_TLS, "transformers", None)
    if cache is None:
        cache = {}
        _TLS.transformers = cache
    key = (src_crs_str, dst_crs_str)
    tr = cache.get(key)
    if tr is None:
        import pyproj

        tr = pyproj.Transformer.from_crs(src_crs_str, dst_crs_str, always_xy=True)
        cache[key] = tr
    return tr


def _reproject_slice_xy(
    raw_array: np.ndarray,
    start: int,
    end: int,
    src_scales: tuple[float, float, float],
    src_offsets: tuple[float, float, float],
    dst_scales: tuple[float, float, float],
    dst_offsets: tuple[float, float, float],
    src_crs_str: str,
    dst_crs_str: str,
) -> None:
    transformer = _get_transformer(src_crs_str, dst_crs_str)
    ssx, ssy, _ = src_scales
    sox, soy, _ = src_offsets
    dsx, dsy, _ = dst_scales
    dox, doy, _ = dst_offsets

    x_in = raw_array["X"][start:end].astype(np.float64)
    x_in *= ssx
    x_in += sox
    y_in = raw_array["Y"][start:end].astype(np.float64)
    y_in *= ssy
    y_in += soy

    tx, ty = transformer.transform(x_in, y_in)
    tx_arr = np.asarray(tx, dtype=np.float64)
    ty_arr = np.asarray(ty, dtype=np.float64)
    if not (np.isfinite(tx_arr).all() and np.isfinite(ty_arr).all()):
        raise RuntimeError(
            f"On-the-fly reprojection ({src_crs_str} -> {dst_crs_str}) "
            "produced non-finite coordinates."
        )

    qx = np.rint((tx_arr - dox) / dsx)
    qy = np.rint((ty_arr - doy) / dsy)
    np.clip(qx, -_INT32_LIMIT, _INT32_LIMIT, out=qx)
    np.clip(qy, -_INT32_LIMIT, _INT32_LIMIT, out=qy)
    raw_array["X"][start:end] = qx.astype(np.int32)
    raw_array["Y"][start:end] = qy.astype(np.int32)


def reproject_raw_chunk_xy(
    raw_array: np.ndarray,
    src_scales: tuple[float, float, float],
    src_offsets: tuple[float, float, float],
    dst_scales: tuple[float, float, float],
    dst_offsets: tuple[float, float, float],
    src_crs_str: str,
    dst_crs_str: str,
    pool=None,
) -> np.ndarray:
    """Transform ``raw_array`` X/Y integers from ``src`` to ``dst`` scales/CRS."""
    n = int(len(raw_array))
    if n == 0:
        return raw_array
    if not raw_array.flags.writeable:
        raw_array = raw_array.copy()
    if pool is not None and n > _REPROJECT_SLICE_SIZE:
        futures = [
            pool.submit(
                _reproject_slice_xy,
                raw_array,
                s,
                min(n, s + _REPROJECT_SLICE_SIZE),
                src_scales,
                src_offsets,
                dst_scales,
                dst_offsets,
                src_crs_str,
                dst_crs_str,
            )
            for s in range(0, n, _REPROJECT_SLICE_SIZE)
        ]
        for fut in futures:
            fut.result()
    else:
        for s in range(0, n, _REPROJECT_SLICE_SIZE):
            _reproject_slice_xy(
                raw_array,
                s,
                min(n, s + _REPROJECT_SLICE_SIZE),
                src_scales,
                src_offsets,
                dst_scales,
                dst_offsets,
                src_crs_str,
                dst_crs_str,
            )
    return raw_array


def replace_header_crs_vlrs(header, target_crs_str: str) -> None:
    """Strip source projection VLRs and stamp ``target_crs_str`` onto ``header``."""
    import pyproj

    kept = [
        vlr
        for vlr in list(header.vlrs)
        if int(getattr(vlr, "record_id", -1)) not in _PROJECTION_VLR_RECORD_IDS
        and str(getattr(vlr, "user_id", "") or "").lower()
        not in _PROJECTION_VLR_USER_IDS
    ]
    header.vlrs[:] = kept
    header.add_crs(pyproj.CRS.from_user_input(target_crs_str))
