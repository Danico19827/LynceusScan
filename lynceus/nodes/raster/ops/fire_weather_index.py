# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Fire Weather Index (CFFWIS / Van Wagner 1987) across all spatial/table formats."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from lynceus.nodes._paths import scoped_file
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.fire_weather_index"
NODE_NAME = "Fire Weather Index (FWI)"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Fire Weather Index (FWI)</b> -- Canadian Forest Fire Weather Index (CFFWIS)<br><br>"
    "Computes all six standard Van Wagner (1987) fire-weather components "
    "(<b>FFMC, DMC, DC, ISI, BUI, FWI</b>) and EFFIS danger classes across any "
    "spatial or tabular input:<br>"
    "&bull; <b>Point Cloud (LAS/LAZ)</b>: extracts the LiDAR footprint directly from headers.<br>"
    "&bull; <b>Vector</b>: uses polygon/parcel outlines and attributes.<br>"
    "&bull; <b>Raster</b>: inherits AOI bounds and spatial grid.<br>"
    "&bull; <b>Table</b>: reads hourly or daily weather records (e.g. Open-Meteo or station CSV).<br>"
    "&bull; <b>Unwired</b>: uses manual Latitude / Longitude.<br><br>"
    "<b>Outputs:</b> Daily CSV time series (<b>FWI Table</b>), georeferenced EFFIS-styled "
    "GeoTIFF (<b>FWI Map</b>), and GeoPackage summary polygon (<b>FWI Summary</b>)."
)

INPUTS = (
    PortDef(PortType.DATA, name="AOI / Weather Source", required=False),
)
OUTPUTS = (
    PortDef(PortType.TABLE, name="FWI Table"),
    PortDef(PortType.RASTER, name="FWI Map"),
    PortDef(PortType.VECTOR, name="FWI Summary"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_fire_weather_index",
    "requires_network": True,
    "input_port": "data",
    "output_files": {
        "table": "fwi_timeseries.csv",
        "raster": "fwi_map.tif",
        "vector": "fwi_summary.gpkg",
    },
    "output_port": "table",
    "output_globs": (
        "fwi_timeseries.csv",
        "fwi_map.tif",
        "fwi_summary.gpkg",
    ),
    "config_schema": {
        "target_date": {
            "type": "str",
            "default": "",
            "label": "Target date (YYYY-MM-DD)",
            "description": "End/evaluation date for FWI calculation. Leave blank for today / latest available.",
            "impact": "Historical dates automatically query the Open-Meteo archive with spin-up days prior.",
            "group": "Period",
        },
        "spinup_days": {
            "type": "int",
            "default": 60,
            "minimum": 7,
            "maximum": 365,
            "step": 5,
            "label": "Spin-up days",
            "description": "Number of preceding days used to stabilize slow fuel-moisture codes (DMC & DC).",
            "impact": "60 days is recommended for accurate Drought Code (DC) equilibrium.",
            "group": "Period",
        },
        "summary_stat": {
            "type": "str",
            "default": "latest",
            "label": "Map & summary metric",
            "options": [
                ("Target / latest day FWI", "latest"),
                ("Peak FWI in period", "peak"),
                ("Mean FWI in period", "mean"),
            ],
            "description": "Which FWI summary value is burned into FWI Map and FWI Summary.",
            "impact": "Use Target/Latest for operational daily danger, or Peak for worst-case seasonal assessment.",
            "group": "Output",
        },
        "spatial_samples": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 8,
            "step": 1,
            "label": "Spatial weather grid (0 = Auto)",
            "description": "0 = auto-scales grid density with AOI size (1x1 local, up to 7x7 national); 1 = centroid only; 2-8 = manual NxN grid.",
            "impact": "Auto captures regional weather gradients across provinces and countries while staying fast on local scans.",
            "group": "Spatial",
        },
        "resolution_m": {
            "type": "float",
            "default": 250.0,
            "minimum": 10.0,
            "maximum": 25000.0,
            "step": 50.0,
            "label": "Map pixel size (m)",
            "description": "Target pixel spacing (meters) for the georeferenced FWI Map GeoTIFF.",
            "impact": "Automatically clamped for very large extents to keep output compact.",
            "group": "Spatial",
        },
        "latitude": {
            "type": "float",
            "default": 0.0,
            "minimum": -90.0,
            "maximum": 90.0,
            "label": "Fallback latitude (deg)",
            "description": "WGS84 latitude used when no spatial input or table location is connected.",
            "group": "Location",
        },
        "longitude": {
            "type": "float",
            "default": 0.0,
            "minimum": -180.0,
            "maximum": 180.0,
            "label": "Fallback longitude (deg)",
            "description": "WGS84 longitude used when no spatial input or table location is connected.",
            "group": "Location",
        },
        "ffmc_init": {
            "type": "float",
            "default": 85.0,
            "minimum": 0.0,
            "maximum": 101.0,
            "label": "Initial FFMC",
            "description": "Standard CFFWIS starting Fine Fuel Moisture Code (default 85.0).",
            "group": "CFFWIS",
            "advanced": True,
        },
        "dmc_init": {
            "type": "float",
            "default": 6.0,
            "minimum": 0.0,
            "maximum": 500.0,
            "label": "Initial DMC",
            "description": "Standard CFFWIS starting Duff Moisture Code (default 6.0).",
            "group": "CFFWIS",
            "advanced": True,
        },
        "dc_init": {
            "type": "float",
            "default": 15.0,
            "minimum": 0.0,
            "maximum": 1200.0,
            "label": "Initial DC",
            "description": "Standard CFFWIS starting Drought Code (default 15.0).",
            "group": "CFFWIS",
            "advanced": True,
        },
    },
}

# ---------------------------------------------------------------------------
# Van Wagner (1987) CFFWIS Day-Length Adjustment Tables
# ---------------------------------------------------------------------------

# Monthly day-length factors for DMC (Le)
_LE_NORTH = (6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0)
_LE_SOUTH = (11.5, 10.5, 9.2, 7.9, 6.8, 6.2, 6.5, 7.4, 8.7, 10.0, 11.2, 11.8)
_LE_EQUATOR = (9.0,) * 12

# Monthly day-length factors for DC (Lf)
_LF_NORTH = (-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6)
_LF_SOUTH = (6.4, 5.0, 2.4, 0.4, -1.6, -1.6, -1.6, -1.6, -1.6, 0.9, 3.8, 5.8)
_LF_EQUATOR = (1.4,) * 12

_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

_TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".parquet"}
_VECTOR_EXTS = {".gpkg", ".geojson", ".json", ".shp", ".fgb", ".kml", ".gml"}
_RASTER_EXTS = {".tif", ".tiff", ".vrt", ".img", ".jp2"}
_PC_EXTS = {".las", ".laz"}


def fwi_danger_class(fwi: float) -> str:
    """Return EFFIS / standard FWI danger class label."""
    if not math.isfinite(fwi) or fwi < 5.2:
        return "Very Low"
    if fwi < 11.2:
        return "Low"
    if fwi < 21.3:
        return "Moderate"
    if fwi < 38.0:
        return "High"
    if fwi < 50.0:
        return "Very High"
    return "Extreme"


def _le_factor(month: int, lat: float) -> float:
    idx = (int(month) - 1) % 12
    if lat > 10.0:
        return _LE_NORTH[idx]
    if lat < -10.0:
        return _LE_SOUTH[idx]
    return _LE_EQUATOR[idx]


def _lf_factor(month: int, lat: float) -> float:
    idx = (int(month) - 1) % 12
    if lat > 10.0:
        return _LF_NORTH[idx]
    if lat < -10.0:
        return _LF_SOUTH[idx]
    return _LF_EQUATOR[idx]


def step_ffmc(temp_c: float, rh_pct: float, wind_kmh: float, rain_mm: float, ffmc_prev: float) -> float:
    """One daily step of Fine Fuel Moisture Code (Van Wagner 1987)."""
    h = max(0.0, min(100.0, float(rh_pct)))
    t = float(temp_c)
    w = max(0.0, float(wind_kmh))
    ro = max(0.0, float(rain_mm))

    mo = 147.2 * (101.0 - ffmc_prev) / (59.5 + ffmc_prev)
    if ro > 0.5:
        rf = ro - 0.5
        if mo <= 150.0:
            mr = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        else:
            mr = (
                mo
                + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
                + 0.0015 * ((mo - 150.0) ** 2) * math.sqrt(rf)
            )
        mo = min(250.0, mr)

    ed = (
        0.942 * (h ** 0.679)
        + 11.0 * math.exp((h - 100.0) / 10.0)
        + 0.18 * (21.1 - t) * (1.0 - math.exp(-0.115 * h))
    )
    if mo > ed:
        ko = 0.424 * (1.0 - (h / 100.0) ** 1.7) + 0.0694 * math.sqrt(w) * (
            1.0 - (h / 100.0) ** 8
        )
        kd = ko * 0.581 * math.exp(0.0365 * t)
        m = ed + (mo - ed) * (10.0 ** (-kd))
    else:
        ew = (
            0.618 * (h ** 0.753)
            + 10.0 * math.exp((h - 100.0) / 10.0)
            + 0.18 * (21.1 - t) * (1.0 - math.exp(-0.115 * h))
        )
        if mo < ew:
            k1 = 0.424 * (1.0 - ((100.0 - h) / 100.0) ** 1.7) + 0.0694 * math.sqrt(w) * (
                1.0 - ((100.0 - h) / 100.0) ** 8
            )
            kw = k1 * 0.581 * math.exp(0.0365 * t)
            m = ew - (ew - mo) * (10.0 ** (-kw))
        else:
            m = mo

    ffmc = 59.5 * (250.0 - m) / (147.2 + m)
    return max(0.0, min(101.0, ffmc))


def step_dmc(temp_c: float, rh_pct: float, rain_mm: float, month: int, lat: float, dmc_prev: float) -> float:
    """One daily step of Duff Moisture Code (Van Wagner 1987)."""
    t = max(-1.1, float(temp_c))
    h = max(0.0, min(100.0, float(rh_pct)))
    ro = max(0.0, float(rain_mm))
    po = max(0.0, float(dmc_prev))

    if ro > 1.5:
        re = 0.92 * ro - 1.27
        mo = 20.0 + math.exp(5.6348 - po / 43.43)
        if po <= 33.0:
            b = 100.0 / (0.5 + 0.3 * po)
        elif po <= 65.0:
            b = 14.0 - 1.3 * math.log(po)
        else:
            b = 6.2 * math.log(po) - 17.2
        mr = mo + 1000.0 * re / (48.77 + b * re)
        pr = 244.72 - 43.43 * math.log(max(1e-9, mr - 20.0))
        po = max(0.0, pr)

    le = _le_factor(month, lat)
    k = 1.894 * (t + 1.1) * (100.0 - h) * le * 1e-6
    return max(0.0, po + 100.0 * k)


def step_dc(temp_c: float, rain_mm: float, month: int, lat: float, dc_prev: float) -> float:
    """One daily step of Drought Code (Van Wagner 1987)."""
    t = max(-2.8, float(temp_c))
    ro = max(0.0, float(rain_mm))
    do = max(0.0, float(dc_prev))

    if ro > 2.8:
        rd = 0.83 * ro - 1.27
        qo = 800.0 * math.exp(-do / 400.0)
        qr = qo + 3.937 * rd
        dr = 400.0 * math.log(800.0 / max(1e-9, qr))
        do = max(0.0, dr)

    lf = _lf_factor(month, lat)
    v = max(0.0, 0.36 * (t + 2.8) + lf)
    return max(0.0, do + 0.5 * v)


def calc_isi(ffmc: float, wind_kmh: float) -> float:
    """Initial Spread Index from FFMC and 10m wind speed (km/h)."""
    m = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    fw = math.exp(0.05039 * max(0.0, float(wind_kmh)))
    ff = 91.9 * math.exp(-0.1386 * m) * (1.0 + (m ** 5.31) / 4.93e7)
    return max(0.0, 0.208 * fw * ff)


def calc_bui(dmc: float, dc: float) -> float:
    """Buildup Index from DMC and DC."""
    if dmc <= 0.0 and dc <= 0.0:
        return 0.0
    if dmc <= 0.4 * dc:
        u = 0.8 * dmc * dc / max(1e-9, dmc + 0.4 * dc)
    else:
        u = dmc - (1.0 - 0.8 * dc / max(1e-9, dmc + 0.4 * dc)) * (
            0.92 + ((0.0114 * dmc) ** 1.7)
        )
    return max(0.0, u)


def calc_fwi(isi: float, bui: float) -> float:
    """Fire Weather Index from ISI and BUI."""
    if bui <= 80.0:
        fd = 0.626 * (bui ** 0.809) + 2.0
    else:
        fd = 1000.0 / (25.0 + 108.64 * math.exp(-0.023 * bui))
    b = 0.1 * isi * fd
    if b > 1.0:
        return max(0.0, math.exp(2.72 * ((0.434 * math.log(b)) ** 0.647)))
    return max(0.0, b)


def compute_fwi_series(
    daily_rows: list[dict[str, Any]],
    *,
    lat: float = 0.0,
    ffmc_init: float = 85.0,
    dmc_init: float = 6.0,
    dc_init: float = 15.0,
) -> list[dict[str, Any]]:
    """Run CFFWIS daily progression over chronological ``daily_rows``."""
    ffmc = float(ffmc_init)
    dmc = float(dmc_init)
    dc = float(dc_init)
    out: list[dict[str, Any]] = []
    for row in sorted(daily_rows, key=lambda r: str(r["date"])):
        d_str = str(row["date"])[:10]
        try:
            month = dt.date.fromisoformat(d_str).month
        except ValueError:
            month = 1
        t = float(row["temp_c"])
        rh = float(row["rh_pct"])
        w = float(row["wind_kmh"])
        rain = float(row["rain_mm"])

        ffmc = step_ffmc(t, rh, w, rain, ffmc)
        dmc = step_dmc(t, rh, rain, month, lat, dmc)
        dc = step_dc(t, rain, month, lat, dc)
        isi = calc_isi(ffmc, w)
        bui = calc_bui(dmc, dc)
        fwi = calc_fwi(isi, bui)
        out.append(
            {
                "date": d_str,
                "temp_c": round(t, 2),
                "rh_pct": round(rh, 1),
                "wind_kmh": round(w, 2),
                "rain_mm": round(rain, 2),
                "ffmc": round(ffmc, 2),
                "dmc": round(dmc, 2),
                "dc": round(dc, 2),
                "isi": round(isi, 2),
                "bui": round(bui, 2),
                "fwi": round(fwi, 2),
                "danger_class": fwi_danger_class(fwi),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Universal Input Resolvers (Point Cloud / Vector / Raster / Table)
# ---------------------------------------------------------------------------


def _auto_metric_crs(wgs84_bbox: list[float]) -> str:
    min_lon, min_lat, max_lon, max_lat = wgs84_bbox
    if (max_lon - min_lon) > 12.0 or min_lat <= -80.0 or max_lat >= 84.0:
        if max_lat <= -60.0:
            return "EPSG:3031"
        if min_lat >= 60.0:
            return "EPSG:3413"
        return "EPSG:3857"
    lon_c = 0.5 * (min_lon + max_lon)
    lat_c = 0.5 * (min_lat + max_lat)
    zone = int(math.floor((lon_c + 180.0) / 6.0)) % 60 + 1
    prefix = 32600 if lat_c >= 0.0 else 32700
    return f"EPSG:{prefix + zone}"


def _transform_bounds_to_wgs84(
    bounds: tuple[float, float, float, float],
    src_crs: Any,
) -> list[float]:
    import pyproj

    if src_crs is None:
        return [float(v) for v in bounds]
    crs_obj = pyproj.CRS.from_user_input(src_crs)
    wgs84 = pyproj.CRS.from_epsg(4326)
    if crs_obj == wgs84:
        return [float(v) for v in bounds]
    tr = pyproj.Transformer.from_crs(crs_obj, wgs84, always_xy=True)
    xs, ys = tr.transform(
        [bounds[0], bounds[2], bounds[0], bounds[2]],
        [bounds[1], bounds[1], bounds[3], bounds[3]],
    )
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def _resolve_point_cloud_aoi(path: Path, fallback_crs: Any = None) -> dict[str, Any]:
    import laspy
    from shapely.geometry import box as shapely_box

    las_files = [path] if path.is_file() else sorted(
        list(path.glob("*.las")) + list(path.glob("*.laz"))
    )
    if not las_files:
        raise RuntimeError(f"{NODE_NAME}: no LAS/LAZ files found at {path}")

    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    crs_obj = None
    for lf in las_files:
        with laspy.open(str(lf)) as reader:
            hdr = reader.header
            min_x = min(min_x, float(hdr.x_min))
            min_y = min(min_y, float(hdr.y_min))
            max_x = max(max_x, float(hdr.x_max))
            max_y = max(max_y, float(hdr.y_max))
            if crs_obj is None:
                try:
                    crs_obj = hdr.parse_crs()
                except Exception:
                    crs_obj = None
    if crs_obj is None and fallback_crs:
        crs_obj = fallback_crs
    if crs_obj is None:
        raise RuntimeError(
            f"{NODE_NAME}: Point Cloud '{path.name}' has no embedded CRS; "
            "cannot determine geographic coordinates for weather lookup."
        )
    bbox_wgs84 = _transform_bounds_to_wgs84((min_x, min_y, max_x, max_y), crs_obj)
    return {
        "source_kind": "point_cloud",
        "bbox_wgs84": bbox_wgs84,
        "geometry_wgs84": shapely_box(*bbox_wgs84),
    }


def _resolve_vector_aoi(path: Path) -> dict[str, Any]:
    import pyogrio
    from shapely.geometry import box as shapely_box
    from shapely.ops import transform as shapely_transform, unary_union
    import pyproj

    gdf = pyogrio.read_dataframe(str(path))
    gdf = gdf.loc[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        raise RuntimeError(f"{NODE_NAME}: connected Vector '{path.name}' has no valid geometries.")
    src_crs = gdf.crs or "EPSG:4326"
    src_obj = pyproj.CRS.from_user_input(src_crs)
    wgs84 = pyproj.CRS.from_epsg(4326)
    geoms = list(gdf.geometry.tolist())
    if src_obj != wgs84:
        tr = pyproj.Transformer.from_crs(src_obj, wgs84, always_xy=True)
        geoms = [shapely_transform(tr.transform, g) for g in geoms]
    union_geom = unary_union(geoms)
    if union_geom.is_empty:
        bbox = _transform_bounds_to_wgs84(tuple(gdf.total_bounds), src_crs)
        union_geom = shapely_box(*bbox)
    b = [float(v) for v in union_geom.bounds]
    return {
        "source_kind": "vector",
        "bbox_wgs84": b,
        "geometry_wgs84": union_geom,
    }


def _resolve_raster_aoi(path: Path) -> dict[str, Any]:
    import rasterio
    from shapely.geometry import box as shapely_box

    with rasterio.open(str(path)) as ds:
        b = ds.bounds
        bbox_wgs84 = _transform_bounds_to_wgs84((b.left, b.bottom, b.right, b.top), ds.crs)
    return {
        "source_kind": "raster",
        "bbox_wgs84": bbox_wgs84,
        "geometry_wgs84": shapely_box(*bbox_wgs84),
    }


def _magnus_rh(temp_c: float, dewpoint_c: float) -> float:
    a, b = 17.625, 243.04
    num = math.exp((a * dewpoint_c) / (b + dewpoint_c))
    den = math.exp((a * temp_c) / (b + temp_c))
    return max(0.0, min(100.0, 100.0 * num / max(1e-9, den)))


def _load_weather_table(path: Path) -> tuple[list[dict[str, Any]], tuple[float, float] | None]:
    """Read daily or hourly weather table and normalize to daily CFFWIS rows."""
    import pandas as pd

    ext = path.suffix.lower()
    if ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)

    if df.empty:
        raise RuntimeError(f"{NODE_NAME}: connected Table '{path.name}' is empty.")

    col_map = {str(c).strip().lower(): c for c in df.columns}

    def _pick(*names: str):
        for n in names:
            if n in col_map:
                return col_map[n]
        return None

    date_col = _pick("date", "time", "timestamp", "datetime", "fecha")
    temp_col = _pick("temperature_2m", "temp_c", "temp", "temperature", "tmax", "t_c")
    rh_col = _pick("relative_humidity_2m", "relativehumidity_2m", "rh_pct", "rh", "humidity")
    dew_col = _pick("dewpoint_2m", "dew_point_2m", "dewpoint", "td_c")
    wind_col = _pick("windspeed_10m", "wind_speed_10m", "wind_kmh", "windspeed", "wind")
    rain_col = _pick("precipitation", "rain_mm", "precip_mm", "rain", "prcp")

    if date_col is None or temp_col is None or wind_col is None or rain_col is None:
        raise RuntimeError(
            f"{NODE_NAME}: weather table '{path.name}' must contain date/time, temperature, "
            "wind speed, and precipitation columns."
        )
    if rh_col is None and dew_col is None:
        raise RuntimeError(
            f"{NODE_NAME}: weather table '{path.name}' is missing relative humidity "
            "(add 'relative_humidity_2m' or 'dewpoint_2m' to your query/table)."
        )

    loc_lat_lon: tuple[float, float] | None = None
    loc_json = path.with_name("location_info.json")
    if loc_json.is_file():
        try:
            loc_doc = json.loads(loc_json.read_text(encoding="utf-8"))
            if "latitude" in loc_doc and "longitude" in loc_doc:
                loc_lat_lon = (float(loc_doc["latitude"]), float(loc_doc["longitude"]))
        except Exception:
            loc_lat_lon = None

    by_day: dict[str, list[tuple[int, float, float, float, float]]] = {}
    for _, row in df.iterrows():
        ts_raw = str(row[date_col] or "").strip()
        if not ts_raw:
            continue
        day_str = ts_raw[:10]
        hour = 12
        if len(ts_raw) >= 13 and ts_raw[10] in ("T", " "):
            try:
                hour = int(ts_raw[11:13])
            except ValueError:
                hour = 12
        try:
            t_val = float(row[temp_col])
            w_val = float(row[wind_col])
            r_val = float(row[rain_col])
            if rh_col is not None:
                rh_val = float(row[rh_col])
            else:
                rh_val = _magnus_rh(t_val, float(row[dew_col]))
        except (TypeError, ValueError):
            continue
        if not (
            math.isfinite(t_val)
            and math.isfinite(rh_val)
            and math.isfinite(w_val)
            and math.isfinite(r_val)
        ):
            continue
        by_day.setdefault(day_str, []).append((hour, t_val, rh_val, w_val, r_val))

    daily: list[dict[str, Any]] = []
    for day_str in sorted(by_day):
        entries = by_day[day_str]
        # Prefer local noon (closest to 12:00) for T, RH, Wind; sum 24h precipitation.
        noon = min(entries, key=lambda e: abs(e[0] - 12))
        rain_sum = sum(max(0.0, e[4]) for e in entries)
        daily.append(
            {
                "date": day_str,
                "temp_c": noon[1],
                "rh_pct": noon[2],
                "wind_kmh": noon[3],
                "rain_mm": rain_sum,
            }
        )
    if not daily:
        raise RuntimeError(f"{NODE_NAME}: no valid weather rows parsed from '{path.name}'.")
    return daily, loc_lat_lon


def _parse_openmeteo_hourly_doc(
    doc: dict,
    *,
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    hourly = doc.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    rhs = hourly.get("relative_humidity_2m") or []
    winds = hourly.get("windspeed_10m") or []
    rains = hourly.get("precipitation") or []

    by_day: dict[str, list[tuple[int, float, float, float, float]]] = {}
    for ts, t_v, h_v, w_v, r_v in zip(times, temps, rhs, winds, rains, strict=False):
        if None in (t_v, h_v, w_v, r_v):
            continue
        ts_s = str(ts)
        d_str = ts_s[:10]
        if d_str < start_date or d_str > end_date:
            continue
        try:
            hr = int(ts_s[11:13]) if len(ts_s) >= 13 else 12
        except ValueError:
            hr = 12
        by_day.setdefault(d_str, []).append(
            (hr, float(t_v), float(h_v), float(w_v), float(r_v))
        )

    daily: list[dict[str, Any]] = []
    for d_str in sorted(by_day):
        entries = by_day[d_str]
        noon = min(entries, key=lambda e: abs(e[0] - 12))
        daily.append(
            {
                "date": d_str,
                "temp_c": noon[1],
                "rh_pct": noon[2],
                "wind_kmh": noon[3],
                "rain_mm": sum(max(0.0, e[4]) for e in entries),
            }
        )
    return daily


def _openmeteo_request_json(url: str) -> Any:
    """Execute an Open-Meteo GET request with 429 rate-limit backoff."""
    import time

    last_exc: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": "LynceusScan-FWI"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(
                    resp.read().decode(resp.headers.get_content_charset() or "utf-8")
                )
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 and attempt < 3:
                time.sleep(1.5 * (2**attempt))
                continue
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            break
    raise RuntimeError(
        f"{NODE_NAME}: failed to download Open-Meteo weather ({last_exc}). "
        "Check network/proxy settings or connect an offline weather Table."
    ) from last_exc


def _fetch_openmeteo_daily_batch(
    coords_lat_lon: list[tuple[float, float]],
    *,
    start_date: str,
    end_date: str,
) -> list[list[dict[str, Any]]]:
    """Fetch multiple coordinates in batched Open-Meteo requests (avoids HTTP 429)."""
    if not coords_lat_lon:
        return []
    today = dt.date.today()
    ed = dt.date.fromisoformat(end_date)
    sd = dt.date.fromisoformat(start_date)
    use_archive = ed < (today - dt.timedelta(days=2))
    endpoint = _ARCHIVE_URL if use_archive else _FORECAST_URL

    results: list[list[dict[str, Any]]] = []
    batch_size = 25
    for idx in range(0, len(coords_lat_lon), batch_size):
        chunk = coords_lat_lon[idx : idx + batch_size]
        params: dict[str, Any] = {
            "latitude": ",".join(f"{float(la):.5f}" for la, _lo in chunk),
            "longitude": ",".join(f"{float(lo):.5f}" for _la, lo in chunk),
            "hourly": "temperature_2m,relative_humidity_2m,windspeed_10m,precipitation",
            "timezone": "auto",
        }
        if use_archive:
            params["start_date"] = start_date
            params["end_date"] = end_date
        else:
            params["past_days"] = max(1, min(92, (today - sd).days + 1))
            params["forecast_days"] = 3

        url = f"{endpoint}?{urllib.parse.urlencode(params)}"
        payload = _openmeteo_request_json(url)
        docs = payload if isinstance(payload, list) else [payload]
        for doc in docs:
            daily = _parse_openmeteo_hourly_doc(doc, start_date=start_date, end_date=end_date)
            if not daily:
                raise RuntimeError(
                    f"{NODE_NAME}: Open-Meteo returned no weather observations for {start_date}..{end_date}."
                )
            results.append(daily)
    return results


def _fetch_openmeteo_daily(
    lat: float,
    lon: float,
    *,
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    """Fetch hourly weather from Open-Meteo (proxy-aware) and aggregate to CFFWIS daily."""
    return _fetch_openmeteo_daily_batch(
        [(lat, lon)], start_date=start_date, end_date=end_date
    )[0]


def _auto_spatial_grid_n(bbox_wgs84: list[float], requested: int) -> int:
    """Resolve ``0 = Auto`` into a grid size proportional to AOI extent."""
    if requested > 0:
        return max(1, min(8, int(requested)))
    span = max(
        abs(float(bbox_wgs84[2]) - float(bbox_wgs84[0])),
        abs(float(bbox_wgs84[3]) - float(bbox_wgs84[1])),
    )
    if span < 0.25:
        return 1
    if span < 2.0:
        return 3
    if span < 8.0:
        return 5
    return 7


def _extract_summary_value(series: list[dict[str, Any]], stat: str, key: str = "fwi") -> float:
    if not series:
        return 0.0
    if stat == "peak":
        return float(max(r[key] for r in series))
    if stat == "mean":
        return float(sum(r[key] for r in series) / len(series))
    return float(series[-1][key])


def barrier_fire_weather_index(ctx: dict) -> dict:
    """Compute FWI table, EFFIS-styled GeoTIFF raster, and GeoPackage summary."""
    import geopandas as gpd
    import pyogrio
    import pyproj
    from affine import Affine
    from rasterio.features import rasterize
    from shapely.geometry import box as shapely_box
    from shapely.ops import transform as shapely_transform

    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_for_file, generate_qml
    from lynceus.processing.raster_io import _open_tiled_output

    raw_target = str(ctx.get("target_date") or "").strip()
    end_d = dt.date.fromisoformat(raw_target) if raw_target else dt.date.today()
    spinup = max(7, int(ctx.get("spinup_days", 60) or 60))
    start_d = end_d - dt.timedelta(days=spinup - 1)
    start_str = start_d.isoformat()
    end_str = end_d.isoformat()

    summary_stat = str(ctx.get("summary_stat", "latest") or "latest").strip().lower()
    req_spatial = int(ctx.get("spatial_samples", 0) or 0)
    res_m = max(10.0, float(ctx.get("resolution_m", 250.0) or 250.0))
    ffmc_0 = float(ctx.get("ffmc_init", 85.0) or 85.0)
    dmc_0 = float(ctx.get("dmc_init", 6.0) or 6.0)
    dc_0 = float(ctx.get("dc_init", 15.0) or 15.0)

    candidates: list[str] = []
    for key in (
        "in0_path",
        "data_path",
        "table_path",
        "vector_path",
        "raster_path",
        "imagery_path",
        "point_cloud_path",
        "point_cloud_dir",
    ):
        val = ctx.get(key)
        if isinstance(val, str) and val and val not in candidates:
            candidates.append(val)
    for src in ctx.get("provenance", {}).get("sources", []) or []:
        f = src.get("file") if isinstance(src, dict) else None
        if isinstance(f, str) and f and f not in candidates:
            candidates.append(f)

    in_type = str(ctx.get("in0_type") or "").strip().lower()
    fallback_crs = ctx.get("crs")
    aoi_info: dict[str, Any] | None = None
    table_daily: list[dict[str, Any]] | None = None
    table_lat_lon: tuple[float, float] | None = None

    for cand in candidates:
        p = Path(cand)
        if not p.exists():
            continue
        ext = p.suffix.lower()
        if p.is_dir() or ext in _PC_EXTS or "point" in in_type:
            aoi_info = _resolve_point_cloud_aoi(p, fallback_crs=fallback_crs)
            break
        if ext in _TABLE_EXTS or in_type == "table":
            table_daily, table_lat_lon = _load_weather_table(p)
            break
        if ext in _VECTOR_EXTS or in_type == "vector":
            aoi_info = _resolve_vector_aoi(p)
            break
        if ext in _RASTER_EXTS or in_type in ("raster", "imagery"):
            aoi_info = _resolve_raster_aoi(p)
            break

    if aoi_info is None:
        if table_lat_lon is not None:
            lat_c, lon_c = table_lat_lon
        else:
            lat_c = float(ctx.get("latitude", 0.0) or 0.0)
            lon_c = float(ctx.get("longitude", 0.0) or 0.0)
        pad = 0.05
        bbox = [lon_c - pad, lat_c - pad, lon_c + pad, lat_c + pad]
        aoi_info = {
            "source_kind": "table" if table_daily is not None else "manual",
            "bbox_wgs84": bbox,
            "geometry_wgs84": shapely_box(*bbox),
        }

    bbox_wgs84 = aoi_info["bbox_wgs84"]
    center_lon = 0.5 * (bbox_wgs84[0] + bbox_wgs84[2])
    center_lat = 0.5 * (bbox_wgs84[1] + bbox_wgs84[3])
    spatial_n = _auto_spatial_grid_n(bbox_wgs84, req_spatial)

    fetcher = ctx.get("_weather_fetcher") or _fetch_openmeteo_daily
    if table_daily is not None:
        center_series = compute_fwi_series(
            table_daily,
            lat=center_lat,
            ffmc_init=ffmc_0,
            dmc_init=dmc_0,
            dc_init=dc_0,
        )
        sample_grid: list[tuple[float, float, float]] = [
            (center_lon, center_lat, _extract_summary_value(center_series, summary_stat))
        ]
    else:
        if spatial_n > 1 and (bbox_wgs84[2] - bbox_wgs84[0] > 0.05 or bbox_wgs84[3] - bbox_wgs84[1] > 0.05):
            from concurrent.futures import ThreadPoolExecutor
            from shapely.geometry import Point as ShapelyPoint

            lons = np.linspace(bbox_wgs84[0], bbox_wgs84[2], spatial_n)
            lats = np.linspace(bbox_wgs84[1], bbox_wgs84[3], spatial_n)
            step_deg = max(
                (bbox_wgs84[2] - bbox_wgs84[0]) / max(1, spatial_n - 1),
                (bbox_wgs84[3] - bbox_wgs84[1]) / max(1, spatial_n - 1),
            )
            aoi_buf = aoi_info["geometry_wgs84"].buffer(step_deg * 0.55)
            pts_wgs84: list[tuple[float, float]] = []
            for la in lats:
                for lo in lons:
                    if aoi_buf.contains(ShapelyPoint(float(lo), float(la))):
                        pts_wgs84.append((float(lo), float(la)))
            if not pts_wgs84:
                pts_wgs84 = [(center_lon, center_lat)]

            if fetcher is _fetch_openmeteo_daily:
                daily_list = _fetch_openmeteo_daily_batch(
                    [(la, lo) for lo, la in pts_wgs84],
                    start_date=start_str,
                    end_date=end_str,
                )
                evaluated = []
                for (lo, la), d_rows in zip(pts_wgs84, daily_list, strict=True):
                    s_rows = compute_fwi_series(
                        d_rows,
                        lat=la,
                        ffmc_init=ffmc_0,
                        dmc_init=dmc_0,
                        dc_init=dc_0,
                    )
                    evaluated.append(
                        (lo, la, _extract_summary_value(s_rows, summary_stat), s_rows)
                    )
            else:
                def _eval_pt(pt: tuple[float, float]) -> tuple[float, float, float, list[dict[str, Any]]]:
                    lo, la = pt
                    d_rows = fetcher(la, lo, start_date=start_str, end_date=end_str)
                    s_rows = compute_fwi_series(
                        d_rows,
                        lat=la,
                        ffmc_init=ffmc_0,
                        dmc_init=dmc_0,
                        dc_init=dc_0,
                    )
                    return lo, la, _extract_summary_value(s_rows, summary_stat), s_rows

                with ThreadPoolExecutor(max_workers=min(4, len(pts_wgs84))) as pool:
                    evaluated = list(pool.map(_eval_pt, pts_wgs84))
            sample_grid = [(lo, la, val) for lo, la, val, _s in evaluated]
            # Pick representative center series closest to centroid for CSV/summary.
            best = min(
                evaluated,
                key=lambda item: (item[0] - center_lon) ** 2 + (item[1] - center_lat) ** 2,
            )
            center_series = best[3]
        else:
            center_daily = fetcher(center_lat, center_lon, start_date=start_str, end_date=end_str)
            center_series = compute_fwi_series(
                center_daily,
                lat=center_lat,
                ffmc_init=ffmc_0,
                dmc_init=dmc_0,
                dc_init=dc_0,
            )
            sample_grid = [
                (center_lon, center_lat, _extract_summary_value(center_series, summary_stat))
            ]

    # 1. Write CSV Time Series
    out_csv = Path(scoped_file(ctx, "fwi_timeseries.csv"))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_name("fwi_timeseries.tmp.csv")
    fieldnames = [
        "date",
        "temp_c",
        "rh_pct",
        "wind_kmh",
        "rain_mm",
        "ffmc",
        "dmc",
        "dc",
        "isi",
        "bui",
        "fwi",
        "danger_class",
    ]
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(center_series)
    tmp_csv.replace(out_csv)

    # 2. Write Georeferenced FWI Map GeoTIFF
    target_crs = _auto_metric_crs(bbox_wgs84)
    wgs84_crs = pyproj.CRS.from_epsg(4326)
    dst_crs = pyproj.CRS.from_user_input(target_crs)
    tr_to_dst = pyproj.Transformer.from_crs(wgs84_crs, dst_crs, always_xy=True)
    geom_dst = shapely_transform(tr_to_dst.transform, aoi_info["geometry_wgs84"])
    west, south, east, north = (float(v) for v in geom_dst.bounds)

    max_dim = 1024
    span_x = max(100.0, east - west)
    span_y = max(100.0, north - south)
    eff_res = max(res_m, span_x / max_dim, span_y / max_dim)
    width = max(16, int(math.ceil(span_x / eff_res)))
    height = max(16, int(math.ceil(span_y / eff_res)))
    transform = Affine.translation(west, north) * Affine.scale(eff_res, -eff_res)

    mask = rasterize(
        [(geom_dst, 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    if len(sample_grid) == 1:
        fwi_grid = np.full((height, width), float(sample_grid[0][2]), dtype=np.float32)
    else:
        xs_dst, ys_dst = tr_to_dst.transform(
            [p[0] for p in sample_grid],
            [p[1] for p in sample_grid],
        )
        vals = np.array([p[2] for p in sample_grid], dtype=np.float64)
        gx = west + (np.arange(width, dtype=np.float64) + 0.5) * eff_res
        gy = north - (np.arange(height, dtype=np.float64) + 0.5) * eff_res
        xx, yy = np.meshgrid(gx, gy)
        w_sum = np.zeros_like(xx, dtype=np.float64)
        v_sum = np.zeros_like(xx, dtype=np.float64)
        for sx, sy, sv in zip(xs_dst, ys_dst, vals, strict=True):
            d2 = (xx - sx) ** 2 + (yy - sy) ** 2 + 1.0
            w = 1.0 / d2
            w_sum += w
            v_sum += w * sv
        fwi_grid = (v_sum / np.maximum(w_sum, 1e-12)).astype(np.float32)

    nodata_val = -9999.0
    fwi_grid = np.where(mask == 1, fwi_grid, np.float32(nodata_val))

    out_tif = Path(scoped_file(ctx, "fwi_map.tif"))
    tmp_tif = out_tif.with_name("fwi_map.tmp.tif")
    with _open_tiled_output(
        tmp_tif,
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs=target_crs,
        transform=transform,
        nodata=nodata_val,
    ) as dst:
        dst.write(fwi_grid, 1)
    tmp_tif.replace(out_tif)
    generate_qml(str(out_tif), ramp_key="fwi")

    # 3. Write GeoPackage Summary Vector
    latest_row = center_series[-1]
    peak_row = max(center_series, key=lambda r: r["fwi"])
    summary_val = _extract_summary_value(center_series, summary_stat)
    out_gpkg = Path(scoped_file(ctx, "fwi_summary.gpkg"))
    tmp_gpkg = out_gpkg.with_name("fwi_summary.tmp.gpkg")
    gdf = gpd.GeoDataFrame(
        [
            {
                "label": f"FWI {summary_val:.1f} ({fwi_danger_class(summary_val)})",
                "source_kind": aoi_info["source_kind"],
                "date": latest_row["date"],
                "fwi": round(summary_val, 2),
                "danger_class": fwi_danger_class(summary_val),
                "latest_fwi": latest_row["fwi"],
                "peak_fwi": peak_row["fwi"],
                "peak_date": peak_row["date"],
                "ffmc": latest_row["ffmc"],
                "dmc": latest_row["dmc"],
                "dc": latest_row["dc"],
                "isi": latest_row["isi"],
                "bui": latest_row["bui"],
                "temp_c": latest_row["temp_c"],
                "rh_pct": latest_row["rh_pct"],
                "wind_kmh": latest_row["wind_kmh"],
                "rain_mm": latest_row["rain_mm"],
                "geometry": geom_dst,
            }
        ],
        crs=target_crs,
    )
    pyogrio.write_dataframe(gdf, str(tmp_gpkg), driver="GPKG", layer="fwi_summary")
    tmp_gpkg.replace(out_gpkg)
    generate_for_file(str(out_gpkg))

    prov_csv = provenance.build_provenance(ctx, "fwi_timeseries.csv")
    extra = {
        "source_kind": aoi_info["source_kind"],
        "centroid_lat": round(center_lat, 5),
        "centroid_lon": round(center_lon, 5),
        "date_range": f"{center_series[0]['date']}..{center_series[-1]['date']}",
        "latest_fwi": latest_row["fwi"],
        "danger_class": latest_row["danger_class"],
    }
    provenance.write_sidecar(out_csv, prov_csv, extra)
    provenance.write_sidecar(out_tif, provenance.build_provenance(ctx, "fwi_map.tif"), extra)
    provenance.write_sidecar(out_gpkg, provenance.build_provenance(ctx, "fwi_summary.gpkg"), extra)

    return {
        "file": str(out_csv),
        "table": str(out_csv),
        "raster": str(out_tif),
        "vector": str(out_gpkg),
        "kind": "Table",
        "node": NODE_ID,
        "latest_fwi": latest_row["fwi"],
        "danger_class": latest_row["danger_class"],
    }
