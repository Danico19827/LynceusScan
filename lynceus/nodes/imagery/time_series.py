# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Satellite Time Series & Phenology (periodic STAC index cubes per plot)."""

from __future__ import annotations

import csv
from datetime import date, timedelta
import math
from pathlib import Path
import tempfile

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.imagery.time_series"
NODE_NAME = "Satellite Time Series"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Satellite Time Series</b> -- Multi-Date Phenology &amp; Seasonal Composite<br><br>"
    "Queries a STAC satellite catalog across periodic date windows "
    "(<code>step_days</code>) for each polygon in an AOI/Plots layer, computes "
    "<code>NDVI</code>, <code>NDRE</code>, or <code>NDMI</code> per window, and "
    "exports both a temporal + phenological CSV (<code>peak_value</code>, "
    "<code>peak_date</code>, <code>auc_integral</code>, <code>trend_slope</code>) "
    "and a seasonal peak/mean composite raster.<br><br>"
    "<b>How it works:</b> Reuses LynceusScan's cloud-masked STAC/COG fetcher for "
    "each periodic window, extracts per-plot zonal statistics across dates, and "
    "integrates the seasonal growth curve.<br><br>"
    "<b>Tips:</b> Use 15-day windows with <b>NDVI</b> or <b>NDRE</b> across a crop "
    "campaign to compare peak vigor, biomass integral (AUC), and senescence slope."
)

INPUTS = (PortDef(PortType.VECTOR, name="AOI / Plots"),)
OUTPUTS = (PortType.TABLE, PortType.RASTER)

PROCESSING_SPECS = {
    "barrier_task": "barrier_satellite_time_series",
    "requires_network": True,
    "input_ports": ("vector",),
    "output_ports": ("table", "raster"),
    "output_files": {
        "table": "time_series.csv",
        "raster": "time_series_composite.tif",
    },
    "output_port": "table",
    "output_globs": (
        "time_series.csv",
        "time_series_phenology.csv",
        "time_series_composite.tif",
    ),
    "qml": {"time_series_composite.tif": {"self_styled": True}},
    "memory_factor": 3.0,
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
            "description": "STAC catalog endpoint queried for each periodic date window.",
            "impact": "Both public catalogs work without API keys.",
            "group": "Source",
        },
        "custom_stac_url": {
            "type": "str",
            "default": "",
            "label": "Custom STAC API URL",
            "description": "Root URL of your private or institutional STAC API server.",
            "impact": "Used only when Custom STAC API server is selected.",
            "group": "Source",
            "visible_when": {"provider": "custom_stac"},
        },
        "collection": {
            "type": "str",
            "default": "sentinel-2-l2a",
            "label": "Satellite collection",
            "options": [
                ("Sentinel-2 L2A (10 m)", "sentinel-2-l2a"),
                ("HLS Sentinel-2 (30 m)", "hls2-s30"),
                ("HLS Landsat (30 m)", "hls2-l30"),
                ("Landsat C2 L2 (30 m)", "landsat-c2-l2"),
            ],
            "description": "Satellite mission queried across the campaign.",
            "impact": "Sentinel-2 L2A supports NDVI, NDRE, and NDMI at 10 m.",
            "group": "Source",
        },
        "start_date": {
            "type": "str",
            "default": "2025-01-01",
            "label": "Start date (YYYY-MM-DD)",
            "description": "First UTC date of the seasonal time series.",
            "impact": "Defines the start of the first periodic sampling window.",
            "group": "Temporal",
        },
        "end_date": {
            "type": "str",
            "default": "2025-06-30",
            "label": "End date (YYYY-MM-DD)",
            "description": "Final UTC date of the seasonal time series.",
            "impact": "Windows stop once end_date is reached.",
            "group": "Temporal",
        },
        "step_days": {
            "type": "int",
            "default": 15,
            "minimum": 1,
            "maximum": 180,
            "label": "Window step (days)",
            "description": "Number of days per temporal composite window.",
            "impact": "10-20 days balances temporal resolution against cloud-free coverage.",
            "group": "Temporal",
        },
        "index": {
            "type": "str",
            "default": "ndvi",
            "label": "Spectral index",
            "options": [
                ("NDVI -- Plant Vigor (NIR / Red)", "ndvi"),
                ("NDRE -- Chlorophyll (NIR / Red Edge)", "ndre"),
                ("NDMI -- Canopy Moisture (NIR / SWIR-1)", "ndmi"),
            ],
            "option_hints": {
                "ndvi": "Standard crop vigor and biomass trajectory (-1 to 1).",
                "ndre": "Tracks chlorophyll and nitrogen in dense canopies without saturating.",
                "ndmi": "Monitors water stress and irrigation status across the season.",
            },
            "description": "Vegetation or moisture index computed for every time window.",
            "impact": "Selects required satellite bands and QGIS color scale automatically.",
            "group": "Index",
        },
        "composite_stat": {
            "type": "str",
            "default": "peak",
            "label": "Output raster composite",
            "options": [
                ("Seasonal Peak (pixel-wise max)", "peak"),
                ("Seasonal Mean (pixel-wise average)", "mean"),
            ],
            "description": "Aggregation used to build time_series_composite.tif across valid dates.",
            "impact": "Peak maps maximum seasonal biomass; Mean captures average campaign performance.",
            "group": "Output",
        },
        "max_cloud_cover": {
            "type": "float",
            "default": 30.0,
            "minimum": 0.0,
            "maximum": 100.0,
            "label": "Maximum cloud cover (%)",
            "description": "Reject scenes exceeding this cloud cover percentage inside each window.",
            "impact": "Raise to 40-60% in cloudy regions to avoid missing windows.",
            "group": "Query",
        },
        "resolution_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1000.0,
            "label": "Target pixel size (m, 0 = native)",
            "description": "Ground pixel size in meters (0 uses mission native resolution).",
            "impact": "Coarser pixel sizes speed up regional multi-date queries.",
            "group": "Query",
        },
        "id_field": {
            "type": "str",
            "default": "",
            "label": "Plot ID attribute field (optional)",
            "description": "Column from AOI/Plots identifying each polygon (blank uses 1-based index).",
            "impact": "Appears in the plot_id column of time_series.csv.",
            "group": "Output",
        },
        "use_cache": {
            "type": "bool",
            "default": True,
            "label": "Reuse local STAC cache",
            "description": "Cache per-window satellite downloads locally for faster offline re-runs.",
            "impact": "Keep enabled to avoid re-downloading identical windows.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}

_INDEX_BAND_PAIR: dict[str, tuple[str, str]] = {
    "ndvi": ("nir", "red"),
    "ndre": ("nir", "rededge"),
    "ndmi": ("nir", "swir16"),
}

_INDEX_PRESET: dict[str, str] = {
    "ndvi": "rgb_nir",
    "ndre": "vegetation_full",
    "ndmi": "vegetation_full",
}


def build_date_windows(start_str: str, end_str: str, step_days: int) -> list[tuple[str, str, str]]:
    """Split ``[start_str, end_str]`` into inclusive ``(w_start, w_end, mid_date)`` windows."""
    if step_days < 1:
        raise RuntimeError("Satellite Time Series: step_days must be >= 1")
    try:
        d0 = date.fromisoformat(str(start_str).strip())
        d1 = date.fromisoformat(str(end_str).strip())
    except ValueError as exc:
        raise RuntimeError(
            f"Satellite Time Series: invalid ISO date range ({start_str!r} .. {end_str!r})"
        ) from exc
    if d1 < d0:
        raise RuntimeError("Satellite Time Series: end_date must be >= start_date")

    windows: list[tuple[str, str, str]] = []
    cur = d0
    while cur <= d1:
        w_end = min(d1, cur + timedelta(days=step_days - 1))
        mid = cur + timedelta(days=(w_end - cur).days // 2)
        windows.append((cur.isoformat(), w_end.isoformat(), mid.isoformat()))
        cur = w_end + timedelta(days=1)
    return windows


def fetch_window_imagery(window_ctx: dict, out_tif: Path) -> dict | None:
    """Default per-window fetcher delegating to ``lynceus.processing.imagery``."""
    from lynceus.processing.imagery import fetch_stac_imagery

    try:
        return fetch_stac_imagery(window_ctx, out_path=out_tif, metadata=None)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "no scenes matched" in msg:
            return None
        raise


def _compute_index_array(raster_path: Path, index_name: str):
    """Read required bands from a window raster and return ``(idx_arr, valid, transform, crs)``."""
    import numpy as np
    import rasterio

    from lynceus.processing.imagery import (
        IMAGERY_NODATA,
        band_map_for_raster,
        band_scale_offsets,
    )

    band_a_name, band_b_name = _INDEX_BAND_PAIR[index_name]
    bmap = band_map_for_raster(raster_path)
    idx_a = bmap.get(band_a_name)
    idx_b = bmap.get(band_b_name)
    if idx_a is None or idx_b is None:
        raise RuntimeError(
            f"Satellite Time Series: raster {raster_path.name} missing bands "
            f"{band_a_name!r}/{band_b_name!r} for {index_name.upper()} (found: {sorted(bmap)})"
        )

    scale_offsets = band_scale_offsets(raster_path, [idx_a, idx_b])
    with rasterio.open(str(raster_path)) as src:
        raw_a = src.read(idx_a).astype(np.float64)
        raw_b = src.read(idx_b).astype(np.float64)
        src_nd = float(src.nodata) if src.nodata is not None else None
        transform = src.transform
        crs = src.crs

    valid = np.isfinite(raw_a) & np.isfinite(raw_b)
    valid &= (raw_a != IMAGERY_NODATA) & (raw_b != IMAGERY_NODATA)
    if src_nd is not None and math.isfinite(src_nd):
        valid &= (raw_a != src_nd) & (raw_b != src_nd)

    sc_a, off_a = scale_offsets[0]
    sc_b, off_b = scale_offsets[1]
    a_val = raw_a * sc_a + off_a
    b_val = raw_b * sc_b + off_b

    denom = a_val + b_val
    valid &= np.abs(denom) > 1e-12
    idx_arr = np.full(raw_a.shape, np.nan, dtype=np.float64)
    if valid.any():
        idx_arr[valid] = np.clip((a_val[valid] - b_val[valid]) / denom[valid], -1.0, 1.0)
    return idx_arr, valid, transform, crs


def compute_phenology_metrics(
    dates_iso: list[str], values: list[float]
) -> dict[str, object]:
    """Compute ``peak_value``, ``peak_date``, ``auc_integral``, and ``trend_slope``."""
    import numpy as np

    pts = [
        (date.fromisoformat(ds), ds, float(v))
        for ds, v in zip(dates_iso, values, strict=True)
        if math.isfinite(v)
    ]
    if not pts:
        return {
            "n_obs": 0,
            "peak_value": float("nan"),
            "peak_date": "",
            "min_value": float("nan"),
            "mean_value": float("nan"),
            "auc_integral": float("nan"),
            "trend_slope": float("nan"),
        }

    pts.sort(key=lambda item: item[0])
    d0 = pts[0][0]
    t_days = np.array([(p[0] - d0).days for p in pts], dtype=np.float64)
    vals = np.array([p[2] for p in pts], dtype=np.float64)

    peak_i = int(np.argmax(vals))
    peak_val = float(vals[peak_i])
    peak_dt = pts[peak_i][1]

    if vals.size >= 2:
        auc = float(np.trapezoid(vals, t_days))
        t_mean = float(np.mean(t_days))
        v_mean = float(np.mean(vals))
        dt_c = t_days - t_mean
        denom = float(np.dot(dt_c, dt_c))
        slope = float(np.dot(dt_c, vals - v_mean) / denom) if denom > 1e-12 else 0.0
    else:
        auc = 0.0
        slope = 0.0

    return {
        "n_obs": int(vals.size),
        "peak_value": peak_val,
        "peak_date": peak_dt,
        "min_value": float(np.min(vals)),
        "mean_value": float(np.mean(vals)),
        "auc_integral": auc,
        "trend_slope": slope,
    }


def barrier_satellite_time_series(ctx: dict) -> dict:
    """Build multi-date satellite index time series, phenology CSV, and composite GeoTIFF."""
    import numpy as np
    import pyogrio
    import pyproj
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.warp import reproject

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.imagery import IMAGERY_NODATA
    from lynceus.processing.qml_style import generate_qml
    from lynceus.processing.raster_io import write_geotiff

    vec_raw = str(ctx.get("vector_path") or ctx.get("in0_path") or "").strip()
    if not vec_raw:
        raise RuntimeError(
            "Satellite Time Series requires an AOI / Plots vector layer wired to its input"
        )
    vec_path = Path(vec_raw)
    if not vec_path.is_file():
        raise RuntimeError(f"Satellite Time Series: vector file not found: {vec_raw}")

    gdf = pyogrio.read_dataframe(str(vec_path))
    gdf = gdf.loc[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        raise RuntimeError("Satellite Time Series: AOI / Plots layer contains 0 valid geometries")

    index_name = str(ctx.get("index", "ndvi") or "ndvi").strip().lower()
    if index_name not in _INDEX_BAND_PAIR:
        raise RuntimeError(
            f"Satellite Time Series: unsupported index {index_name!r} (expected ndvi/ndre/ndmi)"
        )
    composite_stat = str(ctx.get("composite_stat", "peak") or "peak").strip().lower()
    if composite_stat not in {"peak", "mean"}:
        raise RuntimeError(
            f"Satellite Time Series: unsupported composite_stat {composite_stat!r}"
        )

    start_date = str(ctx.get("start_date", "2025-01-01") or "2025-01-01").strip()
    end_date = str(ctx.get("end_date", "2025-06-30") or "2025-06-30").strip()
    step_days = int(ctx.get("step_days", 15) or 15)
    windows = build_date_windows(start_date, end_date, step_days)

    id_field = str(ctx.get("id_field", "") or "").strip()
    if id_field and id_field not in gdf.columns:
        raise RuntimeError(
            f"Satellite Time Series: id_field {id_field!r} not found in AOI attributes"
        )

    plot_ids: list[str] = []
    for idx_i, (_, row) in enumerate(gdf.iterrows(), start=1):
        if id_field and row[id_field] is not None:
            plot_ids.append(str(row[id_field]))
        else:
            plot_ids.append(f"plot_{idx_i}")

    fetcher = ctx.get("_window_fetcher") or fetch_window_imagery
    warnings: list[str] = []

    ref_shape: tuple[int, int] | None = None
    ref_transform = None
    ref_crs = None
    plot_masks: list[np.ndarray] = []

    comp_max: np.ndarray | None = None
    comp_sum: np.ndarray | None = None
    comp_cnt: np.ndarray | None = None

    observations: list[dict] = []
    series_by_plot: dict[str, tuple[list[str], list[float]]] = {
        pid: ([], []) for pid in plot_ids
    }
    valid_windows = 0

    with tempfile.TemporaryDirectory(prefix="lynceus_ts_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for w_idx, (w_start, w_end, w_mid) in enumerate(windows):
            win_tif = tmp_root / f"win_{w_idx:03d}.tif"
            win_ctx = {
                "vector_path": str(vec_path),
                "provider": str(ctx.get("provider", "earth_search") or "earth_search"),
                "custom_stac_url": str(ctx.get("custom_stac_url", "") or ""),
                "collection": str(ctx.get("collection", "sentinel-2-l2a") or "sentinel-2-l2a"),
                "date_start": w_start,
                "date_end": w_end,
                "max_cloud_cover": float(
                    ctx.get("max_cloud_cover", 30.0)
                    if ctx.get("max_cloud_cover") is not None
                    else 30.0
                ),
                "compositing": "median_composite",
                "max_scenes": 5,
                "band_preset": _INDEX_PRESET[index_name],
                "resolution_m": float(ctx.get("resolution_m", 0.0) or 0.0),
                "clip_to_aoi": True,
                "calibrate_reflectance": True,
                "use_cache": bool(ctx.get("use_cache", True)),
            }
            if ctx.get("_stac_cache_dir"):
                win_ctx["_stac_cache_dir"] = ctx["_stac_cache_dir"]

            fetched = fetcher(win_ctx, win_tif)
            if not fetched:
                warnings.append(f"Window {w_start}..{w_end}: no clear scenes found; skipped.")
                continue

            fetched_path = Path(str(fetched.get("file") or win_tif))
            if not fetched_path.is_file():
                warnings.append(f"Window {w_start}..{w_end}: fetched raster missing; skipped.")
                continue

            idx_arr, valid_px, win_tr, win_crs = _compute_index_array(fetched_path, index_name)
            if ref_shape is None:
                ref_shape = idx_arr.shape
                ref_transform = win_tr
                ref_crs = win_crs
                comp_max = np.full(ref_shape, -np.inf, dtype=np.float64)
                comp_sum = np.zeros(ref_shape, dtype=np.float64)
                comp_cnt = np.zeros(ref_shape, dtype=np.int32)

                if ref_crs is not None and gdf.crs is not None:
                    r_crs = pyproj.CRS.from_user_input(ref_crs)
                    v_crs = pyproj.CRS.from_user_input(gdf.crs)
                    sample_gdf = gdf.to_crs(r_crs) if r_crs != v_crs else gdf
                else:
                    sample_gdf = gdf

                plot_masks = [
                    geometry_mask(
                        [geom],
                        out_shape=ref_shape,
                        transform=ref_transform,
                        invert=True,
                        all_touched=False,
                    )
                    for geom in sample_gdf.geometry.tolist()
                ]
            elif (
                idx_arr.shape != ref_shape
                or win_crs != ref_crs
                or not win_tr.almost_equals(ref_transform, precision=1e-6)
            ):
                aligned = np.full(ref_shape, np.nan, dtype=np.float64)
                reproject(
                    source=idx_arr,
                    destination=aligned,
                    src_transform=win_tr,
                    src_crs=win_crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                idx_arr = aligned
                valid_px = np.isfinite(idx_arr)

            if not valid_px.any():
                warnings.append(f"Window {w_start}..{w_end}: no valid index pixels.")
                continue

            valid_windows += 1
            assert comp_max is not None and comp_sum is not None and comp_cnt is not None
            comp_max[valid_px] = np.maximum(comp_max[valid_px], idx_arr[valid_px])
            comp_sum[valid_px] += idx_arr[valid_px]
            comp_cnt[valid_px] += 1

            for pid, pmask in zip(plot_ids, plot_masks, strict=True):
                sel = pmask & valid_px
                cnt = int(sel.sum())
                if cnt > 0:
                    vals = idx_arr[sel]
                    p_mean = float(np.mean(vals))
                    p_std = float(np.std(vals, ddof=0))
                    p_min = float(np.min(vals))
                    p_max = float(np.max(vals))
                    series_by_plot[pid][0].append(w_mid)
                    series_by_plot[pid][1].append(p_mean)
                else:
                    p_mean = float("nan")
                    p_std = float("nan")
                    p_min = float("nan")
                    p_max = float("nan")
                observations.append(
                    {
                        "plot_id": pid,
                        "window_start": w_start,
                        "window_end": w_end,
                        "date": w_mid,
                        "index": index_name,
                        "mean": p_mean,
                        "std": p_std,
                        "min": p_min,
                        "max": p_max,
                        "valid_pixels": cnt,
                    }
                )

    if valid_windows == 0 or ref_shape is None or ref_transform is None:
        raise RuntimeError(
            f"Satellite Time Series: no valid scenes found across {len(windows)} window(s) "
            f"between {start_date} and {end_date}"
        )

    phenology_by_plot: dict[str, dict[str, object]] = {
        pid: compute_phenology_metrics(ds, vs)
        for pid, (ds, vs) in series_by_plot.items()
    }

    assert comp_max is not None and comp_sum is not None and comp_cnt is not None
    comp_arr = np.full(ref_shape, IMAGERY_NODATA, dtype=np.float32)
    has_comp = comp_cnt > 0
    if composite_stat == "peak":
        comp_arr[has_comp] = comp_max[has_comp].astype(np.float32)
    else:
        comp_arr[has_comp] = (comp_sum[has_comp] / comp_cnt[has_comp]).astype(np.float32)

    out_csv = Path(scoped_file(ctx, "time_series.csv"))
    out_pheno = Path(scoped_file(ctx, "time_series_phenology.csv"))
    out_tif = Path(scoped_file(ctx, "time_series_composite.tif"))
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(val: object) -> str:
        if isinstance(val, float):
            return f"{val:.6f}" if math.isfinite(val) else ""
        return str(val)

    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "plot_id",
                    "window_start",
                    "window_end",
                    "date",
                    "index",
                    "mean",
                    "std",
                    "min",
                    "max",
                    "valid_pixels",
                    "peak_value",
                    "peak_date",
                    "auc_integral",
                    "trend_slope",
                ]
            )
            for obs in observations:
                ph = phenology_by_plot[obs["plot_id"]]
                writer.writerow(
                    [
                        obs["plot_id"],
                        obs["window_start"],
                        obs["window_end"],
                        obs["date"],
                        obs["index"],
                        _fmt(obs["mean"]),
                        _fmt(obs["std"]),
                        _fmt(obs["min"]),
                        _fmt(obs["max"]),
                        obs["valid_pixels"],
                        _fmt(ph["peak_value"]),
                        ph["peak_date"],
                        _fmt(ph["auc_integral"]),
                        _fmt(ph["trend_slope"]),
                    ]
                )
        tmp_csv.replace(out_csv)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    tmp_pheno = out_pheno.with_name(out_pheno.name + ".tmp")
    try:
        with tmp_pheno.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "plot_id",
                    "index",
                    "n_obs",
                    "peak_value",
                    "peak_date",
                    "min_value",
                    "mean_value",
                    "auc_integral",
                    "trend_slope",
                ]
            )
            for pid in plot_ids:
                ph = phenology_by_plot[pid]
                writer.writerow(
                    [
                        pid,
                        index_name,
                        ph["n_obs"],
                        _fmt(ph["peak_value"]),
                        ph["peak_date"],
                        _fmt(ph["min_value"]),
                        _fmt(ph["mean_value"]),
                        _fmt(ph["auc_integral"]),
                        _fmt(ph["trend_slope"]),
                    ]
                )
        tmp_pheno.replace(out_pheno)
    finally:
        if tmp_pheno.exists():
            tmp_pheno.unlink(missing_ok=True)

    prov_tif = provenance.build_provenance(ctx, "time_series_composite.tif")
    write_geotiff(
        out_tif,
        comp_arr,
        ref_transform,
        crs=str(ref_crs) if ref_crs else None,
        nodata=IMAGERY_NODATA,
        metadata=prov_tif,
    )
    if has_comp.any():
        generate_qml(str(out_tif), ramp_key=index_name)

    prov_csv = provenance.build_provenance(ctx, "time_series.csv")
    meta_extra = {
        "aoi": str(vec_path),
        "index": index_name,
        "composite_stat": composite_stat,
        "start_date": start_date,
        "end_date": end_date,
        "step_days": step_days,
        "windows_total": len(windows),
        "windows_valid": valid_windows,
        "plots": len(plot_ids),
    }
    provenance.write_sidecar(out_csv, prov_csv, meta_extra)
    provenance.write_sidecar(out_tif, prov_tif, meta_extra)

    payload: dict = {
        "file": str(out_csv),
        "raster": str(out_tif),
        "phenology_csv": str(out_pheno),
        "kind": "Satellite Time Series",
        "node": NODE_ID,
        "windows": valid_windows,
        "plots": len(plot_ids),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
