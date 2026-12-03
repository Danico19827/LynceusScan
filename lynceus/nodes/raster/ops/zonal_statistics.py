# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Zonal Statistics (windowed raster aggregation per vector zone)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.raster.ops.zonal_statistics"
NODE_NAME = "Zonal Statistics"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Zonal Statistics</b> -- Raster Summary per Polygon Zone<br><br>"
    "Calculates summary statistics (<code>count</code>, <code>valid_pct</code>, "
    "<code>min</code>, <code>max</code>, <code>mean</code>, <code>std</code>, "
    "<code>sum</code>, <code>median</code>, and custom percentiles) of any raster "
    "inside each polygon or vector feature.<br><br>"
    "<b>How it works:</b> Extracts the raster values falling inside each feature "
    "(reprojecting geometries automatically if coordinate systems differ) and "
    "writes both an enriched GeoPackage layer and a CSV table.<br><br>"
    "<b>Tips:</b> Use a distinct <b>Column name prefix</b> (such as "
    "<code>ndvi_</code> or <code>chm_</code>) when summarizing multiple rasters "
    "before joining their tables together."
)

INPUTS = (PortType.RASTER, PortType.VECTOR)
OUTPUTS = (PortType.VECTOR, PortType.TABLE)

_DIRECT_CELL_LIMIT = 4_000_000
_STREAM_BLOCK = 2048
_RESERVOIR_CAP = 2_000_000

PROCESSING_SPECS = {
    "barrier_task": "barrier_zonal_statistics",
    "input_ports": ("raster", "vector"),
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "zonal_stats.gpkg",
        "table": "zonal_stats.csv",
    },
    "output_port": "vector",
    "output_globs": ("zonal_stats.gpkg", "zonal_stats.csv"),
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 8,
    "config_schema": {
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Raster band number",
            "description": "1-based band number of the raster to summarize.",
            "impact": "Use 1 for single-band rasters (DTM, CHM, NDVI), or select a band index from multi-band imagery.",
            "group": "Raster",
        },
        "prefix": {
            "type": "str",
            "default": "z_",
            "label": "Column name prefix",
            "description": "Text added in front of every generated statistic column (e.g. z_mean).",
            "impact": "Use unique prefixes (e.g. chm_, ndvi_) so columns do not collide when joining results from different rasters.",
            "group": "Output",
        },
        "percentiles": {
            "type": "str",
            "default": "10,50,90",
            "label": "Percentiles to compute",
            "description": "Comma-separated percentiles from 0 to 100 (leave blank to omit extra percentile columns).",
            "impact": "Adds percentile columns such as p10, p50, and p90 alongside count, min, max, mean, std, sum, and median.",
            "group": "Statistics",
        },
        "all_touched": {
            "type": "bool",
            "default": False,
            "label": "Include edge-touched pixels",
            "description": "Count every raster pixel touched by a polygon border instead of only pixels whose center lies inside.",
            "impact": "Helpful for narrow corridors or very small plots; leave off for standard GIS center-in-polygon selection.",
            "group": "Statistics",
        },
        "include_empty_zones": {
            "type": "bool",
            "default": True,
            "label": "Keep polygons with no valid data",
            "description": "Keep features in the output even when they contain zero valid raster pixels (count = 0).",
            "impact": "Disable to drop features that fall outside the raster or lie entirely over masked/no-data pixels.",
            "group": "Output",
        },
    },
}


def _parse_percentiles(raw: str) -> list[float]:
    text = str(raw or "").strip()
    if not text:
        return []
    out: list[float] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            p = float(tok)
        except ValueError as exc:
            raise RuntimeError(
                f"Zonal Statistics: invalid percentile value {tok!r}"
            ) from exc
        if not math.isfinite(p) or p < 0.0 or p > 100.0:
            raise RuntimeError(
                f"Zonal Statistics: percentile {p:g} must lie in [0, 100]"
            )
        if p not in out:
            out.append(p)
    return out


def _percentile_col(prefix: str, pct: float) -> str:
    label = str(int(pct)) if float(pct).is_integer() else str(pct).replace(".", "_")
    return f"{prefix}p{label}"


def _valid_mask(arr, nodata_f: float | None):
    import numpy as np

    valid = np.isfinite(arr)
    if nodata_f is not None and math.isfinite(nodata_f):
        valid &= arr != nodata_f
    return valid


def _empty_zone_stats(pcts: list[float]) -> dict:
    return {
        "count": 0,
        "valid_pct": 0.0,
        "min": float("nan"),
        "max": float("nan"),
        "mean": float("nan"),
        "std": float("nan"),
        "sum": float("nan"),
        "median": float("nan"),
        "pcts": [float("nan")] * len(pcts),
        "reservoir_used": False,
    }


def _zone_stats_direct(src, band: int, geom, win, nodata_f: float | None,
                       all_touched: bool, pcts: list[float]) -> dict:
    import numpy as np
    from rasterio.features import geometry_mask

    arr = src.read(band, window=win).astype(np.float64, copy=False)
    win_tr = src.window_transform(win)
    inside = geometry_mask(
        [geom],
        out_shape=arr.shape,
        transform=win_tr,
        invert=True,
        all_touched=all_touched,
    )
    total_cells = int(inside.sum())
    if total_cells == 0:
        return _empty_zone_stats(pcts)

    vals = arr[inside]
    valid_vals = vals[_valid_mask(vals, nodata_f)]
    count = int(valid_vals.size)
    valid_pct = 100.0 * count / total_cells
    if count == 0:
        res = _empty_zone_stats(pcts)
        res["valid_pct"] = valid_pct
        return res

    return {
        "count": count,
        "valid_pct": valid_pct,
        "min": float(np.min(valid_vals)),
        "max": float(np.max(valid_vals)),
        "mean": float(np.mean(valid_vals)),
        "std": float(np.std(valid_vals, ddof=0)),
        "sum": float(np.sum(valid_vals)),
        "median": float(np.median(valid_vals)),
        "pcts": [float(v) for v in np.percentile(valid_vals, pcts)] if pcts else [],
        "reservoir_used": False,
    }


def _zone_stats_streamed(src, band: int, geom, base_win, nodata_f: float | None,
                         all_touched: bool, pcts: list[float]) -> dict:
    import numpy as np
    from rasterio.features import geometry_mask
    from rasterio.windows import Window

    total_cells = 0
    acc_count = 0
    acc_mean = 0.0
    acc_m2 = 0.0
    acc_sum = 0.0
    acc_min = float("inf")
    acc_max = float("-inf")

    reservoir = np.empty(_RESERVOIR_CAP, dtype=np.float64)
    res_fill = 0
    rng = np.random.default_rng(42)

    col0 = int(base_win.col_off)
    row0 = int(base_win.row_off)
    width = int(base_win.width)
    height = int(base_win.height)

    for br0 in range(0, height, _STREAM_BLOCK):
        bh = min(_STREAM_BLOCK, height - br0)
        for bc0 in range(0, width, _STREAM_BLOCK):
            bw = min(_STREAM_BLOCK, width - bc0)
            sub_win = Window(col0 + bc0, row0 + br0, bw, bh)
            sub_tr = src.window_transform(sub_win)
            inside = geometry_mask(
                [geom],
                out_shape=(bh, bw),
                transform=sub_tr,
                invert=True,
                all_touched=all_touched,
            )
            cells_b = int(inside.sum())
            if cells_b == 0:
                continue
            total_cells += cells_b
            arr = src.read(band, window=sub_win).astype(np.float64, copy=False)
            vals = arr[inside]
            valid_vals = vals[_valid_mask(vals, nodata_f)]
            n_b = int(valid_vals.size)
            if n_b == 0:
                continue

            # Chan's exact parallel variance/mean accumulation.
            mean_b = float(np.mean(valid_vals))
            m2_b = float(np.sum((valid_vals - mean_b) ** 2))
            sum_b = float(np.sum(valid_vals))
            min_b = float(np.min(valid_vals))
            max_b = float(np.max(valid_vals))
            if acc_count == 0:
                acc_count = n_b
                acc_mean = mean_b
                acc_m2 = m2_b
                acc_sum = sum_b
                acc_min = min_b
                acc_max = max_b
            else:
                delta = mean_b - acc_mean
                new_count = acc_count + n_b
                acc_mean = acc_mean + delta * (n_b / new_count)
                acc_m2 = acc_m2 + m2_b + (delta ** 2) * (acc_count * n_b / new_count)
                acc_count = new_count
                acc_sum += sum_b
                acc_min = min(acc_min, min_b)
                acc_max = max(acc_max, max_b)

            # Bounded reservoir for quantile estimation past _RESERVOIR_CAP.
            idx = 0
            if res_fill < _RESERVOIR_CAP:
                take = min(_RESERVOIR_CAP - res_fill, n_b)
                reservoir[res_fill : res_fill + take] = valid_vals[:take]
                res_fill += take
                idx = take
            if idx < n_b:
                rem = n_b - idx
                base_n = acc_count - rem
                high = np.arange(base_n + 1, base_n + 1 + rem, dtype=np.int64)
                draws = rng.integers(0, high)
                hits = np.flatnonzero(draws < _RESERVOIR_CAP)
                for h_pos in hits:
                    reservoir[int(draws[h_pos])] = valid_vals[idx + int(h_pos)]

    if total_cells == 0 or acc_count == 0:
        res = _empty_zone_stats(pcts)
        if total_cells > 0:
            res["valid_pct"] = 0.0
        return res

    sample = reservoir[:res_fill]
    return {
        "count": acc_count,
        "valid_pct": 100.0 * acc_count / total_cells,
        "min": acc_min,
        "max": acc_max,
        "mean": acc_mean,
        "std": math.sqrt(max(0.0, acc_m2 / acc_count)),
        "sum": acc_sum,
        "median": float(np.median(sample)),
        "pcts": [float(v) for v in np.percentile(sample, pcts)] if pcts else [],
        "reservoir_used": acc_count > _RESERVOIR_CAP,
    }


def _zone_window(src, geom):
    from rasterio.windows import Window, from_bounds

    if geom is None or geom.is_empty:
        return None
    gx0, gy0, gx1, gy1 = geom.bounds
    sb = src.bounds
    ix0 = max(float(sb.left), float(gx0))
    iy0 = max(float(sb.bottom), float(gy0))
    ix1 = min(float(sb.right), float(gx1))
    iy1 = min(float(sb.top), float(gy1))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    win = from_bounds(ix0, iy0, ix1, iy1, transform=src.transform)
    c0 = max(0, int(math.floor(win.col_off)))
    r0 = max(0, int(math.floor(win.row_off)))
    c1 = min(int(src.width), int(math.ceil(win.col_off + win.width)))
    r1 = min(int(src.height), int(math.ceil(win.row_off + win.height)))
    if c1 <= c0 or r1 <= r0:
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def barrier_zonal_statistics(ctx: dict) -> dict:
    """Compute per-zone raster statistics in bounded windows (GPKG + CSV)."""
    import csv

    import pyogrio
    import pyproj
    import rasterio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    session = Path(ctx["session_dir"])
    raster_raw = str(ctx.get("raster_path") or ctx.get("in0_path") or "").strip()
    vector_raw = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    raster_path = Path(raster_raw) if raster_raw else session / "raster.tif"
    vector_path = Path(vector_raw) if vector_raw else session / "vector.gpkg"

    if not raster_path.is_file():
        raise RuntimeError(
            "Zonal Statistics requires a raster input wired to Raster"
        )
    if not vector_path.is_file():
        raise RuntimeError(
            "Zonal Statistics requires a vector layer wired to Zones"
        )

    band = int(ctx.get("band", 1) or 1)
    prefix = str(ctx.get("prefix", "z_"))
    pcts = _parse_percentiles(str(ctx.get("percentiles", "10,50,90")))
    all_touched = bool(ctx.get("all_touched", False))
    include_empty = bool(ctx.get("include_empty_zones", True))

    gdf = pyogrio.read_dataframe(str(vector_path))
    if gdf.empty:
        raise RuntimeError("Zonal Statistics: Zones vector layer contains 0 features")

    warnings: list[str] = []
    reservoir_warned = False

    with rasterio.open(str(raster_path)) as src:
        if band < 1 or band > src.count:
            raise RuntimeError(
                f"Zonal Statistics: requested band {band} exceeds band count ({src.count})"
            )
        nodata_f = float(src.nodata) if src.nodata is not None else None
        if src.crs is not None and gdf.crs is not None:
            src_crs = pyproj.CRS.from_user_input(src.crs)
            vec_crs = pyproj.CRS.from_user_input(gdf.crs)
            sample_gdf = gdf.to_crs(src_crs) if src_crs != vec_crs else gdf
        else:
            sample_gdf = gdf

        zone_results: list[dict] = []
        keep_mask: list[bool] = []
        for geom in sample_gdf.geometry.tolist():
            win = _zone_window(src, geom)
            if win is None:
                stats = _empty_zone_stats(pcts)
            elif int(win.width) * int(win.height) <= _DIRECT_CELL_LIMIT:
                stats = _zone_stats_direct(
                    src, band, geom, win, nodata_f, all_touched, pcts
                )
            else:
                stats = _zone_stats_streamed(
                    src, band, geom, win, nodata_f, all_touched, pcts
                )
            if stats["reservoir_used"]:
                reservoir_warned = True
            keep = include_empty or stats["count"] > 0
            keep_mask.append(keep)
            if keep:
                zone_results.append(stats)

    if reservoir_warned:
        warnings.append(
            f"Zonal Statistics: median/percentiles for huge zones (> {_RESERVOIR_CAP:,} valid cells) used bounded reservoir sampling."
        )

    out_gdf = gdf.loc[keep_mask].copy()
    if out_gdf.empty and not include_empty:
        warnings.append(
            "Zonal Statistics: all zones had zero valid raster cells and were excluded."
        )

    out_gdf[f"{prefix}count"] = [r["count"] for r in zone_results]
    out_gdf[f"{prefix}valid_pct"] = [r["valid_pct"] for r in zone_results]
    for metric in ("min", "max", "mean", "std", "sum", "median"):
        out_gdf[f"{prefix}{metric}"] = [r[metric] for r in zone_results]
    for p_idx, p_val in enumerate(pcts):
        out_gdf[_percentile_col(prefix, p_val)] = [
            r["pcts"][p_idx] for r in zone_results
        ]

    gpkg_path = Path(scoped_file(ctx, "zonal_stats.gpkg"))
    csv_path = Path(scoped_file(ctx, "zonal_stats.csv"))
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_gpkg = gpkg_path.with_name("zonal_stats.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            out_gdf, str(tmp_gpkg), driver="GPKG", layer=gpkg_path.stem
        )
        tmp_gpkg.replace(gpkg_path)
    finally:
        if tmp_gpkg.exists():
            tmp_gpkg.unlink(missing_ok=True)

    geom_col = out_gdf.geometry.name if hasattr(out_gdf, "geometry") else "geometry"
    attr_cols = [c for c in out_gdf.columns if c != geom_col]
    tmp_csv = csv_path.with_name("zonal_stats.tmp.csv")
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(attr_cols)
            for _, row in out_gdf[attr_cols].iterrows():
                formatted = []
                for col in attr_cols:
                    val = row[col]
                    if val is None:
                        formatted.append("")
                    elif isinstance(val, float) and math.isnan(val):
                        formatted.append("")
                    else:
                        formatted.append(val)
                writer.writerow(formatted)
        tmp_csv.replace(csv_path)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    prov_gpkg = provenance.build_provenance(ctx, "zonal_stats.gpkg")
    provenance.embed_gpkg_metadata(gpkg_path, prov_gpkg)
    provenance.write_sidecar(
        gpkg_path,
        prov_gpkg,
        {"source_raster": str(raster_path), "source_zones": str(vector_path), "band": band},
    )

    prov_csv = provenance.build_provenance(ctx, "zonal_stats.csv")
    provenance.write_sidecar(
        csv_path,
        prov_csv,
        {"source_raster": str(raster_path), "source_zones": str(vector_path), "band": band},
    )

    payload: dict = {
        "file": str(gpkg_path),
        "csv": str(csv_path),
        "kind": "Zonal Statistics",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
