# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Cross-Section Profile (sample raster elevation along vector axes)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.cross_section"
NODE_NAME = "Cross-Section Profile"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Cross-Section Profile</b> -- Longitudinal &amp; Transverse Elevation Profiles<br><br>"
    "Samples raster elevation (or any surface value) at a fixed station spacing "
    "<code>step_m</code> along vector lines or axes, exporting both a tabular "
    "profile CSV (<code>line_id</code>, <code>station_m</code>, <code>x</code>, "
    "<code>y</code>, <code>z</code>, <code>slope_pct</code>) and a GeoPackage "
    "point layer ready for QGIS/CAD.<br><br>"
    "<b>How it works:</b> Reprojects profile lines automatically to match the "
    "raster CRS, interpolates evenly spaced stations along each line, reads "
    "bilinear or nearest-pixel elevation, and calculates grade in percent.<br><br>"
    "<b>Tips:</b> Set <b>Sampling interval</b> to 1-2x your DTM pixel size for "
    "smooth road, trench, dike, or embankment profiles."
)

INPUTS = (
    PortDef(PortType.RASTER, name="Elevation Raster"),
    PortDef(PortType.VECTOR, name="Profile Lines"),
)
OUTPUTS = (PortType.TABLE, PortType.VECTOR)

PROCESSING_SPECS = {
    "barrier_task": "barrier_cross_section",
    "input_ports": ("raster", "vector"),
    "output_ports": ("table", "vector"),
    "output_files": {
        "table": "profile.csv",
        "vector": "profile_points.gpkg",
    },
    "output_port": "table",
    "output_globs": ("profile.csv", "profile_points.gpkg"),
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Raster band number",
            "description": "1-based band index to sample from the elevation raster.",
            "impact": "Use 1 for standard single-band DTM/DSM/CHM rasters.",
            "group": "Input",
        },
        "step_m": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 10000.0,
            "label": "Sampling interval (m)",
            "description": "Distance along each line between consecutive profile stations (in raster CRS units).",
            "impact": "Smaller intervals capture finer terrain breaks at the cost of more output rows/points.",
            "group": "Sampling",
        },
        "interpolation": {
            "type": "str",
            "default": "bilinear",
            "label": "Elevation sampling method",
            "options": [
                ("Bilinear (smooth continuous elevation)", "bilinear"),
                ("Nearest pixel (exact cell value)", "nearest"),
            ],
            "option_hints": {
                "bilinear": "Interpolates smoothly across the 4 nearest pixel centers, avoiding staircase artifacts.",
                "nearest": "Reads the exact pixel containing each station point.",
            },
            "description": "How elevation is extracted from the raster at each station coordinate.",
            "impact": "Bilinear is recommended for terrain grades; Nearest preserves exact discrete raster values.",
            "group": "Sampling",
        },
        "line_id_field": {
            "type": "str",
            "default": "",
            "label": "Line ID attribute field (optional)",
            "description": "Attribute column from Profile Lines used as line_id (leave blank to use 1-based feature index).",
            "impact": "Helpful for identifying named alignments, roads, or transects in the output CSV.",
            "group": "Output",
        },
        "include_endpoint": {
            "type": "bool",
            "default": True,
            "label": "Always include exact line endpoint",
            "description": "Adds a final station at the exact line end when line length is not a multiple of step_m.",
            "impact": "Preserves exact total transect length in profile.csv.",
            "group": "Sampling",
        },
    },
}


def _extract_lines(geom, base_id: str) -> list[tuple[str, object]]:
    """Return list of ``(line_id, LineString)`` from a shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "LineString":
        return [(base_id, geom)]
    if gtype == "LinearRing":
        from shapely.geometry import LineString

        return [(base_id, LineString(geom.coords))]
    if gtype == "MultiLineString":
        parts = [g for g in geom.geoms if g is not None and not g.is_empty]
        if len(parts) == 1:
            return [(base_id, parts[0])]
        return [(f"{base_id}_{i}", g) for i, g in enumerate(parts, start=1)]
    if gtype == "Polygon":
        from shapely.geometry import LineString

        return [(base_id, LineString(geom.exterior.coords))]
    if gtype in ("MultiPolygon", "GeometryCollection"):
        out: list[tuple[str, object]] = []
        idx = 0
        for part in geom.geoms:
            sub = _extract_lines(part, base_id)
            for _sid, line in sub:
                idx += 1
                out.append((f"{base_id}_{idx}", line))
        return out
    return []


def _sample_points_on_raster(src, band: int, xs: list[float], ys: list[float], method: str) -> list[float]:
    """Sample raster band at ``(xs, ys)`` using bounded window reads."""
    import numpy as np
    from rasterio.windows import Window

    n = len(xs)
    if n == 0:
        return []

    inv = ~src.transform
    cols_f = np.empty(n, dtype=np.float64)
    rows_f = np.empty(n, dtype=np.float64)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        cf, rf = inv * (x, y)
        cols_f[i] = float(cf)
        rows_f[i] = float(rf)

    w, h = int(src.width), int(src.height)
    pad = 2 if method == "bilinear" else 1
    in_bounds = (
        (cols_f >= 0.0)
        & (cols_f < float(w))
        & (rows_f >= 0.0)
        & (rows_f < float(h))
    )
    if not in_bounds.any():
        return [float("nan")] * n

    c_min = max(0, int(math.floor(float(np.min(cols_f[in_bounds])))) - pad)
    r_min = max(0, int(math.floor(float(np.min(rows_f[in_bounds])))) - pad)
    c_max = min(w, int(math.ceil(float(np.max(cols_f[in_bounds])))) + pad)
    r_max = min(h, int(math.ceil(float(np.max(rows_f[in_bounds])))) + pad)
    if c_max <= c_min or r_max <= r_min:
        return [float("nan")] * n

    win = Window(c_min, r_min, c_max - c_min, r_max - r_min)
    arr = src.read(band, window=win).astype(np.float64, copy=False)
    nd = src.nodata
    valid = np.isfinite(arr)
    if nd is not None and not (isinstance(nd, float) and math.isnan(nd)):
        valid &= arr != float(nd)

    ah, aw = arr.shape
    out = [float("nan")] * n

    for i in range(n):
        if not in_bounds[i]:
            continue
        lc = cols_f[i] - c_min
        lr = rows_f[i] - r_min
        if method == "nearest":
            ci = int(math.floor(lc))
            ri = int(math.floor(lr))
            if 0 <= ri < ah and 0 <= ci < aw and valid[ri, ci]:
                out[i] = float(arr[ri, ci])
            continue

        # Bilinear interpolation over pixel centers at (col + 0.5, row + 0.5).
        cx = lc - 0.5
        ry = lr - 0.5
        c0 = int(math.floor(cx))
        r0 = int(math.floor(ry))
        dc = cx - c0
        dr = ry - r0
        w_sum = 0.0
        v_sum = 0.0
        for rr, wr in ((r0, 1.0 - dr), (r0 + 1, dr)):
            if rr < 0 or rr >= ah:
                continue
            for cc, wc in ((c0, 1.0 - dc), (c0 + 1, dc)):
                if cc < 0 or cc >= aw:
                    continue
                if valid[rr, cc]:
                    wt = wr * wc
                    w_sum += wt
                    v_sum += wt * float(arr[rr, cc])
        if w_sum > 1e-12:
            out[i] = v_sum / w_sum
        else:
            ci = min(aw - 1, max(0, int(math.floor(lc))))
            ri = min(ah - 1, max(0, int(math.floor(lr))))
            if valid[ri, ci]:
                out[i] = float(arr[ri, ci])

    return out


def _compute_slopes_pct(stations: list[float], zs: list[float]) -> list[float]:
    """Compute longitudinal grade (%) along a single profile line."""
    n = len(stations)
    slopes = [float("nan")] * n
    if n < 2:
        if n == 1 and math.isfinite(zs[0]):
            slopes[0] = 0.0
        return slopes

    for i in range(n):
        if not math.isfinite(zs[i]):
            continue
        has_prev = i > 0 and math.isfinite(zs[i - 1]) and (stations[i] - stations[i - 1]) > 1e-12
        has_next = i + 1 < n and math.isfinite(zs[i + 1]) and (stations[i + 1] - stations[i]) > 1e-12
        if has_prev and has_next:
            ds = stations[i + 1] - stations[i - 1]
            slopes[i] = 100.0 * (zs[i + 1] - zs[i - 1]) / ds
        elif has_prev:
            ds = stations[i] - stations[i - 1]
            slopes[i] = 100.0 * (zs[i] - zs[i - 1]) / ds
        elif has_next:
            ds = stations[i + 1] - stations[i]
            slopes[i] = 100.0 * (zs[i + 1] - zs[i]) / ds
        else:
            slopes[i] = 0.0
    return slopes


def barrier_cross_section(ctx: dict) -> dict:
    """Sample elevation profiles along vector lines to profile.csv and profile_points.gpkg."""
    import geopandas as gpd
    import pyogrio
    import pyproj
    import rasterio
    from shapely.geometry import Point

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    r_raw = str(ctx.get("raster_path") or ctx.get("in0_path") or "").strip()
    v_raw = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    if not r_raw:
        raise RuntimeError("Cross-Section Profile requires an Elevation Raster input")
    if not v_raw:
        raise RuntimeError("Cross-Section Profile requires a Profile Lines vector input")
    r_path = Path(r_raw)
    v_path = Path(v_raw)
    if not r_path.is_file():
        raise RuntimeError(f"Cross-Section Profile: raster file not found: {r_raw}")
    if not v_path.is_file():
        raise RuntimeError(f"Cross-Section Profile: vector file not found: {v_raw}")

    band = int(ctx.get("band", 1) or 1)
    step_m = float(ctx.get("step_m", 1.0) or 1.0)
    if step_m <= 0.0 or not math.isfinite(step_m):
        raise RuntimeError("Cross-Section Profile: step_m must be > 0")
    interp = str(ctx.get("interpolation", "bilinear") or "bilinear").strip().lower()
    if interp not in {"bilinear", "nearest"}:
        raise RuntimeError(f"Cross-Section Profile: unsupported interpolation {interp!r}")
    line_id_field = str(ctx.get("line_id_field", "") or "").strip()
    include_endpoint = bool(ctx.get("include_endpoint", True))

    gdf = pyogrio.read_dataframe(str(v_path))
    if gdf.empty:
        raise RuntimeError("Cross-Section Profile: Profile Lines layer contains 0 features")

    if line_id_field and line_id_field not in gdf.columns:
        raise RuntimeError(
            f"Cross-Section Profile: line_id_field {line_id_field!r} not found in vector attributes"
        )

    warnings: list[str] = []
    rows_out: list[dict] = []
    out_crs = None

    with rasterio.open(str(r_path)) as src:
        if band < 1 or band > src.count:
            raise RuntimeError(
                f"Cross-Section Profile: requested band {band} exceeds band count ({src.count})"
            )
        out_crs = src.crs
        if src.crs is not None and src.crs.is_geographic:
            warnings.append(
                "Cross-Section Profile: raster uses a geographic CRS (degrees); station_m and slope_pct assume CRS units."
            )

        if src.crs is not None and gdf.crs is not None:
            r_crs = pyproj.CRS.from_user_input(src.crs)
            v_crs = pyproj.CRS.from_user_input(gdf.crs)
            work_gdf = gdf.to_crs(r_crs) if r_crs != v_crs else gdf
        else:
            work_gdf = gdf

        for feat_idx, (_, feat_row) in enumerate(work_gdf.iterrows(), start=1):
            base_id = (
                str(feat_row[line_id_field])
                if line_id_field and feat_row[line_id_field] is not None
                else f"line_{feat_idx}"
            )
            lines = _extract_lines(feat_row.geometry, base_id)
            for lid, line in lines:
                total_len = float(line.length)
                if total_len <= 0.0:
                    continue
                stations: list[float] = []
                d = 0.0
                while d <= total_len + 1e-9:
                    stations.append(min(d, total_len))
                    d += step_m
                if include_endpoint and (not stations or (total_len - stations[-1]) > 1e-6):
                    stations.append(total_len)

                xs: list[float] = []
                ys: list[float] = []
                for dist in stations:
                    pt = line.interpolate(dist)
                    xs.append(float(pt.x))
                    ys.append(float(pt.y))

                zs = _sample_points_on_raster(src, band, xs, ys, interp)
                slopes = _compute_slopes_pct(stations, zs)

                for st, x_val, y_val, z_val, slp in zip(
                    stations, xs, ys, zs, slopes, strict=True
                ):
                    rows_out.append(
                        {
                            "line_id": lid,
                            "station_m": st,
                            "x": x_val,
                            "y": y_val,
                            "z": z_val,
                            "slope_pct": slp,
                        }
                    )

    if not rows_out:
        warnings.append("Cross-Section Profile: no valid line geometries produced profile stations")

    out_csv = Path(scoped_file(ctx, "profile.csv"))
    out_gpkg = Path(scoped_file(ctx, "profile_points.gpkg"))
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["line_id", "station_m", "x", "y", "z", "slope_pct"])
            for r in rows_out:
                writer.writerow(
                    [
                        r["line_id"],
                        f"{r['station_m']:.4f}",
                        f"{r['x']:.6f}",
                        f"{r['y']:.6f}",
                        f"{r['z']:.6f}" if math.isfinite(r["z"]) else "",
                        f"{r['slope_pct']:.4f}" if math.isfinite(r["slope_pct"]) else "",
                    ]
                )
        tmp_csv.replace(out_csv)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    if rows_out:
        pt_gdf = gpd.GeoDataFrame(
            {
                "line_id": [r["line_id"] for r in rows_out],
                "station_m": [r["station_m"] for r in rows_out],
                "x": [r["x"] for r in rows_out],
                "y": [r["y"] for r in rows_out],
                "z": [r["z"] for r in rows_out],
                "slope_pct": [r["slope_pct"] for r in rows_out],
            },
            geometry=[Point(r["x"], r["y"]) for r in rows_out],
            crs=out_crs,
        )
    else:
        pt_gdf = gpd.GeoDataFrame(
            {
                "line_id": [],
                "station_m": [],
                "x": [],
                "y": [],
                "z": [],
                "slope_pct": [],
            },
            geometry=gpd.GeoSeries([], crs=out_crs),
            crs=out_crs,
        )

    tmp_gpkg = out_gpkg.with_name("profile_points.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            pt_gdf, str(tmp_gpkg), driver="GPKG", layer=out_gpkg.stem
        )
        tmp_gpkg.replace(out_gpkg)
    finally:
        if tmp_gpkg.exists():
            tmp_gpkg.unlink(missing_ok=True)

    prov_csv = provenance.build_provenance(ctx, "profile.csv")
    prov_gpkg = provenance.build_provenance(ctx, "profile_points.gpkg")
    provenance.embed_gpkg_metadata(out_gpkg, prov_gpkg)
    meta_extra = {
        "source_raster": str(r_path),
        "source_lines": str(v_path),
        "step_m": step_m,
        "interpolation": interp,
        "stations": len(rows_out),
    }
    provenance.write_sidecar(out_csv, prov_csv, meta_extra)
    provenance.write_sidecar(out_gpkg, prov_gpkg, meta_extra)

    payload: dict = {
        "file": str(out_csv),
        "vector": str(out_gpkg),
        "kind": "Cross-Section Profile",
        "node": NODE_ID,
        "stations": len(rows_out),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
