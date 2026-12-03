# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Zonal Cut/Fill Volume (per-polygon earthwork and stockpile cubature)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.zonal_volume"
NODE_NAME = "Zonal Cut/Fill Volume"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Zonal Cut/Fill Volume</b> -- Per-Polygon Stockpile &amp; Earthwork Cubature<br><br>"
    "Computes cut volume (<code>cut_m3</code>), fill volume (<code>fill_m3</code>), "
    "net volume (<code>net_m3</code>), valid area (<code>area_m2</code>), and mean "
    "elevation difference for each polygon in a vector layer.<br><br>"
    "<b>How it works:</b> When <b>Surface B (Reference)</b> is connected, aligns B "
    "onto A's grid and integrates <code>A - B</code> inside each polygon. When only "
    "<b>Surface A</b> is connected, builds a reference base per polygon from a "
    "best-fit boundary plane, boundary mean elevation, or fixed elevation.<br><br>"
    "<b>Tips:</b> Use <b>Boundary best-fit plane</b> for stockpiles resting on "
    "sloped quarry pads, or connect a pre-excavation DTM to Surface B for exact "
    "two-date cut/fill audits."
)

_VECTOR_EXTS = {".gpkg", ".geojson", ".json", ".shp", ".fgb"}

INPUTS = (
    PortDef(PortType.RASTER, name="Surface A (Current)"),
    PortDef(PortType.RASTER, name="Surface B (Reference)", required=False),
    PortDef(PortType.VECTOR, name="Polygons"),
)
OUTPUTS = (PortType.VECTOR, PortType.TABLE)

PROCESSING_SPECS = {
    "barrier_task": "barrier_zonal_volume",
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "zonal_volume.gpkg",
        "table": "zonal_volume.csv",
    },
    "output_port": "vector",
    "output_globs": ("zonal_volume.gpkg", "zonal_volume.csv"),
    "memory_factor": 2.5,
    "merge_copies": 2.5,
    "merge_cell_bytes": 8,
    "config_schema": {
        "band_a": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band from Surface A",
            "description": "1-based band number containing current surface elevation.",
            "impact": "Use 1 for standard single-band DTM/DSM rasters.",
            "group": "Input",
        },
        "band_b": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band from Surface B",
            "description": "1-based band number containing reference surface elevation (when Surface B is connected).",
            "impact": "Ignored when computing single-surface volumes without Surface B.",
            "group": "Input",
        },
        "reference_mode": {
            "type": "str",
            "default": "boundary_plane",
            "label": "Single-surface reference base",
            "options": [
                ("Boundary best-fit plane (sloped pads, recommended)", "boundary_plane"),
                ("Boundary mean elevation (flat pads)", "boundary_mean"),
                ("Constant base elevation", "constant"),
            ],
            "option_hints": {
                "boundary_plane": "Fits a least-squares plane z = a + b*x + c*y through valid elevations along each polygon's perimeter.",
                "boundary_mean": "Uses the average valid elevation around each polygon's perimeter as a horizontal datum.",
                "constant": "Compares Surface A against the fixed Base elevation value below.",
            },
            "description": "How the reference elevation surface is constructed when Surface B is not connected.",
            "impact": "Automatically bypassed whenever Surface B is wired.",
            "group": "Reference",
        },
        "base_elevation": {
            "type": "float",
            "default": 0.0,
            "minimum": -100000.0,
            "maximum": 100000.0,
            "label": "Constant base elevation (m)",
            "description": "Horizontal reference datum used in Constant base elevation mode.",
            "impact": "Values above this elevation count as fill_m3; values below count as cut_m3.",
            "group": "Reference",
            "visible_when": {"reference_mode": "constant"},
        },
        "threshold": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1000.0,
            "label": "Noise threshold (m)",
            "description": "Elevation differences within +/- threshold are ignored in cut_m3 and fill_m3 totals.",
            "impact": "Set to survey vertical accuracy (e.g. 0.05 m) to suppress sensor noise.",
            "group": "Volume",
        },
        "resampling": {
            "type": "str",
            "default": "bilinear",
            "label": "Surface B alignment resampling",
            "options": [
                ("Bilinear (recommended)", "bilinear"),
                ("Nearest Neighbor", "nearest"),
                ("Cubic", "cubic"),
            ],
            "description": "Resampling method when Surface B has a different grid or CRS than Surface A.",
            "impact": "Ignored when both rasters already share the same grid or Surface B is unconnected.",
            "group": "Alignment",
        },
        "all_touched": {
            "type": "bool",
            "default": False,
            "label": "Include edge-touched pixels",
            "description": "Include pixels touched by the polygon border rather than only pixel centers inside.",
            "impact": "Leave off for standard GIS center-in-polygon integration.",
            "group": "Volume",
        },
    },
}


def _resolve_inputs(ctx: dict) -> tuple[Path, Path | None, Path]:
    """Resolve Surface A, optional Surface B, and Polygons vector path."""
    vec_raw = str(ctx.get("vector_path") or "").strip()
    in0 = str(ctx.get("in0_path") or "").strip()
    in1 = str(ctx.get("in1_path") or "").strip()
    in2 = str(ctx.get("in2_path") or "").strip()
    in1_type = str(ctx.get("in1_type") or "").strip().lower()
    in2_type = str(ctx.get("in2_type") or "").strip().lower()

    def _is_vec(path_s: str, ptype: str) -> bool:
        return ptype == "vector" or Path(path_s).suffix.lower() in _VECTOR_EXTS

    if not vec_raw:
        if in2 and _is_vec(in2, in2_type):
            vec_raw = in2
        elif in1 and _is_vec(in1, in1_type):
            vec_raw = in1

    a_raw = in0 if (in0 and not _is_vec(in0, str(ctx.get("in0_type") or "").lower())) else ""
    if not a_raw:
        a_raw = str(ctx.get("raster_path") or "").strip()

    b_raw = ""
    if in1 and not _is_vec(in1, in1_type) and in1 != vec_raw:
        b_raw = in1

    if not a_raw:
        raise RuntimeError("Zonal Cut/Fill Volume requires Surface A wired to a raster")
    if not vec_raw:
        raise RuntimeError("Zonal Cut/Fill Volume requires Polygons wired to a vector layer")

    a_path = Path(a_raw)
    v_path = Path(vec_raw)
    b_path = Path(b_raw) if b_raw else None
    if not a_path.is_file():
        raise RuntimeError(f"Zonal Cut/Fill Volume: Surface A file not found: {a_raw}")
    if b_path is not None and not b_path.is_file():
        raise RuntimeError(f"Zonal Cut/Fill Volume: Surface B file not found: {b_raw}")
    if not v_path.is_file():
        raise RuntimeError(f"Zonal Cut/Fill Volume: Polygons file not found: {vec_raw}")
    return a_path, b_path, v_path


def _same_grid(src_a, src_b) -> bool:
    if int(src_a.width) != int(src_b.width) or int(src_a.height) != int(src_b.height):
        return False
    if src_a.crs != src_b.crs:
        return False
    return bool(src_a.transform.almost_equals(src_b.transform, precision=1e-6))


def _valid_mask(arr, src_nodata):
    import numpy as np

    mask = np.isfinite(arr)
    if src_nodata is not None and not (
        isinstance(src_nodata, float) and math.isnan(src_nodata)
    ):
        mask &= arr != float(src_nodata)
    return mask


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


def _reference_grid_for_polygon(
    a_arr,
    valid_a,
    geom,
    win_tr,
    *,
    reference_mode: str,
    base_elevation: float,
):
    """Build single-surface reference elevation array matching ``a_arr``."""
    import numpy as np
    from rasterio.features import geometry_mask

    h, w = a_arr.shape
    if reference_mode == "constant":
        return np.full((h, w), float(base_elevation), dtype=np.float64)

    boundary = geom.boundary
    if boundary is not None and not boundary.is_empty:
        on_edge = geometry_mask(
            [boundary],
            out_shape=(h, w),
            transform=win_tr,
            invert=True,
            all_touched=True,
        )
        edge_valid = on_edge & valid_a
    else:
        edge_valid = np.zeros((h, w), dtype=bool)

    if not edge_valid.any():
        # Fall back to all valid pixels inside the window.
        edge_valid = valid_a
    if not edge_valid.any():
        return np.full((h, w), float("nan"), dtype=np.float64)

    if reference_mode == "boundary_mean":
        mean_z = float(np.mean(a_arr[edge_valid]))
        return np.full((h, w), mean_z, dtype=np.float64)

    # Boundary best-fit plane: z = c0 + c1*(x - x0) + c2*(y - y0)
    rows_e, cols_e = np.nonzero(edge_valid)
    zs_e = a_arr[rows_e, cols_e]
    if rows_e.size < 3:
        mean_z = float(np.mean(zs_e))
        return np.full((h, w), mean_z, dtype=np.float64)

    xs_e = win_tr.c + (cols_e.astype(np.float64) + 0.5) * win_tr.a + (rows_e.astype(np.float64) + 0.5) * win_tr.b
    ys_e = win_tr.f + (cols_e.astype(np.float64) + 0.5) * win_tr.d + (rows_e.astype(np.float64) + 0.5) * win_tr.e
    x0 = float(np.mean(xs_e))
    y0 = float(np.mean(ys_e))
    design = np.column_stack((np.ones(rows_e.size, dtype=np.float64), xs_e - x0, ys_e - y0))
    if np.linalg.matrix_rank(design) < 3:
        mean_z = float(np.mean(zs_e))
        return np.full((h, w), mean_z, dtype=np.float64)

    coeffs, *_ = np.linalg.lstsq(design, zs_e, rcond=None)
    rr, cc = np.indices((h, w), dtype=np.float64)
    xg = win_tr.c + (cc + 0.5) * win_tr.a + (rr + 0.5) * win_tr.b
    yg = win_tr.f + (cc + 0.5) * win_tr.d + (rr + 0.5) * win_tr.e
    return coeffs[0] + coeffs[1] * (xg - x0) + coeffs[2] * (yg - y0)


def barrier_zonal_volume(ctx: dict) -> dict:
    """Compute per-polygon cut/fill/net volumes against Surface B or a fitted base."""
    import numpy as np
    import pyogrio
    import pyproj
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.vrt import WarpedVRT

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    a_path, b_path, v_path = _resolve_inputs(ctx)

    band_a = int(ctx.get("band_a", 1) or 1)
    band_b = int(ctx.get("band_b", 1) or 1)
    ref_mode = str(ctx.get("reference_mode", "boundary_plane") or "boundary_plane").strip().lower()
    if ref_mode not in {"boundary_plane", "boundary_mean", "constant"}:
        raise RuntimeError(f"Zonal Cut/Fill Volume: unsupported reference_mode {ref_mode!r}")
    base_elev = float(ctx.get("base_elevation", 0.0) or 0.0)
    threshold = float(ctx.get("threshold", 0.0) or 0.0)
    if threshold < 0.0 or not math.isfinite(threshold):
        raise RuntimeError("Zonal Cut/Fill Volume: threshold must be >= 0")
    all_touched = bool(ctx.get("all_touched", False))

    resampling_key = str(ctx.get("resampling", "bilinear") or "bilinear").strip().lower()
    resamp_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    if resampling_key not in resamp_map:
        raise RuntimeError(f"Zonal Cut/Fill Volume: unsupported resampling {resampling_key!r}")
    resamp = resamp_map[resampling_key]

    gdf = pyogrio.read_dataframe(str(v_path))
    if gdf.empty:
        raise RuntimeError("Zonal Cut/Fill Volume: Polygons vector layer contains 0 features")

    warnings: list[str] = []
    results: list[dict] = []

    with rasterio.open(str(a_path)) as src_a:
        if band_a < 1 or band_a > src_a.count:
            raise RuntimeError(
                f"Zonal Cut/Fill Volume: Surface A has {src_a.count} band(s), requested {band_a}"
            )
        if src_a.crs is not None and src_a.crs.is_geographic:
            warnings.append(
                "Zonal Cut/Fill Volume: Surface A uses a geographic CRS (degrees); area_m2 and volume columns are in degree-based units."
            )

        tr = src_a.transform
        pixel_area = abs(float(tr.a) * float(tr.e) - float(tr.b) * float(tr.d))

        if src_a.crs is not None and gdf.crs is not None:
            src_crs = pyproj.CRS.from_user_input(src_a.crs)
            vec_crs = pyproj.CRS.from_user_input(gdf.crs)
            sample_gdf = gdf.to_crs(src_crs) if src_crs != vec_crs else gdf
        else:
            sample_gdf = gdf

        src_b = None
        vrt_b = None
        try:
            if b_path is not None:
                src_b = rasterio.open(str(b_path))
                if band_b < 1 or band_b > src_b.count:
                    raise RuntimeError(
                        f"Zonal Cut/Fill Volume: Surface B has {src_b.count} band(s), requested {band_b}"
                    )
                if (src_a.crs is None) != (src_b.crs is None):
                    raise RuntimeError(
                        "Zonal Cut/Fill Volume: Surface A and Surface B disagree on CRS presence"
                    )
                if not _same_grid(src_a, src_b):
                    vrt_b = WarpedVRT(
                        src_b,
                        crs=src_a.crs,
                        transform=src_a.transform,
                        width=int(src_a.width),
                        height=int(src_a.height),
                        resampling=resamp,
                        dtype="float64",
                        src_nodata=src_b.nodata,
                        nodata=np.nan,
                    )

            reader_b = vrt_b if vrt_b is not None else src_b
            nd_b_cmp = None if vrt_b is not None else (src_b.nodata if src_b is not None else None)

            for geom in sample_gdf.geometry.tolist():
                win = _zone_window(src_a, geom)
                if win is None:
                    results.append(
                        {
                            "valid_cells": 0,
                            "area_m2": 0.0,
                            "cut_m3": 0.0,
                            "fill_m3": 0.0,
                            "net_m3": 0.0,
                            "mean_diff_m": float("nan"),
                            "min_diff_m": float("nan"),
                            "max_diff_m": float("nan"),
                            "ref_elev_m": float("nan"),
                        }
                    )
                    continue

                a_arr = src_a.read(band_a, window=win).astype(np.float64, copy=False)
                win_tr = src_a.window_transform(win)
                inside = geometry_mask(
                    [geom],
                    out_shape=a_arr.shape,
                    transform=win_tr,
                    invert=True,
                    all_touched=all_touched,
                )
                valid_a = _valid_mask(a_arr, src_a.nodata)

                if reader_b is not None:
                    b_arr = reader_b.read(band_b, window=win).astype(np.float64, copy=False)
                    valid_b = _valid_mask(b_arr, nd_b_cmp)
                    mask = inside & valid_a & valid_b
                    ref_arr = b_arr
                else:
                    ref_arr = _reference_grid_for_polygon(
                        a_arr,
                        valid_a,
                        geom,
                        win_tr,
                        reference_mode=ref_mode,
                        base_elevation=base_elev,
                    )
                    mask = inside & valid_a & np.isfinite(ref_arr)

                n_valid = int(mask.sum())
                if n_valid == 0:
                    results.append(
                        {
                            "valid_cells": 0,
                            "area_m2": 0.0,
                            "cut_m3": 0.0,
                            "fill_m3": 0.0,
                            "net_m3": 0.0,
                            "mean_diff_m": float("nan"),
                            "min_diff_m": float("nan"),
                            "max_diff_m": float("nan"),
                            "ref_elev_m": float("nan"),
                        }
                    )
                    continue

                diffs = a_arr[mask] - ref_arr[mask]
                cut_vals = -diffs[diffs < -threshold]
                fill_vals = diffs[diffs > threshold]
                cut_m3 = float(np.sum(cut_vals)) * pixel_area if cut_vals.size else 0.0
                fill_m3 = float(np.sum(fill_vals)) * pixel_area if fill_vals.size else 0.0
                net_m3 = fill_m3 - cut_m3
                area_m2 = n_valid * pixel_area
                results.append(
                    {
                        "valid_cells": n_valid,
                        "area_m2": area_m2,
                        "cut_m3": cut_m3,
                        "fill_m3": fill_m3,
                        "net_m3": net_m3,
                        "mean_diff_m": float(np.mean(diffs)),
                        "min_diff_m": float(np.min(diffs)),
                        "max_diff_m": float(np.max(diffs)),
                        "ref_elev_m": float(np.mean(ref_arr[mask])),
                    }
                )
        finally:
            if vrt_b is not None:
                vrt_b.close()
            if src_b is not None:
                src_b.close()

    out_gdf = gdf.copy()
    for col in (
        "valid_cells",
        "area_m2",
        "cut_m3",
        "fill_m3",
        "net_m3",
        "mean_diff_m",
        "min_diff_m",
        "max_diff_m",
        "ref_elev_m",
    ):
        out_gdf[col] = [r[col] for r in results]

    out_gpkg = Path(scoped_file(ctx, "zonal_volume.gpkg"))
    out_csv = Path(scoped_file(ctx, "zonal_volume.csv"))
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)

    tmp_gpkg = out_gpkg.with_name("zonal_volume.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            out_gdf, str(tmp_gpkg), driver="GPKG", layer=out_gpkg.stem
        )
        tmp_gpkg.replace(out_gpkg)
    finally:
        if tmp_gpkg.exists():
            tmp_gpkg.unlink(missing_ok=True)

    geom_col = out_gdf.geometry.name if hasattr(out_gdf, "geometry") else "geometry"
    attr_cols = [c for c in out_gdf.columns if c != geom_col]
    tmp_csv = out_csv.with_name("zonal_volume.tmp.csv")
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(attr_cols)
            for _, row in out_gdf[attr_cols].iterrows():
                formatted = []
                for col in attr_cols:
                    val = row[col]
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        formatted.append("")
                    elif isinstance(val, float):
                        formatted.append(f"{val:.6f}")
                    else:
                        formatted.append(val)
                writer.writerow(formatted)
        tmp_csv.replace(out_csv)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    prov_gpkg = provenance.build_provenance(ctx, "zonal_volume.gpkg")
    provenance.embed_gpkg_metadata(out_gpkg, prov_gpkg)
    prov_csv = provenance.build_provenance(ctx, "zonal_volume.csv")
    extra_meta = {
        "surface_a": str(a_path),
        "surface_b": str(b_path) if b_path else None,
        "polygons": str(v_path),
        "reference_mode": "surface_b" if b_path else ref_mode,
        "threshold": threshold,
        "count": len(out_gdf),
    }
    provenance.write_sidecar(out_gpkg, prov_gpkg, extra_meta)
    provenance.write_sidecar(out_csv, prov_csv, extra_meta)

    payload: dict = {
        "file": str(out_gpkg),
        "csv": str(out_csv),
        "kind": "Zonal Cut/Fill Volume",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
