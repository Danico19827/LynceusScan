# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Vertical Datum & GCP Accuracy Check.

Tile task: shifts Z by a constant offset (``z_shift_m``) and/or a bilinearly
sampled GeoTIFF geoid undulation grid (``geoid_grid_path``), reprojecting XY
into the geoid CRS automatically when needed.

Barrier task: if a GCP vector layer is wired, compares the shifted point cloud
against reference checkpoints (ASPRS vertical accuracy: ``count``, ``bias_m``,
``mae_m``, ``rmse_z_m``, ``accuracy_95_m = 1.96 * rmse_z``) and writes
``gcp_accuracy.csv`` (plus per-checkpoint ``gcp_residuals.csv``).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes._paths import scoped_dir, scoped_file
from lynceus.nodes._point_source import (
    GROUND_CLASS,
    _copy_with_sidecar,
    clean_crs,
    clean_out_path,
    point_src,
    quality_mask,
    read_cloud,
    write_clean_laz,
)
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.terrain.vertical_datum"
NODE_NAME = "Vertical Datum & GCP Check"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Vertical Datum & GCP Check</b> -- Geoid Shift & ASPRS Accuracy<br><br>"
    "Transforms LiDAR elevations using a constant vertical shift and/or a "
    "GeoTIFF geoid undulation grid (for example converting ellipsoidal heights "
    "to orthometric elevations), and optionally audits vertical accuracy "
    "against surveyed Ground Control Points (GCPs).<br><br>"
    "<b>How it works:</b> Samples the optional geoid GeoTIFF bilinearly at "
    "every point (reprojecting XY automatically if the geoid CRS differs) and "
    "applies any constant offset. When a <i>GCPs</i> vector layer is wired, "
    "the node compares checkpoints against nearby ground returns and outputs "
    "an ASPRS vertical accuracy table (bias, MAE, RMSEz, and 95% accuracy)."
    "<br><br>"
    "<b>Tips:</b> Leave <i>Geoid undulation grid</i> empty for a pure "
    "constant vertical shift, or leave both shift and geoid at zero/empty to "
    "run a read-only GCP accuracy audit."
)

INPUTS = (
    PortType.POINT_CLOUD,
    PortDef(PortType.VECTOR, name="GCPs", required=False),
)
OUTPUTS = (
    PortType.POINT_CLOUD,
    PortType.TABLE,
)

PROCESSING_SPECS = {
    "tile_task": "tile_vertical_datum",
    "barrier_task": "barrier_vertical_datum",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "vertical_datum",
    "output_files": {"table": "gcp_accuracy.csv"},
    "input_globs": ("vertical_datum/**/*.laz",),
    "output_globs": (
        "vertical_datum/**/*.laz",
        "gcp_accuracy.csv",
        "gcp_residuals.csv",
    ),
    "config_schema": {
        "z_shift_m": {
            "type": "float",
            "default": 0.0,
            "minimum": -1000.0,
            "maximum": 1000.0,
            "label": "Constant vertical shift (m)",
            "description": "Constant elevation offset in meters added to every point's Z coordinate.",
            "impact": "Positive values raise the cloud; negative values lower it. Combined with the geoid adjustment when both are set.",
            "group": "Vertical Datum",
        },
        "geoid_grid_path": {
            "type": "str",
            "default": "",
            "label": "Geoid undulation grid (GeoTIFF)",
            "description": "Optional path to a GeoTIFF geoid model (undulation N in meters) sampled bilinearly at every point.",
            "impact": "Reprojects point XY automatically if the geoid grid uses a different CRS (such as WGS84 geographic).",
            "group": "Vertical Datum",
        },
        "geoid_operation": {
            "type": "str",
            "default": "subtract",
            "label": "Geoid conversion direction",
            "options": [
                ("Ellipsoidal to orthometric (H = h - N)", "subtract"),
                ("Orthometric to ellipsoidal (h = H + N)", "add"),
            ],
            "option_hints": {
                "subtract": "Standard GNSS LiDAR conversion: subtracts geoid undulation N from ellipsoidal height h to obtain orthometric elevation H.",
                "add": "Reverse conversion: adds geoid undulation N to orthometric elevation H to recover ellipsoidal height h.",
            },
            "description": "Whether the sampled geoid undulation is subtracted from or added to Z.",
            "impact": "Almost all UAV/airborne GNSS surveys record ellipsoidal heights and need H = h - N.",
            "group": "Vertical Datum",
        },
        "z_field": {
            "type": "str",
            "default": "z",
            "label": "GCP elevation column",
            "description": "Attribute column in the wired GCP vector layer holding surveyed checkpoint elevations in meters.",
            "impact": "Falls back to 3D point Z geometry if the column is absent and checkpoints carry 3D coordinates.",
            "group": "GCP Accuracy Check",
        },
        "gcp_search_radius_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.1,
            "maximum": 50.0,
            "label": "GCP search radius (m)",
            "description": "Maximum horizontal distance in meters around each checkpoint to gather nearby LiDAR returns.",
            "impact": "Smaller radii (0.5-2 m) give stricter comparisons on dense ground clouds; widen slightly for sparse terrain.",
            "group": "GCP Accuracy Check",
        },
        "gcp_use_ground_only": {
            "type": "bool",
            "default": True,
            "label": "Compare GCPs against ground points only",
            "description": "Restricts checkpoint elevation comparison to ASPRS class 2 ground points when available.",
            "impact": "Prevents canopy or building points above a checkpoint from skewing RMSEz. Automatically falls back to all points if the cloud has no class 2 returns.",
            "group": "GCP Accuracy Check",
            "advanced": True,
        },
    },
}

_SAMPLE_BLOCK = 524_288


def _tile_crs_str(header, ctx: dict) -> str | None:
    """Resolve CRS string from LAS header first, falling back to ctx['crs']."""
    try:
        parsed = header.parse_crs()
        if parsed is not None:
            return str(parsed)
    except Exception:
        pass
    return clean_crs(ctx.get("crs"))


def _sample_geoid_bilinear(
    xs,
    ys,
    geoid_path: str,
    cloud_crs: str | None,
):
    """Bilinearly sample a single-band geoid GeoTIFF with optional CRS transform.

    Points strictly inside the raster bounds (including the half-pixel outer
    ring) are edge-clamped so smooth geoid surfaces never drop boundary points.
    Points outside the raster footprint return NaN.
    """
    import numpy as np
    import pyproj
    import rasterio
    from rasterio.windows import Window

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    out = np.full(xs.shape, np.nan, dtype=np.float64)
    if xs.size == 0:
        return out

    with rasterio.open(str(geoid_path)) as src:
        tr = src.transform
        if tr.b != 0 or tr.d != 0:
            raise RuntimeError(f"{NODE_ID}: rotated geoid grid is unsupported")
        width, height = src.width, src.height
        nodata = src.nodata
        raster_crs = src.crs

        gx, gy = xs, ys
        if raster_crs is not None and cloud_crs:
            src_c = pyproj.CRS.from_user_input(cloud_crs)
            dst_c = pyproj.CRS.from_user_input(raster_crs)
            if src_c != dst_c:
                transformer = pyproj.Transformer.from_crs(
                    src_c, dst_c, always_xy=True
                )
                gx, gy = transformer.transform(xs, ys)
                gx = np.asarray(gx, dtype=np.float64)
                gy = np.asarray(gy, dtype=np.float64)

        left, bottom, right, top = src.bounds
        in_bbox = (
            np.isfinite(gx)
            & np.isfinite(gy)
            & (gx >= left)
            & (gx <= right)
            & (gy >= bottom)
            & (gy <= top)
        )
        if not in_bbox.any():
            return out

        def _cell_pos(bx: np.ndarray, by: np.ndarray):
            cols_f = (bx - tr.c) / tr.a - 0.5
            if tr.e > 0:
                rows_f = (by - tr.f) / tr.e - 0.5
            else:
                rows_f = (tr.f - by) / (-tr.e) - 0.5
            return cols_f, rows_f

        idx_in = np.flatnonzero(in_bbox)
        bx_all = gx[idx_in]
        by_all = gy[idx_in]
        cf_all, rf_all = _cell_pos(bx_all, by_all)
        cf_clamped = np.clip(cf_all, 0.0, max(0.0, float(width - 1)))
        rf_clamped = np.clip(rf_all, 0.0, max(0.0, float(height - 1)))

        c0 = max(0, int(np.floor(cf_clamped.min())))
        r0 = max(0, int(np.floor(rf_clamped.min())))
        c1 = min(width - 1, int(np.ceil(cf_clamped.max())))
        r1 = min(height - 1, int(np.ceil(rf_clamped.max())))
        if c1 < c0 or r1 < r0:
            return out

        band = src.read(
            1, window=Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        ).astype(np.float64)
        valid = np.isfinite(band)
        if nodata is not None and math.isfinite(float(nodata)):
            valid &= band != float(nodata)
        band[~valid] = np.nan

        bh, bw = band.shape
        for lo in range(0, idx_in.size, _SAMPLE_BLOCK):
            hi = min(idx_in.size, lo + _SAMPLE_BLOCK)
            cf = cf_clamped[lo:hi] - c0
            rf = rf_clamped[lo:hi] - r0
            x0 = np.floor(cf).astype(np.int64)
            y0 = np.floor(rf).astype(np.int64)
            x1 = np.minimum(x0 + 1, bw - 1)
            y1 = np.minimum(y0 + 1, bh - 1)
            fx = cf - x0
            fy = rf - y0
            ok = valid[y0, x0] & valid[y0, x1] & valid[y1, x0] & valid[y1, x1]
            if not ok.any():
                continue
            hit = np.flatnonzero(ok)
            ax, ay = x0[hit], y0[hit]
            bx_i, by_i = x1[hit], y1[hit]
            fx_i, fy_i = fx[hit], fy[hit]
            val = (
                band[ay, ax] * (1.0 - fx_i) * (1.0 - fy_i)
                + band[ay, bx_i] * fx_i * (1.0 - fy_i)
                + band[by_i, ax] * (1.0 - fx_i) * fy_i
                + band[by_i, bx_i] * fx_i * fy_i
            )
            out[idx_in[lo + hit]] = val
    return out


def tile_vertical_datum(tile: dict, ctx: dict) -> dict:
    """Apply constant Z shift and/or GeoTIFF geoid vertical adjustment per tile."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance

    out_path = clean_out_path(tile, ctx, "vertical_datum")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    z_shift = float(ctx.get("z_shift_m", 0.0) or 0.0)
    geoid_path = str(ctx.get("geoid_grid_path") or "").strip()
    geoid_op = str(ctx.get("geoid_operation", "subtract") or "subtract").strip().lower()
    if geoid_op not in ("subtract", "add"):
        raise ValueError(
            f"{NODE_ID}: unknown geoid_operation {geoid_op!r} (expected 'subtract' or 'add')"
        )
    if geoid_path and not Path(geoid_path).is_file():
        raise RuntimeError(f"{NODE_ID}: geoid grid GeoTIFF not found: {geoid_path}")

    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    src = point_src(tile, ctx)

    if z_shift == 0.0 and not geoid_path:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": NODE_ID,
            "output": out_path,
            "shifted": 0,
        }

    cloud, header, scales, offsets = read_cloud(src)
    if cloud.shape[0] == 0:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": NODE_ID,
            "output": out_path,
            "warnings": [
                f"{tile['tile_id']}: no points in source; empty tile written"
            ],
        }

    record = laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )
    x = np.asarray(record.x, dtype=np.float64)
    y = np.asarray(record.y, dtype=np.float64)
    z = np.asarray(record.z, dtype=np.float64).copy()
    warnings: list[str] = []

    if geoid_path:
        cloud_crs = _tile_crs_str(header, ctx)
        undulation = _sample_geoid_bilinear(x, y, geoid_path, cloud_crs)
        valid = np.isfinite(undulation)
        sign = -1.0 if geoid_op == "subtract" else 1.0
        if valid.any():
            z[valid] = z[valid] + sign * undulation[valid]
        missing = int((~valid).sum())
        if missing:
            warnings.append(
                f"{tile['tile_id']}: {missing} point(s) fell outside geoid grid "
                "coverage or on NoData pixels (geoid adjustment skipped for them)."
            )

    if z_shift != 0.0:
        z = z + z_shift

    # Guard against int32 overflow if a large vertical shift moves Z far from offset.
    new_offsets = offsets.copy()
    z_scale = float(scales[2]) if scales[2] else 0.001
    z_min, z_max = float(np.min(z)), float(np.max(z))
    if (
        abs(z_min - new_offsets[2]) / z_scale > 2.0e9
        or abs(z_max - new_offsets[2]) / z_scale > 2.0e9
    ):
        new_offsets[2] = float(np.floor(z_min))

    if not np.array_equal(new_offsets, offsets):
        new_rec = laspy.ScaleAwarePointRecord(
            cloud.copy(), header.point_format, scales=scales, offsets=new_offsets
        )
        new_rec.x = x
        new_rec.y = y
        new_rec.z = z
        out_cloud = new_rec.array
    else:
        record.z = z
        out_cloud = cloud

    write_clean_laz(out_path, out_cloud, header, scales, new_offsets, metadata=prov_doc)
    result: dict = {
        "tile_id": tile["tile_id"],
        "node": NODE_ID,
        "output": out_path,
        "shifted": int(z.size),
    }
    if warnings:
        result["warnings"] = warnings
    return result


def _load_gcp_points(
    vector_path: str,
    z_field: str,
    target_crs: str | None,
) -> list[tuple[str, float, float, float]]:
    """Read GCP vector features as ``(gcp_id, x, y, z_ref)`` in ``target_crs``."""
    import pyogrio
    import pyproj

    path = Path(vector_path)
    if not path.is_file():
        raise RuntimeError(f"{NODE_ID}: GCP vector file not found: {vector_path}")
    gdf = pyogrio.read_dataframe(str(path))
    if gdf.empty:
        raise RuntimeError(f"{NODE_ID}: GCP vector layer contains 0 features")

    valid_geom = gdf.geometry.notna() & ~gdf.geometry.is_empty
    gdf = gdf.loc[valid_geom].copy()
    if gdf.empty:
        raise RuntimeError(f"{NODE_ID}: GCP vector layer has only empty geometries")

    if target_crs and gdf.crs is not None:
        src_crs = pyproj.CRS.from_user_input(gdf.crs)
        dst_crs = pyproj.CRS.from_user_input(target_crs)
        if src_crs != dst_crs:
            gdf = gdf.to_crs(dst_crs)

    cols_lower = {str(c).lower(): str(c) for c in gdf.columns if c != "geometry"}
    resolved_z_col: str | None = None
    if z_field:
        if z_field in gdf.columns:
            resolved_z_col = z_field
        elif z_field.lower() in cols_lower:
            resolved_z_col = cols_lower[z_field.lower()]

    id_col = None
    for cand in ("id", "gcp_id", "name", "point_id", "code"):
        if cand in cols_lower:
            id_col = cols_lower[cand]
            break

    gcps: list[tuple[str, float, float, float]] = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        pt = geom if getattr(geom, "geom_type", "") == "Point" else geom.centroid
        gx = float(pt.x)
        gy = float(pt.y)
        gz: float | None = None
        if resolved_z_col is not None:
            raw_z = row[resolved_z_col]
            if raw_z is not None and str(raw_z).strip() != "":
                try:
                    val = float(raw_z)
                    if math.isfinite(val):
                        gz = val
                except (TypeError, ValueError):
                    gz = None
        if gz is None and getattr(pt, "has_z", False):
            val = float(pt.z)
            if math.isfinite(val):
                gz = val
        if gz is None:
            continue
        gcp_id = str(row[id_col]) if id_col is not None else f"GCP_{idx}"
        gcps.append((gcp_id, gx, gy, gz))

    if not gcps:
        avail = [str(c) for c in gdf.columns if c != "geometry"]
        raise RuntimeError(
            f"{NODE_ID}: no valid GCP elevations found using z_field={z_field!r} "
            f"(available columns: {avail})"
        )
    return gcps


def _discover_shifted_tiles(ctx: dict) -> list[Path]:
    """Return sorted shifted tile paths written by ``tile_vertical_datum``."""
    vdir = scoped_dir(ctx, "vertical_datum")
    ext = str(ctx.get("intermediate_ext", "laz") or "laz")
    paths = sorted(vdir.glob(f"*.{ext}"))
    if not paths:
        paths = sorted(vdir.glob("*.laz")) + sorted(vdir.glob("*.las"))
    return paths


def _collect_cloud_near_gcps(
    tile_paths: list[Path],
    gcp_xy,
    radius_m: float,
    ground_only: bool,
):
    """Gather shifted cloud points near GCPs from tile headers + streaming chunks."""
    import laspy
    import numpy as np

    from lynceus.processing.tiler import _laz_backend

    backend = _laz_backend()
    gx_min = float(np.min(gcp_xy[:, 0])) - radius_m
    gx_max = float(np.max(gcp_xy[:, 0])) + radius_m
    gy_min = float(np.min(gcp_xy[:, 1])) - radius_m
    gy_max = float(np.max(gcp_xy[:, 1])) + radius_m

    ground_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    all_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cloud_crs: str | None = None

    for tile_path in tile_paths:
        with laspy.open(str(tile_path), laz_backend=backend) as reader:
            hdr = reader.header
            if cloud_crs is None:
                try:
                    parsed = hdr.parse_crs()
                    if parsed is not None:
                        cloud_crs = str(parsed)
                except Exception:
                    pass
            if int(hdr.point_count) == 0:
                continue
            if (
                float(hdr.maxs[0]) < gx_min
                or float(hdr.mins[0]) > gx_max
                or float(hdr.maxs[1]) < gy_min
                or float(hdr.mins[1]) > gy_max
            ):
                continue
            dims = set(hdr.point_format.dimension_names)
            has_class = "classification" in dims
            for chunk in reader.chunk_iterator(2_000_000):
                x = np.asarray(chunk.x, dtype=np.float64)
                y = np.asarray(chunk.y, dtype=np.float64)
                mask = (
                    (x >= gx_min)
                    & (x <= gx_max)
                    & (y >= gy_min)
                    & (y <= gy_max)
                )
                vendor = quality_mask(chunk)
                if vendor is not None:
                    mask &= vendor
                if not mask.any():
                    continue
                xm = x[mask]
                ym = y[mask]
                zm = np.asarray(chunk.z, dtype=np.float64)[mask]
                if ground_only and has_class:
                    cls = np.asarray(chunk.classification)[mask]
                    gm = cls == GROUND_CLASS
                    if gm.any():
                        ground_parts.append((xm[gm], ym[gm], zm[gm]))
                all_parts.append((xm, ym, zm))

    used_ground = False
    if ground_only and ground_parts:
        parts = ground_parts
        used_ground = True
    else:
        parts = all_parts
    if not parts:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            used_ground,
            cloud_crs,
        )
    px = np.concatenate([p[0] for p in parts])
    py = np.concatenate([p[1] for p in parts])
    pz = np.concatenate([p[2] for p in parts])
    return px, py, pz, used_ground, cloud_crs


def barrier_vertical_datum(ctx: dict) -> dict:
    """Compute ASPRS vertical accuracy against wired GCPs and write ``gcp_accuracy.csv``."""
    import laspy
    import numpy as np
    from scipy.spatial import cKDTree

    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    out_csv = scoped_file(ctx, "gcp_accuracy.csv")
    prov_doc = provenance.build_provenance(ctx, "gcp_accuracy.csv")

    summary_fields = [
        "count",
        "unmatched_gcps",
        "bias_m",
        "mae_m",
        "rmse_z_m",
        "std_z_m",
        "min_error_m",
        "max_error_m",
        "accuracy_95_m",
    ]

    vector_path = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    if not vector_path:
        with Path(out_csv).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerow(
                {
                    "count": 0,
                    "unmatched_gcps": 0,
                    "bias_m": "",
                    "mae_m": "",
                    "rmse_z_m": "",
                    "std_z_m": "",
                    "min_error_m": "",
                    "max_error_m": "",
                    "accuracy_95_m": "",
                }
            )
        provenance.write_sidecar(out_csv, prov_doc, {"gcps_connected": False})
        return {
            "file": out_csv,
            "kind": "Table",
            "node": NODE_ID,
            "count": 0,
            "warnings": [
                "No GCPs vector layer connected; vertical datum shift applied without GCP accuracy check."
            ],
        }

    tile_paths = _discover_shifted_tiles(ctx)
    if not tile_paths:
        raise RuntimeError(f"{NODE_ID}: no shifted point-cloud tiles found for GCP check")

    # Resolve target CRS from first tile header or session ctx before reading GCPs.
    target_crs = clean_crs(ctx.get("crs"))
    for tp in tile_paths:
        try:
            with laspy.open(str(tp), laz_backend=_laz_backend()) as reader:
                parsed = reader.header.parse_crs()
                if parsed is not None:
                    target_crs = str(parsed)
                    break
        except Exception:
            continue

    z_field = str(ctx.get("z_field", "z") or "z").strip()
    radius_m = float(ctx.get("gcp_search_radius_m", 2.0) or 2.0)
    ground_only = bool(ctx.get("gcp_use_ground_only", True))

    gcps = _load_gcp_points(vector_path, z_field, target_crs)
    gcp_xy = np.array([[g[1], g[2]] for g in gcps], dtype=np.float64)

    px, py, pz, used_ground, _ = _collect_cloud_near_gcps(
        tile_paths, gcp_xy, radius_m, ground_only
    )
    warnings: list[str] = []
    if ground_only and not used_ground and px.size > 0:
        warnings.append(
            "No ground (class 2) points found near GCPs; accuracy computed against all nearby points."
        )

    residuals_rows: list[dict] = []
    dz_list: list[float] = []
    unmatched = 0

    if px.size > 0:
        tree = cKDTree(np.column_stack((px, py)))
        k_query = min(8, int(px.size))
        dists, idxs = tree.query(gcp_xy, k=k_query, distance_upper_bound=radius_m)
        if k_query == 1:
            dists = dists[:, np.newaxis]
            idxs = idxs[:, np.newaxis]

        for row_i, (gcp_id, gx, gy, gz_ref) in enumerate(gcps):
            d_row = dists[row_i]
            i_row = idxs[row_i]
            ok = np.isfinite(d_row) & (i_row < px.size) & (d_row <= radius_m)
            if not ok.any():
                unmatched += 1
                residuals_rows.append(
                    {
                        "gcp_id": gcp_id,
                        "x": f"{gx:.4f}",
                        "y": f"{gy:.4f}",
                        "z_gcp": f"{gz_ref:.4f}",
                        "z_cloud": "",
                        "dz_m": "",
                        "nearest_dist_m": "",
                        "neighbors_used": 0,
                    }
                )
                continue
            d_ok = d_row[ok]
            z_ok = pz[i_row[ok]]
            if float(d_ok[0]) < 1e-9:
                z_est = float(z_ok[0])
            else:
                w = 1.0 / (d_ok * d_ok)
                z_est = float(np.sum(w * z_ok) / np.sum(w))
            dz = z_est - gz_ref
            dz_list.append(dz)
            residuals_rows.append(
                {
                    "gcp_id": gcp_id,
                    "x": f"{gx:.4f}",
                    "y": f"{gy:.4f}",
                    "z_gcp": f"{gz_ref:.4f}",
                    "z_cloud": f"{z_est:.4f}",
                    "dz_m": f"{dz:.6f}",
                    "nearest_dist_m": f"{float(d_ok[0]):.4f}",
                    "neighbors_used": int(d_ok.size),
                }
            )
    else:
        unmatched = len(gcps)
        for gcp_id, gx, gy, gz_ref in gcps:
            residuals_rows.append(
                {
                    "gcp_id": gcp_id,
                    "x": f"{gx:.4f}",
                    "y": f"{gy:.4f}",
                    "z_gcp": f"{gz_ref:.4f}",
                    "z_cloud": "",
                    "dz_m": "",
                    "nearest_dist_m": "",
                    "neighbors_used": 0,
                }
            )

    count = len(dz_list)
    if count > 0:
        dz_arr = np.asarray(dz_list, dtype=np.float64)
        bias_m = float(np.mean(dz_arr))
        mae_m = float(np.mean(np.abs(dz_arr)))
        rmse_z_m = float(np.sqrt(np.mean(dz_arr * dz_arr)))
        std_z_m = float(np.std(dz_arr, ddof=1)) if count > 1 else 0.0
        min_err = float(np.min(dz_arr))
        max_err = float(np.max(dz_arr))
        accuracy_95_m = float(1.96 * rmse_z_m)
    else:
        bias_m = mae_m = rmse_z_m = std_z_m = min_err = max_err = accuracy_95_m = math.nan
        warnings.append(
            f"No LiDAR points found within {radius_m:g} m of any of the {len(gcps)} GCPs."
        )

    if unmatched and count > 0:
        warnings.append(
            f"{unmatched} of {len(gcps)} GCP(s) had no points within {radius_m:g} m and were excluded."
        )

    def _fmt(val: float) -> str:
        return f"{val:.6f}" if math.isfinite(val) else ""

    with Path(out_csv).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerow(
            {
                "count": count,
                "unmatched_gcps": unmatched,
                "bias_m": _fmt(bias_m),
                "mae_m": _fmt(mae_m),
                "rmse_z_m": _fmt(rmse_z_m),
                "std_z_m": _fmt(std_z_m),
                "min_error_m": _fmt(min_err),
                "max_error_m": _fmt(max_err),
                "accuracy_95_m": _fmt(accuracy_95_m),
            }
        )

    residuals_csv = scoped_file(ctx, "gcp_residuals.csv")
    with Path(residuals_csv).open("w", newline="", encoding="utf-8") as fh:
        res_writer = csv.DictWriter(
            fh,
            fieldnames=[
                "gcp_id",
                "x",
                "y",
                "z_gcp",
                "z_cloud",
                "dz_m",
                "nearest_dist_m",
                "neighbors_used",
            ],
        )
        res_writer.writeheader()
        res_writer.writerows(residuals_rows)

    summary_meta = {
        "count": count,
        "unmatched_gcps": unmatched,
        "bias_m": bias_m if math.isfinite(bias_m) else None,
        "mae_m": mae_m if math.isfinite(mae_m) else None,
        "rmse_z_m": rmse_z_m if math.isfinite(rmse_z_m) else None,
        "accuracy_95_m": accuracy_95_m if math.isfinite(accuracy_95_m) else None,
        "used_ground_only": used_ground,
    }
    provenance.write_sidecar(out_csv, prov_doc, summary_meta)

    payload: dict = {
        "file": out_csv,
        "residuals_csv": residuals_csv,
        "kind": "Table",
        "node": NODE_ID,
        "count": count,
        "bias_m": bias_m if math.isfinite(bias_m) else None,
        "mae_m": mae_m if math.isfinite(mae_m) else None,
        "rmse_z_m": rmse_z_m if math.isfinite(rmse_z_m) else None,
        "accuracy_95_m": accuracy_95_m if math.isfinite(accuracy_95_m) else None,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
