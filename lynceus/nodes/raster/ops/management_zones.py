# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Management Zones (multivariate raster zoning + machinery filter)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.management_zones"
NODE_NAME = "Management Zones"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Management Zones</b> -- Multivariate Precision Agronomy Zoning<br><br>"
    "Clusters 1 to 6 aligned raster layers (NDVI, yield, elevation, moisture, "
    "soil EC, etc.) into <code>k</code> homogeneous management zones using "
    "z-score normalization and K-Means, Quantiles, or Equal Intervals.<br><br>"
    "<b>How it works:</b> Aligns all input layers to Layer 1's grid, optionally "
    "clips to an AOI polygon, classifies pixels into zones <code>1..k</code> "
    "(ordered from lowest to highest composite score), smooths small specks by "
    "machinery-width area, and outputs a styled GeoTIFF, GeoPackage polygons, "
    "and a per-zone CSV summary table.<br><br>"
    "<b>Tips:</b> Set <b>Minimum zone patch area</b> to match your spreader or "
    "sprayer boom width squared so zones are operationally actionable."
)

MAX_ZONE_LAYERS = 6
_VECTOR_EXTS = {".gpkg", ".geojson", ".json", ".shp", ".fgb"}

_ZONE_PALETTE = (
    "#d7191c",
    "#fdae61",
    "#ffffbf",
    "#a6d96a",
    "#1a9641",
    "#2b83ba",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
    "#1f78b4",
)

INPUTS = (
    PortDef(PortType.VECTOR, name="AOI", required=False),
    PortDef(PortType.RASTER, name="Layer 1", dynamic=True),
    PortDef(PortType.RASTER, name="Layer 2", required=False, dynamic=True),
)
OUTPUTS = (PortType.RASTER, PortType.VECTOR, PortType.TABLE)

PROCESSING_SPECS = {
    "barrier_task": "barrier_management_zones",
    "output_ports": ("raster", "vector", "table"),
    "output_files": {
        "raster": "management_zones.tif",
        "vector": "management_zones.gpkg",
        "table": "management_zones.csv",
    },
    "output_port": "raster",
    "output_globs": (
        "management_zones.tif",
        "management_zones.gpkg",
        "management_zones.csv",
    ),
    "qml": {"management_zones.tif": {"self_styled": True}},
    "memory_factor": 4.0,
    "merge_copies": 4.0,
    "merge_cell_bytes": 8,
    "config_schema": {
        "num_zones": {
            "type": "int",
            "default": 3,
            "minimum": 2,
            "maximum": 12,
            "label": "Number of management zones (k)",
            "description": "Target number of homogeneous zones to generate (2 to 12).",
            "impact": "3 to 5 zones are standard for variable-rate seeding and fertilization.",
            "group": "Clustering",
        },
        "method": {
            "type": "str",
            "default": "kmeans",
            "label": "Zoning method",
            "options": [
                ("K-Means multivariable clustering (recommended)", "kmeans"),
                ("Quantiles (equal-area classes)", "quantiles"),
                ("Equal Interval (fixed score steps)", "equal_interval"),
            ],
            "option_hints": {
                "kmeans": "Groups pixels in multi-layer z-score space using deterministic K-Means++.",
                "quantiles": "Splits the standardized composite index into equal-area percentile zones.",
                "equal_interval": "Divides the composite score range into equal-width classes.",
            },
            "description": "Algorithm used to partition standardized raster layers into zones 1..k.",
            "impact": "K-Means captures multi-layer patterns directly; Quantiles guarantees balanced zone areas.",
            "group": "Clustering",
        },
        "seed": {
            "type": "int",
            "default": 42,
            "minimum": 0,
            "maximum": 999999,
            "label": "Random seed (K-Means)",
            "description": "Fixed RNG seed making K-Means initialization 100% reproducible.",
            "impact": "Keep fixed for repeatable prescriptions across runs.",
            "group": "Clustering",
            "visible_when": {"method": "kmeans"},
        },
        "modal_radius_px": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 10,
            "label": "Modal smoothing radius (pixels)",
            "description": "Applies a majority-vote filter of radius r pixels (0 = disabled) to smooth jagged boundaries.",
            "impact": "Radius 1 or 2 reduces isolated noise before polygonization.",
            "group": "Machinery Filter",
        },
        "min_zone_area_m2": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1e12,
            "label": "Minimum zone patch area (m²)",
            "description": "Merges patches smaller than this area into their largest adjacent zone via sieve (0 = disabled).",
            "impact": "Set to machinery boom width squared (e.g. 400 m² for a 20 m sprayer) for field-ready zones.",
            "group": "Machinery Filter",
        },
        "simplify_tol_m": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 10000.0,
            "label": "Polygon simplify tolerance (m)",
            "description": "Topology-preserving vertex simplification for exported zone polygons (0 = exact pixels).",
            "impact": "Produces smoother prescription boundaries with fewer vertices.",
            "group": "Output",
        },
        "nodata_value": {
            "type": "int",
            "default": -9999,
            "minimum": -32768,
            "maximum": 32767,
            "label": "No-data integer value",
            "description": "Integer marker written outside the valid area or AOI.",
            "impact": "Keep -9999 (zones are numbered 1..k).",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _resolve_inputs(ctx: dict) -> tuple[list[Path], Path | None]:
    """Extract ordered raster layer paths (1..6) and optional AOI vector path."""
    aoi_path: Path | None = None
    vec_raw = str(ctx.get("vector_path") or "").strip()
    if vec_raw:
        vp = Path(vec_raw)
        if not vp.is_file():
            raise RuntimeError(f"Management Zones: AOI vector file not found: {vec_raw}")
        aoi_path = vp

    rasters: list[Path] = []
    seen: set[str] = set()
    for pos in range(12):
        key = f"in{pos}_path"
        raw = str(ctx.get(key) or "").strip()
        if not raw:
            continue
        ptype = str(ctx.get(f"in{pos}_type") or "").strip().lower()
        p = Path(raw)
        is_vec = ptype == "vector" or p.suffix.lower() in _VECTOR_EXTS
        if is_vec:
            if aoi_path is None:
                if not p.is_file():
                    raise RuntimeError(f"Management Zones: AOI vector file not found: {raw}")
                aoi_path = p
            continue
        if not p.is_file():
            raise RuntimeError(f"Management Zones: input raster not found: {raw}")
        resolved = str(p.resolve())
        if resolved not in seen:
            seen.add(resolved)
            rasters.append(p)

    if not rasters:
        single = str(ctx.get("raster_path") or ctx.get("imagery_path") or "").strip()
        if single:
            p = Path(single)
            if not p.is_file():
                raise RuntimeError(f"Management Zones: input raster not found: {single}")
            rasters.append(p)

    return rasters, aoi_path


def _same_grid(src_a, src_b) -> bool:
    if int(src_a.width) != int(src_b.width) or int(src_a.height) != int(src_b.height):
        return False
    if src_a.crs != src_b.crs:
        return False
    return bool(src_a.transform.almost_equals(src_b.transform, precision=1e-6))


def _modal_filter_zones(zones, valid_mask, radius: int, num_zones: int, nodata: int):
    """Fast vectorized majority-vote smoothing over (2r+1)x(2r+1) window."""
    import numpy as np
    from scipy.ndimage import uniform_filter

    if radius <= 0 or not valid_mask.any():
        return zones
    size = 2 * radius + 1
    best_count = np.full(zones.shape, -1.0, dtype=np.float32)
    best_zone = zones.copy()
    for zid in range(1, num_zones + 1):
        indicator = ((zones == zid) & valid_mask).astype(np.float32)
        score = uniform_filter(indicator, size=size, mode="nearest")
        better = valid_mask & (score > best_count)
        best_count[better] = score[better]
        best_zone[better] = zid
    best_zone[~valid_mask] = nodata
    return best_zone


def _assign_zones(
    z_matrix,
    *,
    num_zones: int,
    method: str,
    seed: int,
):
    """Classify valid pixels (N x M standardized matrix) into ordered labels 1..k."""
    import numpy as np
    from scipy.cluster.vq import kmeans2

    n_samples = int(z_matrix.shape[0])
    composite = np.mean(z_matrix, axis=1)

    if n_samples == 0:
        return np.empty(0, dtype=np.int16)

    if method == "kmeans":
        eff_k = min(num_zones, n_samples)
        if eff_k <= 1:
            return np.ones(n_samples, dtype=np.int16)
        rng = np.random.default_rng(int(seed))
        # Use deterministic ++ initialization; fall back to quantile bins if data collapses.
        try:
            _centroids, raw_labels = kmeans2(
                z_matrix.astype(np.float64, copy=False),
                eff_k,
                iter=25,
                minit="++",
                missing="warn",
                rng=rng,
            )
            unique_raw = np.unique(raw_labels)
            # Re-order cluster IDs by ascending mean composite score so Zone 1 = lowest.
            means = [
                (float(np.mean(composite[raw_labels == cid])), int(cid))
                for cid in unique_raw
            ]
            means.sort(key=lambda item: (item[0], item[1]))
            remap = {old_id: new_idx for new_idx, (_, old_id) in enumerate(means, start=1)}
            out = np.empty(n_samples, dtype=np.int16)
            for old_id, new_id in remap.items():
                out[raw_labels == old_id] = new_id
            return out
        except Exception:
            method = "quantiles"

    if method == "quantiles":
        edges = np.quantile(composite, np.linspace(0.0, 1.0, num_zones + 1))
        inner = edges[1:-1]
        if inner.size == 0 or float(composite.max() - composite.min()) <= 1e-12:
            return np.ones(n_samples, dtype=np.int16)
        labels = np.digitize(composite, inner, right=False) + 1
        return np.clip(labels, 1, num_zones).astype(np.int16)

    if method == "equal_interval":
        lo = float(np.min(composite))
        hi = float(np.max(composite))
        if hi - lo <= 1e-12:
            return np.ones(n_samples, dtype=np.int16)
        edges = np.linspace(lo, hi, num_zones + 1)[1:-1]
        labels = np.digitize(composite, edges, right=False) + 1
        return np.clip(labels, 1, num_zones).astype(np.int16)

    raise RuntimeError(f"Management Zones: unsupported method {method!r}")


def barrier_management_zones(ctx: dict) -> dict:
    """Cluster 1..6 rasters into management zones (GeoTIFF + GPKG + CSV)."""
    import geopandas as gpd
    import numpy as np
    import pyogrio
    import pyproj
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask, shapes, sieve
    from rasterio.vrt import WarpedVRT
    import shapely
    from shapely.geometry import shape as geom_from_geojson

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_discrete_qml
    from lynceus.processing.raster_io import _open_tiled_output, _stamp_provenance_tag

    rasters, aoi_path = _resolve_inputs(ctx)
    if not rasters:
        raise RuntimeError(
            "Management Zones requires at least one input raster wired to Layer 1"
        )
    warnings: list[str] = []
    if len(rasters) > MAX_ZONE_LAYERS:
        warnings.append(
            f"Management Zones supports up to {MAX_ZONE_LAYERS} layers; extra inputs were ignored."
        )
        rasters = rasters[:MAX_ZONE_LAYERS]

    num_zones = int(ctx.get("num_zones", 3) or 3)
    if num_zones < 2 or num_zones > 12:
        raise RuntimeError("Management Zones: num_zones must be between 2 and 12")
    method = str(ctx.get("method", "kmeans") or "kmeans").strip().lower()
    if method not in {"kmeans", "quantiles", "equal_interval"}:
        raise RuntimeError(f"Management Zones: unsupported method {method!r}")
    seed = int(ctx.get("seed", 42) if ctx.get("seed") is not None else 42)
    modal_radius = max(0, int(ctx.get("modal_radius_px", 0) or 0))
    min_zone_area = float(ctx.get("min_zone_area_m2", 0.0) or 0.0)
    if min_zone_area < 0.0 or not math.isfinite(min_zone_area):
        raise RuntimeError("Management Zones: min_zone_area_m2 must be >= 0")
    simplify_tol = float(ctx.get("simplify_tol_m", 0.0) or 0.0)
    if simplify_tol < 0.0 or not math.isfinite(simplify_tol):
        raise RuntimeError("Management Zones: simplify_tol_m must be >= 0")
    nodata = int(ctx.get("nodata_value", -9999) if ctx.get("nodata_value") is not None else -9999)
    if 1 <= nodata <= num_zones:
        raise RuntimeError(
            f"Management Zones: nodata_value ({nodata}) collides with zone IDs 1..{num_zones}"
        )

    layer_arrays: list[np.ndarray] = []
    layer_names: list[str] = []

    with rasterio.open(str(rasters[0])) as ref:
        width, height = int(ref.width), int(ref.height)
        transform = ref.transform
        crs = ref.crs
        arr0 = ref.read(1).astype(np.float64)
        valid = np.isfinite(arr0)
        if ref.nodata is not None and not (
            isinstance(ref.nodata, float) and math.isnan(ref.nodata)
        ):
            valid &= arr0 != float(ref.nodata)
        layer_arrays.append(arr0)
        layer_names.append(rasters[0].stem)

        for layer_path in rasters[1:]:
            with rasterio.open(str(layer_path)) as src_i:
                if (crs is None) != (src_i.crs is None):
                    raise RuntimeError(
                        f"Management Zones: layer {layer_path.name} disagrees on CRS presence with Layer 1"
                    )
                if _same_grid(ref, src_i):
                    arr_i = src_i.read(1).astype(np.float64)
                    v_i = np.isfinite(arr_i)
                    if src_i.nodata is not None and not (
                        isinstance(src_i.nodata, float) and math.isnan(src_i.nodata)
                    ):
                        v_i &= arr_i != float(src_i.nodata)
                else:
                    with WarpedVRT(
                        src_i,
                        crs=crs,
                        transform=transform,
                        width=width,
                        height=height,
                        resampling=Resampling.bilinear,
                        dtype="float64",
                        src_nodata=src_i.nodata,
                        nodata=np.nan,
                    ) as vrt:
                        arr_i = vrt.read(1).astype(np.float64)
                    v_i = np.isfinite(arr_i)
                valid &= v_i
                layer_arrays.append(arr_i)
                layer_names.append(layer_path.stem)

    if aoi_path is not None:
        aoi_gdf = pyogrio.read_dataframe(str(aoi_path))
        aoi_gdf = aoi_gdf.loc[aoi_gdf.geometry.notna() & ~aoi_gdf.geometry.is_empty]
        if aoi_gdf.empty:
            raise RuntimeError("Management Zones: AOI vector layer contains 0 valid geometries")
        if crs is not None and aoi_gdf.crs is not None:
            src_c = pyproj.CRS.from_user_input(aoi_gdf.crs)
            dst_c = pyproj.CRS.from_user_input(crs)
            if src_c != dst_c:
                aoi_gdf = aoi_gdf.to_crs(dst_c)
        inside_aoi = geometry_mask(
            aoi_gdf.geometry.tolist(),
            out_shape=(height, width),
            transform=transform,
            invert=True,
            all_touched=False,
        )
        valid &= inside_aoi

    pixel_area = abs(
        float(transform.a) * float(transform.e)
        - float(transform.b) * float(transform.d)
    )
    is_geographic = bool(crs is not None and crs.is_geographic)
    if is_geographic:
        warnings.append(
            "Management Zones: input CRS is geographic (degrees); area metrics use CRS squared units."
        )

    zone_grid = np.full((height, width), nodata, dtype=np.int16)
    valid_count = int(valid.sum())

    if valid_count == 0:
        warnings.append("Management Zones: no overlapping valid pixels inside AOI (all NODATA)")
    else:
        n_layers = len(layer_arrays)
        z_mat = np.empty((valid_count, n_layers), dtype=np.float64)
        for col_i, arr in enumerate(layer_arrays):
            vals = arr[valid]
            mu = float(np.mean(vals))
            sigma = float(np.std(vals, ddof=0))
            if sigma > 1e-12:
                z_mat[:, col_i] = (vals - mu) / sigma
            else:
                z_mat[:, col_i] = 0.0

        labels = _assign_zones(
            z_mat,
            num_zones=num_zones,
            method=method,
            seed=seed,
        )
        zone_grid[valid] = labels

        if modal_radius > 0:
            zone_grid = _modal_filter_zones(
                zone_grid, valid, modal_radius, num_zones, nodata
            )

        if min_zone_area > 0.0 and pixel_area > 0.0 and not is_geographic:
            sieve_px = int(round(min_zone_area / pixel_area))
            if sieve_px >= 2:
                work_i32 = zone_grid.astype(np.int32)
                sieved = sieve(
                    work_i32,
                    size=sieve_px,
                    mask=valid.astype(np.uint8),
                    connectivity=4,
                )
                zone_grid = sieved.astype(np.int16)
                zone_grid[~valid] = nodata

    out_tif = Path(scoped_file(ctx, "management_zones.tif"))
    out_gpkg = Path(scoped_file(ctx, "management_zones.gpkg"))
    out_csv = Path(scoped_file(ctx, "management_zones.csv"))
    out_tif.parent.mkdir(parents=True, exist_ok=True)

    prov_tif = provenance.build_provenance(ctx, "management_zones.tif")
    tmp_tif = out_tif.with_name(out_tif.name + ".tmp")
    try:
        with _open_tiled_output(
            tmp_tif,
            width,
            height,
            transform,
            crs,
            nodata,
            1,
            "int16",
        ) as dst:
            _stamp_provenance_tag(dst, prov_tif)
            dst.set_band_description(1, "zone_id")
            dst.write(zone_grid, 1)
        tmp_tif.replace(out_tif)
    finally:
        if tmp_tif.exists():
            tmp_tif.unlink(missing_ok=True)

    qml_entries = [
        (zid, _ZONE_PALETTE[(zid - 1) % len(_ZONE_PALETTE)], f"Zone {zid}")
        for zid in range(1, num_zones + 1)
    ]
    generate_discrete_qml(str(out_tif), qml_entries, "Management Zones")

    # Polygonize zones into GPKG.
    poly_geoms: list = []
    poly_zids: list[int] = []
    if valid_count > 0:
        for geom_dict, raw_val in shapes(
            zone_grid.astype(np.int32),
            mask=(zone_grid != nodata).astype(np.uint8),
            connectivity=4,
            transform=transform,
        ):
            zid = int(round(raw_val))
            if zid == nodata:
                continue
            geom = geom_from_geojson(geom_dict)
            if geom is None or geom.is_empty:
                continue
            if not geom.is_valid:
                geom = shapely.make_valid(geom)
            if simplify_tol > 0.0:
                geom = geom.simplify(simplify_tol, preserve_topology=True)
                if not geom.is_valid:
                    geom = shapely.make_valid(geom)
            if geom.is_empty:
                continue
            poly_geoms.append(geom)
            poly_zids.append(zid)

    if poly_geoms:
        gdf = gpd.GeoDataFrame(
            {
                "zone_id": poly_zids,
                "zone_label": [f"Zone {z}" for z in poly_zids],
            },
            geometry=poly_geoms,
            crs=crs,
        )
        gdf["area_m2"] = gdf.geometry.area.astype(float)
        gdf["area_ha"] = gdf["area_m2"] / 10_000.0
    else:
        gdf = gpd.GeoDataFrame(
            {"zone_id": [], "zone_label": [], "area_m2": [], "area_ha": []},
            geometry=gpd.GeoSeries([], crs=crs),
            crs=crs,
        )

    tmp_gpkg = out_gpkg.with_name("management_zones.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            gdf, str(tmp_gpkg), driver="GPKG", layer=out_gpkg.stem
        )
        tmp_gpkg.replace(out_gpkg)
    finally:
        if tmp_gpkg.exists():
            tmp_gpkg.unlink(missing_ok=True)

    # Per-zone CSV statistics across all layers.
    header = ["zone_id", "zone_label", "pixels", "area_m2", "area_ha", "pct_area"]
    for i in range(len(layer_arrays)):
        prefix = f"layer{i + 1}"
        header.extend([f"{prefix}_mean", f"{prefix}_std", f"{prefix}_min", f"{prefix}_max"])

    present_zones = (
        sorted(int(v) for v in np.unique(zone_grid[zone_grid != nodata]).tolist())
        if valid_count > 0
        else []
    )
    total_valid_px = int((zone_grid != nodata).sum())

    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    try:
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for zid in present_zones:
                zmask = zone_grid == zid
                px = int(zmask.sum())
                area_m2 = px * pixel_area
                area_ha = area_m2 / 10_000.0
                pct_area = (100.0 * px / total_valid_px) if total_valid_px > 0 else 0.0
                row: list[object] = [
                    zid,
                    f"Zone {zid}",
                    px,
                    f"{area_m2:.4f}",
                    f"{area_ha:.6f}",
                    f"{pct_area:.4f}",
                ]
                for arr in layer_arrays:
                    vals = arr[zmask]
                    row.extend(
                        [
                            f"{float(np.mean(vals)):.6f}",
                            f"{float(np.std(vals, ddof=0)):.6f}",
                            f"{float(np.min(vals)):.6f}",
                            f"{float(np.max(vals)):.6f}",
                        ]
                    )
                writer.writerow(row)
        tmp_csv.replace(out_csv)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    prov_gpkg = provenance.build_provenance(ctx, "management_zones.gpkg")
    provenance.embed_gpkg_metadata(out_gpkg, prov_gpkg)
    prov_csv = provenance.build_provenance(ctx, "management_zones.csv")
    extra_meta = {
        "layers": [str(p) for p in rasters],
        "layer_names": layer_names,
        "aoi": str(aoi_path) if aoi_path else None,
        "num_zones": num_zones,
        "method": method,
        "seed": seed,
        "zones_present": present_zones,
    }
    provenance.write_sidecar(out_tif, prov_tif, extra_meta)
    provenance.write_sidecar(out_gpkg, prov_gpkg, extra_meta)
    provenance.write_sidecar(out_csv, prov_csv, extra_meta)

    payload: dict = {
        "file": str(out_tif),
        "vector": str(out_gpkg),
        "csv": str(out_csv),
        "kind": "Management Zones",
        "node": NODE_ID,
        "zones": len(present_zones),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
