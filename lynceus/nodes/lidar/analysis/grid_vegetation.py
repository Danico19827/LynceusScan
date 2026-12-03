# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Grid Vegetation (per-cell vegetation statistics from points).

Tile task: normalizes heights against a wired DTM (bilinear sampling) when
available, or interpolates the tile's ground points with IDW when not.
Tiles without a datum (no DTM and no ground points) or without a
classification dimension write explicit NODATA rows and warn: point metrics
never fall back to absolute heights or unclassified returns.
Vegetation returns are binned into global grid cells with 1 m histograms;
first returns feed canopy cover and effective LAI (FUSION/lidR semantics).
Barrier task: merges partials exactly by cell key and derives
distributional metrics (percentiles, LAIe, gap fraction, FHD, Shannon
entropy, stratum fractions, Bowley skewness).

Histogram-estimated metrics (percentiles and everything derived from the
distribution shape) are approximations at 1 m binning. Counts, sums, covers
and first-return denominators are exact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lynceus.nodes import _veg_metrics as vm
from lynceus.nodes._point_source import clean_crs, point_src
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.analysis.grid_vegetation"
NODE_NAME = "Grid Vegetation"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Grid Vegetation</b> -- Forest &amp; Canopy Structure<br><br>"
    "Measures vertical vegetation structure inside each grid square -- height "
    "percentiles (p10-p99), canopy cover, effective Leaf Area Index (LAI), gap "
    "fraction, foliage height diversity, and height strata.<br><br>"
    "<b>How it works:</b> Converts elevations into height above ground using an "
    "optional wired <i>DTM</i> (or nearby ground points when no DTM is "
    "connected), then builds 1 m vertical profiles per cell matching forestry "
    "standards (FUSION/lidR) and saves a GPKG vector grid plus CSV table.<br><br>"
    "<b>Tips:</b> Wiring a <i>DTM</i> gives the cleanest terrain reference on "
    "slopes. Keep <i>Exclude overlap</i> on so double-scanned swath edges do not "
    "bias cover estimates. For sparse surveys, use 5-20 m cells."
)

INPUTS = (PortType.POINT_CLOUD, PortDef(PortType.RASTER, "DTM", required=False))
OUTPUTS = (PortType.VECTOR,)

HIST_MAX_M = float(vm.DEFAULT_MAX_HEIGHT_M)
HIST_BINS = vm.hist_bins(vm.DEFAULT_MAX_HEIGHT_M)

METRICS_COMPUTED = (
    "point_count",
    "first_return_count",
    "cover",
    "lai",
    "lai_saturated",
    "gap_fraction",
    "fhd",
    "shannon_h",
    "frac_0_2m",
    "frac_2_10m",
    "frac_above_10m",
    "quantile_skewness",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "p95",
    "p99",
    "ground_count",
)
"""Final metric columns, in order (gallery sidecar + viewer default)."""

DEPRECATED_ALIASES = {
    "vci": "gap_fraction",
    "l_skewness": "quantile_skewness",
    "density_0_2m": "frac_0_2m",
    "density_2_10m": "frac_2_10m",
    "density_above_10m": "frac_above_10m",
}
"""Old column names written alongside the canonical ones (deprecated)."""

BOOKKEEPING_COLS = ("cell_col", "cell_row", "gid", "n_returns")

PERCENTILES = (10, 25, 50, 75, 90, 95, 99)

# Fixed height strata (meters, normalized): same conventions as
# area-based forestry so values stay comparable between plots.
STRATA = ((0.0, 2.0), (2.0, 10.0), (10.0, float("inf")))

PROCESSING_SPECS = {
    "tile_task": "tile_grid_vegetation",
    "barrier_task": "barrier_grid_vegetation",
    "input_port": "point_cloud",
    "output_files": {"vector": "grid_vegetation.gpkg"},
    "output_port": "vector",
    "input_globs": ("grid_vegetation/**/*.gpkg",),
    "output_globs": (
        "grid_vegetation/**/*.gpkg",
        "grid_vegetation.gpkg",
        "grid_vegetation.csv",
    ),
    "requires": {"classified": True},
    "qml": {"grid_vegetation.gpkg": "cover"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 10.0,
            "label": "Grid cell size (m)",
            "description": "Size in meters of each square analysis cell.",
            "impact": "Forestry stand metrics typically use 10-20 m cells (or 1-5 m for fine mapping) so every cell holds enough vegetation points for reliable percentiles.",
            "group": "Grid",
        },
        "canopy_threshold_m": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "label": "Canopy height cutoff (m)",
            "description": "Minimum height above ground in meters for a return to count as tree canopy.",
            "impact": "Governs canopy cover, LAI, and gap fraction. Raise (3-5 m) to ignore tall shrubs; lower (0.5-1.5 m) to include young regeneration.",
            "group": "Vegetation",
        },
        "max_height_m": {
            "type": "int",
            "default": vm.DEFAULT_MAX_HEIGHT_M,
            "minimum": 5,
            "maximum": 200,
            "label": "Max canopy height bin (m)",
            "description": "Upper ceiling in meters of the 1 m vertical height profile.",
            "impact": "Returns taller than this accumulate in the top bin without being dropped. Raise above 60 m for giant conifers or tropical emergents.",
            "group": "Vegetation",
        },
        "vegetation_classes": {
            "type": "str",
            "default": "",
            "label": "Vegetation class IDs",
            "description": "Optional comma-separated ASPRS classes counted as vegetation (empty = all except ground and noise).",
            "impact": "Leave empty unless urban buildings are still in the cloud -- then type 3,4,5 (low/medium/high vegetation) so roofs do not look like trees.",
            "group": "Vegetation",
        },
        "exclude_overlap": {
            "type": "bool",
            "default": True,
            "label": "Exclude flight-line overlap",
            "description": "Ignores points carrying the LAS flight-line overlap flag.",
            "impact": "Prevents double-scanned swath borders from distorting density and vertical weights. Turn off only if overlap flags mark whole flight lines wrongly.",
            "group": "Quality",
        },
        "min_points_per_cell": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 100000,
            "label": "Min points for stats",
            "description": "Minimum valid vegetation points a cell needs before structural metrics are reported.",
            "impact": "Raising this (for example to 20-50 points on forestry plots) filters out sparse, noisy cells while still keeping point counts.",
            "group": "Quality",
            "advanced": True,
        },
        "lai_k": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.1,
            "maximum": 2.0,
            "label": "LAI extinction coefficient (k)",
            "description": "Beer-Lambert light extinction factor translating canopy cover into effective LAI.",
            "impact": "Standard random foliage angle uses k = 0.5. Lower k yields higher LAI for the same canopy cover; conifers often use 0.4-0.6.",
            "group": "Vegetation",
            "advanced": True,
        },
        "lai_max": {
            "type": "float",
            "default": vm.DEFAULT_LAI_MAX,
            "minimum": 1.0,
            "maximum": 50.0,
            "label": "Max effective LAI cap",
            "description": "Saturation ceiling applied when canopy cover approaches 100%.",
            "impact": "Prevents closed-canopy cells from spiking to infinity; saturated cells set lai_saturated = 1 in the output table.",
            "group": "Vegetation",
            "advanced": True,
        },
        "ground_radius_m": {
            "type": "float",
            "default": vm.DEFAULT_GROUND_RADIUS_M,
            "minimum": 1.0,
            "maximum": 500.0,
            "label": "Fallback ground search radius (m)",
            "description": "Search distance in meters around nearby ground points when no DTM input is connected.",
            "impact": "Ignored when a DTM is wired. Raise in dense closed forests with few ground hits; lower to avoid inventing heights across large unmeasured gaps.",
            "group": "Quality",
            "advanced": True,
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Missing-stat value (NoData)",
            "description": "Numeric code written to cells lacking valid ground reference or meeting minimum counts.",
            "impact": "Standard GIS convention is -9999.0. Change only if downstream software requires a different value.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def _parse_vegetation_classes(raw: str) -> set[int] | None:
    """None = default rule (everything except ground/noise)."""
    text = (raw or "").strip()
    if not text:
        return None
    out: set[int] = set()
    for token in text.split(","):
        token = token.strip()
        if token:
            out.add(int(token))
    out.discard(2)
    return out


def _vegetation_mask(cls, allowed):
    if allowed is None:
        return (cls != 2) & (cls != 7) & (cls != 18)
    keep = np.zeros(cls.shape, dtype=bool)
    for value in allowed:
        keep |= cls == value
    return keep


def _hist_columns(nbins: int) -> list[str]:
    return [f"h{b}" for b in range(nbins)] + [f"f{b}" for b in range(nbins)]


def _empty_frame(crs, nbins: int = HIST_BINS):
    import geopandas as gpd

    data = {
        "cell_col": gpd.pd.Series([], dtype="int64"),
        "cell_row": gpd.pd.Series([], dtype="int64"),
        "gid": gpd.pd.Series([], dtype="object"),
        "n": gpd.pd.Series([], dtype="int64"),
        "nf_all": gpd.pd.Series([], dtype="int64"),
        "na": gpd.pd.Series([], dtype="int64"),
        "ground": gpd.pd.Series([], dtype="int64"),
        **{f"h{b}": gpd.pd.Series([], dtype="int64")
           for b in range(nbins)},
        **{f"f{b}": gpd.pd.Series([], dtype="int64")
           for b in range(nbins)},
    }
    return gpd.GeoDataFrame(data, geometry=[], crs=crs)


def _nodata_frame(x, y, res: float, crs, nbins: int = HIST_BINS):
    """Rows for cells with points but no datum: metrics are explicit NODATA.

    The partial keeps zero histograms and zero normalized counts, so the
    finalizer gates every point metric to NODATA instead of dropping the
    cells or, worse, using absolute heights.
    """
    import geopandas as gpd

    cells = np.unique(
        np.stack((np.floor(y / res).astype(np.int64),
                  np.floor(x / res).astype(np.int64)), axis=1),
        axis=0,
    )
    zeros = np.zeros(len(cells), dtype=np.int64)
    data = {
        "cell_col": cells[:, 1],
        "cell_row": cells[:, 0],
        "gid": [f"{c}_{r}" for c, r in zip(
            cells[:, 1].tolist(), cells[:, 0].tolist(), strict=False)],
        "n": zeros,
        "nf_all": zeros,
        "na": zeros,
        "ground": zeros,
        **{f"h{b}": zeros for b in range(nbins)},
        **{f"f{b}": zeros for b in range(nbins)},
    }
    return gpd.GeoDataFrame(
        data,
        geometry=gpd.GeoSeries.from_xy(
            (cells[:, 1] + 0.5) * res, (cells[:, 0] + 0.5) * res,
            crs=crs,
        ),
        crs=crs,
    )


def tile_grid_vegetation(tile: dict, ctx: dict) -> dict:
    """Accumulate normalized vegetation histograms per cell (partials)."""
    import laspy

    from lynceus.nodes._paths import scoped_dir
    from lynceus.processing import provenance
    from lynceus.processing.raster import core_mask
    from lynceus.processing.tiler import _laz_backend

    out_path = scoped_dir(ctx, "grid_vegetation") / f"{tile['tile_id']}.gpkg"
    if out_path.exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID,
                "output": str(out_path)}

    res = float(ctx.get("resolution", 1.0))
    max_h = int(ctx.get("max_height_m", vm.DEFAULT_MAX_HEIGHT_M))
    nbins = vm.hist_bins(max_h)
    crs = clean_crs(ctx.get("crs"))
    vm.require_projected_crs(crs, "Grid Vegetation")
    src = point_src(tile, ctx)
    warnings: list[str] = []
    exclude_overlap = bool(ctx.get("exclude_overlap", True))
    radius_m = float(ctx.get("ground_radius_m", vm.DEFAULT_GROUND_RADIUS_M))
    try:
        allowed = _parse_vegetation_classes(str(ctx.get("vegetation_classes", "")))
    except ValueError:
        raise ValueError(
            "Grid Vegetation: invalid vegetation_classes "
            f"{ctx.get('vegetation_classes')!r} (comma-separated integers)"
        )

    xs_parts: list[np.ndarray] = []
    ys_parts: list[np.ndarray] = []
    zs_parts: list[np.ndarray] = []
    cls_parts: list[np.ndarray] = []
    rn_parts: list[np.ndarray] = []
    gx_parts: list[np.ndarray] = []
    gy_parts: list[np.ndarray] = []
    gz_parts: list[np.ndarray] = []
    overlap_excluded = 0
    with laspy.open(src, laz_backend=_laz_backend()) as reader:
        dims = set(reader.header.point_format.dimension_names)
        has_class = "classification" in dims
        has_withheld = "withheld" in dims
        has_overlap = "overlap" in dims
        has_return = "return_number" in dims
        if not has_class:
            warnings.append(
                "Source has no classification dimension; vegetation "
                "columns set to NODATA."
            )
        if not has_return:
            warnings.append(
                "Source has no return_number dimension; every return is "
                "treated as a first return for cover/LAI."
            )
        for chunk in reader.chunk_iterator(2_000_000):
            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)
            z = np.asarray(chunk.z, dtype=np.float64)
            mask = core_mask(x, y, tile)
            if has_withheld:
                mask &= ~np.asarray(chunk.withheld, dtype=bool)
            if has_overlap and exclude_overlap:
                overlap = np.asarray(chunk.overlap, dtype=bool)
                overlap_excluded += int((mask & overlap).sum())
                mask &= ~overlap
            if not mask.any():
                continue
            cls_m = (
                np.asarray(chunk.classification, dtype=np.uint8)[mask]
                if has_class else np.zeros(int(mask.sum()), dtype=np.uint8)
            )
            noise = (cls_m == 7) | (cls_m == 18)
            keep = ~noise
            if not keep.any():
                continue
            xm, ym, zm = x[mask][keep], y[mask][keep], z[mask][keep]
            cls_m = cls_m[keep]
            rn = (
                np.asarray(chunk.return_number, dtype=np.uint8)[mask][keep]
                if has_return else np.ones(zm.shape, dtype=np.uint8)
            )
            xs_parts.append(xm)
            ys_parts.append(ym)
            zs_parts.append(zm)
            cls_parts.append(cls_m)
            rn_parts.append(rn)
            ground = cls_m == 2
            if ground.any():
                gx_parts.append(xm[ground])
                gy_parts.append(ym[ground])
                gz_parts.append(zm[ground])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dropped = 0
    if not xs_parts:
        _empty_frame(crs, nbins).to_file(str(out_path), driver="GPKG")
    else:
        x = np.concatenate(xs_parts)
        y = np.concatenate(ys_parts)
        z = np.concatenate(zs_parts)
        cls = np.concatenate(cls_parts)
        rn = np.concatenate(rn_parts)
        gx = np.concatenate(gx_parts) if gx_parts else np.zeros(0)
        gy = np.concatenate(gy_parts) if gy_parts else np.zeros(0)
        gz = np.concatenate(gz_parts) if gz_parts else np.zeros(0)

        finite_z = np.isfinite(z)
        if not finite_z.all():
            x, y, z = x[finite_z], y[finite_z], z[finite_z]
            cls, rn = cls[finite_z], rn[finite_z]
            finite_ground = np.isfinite(gz)
            gx, gy, gz = gx[finite_ground], gy[finite_ground], gz[finite_ground]

        if not x.size:
            _empty_frame(crs, nbins).to_file(str(out_path), driver="GPKG")
        elif not has_class:
            _nodata_frame(x, y, res, crs, nbins).to_file(
                str(out_path), driver="GPKG")
        else:
            dtm_ref = (
                ctx.get("dtm_mosaic_path")
                or ctx.get("in1_path")
                or ctx.get("raster_path")
                or ""
            )
            ref, dropped, datum_warning = vm.ground_reference(
                x, y, gx, gy, gz, dtm_ref,
                "Grid Vegetation", radius_m,
            )
            if datum_warning is not None:
                warnings.append(datum_warning)
            if ref is None or not np.isfinite(ref).any():
                _nodata_frame(x, y, res, crs, nbins).to_file(
                    str(out_path), driver="GPKG")
            else:
                frame, extra_dropped = _partials_frame(
                    x, y, z, cls, rn, ref, res, crs, allowed, max_h,
                )
                dropped += extra_dropped
                frame.to_file(str(out_path), driver="GPKG")

    if overlap_excluded:
        warnings.append(
            "Overlap-flagged points were excluded from vegetation metrics "
            "(exclude_overlap=True)."
        )
    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.gpkg")
    provenance.embed_gpkg_metadata(str(out_path), prov_doc)
    result = {"tile_id": tile["tile_id"], "node": NODE_ID,
              "output": str(out_path)}
    if dropped:
        result["unnormalized_dropped"] = dropped
    if overlap_excluded:
        result["overlap_excluded"] = overlap_excluded
    if warnings:
        result["warnings"] = warnings
    return result


def _partials_frame(x, y, z, cls, rn, ref, res: float, crs, allowed,
                    max_h: int):
    """Bin ground-referenced vegetation returns into per-cell histograms."""
    veg = _vegetation_mask(cls, allowed)
    hv = z - ref
    valid_h = veg & np.isfinite(hv)
    dropped = int((veg & ~valid_h).sum())
    vox, voy = x[valid_h], y[valid_h]
    vh = hv[valid_h]
    vrn = rn[valid_h]
    if vox.size == 0:
        return _empty_frame(crs, vm.hist_bins(max_h)), dropped

    cols = np.floor(vox / res).astype(np.int64)
    rows = np.floor(voy / res).astype(np.int64)
    veg_cells, veg_inv = np.unique(
        np.stack((rows, cols), axis=1), axis=0, return_inverse=True)
    n_cells = len(veg_cells)
    nbins = vm.hist_bins(max_h)
    bins = vm.height_bins(vh, max_h)
    hists = np.bincount(
        veg_inv * nbins + bins, minlength=n_cells * nbins,
    ).reshape(n_cells, nbins)
    first = vrn <= 1
    first_hists = np.bincount(
        veg_inv[first] * nbins + bins[first], minlength=n_cells * nbins,
    ).reshape(n_cells, nbins)

    # Denominators: every normalized return (including ground/non-vegetation
    # classes) and every normalized first return in the same cells. Points
    # without a ground datum are excluded from both denominators, not from
    # the count of unnormalizable vegetation (``dropped`` above).
    datum = np.isfinite(ref)
    all_cells, all_inv = np.unique(
        np.stack((np.floor(y / res).astype(np.int64),
                  np.floor(x / res).astype(np.int64)), axis=1),
        axis=0, return_inverse=True,
    )
    na_all = np.bincount(
        all_inv, weights=datum.astype(np.float64),
        minlength=len(all_cells),
    ).astype(np.int64)
    nf_all = np.bincount(
        all_inv, weights=((rn <= 1) & datum).astype(np.float64),
        minlength=len(all_cells),
    ).astype(np.int64)
    ground = np.bincount(
        all_inv, weights=((cls == 2) & datum).astype(np.float64),
        minlength=len(all_cells),
    ).astype(np.int64)
    combined, combined_inv = np.unique(
        np.vstack((all_cells, veg_cells)), axis=0, return_inverse=True,
    )
    base = len(all_cells)
    counts_na = np.bincount(
        combined_inv[:base], weights=na_all, minlength=len(combined),
    ).astype(np.int64)
    counts_nf = np.bincount(
        combined_inv[:base], weights=nf_all, minlength=len(combined),
    ).astype(np.int64)
    counts_g = np.bincount(
        combined_inv[:base], weights=ground, minlength=len(combined),
    ).astype(np.int64)
    veg_pos = combined_inv[base:]

    col = {
        "cell_col": veg_cells[:, 1],
        "cell_row": veg_cells[:, 0],
        "gid": [f"{c}_{r}" for c, r in zip(
            veg_cells[:, 1].tolist(), veg_cells[:, 0].tolist(), strict=False)],
        "n": hists.sum(axis=1).astype(np.int64),
        "nf_all": counts_nf[veg_pos],
        "na": counts_na[veg_pos],
        "ground": counts_g[veg_pos],
        **{f"h{b}": hists[:, b].astype(np.int64) for b in range(nbins)},
        **{f"f{b}": first_hists[:, b].astype(np.int64)
           for b in range(nbins)},
    }
    import geopandas as gpd

    gdf = gpd.GeoDataFrame(
        col,
        geometry=gpd.GeoSeries.from_xy(
            (veg_cells[:, 1] + 0.5) * res, (veg_cells[:, 0] + 0.5) * res,
            crs=crs,
        ),
        crs=crs,
    )
    return gdf, dropped


# ---------------------------------------------------------------------------
# Merge + finalize.
# ---------------------------------------------------------------------------

def _agg_columns(nbins: int) -> dict:
    columns = {
        "n": ("int64", "sum"),
        "nf_all": ("int64", "sum"),
        "na": ("int64", "sum"),
        "ground": ("int64", "sum"),
    }
    for b in range(nbins):
        columns[f"h{b}"] = ("int64", "sum")
        columns[f"f{b}"] = ("int64", "sum")
    return columns


def _infer_bins(paths) -> int:
    """Number of 1 m bins from the first readable partial (0 if none)."""
    import geopandas as gpd

    for path in paths:
        try:
            frame = gpd.read_file(str(path), rows=1)
        except Exception:
            continue
        cols = list(frame.columns)
        h = sum(1 for c in cols if c.startswith("h") and c[1:].isdigit())
        if h:
            return h
    return HIST_BINS


def _merge_counts(frame):
    """Normalize partial/final tables to the merge count columns.

    Tile partials already carry ``n``/``nf_all``/``na``/``ground``; segment
    finals expose the same information as visible counts. Consolidation
    reads either form, so the merge never depends on which one it sees.
    """
    out = frame.copy()
    hcols = [c for c in out.columns
             if c.startswith("h") and c[1:].isdigit()]
    if "n" not in out.columns:
        out["n"] = out[hcols].sum(axis=1) if hcols else 0
    if "nf_all" not in out.columns:
        source = ("first_return_count"
                  if "first_return_count" in out.columns else None)
        out["nf_all"] = out[source] if source else 0
    if "na" not in out.columns:
        source = "n_returns" if "n_returns" in out.columns else None
        out["na"] = out[source] if source else 0
    if "ground" not in out.columns:
        source = "ground_count" if "ground_count" in out.columns else None
        out["ground"] = out[source] if source else 0
    return out


def read_vegetation_partials(path: str):
    """Read one partial or segment-final table for the streaming merge."""
    import geopandas as gpd

    frame = gpd.read_file(path)
    if frame is None or len(frame) == 0:
        return frame
    frame = _merge_counts(frame)
    keep = ["gid", "n", "nf_all", "na", "ground",
            *[c for c in frame.columns
              if (c.startswith("h") or c.startswith("f"))
              and c[1:].isdigit()]]
    return frame[[c for c in keep if c in frame.columns]]


def merge_vegetation_stream(files, nbins: int | None = None,
                            *, batch_rows: int = 200_000):
    """Yield ``(gids, cols, rows, hists, first_hists, counts)`` batches."""
    from lynceus.processing.chunked_merge import stream_keyed_groups

    nbins = nbins or _infer_bins(files)
    hcols = [f"h{b}" for b in range(nbins)]
    fcols = [f"f{b}" for b in range(nbins)]
    stream = stream_keyed_groups(
        [str(p) for p in files], key="gid",
        columns=_agg_columns(nbins), reader=read_vegetation_partials,
        batch_rows=batch_rows)
    for batch in stream:
        gids = batch["gid"].tolist()
        split = [g.rsplit("_", 1) for g in gids]
        cols = np.array([int(s[0]) for s in split], dtype=np.int64)
        rows = np.array([int(s[1]) for s in split], dtype=np.int64)
        hists = np.stack(
            [batch[c].to_numpy(dtype=np.int64) for c in hcols], axis=1)
        first = np.stack(
            [batch[c].to_numpy(dtype=np.int64) for c in fcols], axis=1)
        counts = {
            "n": hists.sum(axis=1).astype(np.int64),
            "nf_all": batch["nf_all"].to_numpy(dtype=np.int64),
            "na": batch["na"].to_numpy(dtype=np.int64),
            "ground": batch["ground"].to_numpy(dtype=np.int64),
        }
        yield gids, cols, rows, hists, first, counts


def merge_vegetation_frames(frames, nbins: int | None = None):
    """Merge partial tables into exact per-cell histograms and counts."""
    import geopandas as gpd

    if not frames:
        return None
    frames = [_merge_counts(frame) for frame in frames]
    if nbins is None:
        nbins = sum(
            1 for c in frames[0].columns
            if c.startswith("h") and c[1:].isdigit()
        ) or HIST_BINS
    merged = gpd.pd.concat(frames, ignore_index=True)
    grouped = merged.groupby("gid", sort=True)
    gids = list(grouped.groups.keys())
    first = grouped.first()
    hcols = [f"h{b}" for b in range(nbins)]
    fcols = [f"f{b}" for b in range(nbins)]
    hists = np.stack(
        [grouped[c].sum().reindex(gids).to_numpy(dtype=np.int64)
         for c in hcols], axis=1)
    first_hists = np.stack(
        [grouped[c].sum().reindex(gids).to_numpy(dtype=np.int64)
         for c in fcols], axis=1)
    counts = {
        "n": hists.sum(axis=1).astype(np.int64),
        "nf_all": grouped["nf_all"].sum().reindex(gids).to_numpy(
            dtype=np.int64),
        "na": grouped["na"].sum().reindex(gids).to_numpy(dtype=np.int64),
        "ground": grouped["ground"].sum().reindex(gids).to_numpy(
            dtype=np.int64),
    }
    cols = first["cell_col"].reindex(gids).to_numpy(dtype=np.int64)
    rows = first["cell_row"].reindex(gids).to_numpy(dtype=np.int64)
    return gids, cols, rows, hists, first_hists, counts


def finalize_vegetation_frame(gids, cols, rows, hists, first_hists, counts,
                              res: float, threshold_m: float, lai_k: float,
                              nodata: float, lai_max: float = vm.DEFAULT_LAI_MAX,
                              min_points: int = 1):
    """Distributional finals from merged histograms (fully vectorized)."""
    n = np.asarray(counts["n"], dtype=np.int64)
    nf_all = np.asarray(counts["nf_all"], dtype=np.int64)
    na = np.asarray(counts["na"], dtype=np.int64)
    ground = np.asarray(counts["ground"], dtype=np.int64)
    totals = np.maximum(n.astype(np.float64), 1)
    nbins = hists.shape[1]
    canopy_bin = min(max(int(np.floor(threshold_m)), 0), nbins - 1)
    canopy = first_hists[:, canopy_bin:].sum(axis=1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cover = np.where(nf_all > 0, canopy / np.maximum(nf_all, 1), np.nan)
    lai, saturated = vm.effective_lai(
        np.where(np.isnan(cover), 0.0, cover), lai_k, lai_max)
    lai = np.where(np.isnan(cover), np.nan, lai)
    saturated = np.where(np.isnan(cover), False, saturated)
    with np.errstate(invalid="ignore"):
        gap = np.where(np.isnan(cover), np.nan, 1.0 - cover)
    fhd = vm.fhd_from_hist(hists)
    shannon_h = vm.shannon_strata(hists)
    skew = vm.quantile_skewness(hists)
    percentiles = vm.percentile_from_hist(hists, PERCENTILES)
    fractions = {
        "frac_0_2m": hists[:, 0:2].sum(axis=1) / totals,
        "frac_2_10m": hists[:, 2:10].sum(axis=1) / totals,
        "frac_above_10m": hists[:, 10:].sum(axis=1) / totals,
    }
    eligible = na >= max(1, int(min_points))
    metric_arrays = {
        "cover": cover,
        "lai": lai,
        "gap_fraction": gap,
        "fhd": fhd,
        "shannon_h": shannon_h,
        "quantile_skewness": skew,
        **fractions,
        **{f"p{p}": percentiles[p] for p in PERCENTILES},
    }
    for key, values in metric_arrays.items():
        metric_arrays[key] = np.where(
            eligible & np.isfinite(values), values, nodata)
    records = {
        "gid": gids,
        "cell_col": cols,
        "cell_row": rows,
        "point_count": n,
        "first_return_count": nf_all,
        "n_returns": na,
        "lai_saturated": np.where(eligible, saturated.astype(np.int64), 0),
        "ground_count": ground,
        **{k: v for k, v in metric_arrays.items()},
        # Deprecated alias columns, same values as their canonical names.
        "vci": metric_arrays["gap_fraction"],
        "l_skewness": metric_arrays["quantile_skewness"],
        "density_0_2m": metric_arrays["frac_0_2m"],
        "density_2_10m": metric_arrays["frac_2_10m"],
        "density_above_10m": metric_arrays["frac_above_10m"],
        # Hidden partials for exact cross-segment merges (bookkeeping:
        # never styled, never in metrics_computed).
        **{f"h{b}": hists[:, b].astype(np.int64) for b in range(nbins)},
        **{f"f{b}": first_hists[:, b].astype(np.int64)
           for b in range(nbins)},
    }
    return records


def _column_definitions(max_h: int | None = None) -> dict:
    """Per-column source and definition for sidecars/provenance."""
    nbins = vm.hist_bins(
        max_h if max_h is not None else vm.DEFAULT_MAX_HEIGHT_M)
    definitions = {
        "cell_col": {
            "source": "grid",
            "definition": "Global metric-grid column index.",
            "units": "index",
        },
        "cell_row": {
            "source": "grid",
            "definition": "Global metric-grid row index.",
            "units": "index",
        },
        "gid": {
            "source": "grid",
            "definition": "Stable cell identifier (column_row).",
            "units": "text",
        },
        "n_returns": {
            "source": "points",
            "definition": "Normalized valid returns in the cell (all classes except noise; ground included); denominator gate for min_points_per_cell.",
            "units": "count",
        },
        "point_count": {
            "source": "points",
            "definition": "Vegetation returns in the cell (all returns, normalized).",
            "units": "count",
        },
        "first_return_count": {
            "source": "points",
            "definition": "Normalized valid first returns in the cell; denominator of cover.",
            "units": "count",
        },
        "cover": {
            "source": "points",
            "definition": "Canopy cover: first returns at/above floor(canopy_threshold_m) (the 1 m histogram bin) divided by all valid first returns (ground included); FUSION GridMetrics semantics.",
            "units": "fraction 0-1",
        },
        "lai": {
            "source": "points",
            "definition": "Effective LAI (LAIe) = -ln(max(1 - cover, 1e-12)) / lai_k, capped at lai_max.",
            "units": "m2 leaf / m2 ground",
        },
        "lai_saturated": {
            "source": "points",
            "definition": "1 when raw LAIe exceeded lai_max and was capped.",
            "units": "flag",
        },
        "gap_fraction": {
            "source": "points",
            "definition": "1 - cover (first-return gap fraction).",
            "units": "fraction 0-1",
        },
        "fhd": {
            "source": "points",
            "definition": "Foliage Height Diversity: Shannon entropy of 1 m vegetation-return bins (0 with a single occupied bin).",
            "units": "nats",
        },
        "shannon_h": {
            "source": "points",
            "definition": "Shannon entropy over the fixed strata [0,2), [2,10), [10,inf) m.",
            "units": "nats",
        },
        "frac_0_2m": {
            "source": "points",
            "definition": "Fraction of vegetation returns in [0,2) m.",
            "units": "fraction 0-1",
        },
        "frac_2_10m": {
            "source": "points",
            "definition": "Fraction of vegetation returns in [2,10) m.",
            "units": "fraction 0-1",
        },
        "frac_above_10m": {
            "source": "points",
            "definition": "Fraction of vegetation returns at/above 10 m.",
            "units": "fraction 0-1",
        },
        "quantile_skewness": {
            "source": "points",
            "definition": "Bowley skewness (p90 - 2 p50 + p10) / (p90 - p10) from the height histogram.",
            "units": "dimensionless",
        },
        **{f"p{p}": {
            "source": "points",
            "definition": f"Height percentile p{p} from the 1 m histogram.",
            "units": "m",
        } for p in PERCENTILES},
        "ground_count": {
            "source": "points",
            "definition": "Ground (class 2) returns with a ground datum in the cell.",
            "units": "count",
        },
    }
    for old, canonical in DEPRECATED_ALIASES.items():
        definitions[old] = {
            "source": "points",
            "definition": f"Deprecated alias of {canonical}.",
            "units": definitions[canonical]["units"],
        }
    for suffix, label in (
        ("h", "all vegetation returns"),
        ("f", "first vegetation returns"),
    ):
        for b in range(nbins):
            definitions[f"{suffix}{b}"] = {
                "source": "points",
                "definition": (
                    f"Internal 1 m histogram bin {b} m ({label}); kept "
                    "for exact cross-segment merges."
                ),
                "units": "count",
            }
    return definitions


def _veg_polygons(cols, rows, res):
    import geopandas as gpd
    from shapely.geometry import box as shp_box

    return gpd.GeoSeries(
        [shp_box(c * res, r * res, (c + 1) * res, (r + 1) * res)
         for c, r in zip(cols.tolist(), rows.tolist(), strict=False)]
    )


def _write_vegetation_sidecar(ctx, out_path: str, nodata: float, res: float,
                              n_cells: int, max_h: int | None = None,
                              min_points: int | None = None,
                              ground_total: int = 0) -> None:
    """Write the product sidecar (metrics order, definitions, defaults)."""
    import datetime

    from lynceus.processing import provenance

    max_h = int(max_h if max_h is not None else ctx.get(
        "max_height_m", vm.DEFAULT_MAX_HEIGHT_M))
    nbins = vm.hist_bins(max_h)
    threshold_m = float(ctx.get("canopy_threshold_m", 2.0))
    prov_doc = provenance.build_provenance(
        ctx, {"name": "grid_vegetation.gpkg",
              "column_definitions": _column_definitions(max_h)})
    metadata = {
        "generated_at": datetime.datetime.now().isoformat(),
        "node_id": NODE_ID,
        "grid_size_m": res,
        "n_cells": n_cells,
        "metrics_computed": list(METRICS_COMPUTED),
        "default_metric": "cover",
        "bookkeeping_cols": list(BOOKKEEPING_COLS) + [
            f"h{b}" for b in range(nbins)
        ] + [
            f"f{b}" for b in range(nbins)
        ] + list(DEPRECATED_ALIASES),
        "nodata": nodata,
        "hist_max_m": max_h,
        "hist_bins": nbins,
        "canopy_threshold_m": threshold_m,
        "canopy_threshold_bin_m": float(vm.canopy_bin(threshold_m, max_h)),
        "lai_k": float(ctx.get("lai_k", 0.5)),
        "lai_max": float(ctx.get("lai_max", vm.DEFAULT_LAI_MAX)),
        "min_points_per_cell": int(
            min_points if min_points is not None
            else ctx.get("min_points_per_cell", 1)),
        "point_metric_gate": "n_returns>=min_points_per_cell",
        "cover_denominator": "all_valid_first_returns_including_ground",
        "exclude_withheld": True,
        "exclude_overlap": bool(ctx.get("exclude_overlap", True)),
        "ground_reference": vm.ground_reference_label(
            str(
                ctx.get("dtm_mosaic_path")
                or ctx.get("in1_path")
                or ctx.get("raster_path")
                or ""
            ),
            ground_total,
        ),
        "column_definitions": _column_definitions(max_h),
        "deprecated_aliases": dict(DEPRECATED_ALIASES),
    }
    provenance.write_sidecar(out_path, prov_doc, metadata)


def barrier_grid_vegetation(ctx: dict) -> dict:
    """Merge tile partials into vegetation finals + CSV twin."""
    import geopandas as gpd

    from lynceus.nodes._paths import scoped_dir, scoped_file
    from lynceus.processing.chunked_merge import (
        append_gpkg,
        init_gpkg,
        note_streamed,
        tables_fit,
    )

    res = float(ctx.get("resolution", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    threshold_m = float(ctx.get("canopy_threshold_m", 2.0))
    lai_k = float(ctx.get("lai_k", 0.5))
    lai_max = float(ctx.get("lai_max", vm.DEFAULT_LAI_MAX))
    max_h = int(ctx.get("max_height_m", vm.DEFAULT_MAX_HEIGHT_M))
    min_points = int(ctx.get("min_points_per_cell", 1))
    nbins = vm.hist_bins(max_h)
    paths = sorted(scoped_dir(ctx, "grid_vegetation").glob("*.gpkg"))
    if not paths:
        raise RuntimeError("No grid vegetation tiles generated")
    out_path = scoped_file(ctx, "grid_vegetation.gpkg")
    budget = ctx.get("_raster_grid_memory_budget_bytes")

    def _empty_result():
        gdf = _empty_frame(clean_crs(ctx.get("crs")), nbins)
        warning = "No vegetation points in tile cores; grid vegetation is empty."
        csv_path = _finalize_vegetation(
            gdf, ctx, out_path, nodata, res, [warning], max_h, min_points,
        )
        return {"file": out_path, "csv": csv_path, "kind": "grid_vegetation",
                "node": NODE_ID, "warnings": [warning]}

    if tables_fit([str(p) for p in paths], 4.0, budget):
        frames = []
        for path in paths:
            frame = gpd.read_file(path)
            if frame is not None and len(frame) > 0:
                frames.append(frame)
        if not frames:
            return _empty_result()
        merged = merge_vegetation_frames(frames, nbins)
        if merged is None:
            return _empty_result()
        gids, cols, rows, hists, first_hists, counts = merged
        finals = finalize_vegetation_frame(
            gids, cols, rows, hists, first_hists, counts, res, threshold_m,
            lai_k, nodata, lai_max, min_points,
        )
        gdf = gpd.GeoDataFrame(
            finals,
            geometry=_veg_polygons(cols, rows, res),
            crs=frames[0].crs,
        )
        csv_path = _finalize_vegetation(
            gdf, ctx, out_path, nodata, res, [], max_h, min_points,
            n_cells=len(gdf),
        )
        return {"file": out_path, "csv": csv_path, "kind": "grid_vegetation",
                "node": NODE_ID}

    # Streaming merge: same histogram sums, same finals per batch.
    note_streamed(ctx, "grid_vegetation.gpkg")
    stream = merge_vegetation_stream([str(p) for p in paths], nbins)
    first = next(stream, None)
    if first is None:
        return _empty_result()
    crs = _peek_vegetation_crs([str(p) for p in paths])
    n_cells = 0
    ground_total = 0
    initialized = False
    batch = first
    while True:
        gids, cols, rows, hists, first_hists, counts = batch
        finals = finalize_vegetation_frame(
            gids, cols, rows, hists, first_hists, counts, res, threshold_m,
            lai_k, nodata, lai_max, min_points,
        )
        gdf = gpd.GeoDataFrame(
            finals, geometry=_veg_polygons(cols, rows, res), crs=crs)
        if not initialized:
            init_gpkg(out_path, gdf)
            csv_path = str(Path(out_path).with_suffix(".csv"))
            gdf.drop(columns=["geometry"]).to_csv(csv_path, index=False)
            initialized = True
        else:
            gdf.drop(columns=["geometry"]).to_csv(
                csv_path, mode="a", header=False, index=False)
        append_gpkg(out_path, gdf)
        n_cells += len(gdf)
        ground_total += int(gdf["ground_count"].sum())
        batch = next(stream, None)
        if batch is None:
            break
    from lynceus.processing import provenance

    prov_doc = provenance.build_provenance(
        ctx, {"name": "grid_vegetation.gpkg",
              "column_definitions": _column_definitions(max_h)})
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    _write_vegetation_sidecar(ctx, out_path, nodata, res, n_cells,
                              max_h, min_points, ground_total)
    return {"file": out_path, "csv": csv_path, "kind": "grid_vegetation",
            "node": NODE_ID}


def _peek_vegetation_crs(paths: list) -> object:
    """CRS of the first readable input (cheap single-row peek)."""
    import geopandas as gpd

    for path in paths:
        try:
            return gpd.read_file(path, rows=1).crs
        except Exception:
            continue
    return None


def _finalize_vegetation(gdf, ctx, out_path: str, nodata: float, res: float,
                         warnings: list, max_h: int | None = None,
                         min_points: int | None = None,
                         n_cells: int | None = None) -> str:
    """Write the final product: GPKG + CSV twin + metadata + sidecar."""
    from lynceus.processing import provenance

    prov_doc = provenance.build_provenance(
        ctx, {"name": "grid_vegetation.gpkg",
              "column_definitions": _column_definitions(max_h)})
    gdf.to_file(out_path, driver="GPKG")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    ground_total = (
        int(gdf["ground_count"].sum()) if "ground_count" in gdf.columns else 0)
    _write_vegetation_sidecar(ctx, out_path, nodata, res,
                              len(gdf) if n_cells is None else n_cells,
                              max_h, min_points, ground_total)
    csv_path = str(Path(out_path).with_suffix(".csv"))
    gdf.drop(columns=["geometry"]).to_csv(csv_path, index=False)
    return csv_path
