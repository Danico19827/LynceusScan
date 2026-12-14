# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- CHM generation from DTM and DSM mosaics.

Barrier task: computes CHM = DSM - DTM from mosaics, applies smoothing
and height clipping, writes CHM mosaic.
"""

from __future__ import annotations

from lynceus.nodes._point_source import clean_crs
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.terrain.generate_chm"
NODE_NAME = "Generate CHM"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Generate CHM</b> -- Canopy Height Model<br><br>"
    "Computes height above ground for trees, shrubs, and buildings by "
    "subtracting the bare-earth terrain model (DTM) from the top-surface "
    "model (DSM): <code>CHM = DSM - DTM</code>.<br><br>"
    "<b>How it works:</b> Aligns both rasters pixel by pixel, calculates their "
    "height difference, removes unrealistic negatives or spikes, and optionally "
    "applies canopy smoothing or pit filling for tree-crown delineation.<br><br>"
    "<b>Tips:</b> Make sure <i>DTM</i> connects to the ground model and "
    "<i>DSM</i> to the surface model (swapping them produces negative heights). "
    "Enable <i>Pit-free canopy fill</i> when counting individual tree crowns."
)

INPUTS = (PortDef(PortType.RASTER, "DTM"), PortDef(PortType.RASTER, "DSM"))
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_generate_chm",
    "input_ports": ("raster", "raster"),
    "output_files": {"raster": "chm_mosaic.tif"},
    "output_port": "raster",
    "qml": {"chm_mosaic.tif": "chm"},
    "config_schema": {
        "max_height_m": {
            "type": "float",
            "default": 60.0,
            "minimum": 5.0,
            "maximum": 200.0,
            "label": "Maximum height cap (m)",
            "description": "Upper limit in meters; taller values are clamped to cut stray aerial outliers.",
            "impact": "Raise to 80-120 m in tropical tall-canopy forests or areas with towers; lower to filter out high birds or noise spikes.",
            "group": "Height Range",
        },
        "smooth_enabled": {
            "type": "bool",
            "default": True,
            "label": "Smooth canopy surface",
            "description": "Applies Gaussian smoothing to reduce subtraction noise between DTM and DSM.",
            "impact": "Helps crown-detection tools find clean treetop peaks instead of fragmented foliage spikes. Disable for completely unsmoothed heights.",
            "group": "Smoothing",
        },
        "smooth_sigma": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.0,
            "maximum": 3.0,
            "label": "Smoothing radius (cells)",
            "description": "Smoothing strength measured in grid cells (0 = no smoothing).",
            "impact": "Keep low (0.4-0.6) to preserve individual tree crowns; raise slightly for broad stand-level visualization.",
            "group": "Smoothing",
            "visible_when": {"smooth_enabled": True},
        },
        "pit_free": {
            "type": "bool",
            "default": False,
            "label": "Pit-free canopy fill",
            "description": "Fills narrow holes inside tree crowns where laser pulses penetrated straight through.",
            "impact": "Produces fuller, cleaner crowns for automatic tree counting and forestry extensions, though edges may read slightly higher.",
            "group": "Smoothing",
        },
        "fill_gaps": {
            "type": "bool",
            "default": False,
            "label": "Fill small empty cells",
            "description": "Fills isolated empty pixels left by minor mismatches between DTM and DSM coverage.",
            "impact": "Helpful on partial-overlap scans. Keep disabled if empty areas represent real missing survey data or water.",
            "group": "Post-Processing",
        },
        "min_height_m": {
            "type": "float",
            "default": 0.0,
            "minimum": -5.0,
            "maximum": 50.0,
            "label": "Minimum height floor (m)",
            "description": "Lowest height kept; smaller values are clamped or discarded depending on Below minimum height.",
            "impact": "Default 0.0 keeps bare ground at 0 m. Raise (e.g. 1.5 m) with Discard as NoData to isolate shrubs/trees.",
            "group": "Height Range",
        },
        "below_min_policy": {
            "type": "str",
            "default": "clamp",
            "label": "Below minimum height",
            "options": [
                ("Clamp to minimum floor (keep ground at min)", "clamp"),
                ("Discard as NoData (hide below minimum)", "nodata"),
            ],
            "option_hints": {
                "clamp": "Clamps smaller values up to Minimum height floor (default 0 m ground).",
                "nodata": "Masks all pixels below Minimum height floor to NoData, hiding ground and low grass cleanly.",
            },
            "description": "How pixels below the Minimum height floor are handled.",
            "impact": "Choose Discard as NoData to remove low grass/ground below your threshold.",
            "group": "Height Range",
        },
        "output_resolution": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "label": "Output cell size override (m)",
            "description": "Optional resampling cell size in meters (0 = match the input rasters automatically).",
            "impact": "Leave at 0 to keep the native input resolution without unnecessary resampling blur.",
            "group": "Output",
            "advanced": True,
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written where either DTM or DSM has no valid data.",
            "impact": "Standard GIS convention is -9999.0. Change only to match an external specification.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def _provenance_node_id(path) -> str:
    """Return the producing node_id embedded in a GeoTIFF provenance tag, or ''."""
    import json
    import rasterio

    try:
        with rasterio.open(str(path)) as ds:
            raw = (ds.tags() or {}).get("lynceus_provenance", "")
        if not raw:
            return ""
        doc = json.loads(raw)
        return str((doc.get("node") or {}).get("node_id") or "")
    except (OSError, ValueError, TypeError, AttributeError):
        return ""


def _inversion_warning(valid: int, neg: int, mean_diff: float) -> str | None:
    """Return a warning when almost all DSM cells sit well below DTM."""
    if valid >= 100 and (neg / valid) >= 0.85 and mean_diff < -0.5:
        return (
            f"DSM is below DTM across {100.0 * neg / valid:.0f}% of valid cells "
            f"(mean Δ = {mean_diff:.2f} m); check whether the DTM and DSM inputs "
            "on Generate CHM are swapped."
        )
    return None


def barrier_generate_chm(ctx: dict) -> dict:
    """Compute CHM = DSM - DTM from mosaics with smoothing and height clip."""
    from pathlib import Path

    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        _raster_shape,
        compute_chm,
        fill_holes,
        read_geotiff,
        smooth_nodata,
        stack_mosaic,
        write_geotiff,
    )

    prov_doc = provenance.build_provenance(ctx, "chm_mosaic.tif")
    from lynceus.nodes._paths import scoped_file

    session = Path(ctx["session_dir"])
    dtm = Path(
        ctx.get("dtm_mosaic_path")
        or ctx.get("in0_path")
        or str(session / "dtm_mosaic.tif")
    )
    dsm = Path(
        ctx.get("dsm_mosaic_path")
        or ctx.get("in1_path")
        or str(session / "dsm_mosaic.tif")
    )
    if not dtm.exists() or not dsm.exists():
        raise RuntimeError("CHM requires both DTM and DSM mosaics")
    try:
        same_file = dtm.resolve() == dsm.resolve()
    except OSError:
        same_file = str(dtm) == str(dsm)
    if same_file:
        raise RuntimeError(
            "Generate CHM received the same raster on both DTM and DSM inputs. "
            "Connect a DTM to the DTM port and a DSM to the DSM port."
        )
    dtm_src_node = _provenance_node_id(dtm)
    dsm_src_node = _provenance_node_id(dsm)
    swapped_prov = (
        dtm_src_node == "lynceus.nodes.lidar.terrain.generate_dsm"
        and dsm_src_node == "lynceus.nodes.lidar.terrain.generate_dtm"
    )
    swapped_names = (
        not dtm_src_node
        and not dsm_src_node
        and dtm.name.lower() == "dsm_mosaic.tif"
        and dsm.name.lower() == "dtm_mosaic.tif"
    )
    if swapped_prov or swapped_names:
        raise RuntimeError(
            "DTM and DSM inputs are swapped on Generate CHM "
            "(Generate DSM is connected to DTM and Generate DTM is connected to DSM). "
            "Swap the two input connections."
        )
    out_path = scoped_file(ctx, "chm_mosaic.tif")
    nodata = ctx.get("nodata_value", -9999.0)
    budget = ctx.get("_raster_grid_memory_budget_bytes")
    pit_free = bool(ctx.get("pit_free", False))
    out_res = float(ctx.get("output_resolution", 0.0) or 0.0)
    smooth_on = bool(ctx.get("smooth_enabled", True))
    sigma = float(ctx.get("smooth_sigma", 0.5)) if smooth_on else 0.0
    fill_gap = bool(ctx.get("fill_gaps", False))
    max_h = float(ctx.get("max_height_m", 60.0))
    min_h = float(ctx.get("min_height_m", 0.0))
    below_min = str(ctx.get("below_min_policy", "clamp") or "clamp").strip().lower()

    def _all_nodata_grid():
        # Nothing to subtract: an all-NODATA CHM is faithful to the
        # empty stream instead of dying. The NODATA cell of the DTM
        # canvas keeps the raster registered with the session grid.
        width, height, dtm_transform, _, _ = _raster_shape(dtm)
        grid = np.full((height, width), nodata, dtype=np.float32)
        write_geotiff(
            out_path, grid, dtm_transform, crs=ctx.get("crs"),
            nodata=nodata, metadata=prov_doc,
        )
        return {
            "file": out_path,
            "kind": "CHM",
            "node": NODE_ID,
            "warnings": [
                "DTM or DSM without valid data; CHM written as all-NODATA"
            ],
        }

    def legacy(plan):
        from lynceus.processing.raster import _chm_refuse

        # Size the refusal past the union: windowed phases track the
        # overlap, full-read phases (pit) the union. compute_chm re-checks
        # before its own reads with the same plan (no re-streaming).
        _chm_refuse(plan, [dtm, dsm], budget, smooth_on,
                    out_res > 0, pit_free)
        inv_stats: dict = {}
        if pit_free:
            from lynceus.processing.raster import pit_free_canopy

            dtm_arr, dtm_transform, crs_dtm = read_geotiff(dtm)
            dsm_arr, dsm_transform, crs_dsm = read_geotiff(dsm)
            dsm_arr = pit_free_canopy(dsm_arr, nodata)
            compute_chm(
                dtm, dsm, out_path,
                crs=clean_crs(ctx.get("crs")) or crs_dtm or crs_dsm,
                nodata=nodata,
                smooth_enabled=smooth_on,
                smooth_sigma=sigma,
                max_height_m=max_h,
                min_height_m=(-1e6 if below_min == "nodata" else min_h),
                metadata=prov_doc,
                dtm_arr=dtm_arr, dtm_transform=dtm_transform,
                dsm_arr=dsm_arr, dsm_transform=dsm_transform,
                memory_budget_bytes=budget,
                _overlap_plan=plan,
                stats=inv_stats,
            )
        else:
            compute_chm(
                dtm, dsm, out_path, crs=clean_crs(ctx.get("crs")),
                nodata=nodata,
                smooth_enabled=smooth_on,
                smooth_sigma=sigma,
                max_height_m=max_h,
                min_height_m=(-1e6 if below_min == "nodata" else min_h),
                metadata=prov_doc,
                memory_budget_bytes=budget,
                _overlap_plan=plan,
                stats=inv_stats,
            )

        # Optional gap filling (native resolution: one-cell gaps by default).
        if fill_gap:
            arr, transform, crs = read_geotiff(out_path)
            res = abs(float(transform.a))
            arr = fill_holes(arr, res, res, nodata)
            write_geotiff(out_path, arr, transform, crs=crs, nodata=nodata,
                          metadata=prov_doc)

        # Optional resolution override (standard write path: diff unchanged).
        if out_res > 0:
            import rasterio
            from rasterio.warp import reproject, calculate_default_transform

            with rasterio.open(out_path) as src:
                dst_transform, dst_width, dst_height = (
                    calculate_default_transform(
                        src.crs, src.crs, src.width, src.height, *src.bounds,
                        resolution=out_res,
                    )
                )
                kwargs = src.meta.copy()
                kwargs.update({
                    "crs": src.crs,
                    "transform": dst_transform,
                    "width": dst_width,
                    "height": dst_height,
                })
                with rasterio.open(out_path, "w", **kwargs) as dst:
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=rasterio.band(dst, 1),
                    )
        if below_min == "nodata":
            import rasterio
            from lynceus.processing.qml_style import generate_qml

            with rasterio.open(out_path, "r+") as ds:
                for _ji, win in ds.block_windows(1):
                    blk = ds.read(1, window=win)
                    mask = (blk != nodata) & np.isfinite(blk) & (blk < min_h)
                    if mask.any():
                        blk[mask] = nodata
                        ds.write(blk, 1, window=win)
            generate_qml(str(out_path), ramp_key="chm")
        payload = {"file": out_path, "kind": "CHM", "node": NODE_ID}
        warn = _inversion_warning(
            inv_stats.get("valid", 0),
            inv_stats.get("neg", 0),
            inv_stats.get("mean_diff", 0.0),
        )
        if warn:
            payload["warnings"] = [warn]
        return payload

    import threading

    from lynceus.processing.raster import (
        _chm_overlap_plan,
        _chm_peak_need,
        _mosaic_plan,
    )

    # One streaming plan serves emptiness, routing and refusal alike.
    plan = _chm_overlap_plan(str(dtm), str(dsm), nodata)
    if plan["empty_dtm"] or plan["empty_dsm"]:
        return _all_nodata_grid()

    # Shift-variant (pit-free composite) and resampling paths stay direct,
    # as do unstackable grids and budget-less runs (historical direct).
    # Anything else routes by the SAME peak formula the refusal uses, so
    # the two can never disagree again: honestly fitting unions go direct
    # (fast), the rest streams window by window through stack_mosaic.
    if pit_free or out_res > 0 or not budget:
        return legacy(plan)
    if "skipped" in _mosaic_plan([dtm, dsm]):
        return legacy(plan)
    try:
        budget_bytes = int(budget)
    except (TypeError, ValueError):
        return legacy(plan)
    if budget_bytes <= 0:
        return legacy(plan)
    if _chm_peak_need(plan, smooth=smooth_on, outres=out_res > 0,
                       pit=False) <= budget_bytes:
        return legacy(plan)

    res = abs(float(_raster_shape(dtm)[2].a))
    halo = (int(4.0 * sigma) + 1 if sigma > 0 else 0) + (1 if fill_gap else 0)
    stream_stats = {"valid": 0, "neg": 0, "sum_diff": 0.0}
    stats_lock = threading.Lock()

    def chm_op(wins, info):
        nd = info["nodata"]
        dtm_w, dsm_w = (np.asarray(w, dtype=np.float32) for w in wins)
        both = (dtm_w != nd) & (dsm_w != nd)
        chm = np.full(dtm_w.shape, nd, dtype=np.float32)
        if not both.any():
            return chm
        vals = dsm_w[both] - dtm_w[both]
        valid_n = int(vals.size)
        neg_n = int((vals < -0.5).sum())
        sum_d = float(vals.sum())
        with stats_lock:
            stream_stats["valid"] += valid_n
            stream_stats["neg"] += neg_n
            stream_stats["sum_diff"] += sum_d
        chm[both] = np.clip(
            vals,
            (-1e6 if below_min == "nodata" else min_h),
            max_h,
        )
        if sigma > 0:
            chm = smooth_nodata(chm, sigma, nd)
        if fill_gap:
            chm = fill_holes(chm, res, res, nd)
        if below_min == "nodata":
            chm[(chm != nd) & (chm < min_h)] = nd
        return chm

    occ_dtm = plan.get("dtm_occ")
    occ_dsm = plan.get("dsm_occ")
    occ_sets = [occ_dtm, occ_dsm] if (occ_dtm is not None and occ_dsm is not None) else None
    stack_mosaic(
        [dtm, dsm], out_path, op=chm_op, halo_cells=halo,
        extent="intersection", nodata=nodata, metadata=prov_doc,
        memory_budget_bytes=budget,
        notes=ctx.setdefault("_bounded_notes", []),
        valid_boxes=[plan.get("dtm_box"), plan.get("dsm_box")],
        occ_sets=occ_sets,
        occ_block=plan.get("occ_block", 1024),
        skip_void=True,
        parallel_op=True,
    )
    payload = {"file": out_path, "kind": "CHM", "node": NODE_ID}
    if stream_stats["valid"] > 0:
        warn = _inversion_warning(
            stream_stats["valid"],
            stream_stats["neg"],
            stream_stats["sum_diff"] / stream_stats["valid"],
        )
        if warn:
            payload["warnings"] = [warn]
    return payload
