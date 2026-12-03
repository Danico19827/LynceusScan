# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- LiDAR intensity orthophoto (mean intensity per cell).

Tile task: accumulates mean intensity per cell, optionally normalizing by the
cosine of the scan angle. Barrier task: merges tiles and applies a
NODATA-aware median filter.
"""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import point_src
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.analysis.intensity_ortho"
NODE_NAME = "Intensity Orthophoto"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Intensity Orthophoto</b> -- Surface Brightness Map<br><br>"
    "Creates a grayscale GeoTIFF image of average LiDAR return intensity, "
    "revealing roads, lane markings, water bodies, roof materials, and "
    "vegetation differences even without aerial photos.<br><br>"
    "<b>How it works:</b> Averages intensity values inside each grid cell, "
    "optionally corrects dark swath edges caused by wide scan angles, and "
    "applies a clean median filter to reduce speckle.<br><br>"
    "<b>Tips:</b> Leave <i>Correct angle darkening</i> on for even mosaic "
    "brightness across adjacent flight strips. Note: requires an "
    "<i>intensity</i> attribute in your LAS/LAZ file."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "tile_task": "tile_intensity_ortho",
    "barrier_task": "barrier_intensity_ortho",
    "tile_weight_factor": 0.25,
    "input_port": "point_cloud",
    "output_files": {"raster": "intensity_mosaic.tif"},
    "output_port": "raster",
    "input_globs": ("intensity/**/*.tif",),
    "output_globs": ("intensity/**/*.tif", "intensity_mosaic.tif"),
    # CountAccumulator (int32 count + float32 sum): the tile grid scales
    # with tile AREA at resolution, not with points.
    "grid_bytes_per_cell": 8,
    "grid_resolution_keys": ("resolution",),
    # Dispatch working set in cell copies (merge + median): the gate
    # budgets the direct need when it fits, the window peak when it
    # streams.
    "merge_copies": 5.0,
    "qml": {"intensity_mosaic.tif": "intensity"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.05,
            "maximum": 10.0,
            "label": "Grid cell size (m)",
            "description": "Pixel resolution of the intensity image in meters.",
            "impact": "Finer pixels (0.25-0.5 m) reveal curbs, paths, and roof details cleanly; larger pixels smooth grain on sparser surveys.",
            "group": "Grid",
        },
        "normalize_scan_angle": {
            "type": "bool",
            "default": True,
            "label": "Correct angle darkening",
            "description": "Compensates weaker signal strength at wide off-nadir angles (dividing by cos(angle)).",
            "impact": "Balances brightness between flight-line centers and edges so adjacent strips blend smoothly. Automatically skipped if the file lacks scan angles.",
            "group": "Scan Angle",
        },
        "max_scan_angle_deg": {
            "type": "float",
            "default": 60.0,
            "minimum": 1.0,
            "maximum": 90.0,
            "label": "Max scan angle (deg)",
            "description": "Excludes extreme wide-angle points beyond this angle during brightness correction.",
            "impact": "Prevents over-amplifying noisy swath borders; raise above 60 deg only if empty strips appear between flight lines.",
            "group": "Scan Angle",
            "visible_when": {"normalize_scan_angle": True},
        },
        "median_filter_enabled": {
            "type": "bool",
            "default": True,
            "label": "Despeckle median filter",
            "description": "Smooths isolated single-pixel intensity spikes without blurring crisp edges or creating halo artifacts.",
            "impact": "Makes surface boundaries cleaner to read. Turn off if you want exact unsmoothed pixel averages.",
            "group": "Smoothing",
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written to pixels with zero returns or missing intensity data.",
            "impact": "Standard GIS convention is -9999.0. Change only to match an external specification.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def tile_intensity_ortho(tile: dict, ctx: dict) -> dict:
    """Accumulate mean intensity per cell for one tile (core-masked)."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        RASTER_GRID_BYTES_PER_CELL,
        CountAccumulator,
        tile_grid_fits,
        tile_grid_geometry,
        write_geotiff,
        write_windowed_tile_raster,
    )
    from lynceus.processing.tiler import _laz_backend

    from lynceus.nodes._paths import tile_raster_path

    out_path = tile_raster_path(tile, ctx, "intensity")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.tif")
    cell_size = float(ctx.get("resolution", 0.5))
    nodata = float(ctx.get("nodata_value", -9999.0))
    normalize = bool(ctx.get("normalize_scan_angle", True))
    max_angle_deg = float(ctx.get("max_scan_angle_deg", 60.0))

    grid_budget = ctx.get("_raster_grid_memory_budget_bytes")
    transform, cols, rows = tile_grid_geometry(tile, cell_size)
    fits, _ = tile_grid_fits(cols, rows, RASTER_GRID_BYTES_PER_CELL, grid_budget)
    backend = _laz_backend()
    warnings: list[str] = []
    has_intensity = False
    angle_dim: str | None = None
    min_cos = float(np.cos(np.deg2rad(max_angle_deg)))

    src = point_src(tile, ctx)

    if fits:
        acc = CountAccumulator(
            tile,
            cell_size,
            memory_budget_bytes=grid_budget,
        )
        with laspy.open(src, laz_backend=backend) as reader:
            dims = list(reader.header.point_format.dimension_names)
            has_intensity = "intensity" in dims
            has_withheld = "withheld" in dims
            if "scan_angle" in dims:
                angle_dim = "scan_angle"
            elif "scan_angle_rank" in dims:
                angle_dim = "scan_angle_rank"
            if has_intensity:
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = acc.extent_mask(x, y)
                    if has_withheld:
                        # Vendor-withheld points are excluded from metrics.
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if not mask.any():
                        continue
                    intensity = np.asarray(chunk.intensity).astype(np.float32)
                    if normalize and angle_dim:
                        # Same convention as the Scan Angle cleaner: LAS 1.4
                        # scaled integers (|max| > 90) carry 0.006 units.
                        raw_angle = np.asarray(
                            getattr(chunk, angle_dim), dtype=np.float32
                        )
                        if angle_dim == "scan_angle":
                            sample = raw_angle[:min(raw_angle.size, 1 << 16)]
                            if sample.size and np.nanmax(np.abs(sample)) > 90.0:
                                raw_angle = raw_angle * np.float32(0.006)
                        keep = np.abs(raw_angle) <= max_angle_deg
                        keep &= mask
                        if not keep.any():
                            continue
                        # Exact per-angle correction via unique mapping (angles
                        # are low-cardinality integers): no per-point transcendentals.
                        uniq, inv = np.unique(raw_angle[keep], return_inverse=True)
                        cos_u = np.maximum(
                            np.cos(np.deg2rad(np.abs(uniq))).astype(np.float32),
                            np.float32(min_cos),
                        )
                        i_used = intensity[keep] / cos_u[inv]
                        acc.add_sum(x[keep], y[keep], i_used)
                    else:
                        x_used = x[mask]
                        y_used = y[mask]
                        acc.add_sum(x_used, y_used, intensity[mask])

        grid, transform = acc.result("mean", nodata=nodata)
        if not has_intensity:
            grid = np.full_like(grid, nodata, dtype=np.float32)

        write_geotiff(
            out_path, grid, transform, crs=ctx.get("crs"), nodata=nodata,
            metadata=prov_doc,
        )
    else:
        state = {"has_intensity": False, "angle_dim": None}

        def _int_chunks(extent_fn):
            state["has_intensity"] = False
            state["angle_dim"] = None
            with laspy.open(src, laz_backend=backend) as reader:
                dims = list(reader.header.point_format.dimension_names)
                state["has_intensity"] = "intensity" in dims
                has_withheld = "withheld" in dims
                if "scan_angle" in dims:
                    state["angle_dim"] = "scan_angle"
                elif "scan_angle_rank" in dims:
                    state["angle_dim"] = "scan_angle_rank"
                if not state["has_intensity"]:
                    return
                ang_dim = state["angle_dim"]
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = extent_fn(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if not mask.any():
                        continue
                    intensity = np.asarray(chunk.intensity).astype(np.float32)
                    if normalize and ang_dim:
                        raw_angle = np.asarray(
                            getattr(chunk, ang_dim), dtype=np.float32
                        )
                        if ang_dim == "scan_angle":
                            sample = raw_angle[:min(raw_angle.size, 1 << 16)]
                            if sample.size and np.nanmax(np.abs(sample)) > 90.0:
                                raw_angle = raw_angle * np.float32(0.006)
                        keep = (np.abs(raw_angle) <= max_angle_deg) & mask
                        if not keep.any():
                            continue
                        uniq, inv = np.unique(raw_angle[keep], return_inverse=True)
                        cos_u = np.maximum(
                            np.cos(np.deg2rad(np.abs(uniq))).astype(np.float32),
                            np.float32(min_cos),
                        )
                        yield x[keep], y[keep], (intensity[keep] / cos_u[inv])
                    else:
                        yield x[mask], y[mask], intensity[mask]

        write_windowed_tile_raster(
            out_path,
            transform,
            cols,
            rows,
            _int_chunks,
            reducer="mean_f32",
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
            memory_budget_bytes=grid_budget,
        )
        has_intensity = state["has_intensity"]
        angle_dim = state["angle_dim"]

    if not has_intensity:
        warnings.append(
            "Source has no intensity dimension; intensity orthophoto set to "
            "NODATA."
        )
    elif normalize and angle_dim is None:
        warnings.append(
            "Source has no scan_angle/scan_angle_rank dimension; intensity "
            "normalization skipped."
        )

    result = {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}
    if warnings:
        result["warnings"] = warnings
    return result


def barrier_intensity_ortho(ctx: dict) -> dict:
    """Merge intensity tiles and apply a NODATA-aware median filter."""
    from lynceus.processing import provenance
    from lynceus.processing.raster import finish_mosaic

    prov_doc = provenance.build_provenance(ctx, "intensity_mosaic.tif")
    from lynceus.nodes._paths import scoped_dir, scoped_file

    paths = sorted(scoped_dir(ctx, "intensity").glob("*.tif"))
    if not paths:
        raise RuntimeError("No intensity tiles generated")
    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "intensity_mosaic.tif")
    median_size = 3 if ctx.get("median_filter_enabled", True) else 0
    finish_mosaic(
        paths, out_path, crs=ctx.get("crs"), nodata=nodata, metadata=prov_doc,
        median_size=median_size,
        crop_to_valid=False,
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )

    return {"file": out_path, "kind": "intensity_ortho", "node": NODE_ID}


