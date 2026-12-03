# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- canopy penetration map from classified point cloud.

Tile task: counts total and ground (class 2) points per cell and computes the
ground/total ratio. Barrier task: merges all tiles into a mosaic.
"""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import point_src
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.analysis.canopy_penetration"
NODE_NAME = "Canopy Penetration"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Canopy Penetration</b> -- Ground-to-Total Return Ratio<br><br>"
    "Maps how easily the laser beam reaches bare earth beneath vegetation by "
    "computing the share of ground points (class 2) out of all points in each "
    "grid cell (0 = completely blocked canopy, 1 = open ground).<br><br>"
    "<b>How it works:</b> Divides ground point counts by total point counts "
    "in every pixel to produce a continuous GeoTIFF from 0 to 1. Needs ground-"
    "classified data (class 2).<br><br>"
    "<b>Tips:</b> Connect after <i>Classify Ground</i> (or an already-"
    "classified LAZ file). Use cell sizes of 1-5 m for clear forest gap "
    "patterns without noisy empty cells."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "tile_task": "tile_canopy_penetration",
    "barrier_task": "barrier_canopy_penetration",
    "tile_weight_factor": 0.25,
    "input_port": "point_cloud",
    "output_files": {"raster": "canopy_penetration_mosaic.tif"},
    "output_port": "raster",
    "input_globs": ("canopy_penetration/**/*.tif",),
    "output_globs": ("canopy_penetration/**/*.tif", "canopy_penetration_mosaic.tif"),
    # Two CountAccumulators (int32 count + float32 sum each): the tile grids
    # scale with tile AREA at resolution, not with points.
    "grid_bytes_per_cell": 16,
    "grid_resolution_keys": ("resolution",),
    # Dispatch working set in cell copies (merge + fill): the gate
    # budgets the direct need when it fits, the window peak when it
    # streams.
    "merge_copies": 12.0,
    "requires": {"classified": True},
    "qml": {"canopy_penetration_mosaic.tif": "penetration"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 10.0,
            "label": "Grid cell size (m)",
            "description": "Pixel size in meters for the penetration map.",
            "impact": "Larger pixels (2-5 m) summarize forest openness reliably; very fine pixels (< 0.5 m) may show random point gaps rather than true canopy holes.",
            "group": "Grid",
        },
        "hole_fill_enabled": {
            "type": "bool",
            "default": False,
            "label": "Fill small gaps",
            "description": "Closes isolated empty pixels that received no laser returns.",
            "impact": "Helpful in sparse-return forests for smoother visual maps. Keep disabled when water bodies or survey gaps should remain empty.",
            "group": "Hole Filling",
        },
        "hole_fill_max_dist_m": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.0,
            "maximum": 30.0,
            "label": "Max fill distance (m)",
            "description": "Maximum distance in meters to fill empty cells from nearby valid ratios.",
            "impact": "Higher values bridge wider gaps under heavy foliage; set to 0 or turn off gap filling to keep strict measured pixels only.",
            "group": "Hole Filling",
            "visible_when": {"hole_fill_enabled": True},
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written to cells that contain no valid points or no classification data.",
            "impact": "Standard GIS convention is -9999.0. Change only to match an external specification.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def tile_canopy_penetration(tile: dict, ctx: dict) -> dict:
    """Compute ground/total ratio per cell for one tile."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        GROUND_CLASS,
        RASTER_GRID_BYTES_PER_CELL,
        CountAccumulator,
        tile_grid_fits,
        tile_grid_geometry,
        write_geotiff,
        write_windowed_tile_raster,
    )
    from lynceus.processing.tiler import _laz_backend

    from lynceus.nodes._paths import tile_raster_path

    out_path = tile_raster_path(tile, ctx, "canopy_penetration")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.tif")
    src = point_src(tile, ctx)
    cell_size = float(ctx.get("resolution", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))

    grid_budget = int(ctx.get("_raster_grid_memory_budget_bytes", 0) or 0)
    accumulator_budget = grid_budget // 2 if grid_budget else None
    transform, cols, rows = tile_grid_geometry(tile, cell_size)
    fits, _ = tile_grid_fits(
        cols, rows, RASTER_GRID_BYTES_PER_CELL, accumulator_budget
    )
    backend = _laz_backend()

    has_class = False
    ground_found = False
    if fits:
        acc_total = CountAccumulator(
            tile, cell_size, memory_budget_bytes=accumulator_budget
        )
        acc_ground = CountAccumulator(
            tile, cell_size, memory_budget_bytes=accumulator_budget
        )

        with laspy.open(src, laz_backend=backend) as reader:
            has_class = (
                "classification"
                in reader.header.point_format.dimension_names
            )
            has_withheld = "withheld" in reader.header.point_format.dimension_names
            for chunk in reader.chunk_iterator(2_000_000):
                x = np.asarray(chunk.x)
                y = np.asarray(chunk.y)
                mask = acc_total.extent_mask(x, y)
                if has_withheld:
                    # Vendor-withheld points are excluded from metrics.
                    mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                if not mask.any():
                    continue
                # One index computation per chunk feeds both accumulators; the
                # ground subset reuses the already-computed indices.
                xm, ym = x[mask], y[mask]
                flat = acc_total.flat(xm, ym)
                acc_total.add(xm, ym, flat=flat)
                if has_class:
                    cls_m = np.asarray(chunk.classification)[mask]
                    gpos = cls_m == GROUND_CLASS
                    if gpos.any():
                        ground_found = True
                        acc_ground.add(xm[gpos], ym[gpos], flat=flat[gpos])

        grid_all, transform = acc_total.result("count", nodata=nodata)
        if has_class and ground_found:
            grid_ground, _ = acc_ground.result("count", nodata=nodata)
            ratio = np.full_like(grid_all, nodata, dtype=np.float32)
            valid = grid_all != nodata
            ratio[valid] = np.clip(
                grid_ground[valid] / grid_all[valid], 0.0, 1.0
            )
            grid = ratio
        else:
            grid = np.full_like(grid_all, nodata, dtype=np.float32)

        write_geotiff(
            out_path, grid, transform, crs=ctx.get("crs"), nodata=nodata,
            metadata=prov_doc,
        )
    else:
        state = {"has_class": False, "ground_found": False}

        def _pen_chunks(extent_fn):
            state["has_class"] = False
            state["ground_found"] = False
            with laspy.open(src, laz_backend=backend) as reader:
                dims = reader.header.point_format.dimension_names
                has_cls = "classification" in dims
                has_withheld = "withheld" in dims
                state["has_class"] = has_cls
                if not has_cls:
                    return
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = extent_fn(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if not mask.any():
                        continue
                    cls_m = np.asarray(chunk.classification)[mask]
                    gpos = cls_m == GROUND_CLASS
                    if gpos.any():
                        state["ground_found"] = True
                    yield x[mask], y[mask], gpos.astype(np.uint8)

        def _post_pen(arr: np.ndarray) -> np.ndarray:
            if state["has_class"] and state["ground_found"]:
                return arr
            return np.full_like(arr, nodata, dtype=np.float32)

        write_windowed_tile_raster(
            out_path,
            transform,
            cols,
            rows,
            _pen_chunks,
            reducer="ratio",
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
            memory_budget_bytes=(grid_budget or None),
            post_fn=_post_pen,
        )
        has_class = state["has_class"]
        ground_found = state["ground_found"]

    result = {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}
    if not (has_class and ground_found):
        result["warnings"] = [
            "No ground (class 2) points found; canopy penetration map set "
            "to NODATA."
        ]
    return result


def barrier_canopy_penetration(ctx: dict) -> dict:
    """Merge all penetration tiles into a mosaic (optional hole-filling)."""
    from lynceus.processing import provenance
    from lynceus.processing.raster import finish_mosaic

    prov_doc = provenance.build_provenance(ctx, "canopy_penetration_mosaic.tif")
    from lynceus.nodes._paths import scoped_dir, scoped_file

    paths = sorted(scoped_dir(ctx, "canopy_penetration").glob("*.tif"))
    if not paths:
        raise RuntimeError("No canopy penetration tiles generated")
    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "canopy_penetration_mosaic.tif")
    fill_dist = 0.0
    if ctx.get("hole_fill_enabled", False):
        fill_dist = float(ctx.get("hole_fill_max_dist_m", 3.0))
    finish_mosaic(
        paths, out_path, crs=ctx.get("crs"), nodata=nodata, metadata=prov_doc,
        fill_dist_m=fill_dist, resolution=float(ctx.get("resolution", 1.0)),
        crop_to_valid=False,
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )

    return {"file": out_path, "kind": "canopy_penetration", "node": NODE_ID}


