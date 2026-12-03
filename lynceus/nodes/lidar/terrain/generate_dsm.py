# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- DSM generation from point cloud.

Tile task: rasterizes max-Z of all points (core-masked) per tile.
Barrier task: merges all DSM tiles, applies hole-filling and smoothing.
"""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import point_src
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.terrain.generate_dsm"
NODE_NAME = "Generate DSM"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Generate DSM</b> -- Top-Surface Elevation Model<br><br>"
    "Creates an elevation raster capturing the top of everything the laser hit: "
    "tree canopies, rooftops, power structures, and exposed ground.<br><br>"
    "<b>How it works:</b> For each grid cell, records the highest return "
    "elevation (or chosen statistical summary), fills minor pinholes, and "
    "optionally softens single-pixel spikes into a clean GeoTIFF.<br><br>"
    "<b>Tips:</b> Keep <i>Max fill distance</i> small (1-2 m) so rooftops do "
    "not smear outward across streets. Wire both <i>Generate DTM</i> and "
    "<i>Generate DSM</i> into <i>Generate CHM</i> using the same grid cell "
    "size to map vegetation height."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "tile_task": "tile_generate_dsm",
    "barrier_task": "barrier_generate_dsm",
    "input_port": "point_cloud",
    "output_port": "raster",
    "input_globs": ("dsm/**/*.tif",),
    # Streams 2M-point chunks into a small grid accumulator (no full cloud held).
    "tile_weight_factor": 0.25,
    # Accumulator working set (RASTER_GRID_BYTES_PER_CELL): the tile grid
    # scales with tile AREA at resolution, not with points.
    "grid_bytes_per_cell": 32,
    "grid_resolution_keys": ("resolution",),
    # Dispatch working set in cell copies (merge + fill + smooth): the
    # gate budgets the direct need when it fits, the window peak when
    # it streams.
    "merge_copies": 20.0,
    "output_files": {"raster": "dsm_mosaic.tif"},
    "qml": {"dsm_mosaic.tif": "dsm"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 5.0,
            "label": "Grid cell size (m)",
            "description": "Pixel resolution of the output surface raster in meters.",
            "impact": "Smaller pixels preserve sharp building edges and small tree crowns, at the cost of larger files and longer processing time.",
            "group": "Grid",
        },
        "interpolation_method": {
            "type": "str",
            "default": "max",
            "label": "Height per cell",
            "options": [
                ("Highest point in cell (standard DSM)", "max"),
                ("Distance-weighted average (IDW, smooth)", "idw"),
                ("Median elevation (spike-resistant)", "median"),
                ("Average elevation", "mean"),
                ("Lowest point in cell", "min"),
            ],
            "option_hints": {
                "max": "Uses the highest return per pixel -- standard choice for tree tops and rooftop outlines.",
                "idw": "Produces a smoother upper surface by weighting nearby points smoothly.",
                "median": "Resists stray bird or wire hits better than Highest, at slight cost to sharp crown peaks.",
                "mean": "Averages all points in the pixel; smooths noisy returns over roofs and foliage.",
                "min": "Takes the lowest point per pixel (rare for DSM; behaves like a first-pass terrain look).",
            },
            "description": "How points inside each pixel are summarized into a single surface elevation.",
            "impact": "Highest captures true maximum tree and building heights; Median helps if high noise outliers were not cleaned beforehand.",
            "group": "Grid",
        },
        "hole_fill_enabled": {
            "type": "bool",
            "default": True,
            "label": "Fill small gaps",
            "description": "Closes isolated empty pixels between returns using nearby valid cells.",
            "impact": "Prevents tiny missing pixels in dense maps. Turn off if you want strictly raw sensor coverage.",
            "group": "Hole Filling",
        },
        "hole_fill_max_dist_m": {
            "type": "float",
            "default": 1.5,
            "minimum": 0.0,
            "maximum": 10.0,
            "label": "Max fill distance (m)",
            "description": "Maximum distance in meters to fill empty pixels from neighboring surface values.",
            "impact": "Keep compact (1-2 m) so tall buildings or trees do not stretch artificially into adjacent courtyards or roads.",
            "group": "Hole Filling",
            "visible_when": {"hole_fill_enabled": True},
        },
        "smooth_enabled": {
            "type": "bool",
            "default": True,
            "label": "Smooth surface",
            "description": "Applies light Gaussian smoothing to reduce single-pixel noise.",
            "impact": "Gives cleaner forest canopy envelopes. Disable for crisp architectural roof corners.",
            "group": "Smoothing",
        },
        "smooth_sigma": {
            "type": "float",
            "default": 0.5,
            "minimum": 0.0,
            "maximum": 3.0,
            "label": "Smoothing radius (cells)",
            "description": "Gaussian smoothing strength measured in grid pixels.",
            "impact": "Light smoothing (0.4-0.8) reduces noisy spikes while keeping tree crowns distinct; higher values blur narrow gaps.",
            "group": "Smoothing",
            "visible_when": {"smooth_enabled": True},
        },
        "crop_to_valid": {
            "type": "bool",
            "default": True,
            "label": "Trim empty borders",
            "description": "Crops empty margin rows and columns around irregular or diagonal surveys.",
            "impact": "Reduces output file size by removing unused perimeter padding.",
            "group": "Output",
            "advanced": True,
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written to pixels with no elevation measurements.",
            "impact": "Standard GIS convention is -9999.0. Change only for software expecting a different value.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def tile_generate_dsm(tile: dict, ctx: dict) -> dict:
    """Rasterize max-Z of all points for a single tile."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        RASTER_GRID_BYTES_PER_CELL,
        TileAccumulator,
        tile_grid_fits,
        tile_grid_geometry,
        write_geotiff,
        write_windowed_tile_raster,
    )
    from lynceus.processing.tiler import _laz_backend

    from lynceus.nodes._paths import tile_raster_path

    out_path = tile_raster_path(tile, ctx, "dsm")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.tif")
    src = point_src(tile, ctx)
    interp_method = ctx.get("interpolation_method", "max")
    resolution = float(ctx.get("resolution", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    grid_budget = ctx.get("_raster_grid_memory_budget_bytes")
    transform, cols, rows = tile_grid_geometry(tile, resolution)
    fits, _ = tile_grid_fits(cols, rows, RASTER_GRID_BYTES_PER_CELL, grid_budget)
    backend = _laz_backend()

    if fits:
        acc = TileAccumulator(
            tile,
            resolution,
            interp_method,
            memory_budget_bytes=grid_budget,
        )

        with laspy.open(src, laz_backend=backend) as reader:
            has_withheld = "withheld" in reader.header.point_format.dimension_names
            for chunk in reader.chunk_iterator(2_000_000):
                x = np.asarray(chunk.x)
                y = np.asarray(chunk.y)
                z = np.asarray(chunk.z)
                mask = acc.extent_mask(x, y)
                if has_withheld:
                    # Vendor-withheld points are excluded from surfaces.
                    mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                if mask.any():
                    acc.add(x[mask], y[mask], z[mask])

        grid, transform = acc.result()
        write_geotiff(
            out_path, grid, transform, crs=ctx.get("crs"), nodata=nodata,
            metadata=prov_doc,
        )
    else:
        def _dsm_chunks(extent_fn):
            with laspy.open(src, laz_backend=backend) as reader:
                has_withheld = (
                    "withheld" in reader.header.point_format.dimension_names
                )
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    z = np.asarray(chunk.z)
                    mask = extent_fn(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if mask.any():
                        yield x[mask], y[mask], z[mask]

        write_windowed_tile_raster(
            out_path,
            transform,
            cols,
            rows,
            _dsm_chunks,
            reducer=interp_method,
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
            memory_budget_bytes=grid_budget,
        )
    return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}


def barrier_generate_dsm(ctx: dict) -> dict:
    """Merge all DSM tiles, then apply hole-filling, smoothing and crop."""
    from lynceus.processing import provenance
    from lynceus.processing.raster import finish_mosaic

    prov_doc = provenance.build_provenance(ctx, "dsm_mosaic.tif")
    from lynceus.nodes._paths import scoped_dir, scoped_file

    paths = sorted(scoped_dir(ctx, "dsm").glob("*.tif"))
    if not paths:
        raise RuntimeError("No DSM tiles generated")
    nodata = ctx.get("nodata_value", -9999.0)
    out_path = scoped_file(ctx, "dsm_mosaic.tif")
    fill_dist = 0.0
    if ctx.get("hole_fill_enabled", True):
        fill_dist = ctx.get("hole_fill_max_dist_m", 1.5)
    sigma = 0.0
    if ctx.get("smooth_enabled", True):
        sigma = ctx.get("smooth_sigma", 0.5)
    finish_mosaic(
        paths, out_path, crs=ctx.get("crs"), nodata=nodata, metadata=prov_doc,
        fill_dist_m=fill_dist, smooth_sigma=sigma,
        resolution=ctx.get("resolution", 1.0),
        crop_to_valid=ctx.get("crop_to_valid", True),
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )
    return {"file": out_path, "kind": "DSM", "node": NODE_ID}



