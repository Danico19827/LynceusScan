# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- flightline coverage map from point_source_id.

Tile task: counts unique point_source_id values per cell (coverage) or point
density per cell. Barrier task: merges all tiles into a mosaic.
"""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import point_src
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.analysis.flightline_coverage"
NODE_NAME = "Flightline Coverage"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Flightline Coverage</b> -- Swath Overlap Quality Check<br><br>"
    "Creates a quality-control raster showing how many distinct flight passes "
    "(swaths) covered each part of the survey, helping you spot strip seams, "
    "coverage gaps, or heavy overlap.<br><br>"
    "<b>How it works:</b> Counts unique flight-line IDs "
    "(<i>point_source_id</i>) inside each grid cell, or switches to simple "
    "point density per pixel.<br><br>"
    "<b>Tips:</b> Areas with only 1 flight line are more vulnerable to missing "
    "returns or scan-edge distortion. Note: requires <i>point_source_id</i> to "
    "be populated in the source file for line counting."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "tile_task": "tile_flightline_coverage",
    "barrier_task": "barrier_flightline_coverage",
    "tile_weight_factor": 0.25,
    "input_port": "point_cloud",
    "output_files": {"raster": "coverage_mosaic.tif"},
    "output_port": "raster",
    "input_globs": ("coverage/**/*.tif",),
    "output_globs": ("coverage/**/*.tif", "coverage_mosaic.tif"),
    # CountAccumulator (int32 count + float32 sum): the tile grid scales
    # with tile AREA at resolution, not with points.
    "grid_bytes_per_cell": 8,
    "grid_resolution_keys": ("resolution",),
    # Dispatch working set in cell copies (plain merge): the gate budgets
    # the direct need when it fits, the window peak when it streams.
    "merge_copies": 3.0,
    "qml": {"coverage_mosaic.tif": "coverage"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 10.0,
            "label": "Grid cell size (m)",
            "description": "Pixel resolution of the quality-control map in meters.",
            "impact": "Smaller pixels show narrow swath seams accurately; 1-2 m is fast and clear for full-survey coverage checks.",
            "group": "Grid",
        },
        "mode": {
            "type": "str",
            "default": "coverage",
            "label": "Output metric",
            "options": [
                ("Unique flight lines per cell", "coverage"),
                ("Total points per cell (density check)", "density"),
            ],
            "option_hints": {
                "coverage": "Counts how many distinct flight passes overlap at each pixel (1 = single swath, 2+ = overlap zone).",
                "density": "Counts raw returns per pixel to highlight double-dense overlap strips visually.",
            },
            "description": "Whether each pixel counts distinct flight passes or total points.",
            "impact": "Use Unique flight lines to verify swath geometry; switch to Total points to check where overlap doubles point density.",
            "group": "Output",
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written to pixels with zero points or missing flight-line IDs.",
            "impact": "Standard GIS convention is -9999.0. Change only to match an external specification.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def tile_flightline_coverage(tile: dict, ctx: dict) -> dict:
    """Count unique point_source_id values (or density) per cell for a tile."""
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

    out_path = tile_raster_path(tile, ctx, "coverage")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.tif")
    cell_size = float(ctx.get("resolution", 1.0))
    mode = str(ctx.get("mode", "coverage"))
    nodata = float(ctx.get("nodata_value", -9999.0))

    src = point_src(tile, ctx)
    grid_budget = ctx.get("_raster_grid_memory_budget_bytes")
    transform, cols, rows = tile_grid_geometry(tile, cell_size)
    fits, _ = tile_grid_fits(cols, rows, RASTER_GRID_BYTES_PER_CELL, grid_budget)
    backend = _laz_backend()
    needs_source = mode == "coverage"
    has_source = False

    if fits:
        acc = CountAccumulator(
            tile,
            cell_size,
            memory_budget_bytes=grid_budget,
        )
        with laspy.open(src, laz_backend=backend) as reader:
            has_source = (
                "point_source_id"
                in list(reader.header.point_format.dimension_names)
            )
            if has_source or not needs_source:
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = acc.extent_mask(x, y)
                    if not mask.any():
                        continue
                    if needs_source:
                        # Native dtype (uint16 per LAS): no upcast copy.
                        sid = np.asarray(chunk.point_source_id)
                        acc.add_unique(x[mask], y[mask], sid[mask])
                    else:
                        acc.add(x[mask], y[mask])

        result_mode = "unique" if needs_source else "count"
        grid, transform = acc.result(result_mode, nodata=nodata)
        degrade = needs_source and not has_source
        if degrade:
            grid = np.full_like(grid, nodata, dtype=np.float32)

        write_geotiff(
            out_path, grid, transform, crs=ctx.get("crs"), nodata=nodata,
            metadata=prov_doc,
        )
    else:
        state = {"has_source": False}

        def _cov_chunks(extent_fn):
            state["has_source"] = False
            with laspy.open(src, laz_backend=backend) as reader:
                has_src = (
                    "point_source_id"
                    in list(reader.header.point_format.dimension_names)
                )
                state["has_source"] = has_src
                if needs_source and not has_src:
                    return
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = extent_fn(x, y)
                    if not mask.any():
                        continue
                    if needs_source:
                        yield x[mask], y[mask], np.asarray(chunk.point_source_id)[mask]
                    else:
                        yield x[mask], y[mask], None

        write_windowed_tile_raster(
            out_path,
            transform,
            cols,
            rows,
            _cov_chunks,
            reducer=("unique" if needs_source else "count"),
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
            memory_budget_bytes=grid_budget,
        )
        has_source = state["has_source"]
        degrade = needs_source and not has_source

    result = {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}
    if degrade:
        result["warnings"] = [
            "Source has no point_source_id dimension; coverage map set to "
            "NODATA."
        ]
    return result


def barrier_flightline_coverage(ctx: dict) -> dict:
    """Merge all coverage tiles into a mosaic."""
    from lynceus.processing import provenance
    from lynceus.processing.raster import finish_mosaic

    prov_doc = provenance.build_provenance(ctx, "coverage_mosaic.tif")
    from lynceus.nodes._paths import scoped_dir, scoped_file

    paths = sorted(scoped_dir(ctx, "coverage").glob("*.tif"))
    if not paths:
        raise RuntimeError("No coverage tiles generated")
    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "coverage_mosaic.tif")
    finish_mosaic(
        paths, out_path, crs=ctx.get("crs"), nodata=nodata, metadata=prov_doc,
        crop_to_valid=False,
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )
    return {"file": out_path, "kind": "coverage_raster", "node": NODE_ID}


