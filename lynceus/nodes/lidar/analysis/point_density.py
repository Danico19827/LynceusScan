# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Point Density Raster (QA density map in pts/m2 or pts/cell)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import point_src
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.analysis.point_density"
NODE_NAME = "Point Density Raster"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Point Density Raster</b> -- Return Density Map<br><br>"
    "Creates a quality-control GeoTIFF showing how many LiDAR points fall in "
    "each grid square -- expressed in points per square meter (<code>pts/m²</code>) "
    "or points per cell -- to spot sparse patches, flight gaps, or high-"
    "density overlaps.<br><br>"
    "<b>How it works:</b> Counts matching points across the entire survey "
    "(automatically skipping vendor-withheld points) and merges a seamless "
    "density raster.<br><br>"
    "<b>Tips:</b> Pick <i>First Returns</i> at 1 m resolution to verify laser "
    "pulse density specifications (such as USGS QL1/QL2), or choose "
    "<i>Ground Returns</i> after classifying ground to check bare-earth coverage "
    "under dense forest."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "tile_task": "tile_point_density",
    "barrier_task": "barrier_point_density",
    "tile_weight_factor": 0.25,
    "input_port": "point_cloud",
    "output_files": {"raster": "point_density_mosaic.tif"},
    "output_port": "raster",
    "input_globs": ("point_density/**/*.tif",),
    "output_globs": ("point_density/**/*.tif", "point_density_mosaic.tif"),
    "grid_bytes_per_cell": 8,
    "grid_resolution_keys": ("resolution",),
    "merge_copies": 8.0,
    "qml": {"point_density_mosaic.tif": "density"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.1,
            "maximum": 100.0,
            "label": "Grid cell size (m)",
            "description": "Pixel width and height in meters used to aggregate point counts.",
            "impact": "A 1 m pixel directly equals 1 square meter. Larger pixels smooth local randomness; smaller pixels highlight narrow dropouts.",
            "group": "Grid",
        },
        "return_mode": {
            "type": "str",
            "default": "all",
            "label": "Points to count",
            "options": [
                ("All Returns", "all"),
                ("First Returns", "first_returns"),
                ("Ground Returns (Class 2)", "ground"),
            ],
            "option_hints": {
                "all": "Counts every valid LiDAR point -- measures overall total point density.",
                "first_returns": "Counts only the first reflection of each laser pulse -- standard measure of Nominal Pulse Density (NPD).",
                "ground": "Counts only class 2 ground returns -- reveals bare-earth voids under dense tree canopy.",
            },
            "description": "Which subset of points is tallied inside each cell.",
            "impact": "Use First Returns for acquisition spec audits, All Returns for general density, and Ground Returns to check DTM support.",
            "group": "Filter",
        },
        "units": {
            "type": "str",
            "default": "per_m2",
            "label": "Output units",
            "options": [
                ("Points per m²", "per_m2"),
                ("Points per cell", "per_cell"),
            ],
            "option_hints": {
                "per_m2": "Divides the cell count by pixel area (m²) so values stay comparable regardless of grid size.",
                "per_cell": "Writes the raw integer number of points inside each pixel.",
            },
            "description": "Whether densities are normalized per square meter or left as raw counts per pixel.",
            "impact": "Use Points per m² whenever comparing runs made at different resolutions.",
            "group": "Output",
        },
        "empty_as_zero": {
            "type": "bool",
            "default": False,
            "label": "Write 0 in empty cells",
            "description": "Marks unhit pixels inside the survey blocks as 0 instead of NoData.",
            "impact": "Enable for strict quality-control averages where dropouts should lower mean density; disable to crop empty margins cleanly.",
            "group": "Grid",
        },
        "hole_fill_enabled": {
            "type": "bool",
            "default": False,
            "label": "Fill small gaps",
            "description": "Bridges tiny isolated NoData cells from the nearest valid neighbor.",
            "impact": "Keep off for strict point-density audits; enable only for smooth cartographic display.",
            "group": "Hole Filling",
        },
        "hole_fill_max_dist_m": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.5,
            "maximum": 50.0,
            "label": "Max fill distance (m)",
            "description": "Maximum distance in meters to fill empty cells when gap filling is enabled.",
            "impact": "Larger distances smooth over wider dropouts.",
            "group": "Hole Filling",
            "visible_when": {"hole_fill_enabled": True},
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written to pixels with zero points when zero-filling is off.",
            "impact": "Standard GIS convention is -9999.0. Change only to match an external specification.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def tile_point_density(tile: dict, ctx: dict) -> dict:
    """Count matching LiDAR returns per cell for one tile."""
    import laspy
    import numpy as np

    from lynceus.nodes._paths import tile_raster_path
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

    out_path = tile_raster_path(tile, ctx, "point_density")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.tif")
    src = point_src(tile, ctx)
    cell_size = float(ctx.get("resolution", 1.0))
    return_mode = str(ctx.get("return_mode", "all") or "all").strip().lower()
    if return_mode not in {"all", "first_returns", "ground"}:
        raise RuntimeError(
            f"Point Density Raster: unknown return_mode {return_mode!r}"
        )
    units = str(ctx.get("units", "per_m2") or "per_m2").strip().lower()
    if units not in {"per_m2", "per_cell"}:
        raise RuntimeError(f"Point Density Raster: unknown units {units!r}")
    empty_as_zero = bool(ctx.get("empty_as_zero", False))
    nodata = float(ctx.get("nodata_value", -9999.0))

    grid_budget = int(ctx.get("_raster_grid_memory_budget_bytes", 0) or 0) or None
    transform, cols, rows = tile_grid_geometry(tile, cell_size)
    fits, _ = tile_grid_fits(cols, rows, RASTER_GRID_BYTES_PER_CELL, grid_budget)
    backend = _laz_backend()
    warnings: list[str] = []

    if fits:
        acc = CountAccumulator(tile, cell_size, memory_budget_bytes=grid_budget)
        matched_any = False
        with laspy.open(src, laz_backend=backend) as reader:
            dims = set(reader.header.point_format.dimension_names)
            has_withheld = "withheld" in dims
            has_ret = "return_number" in dims
            has_cls = "classification" in dims

            if return_mode == "first_returns" and not has_ret:
                warnings.append(
                    "Point cloud lacks 'return_number'; first-return density tile set to NODATA."
                )
            elif return_mode == "ground" and not has_cls:
                warnings.append(
                    "Point cloud lacks 'classification'; ground density tile set to NODATA."
                )
            else:
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = acc.extent_mask(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if return_mode == "first_returns":
                        mask = mask & (np.asarray(chunk.return_number) == 1)
                    elif return_mode == "ground":
                        mask = mask & (np.asarray(chunk.classification) == GROUND_CLASS)
                    if not mask.any():
                        continue
                    matched_any = True
                    acc.add(x[mask], y[mask])

        if return_mode == "ground" and has_cls and not matched_any:
            warnings.append(
                "No ground (class 2) points found in tile; ground density written as empty."
            )

        counts, transform = acc.result("count", nodata=nodata)
        valid = counts != nodata
        if empty_as_zero:
            grid = np.where(valid, counts, 0.0).astype(np.float32)
            if units == "per_m2":
                grid = (grid / float(cell_size * cell_size)).astype(np.float32)
        else:
            grid = counts.copy()
            if units == "per_m2" and valid.any():
                grid[valid] = (grid[valid] / float(cell_size * cell_size)).astype(
                    np.float32
                )

        write_geotiff(
            out_path,
            grid,
            transform,
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
        )
    else:
        state = {"matched_any": False, "has_cls": False, "missing_warn": None}
        area_m2 = float(cell_size * cell_size)

        def _density_chunks(extent_fn):
            state["matched_any"] = False
            state["missing_warn"] = None
            with laspy.open(src, laz_backend=backend) as reader:
                dims = set(reader.header.point_format.dimension_names)
                has_withheld = "withheld" in dims
                has_ret = "return_number" in dims
                has_cls = "classification" in dims
                state["has_cls"] = has_cls
                if return_mode == "first_returns" and not has_ret:
                    state["missing_warn"] = (
                        "Point cloud lacks 'return_number'; first-return density tile set to NODATA."
                    )
                    return
                if return_mode == "ground" and not has_cls:
                    state["missing_warn"] = (
                        "Point cloud lacks 'classification'; ground density tile set to NODATA."
                    )
                    return
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    mask = extent_fn(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if return_mode == "first_returns":
                        mask = mask & (np.asarray(chunk.return_number) == 1)
                    elif return_mode == "ground":
                        mask = mask & (np.asarray(chunk.classification) == GROUND_CLASS)
                    if not mask.any():
                        continue
                    state["matched_any"] = True
                    yield x[mask], y[mask], None

        def _post_density(arr: np.ndarray) -> np.ndarray:
            valid = arr != nodata
            if empty_as_zero:
                out = np.where(valid, arr, 0.0).astype(np.float32)
                if units == "per_m2":
                    out = (out / area_m2).astype(np.float32)
                return out
            if units == "per_m2" and valid.any():
                out = arr.copy()
                out[valid] = (out[valid] / area_m2).astype(np.float32)
                return out
            return arr

        write_windowed_tile_raster(
            out_path,
            transform,
            cols,
            rows,
            _density_chunks,
            reducer="count",
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
            memory_budget_bytes=grid_budget,
            post_fn=_post_density,
            empty_fill_value=(0.0 if empty_as_zero else None),
        )
        if state["missing_warn"]:
            warnings.append(state["missing_warn"])
        elif return_mode == "ground" and state["has_cls"] and not state["matched_any"]:
            warnings.append(
                "No ground (class 2) points found in tile; ground density written as empty."
            )

    result: dict = {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}
    if warnings:
        result["warnings"] = warnings
    return result


def barrier_point_density(ctx: dict) -> dict:
    """Merge all point-density tiles into a single QA mosaic."""
    from lynceus.nodes._paths import scoped_dir, scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster import finish_mosaic

    prov_doc = provenance.build_provenance(ctx, "point_density_mosaic.tif")
    paths = sorted(scoped_dir(ctx, "point_density").glob("*.tif"))
    if not paths:
        raise RuntimeError("No point density tiles generated")

    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "point_density_mosaic.tif")
    fill_dist = 0.0
    if ctx.get("hole_fill_enabled", False):
        fill_dist = float(ctx.get("hole_fill_max_dist_m", 3.0))

    finish_mosaic(
        paths,
        out_path,
        crs=ctx.get("crs"),
        nodata=nodata,
        metadata=prov_doc,
        fill_dist_m=fill_dist,
        resolution=float(ctx.get("resolution", 1.0)),
        crop_to_valid=not bool(ctx.get("empty_as_zero", False)),
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )
    return {"file": out_path, "kind": "point_density", "node": NODE_ID}
