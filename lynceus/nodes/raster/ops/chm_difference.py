# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- CHM Difference (A - B) between two CHM mosaics.

Barrier-only combination node (F2): imports TWO CHM mosaics (typically two
Input Raster nodes set to the CHM strategy, or two input flights) and writes
the per-cell difference A - B as a generic raster. Both inputs are the same
port type, so the two paths arrive positionally as `ctx["in0_path"]` and
`ctx["in1_path"]`.
"""

from __future__ import annotations

from lynceus.nodes._point_source import clean_crs
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.chm_difference"
NODE_NAME = "CHM Difference"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>CHM Difference</b> -- Canopy Height Change (A - B)<br><br>"
    "Subtracts two Canopy Height Models pixel by pixel "
    "(<code>CHM A - CHM B</code>) to reveal vegetation growth, thinning, storm "
    "damage, or harvesting between two dates.<br><br>"
    "<b>How it works:</b> Aligns CHM B onto CHM A's grid and subtracts them. "
    "Positive values mean taller canopy in A (growth or regrowth); negative "
    "values mean lower canopy in A (harvesting or branch loss). Missing pixels "
    "stay empty.<br><br>"
    "<b>Tips:</b> Compare two LiDAR flights or import two saved CHM GeoTIFFs "
    "with <i>Input Raster</i> nodes."
)

INPUTS = (
    PortDef(PortType.RASTER, name="CHM A"),
    PortDef(PortType.RASTER, name="CHM B"),
)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_chm_difference",
    "input_ports": ("raster", "raster"),
    "output_files": {"raster": "chm_difference.tif"},
    "output_port": "raster",
    "output_globs": ("chm_difference.tif",),
    "qml": {"chm_difference.tif": "chm"},
    "config_schema": {
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker written to pixels with missing data in either input CHM.",
            "impact": "Keep -9999.0 for compatibility with QGIS and standard GIS tools.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}




def barrier_chm_difference(ctx: dict) -> dict:
    """Compute CHM(A) - CHM(B) aligned to CHM A's grid; NODATA elsewhere."""
    from pathlib import Path

    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        _valid_bounds,
        align_to_grid,
        load_dem_masked,
        refuse_if_unfit,
        write_geotiff,
    )

    prov_doc = provenance.build_provenance(ctx, "chm_difference.tif")
    from lynceus.nodes._paths import scoped_file

    session = Path(ctx["session_dir"])
    a_path = Path(ctx.get("in0_path", str(session / "chm_mosaic.tif")))
    b_path = Path(ctx.get("in1_path", str(session / "chm_mosaic.tif")))
    if not a_path.is_file() or not b_path.is_file():
        raise RuntimeError(
            "CHM Difference requires two CHM mosaics (CHM A and CHM B)"
        )
    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "chm_difference.tif")

    # Two full float64 DEMs plus aligned copy and masks (~8x the inputs
    # once decompressed): refuse honestly before any full read.
    refuse_if_unfit([a_path, b_path], 8.0,
                    ctx.get("_raster_grid_memory_budget_bytes"),
                    "CHM difference")

    # Each input honors its own file tag (plus NaN, always); both remap to
    # the house nodata so the masks below stay exact on foreign rasters.
    a_arr, a_transform, crs_a, _ = load_dem_masked(a_path, nodata)
    b_arr, b_transform, _crs_b, _ = load_dem_masked(b_path, nodata)

    valid_a = _valid_bounds(a_arr, a_transform, nodata)
    valid_b = _valid_bounds(b_arr, b_transform, nodata)
    crs_out = clean_crs(ctx.get("crs")) or crs_a
    if valid_a is None or valid_b is None:
        grid = np.full(a_arr.shape, nodata, dtype=np.float32)
        write_geotiff(
            out_path, grid, a_transform, crs=crs_out, nodata=nodata,
            metadata=prov_doc,
        )
        return {
            "file": out_path,
            "kind": "CHM Difference",
            "node": NODE_ID,
            "warnings": [
                "One of the CHM inputs has no valid data; "
                "difference written as all-NODATA"
            ],
        }

    b_aligned = align_to_grid(b_arr, b_transform, a_arr.shape, a_transform, nodata)
    both_valid = (
        (a_arr != nodata)
        & np.isfinite(a_arr)
        & (b_aligned != nodata)
        & np.isfinite(b_aligned)
    )
    diff = np.full(a_arr.shape, nodata, dtype=np.float32)
    raw_diff = a_arr[both_valid] - b_aligned[both_valid]
    diff[both_valid] = np.where(np.isfinite(raw_diff), raw_diff, nodata)

    write_geotiff(
        out_path, diff, a_transform, crs=crs_out, nodata=nodata, metadata=prov_doc
    )
    return {"file": out_path, "kind": "CHM Difference", "node": NODE_ID}