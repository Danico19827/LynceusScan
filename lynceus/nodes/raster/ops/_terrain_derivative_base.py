# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared Horn-1981 barrier machinery for the Terrain Derivatives family.

This module is NOT a node (no NODE_ID): variant modules call
``run_terrain_derivative`` with their specific 3x3 Horn kernel.
"""

from __future__ import annotations

TERRAIN_FAMILY_ID = "lynceus.nodes.raster.ops.terrain_derivatives"

TERRAIN_BASE_SCHEMA = {
    "z_factor": {
        "type": "float",
        "default": 1.0,
        "minimum": 0.1,
        "maximum": 10.0,
        "label": "Vertical exaggeration (Z factor)",
        "description": "Multiplies terrain height before computing relief (keep 1.0 when horizontal and vertical units are both meters).",
        "impact": "Values above 1.0 emphasize gentle relief in flat terrain; values below 1.0 soften extreme slopes across every derivative.",
        "group": "Terrain",
    },
    "nodata_value": {
        "type": "float",
        "default": -9999.0,
        "minimum": -99999.0,
        "maximum": 99999.0,
        "label": "No-data value",
        "description": "Numeric marker written to missing pixels and the outer 1-pixel rim.",
        "impact": "Keep -9999.0 for compatibility with QGIS and standard GIS software.",
        "group": "Advanced",
        "advanced": True,
    },
}

HILLSHADE_SCHEMA = {
    "azimuth_deg": {
        "type": "float",
        "default": 315.0,
        "minimum": 0.0,
        "maximum": 360.0,
        "label": "Sun compass angle (azimuth, deg)",
        "description": "Compass direction of the sun clockwise from north (0 = N, 90 = E, 180 = S, 270 = W, 315 = NW).",
        "impact": "315 deg (northwest) is the cartographic standard so hills appear raised instead of inverted.",
        "group": "Terrain",
    },
    "altitude_deg": {
        "type": "float",
        "default": 45.0,
        "minimum": 0.0,
        "maximum": 90.0,
        "label": "Sun height above horizon (deg)",
        "description": "Elevation angle of the sun from 0 deg (horizon) to 90 deg (directly overhead).",
        "impact": "Lower sun angles (25-45 deg) sharpen fine relief with longer shadows; 90 deg flattens shading.",
        "group": "Terrain",
    },
    **TERRAIN_BASE_SCHEMA,
}

MULTIHILLSHADE_SCHEMA = {
    "altitude_deg": {
        "type": "float",
        "default": 30.0,
        "minimum": 0.0,
        "maximum": 90.0,
        "label": "Sun height above horizon (deg)",
        "description": "Sun elevation angle applied across all four lighting directions.",
        "impact": "30 deg reveals subtle gullies and terraces evenly without deep black shadows.",
        "group": "Terrain",
    },
    **TERRAIN_BASE_SCHEMA,
}

CURVATURE_SCHEMA = {
    "curvature_type": {
        "type": "str",
        "default": "total",
        "label": "Curvature measurement",
        "options": [
            ("Total curvature (overall terrain shape)", "total"),
            ("Profile curvature (along slope)", "profile"),
            ("Plan curvature (across contours)", "plan"),
        ],
        "option_hints": {
            "total": "Summarizes overall bending: positive on convex peaks/ridges, negative in concave valleys/hollows.",
            "profile": "Follows the steepest downhill slope to reveal breaks where water accelerates or pools.",
            "plan": "Measures horizontal curving across contours to separate diverging ridges from converging gullies.",
        },
        "description": "Which component of surface bending to calculate.",
        "impact": "Total shows general relief shape; Profile highlights slope-break runoff; Plan highlights channels vs. spurs.",
        "group": "Terrain",
    },
    **TERRAIN_BASE_SCHEMA,
}


def run_terrain_derivative(
    ctx: dict,
    *,
    session_file: str,
    kind_label: str,
    dem_fn,
) -> dict:
    """Run a Horn-1981 terrain derivative over the wired DTM mosaic."""
    from pathlib import Path

    from lynceus.nodes._paths import scoped_file
    from lynceus.nodes._point_source import clean_crs
    from lynceus.processing import provenance
    from lynceus.processing.raster import dem_mosaic

    prov_doc = provenance.build_provenance(ctx, session_file)
    session = Path(ctx["session_dir"])
    in_path = Path(
        ctx.get("dtm_mosaic_path")
        or ctx.get("in0_path")
        or ctx.get("raster_path")
        or str(session / "dtm_mosaic.tif")
    )
    if not in_path.is_file():
        raise RuntimeError(
            f"Terrain {kind_label} needs a DTM mosaic wired to its input"
        )
    out_path = scoped_file(ctx, session_file)

    # The file's own NODATA tag (plus NaN, always) decides validity —
    # external DTMs tag voids their own way and must not read as ground.
    nodata = float(ctx.get("nodata_value", -9999.0))
    _, empty = dem_mosaic(
        in_path,
        out_path,
        dem_fn=dem_fn,
        halo_cells=1,
        nodata=nodata,
        crs_out=clean_crs(ctx.get("crs")) or None,
        metadata=prov_doc,
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )
    if empty:
        return {
            "file": out_path,
            "kind": kind_label,
            "node": TERRAIN_FAMILY_ID,
            "warnings": [
                f"DTM input has no valid data; {kind_label.lower()} written as all-NODATA"
            ],
        }

    return {"file": out_path, "kind": kind_label, "node": TERRAIN_FAMILY_ID}
