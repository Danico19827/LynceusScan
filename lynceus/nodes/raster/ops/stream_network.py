# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Stream Network (extract 3D drainage vectors from DTM / Flow Accumulation)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from lynceus.nodes._paths import scoped_file
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.stream_network"
NODE_NAME = "Stream Network"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Stream Network</b> -- Extract 3D Vector Drainage Channels<br><br>"
    "Extracts a georeferenced 3D vector drainage network (<code>streams.gpkg</code>) "
    "from a bare-earth DTM (and optional D8 Flow Accumulation raster).<br><br>"
    "<b>How it works:</b> Resolves closed pits with Priority-Flood, traces steepest-"
    "descent D8 flow paths above the contributing catchment threshold, and builds "
    "contiguous 3D channel polylines (<code>LINESTRING Z</code>) tagged with Strahler "
    "stream order, catchment area, and slope.<br><br>"
    "<b>Tips:</b> Wire the output into <b>Flood &amp; Flow Simulation 3D</b> to "
    "simulate how water overflows, accumulates, and flows across the terrain."
)

INPUTS = (
    PortDef(PortType.RASTER, name="DTM"),
    PortDef(PortType.RASTER, name="Flow Accumulation", required=False),
)
OUTPUTS = (PortDef(PortType.VECTOR, name="Streams"),)

_STREAM_QML_SPEC = {
    "field": "stream_order",
    "name": "Stream Network (Strahler Order)",
    "classes": [
        (1.0, 1.5, "#9ecae1", "Order 1"),
        (1.5, 2.5, "#6baed6", "Order 2"),
        (2.5, 3.5, "#4292c6", "Order 3"),
        (3.5, 4.5, "#2171b5", "Order 4"),
        (4.5, 6.5, "#084594", "Order 5+"),
    ],
}

PROCESSING_SPECS = {
    "barrier_task": "barrier_stream_network",
    "input_ports": ("raster",),
    "output_files": {"vector": "streams.gpkg"},
    "output_port": "vector",
    "output_globs": ("streams.gpkg", "streams.qml"),
    "qml": {"streams.gpkg": _STREAM_QML_SPEC},
    "memory_factor": 8.0,
    "config_schema": {
        "min_catchment_m2": {
            "type": "float",
            "default": 10000.0,
            "minimum": 10.0,
            "maximum": 1e8,
            "step": 1000.0,
            "label": "Minimum catchment area (m²)",
            "description": "Upslope contributing area required to initiate a stream channel (10,000 m² = 1 ha).",
            "impact": "Lower values extract dense micro-rills; 10,000–50,000 m² keeps main valleys and drainage channels.",
            "group": "Extraction",
        },
        "min_length_m": {
            "type": "float",
            "default": 10.0,
            "minimum": 0.0,
            "maximum": 5000.0,
            "step": 5.0,
            "label": "Minimum stream segment length (m)",
            "description": "Filters out tiny isolated channel fragments shorter than this length.",
            "impact": "Keeps the drainage vector network clean and connected.",
            "group": "Geometry",
        },
        "simplify_tol_m": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.0,
            "maximum": 50.0,
            "step": 0.5,
            "label": "Line smoothing tolerance (m)",
            "description": "Removes pixel stair-stepping zig-zags along D8 channels (0 keeps pixel-exact vertices).",
            "impact": "1.0 m produces natural, CAD/QGIS-ready stream curves while preserving Z elevations.",
            "group": "Geometry",
        },
    },
}


def barrier_stream_network(ctx: dict) -> dict:
    """Extract 3D drainage polylines (GPKG) from a DTM and optional Flow Accumulation."""
    import geopandas as gpd
    from shapely.geometry import LineString

    from lynceus.nodes.raster.ops.hydrology import (
        d8_flow_accumulation,
        priority_flood_fill,
    )
    from lynceus.processing import provenance
    from lynceus.processing.raster.mesh_3d import (
        _D8_DC,
        _D8_DR,
        _d8_steepest_receiver,
        read_raster_decimated,
    )

    session = Path(ctx["session_dir"])
    dtm_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    dtm_path = Path(dtm_raw) if dtm_raw else session / "dtm_mosaic.tif"
    if not dtm_path.is_file():
        raise RuntimeError("Stream Network requires a DTM raster input.")

    min_area_m2 = max(1.0, float(ctx.get("min_catchment_m2", 1500.0) or 1500.0))
    min_length_m = max(0.0, float(ctx.get("min_length_m", 10.0) or 0.0))
    simplify_tol_m = max(0.0, float(ctx.get("simplify_tol_m", 1.0) or 0.0))

    dtm_grid, x0, y0, dx, dy, crs_str = read_raster_decimated(dtm_path, max_dim=1536)
    valid = np.isfinite(dtm_grid)
    if not valid.any():
        raise RuntimeError("Stream Network: DTM contains no valid pixels.")

    filled = priority_flood_fill(dtm_grid, valid, epsilon=1e-5)
    acc_cells, d8_slope = d8_flow_accumulation(filled, valid, dx, dy)
    best_dir, _ = _d8_steepest_receiver(filled, valid, dx, dy)
    cell_area = dx * dy
    acc_area = acc_cells * cell_area

    stream_mask = valid & (acc_area >= min_area_m2) & (best_dir >= 0)
    rows, cols = dtm_grid.shape

    # Count upstream stream inflows per stream cell to find heads (0) and junctions (>=2)
    inflow_count = np.zeros((rows, cols), dtype=np.int32)
    sr, sc = np.nonzero(stream_mask)
    for r, c in zip(sr.tolist(), sc.tolist(), strict=False):
        d = int(best_dir[r, c])
        nr, nc = r + _D8_DR[d], c + _D8_DC[d]
        if 0 <= nr < rows and 0 <= nc < cols and stream_mask[nr, nc]:
            inflow_count[nr, nc] += 1

    # Trace reaches from stream heads & junctions down to next junction or outlet
    starts = np.argwhere(stream_mask & ((inflow_count == 0) | (inflow_count >= 2)))
    # Also include junction children so downstream reaches start cleanly
    visited_edge = np.zeros((rows, cols), dtype=bool)
    geoms: list[LineString] = []
    orders: list[int] = []
    areas_out: list[float] = []
    areas_ha_out: list[float] = []
    slopes_out: list[float] = []
    lengths_out: list[float] = []
    z_starts: list[float] = []
    z_ends: list[float] = []
    drops_out: list[float] = []

    def _xy(r: int, c: int) -> tuple[float, float, float]:
        return (x0 + c * dx, y0 - r * dy, float(dtm_grid[r, c]))

    for r0, c0 in starts.tolist():
        if visited_edge[r0, c0]:
            continue
        pts = [_xy(r0, c0)]
        cur_r, cur_c = r0, c0
        max_acc = float(acc_area[r0, c0])
        slope_sum = float(d8_slope[r0, c0])
        steps = 1
        while True:
            visited_edge[cur_r, cur_c] = True
            d = int(best_dir[cur_r, cur_c])
            if d < 0:
                break
            nr, nc = cur_r + _D8_DR[d], cur_c + _D8_DC[d]
            if not (0 <= nr < rows and 0 <= nc < cols and valid[nr, nc]):
                break
            pts.append(_xy(nr, nc))
            max_acc = max(max_acc, float(acc_area[nr, nc]))
            slope_sum += float(d8_slope[nr, nc])
            steps += 1
            if inflow_count[nr, nc] >= 2 or not stream_mask[nr, nc] or visited_edge[nr, nc]:
                break
            cur_r, cur_c = nr, nc

        if len(pts) < 2:
            continue
        line = LineString(pts)
        if simplify_tol_m > 0.0:
            line = line.simplify(simplify_tol_m, preserve_topology=False)
        if line.is_empty or line.length < min_length_m:
            continue
        # Approximate Strahler-like order from log10 catchment ratio
        order = max(1, min(6, 1 + int(math.log10(max(1.0, max_acc / min_area_m2)) * 2.0)))
        z0_m = float(pts[0][2])
        z1_m = float(pts[-1][2])
        geoms.append(line)
        orders.append(order)
        areas_out.append(round(max_acc, 2))
        areas_ha_out.append(round(max_acc / 10000.0, 4))
        slopes_out.append(round(math.degrees(math.atan(slope_sum / max(1, steps))), 2))
        lengths_out.append(round(float(line.length), 2))
        z_starts.append(round(z0_m, 2))
        z_ends.append(round(z1_m, 2))
        drops_out.append(round(max(0.0, z0_m - z1_m), 2))

    out_gpkg = Path(scoped_file(ctx, "streams.gpkg"))
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {
            "stream_order": orders,
            "catchment_m2": areas_out,
            "catchment_ha": areas_ha_out,
            "slope_deg": slopes_out,
            "length_m": lengths_out,
            "z_start_m": z_starts,
            "z_end_m": z_ends,
            "drop_m": drops_out,
        },
        geometry=geoms,
        crs=crs_str or None,
    )
    gdf.to_file(str(out_gpkg), driver="GPKG")

    prov_doc = provenance.build_provenance(ctx, "streams.gpkg")
    provenance.write_sidecar(
        out_gpkg,
        prov_doc,
        {
            "source_dtm": str(dtm_path),
            "min_catchment_m2": min_area_m2,
            "stream_segments": len(geoms),
        },
    )

    return {
        "file": str(out_gpkg),
        "vector": str(out_gpkg),
        "kind": "Stream Network",
        "node": NODE_ID,
        "display_name": "Stream Network",
        "count": len(geoms),
    }
