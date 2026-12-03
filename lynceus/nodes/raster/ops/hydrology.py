# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Hydrology & Terrain Wetness (Priority-Flood, D8 Flow Acc, TWI)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.hydrology"
NODE_NAME = "Hydrology & Terrain Wetness"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Hydrology &amp; Terrain Wetness</b> -- Priority-Flood, Flow Accumulation &amp; TWI<br><br>"
    "Computes deterministic hydrological terrain surfaces from a bare-earth DTM: "
    "<b>Topographic Wetness Index (TWI)</b>, <b>D8 Flow Accumulation</b>, "
    "<b>Depression-Filled DTM</b> (Priority-Flood), and <b>Depression Depth</b>.<br><br>"
    "<b>How it works:</b> Resolves closed sinks with Barnes Priority-Flood, routes "
    "steepest-descent D8 flow downslope, integrates upslope contributing area "
    "<code>a</code>, and evaluates <code>TWI = ln(a / tan(beta))</code> with "
    "a ready-to-load QGIS wetness color ramp.<br><br>"
    "<b>Tips:</b> High TWI highlights waterlogged lows, drainage channels, and "
    "moisture-accumulating swales in agronomy and forestry planning."
)

INPUTS = (PortDef(PortType.RASTER, name="DTM"),)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_hydrology",
    "input_ports": ("raster",),
    "output_ports": ("raster",),
    "output_files": {"raster": "hydrology.tif"},
    "output_port": "raster",
    "output_globs": ("hydrology.tif",),
    "qml": {"hydrology.tif": {"self_styled": True}},
    "memory_factor": 12.0,
    "merge_copies": 8.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "output_product": {
            "type": "str",
            "default": "twi",
            "label": "Hydrological product",
            "options": [
                ("Topographic Wetness Index (TWI)", "twi"),
                ("D8 Flow Accumulation", "flow_accumulation"),
                ("Filled DTM (Priority-Flood sinks removed)", "fill_sinks"),
                ("Depression Depth (Filled - Original)", "depressions_depth"),
            ],
            "option_hints": {
                "twi": "ln(a / tan(beta)): highlights wet valleys, swales, and waterlogging risk zones.",
                "flow_accumulation": "Upslope contributing catchment area / cell count routed via steepest-descent D8.",
                "fill_sinks": "Hydrologically conditioned DTM with closed pits raised to their pour-point elevation.",
                "depressions_depth": "Depth of closed topographic sinks and ponds (Filled DTM minus raw DTM, >= 0).",
            },
            "description": "Which hydrological raster derivative to compute and export.",
            "impact": "Automatically applies the matching QGIS color scale (including the RdBu wetness ramp for TWI).",
            "group": "Product",
        },
        "epsilon_slope": {
            "type": "float",
            "default": 0.001,
            "minimum": 1e-6,
            "maximum": 0.5,
            "label": "Minimum tan(slope) floor (TWI)",
            "description": "Lower clamp on tan(beta) preventing division by zero on flat terrain.",
            "impact": "Keep 0.001 (~0.06 deg) for smooth wetness values across flat plains.",
            "group": "TWI",
            "visible_when": {"output_product": "twi"},
        },
        "flow_units": {
            "type": "str",
            "default": "area_m2",
            "label": "Flow accumulation units",
            "options": [
                ("Contributing area (m²)", "area_m2"),
                ("Upslope cell count", "cells"),
                ("Log10(area_m2 + 1)", "log10_area"),
            ],
            "description": "Units written for the D8 Flow Accumulation raster.",
            "impact": "Use area_m2 for physical hydrology or log10_area for clear drainage-network visualization.",
            "group": "Flow",
            "visible_when": {"output_product": "flow_accumulation"},
        },
        "fill_epsilon": {
            "type": "float",
            "default": 1e-5,
            "minimum": 0.0,
            "maximum": 0.1,
            "label": "Flat-routing elevation increment (m)",
            "description": "Tiny strictly positive gradient added across filled flats when routing D8 flow.",
            "impact": "Guarantees continuous drainage across flat depression bottoms without altering physical elevation.",
            "group": "Advanced",
            "advanced": True,
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker written for invalid or empty cells.",
            "impact": "Keep -9999.0 for QGIS and standard GIS software.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}

_OFFSETS_8: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def priority_flood_fill(dtm, valid, *, epsilon: float = 0.0):
    """Vectorized Planchon-Darboux (2001) depression fill (no Python pixel heap).

    Replaces the previous pure-Python ``heapq`` over individual pixels with
    vectorized NumPy directional sweeps seeded from valid perimeter and
    NoData-adjacent cells. Uses ``float32`` in-place on massive float32 DTMs
    (>25M cells) to halve memory footprint while preserving exact float64 on
    smaller grids.
    """
    import numpy as np
    from scipy.ndimage import binary_erosion

    valid_b = np.asarray(valid, dtype=bool)
    h, w = dtm.shape
    work_dtype = np.float32 if (dtm.dtype == np.float32 and dtm.size > 25_000_000) else np.float64
    dtm_w = np.asarray(dtm, dtype=work_dtype)
    if h < 3 or w < 3 or not valid_b.any():
        return dtm_w.copy()

    interior_valid = binary_erosion(
        valid_b,
        structure=np.ones((3, 3), dtype=bool),
        border_value=0,
    )
    interior = valid_b & interior_valid
    if not interior.any():
        return dtm_w.copy()

    is_edge = valid_b & ~interior_valid
    surf = np.full((h, w), np.inf, dtype=work_dtype)
    surf[is_edge] = dtm_w[is_edge]
    del interior_valid, is_edge

    eps = float(epsilon)
    if eps > 0.0 and work_dtype == np.float32 and valid_b.any():
        max_abs = float(np.nanmax(np.abs(dtm_w[valid_b])))
        eps = max(eps, float(np.finfo(np.float32).eps * max(1.0, max_abs) * 4.0))

    max_iters = max(64, (h + w) * 2)
    for _ in range(max_iters):
        changed = False

        # Sweep 1: top -> bottom across rows 1..h-2
        for r in range(1, h - 1):
            mask = interior[r, 1:-1]
            if not mask.any():
                continue
            prev_min = np.minimum(
                surf[r - 1, :-2],
                np.minimum(surf[r - 1, 1:-1], surf[r - 1, 2:]),
            )
            side_min = np.minimum(surf[r, :-2], surf[r, 2:])
            nb_min = np.minimum(prev_min, side_min) + eps
            cand = np.maximum(dtm_w[r, 1:-1], nb_min)
            cur = surf[r, 1:-1]
            upd = mask & (cand < cur)
            if upd.any():
                cur[upd] = cand[upd]
                changed = True

        # Sweep 2: left -> right across cols 1..w-2
        for c in range(1, w - 1):
            mask = interior[1:-1, c]
            if not mask.any():
                continue
            prev_min = np.minimum(
                surf[:-2, c - 1],
                np.minimum(surf[1:-1, c - 1], surf[2:, c - 1]),
            )
            side_min = np.minimum(surf[:-2, c], surf[2:, c])
            nb_min = np.minimum(prev_min, side_min) + eps
            cand = np.maximum(dtm_w[1:-1, c], nb_min)
            cur = surf[1:-1, c]
            upd = mask & (cand < cur)
            if upd.any():
                cur[upd] = cand[upd]
                changed = True

        # Sweep 3: bottom -> top across rows h-2..1
        for r in range(h - 2, 0, -1):
            mask = interior[r, 1:-1]
            if not mask.any():
                continue
            prev_min = np.minimum(
                surf[r + 1, :-2],
                np.minimum(surf[r + 1, 1:-1], surf[r + 1, 2:]),
            )
            side_min = np.minimum(surf[r, :-2], surf[r, 2:])
            nb_min = np.minimum(prev_min, side_min) + eps
            cand = np.maximum(dtm_w[r, 1:-1], nb_min)
            cur = surf[r, 1:-1]
            upd = mask & (cand < cur)
            if upd.any():
                cur[upd] = cand[upd]
                changed = True

        # Sweep 4: right -> left across cols w-2..1
        for c in range(w - 2, 0, -1):
            mask = interior[1:-1, c]
            if not mask.any():
                continue
            prev_min = np.minimum(
                surf[:-2, c + 1],
                np.minimum(surf[1:-1, c + 1], surf[2:, c + 1]),
            )
            side_min = np.minimum(surf[:-2, c], surf[2:, c])
            nb_min = np.minimum(prev_min, side_min) + eps
            cand = np.maximum(dtm_w[1:-1, c], nb_min)
            cur = surf[1:-1, c]
            upd = mask & (cand < cur)
            if upd.any():
                cur[upd] = cand[upd]
                changed = True

        if not changed:
            break

    still_inf = valid_b & ~np.isfinite(surf)
    if still_inf.any():
        surf[still_inf] = dtm_w[still_inf]
    surf[~valid_b] = dtm_w[~valid_b]
    return surf


def d8_flow_accumulation(filled, valid, dx: float, dy: float):
    """Compute D8 steepest-descent receiver indices and upslope cell counts.

    Uses ``int32`` receiver indices, avoids full-grid ``np.indices`` allocations,
    and runs vectorized Kahn topological peeling over receiver degrees.
    """
    import numpy as np

    h, w = filled.shape
    n = h * w
    rec_dtype = np.int32 if n < 2_147_483_647 else np.int64
    val_dtype = filled.dtype if filled.dtype in (np.float32, np.float64) else np.float64
    receiver = np.full((h, w), -1, dtype=rec_dtype)
    best_slope = np.zeros((h, w), dtype=val_dtype)

    # Replace ~valid cells with 0.0 so extreme float32 nodata sentinels
    # (e.g. -3.4e38) never overflow arithmetic before v_pair/v_win masking.
    if not valid.all():
        filled = np.where(valid, filled, np.float32(0.0))

    diag = math.hypot(dx, dy)
    for dr, dc in _OFFSETS_8:
        dist = diag if (dr != 0 and dc != 0) else (dy if dr != 0 else dx)
        r_src0 = max(0, -dr)
        r_src1 = h - max(0, dr)
        c_src0 = max(0, -dc)
        c_src1 = w - max(0, dc)

        r_dst0 = r_src0 + dr
        r_dst1 = r_src1 + dr
        c_dst0 = c_src0 + dc
        c_dst1 = c_src1 + dc

        v_pair = valid[r_src0:r_src1, c_src0:c_src1] & valid[r_dst0:r_dst1, c_dst0:c_dst1]
        diff = filled[r_src0:r_src1, c_src0:c_src1] - filled[r_dst0:r_dst1, c_dst0:c_dst1]
        slope = diff / dist

        cur_best = best_slope[r_src0:r_src1, c_src0:c_src1]
        better = v_pair & (slope > cur_best) & (slope > 0.0)
        if better.any():
            cur_best[better] = slope[better]
            br, bc = np.nonzero(better)
            rec_slice = receiver[r_src0:r_src1, c_src0:c_src1]
            rec_slice[br, bc] = (
                (br.astype(rec_dtype) + rec_dtype(r_dst0)) * rec_dtype(w)
                + (bc.astype(rec_dtype) + rec_dtype(c_dst0))
            )

    flat_valid = valid.ravel()
    valid_indices = np.flatnonzero(flat_valid)
    acc_flat = np.zeros(n, dtype=val_dtype)
    acc_flat[valid_indices] = 1.0
    rec_flat = receiver.ravel()

    has_rcv = rec_flat >= 0
    in_deg = np.bincount(rec_flat[has_rcv], minlength=n).astype(np.int32)
    frontier = valid_indices[in_deg[valid_indices] == 0]
    while frontier.size > 0:
        rcvs = rec_flat[frontier]
        ok = rcvs >= 0
        if not ok.any():
            break
        dst_cells = rcvs[ok]
        np.add.at(acc_flat, dst_cells, acc_flat[frontier[ok]])
        np.add.at(in_deg, dst_cells, -1)
        uniq = np.unique(dst_cells)
        frontier = uniq[in_deg[uniq] == 0]

    return acc_flat.reshape((h, w)), best_slope


def _horn_tan_slope(filled, valid, dx: float, dy: float, fallback_slope):
    """Compute local tan(beta) using Horn (1981) 3x3 gradient with edge fallback."""
    import numpy as np

    h, w = filled.shape
    tan_beta = fallback_slope.copy()
    if h < 3 or w < 3:
        return tan_beta

    if not valid.all():
        filled = np.where(valid, filled, np.float32(0.0))

    z1 = filled[0:-2, 0:-2]
    z2 = filled[0:-2, 1:-1]
    z3 = filled[0:-2, 2:]
    z4 = filled[1:-1, 0:-2]
    z6 = filled[1:-1, 2:]
    z7 = filled[2:, 0:-2]
    z8 = filled[2:, 1:-1]
    z9 = filled[2:, 2:]

    v_win = (
        valid[0:-2, 0:-2]
        & valid[0:-2, 1:-1]
        & valid[0:-2, 2:]
        & valid[1:-1, 0:-2]
        & valid[1:-1, 1:-1]
        & valid[1:-1, 2:]
        & valid[2:, 0:-2]
        & valid[2:, 1:-1]
        & valid[2:, 2:]
    )
    dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / (8.0 * dx)
    dz_dy = ((z7 + 2.0 * z8 + z9) - (z1 + 2.0 * z2 + z3)) / (8.0 * dy)
    horn = np.hypot(dz_dx, dz_dy).astype(tan_beta.dtype, copy=False)
    inner = tan_beta[1:-1, 1:-1]
    inner[v_win] = horn[v_win]
    return tan_beta


def barrier_hydrology(ctx: dict) -> dict:
    """Compute Priority-Flood filled DTM, depressions, D8 flow accumulation, or TWI."""
    import numpy as np
    import rasterio

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_qml
    from lynceus.processing.raster_io import write_geotiff

    in_raw = str(ctx.get("raster_path") or ctx.get("in0_path") or "").strip()
    in_path = Path(in_raw) if in_raw else Path(ctx["session_dir"]) / "dtm.tif"
    if not in_path.is_file():
        raise RuntimeError("Hydrology & Terrain Wetness requires an input DTM raster")

    product = str(ctx.get("output_product", "twi") or "twi").strip().lower()
    if product not in {"twi", "flow_accumulation", "fill_sinks", "depressions_depth"}:
        raise RuntimeError(
            f"Hydrology & Terrain Wetness: unsupported output_product {product!r}"
        )
    eps_slope = float(ctx.get("epsilon_slope", 0.001) or 0.001)
    if eps_slope <= 0.0 or not math.isfinite(eps_slope):
        raise RuntimeError("Hydrology & Terrain Wetness: epsilon_slope must be > 0")
    flow_units = str(ctx.get("flow_units", "area_m2") or "area_m2").strip().lower()
    if flow_units not in {"area_m2", "cells", "log10_area"}:
        raise RuntimeError(
            f"Hydrology & Terrain Wetness: unsupported flow_units {flow_units!r}"
        )
    fill_eps = float(ctx.get("fill_epsilon", 1e-5) if ctx.get("fill_epsilon") is not None else 1e-5)
    if fill_eps < 0.0 or not math.isfinite(fill_eps):
        raise RuntimeError("Hydrology & Terrain Wetness: fill_epsilon must be >= 0")
    nodata = float(ctx.get("nodata_value", -9999.0))

    warnings: list[str] = []
    with rasterio.open(str(in_path)) as src:
        raw = src.read(1).astype(np.float32, copy=False)
        transform = src.transform
        crs_str = str(src.crs) if src.crs else None
        src_nd = src.nodata
        if src.crs is not None and src.crs.is_geographic:
            warnings.append(
                "Hydrology & Terrain Wetness: DTM uses a geographic CRS (degrees); slope and catchment area assume metric cell sizes."
            )

    valid = np.isfinite(raw)
    if src_nd is not None and not (isinstance(src_nd, float) and math.isnan(src_nd)):
        valid &= raw != np.float32(src_nd)
    valid &= raw != np.float32(nodata)
    shape = raw.shape

    dx = abs(float(transform.a)) or 1.0
    dy = abs(float(transform.e)) or 1.0
    cell_area = dx * dy

    if not valid.any():
        warnings.append("Hydrology & Terrain Wetness: input DTM has no valid pixels (all NODATA)")
        out_arr = np.full(shape, nodata, dtype=np.float32)
    else:
        if product in {"fill_sinks", "depressions_depth"}:
            filled = priority_flood_fill(raw, valid, epsilon=0.0)
            if product == "fill_sinks":
                del raw
                res = filled
            else:
                res = np.maximum(0.0, filled - raw)
                del raw, filled
        else:
            routing_eps = fill_eps if fill_eps > 0.0 else 1e-5
            filled = priority_flood_fill(raw, valid, epsilon=routing_eps)
            del raw
            acc_cells, d8_slope = d8_flow_accumulation(filled, valid, dx, dy)
            if product == "flow_accumulation":
                del filled, d8_slope
                if flow_units == "cells":
                    res = acc_cells
                elif flow_units == "log10_area":
                    res = np.log10(acc_cells * cell_area + 1.0)
                else:
                    res = acc_cells * cell_area
            else:
                # TWI = ln(a / tan(beta)), with specific catchment area a = (acc * cell_area) / contour_width
                contour_w = 0.5 * (dx + dy)
                spec_area = (acc_cells * cell_area) / max(contour_w, 1e-12)
                del acc_cells
                tan_beta = _horn_tan_slope(filled, valid, dx, dy, d8_slope)
                del filled, d8_slope
                res = np.full(shape, np.nan, dtype=np.float32)
                pos = valid & (spec_area > 0.0)
                res[pos] = np.log(
                    spec_area[pos] / np.maximum(tan_beta[pos], eps_slope)
                ).astype(np.float32, copy=False)

        out_arr = np.full(shape, nodata, dtype=np.float32)
        fin = valid & np.isfinite(res)
        out_arr[fin] = res[fin].astype(np.float32, copy=False)

    out_tif = Path(scoped_file(ctx, "hydrology.tif"))
    prov_doc = provenance.build_provenance(ctx, "hydrology.tif")
    write_geotiff(
        out_tif,
        out_arr,
        transform,
        crs=crs_str,
        nodata=nodata,
        metadata=prov_doc,
    )

    ramp_map = {
        "twi": "twi",
        "flow_accumulation": "density",
        "fill_sinks": "dtm",
        "depressions_depth": "coverage",
    }
    if valid.any():
        generate_qml(str(out_tif), ramp_key=ramp_map[product])

    provenance.write_sidecar(
        out_tif,
        prov_doc,
        {
            "source_dtm": str(in_path),
            "output_product": product,
            "epsilon_slope": eps_slope,
            "flow_units": flow_units,
            "fill_epsilon": fill_eps,
        },
    )

    label_map = {
        "twi": "TWI",
        "flow_accumulation": "Flow Accumulation",
        "fill_sinks": "Filled DTM",
        "depressions_depth": "Depression Depth",
    }
    payload: dict = {
        "file": str(out_tif),
        "kind": f"Hydrology ({label_map[product]})",
        "node": NODE_ID,
        "product": product,
        "display_name": label_map[product],
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
