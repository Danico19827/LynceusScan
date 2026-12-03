# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Buffer Vector (positive/negative buffers with optional dissolve)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.transform.buffer_vector"
NODE_NAME = "Buffer Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Buffer Vector</b> -- Expand or Shrink Vector Geometries<br><br>"
    "Creates buffer zones around points, lines, or polygons by a positive "
    "distance (expansion, setback, corridor) or negative distance (inward "
    "erosion of polygons such as headlands or core zones).<br><br>"
    "<b>How it works:</b> Buffers every geometry in the input layer's coordinate "
    "units using your chosen cap and corner styles, drops polygons that collapse "
    "to empty under negative buffers, and optionally dissolves overlapping "
    "buffers into a single unified polygon.<br><br>"
    "<b>Tips:</b> Make sure your layer uses a projected CRS (meters) before "
    "buffering by meter distances — use <i>Reproject Vector</i> first if your "
    "layer is in WGS84 degrees."
)

INPUTS = (PortType.VECTOR,)
OUTPUTS = (PortType.VECTOR,)

_CAP_STYLES = ("round", "flat", "square")
_JOIN_STYLES = ("round", "mitre", "bevel")

PROCESSING_SPECS = {
    "barrier_task": "barrier_buffer_vector",
    "input_ports": ("vector",),
    "output_files": {"vector": "buffered_vector.gpkg"},
    "output_port": "vector",
    "output_globs": ("buffered_vector.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "distance": {
            "type": "float",
            "default": 10.0,
            "minimum": -1_000_000.0,
            "maximum": 1_000_000.0,
            "label": "Buffer distance (CRS units)",
            "description": "Offset distance applied to each feature (positive expands outward; negative shrinks polygons inward).",
            "impact": "Measured in the layer's CRS units (typically meters for projected CRS or degrees for geographic CRS).",
            "group": "Buffer",
        },
        "dissolve": {
            "type": "bool",
            "default": False,
            "label": "Dissolve overlapping buffers",
            "description": "Merge all resulting buffer geometries into a single unified multi-part feature.",
            "impact": "Removes internal overlaps between neighboring buffers; individual feature attributes are collapsed.",
            "group": "Buffer",
        },
        "quad_segs": {
            "type": "int",
            "default": 16,
            "minimum": 1,
            "maximum": 64,
            "label": "Curve segments per quarter-circle",
            "description": "Number of straight segments used to approximate each 90-degree arc.",
            "impact": "Higher values produce smoother circles and rounded corners at the cost of more vertices.",
            "group": "Geometry",
        },
        "cap_style": {
            "type": "str",
            "default": "round",
            "label": "Line end cap style",
            "options": [
                ("Round", "round"),
                ("Flat (butt)", "flat"),
                ("Square", "square"),
            ],
            "option_hints": {
                "round": "Semicircular caps extending past line endpoints (standard GIS default).",
                "flat": "Cuts off cleanly right at line endpoints without extending past them.",
                "square": "Rectangular caps extending by the buffer distance past line endpoints.",
            },
            "description": "Shape of buffer ends around open linestrings.",
            "impact": "Controls whether road or stream corridors end in rounded, flat, or squared caps.",
            "group": "Geometry",
        },
        "join_style": {
            "type": "str",
            "default": "round",
            "label": "Corner join style",
            "options": [
                ("Round", "round"),
                ("Mitre (sharp)", "mitre"),
                ("Bevel (chamfered)", "bevel"),
            ],
            "option_hints": {
                "round": "Smooth rounded exterior corners.",
                "mitre": "Sharp extended corners clipped by the mitre limit.",
                "bevel": "Flat chamfered corners cutting across sharp bends.",
            },
            "description": "How outer corners are shaped where two segments meet.",
            "impact": "Affects corner geometry on polygons and polylines.",
            "group": "Geometry",
            "advanced": True,
        },
        "mitre_limit": {
            "type": "float",
            "default": 5.0,
            "minimum": 0.1,
            "maximum": 100.0,
            "label": "Mitre limit ratio",
            "description": "Maximum allowed ratio of mitre corner extension to buffer distance.",
            "impact": "Prevents extremely long spikes on acute angles when using Mitre joins.",
            "group": "Geometry",
            "advanced": True,
            "visible_when": {"join_style": "mitre"},
        },
    },
}


def barrier_buffer_vector(ctx: dict) -> dict:
    """Buffer vector geometries with optional dissolve and write GeoPackage."""
    import geopandas as gpd
    import pyogrio
    import pyproj
    import shapely

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    src_raw = str(ctx.get("vector_path") or ctx.get("in0_path") or "").strip()
    if not src_raw:
        raise RuntimeError("Buffer Vector requires a vector layer wired to Vector")
    src_path = Path(src_raw)
    if not src_path.is_file():
        raise RuntimeError(f"Buffer Vector: input vector file not found: {src_path}")

    distance = float(ctx.get("distance", 10.0))
    if not math.isfinite(distance):
        raise RuntimeError(f"Buffer Vector: distance must be finite (got {distance!r})")
    dissolve = bool(ctx.get("dissolve", False))
    quad_segs = max(1, int(ctx.get("quad_segs", 16) or 16))
    cap_style = str(ctx.get("cap_style", "round") or "round").strip().lower()
    if cap_style not in _CAP_STYLES:
        raise RuntimeError(f"Buffer Vector: unsupported cap_style {cap_style!r}")
    join_style = str(ctx.get("join_style", "round") or "round").strip().lower()
    if join_style not in _JOIN_STYLES:
        raise RuntimeError(f"Buffer Vector: unsupported join_style {join_style!r}")
    mitre_limit = float(ctx.get("mitre_limit", 5.0))
    if not math.isfinite(mitre_limit) or mitre_limit <= 0.0:
        raise RuntimeError(
            f"Buffer Vector: mitre_limit must be positive (got {mitre_limit!r})"
        )

    gdf = pyogrio.read_dataframe(str(src_path))
    if gdf.empty:
        raise RuntimeError("Buffer Vector: input vector layer contains 0 features")

    warnings: list[str] = []
    if gdf.crs is not None:
        try:
            crs_obj = pyproj.CRS.from_user_input(gdf.crs)
            if crs_obj.is_geographic and abs(distance) > 1.0:
                warnings.append(
                    "Buffer Vector: input CRS is geographic (degrees) while buffer "
                    f"distance is {distance:g}; reproject to a projected CRS for meter units."
                )
        except Exception:
            pass

    buffered = gdf.geometry.buffer(
        distance,
        resolution=quad_segs,
        cap_style=cap_style,
        join_style=join_style,
        mitre_limit=mitre_limit,
    )
    valid_mask = (~buffered.isna()) & (~buffered.is_empty)
    dropped = int((~valid_mask).sum())
    if dropped:
        warnings.append(
            f"Buffer Vector: {dropped} feature(s) collapsed to empty geometry and were dropped."
        )

    out_gdf = gdf.loc[valid_mask].copy()
    out_gdf = out_gdf.set_geometry(buffered.loc[valid_mask]).reset_index(drop=True)

    if dissolve and not out_gdf.empty:
        merged_geom = shapely.union_all(out_gdf.geometry.to_numpy())
        out_gdf = gpd.GeoDataFrame(
            {"source_features": [len(out_gdf)], "buffer_distance": [distance]},
            geometry=[merged_geom],
            crs=gdf.crs,
        )
    elif out_gdf.empty:
        warnings.append("Buffer Vector: output layer contains 0 non-empty features.")

    out_path = Path(scoped_file(ctx, "buffered_vector.gpkg"))
    tmp_path = out_path.with_name("buffered_vector.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            out_gdf, str(tmp_path), driver="GPKG", layer="buffered_vector"
        )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "buffered_vector.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_vector": str(src_path),
            "distance": distance,
            "dissolve": dissolve,
            "quad_segs": quad_segs,
            "cap_style": cap_style,
            "join_style": join_style,
            "feature_count": len(out_gdf),
            "crs": str(out_gdf.crs) if out_gdf.crs else None,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Buffered Vector",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
