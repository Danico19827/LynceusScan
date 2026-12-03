# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Simplify / Smooth / Densify (topology-safe vector generalization)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.simplify_smooth"
NODE_NAME = "Simplify / Smooth / Densify"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Geometry"

NODE_DESCRIPTION = (
    "<b>Simplify / Smooth / Densify</b> -- Refine Vector Vertex Density<br><br>"
    "Simplifies dense GPS/vectorized outlines (preserving shared borders across "
    "adjacent polygons when using <i>Coverage Simplify</i>), smooths staircase "
    "edges produced by raster polygonization (<i>Chaikin</i> corner-cutting), or "
    "inserts intermediate vertices before reprojection (<i>Densify</i>).<br><br>"
    "<b>How it works:</b> Rewrites vertex spacing while preserving attributes "
    "and CRS in GeoPackage output.<br><br>"
    "<b>Tips:</b> Choose <b>Coverage Simplify</b> on parcel or land-cover mosaics "
    "so shared borders remain gap-free."
)

INPUTS = (PortDef(PortType.VECTOR, name="Vector"),)
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_simplify_smooth",
    "input_ports": ("vector",),
    "output_files": {"vector": "refined_geometry.gpkg"},
    "output_port": "vector",
    "output_globs": ("refined_geometry.gpkg",),
    "memory_factor": 2.0,
    "config_schema": {
        "operation": {
            "type": "str",
            "default": "simplify",
            "label": "Operation",
            "options": [
                ("Simplify (Douglas-Peucker, preserve topology)", "simplify"),
                ("Coverage Simplify (preserve shared polygon borders)", "simplify_coverage"),
                ("Smooth (Chaikin corner-cutting)", "smooth_chaikin"),
                ("Densify (insert vertices at max spacing)", "densify"),
            ],
            "description": "Vertex refinement method applied across all geometries.",
            "impact": "Simplify drops vertices within Tolerance; Smooth rounds corners; Densify adds vertices.",
            "group": "Geometry",
        },
        "tolerance": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.0001,
            "maximum": 100000.0,
            "label": "Distance / tolerance (CRS units)",
            "description": "Simplification tolerance or maximum segment length for Densify (in CRS units).",
            "impact": "Higher tolerance simplifies more aggressively or spaces densified vertices farther apart.",
            "group": "Parameters",
            "visible_when": {"operation": ["simplify", "simplify_coverage", "densify"]},
        },
        "smooth_iterations": {
            "type": "int",
            "default": 2,
            "minimum": 1,
            "maximum": 6,
            "label": "Chaikin smoothing iterations",
            "description": "Number of recursive Chaikin smoothing passes.",
            "impact": "1–2 passes remove raster staircase artifacts cleanly without excessive vertex bloat.",
            "group": "Parameters",
            "visible_when": {"operation": "smooth_chaikin"},
        },
    },
}


def _chaikin_coords(coords: list[tuple[float, ...]], closed: bool, iterations: int) -> list[tuple[float, ...]]:
    pts = list(coords)
    if len(pts) < (3 if closed else 2):
        return pts
    for _ in range(iterations):
        if closed:
            ring = pts[:-1] if pts[0] == pts[-1] else pts
            if len(ring) < 3:
                break
            nxt: list[tuple[float, ...]] = []
            for idx in range(len(ring)):
                p0 = ring[idx]
                p1 = ring[(idx + 1) % len(ring)]
                q = tuple(0.75 * a + 0.25 * b for a, b in zip(p0, p1, strict=True))
                r = tuple(0.25 * a + 0.75 * b for a, b in zip(p0, p1, strict=True))
                nxt.extend((q, r))
            nxt.append(nxt[0])
            pts = nxt
        else:
            nxt = [pts[0]]
            for idx in range(len(pts) - 1):
                p0, p1 = pts[idx], pts[idx + 1]
                q = tuple(0.75 * a + 0.25 * b for a, b in zip(p0, p1, strict=True))
                r = tuple(0.25 * a + 0.75 * b for a, b in zip(p0, p1, strict=True))
                nxt.extend((q, r))
            nxt.append(pts[-1])
            pts = nxt
    return pts


def _chaikin_geom(geom, iterations: int, shapely_mod):
    if geom is None or geom.is_empty:
        return geom
    gt = geom.geom_type
    if gt == "LineString":
        return shapely_mod.LineString(_chaikin_coords(list(geom.coords), False, iterations))
    if gt == "MultiLineString":
        return shapely_mod.MultiLineString([_chaikin_geom(g, iterations, shapely_mod) for g in geom.geoms])
    if gt == "Polygon":
        ext = _chaikin_coords(list(geom.exterior.coords), True, iterations)
        holes = [_chaikin_coords(list(ring.coords), True, iterations) for ring in geom.interiors]
        return shapely_mod.Polygon(ext, holes)
    if gt == "MultiPolygon":
        return shapely_mod.MultiPolygon([_chaikin_geom(g, iterations, shapely_mod) for g in geom.geoms])
    return geom


def barrier_simplify_smooth(ctx: dict) -> dict:
    """Simplify, Chaikin-smooth, or densify vector geometries."""
    import pyogrio
    import shapely

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    in_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a vector layer wired to Vector")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input file not found: {src_path}")

    op = str(ctx.get("operation", "simplify") or "simplify").strip().lower()
    tol = float(ctx.get("tolerance", 1.0) or 1.0)
    iters = max(1, min(6, int(ctx.get("smooth_iterations", 2) or 2)))

    gdf = pyogrio.read_dataframe(str(src_path))
    geom_col = gdf.geometry.name
    out_gdf = gdf.copy()

    if op == "simplify":
        out_gdf[geom_col] = out_gdf[geom_col].simplify(tol, preserve_topology=True)
    elif op == "simplify_coverage":
        arr = out_gdf[geom_col].to_numpy()
        out_gdf[geom_col] = shapely.coverage_simplify(arr, tolerance=tol)
    elif op == "densify":
        out_gdf[geom_col] = shapely.segmentize(out_gdf[geom_col].to_numpy(), max_segment_length=tol)
    elif op == "smooth_chaikin":
        out_gdf[geom_col] = [_chaikin_geom(g, iters, shapely) for g in out_gdf[geom_col].tolist()]
    else:
        raise RuntimeError(f"{NODE_NAME}: unsupported operation {op!r}")

    out_path = Path(scoped_file(ctx, "refined_geometry.gpkg"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(out_gdf, str(out_path), driver="GPKG", layer="refined_geometry")

    prov_doc = provenance.build_provenance(ctx, "refined_geometry.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(out_path, prov_doc, {"operation": op, "features": len(out_gdf)})
    return {
        "file": str(out_path),
        "kind": f"Refined Geometry ({op})",
        "node": NODE_ID,
        "count": len(out_gdf),
    }
