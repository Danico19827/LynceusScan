# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Topology Checker (detect polygon overlaps and internal coverage gaps)."""

from __future__ import annotations

import csv
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.topology_checker"
NODE_NAME = "Topology Checker (Overlaps & Gaps)"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "QA & Topology"

NODE_DESCRIPTION = (
    "<b>Topology Checker</b> -- Detect Polygon Overlaps &amp; Gaps<br><br>"
    "Audits polygon layers for self-overlaps (duplicate surface area) and "
    "internal gaps (sliver holes enclosed between adjacent parcels or stands).<br><br>"
    "<b>How it works:</b> Uses a spatial index (<code>STRtree</code>) to find "
    "pairwise polygon intersections above <b>Min issue area</b> and extracts "
    "interior rings of the layer union as gaps. Writes both a flagged GeoPackage "
    "(<code>issue_type</code>, <code>area_m2</code>, <code>feature_ids</code>) "
    "and a summary CSV table.<br><br>"
    "<b>Tips:</b> Essential before submitting cadastral parcels, land-use "
    "classifications, or forestry stand maps."
)

INPUTS = (PortDef(PortType.VECTOR, name="Polygons"),)
OUTPUTS = (
    PortDef(PortType.VECTOR, name="Topology Issues"),
    PortDef(PortType.TABLE, name="Topology Report"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_topology_checker",
    "input_ports": ("vector",),
    "output_ports": ("vector", "table"),
    "output_files": {
        "vector": "topology_issues.gpkg",
        "table": "topology_report.csv",
    },
    "output_port": "vector",
    "output_globs": ("topology_issues.gpkg", "topology_report.csv"),
    "memory_factor": 2.5,
    "config_schema": {
        "check_mode": {
            "type": "str",
            "default": "both",
            "label": "Checks to run",
            "options": [
                ("Overlaps and Gaps", "both"),
                ("Overlaps only", "overlaps"),
                ("Internal Gaps only", "gaps"),
            ],
            "description": "Which topological defects to check across the polygon layer.",
            "impact": "Overlaps detect duplicate area; Gaps detect empty holes inside contiguous coverages.",
            "group": "Topology",
        },
        "min_area_m2": {
            "type": "float",
            "default": 0.01,
            "minimum": 0.0,
            "maximum": 1000000.0,
            "label": "Minimum issue area (CRS area units)",
            "description": "Ignore microscopic floating-point intersections or gaps smaller than this area.",
            "impact": "Prevents sub-millimeter rounding noise from flooding the QA report.",
            "group": "Topology",
        },
    },
}


def barrier_topology_checker(ctx: dict) -> dict:
    """Detect polygon self-overlaps and interior coverage gaps."""
    import geopandas as gpd
    import pyogrio
    import shapely
    from shapely.strtree import STRtree

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    in_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    if not in_raw:
        raise RuntimeError(f"{NODE_NAME} requires a polygon layer wired to Polygons")
    src_path = Path(in_raw)
    if not src_path.is_file():
        raise RuntimeError(f"{NODE_NAME}: input file not found: {src_path}")

    check_mode = str(ctx.get("check_mode", "both") or "both").strip().lower()
    min_area = float(ctx.get("min_area_m2", 0.01) or 0.0)

    gdf = pyogrio.read_dataframe(str(src_path))
    geoms = [
        (g if (g is not None and g.is_valid) else shapely.make_valid(g))
        for g in gdf.geometry.tolist()
        if g is not None and not g.is_empty
    ]
    poly_geoms = [
        g for g in geoms if g is not None and not g.is_empty and "Polygon" in g.geom_type
    ]

    issue_rows: list[dict] = []
    if check_mode in {"both", "overlaps"} and len(poly_geoms) >= 2:
        tree = STRtree(poly_geoms)
        pairs = tree.query(poly_geoms, predicate="intersects")
        for i, j in zip(pairs[0], pairs[1], strict=True):
            if int(i) >= int(j):
                continue
            inter = poly_geoms[int(i)].intersection(poly_geoms[int(j)])
            if inter.is_empty:
                continue
            area = float(inter.area)
            if area > min_area:
                issue_rows.append(
                    {
                        "issue_type": "overlap",
                        "area_m2": round(area, 6),
                        "feature_ids": f"{int(i)},{int(j)}",
                        "geometry": inter,
                    }
                )

    if check_mode in {"both", "gaps"} and poly_geoms:
        merged = shapely.unary_union(poly_geoms)
        parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        for idx, part in enumerate(parts):
            if getattr(part, "geom_type", "") != "Polygon":
                continue
            for hole in part.interiors:
                gap_poly = shapely.Polygon(hole)
                area = float(gap_poly.area)
                if area > min_area:
                    issue_rows.append(
                        {
                            "issue_type": "gap",
                            "area_m2": round(area, 6),
                            "feature_ids": f"ring:{idx}",
                            "geometry": gap_poly,
                        }
                    )

    if issue_rows:
        out_gdf = gpd.GeoDataFrame(issue_rows, geometry="geometry", crs=gdf.crs)
    else:
        out_gdf = gpd.GeoDataFrame(
            {"issue_type": [], "area_m2": [], "feature_ids": []},
            geometry=[],
            crs=gdf.crs,
        )

    out_vec = Path(scoped_file(ctx, "topology_issues.gpkg"))
    out_csv = Path(scoped_file(ctx, "topology_report.csv"))
    out_vec.parent.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(out_gdf, str(out_vec), driver="GPKG", layer="topology_issues")

    overlap_n = sum(1 for r in issue_rows if r["issue_type"] == "overlap")
    gap_n = sum(1 for r in issue_rows if r["issue_type"] == "gap")
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["issue_type", "area_m2", "feature_ids"])
        writer.writeheader()
        for row in issue_rows:
            writer.writerow(
                {
                    "issue_type": row["issue_type"],
                    "area_m2": row["area_m2"],
                    "feature_ids": row["feature_ids"],
                }
            )

    prov_doc = provenance.build_provenance(ctx, "topology_issues.gpkg")
    provenance.embed_gpkg_metadata(out_vec, prov_doc)
    provenance.write_sidecar(
        out_vec,
        prov_doc,
        {"overlaps": overlap_n, "gaps": gap_n, "min_area": min_area},
    )
    payload: dict = {
        "file": str(out_vec),
        "kind": "Topology Issues",
        "node": NODE_ID,
        "count": len(issue_rows),
    }
    if issue_rows:
        payload["warnings"] = [f"{NODE_NAME}: found {overlap_n} overlap(s) and {gap_n} gap(s)."]
    return payload
