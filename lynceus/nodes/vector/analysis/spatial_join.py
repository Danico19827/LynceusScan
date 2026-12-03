# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Spatial Join (intersects, within, contains, nearest with max_distance)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.analysis.spatial_join"
NODE_NAME = "Spatial Join"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Spatial Join</b> -- Transfer Attributes by Spatial Relationship<br><br>"
    "Enriches features in <b>Target Vector</b> with attributes from matching "
    "features in <b>Join Vector</b> using topological predicates "
    "(<code>intersects</code>, <code>within</code>, <code>contains</code>) "
    "or <code>nearest</code> neighbor proximity with an optional maximum search "
    "distance.<br><br>"
    "<b>How it works:</b> Reprojects <b>Join Vector</b> to match "
    "<b>Target Vector</b> automatically, evaluates the spatial index match, "
    "resolves duplicate column names with a clean suffix, and writes an enriched "
    "GeoPackage.<br><br>"
    "<b>Tips:</b> Use <b>Left</b> join to keep every target feature even when "
    "no spatial match exists, or <b>Nearest</b> with a projected CRS to snap "
    "sample points to the closest polygon or transect."
)

INPUTS = (
    PortDef(PortType.VECTOR, name="Target Vector"),
    PortDef(PortType.VECTOR, name="Join Vector"),
)
OUTPUTS = (PortType.VECTOR,)

_PREDICATES = ("intersects", "within", "contains", "nearest")
_HOW_MODES = ("left", "inner")

PROCESSING_SPECS = {
    "barrier_task": "barrier_spatial_join",
    "input_ports": ("vector", "vector"),
    "output_files": {"vector": "spatial_joined.gpkg"},
    "output_port": "vector",
    "output_globs": ("spatial_joined.gpkg",),
    "memory_factor": 2.5,
    "config_schema": {
        "predicate": {
            "type": "str",
            "default": "intersects",
            "label": "Spatial predicate",
            "options": [
                ("Intersects", "intersects"),
                ("Within", "within"),
                ("Contains", "contains"),
                ("Nearest feature", "nearest"),
            ],
            "option_hints": {
                "intersects": "Matches whenever Target and Join geometries overlap or touch.",
                "within": "Matches when a Target feature lies completely inside a Join geometry.",
                "contains": "Matches when a Target geometry completely encloses a Join feature.",
                "nearest": "Matches each Target feature to the closest Join feature within Max search distance.",
            },
            "description": "Spatial relationship tested between Target Vector and Join Vector.",
            "impact": "Determines which Join features transfer their attributes to each Target feature.",
            "group": "Spatial Join",
        },
        "how": {
            "type": "str",
            "default": "left",
            "label": "Unmatched feature handling",
            "options": [
                ("Left (keep all Target features)", "left"),
                ("Inner (keep matching features only)", "inner"),
            ],
            "option_hints": {
                "left": "Preserves every Target feature and leaves Join columns null when no spatial match is found.",
                "inner": "Drops Target features that do not match any feature in Join Vector.",
            },
            "description": "Whether Target features without a spatial match remain in the output.",
            "impact": "Use Left to enrich an entire layer or Inner to filter spatially.",
            "group": "Spatial Join",
        },
        "max_distance": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1_000_000_000.0,
            "label": "Max search distance (0 = unlimited)",
            "description": "Maximum distance in CRS units for Nearest matching (0 disables the distance cutoff).",
            "impact": "Prevents distant unrelated features from being matched in Nearest joins.",
            "group": "Nearest",
            "visible_when": {"predicate": "nearest"},
        },
        "distance_col": {
            "type": "str",
            "default": "join_dist",
            "label": "Output distance column",
            "description": "Attribute column storing the Euclidean distance to the nearest Join feature (leave blank to omit).",
            "impact": "Useful for auditing proximity thresholds after a Nearest join.",
            "group": "Nearest",
            "visible_when": {"predicate": "nearest"},
        },
        "join_suffix": {
            "type": "str",
            "default": "_join",
            "label": "Suffix for colliding Join columns",
            "description": "Text appended to Join Vector attribute names that already exist in Target Vector.",
            "impact": "Keeps Target Vector column names untouched while preventing name collisions.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _dedup_join_columns(target_gdf, join_gdf, suffix: str):
    """Rename colliding Join columns so Target columns keep their exact names."""
    t_geom = target_gdf.geometry.name
    j_geom = join_gdf.geometry.name
    target_names = set(target_gdf.columns)
    reserved = set(target_names) | {"index_left", "index_right"}

    target_out = target_gdf.copy()
    for bad in ("index_left", "index_right"):
        if bad in target_out.columns and bad != t_geom:
            alt = f"src_{bad}"
            while alt in reserved:
                alt = f"{alt}_"
            target_out = target_out.rename(columns={bad: alt})
            reserved.add(alt)

    join_renames: dict[str, str] = {}
    used = set(reserved) | {c for c in join_gdf.columns if c != j_geom}
    for col in join_gdf.columns:
        if col == j_geom:
            continue
        if col in target_names or col in ("index_left", "index_right"):
            cand = f"{col}{suffix}"
            idx = 2
            while cand in used:
                cand = f"{col}{suffix}_{idx}"
                idx += 1
            join_renames[col] = cand
            used.add(cand)

    join_out = join_gdf.rename(columns=join_renames) if join_renames else join_gdf.copy()
    return target_out, join_out


def barrier_spatial_join(ctx: dict) -> dict:
    """Spatially join Target Vector with Join Vector using topological or nearest match."""
    import geopandas as gpd
    import pyogrio
    import pyproj

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    target_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    join_raw = str(ctx.get("in1_path") or "").strip()
    if not target_raw:
        raise RuntimeError(
            "Spatial Join requires a vector layer wired to Target Vector"
        )
    if not join_raw:
        raise RuntimeError(
            "Spatial Join requires a vector layer wired to Join Vector"
        )

    target_path = Path(target_raw)
    join_path = Path(join_raw)
    if not target_path.is_file():
        raise RuntimeError(
            f"Spatial Join: Target Vector file not found: {target_path}"
        )
    if not join_path.is_file():
        raise RuntimeError(f"Spatial Join: Join Vector file not found: {join_path}")

    predicate = str(ctx.get("predicate", "intersects") or "intersects").strip().lower()
    if predicate not in _PREDICATES:
        raise RuntimeError(
            f"Spatial Join: unsupported predicate {predicate!r}; "
            f"expected one of {', '.join(_PREDICATES)}"
        )
    how = str(ctx.get("how", "left") or "left").strip().lower()
    if how not in _HOW_MODES:
        raise RuntimeError(
            f"Spatial Join: unsupported how {how!r}; expected 'left' or 'inner'"
        )
    max_distance = float(ctx.get("max_distance", 0.0) or 0.0)
    if not math.isfinite(max_distance) or max_distance < 0.0:
        raise RuntimeError(
            f"Spatial Join: max_distance must be >= 0 (got {max_distance!r})"
        )
    distance_col = str(ctx.get("distance_col", "join_dist") or "").strip()
    join_suffix = str(ctx.get("join_suffix", "_join") or "_join")

    target_gdf = pyogrio.read_dataframe(str(target_path))
    join_gdf = pyogrio.read_dataframe(str(join_path))
    if target_gdf.empty:
        raise RuntimeError("Spatial Join: Target Vector contains 0 features")
    if join_gdf.empty:
        raise RuntimeError("Spatial Join: Join Vector contains 0 features")

    warnings: list[str] = []
    if target_gdf.crs is not None and join_gdf.crs is not None:
        t_crs = pyproj.CRS.from_user_input(target_gdf.crs)
        j_crs = pyproj.CRS.from_user_input(join_gdf.crs)
        if t_crs != j_crs:
            join_gdf = join_gdf.to_crs(t_crs)
        if predicate == "nearest" and t_crs.is_geographic:
            warnings.append(
                "Spatial Join (nearest): Target CRS is geographic (degrees); "
                "reproject to a projected CRS for accurate meter distances."
            )
    elif target_gdf.crs is not None and join_gdf.crs is None:
        warnings.append(
            "Spatial Join: Join Vector has no CRS; assuming Target Vector CRS."
        )
        join_gdf = join_gdf.set_crs(target_gdf.crs)
    elif target_gdf.crs is None and join_gdf.crs is not None:
        warnings.append(
            "Spatial Join: Target Vector has no CRS; assuming Join Vector CRS."
        )
        join_gdf = join_gdf.set_crs(None, allow_override=True)

    target_clean, join_clean = _dedup_join_columns(target_gdf, join_gdf, join_suffix)

    if predicate == "nearest":
        max_d = max_distance if max_distance > 0.0 else None
        d_col = distance_col if distance_col else None
        if d_col and d_col in target_clean.columns:
            d_col = f"{d_col}{join_suffix}"
        joined = gpd.sjoin_nearest(
            target_clean,
            join_clean,
            how=how,
            max_distance=max_d,
            distance_col=d_col,
        )
    else:
        joined = gpd.sjoin(
            target_clean,
            join_clean,
            how=how,
            predicate=predicate,
        )

    drop_cols = [c for c in ("index_right", "index_left") if c in joined.columns]
    if drop_cols:
        joined = joined.drop(columns=drop_cols)
    geom_col = joined.geometry.name
    if "fid" in joined.columns and geom_col != "fid":
        joined = joined.rename(columns={"fid": "src_fid"})
    joined = joined.reset_index(drop=True)

    if joined.empty:
        warnings.append(
            f"Spatial Join ({predicate}, {how}): produced 0 matched features; wrote empty layer."
        )

    out_path = Path(scoped_file(ctx, "spatial_joined.gpkg"))
    tmp_path = out_path.with_name("spatial_joined.tmp.gpkg")
    try:
        pyogrio.write_dataframe(
            joined, str(tmp_path), driver="GPKG", layer="spatial_joined"
        )
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "spatial_joined.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_target": str(target_path),
            "source_join": str(join_path),
            "predicate": predicate,
            "how": how,
            "max_distance": max_distance if predicate == "nearest" else None,
            "feature_count": len(joined),
            "crs": str(joined.crs) if joined.crs else None,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": f"Spatial Join ({predicate.title()})",
        "node": NODE_ID,
        "count": len(joined),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
