# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- CSV Points to Vector (create GeoPackage points from tabular X/Y/Z)."""

from __future__ import annotations

import math
from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.csv_to_vector"
NODE_NAME = "CSV Points to Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>CSV Points to Vector</b> -- Convert Tabular Coordinates to GIS Points<br><br>"
    "Turns any CSV spreadsheet or GeoPackage attribute table containing "
    "<code>X/Y</code> or <code>Lon/Lat</code> columns (plus optional "
    "<code>Z</code> elevation) into a georeferenced GeoPackage point layer.<br><br>"
    "<b>How it works:</b> Detects encoding and CSV delimiters automatically, "
    "builds 2D or 3D Point geometries using your <b>Source CRS</b>, preserves "
    "every attribute column, and optionally reprojects to a <b>Target CRS</b>.<br><br>"
    "<b>Tips:</b> Leave <b>X column</b> and <b>Y column</b> blank to auto-detect "
    "common names (<code>lon/lat</code>, <code>longitude/latitude</code>, "
    "<code>x/y</code>, <code>easting/northing</code>). Wire directly into "
    "<i>Point Interpolation</i> or <i>Spatial Join</i>."
)

INPUTS = (PortType.TABLE,)
OUTPUTS = (PortType.VECTOR,)

_X_CANDIDATES = ("lon", "longitude", "lng", "long", "x", "easting", "east", "coord_x")
_Y_CANDIDATES = ("lat", "latitude", "y", "northing", "north", "coord_y")

PROCESSING_SPECS = {
    "barrier_task": "barrier_csv_to_vector",
    "input_ports": ("table",),
    "output_files": {"vector": "points.gpkg"},
    "output_port": "vector",
    "output_globs": ("points.gpkg",),
    "memory_factor": 1.5,
    "config_schema": {
        "x_column": {
            "type": "str",
            "default": "",
            "label": "X / Longitude column (blank = auto)",
            "description": "Column holding X, Easting, or Longitude coordinates (leave blank to auto-detect).",
            "impact": "Specifies horizontal coordinate values for each point.",
            "group": "Coordinates",
        },
        "y_column": {
            "type": "str",
            "default": "",
            "label": "Y / Latitude column (blank = auto)",
            "description": "Column holding Y, Northing, or Latitude coordinates (leave blank to auto-detect).",
            "impact": "Specifies vertical/north coordinate values for each point.",
            "group": "Coordinates",
        },
        "z_column": {
            "type": "str",
            "default": "",
            "label": "Z / Elevation column (optional)",
            "description": "Optional numeric elevation column to create 3D PointZ geometries.",
            "impact": "Leave blank to create standard 2D points.",
            "group": "Coordinates",
        },
        "source_crs": {
            "type": "str",
            "default": "EPSG:4326",
            "label": "Source CRS of X/Y values",
            "description": "Coordinate Reference System of the table coordinates (EPSG:4326 for GPS Lon/Lat, or UTM EPSG code for meters).",
            "impact": "Assigns geospatial projection metadata to the created points.",
            "group": "Projection",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Reproject to Target CRS (optional)",
            "description": "Optional destination CRS to transform points after creation (leave blank to keep Source CRS).",
            "impact": "Useful for projecting GPS Lon/Lat samples directly into a local UTM meter grid.",
            "group": "Projection",
        },
        "delimiter": {
            "type": "str",
            "default": "auto",
            "label": "CSV column separator",
            "options": [
                ("Auto-detect", "auto"),
                ("Comma (,)", ","),
                ("Semicolon (;)", ";"),
                ("Tab", "\t"),
            ],
            "option_hints": {
                "auto": "Sniffs comma, semicolon, or tab automatically from the header row.",
                ",": "Standard comma-separated CSV.",
                ";": "Semicolon-separated CSV common in European and Latin American Excel exports.",
                "\t": "Tab-separated values (TSV).",
            },
            "description": "Column separator when reading CSV input files (ignored for GeoPackage tables).",
            "impact": "Ensures coordinate columns parse cleanly regardless of regional Excel settings.",
            "group": "Input",
        },
        "skip_invalid_coords": {
            "type": "bool",
            "default": True,
            "label": "Skip rows with missing/invalid coordinates",
            "description": "Drop rows where X or Y is blank or non-numeric instead of failing the run.",
            "impact": "Disable if you want strict validation that rejects any incomplete row.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _sniff_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            counts = {sep: stripped.count(sep) for sep in (",", ";", "\t")}
            best = max(counts, key=lambda s: counts[s])
            return best if counts[best] > 0 else ","
    return ","


def _resolve_coord_col(columns: list[str], requested: str, candidates: tuple[str, ...], label: str) -> str:
    if requested:
        if requested in columns:
            return requested
        lower_map = {c.lower(): c for c in columns}
        if requested.lower() in lower_map:
            return lower_map[requested.lower()]
        raise RuntimeError(
            f"CSV Points to Vector: {label} column {requested!r} not found. "
            f"Available columns: {', '.join(columns) or '(none)'}"
        )
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise RuntimeError(
        f"CSV Points to Vector: could not auto-detect {label} column. "
        f"Specify it explicitly. Available columns: {', '.join(columns) or '(none)'}"
    )


def _parse_float(raw) -> float:
    if raw is None:
        return float("nan")
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else float("nan")
    text = str(raw).strip()
    if not text:
        return float("nan")
    try:
        val = float(text)
    except ValueError:
        # Handle decimal commas from semicolon-delimited spreadsheets.
        if "," in text and "." not in text:
            try:
                val = float(text.replace(",", "."))
            except ValueError:
                return float("nan")
        else:
            return float("nan")
    return val if math.isfinite(val) else float("nan")


def barrier_csv_to_vector(ctx: dict) -> dict:
    """Create a GeoPackage point vector layer from a CSV or GPKG table."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio
    import pyproj
    import shapely

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.tabular_io import (
        detect_csv_encoding,
        iter_table_rows,
        table_headers,
    )

    src_raw = str(ctx.get("table_path") or ctx.get("in0_path") or "").strip()
    if not src_raw:
        raise RuntimeError(
            "CSV Points to Vector requires a table wired to Table"
        )
    src_path = Path(src_raw)
    if not src_path.is_file():
        raise RuntimeError(
            f"CSV Points to Vector: input table file not found: {src_path}"
        )

    src_crs_str = str(ctx.get("source_crs", "EPSG:4326") or "").strip()
    if not src_crs_str:
        raise RuntimeError("CSV Points to Vector: Source CRS cannot be blank")
    try:
        src_crs = pyproj.CRS.from_user_input(src_crs_str)
    except Exception as exc:
        raise RuntimeError(
            f"CSV Points to Vector: invalid source_crs {src_crs_str!r} ({exc})"
        ) from exc

    dst_crs_str = str(ctx.get("target_crs", "") or "").strip()
    dst_crs = None
    if dst_crs_str:
        try:
            dst_crs = pyproj.CRS.from_user_input(dst_crs_str)
        except Exception as exc:
            raise RuntimeError(
                f"CSV Points to Vector: invalid target_crs {dst_crs_str!r} ({exc})"
            ) from exc

    delim_opt = str(ctx.get("delimiter", "auto") or "auto")
    skip_invalid = bool(ctx.get("skip_invalid_coords", True))

    if src_path.suffix.lower() == ".gpkg":
        cols = table_headers(src_path)
        rows = list(iter_table_rows(src_path))
        df = pd.DataFrame(rows, columns=cols)
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors="coerce")
            non_empty = df[col].astype(str).str.strip() != ""
            if bool(non_empty.any()) and bool(converted[non_empty].notna().all()):
                df[col] = converted
    else:
        encoding = detect_csv_encoding(src_path)
        sep = _sniff_delimiter(src_path, encoding) if delim_opt == "auto" else delim_opt
        df = pd.read_csv(src_path, sep=sep, encoding=encoding)

    if df.empty:
        raise RuntimeError("CSV Points to Vector: input table contains 0 rows")

    columns = [str(c) for c in df.columns]
    df.columns = columns
    x_col = _resolve_coord_col(
        columns, str(ctx.get("x_column", "") or "").strip(), _X_CANDIDATES, "X"
    )
    y_col = _resolve_coord_col(
        columns, str(ctx.get("y_column", "") or "").strip(), _Y_CANDIDATES, "Y"
    )
    z_req = str(ctx.get("z_column", "") or "").strip()
    z_col = (
        _resolve_coord_col(columns, z_req, (), "Z")
        if z_req
        else ""
    )

    xs = [_parse_float(v) for v in df[x_col].tolist()]
    ys = [_parse_float(v) for v in df[y_col].tolist()]
    zs = [_parse_float(v) for v in df[z_col].tolist()] if z_col else None

    keep_indices: list[int] = []
    geoms: list[object] = []
    invalid_rows = 0
    invalid_z = 0

    for idx, (x_val, y_val) in enumerate(zip(xs, ys, strict=True)):
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            invalid_rows += 1
            if not skip_invalid:
                raise RuntimeError(
                    f"CSV Points to Vector: invalid coordinate on row {idx + 1} "
                    f"({x_col}={df[x_col].iloc[idx]!r}, {y_col}={df[y_col].iloc[idx]!r})"
                )
            continue
        if zs is not None:
            z_val = zs[idx]
            if math.isfinite(z_val):
                geoms.append(shapely.points(x_val, y_val, z_val))
            else:
                invalid_z += 1
                geoms.append(shapely.points(x_val, y_val))
        else:
            geoms.append(shapely.points(x_val, y_val))
        keep_indices.append(idx)

    if not keep_indices:
        raise RuntimeError(
            "CSV Points to Vector: no rows contained valid numeric X/Y coordinates"
        )

    warnings: list[str] = []
    if invalid_rows:
        warnings.append(
            f"CSV Points to Vector: skipped {invalid_rows} row(s) with missing or non-numeric coordinates."
        )
    if invalid_z:
        warnings.append(
            f"CSV Points to Vector: {invalid_z} row(s) had missing/non-numeric {z_col!r} and were written as 2D points."
        )

    out_df = df.iloc[keep_indices].copy().reset_index(drop=True)
    if "fid" in out_df.columns:
        out_df = out_df.rename(columns={"fid": "src_fid"})
    gdf = gpd.GeoDataFrame(out_df, geometry=geoms, crs=src_crs)

    if dst_crs is not None and dst_crs != src_crs:
        gdf = gdf.to_crs(dst_crs)

    out_path = Path(scoped_file(ctx, "points.gpkg"))
    tmp_path = out_path.with_name("points.tmp.gpkg")
    try:
        pyogrio.write_dataframe(gdf, str(tmp_path), driver="GPKG", layer="points")
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "points.gpkg")
    provenance.embed_gpkg_metadata(out_path, prov_doc)
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_table": str(src_path),
            "x_column": x_col,
            "y_column": y_col,
            "z_column": z_col or None,
            "source_crs": src_crs.to_string(),
            "target_crs": str(gdf.crs) if gdf.crs else None,
            "feature_count": len(gdf),
            "skipped_rows": invalid_rows,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Vector Points",
        "node": NODE_ID,
        "count": len(gdf),
        "crs": str(gdf.crs) if gdf.crs else None,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
