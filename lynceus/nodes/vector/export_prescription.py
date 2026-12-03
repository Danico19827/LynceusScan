# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Export Agricultural Prescription (VRA Shapefile + ISOXML TASKDATA.XML)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from lynceus import __version__
from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.export_prescription"
NODE_NAME = "Export Agricultural Prescription"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Export"

NODE_DESCRIPTION = (
    "<b>Export Agricultural Prescription</b> -- Variable-Rate Application (VRA / ISOXML)<br><br>"
    "Packages management-zone polygons into ready-to-load machinery prescription "
    "archives (<code>.zip</code>) in <b>VRA Shapefile</b> format (John Deere, "
    "Trimble, AgLeader, Case IH / New Holland) and/or <b>ISO 11783-10 ISOXML</b> "
    "(<code>TASKDATA/TASKDATA.XML</code> + binary grid <code>GRD00001.bin</code>), "
    "together with a per-zone application summary CSV.<br><br>"
    "<b>How it works:</b> Repairs invalid geometries, computes accurate zone "
    "areas in hectares, reprojects polygons to <code>WGS84 (EPSG:4326)</code>, "
    "normalizes Shapefile DBF column names to &le;10 ASCII characters with "
    "canonical <code>RATE</code>, <code>PRODUCT</code>, and <code>UNIT</code> "
    "fields, and bundles the selected terminal formats into a single ZIP.<br><br>"
    "<b>Tips:</b> Verify your input polygons carry a valid CRS and a numeric "
    "<b>Rate column</b> (for example <code>rate</code> or <code>dose_kg_ha</code>) "
    "before exporting to your tractor terminal."
)

INPUTS = (PortType.VECTOR,)
OUTPUTS = (PortType.TABLE,)

_EXPORT_FORMATS = ("both", "vra_shp", "isoxml")

# ISO 11783-11 DDI mapping: (hex_ddi, scale_to_ddi_base_int, vpn_scale, unit_designator)
# DDI 0006: Setpoint Mass Per Area Application Rate [mg/m^2]; 1 kg/ha = 100 mg/m^2
# DDI 0001: Setpoint Volume Per Area Application Rate [mL/m^2]; 1 L/ha = 0.1 mL/m^2 (use 0.01 mL/m^2 -> scale 10? Wait: ISO 0001 base unit is 0.01 mL/m^2 = 0.1 L/ha -> 1 L/ha = 10)
# DDI 000B: Setpoint Count Per Area Application Rate [1/m^2 * 0.001]; 1 seed/ha = 0.1
_UNIT_ISO_SPECS: dict[str, tuple[str, float, str, str]] = {
    "kg/ha": ("0006", 100.0, "0.01", "kg/ha"),
    "g/ha": ("0006", 0.1, "0.00001", "g/ha"),
    "L/ha": ("0001", 10.0, "0.1", "L/ha"),
    "mL/ha": ("0001", 0.01, "0.0001", "mL/ha"),
    "seeds/ha": ("000B", 0.1, "10", "seeds/ha"),
}

_MAX_ISOXML_CELLS = 16_000_000

PROCESSING_SPECS = {
    "barrier_task": "barrier_export_prescription",
    "input_ports": ("vector",),
    "output_files": {"table": "prescription_summary.csv"},
    "output_port": "table",
    "output_globs": ("prescription_summary.csv", "prescriptions/*.zip"),
    "memory_factor": 2.0,
    "config_schema": {
        "export_format": {
            "type": "str",
            "default": "both",
            "label": "Terminal export format",
            "options": [
                ("VRA Shapefile + ISOXML (.zip)", "both"),
                ("VRA Shapefile only (.zip)", "vra_shp"),
                ("ISOXML TASKDATA.XML only (.zip)", "isoxml"),
            ],
            "option_hints": {
                "both": "Includes both Rx/ VRA Shapefile and TASKDATA/ ISOXML inside one ZIP archive (broadest machinery compatibility).",
                "vra_shp": "Exports WGS84 VRA Shapefile (.shp/.dbf/.shx/.prj/.cpg) with <=10-char DBF columns.",
                "isoxml": "Exports ISO 11783-10 TASKDATA/TASKDATA.XML plus Type-2 binary grid GRD00001.bin.",
            },
            "description": "Prescription format(s) packaged inside the output ZIP archive.",
            "impact": "Choose the format supported by your sprayer, spreader, or planter controller.",
            "group": "Output",
        },
        "output_name": {
            "type": "str",
            "default": "prescription",
            "label": "Output archive name (without .zip)",
            "description": "Base filename for the exported prescription ZIP and shapefile.",
            "impact": "Helps organize field prescriptions by lot and date.",
            "group": "Output",
        },
        "rate_field": {
            "type": "str",
            "default": "rate",
            "label": "Application rate column",
            "description": "Numeric column specifying the target dose per polygon zone.",
            "impact": "Mapped directly into the DBF RATE column and ISOXML prescription grid.",
            "group": "Prescription",
        },
        "zone_field": {
            "type": "str",
            "default": "",
            "label": "Zone ID column (blank = auto Z1..Zn)",
            "description": "Optional column naming management zones (auto-numbered when blank).",
            "impact": "Used to group summary rows and label polygons in the terminal map.",
            "group": "Prescription",
        },
        "product_name": {
            "type": "str",
            "default": "Fertilizer",
            "label": "Product name",
            "description": "Agronomic product label (for example Urea 46%, MAP, Corn Seed).",
            "impact": "Recorded in DBF PRODUCT field, ISOXML PDT element, and summary CSV.",
            "group": "Prescription",
        },
        "unit": {
            "type": "str",
            "default": "kg/ha",
            "label": "Application rate unit",
            "options": [
                ("kg/ha (solid mass)", "kg/ha"),
                ("L/ha (liquid volume)", "L/ha"),
                ("seeds/ha (seeding count)", "seeds/ha"),
                ("g/ha (micro-dose mass)", "g/ha"),
                ("mL/ha (micro-dose liquid)", "mL/ha"),
            ],
            "option_hints": {
                "kg/ha": "Kilograms per hectare (ISOXML DDI 0006 mass per area).",
                "L/ha": "Liters per hectare (ISOXML DDI 0001 volume per area).",
                "seeds/ha": "Seeds per hectare (ISOXML DDI 000B count per area).",
                "g/ha": "Grams per hectare (ISOXML DDI 0006 mass per area).",
                "mL/ha": "Milliliters per hectare (ISOXML DDI 0001 volume per area).",
            },
            "description": "Unit of the Application rate column.",
            "impact": "Sets the ISOXML DDI scaling and total product quantity calculations.",
            "group": "Prescription",
        },
        "task_name": {
            "type": "str",
            "default": "VRA Prescription",
            "label": "Task / Field name",
            "description": "Human-readable task label written into ISOXML TASKDATA.XML.",
            "impact": "Displayed on tractor ISOBUS task controller screens.",
            "group": "ISOXML",
        },
        "grid_resolution_m": {
            "type": "float",
            "default": 10.0,
            "minimum": 1.0,
            "maximum": 500.0,
            "label": "ISOXML grid cell size (meters)",
            "description": "Cell size in meters used to rasterize polygons into ISOXML GRD00001.bin.",
            "impact": "Finer grids follow zone boundaries closely; 5–20 m matches typical boom and spreader widths.",
            "group": "ISOXML",
        },
        "default_rate": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1_000_000_000.0,
            "label": "Default outside-zone rate",
            "description": "Fallback application rate assigned outside polygons or where a feature lacks a valid rate.",
            "impact": "Keep 0.0 to turn off application outside mapped zones.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _sanitize_stem(raw: str, fallback: str) -> str:
    stem = Path(str(raw or "").strip()).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or fallback


def _normalize_dbf_name(raw: str, used: set[str]) -> str:
    """Normalize a column name to <=10 uppercase ASCII DBF-safe characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip()).strip("_").upper()
    if not cleaned:
        cleaned = "COL"
    if cleaned[0].isdigit():
        cleaned = f"C_{cleaned}"
    cand = cleaned[:10]
    idx = 1
    while cand in used:
        suffix = f"_{idx}"
        cand = f"{cleaned[: max(1, 10 - len(suffix))]}{suffix}"
        idx += 1
    used.add(cand)
    return cand


def _compute_area_ha(gdf) -> list[float]:
    """Compute accurate per-feature area in hectares (planar or WGS84 geodesic)."""
    import pyproj

    crs_obj = pyproj.CRS.from_user_input(gdf.crs)
    if crs_obj.is_projected:
        return [float(g.area) / 10_000.0 for g in gdf.geometry.tolist()]

    geod = pyproj.Geod(ellps="WGS84")
    wgs84 = gdf if crs_obj == pyproj.CRS.from_epsg(4326) else gdf.to_crs("EPSG:4326")
    areas: list[float] = []
    for geom in wgs84.geometry.tolist():
        area_m2, _ = geod.geometry_area_perimeter(geom)
        areas.append(abs(float(area_m2)) / 10_000.0)
    return areas


def _write_isoxml_package(
    work_dir: Path,
    wgs84_gdf,
    rates: list[float],
    *,
    task_name: str,
    product_name: str,
    unit: str,
    grid_resolution_m: float,
    default_rate: float,
) -> tuple[Path, Path]:
    """Write ISO 11783-10 TASKDATA.XML and Type-2 binary grid GRD00001.bin."""
    from affine import Affine
    import numpy as np
    from rasterio.features import rasterize
    import shapely

    task_dir = work_dir / "TASKDATA"
    task_dir.mkdir(parents=True, exist_ok=True)

    ddi_hex, ddi_scale, vpn_scale, unit_label = _UNIT_ISO_SPECS[unit]

    minx, miny, maxx, maxy = (float(v) for v in wgs84_gdf.total_bounds)
    mid_lat = 0.5 * (miny + maxy)
    deg_lat = grid_resolution_m / 111_320.0
    cos_lat = max(0.05, math.cos(math.radians(mid_lat)))
    deg_lon = grid_resolution_m / (111_320.0 * cos_lat)

    n_cols = max(1, int(math.ceil((maxx - minx) / deg_lon)))
    n_rows = max(1, int(math.ceil((maxy - miny) / deg_lat)))
    if n_cols * n_rows > _MAX_ISOXML_CELLS:
        raise RuntimeError(
            f"Export Agricultural Prescription: ISOXML grid {n_cols}x{n_rows} "
            f"exceeds limit ({_MAX_ISOXML_CELLS:,} cells); increase ISOXML grid cell size."
        )

    # Rasterize north-up with rasterio, then flip vertically to ISOXML south-to-north order.
    top_lat = miny + n_rows * deg_lat
    transform = Affine.translation(minx, top_lat) * Affine.scale(deg_lon, -deg_lat)
    shapes = [
        (geom, float(rate))
        for geom, rate in zip(wgs84_gdf.geometry.tolist(), rates, strict=True)
    ]
    grid_north_up = rasterize(
        shapes,
        out_shape=(n_rows, n_cols),
        fill=float(default_rate),
        transform=transform,
        all_touched=False,
        dtype="float64",
    )
    grid_south_up = np.flipud(grid_north_up)
    scaled_int = np.rint(grid_south_up * ddi_scale).astype("<i4")

    grd_bin_path = task_dir / "GRD00001.bin"
    grd_bin_path.write_bytes(scaled_int.tobytes(order="C"))

    # Outer field boundary for PFD element.
    union_geom = shapely.union_all(wgs84_gdf.geometry.to_numpy())
    if union_geom.geom_type == "Polygon":
        polys = [union_geom]
    elif union_geom.geom_type == "MultiPolygon":
        polys = list(union_geom.geoms)
    else:
        polys = [union_geom.convex_hull]

    total_area_m2 = int(round(sum(_compute_area_ha(wgs84_gdf)) * 10_000.0))

    root = ET.Element(
        "ISO11783_TaskFile",
        {
            "VersionMajor": "4",
            "VersionMinor": "2",
            "ManagementSoftwareManufacturer": "LynceusScan",
            "ManagementSoftwareVersion": str(__version__),
            "DataTransferOrigin": "1",
        },
    )

    pfd = ET.SubElement(
        root,
        "PFD",
        {
            "A": "PFD1",
            "C": task_name[:32],
            "D": str(max(1, total_area_m2)),
        },
    )
    for poly in polys:
        if poly is None or poly.is_empty or poly.geom_type != "Polygon":
            continue
        pln = ET.SubElement(pfd, "PLN", {"A": "1"})
        lsg = ET.SubElement(pln, "LSG", {"A": "1"})
        for lon, lat in list(poly.exterior.coords):
            ET.SubElement(
                lsg,
                "PNT",
                {
                    "A": "2",
                    "C": f"{float(lat):.8f}",
                    "D": f"{float(lon):.8f}",
                },
            )

    ET.SubElement(
        root,
        "VPN",
        {
            "A": "VPN1",
            "B": "0",
            "C": vpn_scale,
            "D": "2",
            "E": unit_label,
        },
    )
    ET.SubElement(
        root,
        "PDT",
        {
            "A": "PDT1",
            "B": product_name[:32],
            "E": "VPN1",
        },
    )

    tsk = ET.SubElement(
        root,
        "TSK",
        {
            "A": "TSK1",
            "B": task_name[:32],
            "E": "PFD1",
            "G": "1",
            "I": "1",
        },
    )
    tzn = ET.SubElement(
        tsk,
        "TZN",
        {
            "A": "1",
            "B": "VRA Grid",
        },
    )
    ET.SubElement(
        tzn,
        "PDV",
        {
            "A": ddi_hex,
            "B": str(int(round(default_rate * ddi_scale))),
            "C": "PDT1",
            "E": "VPN1",
        },
    )
    ET.SubElement(
        tsk,
        "GRD",
        {
            "A": f"{miny:.8f}",
            "B": f"{minx:.8f}",
            "C": f"{deg_lat:.10f}",
            "D": f"{deg_lon:.10f}",
            "E": str(n_cols),
            "F": str(n_rows),
            "G": "GRD00001",
            "H": str(scaled_int.nbytes),
            "I": "2",
            "J": "1",
        },
    )

    xml_path = task_dir / "TASKDATA.XML"
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(str(xml_path), encoding="utf-8", xml_declaration=True)
    return xml_path, grd_bin_path


def barrier_export_prescription(ctx: dict) -> dict:
    """Validate, reproject to WGS84, normalize DBF fields, and export VRA/ISOXML ZIP + summary CSV."""
    import geopandas as gpd
    import pyogrio
    import pyproj
    import shapely

    from lynceus.nodes._paths import scoped_dir, scoped_file
    from lynceus.processing import provenance

    src_raw = str(ctx.get("vector_path") or ctx.get("in0_path") or "").strip()
    if not src_raw:
        raise RuntimeError(
            "Export Agricultural Prescription requires a polygon layer wired to Vector"
        )
    src_path = Path(src_raw)
    if not src_path.is_file():
        raise RuntimeError(
            f"Export Agricultural Prescription: input vector file not found: {src_path}"
        )

    export_fmt = str(ctx.get("export_format", "both") or "both").strip().lower()
    if export_fmt not in _EXPORT_FORMATS:
        raise RuntimeError(
            f"Export Agricultural Prescription: unsupported export_format {export_fmt!r}"
        )
    output_name = _sanitize_stem(
        str(ctx.get("output_name", "prescription")), "prescription"
    )
    rate_field = str(ctx.get("rate_field", "rate") or "").strip()
    if not rate_field:
        raise RuntimeError(
            "Export Agricultural Prescription: Application rate column cannot be blank"
        )
    zone_field = str(ctx.get("zone_field", "") or "").strip()
    product_name = str(ctx.get("product_name", "Fertilizer") or "Fertilizer").strip()
    unit = str(ctx.get("unit", "kg/ha") or "kg/ha").strip()
    if unit not in _UNIT_ISO_SPECS:
        raise RuntimeError(
            f"Export Agricultural Prescription: unsupported unit {unit!r}"
        )
    task_name = str(ctx.get("task_name", "VRA Prescription") or "VRA Prescription").strip()
    grid_res_m = float(ctx.get("grid_resolution_m", 10.0) or 10.0)
    if not math.isfinite(grid_res_m) or grid_res_m <= 0.0:
        raise RuntimeError(
            f"Export Agricultural Prescription: grid_resolution_m must be positive (got {grid_res_m!r})"
        )
    default_rate = float(ctx.get("default_rate", 0.0) or 0.0)
    if not math.isfinite(default_rate) or default_rate < 0.0:
        raise RuntimeError(
            f"Export Agricultural Prescription: default_rate must be >= 0 (got {default_rate!r})"
        )

    gdf = pyogrio.read_dataframe(str(src_path))
    if gdf.empty:
        raise RuntimeError(
            "Export Agricultural Prescription: input vector layer contains 0 features"
        )
    if gdf.crs is None:
        raise RuntimeError(
            "Export Agricultural Prescription: input vector has no CRS; "
            "assign or reproject a valid CRS before exporting WGS84 machinery files."
        )

    geom_col = gdf.geometry.name
    if rate_field not in gdf.columns or rate_field == geom_col:
        avail = [c for c in gdf.columns if c != geom_col]
        raise RuntimeError(
            f"Export Agricultural Prescription: rate column {rate_field!r} not found. "
            f"Available columns: {', '.join(avail) or '(none)'}"
        )
    if zone_field and (zone_field not in gdf.columns or zone_field == geom_col):
        avail = [c for c in gdf.columns if c != geom_col]
        raise RuntimeError(
            f"Export Agricultural Prescription: zone column {zone_field!r} not found. "
            f"Available columns: {', '.join(avail) or '(none)'}"
        )

    warnings: list[str] = []

    # 1. Validate & repair geometries; keep polygonal features only.
    repaired_geoms: list[object] = []
    keep_idx: list[int] = []
    repaired_count = 0
    dropped_non_poly = 0
    for idx, geom in enumerate(gdf.geometry.tolist()):
        if geom is None or geom.is_empty:
            dropped_non_poly += 1
            continue
        cur = geom
        if not cur.is_valid:
            cur = shapely.make_valid(cur)
            repaired_count += 1
        if cur.geom_type == "GeometryCollection":
            polys = [
                g
                for g in cur.geoms
                if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty
            ]
            cur = shapely.union_all(polys) if polys else None
        if cur is None or cur.is_empty or cur.geom_type not in ("Polygon", "MultiPolygon"):
            dropped_non_poly += 1
            continue
        repaired_geoms.append(cur)
        keep_idx.append(idx)

    if not keep_idx:
        raise RuntimeError(
            "Export Agricultural Prescription: input layer contains no valid polygon geometries"
        )
    if repaired_count:
        warnings.append(
            f"Export Agricultural Prescription: automatically repaired {repaired_count} invalid polygon(s)."
        )
    if dropped_non_poly:
        warnings.append(
            f"Export Agricultural Prescription: skipped {dropped_non_poly} empty or non-polygon feature(s)."
        )

    clean_gdf = gdf.iloc[keep_idx].copy().reset_index(drop=True)
    clean_gdf = clean_gdf.set_geometry(repaired_geoms)

    # 2. Compute accurate area in hectares before WGS84 reprojection.
    areas_ha = _compute_area_ha(clean_gdf)

    # 3. Parse rates & zone IDs.
    rates: list[float] = []
    clamped_rates = 0
    for raw_r in clean_gdf[rate_field].tolist():
        try:
            r_val = float(raw_r)
        except (TypeError, ValueError):
            r_val = float("nan")
        if not math.isfinite(r_val) or r_val < 0.0:
            clamped_rates += 1
            r_val = default_rate
        rates.append(r_val)
    if clamped_rates:
        warnings.append(
            f"Export Agricultural Prescription: replaced {clamped_rates} missing or negative rate(s) with default_rate={default_rate:g}."
        )

    if zone_field:
        zone_ids = [
            (str(v).strip() or f"Z{i + 1}") if v is not None else f"Z{i + 1}"
            for i, v in enumerate(clean_gdf[zone_field].tolist())
        ]
    else:
        zone_ids = [f"Z{i + 1}" for i in range(len(clean_gdf))]

    totals_qty = [
        round(area * rate, 4) for area, rate in zip(areas_ha, rates, strict=True)
    ]

    # 4. Reproject to WGS84 (EPSG:4326).
    wgs84_crs = pyproj.CRS.from_epsg(4326)
    src_crs_obj = pyproj.CRS.from_user_input(clean_gdf.crs)
    wgs84_gdf = (
        clean_gdf.to_crs(wgs84_crs) if src_crs_obj != wgs84_crs else clean_gdf.copy()
    )

    # 5. Build DBF-safe (<=10 char) GeoDataFrame with canonical prescription columns.
    used_dbf: set[str] = set()
    canonical = {
        _normalize_dbf_name("ZONE_ID", used_dbf): zone_ids,
        _normalize_dbf_name("RATE", used_dbf): [round(r, 4) for r in rates],
        _normalize_dbf_name("PRODUCT", used_dbf): [product_name] * len(wgs84_gdf),
        _normalize_dbf_name("UNIT", used_dbf): [unit] * len(wgs84_gdf),
        _normalize_dbf_name("AREA_HA", used_dbf): [round(a, 6) for a in areas_ha],
        _normalize_dbf_name("TOTAL_QTY", used_dbf): totals_qty,
    }
    col_mapping: dict[str, str] = {
        rate_field: "RATE",
        "product": "PRODUCT",
        "unit": "UNIT",
    }
    skip_orig = {geom_col, rate_field}
    if zone_field:
        skip_orig.add(zone_field)
        col_mapping[zone_field] = "ZONE_ID"

    for col in wgs84_gdf.columns:
        if col in skip_orig or str(col).lower() in ("fid", "rate", "product", "unit", "zone_id", "area_ha", "total_qty"):
            continue
        dbf_name = _normalize_dbf_name(str(col), used_dbf)
        canonical[dbf_name] = wgs84_gdf[col].tolist()
        col_mapping[str(col)] = dbf_name

    shp_gdf = gpd.GeoDataFrame(canonical, geometry=wgs84_gdf.geometry.tolist(), crs=wgs84_crs)

    # 6. Aggregate per-zone summary rows.
    zone_agg: dict[str, dict] = {}
    for zid, area, rate, qty in zip(zone_ids, areas_ha, rates, totals_qty, strict=True):
        rec = zone_agg.get(zid)
        if rec is None:
            zone_agg[zid] = {
                "zone_id": zid,
                "product": product_name,
                "unit": unit,
                "area_ha": area,
                "total_quantity": qty,
                "feature_count": 1,
                "_weighted_rate_num": area * rate,
            }
        else:
            rec["area_ha"] += area
            rec["total_quantity"] += qty
            rec["feature_count"] += 1
            rec["_weighted_rate_num"] += area * rate

    summary_rows: list[dict] = []
    for rec in zone_agg.values():
        area = rec["area_ha"]
        mean_rate = rec["_weighted_rate_num"] / area if area > 0.0 else 0.0
        summary_rows.append({
            "zone_id": rec["zone_id"],
            "product": rec["product"],
            "unit": rec["unit"],
            "rate": round(mean_rate, 4),
            "area_ha": round(area, 6),
            "total_quantity": round(rec["total_quantity"], 4),
            "feature_count": rec["feature_count"],
        })

    total_area_ha = round(sum(areas_ha), 6)
    total_quantity = round(sum(totals_qty), 4)
    weighted_mean_rate = (
        round(total_quantity / total_area_ha, 4) if total_area_ha > 0.0 else 0.0
    )

    csv_path = Path(scoped_file(ctx, "prescription_summary.csv"))
    tmp_csv = csv_path.with_name("prescription_summary.tmp.csv")
    csv_fields = [
        "zone_id",
        "product",
        "unit",
        "rate",
        "area_ha",
        "total_quantity",
        "feature_count",
    ]
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(summary_rows)
        tmp_csv.replace(csv_path)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    # 7. Write VRA Shapefile and/or ISOXML into ZIP package.
    out_dir = scoped_dir(ctx, "prescriptions")
    zip_path = out_dir / f"{output_name}.zip"
    tmp_zip = out_dir / f"{output_name}.tmp.zip"

    try:
        with tempfile.TemporaryDirectory(prefix="lynceus_rx_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                if export_fmt in ("both", "vra_shp"):
                    rx_dir = tmp_root / "Rx"
                    rx_dir.mkdir(parents=True, exist_ok=True)
                    shp_path = rx_dir / f"{output_name}.shp"
                    pyogrio.write_dataframe(
                        shp_gdf, str(shp_path), driver="ESRI Shapefile"
                    )
                    for item in sorted(rx_dir.iterdir()):
                        if item.is_file():
                            zf.write(item, arcname=f"Rx/{item.name}")

                if export_fmt in ("both", "isoxml"):
                    xml_path, bin_path = _write_isoxml_package(
                        tmp_root,
                        wgs84_gdf,
                        rates,
                        task_name=task_name,
                        product_name=product_name,
                        unit=unit,
                        grid_resolution_m=grid_res_m,
                        default_rate=default_rate,
                    )
                    zf.write(xml_path, arcname="TASKDATA/TASKDATA.XML")
                    zf.write(bin_path, arcname="TASKDATA/GRD00001.bin")

                zf.write(csv_path, arcname="prescription_summary.csv")
        tmp_zip.replace(zip_path)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

    meta_extra = {
        "source_vector": str(src_path),
        "zip_file": str(zip_path),
        "export_format": export_fmt,
        "product": product_name,
        "unit": unit,
        "rate_field": rate_field,
        "dbf_columns": [c for c in shp_gdf.columns if c != shp_gdf.geometry.name],
        "column_mapping": col_mapping,
        "zone_count": len(summary_rows),
        "feature_count": len(shp_gdf),
        "total_area_ha": total_area_ha,
        "total_quantity": total_quantity,
        "weighted_mean_rate": weighted_mean_rate,
        "crs": "EPSG:4326",
    }
    prov_csv = provenance.build_provenance(ctx, "prescription_summary.csv")
    provenance.write_sidecar(csv_path, prov_csv, meta_extra)
    prov_zip = provenance.build_provenance(ctx, zip_path.name)
    provenance.write_sidecar(zip_path, prov_zip, meta_extra)

    payload: dict = {
        "file": str(csv_path),
        "zip": str(zip_path),
        "kind": "Agricultural Prescription",
        "node": NODE_ID,
        "count": len(summary_rows),
        "total_area_ha": total_area_ha,
        "total_quantity": total_quantity,
        "weighted_mean_rate": weighted_mean_rate,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
