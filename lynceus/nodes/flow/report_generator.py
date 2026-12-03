# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Report Generator (self-contained HTML + Markdown + CSV summary)."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
from pathlib import Path
from typing import Any

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.flow.report_generator"
NODE_NAME = "Report Generator"
NODE_CATEGORY = "Flow"
NODE_SUBCATEGORY = "Export"

NODE_DESCRIPTION = (
    "<b>Report Generator</b> -- Executive HTML &amp; Markdown Deliverable<br><br>"
    "Compiles 1 to 8 connected workflow products (tables, vector layers, rasters, "
    "imagery, or point clouds) into a self-contained <code>report.html</code>, "
    "a clean <code>report.md</code>, and a companion <code>report_summary.csv</code>.<br><br>"
    "<b>How it works:</b> Computes summary KPIs for tables and vector layers, "
    "renders embedded base64 PNG thumbnails for raster layers, and appends an "
    "auditable provenance and operator metadata block.<br><br>"
    "<b>Tips:</b> Extra input ports appear automatically as you connect outputs "
    "(up to 8 inputs per report)."
)

MAX_REPORT_INPUTS = 8

INPUTS = (
    PortDef(PortType.DATA, name="Input 1", required=True, dynamic=True),
)
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_report_generator",
    "output_files": {"table": "report_summary.csv"},
    "output_port": "table",
    "output_globs": (
        "report_summary.csv",
        "report.html",
        "report.md",
    ),
    "memory_factor": 1.5,
    "config_schema": {
        "title": {
            "type": "str",
            "default": "LynceusScan Analysis Report",
            "label": "Report title",
            "description": "Main heading displayed at the top of the HTML and Markdown reports.",
            "impact": "Appears in the report header and executive summary.",
            "group": "Report",
        },
        "subtitle": {
            "type": "str",
            "default": "",
            "label": "Subtitle / Project note",
            "description": "Optional project code, site name, or client label shown under the title.",
            "impact": "Included in both report.html and report.md.",
            "group": "Report",
        },
        "notes": {
            "type": "str",
            "default": "",
            "label": "Executive summary notes",
            "description": "Optional analyst notes rendered in the executive summary section.",
            "impact": "Helps recipients interpret deliverables and methodology.",
            "group": "Report",
        },
        "max_preview_rows": {
            "type": "int",
            "default": 15,
            "minimum": 1,
            "maximum": 200,
            "label": "Max preview rows per table",
            "description": "Maximum number of sample rows shown per table or vector layer.",
            "impact": "Keeps HTML reports compact even when summarizing large tables.",
            "group": "Display",
        },
        "thumbnail_px": {
            "type": "int",
            "default": 360,
            "minimum": 128,
            "maximum": 1024,
            "label": "Raster thumbnail max dimension (px)",
            "description": "Maximum width or height in pixels for embedded PNG raster previews.",
            "impact": "Higher values produce sharper previews with a larger HTML file.",
            "group": "Display",
            "advanced": True,
        },
    },
}

_RASTER_EXTS = frozenset({".tif", ".tiff", ".vrt"})
_VECTOR_EXTS = frozenset({".gpkg", ".geojson", ".json", ".shp", ".fgb"})
_LAS_EXTS = frozenset({".las", ".laz"})
_TABLE_EXTS = frozenset({".csv", ".tsv", ".txt"})


def _collect_inputs(ctx: dict) -> list[tuple[Path, str]]:
    """Collect up to 8 connected inputs as ``[(path, inferred_type), ...]``."""
    found: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    for pos in range(MAX_REPORT_INPUTS):
        raw = ctx.get(f"in{pos}_path")
        if not raw:
            continue
        p = Path(str(raw))
        if p.is_file() and p not in seen:
            seen.add(p)
            itype = str(ctx.get(f"in{pos}_type") or "").strip().lower()
            found.append((p, itype))

    if not found:
        for key, fallback_type in (
            ("data_path", ""),
            ("raster_path", "raster"),
            ("imagery_path", "imagery"),
            ("vector_path", "vector"),
            ("table_path", "table"),
            ("point_cloud_path", "point_cloud"),
        ):
            raw = ctx.get(key)
            if not raw:
                continue
            p = Path(str(raw))
            if p.is_file() and p not in seen:
                seen.add(p)
                found.append((p, fallback_type))

    return found[:MAX_REPORT_INPUTS]


def _classify_input(path: Path, hint: str) -> str:
    suf = path.suffix.lower()
    if suf in _RASTER_EXTS or hint in ("raster", "imagery"):
        return "imagery" if hint == "imagery" else "raster"
    if suf in _LAS_EXTS or hint == "point_cloud":
        return "point_cloud"
    if suf in _VECTOR_EXTS or hint == "vector":
        if suf == ".gpkg":
            try:
                import pyogrio

                layers = pyogrio.list_layers(str(path))
                if any(r[1] not in (None, "", "None") for r in layers):
                    return "vector"
                return "table"
            except Exception:
                return "table"
        return "vector"
    if suf in _TABLE_EXTS or hint == "table":
        return "table"
    return "table"


def _viridis_lut():
    """256x3 uint8 colormap LUT (viridis-inspired, pure NumPy, zero extra deps)."""
    import numpy as np

    stops = np.array(
        [
            [68, 1, 84],
            [59, 82, 139],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, len(stops))
    grid = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.interp(grid, xs, stops[:, ch]), 0, 255).astype(np.uint8)
    return lut


def _raster_thumbnail_b64(ds: Any, max_px: int) -> tuple[str, dict[str, Any]]:
    """Render a decimated PNG thumbnail (base64 data URI) and basic band-1 stats."""
    import numpy as np
    from PIL import Image
    from rasterio.enums import Resampling

    w, h = int(ds.width), int(ds.height)
    scale = min(1.0, float(max_px) / max(1, w, h))
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))

    nodata = ds.nodata
    nodata_is_nan = isinstance(nodata, float) and math.isnan(nodata)

    if ds.count >= 3:
        arr = ds.read([1, 2, 3], out_shape=(3, out_h, out_w), resampling=Resampling.bilinear)
        arr_f = arr.astype(np.float64)
        valid = np.all(np.isfinite(arr_f), axis=0)
        if nodata is not None and not nodata_is_nan:
            valid &= np.any(arr_f != float(nodata), axis=0)
        rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        for ch in range(3):
            band = arr_f[ch]
            vals = band[valid]
            if vals.size:
                lo, hi = np.percentile(vals, [2, 98])
                span = hi - lo if hi > lo else 1.0
                norm = np.clip((band - lo) / span, 0.0, 1.0)
                rgba[:, :, ch] = (norm * 255.0).astype(np.uint8)
        rgba[:, :, 3] = np.where(valid, 255, 0).astype(np.uint8)
        b1_vals = arr_f[0][valid]
    else:
        band = ds.read(1, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype(
            np.float64
        )
        valid = np.isfinite(band)
        if nodata is not None and not nodata_is_nan:
            valid &= band != float(nodata)
        b1_vals = band[valid]
        rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        if b1_vals.size:
            lo, hi = np.percentile(b1_vals, [2, 98])
            span = hi - lo if hi > lo else 1.0
            idx = np.clip(((band - lo) / span) * 255.0, 0, 255).astype(np.uint8)
            lut = _viridis_lut()
            rgba[:, :, :3] = lut[idx]
            rgba[:, :, 3] = np.where(valid, 255, 0).astype(np.uint8)

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    total_px = max(1, out_w * out_h)
    valid_pct = (float(b1_vals.size) / total_px) * 100.0
    stats: dict[str, Any] = {
        "valid_pct": round(valid_pct, 2),
        "min": round(float(np.min(b1_vals)), 4) if b1_vals.size else None,
        "max": round(float(np.max(b1_vals)), 4) if b1_vals.size else None,
        "mean": round(float(np.mean(b1_vals)), 4) if b1_vals.size else None,
        "std": round(float(np.std(b1_vals)), 4) if b1_vals.size else None,
    }
    return f"data:image/png;base64,{encoded}", stats


def _summarize_numeric_series(values: list[float]) -> dict[str, Any]:
    n = len(values)
    total = sum(values)
    mean = total / n
    vmin = min(values)
    vmax = max(values)
    return {
        "count": n,
        "sum": round(total, 4),
        "mean": round(mean, 4),
        "min": round(vmin, 4),
        "max": round(vmax, 4),
    }


def _read_sidecar_provenance(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(".meta.json")
    if not sidecar.is_file():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return data.get("provenance") or {}
    except Exception:
        return {}


def _inspect_raster(path: Path, kind: str, thumbnail_px: int) -> dict[str, Any]:
    import rasterio

    with rasterio.open(str(path)) as ds:
        thumb_uri, stats = _raster_thumbnail_b64(ds, thumbnail_px)
        res_x, res_y = ds.res
        crs_str = str(ds.crs) if ds.crs else "None"
        bounds = ds.bounds
        kpis = {
            "Dimensions": f"{ds.width} x {ds.height} px",
            "Bands": int(ds.count),
            "Pixel size": f"{res_x:.3g} x {res_y:.3g}",
            "CRS": crs_str,
            "Valid pixels": f"{stats['valid_pct']:.1f}%",
            "Band 1 min / mean / max": (
                f"{stats['min']} / {stats['mean']} / {stats['max']}"
                if stats["mean"] is not None
                else "N/A"
            ),
            "Band 1 std": stats["std"] if stats["std"] is not None else "N/A",
            "Bounds": f"[{bounds.left:.2f}, {bounds.bottom:.2f}, {bounds.right:.2f}, {bounds.top:.2f}]",
        }
        return {
            "name": path.name,
            "file": str(path),
            "data_type": kind,
            "size_bytes": path.stat().st_size,
            "crs": crs_str,
            "count": int(ds.width * ds.height),
            "kpis": kpis,
            "metric_summary": (
                f"{ds.width}x{ds.height}x{ds.count}b; mean={stats['mean']}; valid={stats['valid_pct']}%"
            ),
            "thumbnail": thumb_uri,
            "headers": [],
            "preview_rows": [],
            "numeric_summary": {},
            "source_provenance": _read_sidecar_provenance(path),
        }


def _inspect_vector(path: Path, max_preview_rows: int) -> dict[str, Any]:
    import pyogrio

    layers = pyogrio.list_layers(str(path))
    geom_layers = [str(r[0]) for r in layers if r[1] not in (None, "", "None")]
    layer = geom_layers[0] if geom_layers else (str(layers[0][0]) if layers else None)
    gdf = pyogrio.read_dataframe(str(path), layer=layer)
    geom_col = gdf.geometry.name
    crs_str = str(gdf.crs) if gdf.crs else "None"
    n_feat = len(gdf)
    geom_types = sorted({str(g.geom_type) for g in gdf.geometry if g is not None and not g.is_empty})

    attr_cols = [c for c in gdf.columns if c != geom_col]
    numeric_summary: dict[str, dict[str, Any]] = {}
    for col in attr_cols:
        nums: list[float] = []
        for v in gdf[col].tolist():
            if v is None or isinstance(v, bool):
                continue
            try:
                fv = float(v)
                if math.isfinite(fv):
                    nums.append(fv)
            except (ValueError, TypeError):
                continue
        if nums:
            numeric_summary[col] = _summarize_numeric_series(nums)

    preview_rows: list[list[str]] = []
    for _, row in gdf[attr_cols].head(max_preview_rows).iterrows():
        preview_rows.append(["" if row[c] is None else str(row[c]) for c in attr_cols])

    kpis: dict[str, Any] = {
        "Features": n_feat,
        "Geometry types": ", ".join(geom_types) or "Empty",
        "CRS": crs_str,
        "Attribute columns": len(attr_cols),
    }
    if n_feat > 0:
        b = gdf.total_bounds
        kpis["Bounds"] = f"[{b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}, {b[3]:.2f}]"
        if any("Polygon" in gt for gt in geom_types):
            if gdf.crs is not None and gdf.crs.is_geographic:
                from pyproj import Geod

                geod = Geod(ellps="WGS84")
                total_area_m2 = sum(
                    abs(float(geod.geometry_area_perimeter(g)[0]))
                    for g in gdf.geometry
                    if g is not None and not g.is_empty
                )
            else:
                total_area_m2 = float(gdf.geometry.area.sum())
            kpis["Total area (ha)"] = round(total_area_m2 / 10_000.0, 4)

    return {
        "name": path.name,
        "file": str(path),
        "data_type": "vector",
        "size_bytes": path.stat().st_size,
        "crs": crs_str,
        "count": n_feat,
        "kpis": kpis,
        "metric_summary": f"{n_feat} features ({', '.join(geom_types) or 'empty'}); {len(attr_cols)} cols",
        "thumbnail": None,
        "headers": attr_cols,
        "preview_rows": preview_rows,
        "numeric_summary": numeric_summary,
        "source_provenance": _read_sidecar_provenance(path),
    }


def _inspect_table(path: Path, max_preview_rows: int) -> dict[str, Any]:
    from lynceus.processing.tabular_io import iter_table_rows, table_headers_fast

    headers = table_headers_fast(path)
    row_count = 0
    preview_rows: list[list[str]] = []
    # Online stats per column for bounded memory.
    num_cnt: dict[str, int] = {h: 0 for h in headers}
    num_sum: dict[str, float] = {h: 0.0 for h in headers}
    num_min: dict[str, float] = {}
    num_max: dict[str, float] = {}

    for row in iter_table_rows(path):
        row_count += 1
        if len(preview_rows) < max_preview_rows:
            preview_rows.append(["" if row.get(h) is None else str(row.get(h, "")) for h in headers])
        for h in headers:
            raw = row.get(h)
            if raw is None:
                continue
            text = str(raw).strip()
            if not text:
                continue
            try:
                fv = float(text)
            except ValueError:
                continue
            if not math.isfinite(fv):
                continue
            num_cnt[h] += 1
            num_sum[h] += fv
            num_min[h] = fv if h not in num_min else min(num_min[h], fv)
            num_max[h] = fv if h not in num_max else max(num_max[h], fv)

    numeric_summary: dict[str, dict[str, Any]] = {}
    for h in headers:
        n = num_cnt[h]
        if n > 0:
            numeric_summary[h] = {
                "count": n,
                "sum": round(num_sum[h], 4),
                "mean": round(num_sum[h] / n, 4),
                "min": round(num_min[h], 4),
                "max": round(num_max[h], 4),
            }

    kpis = {
        "Rows": row_count,
        "Columns": len(headers),
        "Numeric columns": len(numeric_summary),
    }
    return {
        "name": path.name,
        "file": str(path),
        "data_type": "table",
        "size_bytes": path.stat().st_size,
        "crs": "",
        "count": row_count,
        "kpis": kpis,
        "metric_summary": f"{row_count} rows x {len(headers)} cols",
        "thumbnail": None,
        "headers": headers,
        "preview_rows": preview_rows,
        "numeric_summary": numeric_summary,
        "source_provenance": _read_sidecar_provenance(path),
    }


def _inspect_point_cloud(path: Path) -> dict[str, Any]:
    import laspy

    with laspy.open(str(path)) as reader:
        hdr = reader.header
        n_pts = int(hdr.point_count)
        try:
            crs = hdr.parse_crs()
            crs_str = str(crs) if crs else "None"
        except Exception:
            crs_str = "None"
        kpis = {
            "Points": f"{n_pts:,}",
            "CRS": crs_str,
            "LAS version": f"{hdr.version.major}.{hdr.version.minor} (fmt {hdr.point_format.id})",
            "X range": f"[{hdr.mins[0]:.2f}, {hdr.maxs[0]:.2f}]",
            "Y range": f"[{hdr.mins[1]:.2f}, {hdr.maxs[1]:.2f}]",
            "Z range": f"[{hdr.mins[2]:.2f}, {hdr.maxs[2]:.2f}]",
        }
        return {
            "name": path.name,
            "file": str(path),
            "data_type": "point_cloud",
            "size_bytes": path.stat().st_size,
            "crs": crs_str,
            "count": n_pts,
            "kpis": kpis,
            "metric_summary": f"{n_pts:,} points; Z=[{hdr.mins[2]:.2f}, {hdr.maxs[2]:.2f}]",
            "thumbnail": None,
            "headers": [],
            "preview_rows": [],
            "numeric_summary": {},
            "source_provenance": _read_sidecar_provenance(path),
        }


def _render_markdown(
    title: str,
    subtitle: str,
    notes: str,
    items: list[dict[str, Any]],
    prov_doc: dict[str, Any],
) -> str:
    lines: list[str] = [f"# {title}", ""]
    if subtitle:
        lines.extend([f"*{subtitle}*", ""])

    lines.extend([
        "## Executive Summary",
        "",
        f"- **Products analyzed:** {len(items)}",
        f"- **Generated at:** {prov_doc.get('generated_at', '')}",
        f"- **System:** {prov_doc.get('system', 'LynceusScan')} {prov_doc.get('system_version', '')}",
    ])
    operator = prov_doc.get("operator") or {}
    if operator.get("name") or operator.get("org"):
        op_label = " / ".join(p for p in (operator.get("name"), operator.get("org")) if p)
        lines.append(f"- **Operator:** {op_label}")
    if notes:
        lines.extend(["", notes])
    lines.append("")

    # Overview table
    lines.extend([
        "| # | Product | Type | Count | Summary |",
        "| - | ------- | ---- | ----- | ------- |",
    ])
    for idx, item in enumerate(items, start=1):
        lines.append(
            f"| {idx} | {item['name']} | {item['data_type']} | {item['count']} | {item['metric_summary']} |"
        )
    lines.append("")

    for idx, item in enumerate(items, start=1):
        lines.extend([f"## {idx}. {item['name']} ({item['data_type']})", ""])
        for k, v in item["kpis"].items():
            lines.append(f"- **{k}:** {v}")
        lines.append("")

        if item["numeric_summary"]:
            lines.extend([
                "### Numeric Column KPIs",
                "",
                "| Column | Count | Sum | Mean | Min | Max |",
                "| ------ | ----- | --- | ---- | --- | --- |",
            ])
            for col, s in item["numeric_summary"].items():
                lines.append(
                    f"| {col} | {s['count']} | {s['sum']} | {s['mean']} | {s['min']} | {s['max']} |"
                )
            lines.append("")

        if item["headers"] and item["preview_rows"]:
            lines.append("### Data Preview")
            lines.append("")
            lines.append("| " + " | ".join(item["headers"]) + " |")
            lines.append("| " + " | ".join(["---"] * len(item["headers"])) + " |")
            for r in item["preview_rows"]:
                safe = [str(c).replace("|", "\\|").replace("\n", " ") for c in r]
                lines.append("| " + " | ".join(safe) + " |")
            lines.append("")

    lines.extend([
        "## Provenance & Audit Trail",
        "",
        f"- **Schema:** `{prov_doc.get('schema', '')}` v{prov_doc.get('schema_version', '')}",
        f"- **System:** {prov_doc.get('system', '')} {prov_doc.get('system_version', '')} ({prov_doc.get('license', '')})",
        f"- **Generated at:** {prov_doc.get('generated_at', '')}",
    ])
    if operator.get("name") or operator.get("org"):
        lines.append(f"- **Operator Name:** {operator.get('name', '')}")
        lines.append(f"- **Organization:** {operator.get('org', '')}")
    node_info = prov_doc.get("node") or {}
    if node_info.get("fingerprint"):
        lines.append(f"- **Fingerprint:** `{node_info['fingerprint']}`")
    session_info = prov_doc.get("session") or {}
    if session_info.get("root"):
        lines.append(f"- **Session:** `{session_info['root']}`")
    if prov_doc.get("disclaimer"):
        lines.extend(["", f"> {prov_doc['disclaimer']}"])
    lines.append("")
    return "\n".join(lines)


def _render_html(
    title: str,
    subtitle: str,
    notes: str,
    items: list[dict[str, Any]],
    prov_doc: dict[str, Any],
) -> str:
    esc = html.escape
    operator = prov_doc.get("operator") or {}
    op_str = " · ".join(p for p in (operator.get("name"), operator.get("org")) if p)

    type_counts: dict[str, int] = {}
    for it in items:
        t = it["data_type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    kpi_cards_html = [
        f"<div class='card'><div class='kpi-val'>{len(items)}</div><div class='kpi-lbl'>Products</div></div>",
        f"<div class='card'><div class='kpi-val'>{type_counts.get('raster', 0) + type_counts.get('imagery', 0)}</div><div class='kpi-lbl'>Rasters</div></div>",
        f"<div class='card'><div class='kpi-val'>{type_counts.get('vector', 0)}</div><div class='kpi-lbl'>Vectors</div></div>",
        f"<div class='card'><div class='kpi-val'>{type_counts.get('table', 0)}</div><div class='kpi-lbl'>Tables</div></div>",
    ]

    sections: list[str] = []
    for idx, item in enumerate(items, start=1):
        kpi_rows = "".join(
            f"<tr><th>{esc(str(k))}</th><td>{esc(str(v))}</td></tr>"
            for k, v in item["kpis"].items()
        )
        thumb_html = (
            f"<div class='thumb-wrap'><img src='{item['thumbnail']}' alt='{esc(item['name'])}' /></div>"
            if item.get("thumbnail")
            else ""
        )
        num_html = ""
        if item["numeric_summary"]:
            nrows = "".join(
                "<tr>"
                f"<td>{esc(col)}</td><td>{s['count']}</td><td>{s['sum']}</td>"
                f"<td>{s['mean']}</td><td>{s['min']}</td><td>{s['max']}</td>"
                "</tr>"
                for col, s in item["numeric_summary"].items()
            )
            num_html = (
                "<h3>Numeric Column KPIs</h3>"
                "<div class='table-scroll'><table>"
                "<thead><tr><th>Column</th><th>Count</th><th>Sum</th><th>Mean</th><th>Min</th><th>Max</th></tr></thead>"
                f"<tbody>{nrows}</tbody></table></div>"
            )
        prev_html = ""
        if item["headers"] and item["preview_rows"]:
            ths = "".join(f"<th>{esc(h)}</th>" for h in item["headers"])
            trs = "".join(
                "<tr>" + "".join(f"<td>{esc(str(c))}</td>" for c in r) + "</tr>"
                for r in item["preview_rows"]
            )
            prev_html = (
                "<h3>Data Preview</h3>"
                f"<div class='table-scroll'><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>"
            )
        sections.append(
            "<section class='panel'>"
            f"<h2>{idx}. {esc(item['name'])} <span class='badge'>{esc(item['data_type'].upper())}</span></h2>"
            "<div class='grid-2'>"
            f"<div><table class='kv'>{kpi_rows}</table></div>"
            f"{thumb_html}"
            "</div>"
            f"{num_html}{prev_html}"
            "</section>"
        )

    node_info = prov_doc.get("node") or {}
    session_info = prov_doc.get("session") or {}
    prov_rows = [
        ("System", f"{prov_doc.get('system', 'LynceusScan')} {prov_doc.get('system_version', '')}"),
        ("License", str(prov_doc.get("license", ""))),
        ("Generated at", str(prov_doc.get("generated_at", ""))),
        ("Session", str(session_info.get("root", ""))),
        ("Node", str(node_info.get("node_id", NODE_ID))),
        ("Fingerprint", str(node_info.get("fingerprint", ""))),
    ]
    if op_str:
        prov_rows.insert(0, ("Operator", op_str))
    prov_table = "".join(
        f"<tr><th>{esc(k)}</th><td><code>{esc(v)}</code></td></tr>"
        for k, v in prov_rows
        if v
    )

    subtitle_html = f"<p class='subtitle'>{esc(subtitle)}</p>" if subtitle else ""
    notes_html = f"<p class='notes'>{esc(notes)}</p>" if notes else ""
    disclaimer_html = (
        f"<p class='disclaimer'>{esc(str(prov_doc.get('disclaimer', '')))}</p>"
        if prov_doc.get("disclaimer")
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{esc(title)}</title>
<style>
  :root {{ --bg:#f8fafc; --fg:#0f172a; --muted:#475569; --card:#ffffff; --border:#cbd5e1; --accent:#0f766e; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--fg); margin:0; padding:24px; line-height:1.5; }}
  .container {{ max-width:1100px; margin:0 auto; }}
  header {{ border-bottom:2px solid var(--accent); padding-bottom:12px; margin-bottom:20px; }}
  h1 {{ margin:0 0 4px; font-size:1.75rem; }}
  .subtitle {{ margin:0; color:var(--muted); font-size:1rem; }}
  .notes {{ background:#f0fdfa; border-left:4px solid var(--accent); padding:10px 14px; border-radius:4px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin:16px 0 24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px; text-align:center; }}
  .kpi-val {{ font-size:1.6rem; font-weight:700; color:var(--accent); }}
  .kpi-lbl {{ font-size:0.82rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:18px; margin-bottom:18px; }}
  h2 {{ margin:0 0 12px; font-size:1.2rem; display:flex; align-items:center; gap:8px; }}
  h3 {{ margin:14px 0 8px; font-size:0.98rem; color:var(--muted); }}
  .badge {{ font-size:0.7rem; background:#e2e8f0; color:#334155; padding:2px 8px; border-radius:999px; }}
  .grid-2 {{ display:grid; grid-template-columns:1fr auto; gap:16px; align-items:start; }}
  .thumb-wrap img {{ max-width:360px; max-height:260px; border:1px solid var(--border); border-radius:6px; background:#e2e8f0; }}
  .table-scroll {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
  th, td {{ border:1px solid var(--border); padding:6px 10px; text-align:left; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  table.kv th {{ width:200px; }}
  footer {{ margin-top:24px; }}
  .disclaimer {{ font-size:0.78rem; color:var(--muted); margin-top:10px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{esc(title)}</h1>
    {subtitle_html}
  </header>
  {notes_html}
  <div class="kpi-grid">{''.join(kpi_cards_html)}</div>
  {''.join(sections)}
  <footer class="panel">
    <h2>Provenance &amp; Audit Trail</h2>
    <table class="kv">{prov_table}</table>
    {disclaimer_html}
  </footer>
</div>
</body>
</html>
"""


def barrier_report_generator(ctx: dict) -> dict:
    """Compile connected inputs into report.html, report.md, and report_summary.csv."""
    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    inputs = _collect_inputs(ctx)
    if not inputs:
        raise RuntimeError(
            "Report Generator requires at least one connected product input"
        )

    title = str(ctx.get("title") or "LynceusScan Analysis Report").strip()
    subtitle = str(ctx.get("subtitle") or "").strip()
    notes = str(ctx.get("notes") or "").strip()
    max_preview_rows = max(1, int(ctx.get("max_preview_rows", 15) or 15))
    thumbnail_px = max(64, int(ctx.get("thumbnail_px", 360) or 360))

    items: list[dict[str, Any]] = []
    for path, hint in inputs:
        kind = _classify_input(path, hint)
        if kind in ("raster", "imagery"):
            items.append(_inspect_raster(path, kind, thumbnail_px))
        elif kind == "vector":
            items.append(_inspect_vector(path, max_preview_rows))
        elif kind == "point_cloud":
            items.append(_inspect_point_cloud(path))
        else:
            items.append(_inspect_table(path, max_preview_rows))

    html_path = Path(scoped_file(ctx, "report.html"))
    md_path = Path(scoped_file(ctx, "report.md"))
    csv_path = Path(scoped_file(ctx, "report_summary.csv"))

    prov_doc = provenance.build_provenance(ctx, html_path.name)

    html_text = _render_html(title, subtitle, notes, items, prov_doc)
    md_text = _render_markdown(title, subtitle, notes, items, prov_doc)

    # Atomic writes.
    for target, text in ((html_path, html_text), (md_path, md_text)):
        tmp = target.with_name(target.name + ".tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "input_index",
                "name",
                "data_type",
                "file",
                "crs",
                "count",
                "metric_summary",
                "size_bytes",
            ])
            for idx, item in enumerate(items, start=1):
                writer.writerow([
                    idx,
                    item["name"],
                    item["data_type"],
                    item["file"],
                    item["crs"],
                    item["count"],
                    item["metric_summary"],
                    item["size_bytes"],
                ])
        tmp_csv.replace(csv_path)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    provenance.write_sidecar(
        csv_path,
        prov_doc,
        {
            "report_html": str(html_path),
            "report_md": str(md_path),
            "inputs_count": len(items),
        },
    )

    return {
        "file": str(csv_path),
        "html": str(html_path),
        "markdown": str(md_path),
        "file_2": str(html_path),
        "file_3": str(md_path),
        "kind": "Report",
        "node": NODE_ID,
        "count": len(items),
    }
