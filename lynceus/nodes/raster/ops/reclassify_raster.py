# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Reclassify Raster (windowed range-table discretization + QML)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.raster.ops.reclassify_raster"
NODE_NAME = "Reclassify Raster"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Transform"

NODE_DESCRIPTION = (
    "<b>Reclassify Raster</b> -- Group Values into Classes<br><br>"
    "Turns continuous raster numbers (elevation, slope, NDVI, or canopy height) "
    "into numbered categories (class IDs) based on value ranges you define, with "
    "matching legend colors ready for QGIS.<br><br>"
    "<b>How it works:</b> Write one rule per line or separate rules with <code>;</code> "
    "as <code>min,max,class_id[,label]</code> (for example <code>0,5,1,Gentle</code>). "
    "Leave <code>min</code> blank for no lower limit or <code>max</code> blank for "
    "no upper limit.<br><br>"
    "<b>Tips:</b> Great for slope hazard classes, vegetation vigor zones, height "
    "tiers, or simple pass/fail masks."
)

INPUTS = (PortType.RASTER,)
OUTPUTS = (PortType.RASTER,)

_RECLASS_BLOCK = 2048

_CLASS_PALETTE = (
    "#2b83ba",
    "#66c2a5",
    "#abdda4",
    "#fdae61",
    "#d7191c",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
    "#1f78b4",
    "#b15928",
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_reclassify_raster",
    "input_ports": ("raster",),
    "output_files": {"raster": "reclassified.tif"},
    "output_port": "raster",
    "output_globs": ("reclassified.tif",),
    "qml": {"reclassified.tif": {"self_styled": True}},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Input band number",
            "description": "1-based band number to reclassify from the input raster.",
            "impact": "Use 1 for single-band rasters, or choose a specific band from a multi-band file.",
            "group": "Input",
        },
        "rules": {
            "type": "str",
            "default": "0,5,1,Low;5,15,2,Moderate;15,30,3,High;30,90,4,Very High",
            "label": "Range rules (min,max,class_id,label)",
            "description": (
                "Rules separated by semicolons or new lines in the form "
                "min,max,class_id[,label]. Leave min or max blank for open bounds."
            ),
            "impact": "Maps each value range to an integer class number and assigns readable legend names in the QGIS style.",
            "group": "Classes",
        },
        "unmatched_policy": {
            "type": "str",
            "default": "nodata",
            "label": "Values outside all rules",
            "options": [
                ("Mark as empty (no data)", "nodata"),
                ("Assign to class 0", "zero"),
            ],
            "option_hints": {
                "nodata": "Hides pixels outside your defined ranges so they remain transparent in maps.",
                "zero": "Collects all unmatched pixels into a single catch-all class 0.",
            },
            "description": "How valid pixels that do not fit any range rule are handled.",
            "impact": "Keep empty to focus only on target ranges, or use class 0 to keep background areas visible.",
            "group": "Classes",
        },
        "nodata_value": {
            "type": "int",
            "default": -9999,
            "minimum": -32768,
            "maximum": 32767,
            "label": "No-data integer value",
            "description": "Integer marker written for empty and unmatched pixels.",
            "impact": "Must not match any class ID used in your rules.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


@dataclass(frozen=True)
class ReclassRule:
    """Single parsed reclassification interval."""

    lo: float
    hi: float
    class_id: int
    label: str


def _parse_bound(token: str, *, default_inf: float, raw_line: str) -> float:
    text = token.strip()
    if not text:
        return default_inf
    lower = text.lower()
    if lower in {"-inf", "-infinity"}:
        return -math.inf
    if lower in {"inf", "+inf", "infinity", "+infinity"}:
        return math.inf
    try:
        val = float(text)
    except ValueError as exc:
        raise RuntimeError(
            f"Reclassify Raster: invalid numeric bound {token!r} in rule {raw_line!r}"
        ) from exc
    if math.isnan(val):
        raise RuntimeError(
            f"Reclassify Raster: NaN bound is not allowed in rule {raw_line!r}"
        )
    return val


def parse_reclassify_rules(raw: str, nodata_value: int) -> list[ReclassRule]:
    """Parse ``min,max,class_id[,label]`` rules separated by ``;`` or newlines."""
    text = str(raw or "").replace("\r\n", "\n").replace(";", "\n")
    rules: list[ReclassRule] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",", 3)]
        if len(parts) < 3:
            raise RuntimeError(
                f"Reclassify Raster: expected 'min,max,class_id[,label]', got {line!r}"
            )
        lo = _parse_bound(parts[0], default_inf=-math.inf, raw_line=line)
        hi = _parse_bound(parts[1], default_inf=math.inf, raw_line=line)
        if lo > hi:
            raise RuntimeError(
                f"Reclassify Raster: min ({lo:g}) > max ({hi:g}) in rule {line!r}"
            )
        try:
            class_id = int(float(parts[2])) if "." in parts[2] and float(parts[2]).is_integer() else int(parts[2])
        except ValueError as exc:
            raise RuntimeError(
                f"Reclassify Raster: class_id {parts[2]!r} must be an integer in rule {line!r}"
            ) from exc
        if class_id == int(nodata_value):
            raise RuntimeError(
                f"Reclassify Raster: class_id {class_id} collides with nodata_value {nodata_value}"
            )
        label = parts[3] if len(parts) > 3 and parts[3] else f"Class {class_id}"
        rules.append(ReclassRule(lo=lo, hi=hi, class_id=class_id, label=label))

    if not rules:
        raise RuntimeError("Reclassify Raster: at least one rule is required")
    return rules


def _build_qml_entries(
    rules: list[ReclassRule], unmatched_policy: str
) -> list[tuple[int, str, str]]:
    seen: set[int] = set()
    entries: list[tuple[int, str, str]] = []
    for rule in rules:
        if rule.class_id in seen:
            continue
        color = _CLASS_PALETTE[len(entries) % len(_CLASS_PALETTE)]
        entries.append((rule.class_id, color, rule.label))
        seen.add(rule.class_id)
    if unmatched_policy == "zero" and 0 not in seen:
        entries.append((0, "#999999", "Unclassified"))
    return entries


def barrier_reclassify_raster(ctx: dict) -> dict:
    """Stream-reclassify a wired raster into discrete integer classes + QML."""
    import numpy as np
    import rasterio
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_discrete_qml
    from lynceus.processing.raster_io import _open_tiled_output, _stamp_provenance_tag

    in_raw = str(ctx.get("raster_path") or ctx.get("in0_path") or "").strip()
    in_path = Path(in_raw) if in_raw else Path(ctx["session_dir"]) / "raster.tif"
    if not in_path.is_file():
        raise RuntimeError("Reclassify Raster requires an input raster wired to Raster")

    band = int(ctx.get("band", 1) or 1)
    nodata = int(ctx.get("nodata_value", -9999))
    unmatched = str(ctx.get("unmatched_policy", "nodata") or "nodata").strip().lower()
    if unmatched not in {"nodata", "zero"}:
        raise RuntimeError(
            f"Reclassify Raster: unknown unmatched_policy {unmatched!r}"
        )
    if unmatched == "zero" and nodata == 0:
        raise RuntimeError(
            "Reclassify Raster: nodata_value cannot be 0 when unmatched_policy is 'zero'"
        )

    rules = parse_reclassify_rules(str(ctx.get("rules", "")), nodata)
    all_vals = [r.class_id for r in rules] + [nodata] + ([0] if unmatched == "zero" else [])
    fits_int16 = min(all_vals) >= -32768 and max(all_vals) <= 32767
    dtype_str = "int16" if fits_int16 else "int32"
    np_dtype = np.int16 if fits_int16 else np.int32

    out_path = Path(scoped_file(ctx, "reclassified.tif"))
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    prov_doc = provenance.build_provenance(ctx, "reclassified.tif")
    warnings: list[str] = []
    written_valid = False

    with rasterio.open(str(in_path)) as src:
        if band < 1 or band > src.count:
            raise RuntimeError(
                f"Reclassify Raster: requested band {band} but raster has {src.count} band(s)"
            )
        src_nodata = src.nodata
        out_w, out_h = int(src.width), int(src.height)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        last_idx = len(rules) - 1

        try:
            with _open_tiled_output(
                tmp_path,
                out_w,
                out_h,
                src.transform,
                src.crs,
                nodata,
                1,
                dtype_str,
            ) as dst:
                _stamp_provenance_tag(dst, prov_doc)
                dst.set_band_description(1, "class")

                for br0 in range(0, out_h, _RECLASS_BLOCK):
                    bh = min(_RECLASS_BLOCK, out_h - br0)
                    for bc0 in range(0, out_w, _RECLASS_BLOCK):
                        bw = min(_RECLASS_BLOCK, out_w - bc0)
                        win = Window(bc0, br0, bw, bh)
                        data = src.read(band, window=win).astype(np.float64)

                        valid = np.isfinite(data)
                        if src_nodata is not None and not (
                            isinstance(src_nodata, float) and math.isnan(src_nodata)
                        ):
                            valid &= data != float(src_nodata)

                        if not valid.any():
                            continue

                        default_valid = 0 if unmatched == "zero" else nodata
                        out_blk = np.full((bh, bw), nodata, dtype=np_dtype)
                        if unmatched == "zero":
                            out_blk[valid] = 0

                        assigned = np.zeros((bh, bw), dtype=bool)
                        for idx, rule in enumerate(rules):
                            lower_ok = True if math.isinf(rule.lo) and rule.lo < 0 else (data >= rule.lo)
                            if math.isinf(rule.hi) and rule.hi > 0:
                                upper_ok = True
                            elif idx == last_idx or rule.lo == rule.hi:
                                upper_ok = data <= rule.hi
                            else:
                                upper_ok = data < rule.hi
                            hit = valid & ~assigned & lower_ok & upper_ok
                            if hit.any():
                                out_blk[hit] = rule.class_id
                                assigned |= hit

                        block_valid = (out_blk != nodata) if default_valid == nodata else valid
                        if not block_valid.any():
                            continue
                        dst.write(out_blk, 1, window=win)
                        written_valid = True

            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    qml_entries = _build_qml_entries(rules, unmatched)
    generate_discrete_qml(str(out_path), qml_entries, "Reclassified")

    if not written_valid:
        warnings.append(
            "Reclassify Raster: no input pixels matched any classification interval (all NODATA)"
        )

    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "source_raster": str(in_path),
            "band": band,
            "rules_count": len(rules),
            "unmatched_policy": unmatched,
        },
    )

    payload: dict = {
        "file": str(out_path),
        "kind": "Reclassified Raster",
        "node": NODE_ID,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
