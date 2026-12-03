# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Land Cover Transition Matrix (windowed T1 -> T2 change map + CSV)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.transition_matrix"
NODE_NAME = "Land Cover Transition Matrix"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Land Cover Transition Matrix</b> -- Multi-Date Class Change Analysis<br><br>"
    "Compares two categorical rasters from different dates (<code>T1</code> and "
    "<code>T2</code>) pixel by pixel, outputting both a coded transition map "
    "(<code>T1 * multiplier + T2</code>) and a CSV transition matrix in pixels, "
    "hectares, and percentages.<br><br>"
    "<b>How it works:</b> Aligns <code>T2</code> onto <code>T1</code>'s grid "
    "with Nearest Neighbor resampling when grids differ, streaming in 2048x2048 "
    "windows so large regional land-cover maps stay bounded in RAM.<br><br>"
    "<b>Tips:</b> Keep <b>Multiplier</b> above your largest class ID (e.g. "
    "<code>100</code> for class IDs 0-99) so transition codes remain uniquely "
    "readable (e.g. class <code>1</code> to <code>3</code> = code <code>103</code>)."
)

_TRANS_BLOCK = 2048

_PALETTE = (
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

INPUTS = (
    PortDef(PortType.RASTER, name="Raster T1 (Before)"),
    PortDef(PortType.RASTER, name="Raster T2 (After)"),
)
OUTPUTS = (PortType.RASTER, PortType.TABLE)

PROCESSING_SPECS = {
    "barrier_task": "barrier_transition_matrix",
    "input_ports": ("raster", "raster"),
    "output_ports": ("raster", "table"),
    "output_files": {
        "raster": "transition_map.tif",
        "table": "transition_matrix.csv",
    },
    "output_port": "raster",
    "output_globs": ("transition_map.tif", "transition_matrix.csv"),
    "qml": {"transition_map.tif": {"self_styled": True}},
    "memory_factor": 2.0,
    "merge_copies": 2.0,
    "merge_cell_bytes": 4,
    "config_schema": {
        "band_t1": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band from Raster T1",
            "description": "1-based band index containing T1 land-cover class IDs.",
            "impact": "Use 1 for single-band classified rasters.",
            "group": "Input",
        },
        "band_t2": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band from Raster T2",
            "description": "1-based band index containing T2 land-cover class IDs.",
            "impact": "Use 1 for single-band classified rasters.",
            "group": "Input",
        },
        "multiplier": {
            "type": "int",
            "default": 100,
            "minimum": 10,
            "maximum": 100000,
            "label": "Transition code multiplier",
            "description": "Factor M in the output raster code T1 * M + T2.",
            "impact": "Choose M greater than max class ID (e.g. 100 for classes 0..99, 1000 for 0..999).",
            "group": "Transition",
        },
        "include_unchanged": {
            "type": "bool",
            "default": True,
            "label": "Include unchanged classes in CSV",
            "description": "Include diagonal rows where from_class == to_class in the transition matrix table.",
            "impact": "Keep enabled for complete accounting (pct_of_from sums to 100%).",
            "group": "Output",
        },
        "nodata_value": {
            "type": "int",
            "default": -9999,
            "minimum": -2147483648,
            "maximum": 2147483647,
            "label": "No-data integer value",
            "description": "Integer marker written where either T1 or T2 has no valid data.",
            "impact": "Keep -9999 for standard GIS compatibility.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _same_grid(src_a, src_b) -> bool:
    if int(src_a.width) != int(src_b.width) or int(src_a.height) != int(src_b.height):
        return False
    if src_a.crs != src_b.crs:
        return False
    return bool(src_a.transform.almost_equals(src_b.transform, precision=1e-6))


def _valid_mask(arr, src_nodata):
    import numpy as np

    is_f = np.issubdtype(arr.dtype, np.floating)
    mask = np.isfinite(arr) if is_f else np.ones(arr.shape, dtype=bool)
    if src_nodata is not None and not (
        isinstance(src_nodata, float) and math.isnan(src_nodata)
    ):
        mask &= arr != src_nodata
    return mask


def barrier_transition_matrix(ctx: dict) -> dict:
    """Stream-compute T1 -> T2 transition raster and CSV transition matrix."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_discrete_qml
    from lynceus.processing.raster_io import _open_tiled_output, _stamp_provenance_tag

    t1_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    t2_raw = str(ctx.get("in1_path") or "").strip()
    if not t1_raw or not t2_raw:
        raise RuntimeError(
            "Land Cover Transition Matrix requires two wired rasters (Raster T1 and Raster T2)"
        )
    t1_path = Path(t1_raw)
    t2_path = Path(t2_raw)
    if not t1_path.is_file() or not t2_path.is_file():
        raise RuntimeError(
            "Land Cover Transition Matrix requires valid files for both Raster T1 and Raster T2"
        )

    band_t1 = int(ctx.get("band_t1", 1) or 1)
    band_t2 = int(ctx.get("band_t2", 1) or 1)
    multiplier = int(ctx.get("multiplier", 100) or 100)
    if multiplier < 1:
        raise RuntimeError("Land Cover Transition Matrix: multiplier must be >= 1")
    include_unchanged = bool(ctx.get("include_unchanged", True))
    nodata = int(ctx.get("nodata_value", -9999) if ctx.get("nodata_value") is not None else -9999)

    out_tif = Path(scoped_file(ctx, "transition_map.tif"))
    out_csv = Path(scoped_file(ctx, "transition_matrix.csv"))
    tmp_tif = out_tif.with_name(out_tif.name + ".tmp")
    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    prov_tif = provenance.build_provenance(ctx, "transition_map.tif")
    prov_csv = provenance.build_provenance(ctx, "transition_matrix.csv")

    warnings: list[str] = []
    pair_counts: dict[tuple[int, int], int] = {}
    pixel_area = 0.0

    with rasterio.open(str(t1_path)) as src1, rasterio.open(str(t2_path)) as src2:
        if band_t1 < 1 or band_t1 > src1.count:
            raise RuntimeError(
                f"Land Cover Transition Matrix: Raster T1 has {src1.count} band(s), requested {band_t1}"
            )
        if band_t2 < 1 or band_t2 > src2.count:
            raise RuntimeError(
                f"Land Cover Transition Matrix: Raster T2 has {src2.count} band(s), requested {band_t2}"
            )
        if (src1.crs is None) != (src2.crs is None):
            raise RuntimeError(
                "Land Cover Transition Matrix: one raster has a CRS while the other has none"
            )
        if src1.crs is not None and src1.crs.is_geographic:
            warnings.append(
                "Land Cover Transition Matrix: Raster T1 uses a geographic CRS (degrees); area_ha is computed from degree-squared pixel area."
            )

        tr = src1.transform
        pixel_area = abs(float(tr.a) * float(tr.e) - float(tr.b) * float(tr.d))
        out_w, out_h = int(src1.width), int(src1.height)
        exact = _same_grid(src1, src2)

        vrt_ctx = (
            None
            if exact
            else WarpedVRT(
                src2,
                crs=src1.crs,
                transform=tr,
                width=out_w,
                height=out_h,
                resampling=Resampling.nearest,
                dtype="float64",
                src_nodata=src2.nodata,
                nodata=np.nan,
            )
        )

        out_tif.parent.mkdir(parents=True, exist_ok=True)
        try:
            reader2 = vrt_ctx if vrt_ctx is not None else src2
            nd2_cmp = None if vrt_ctx is not None else src2.nodata

            with _open_tiled_output(
                tmp_tif,
                out_w,
                out_h,
                tr,
                src1.crs,
                nodata,
                1,
                "int32",
            ) as dst:
                _stamp_provenance_tag(dst, prov_tif)
                dst.set_band_description(1, "transition_code")

                for r0 in range(0, out_h, _TRANS_BLOCK):
                    bh = min(_TRANS_BLOCK, out_h - r0)
                    for c0 in range(0, out_w, _TRANS_BLOCK):
                        bw = min(_TRANS_BLOCK, out_w - c0)
                        win = Window(c0, r0, bw, bh)

                        b1 = src1.read(band_t1, window=win)
                        v1 = _valid_mask(b1, src1.nodata)
                        if not v1.any():
                            continue

                        b2 = reader2.read(band_t2, window=win)
                        v2 = _valid_mask(b2, nd2_cmp)
                        both = v1 & v2
                        if not both.any():
                            continue

                        c1 = (
                            np.rint(b1[both]).astype(np.int64)
                            if np.issubdtype(b1.dtype, np.floating)
                            else b1[both].astype(np.int64)
                        )
                        c2 = (
                            np.rint(b2[both]).astype(np.int64)
                            if np.issubdtype(b2.dtype, np.floating)
                            else b2[both].astype(np.int64)
                        )
                        codes = c1 * multiplier + c2

                        out_blk = np.full((bh, bw), nodata, dtype=np.int32)
                        out_blk[both] = codes.astype(np.int32)
                        dst.write(out_blk, 1, window=win)

                        stacked = np.column_stack((c1, c2))
                        uniq_pairs, counts = np.unique(stacked, axis=0, return_counts=True)
                        for pair, cnt in zip(uniq_pairs.tolist(), counts.tolist(), strict=True):
                            key = (int(pair[0]), int(pair[1]))
                            pair_counts[key] = pair_counts.get(key, 0) + int(cnt)

            tmp_tif.replace(out_tif)
        finally:
            if vrt_ctx is not None:
                vrt_ctx.close()
            if tmp_tif.exists():
                tmp_tif.unlink(missing_ok=True)

    total_pixels = sum(pair_counts.values())
    if total_pixels == 0:
        warnings.append(
            "Land Cover Transition Matrix: no overlapping valid pixels between T1 and T2 (all NODATA)"
        )

    from_totals: dict[int, int] = {}
    for (fc, _tc), cnt in pair_counts.items():
        from_totals[fc] = from_totals.get(fc, 0) + cnt

    sorted_pairs = sorted(pair_counts.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    if sorted_pairs:
        qml_entries = [
            (
                fc * multiplier + tc,
                _PALETTE[idx % len(_PALETTE)],
                f"{fc} -> {tc}",
            )
            for idx, ((fc, tc), _cnt) in enumerate(sorted_pairs[:64])
        ]
        generate_discrete_qml(str(out_tif), qml_entries, "Land Cover Transitions")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "from_class",
                    "to_class",
                    "transition_code",
                    "changed",
                    "pixels",
                    "area_m2",
                    "area_ha",
                    "pct_of_total",
                    "pct_of_from",
                ]
            )
            for (fc, tc), cnt in sorted_pairs:
                if not include_unchanged and fc == tc:
                    continue
                area_m2 = cnt * pixel_area
                area_ha = area_m2 / 10_000.0
                pct_total = (100.0 * cnt / total_pixels) if total_pixels > 0 else 0.0
                ftot = from_totals.get(fc, 0)
                pct_from = (100.0 * cnt / ftot) if ftot > 0 else 0.0
                writer.writerow(
                    [
                        fc,
                        tc,
                        fc * multiplier + tc,
                        0 if fc == tc else 1,
                        cnt,
                        f"{area_m2:.4f}",
                        f"{area_ha:.6f}",
                        f"{pct_total:.4f}",
                        f"{pct_from:.4f}",
                    ]
                )
        tmp_csv.replace(out_csv)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    meta_extra = {
        "raster_t1": str(t1_path),
        "raster_t2": str(t2_path),
        "multiplier": multiplier,
        "total_pixels": total_pixels,
        "transitions": len(pair_counts),
    }
    provenance.write_sidecar(out_tif, prov_tif, meta_extra)
    provenance.write_sidecar(out_csv, prov_csv, meta_extra)

    payload: dict = {
        "file": str(out_tif),
        "csv": str(out_csv),
        "kind": "Land Cover Transition Matrix",
        "node": NODE_ID,
        "transitions": len(pair_counts),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
