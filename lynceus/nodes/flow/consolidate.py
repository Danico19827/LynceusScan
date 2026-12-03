# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Consolidate (generic segmented product merger using ``type_var="T"``).

Automatically specializes to the wired upstream data model (Raster/Imagery,
Vector, or Table) and runs in the deferred final consolidation session,
detecting keyed grid tables, vegetation tables, and QML styles from the upstream
segment products' metadata and filenames.
"""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.flow._consolidate_base import (
    _provider_types,
    _segment_files,
    _sidecar_meta,
    consolidate_grid_metrics,
    consolidate_mosaic,
    consolidate_tables,
    consolidate_vectors,
    consolidate_vegetation,
)
from lynceus.nodes.ports import (
    PortDef,
    PortType,
    get_display_name,
    is_subtype,
    lowest_common_supertype,
)

NODE_ID = "lynceus.nodes.flow.consolidate"
NODE_NAME = "Consolidate"
NODE_CATEGORY = "Flow"

NODE_DESCRIPTION = (
    "<b>Consolidate</b> -- Combine Multi-Tile Results into One Output<br><br>"
    "Combines outputs produced across multiple processing tiles (rasters, "
    "imagery, grid metrics, vegetation tables, vector layers, or CSV files) "
    "into a single unified final dataset.<br><br>"
    "<b>How it works:</b> Automatically detects the data type connected from "
    "upstream, waits for every tile to finish processing, and stitches or appends "
    "their pieces seamlessly.<br><br>"
    "<b>Tips:</b> Connect any tiled product into <b>Consolidate</b> when you need "
    "one single GeoTIFF mosaic, GeoPackage layer, or CSV table covering the full "
    "project area."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        accepts=(PortType.RASTER, PortType.VECTOR, PortType.TABLE),
        type_var="T",
    ),
)
OUTPUTS = (PortDef(PortType.DATA, type_var="T"),)

PROCESSING_SPECS = {
    "consolidator": True,
    "consolidate_task": "barrier_consolidate",
    "output_files": {
        "raster": "consolidated_raster.tif",
        "imagery": "consolidated_imagery.tif",
        "vector": "vector.gpkg",
        "table": "consolidated.csv",
        "*": "consolidated_raster.tif",
    },
    "output_globs": (
        "*/consolidated_*",
        "*/vector.gpkg",
        "*/consolidated.csv",
        "*/grid_*.gpkg",
        "*/grid_*.csv",
    ),
    "qml": {
        "consolidated_raster.tif": {"self_styled": True},
        "consolidated_imagery.tif": {"self_styled": True},
        "vector.gpkg": {"self_styled": True},
    },
    "config_schema": {
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "No-data value",
            "description": "Numeric marker written where consolidated raster tiles contain no valid pixels.",
            "impact": "Keep -9999.0 to match standard mosaics and QGIS styling.",
            "group": "Advanced",
            "advanced": True,
        },
        "delimiter": {
            "type": "str",
            "default": ",",
            "label": "CSV column separator",
            "description": "Separator character used when reading and combining tiled CSV tables.",
            "impact": "Use the same separator as upstream CSV outputs (default comma ',').",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _infer_consolidate_input_type(ctx: dict) -> str:
    explicit = str(ctx.get("in0_type") or "").strip()
    if explicit and explicit != PortType.DATA.value:
        return explicit

    iid = str(ctx.get("node_iid") or "")
    by_port = (ctx.get("segment_providers_by_port") or {}).get(iid) or {}
    candidates = [str(pid) for pid, pids in by_port.items() if pids]
    if candidates:
        return lowest_common_supertype(candidates)

    for key in sorted(ctx):
        if key.endswith("_path") and not key.startswith("in") and ctx[key]:
            return key[:-5]

    in0 = str(ctx.get("in0_path") or "")
    suf = Path(in0).suffix.lower()
    if suf in (".tif", ".tiff", ".vrt"):
        return PortType.RASTER.value
    if suf == ".gpkg":
        return PortType.VECTOR.value
    if suf == ".csv":
        return PortType.TABLE.value
    return explicit or PortType.DATA.value


def _resolve_vector_kind(ctx: dict, seg_files: list[str]) -> str:
    """Detect keyed Grid Metrics / Grid Vegetation vs general vector layers."""
    iid = str(ctx.get("node_iid") or "")
    provider_iids = [
        pid for pids in _provider_types(ctx, iid).values() for pid in pids
    ]
    for seg in ctx.get("segment_outputs") or ():
        if not isinstance(seg, dict):
            continue
        for pid in provider_iids:
            payload = seg.get(pid)
            if not isinstance(payload, dict):
                continue
            mod = str(payload.get("node") or "")
            fname = Path(str(payload.get("file") or "")).name.lower()
            if mod in ("lynceus.nodes.lidar.analysis.grid_metrics", "forestry.area_based") or fname in (
                "grid_metrics.gpkg",
                "area_based_metrics.gpkg",
            ):
                return "grid_metrics"
            if mod == "lynceus.nodes.lidar.analysis.grid_vegetation" or fname == "grid_vegetation.gpkg":
                return "grid_vegetation"

    for path in seg_files:
        p = Path(path)
        fname = p.name.lower()
        if fname in ("grid_metrics.gpkg", "area_based_metrics.gpkg"):
            return "grid_metrics"
        if fname == "grid_vegetation.gpkg":
            return "grid_vegetation"
        meta = _sidecar_meta(p)
        node_id = str(meta.get("node_id") or "")
        if node_id in ("lynceus.nodes.lidar.analysis.grid_metrics", "forestry.area_based"):
            return "grid_metrics"
        if node_id == "lynceus.nodes.lidar.analysis.grid_vegetation":
            return "grid_vegetation"
    return "vector"


def barrier_consolidate(ctx: dict) -> dict:
    """Consolidate per-segment products according to the wired input port type."""
    in_type = _infer_consolidate_input_type(ctx)

    if is_subtype(in_type, PortType.RASTER):
        seg_files = _segment_files(ctx, in_type)
        first_seg = Path(seg_files[0]) if seg_files else None
        session_file = (
            "consolidated_imagery.tif"
            if in_type == PortType.IMAGERY.value
            else "consolidated_raster.tif"
        )
        payload = consolidate_mosaic(
            ctx, session_file=session_file, input_type=in_type
        )
        payload["display_name"] = get_display_name(in_type)
        from lynceus.processing.qml_style import style_passthrough_raster

        style_passthrough_raster(
            Path(payload["file"]), in_path=first_seg, in_type=in_type
        )
        return payload

    if is_subtype(in_type, PortType.VECTOR):
        seg_files = _segment_files(ctx, in_type)
        kind = _resolve_vector_kind(ctx, seg_files)
        from lynceus.processing.qml_style import style_vector_file

        if kind == "grid_metrics":
            payload = consolidate_grid_metrics(
                ctx, session_file="vector.gpkg", input_type=in_type
            )
            payload["display_name"] = "Grid Metrics"
            style_vector_file(payload["file"])
            return payload

        if kind == "grid_vegetation":
            payload = consolidate_vegetation(
                ctx, session_file="vector.gpkg", input_type=in_type
            )
            style_vector_file(payload["file"], field="cover")
            return payload

        payload = consolidate_vectors(
            ctx, session_file="vector.gpkg", input_type=in_type
        )
        payload["display_name"] = get_display_name(in_type)
        first_seg = Path(seg_files[0]) if seg_files else None
        copied_qml = False
        if first_seg is not None:
            src_qml = first_seg.with_suffix(".qml")
            if src_qml.is_file():
                try:
                    Path(payload["file"]).with_suffix(".qml").write_bytes(
                        src_qml.read_bytes()
                    )
                    copied_qml = True
                except OSError:
                    pass
        if not copied_qml:
            style_vector_file(payload["file"])
        return payload

    if is_subtype(in_type, PortType.TABLE):
        payload = consolidate_tables(
            ctx, session_file="consolidated.csv", input_type=in_type
        )
        payload["display_name"] = get_display_name(in_type)
        return payload

    raise RuntimeError(
        f"Consolidate: unsupported or unknown input port type {in_type!r}"
    )
