# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- consolidate processed point-cloud tiles into one LAZ product."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.output.export_point_cloud"
NODE_NAME = "Export Point Cloud"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Export"

NODE_DESCRIPTION = (
    "<b>Export Point Cloud</b> -- Save Consolidated LAZ<br><br>"
    "Saves the point cloud coming from any stage of your workflow (raw, "
    "cleaned, classified, or normalized) into a single merged LAZ file.<br><br>"
    "<b>How it works:</b> Trims the temporary overlap borders added during "
    "loading so no duplicate points appear along internal boundaries, then "
    "writes one compressed LAZ file that you can open directly in QGIS, "
    "CloudCompare, or the built-in 3D viewer.<br><br>"
    "<b>Tips:</b> You can attach several export nodes to different branches "
    "of your workflow and give each one a distinct <i>Export label</i> (such "
    "as Cleaned or Classified) so output filenames stay clear."
)

INPUTS = (PortType.POINT_CLOUD,)
# Terminal sink: the engine feeds barrier sources only from tile_task /
# triggers_tiling providers, so an output port here would invite dead-end
# connections (downstream would silently re-read upstream tiles).
OUTPUTS = ()

PROCESSING_SPECS = {
    "barrier_task": "barrier_export_point_cloud",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "point_cloud_export": True,
    "output_globs": (
        "point_cloud_exports/*/point_cloud_consolidated.laz",
        "point_cloud_exports/*/point_cloud_consolidated.las",
        "point_cloud_exports/*/point_cloud_consolidated.xyz",
        "point_cloud_consolidated*.laz",
        "point_cloud_consolidated*.las",
        "point_cloud_consolidated*.xyz",
    ),
    "config_schema": {
        "export_format": {
            "type": "str",
            "default": "laz",
            "label": "Output format",
            "options": [
                ("Compressed LAZ (.laz)", "laz"),
                ("Uncompressed LAS (.las)", "las"),
                ("ASCII XYZ (.xyz)", "xyz"),
            ],
            "option_hints": {
                "laz": "Losslessly compressed LAS (default) -- smallest files and directly readable by QGIS, CloudCompare, and PDAL.",
                "las": "Uncompressed binary LAS -- faster to read in legacy CAD/GIS tools at the expense of larger file size.",
                "xyz": "Plain-text delimited ASCII coordinates (X Y Z and optional attributes) for surveying, Civil 3D, and custom scripts.",
            },
            "description": "File format written for the consolidated point cloud.",
            "impact": "Keep LAZ for compact storage; choose LAS for tools lacking LAZ support or XYZ for text-based surveying workflows.",
            "group": "Output",
        },
        "stage_name": {
            "type": "str",
            "default": "",
            "label": "Export label",
            "description": "Optional name used to identify this exported point cloud in the outputs panel.",
            "impact": "Helpful when exporting at multiple stages (for example Raw, Denoised, or Ground Classified). Leave empty for the default filename.",
            "group": "Output",
        },
        "crop_buffer": {
            "type": "bool",
            "default": True,
            "label": "Remove block overlap margins",
            "description": "Keeps only the core area of each processing block when writing the final LAZ.",
            "impact": "Prevents duplicate points along block edges. Keep enabled for standard exports; disable only if a specialized tool needs the raw overlap margins.",
            "group": "Output",
            "advanced": True,
        },
        "xyz_delimiter": {
            "type": "str",
            "default": " ",
            "label": "XYZ delimiter",
            "options": [
                ("Space", " "),
                ("Comma (,)", ","),
                ("Tab", "\t"),
                ("Semicolon (;)", ";"),
            ],
            "description": "Column separator written between values in ASCII XYZ exports.",
            "impact": "Space is standard for surveying XYZ; comma or semicolon integrates cleanly with spreadsheets.",
            "group": "ASCII XYZ",
            "visible_when": {"export_format": "xyz"},
        },
        "xyz_include_header": {
            "type": "bool",
            "default": False,
            "label": "Include column header",
            "description": "Writes a column-name header row at the top of the ASCII XYZ file.",
            "impact": "Enable for CSV/table tools; leave disabled for strict CAD/surveying importers expecting pure numeric rows.",
            "group": "ASCII XYZ",
            "visible_when": {"export_format": "xyz"},
        },
        "xyz_include_attributes": {
            "type": "bool",
            "default": True,
            "label": "Include classification, intensity & RGB",
            "description": "Appends available classification, intensity, and RGB columns after X, Y, Z.",
            "impact": "Disable to export strictly three-column X Y Z coordinates.",
            "group": "ASCII XYZ",
            "visible_when": {"export_format": "xyz"},
        },
        "xyz_precision": {
            "type": "int",
            "default": 3,
            "minimum": 1,
            "maximum": 8,
            "label": "Coordinate decimals",
            "description": "Number of decimal places formatted for X, Y, and Z in ASCII XYZ files.",
            "impact": "3 decimals equals millimeter precision in metric surveys.",
            "group": "ASCII XYZ",
            "visible_when": {"export_format": "xyz"},
            "advanced": True,
        },
    },
}




def _header_copy(header):
    import laspy

    from lynceus.processing import provenance

    result = laspy.LasHeader(version=header.version, point_format=header.point_format)
    result.offsets = header.offsets.copy()
    result.scales = header.scales.copy()
    provenance.copy_product_vlrs(result, header)
    provenance.copy_header_identity(result, header)
    return result


def _output_record(chunk, reader_header, output_header, mask, *, same_transform: bool):
    import laspy
    import numpy as np

    if mask is None and same_transform:
        return chunk
    # Boolean indexing already copies: one masked slice feeds both records.
    # Non-XYZ dims travel as raw integers (identical encoding); X/Y/Z are
    # renormalized only when reader and output scale/offset differ.
    if mask is not None:
        sub = np.asanyarray(chunk.array)[mask]
    else:
        sub = np.asanyarray(chunk.array)
    result = laspy.ScaleAwarePointRecord(
        sub,
        output_header.point_format,
        scales=output_header.scales,
        offsets=output_header.offsets,
    )
    if not same_transform:
        source_view = laspy.ScaleAwarePointRecord(
            sub,
            reader_header.point_format,
            scales=reader_header.scales,
            offsets=reader_header.offsets,
        )
        result.x = np.asarray(source_view.x)
        result.y = np.asarray(source_view.y)
        result.z = np.asarray(source_view.z)
    return result


def _tile_crop_state(header, tile: dict, crop_buffer: bool) -> tuple[bool, bool]:
    """Return ``(skip_tile, need_crop)`` from tile header bounds."""
    if header.point_count == 0:
        return True, False
    if not crop_buffer:
        return False, False
    hmin, hmax = header.mins, header.maxs
    cx0, cx1 = tile["core_x_min"], tile["core_x_max"]
    cy0, cy1 = tile["core_y_min"], tile["core_y_max"]
    if hmax[0] < cx0 or hmin[0] >= cx1 or hmax[1] < cy0 or hmin[1] >= cy1:
        return True, False
    if hmin[0] >= cx0 and hmax[0] < cx1 and hmin[1] >= cy0 and hmax[1] < cy1:
        return False, False
    return False, True


def _count_xyz_points(path: Path, include_header: bool) -> int:
    """Count point lines in an existing ASCII XYZ export for reuse payloads."""
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    if include_header and count > 0:
        count -= 1
    return count


def _export_xyz(
    ctx: dict,
    sources: list,
    output_path: Path,
    *,
    crop_buffer: bool,
    display_name: str,
    prov_doc: dict,
) -> dict:
    """Stream consolidated point-cloud tiles into delimited ASCII XYZ."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    delim = str(ctx.get("xyz_delimiter", " "))
    if delim == "":
        delim = " "
    include_header = bool(ctx.get("xyz_include_header", False))
    include_attrs = bool(ctx.get("xyz_include_attributes", True))
    precision = max(1, min(8, int(ctx.get("xyz_precision", 3) or 3)))

    ext = ctx.get("intermediate_ext", "laz")
    backend = _laz_backend()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    warnings: list[str] = []
    crs_seen: list[str] = []
    columns: list[str] | None = None
    has_cls = False
    has_int = False
    has_rgb = False
    fmt_str = ""
    any_tile = False

    with output_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        for source in sources:
            provider_dir = source.get("point_cloud_dir") or ""
            for tile in source.get("tiles", []):
                tile_path = (
                    Path(ctx["session_dir"]) / provider_dir / f"{tile['tile_id']}.{ext}"
                    if provider_dir
                    else Path(tile["file"])
                )
                if not tile_path.is_file():
                    raise RuntimeError(f"Missing point-cloud tile: {tile_path}")
                with laspy.open(str(tile_path), laz_backend=backend) as reader:
                    any_tile = True
                    dims = set(reader.header.point_format.dimension_names)
                    if columns is None:
                        columns = ["X", "Y", "Z"]
                        fmts = [f"%.{precision}f", f"%.{precision}f", f"%.{precision}f"]
                        if include_attrs:
                            if "classification" in dims:
                                has_cls = True
                                columns.append("classification")
                                fmts.append("%d")
                            if "intensity" in dims:
                                has_int = True
                                columns.append("intensity")
                                fmts.append("%d")
                            if {"red", "green", "blue"} <= dims:
                                has_rgb = True
                                columns.extend(["red", "green", "blue"])
                                fmts.extend(["%d", "%d", "%d"])
                        fmt_str = delim.join(fmts)
                        if include_header:
                            out_fh.write(delim.join(columns) + "\n")

                    crs = reader.header.parse_crs()
                    crs_key = str(crs) if crs else ""
                    if crs_key not in crs_seen:
                        crs_seen.append(crs_key)

                    skip_tile, need_crop = _tile_crop_state(
                        reader.header, tile, crop_buffer
                    )
                    if skip_tile:
                        continue

                    for chunk in reader.chunk_iterator(500_000):
                        x = np.asarray(chunk.x, dtype=np.float64)
                        y = np.asarray(chunk.y, dtype=np.float64)
                        if need_crop:
                            mask = (
                                (x >= tile["core_x_min"])
                                & (x < tile["core_x_max"])
                                & (y >= tile["core_y_min"])
                                & (y < tile["core_y_max"])
                            )
                            n = int(mask.sum())
                            if n == 0:
                                continue
                            xm = x[mask]
                            ym = y[mask]
                            zm = np.asarray(chunk.z, dtype=np.float64)[mask]
                        else:
                            n = int(x.size)
                            if n == 0:
                                continue
                            mask = None
                            xm = x
                            ym = y
                            zm = np.asarray(chunk.z, dtype=np.float64)

                        cols_data = [xm, ym, zm]
                        if has_cls:
                            vals = np.asarray(chunk.classification, dtype=np.float64)
                            cols_data.append(vals[mask] if mask is not None else vals)
                        if has_int:
                            vals = np.asarray(chunk.intensity, dtype=np.float64)
                            cols_data.append(vals[mask] if mask is not None else vals)
                        if has_rgb:
                            for ch in ("red", "green", "blue"):
                                vals = np.asarray(getattr(chunk, ch), dtype=np.float64)
                                cols_data.append(vals[mask] if mask is not None else vals)

                        mat = np.column_stack(cols_data)
                        np.savetxt(out_fh, mat, fmt=fmt_str)
                        count += n

    if not any_tile:
        raise RuntimeError("No point-cloud data found in connected tiles")

    provenance.write_sidecar(
        str(output_path),
        prov_doc,
        {
            "format": "xyz",
            "point_count": count,
            "columns": columns or ["X", "Y", "Z"],
            "delimiter": delim,
            "include_header": include_header,
        },
    )

    payload: dict = {
        "file": str(output_path),
        "kind": "Point Cloud",
        "node": NODE_ID,
        "count": count,
        "crop_buffer": crop_buffer,
        "display_name": display_name,
        "export_format": "xyz",
    }
    if count == 0:
        warnings.append(
            "All points cropped by tile core bounds; export is empty."
        )
    if len(crs_seen) > 1:
        warnings.append(
            "Tiles carry different coordinate systems; merged as-is."
        )
    if warnings:
        payload["warnings"] = warnings
    return payload


def barrier_export_point_cloud(ctx: dict) -> dict:
    """Write one consolidated LAZ, LAS, or ASCII XYZ from the connected stream."""
    import laspy
    import numpy as np

    from lynceus.nodes._paths import fs_safe_scope
    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    export_format = str(ctx.get("export_format", "laz") or "laz").strip().lower()
    if export_format not in ("laz", "las", "xyz"):
        raise ValueError(
            f"{NODE_ID}: unsupported export_format {export_format!r} "
            "(expected 'laz', 'las', or 'xyz')"
        )

    node_iid = str(ctx.get("node_iid") or "export")
    # Finals-only sessions write the export flat at the artifacts root
    # (preassigned per graph, deterministic); otherwise the legacy nested
    # layout applies. The payload carries the real path, so gallery,
    # provenance and reuse follow without path surgery.
    flat_name = Path(
        str((ctx.get("export_filenames") or {}).get(node_iid) or "")
    ).name
    if flat_name:
        output_path = Path(ctx["session_dir"]) / flat_name
        if export_format != "laz":
            output_path = output_path.with_suffix(f".{export_format}")
    else:
        output_path = (
            Path(ctx["session_dir"])
            / "point_cloud_exports"
            / fs_safe_scope(node_iid)
            / f"point_cloud_consolidated.{export_format}"
        )
    crop_buffer = bool(ctx.get("crop_buffer", True))
    display_name = str(ctx.get("stage_name") or "")
    if output_path.exists():
        if export_format == "xyz":
            count = _count_xyz_points(
                output_path, bool(ctx.get("xyz_include_header", False))
            )
        else:
            # Header-only count: the reuse payload keeps its full shape.
            with laspy.open(str(output_path)) as existing:
                count = int(existing.header.point_count)
        return {
            "file": str(output_path),
            "kind": "Point Cloud",
            "node": NODE_ID,
            "count": count,
            "crop_buffer": crop_buffer,
            "display_name": display_name,
            "export_format": export_format,
        }

    prov_doc = provenance.build_provenance(ctx, output_path.name)
    sources = ctx.get("_point_cloud_sources", [])
    if not sources:
        raise RuntimeError("No point-cloud tiles connected to export")

    if export_format == "xyz":
        return _export_xyz(
            ctx,
            sources,
            output_path,
            crop_buffer=crop_buffer,
            display_name=display_name,
            prov_doc=prov_doc,
        )

    backend = _laz_backend()
    ext = ctx.get("intermediate_ext", "laz")
    output_header = None
    writer = None
    count = 0
    warnings: list[str] = []
    crs_seen: list[str] = []
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        for source in sources:
            provider_dir = source.get("point_cloud_dir") or ""
            for tile in source.get("tiles", []):
                tile_path = (
                    Path(ctx["session_dir"]) / provider_dir / f"{tile['tile_id']}.{ext}"
                    if provider_dir
                    else Path(tile["file"])
                )
                if not tile_path.is_file():
                    raise RuntimeError(f"Missing point-cloud tile: {tile_path}")
                with laspy.open(str(tile_path), laz_backend=backend) as reader:
                    if output_header is None:
                        output_header = _header_copy(reader.header)
                        provenance.fill_las_header(output_header, prov_doc)
                        open_kwargs: dict = {
                            "mode": "w",
                            "header": output_header,
                        }
                        if export_format == "laz":
                            open_kwargs["laz_backend"] = backend
                        writer = laspy.open(str(output_path), **open_kwargs)
                    else:
                        source_names = set(reader.header.point_format.dimension_names)
                        output_names = set(output_header.point_format.dimension_names)
                        if source_names != output_names:
                            raise RuntimeError(
                                f"{tile['tile_id']}: dimension mismatch "
                                f"(extra={sorted(source_names - output_names)}, "
                                f"missing={sorted(output_names - source_names)})"
                            )
                    crs = reader.header.parse_crs()
                    crs_key = str(crs) if crs else ""
                    if crs_key not in crs_seen:
                        crs_seen.append(crs_key)
                    skip_tile, need_crop = _tile_crop_state(
                        reader.header, tile, crop_buffer
                    )
                    if skip_tile:
                        continue
                    same_transform = (
                        np.array_equal(reader.header.scales, output_header.scales)
                        and np.array_equal(reader.header.offsets, output_header.offsets)
                    )
                    for chunk in reader.chunk_iterator(2_000_000):
                        if need_crop:
                            x = np.asarray(chunk.x)
                            y = np.asarray(chunk.y)
                            mask = (
                                (x >= tile["core_x_min"])
                                & (x < tile["core_x_max"])
                                & (y >= tile["core_y_min"])
                                & (y < tile["core_y_max"])
                            )
                            n = int(mask.sum())
                            if n == 0:
                                continue
                            chunk_mask: np.ndarray | None = mask
                        else:
                            n = len(chunk)
                            if n == 0:
                                continue
                            chunk_mask = None
                        record = _output_record(
                            chunk,
                            reader.header,
                            output_header,
                            chunk_mask,
                            same_transform=same_transform,
                        )
                        writer.write_points(record)
                        count += n
    finally:
        if writer is not None:
            writer.close()

    if output_header is None:
        raise RuntimeError("No point-cloud data found in connected tiles")
    payload = {
        "file": str(output_path),
        "kind": "Point Cloud",
        "node": NODE_ID,
        "count": count,
        "crop_buffer": crop_buffer,
        "display_name": display_name,
        "export_format": export_format,
    }
    if count == 0:
        warnings.append(
            "All points cropped by tile core bounds; export is empty."
        )
    if len(crs_seen) > 1:
        warnings.append(
            "Tiles carry different coordinate systems; merged as-is."
        )
    if warnings:
        payload["warnings"] = warnings
    return payload