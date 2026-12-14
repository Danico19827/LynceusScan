# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Reclassify Points (remap or unclassify LAS classes)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._point_source import clean_out_path, point_src, read_cloud
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.clean.reclassify"
NODE_NAME = "Reclassify Points"
NODE_CATEGORY = "Geospatial/LiDAR"
NODE_SUBCATEGORY = "Cleaning"

NODE_DESCRIPTION = (
    "<b>Reclassify Points</b> -- Remap or Reset LAS Classification<br><br>"
    "Changes point classification codes or resets a cloud back to an "
    "unclassified state (e.g. class <code>0</code> or <code>1</code>).<br><br>"
    "<b>Modes:</b><ul>"
    "<li><b>Map classes:</b> Remaps specific classes (e.g. <code>20 -&gt; 6</code> "
    "or ranges <code>19-25 -&gt; 6</code>). Unlisted classes stay untouched "
    "unless <i>Reset unmapped classes</i> is enabled.</li>"
    "<li><b>Unclassify all:</b> Sets every point to the target unclassified code.</li>"
    "<li><b>Unclassify specific:</b> Resets only the listed class codes.</li>"
    "</ul>"
    "<b>Tips:</b> Wire an optional <i>ROI / Polygons</i> vector layer to "
    "restrict reclassification to points inside those polygons."
)

INPUTS = (
    PortType.POINT_CLOUD,
    PortDef(PortType.VECTOR, "ROI / Polygons", required=False),
)
OUTPUTS = (PortType.POINT_CLOUD,)

PROCESSING_SPECS = {
    "tile_task": "tile_reclassify",
    "input_port": "point_cloud",
    "output_port": "point_cloud",
    "passes_flags": ("classified",),
    "point_cloud_dir": "reclassified",
    "output_globs": ("reclassified/**/*.laz",),
    "config_schema": {
        "mode": {
            "type": "select",
            "options": ("map", "unclassify_all", "unclassify_specific"),
            "default": "map",
            "label": "Operation mode",
            "description": "Choose between remapping specific classes, unclassifying all points, or resetting selected classes.",
            "group": "Reclassification",
        },
        "mapping": {
            "type": "str",
            "default": "20 -> 6",
            "label": "Class mapping (e.g. 20 -> 6, 19-25 -> 5)",
            "description": "Comma-separated rules 'src -> dst' (or 'a-b -> dst'). Used in 'map' mode.",
            "group": "Reclassification",
        },
        "reset_unmapped": {
            "type": "bool",
            "default": False,
            "label": "Reset unmapped classes to target",
            "description": "In 'map' mode, assigns the target code to any class not covered by the mapping.",
            "group": "Reclassification",
        },
        "source_classes": {
            "type": "str",
            "default": "7, 18",
            "label": "Classes to unclassify (comma-separated)",
            "description": "Class codes reset to the target code when mode is 'unclassify_specific'.",
            "group": "Reclassification",
        },
        "target_class": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 255,
            "label": "Target / unclassified LAS code",
            "description": "Destination class for unclassify modes (0 = Never classified, 1 = Unclassified).",
            "group": "Reclassification",
        },
        "protect_classes": {
            "type": "str",
            "default": "",
            "label": "Protect classes (comma-separated)",
            "description": "Class codes never modified by this node (e.g. '2' or '2, 9' to keep Ground/Water untouched inside a polygon).",
            "group": "Reclassification",
        },
        "clear_flags": {
            "type": "bool",
            "default": False,
            "label": "Clear QA flags (withheld, synthetic, key_point, overlap)",
            "description": "Clears LAS point flags on modified points.",
            "group": "Flags",
            "advanced": True,
        },
    },
}


def parse_class_mapping(text: str) -> dict[int, int]:
    """Parse ``"20 -> 6, 19-21: 5"`` into a ``{src_code: dst_code}`` dict."""
    rules: dict[int, int] = {}
    for raw_rule in str(text or "").replace(";", ",").split(","):
        rule = raw_rule.strip()
        if not rule:
            continue
        sep = "->" if "->" in rule else (":" if ":" in rule else ("=" if "=" in rule else None))
        if sep is None:
            raise ValueError(f"Invalid class mapping rule '{rule}' (expected 'src -> dst')")
        lhs, rhs = (part.strip() for part in rule.split(sep, 1))
        dst = int(rhs)
        if not 0 <= dst <= 255:
            raise ValueError(f"Destination class {dst} out of range 0..255")
        if "-" in lhs:
            a_s, b_s = (p.strip() for p in lhs.split("-", 1))
            a, b = int(a_s), int(b_s)
            if a > b or a < 0 or b > 255:
                raise ValueError(f"Invalid source class range '{lhs}'")
            for code in range(a, b + 1):
                rules[code] = dst
        else:
            src = int(lhs)
            if not 0 <= src <= 255:
                raise ValueError(f"Source class {src} out of range 0..255")
            rules[src] = dst
    return rules


def _header_crs(header, ctx: dict) -> str | None:
    from lynceus.nodes._point_source import clean_crs

    try:
        parsed = header.parse_crs()
        if parsed is not None:
            return str(parsed)
    except Exception:
        pass
    return clean_crs(ctx.get("crs"))


def _roi_mask(ctx: dict, header, rec) -> object:
    """Boolean mask of points inside optional wired ROI polygons (or None)."""
    import numpy as np
    import shapely

    vector_path = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    if not vector_path:
        return None

    from lynceus.nodes.lidar.clean.clip_polygon import _load_vector_polygon

    geom = _load_vector_polygon(vector_path, _header_crs(header, ctx), 0.0)
    gx0, gy0, gx1, gy1 = geom.bounds
    if header.point_count == 0:
        return np.zeros(0, dtype=bool)
    hmin, hmax = header.mins, header.maxs
    if hmax[0] < gx0 or hmin[0] > gx1 or hmax[1] < gy0 or hmin[1] > gy1:
        return np.zeros(int(header.point_count), dtype=bool)

    xs = np.asarray(rec.x, dtype=np.float64)
    ys = np.asarray(rec.y, dtype=np.float64)
    in_box = (xs >= gx0) & (xs <= gx1) & (ys >= gy0) & (ys <= gy1)
    if not np.any(in_box):
        return np.zeros(xs.shape[0], dtype=bool)

    shapely.prepare(geom)
    mask = np.zeros(xs.shape[0], dtype=bool)
    mask[in_box] = np.asarray(
        shapely.covers(geom, shapely.points(xs[in_box], ys[in_box])), dtype=bool
    )
    return mask


def _check_format_limit(fmt_id: int, codes: list[int]) -> None:
    if fmt_id <= 5:
        too_high = [c for c in codes if c > 31]
        if too_high:
            raise RuntimeError(
                f"{NODE_ID}: LAS point format {fmt_id} only supports classes 0..31 "
                f"(got {too_high[0]}). Use LAS 1.4 (point format 6+) for classes > 31."
            )


def _build_lut(mode: str, ctx: dict, fmt_id: int, protected: list[int]):
    """Build a 256-entry uint8 lookup table for O(N) reclassification."""
    import numpy as np
    from lynceus.processing.point_features import parse_int_list

    identity = np.arange(256, dtype=np.uint8)
    lut = identity.copy()
    target_class = int(ctx.get("target_class", 0) or 0)
    reset_unmapped = bool(ctx.get("reset_unmapped", False))

    if mode == "unclassify_all":
        _check_format_limit(fmt_id, [target_class])
        lut[:] = target_class
    elif mode == "unclassify_specific":
        sources = list(parse_int_list(ctx.get("source_classes", "7, 18")))
        _check_format_limit(fmt_id, [target_class])
        for s in sources:
            if 0 <= s <= 255:
                lut[s] = target_class
    elif mode == "map":
        rules = parse_class_mapping(str(ctx.get("mapping", "20 -> 6")))
        to_check = list(rules.values()) + ([target_class] if reset_unmapped else [])
        _check_format_limit(fmt_id, to_check)
        if reset_unmapped:
            lut[:] = target_class
        for src, dst in rules.items():
            lut[src] = dst
    else:
        raise RuntimeError(f"{NODE_ID}: unknown mode '{mode}'")

    for p in protected:
        if 0 <= p <= 255:
            lut[p] = p
    return lut


def tile_reclassify(tile: dict, ctx: dict) -> dict:
    """Remap or reset LAS classification codes on one tile."""
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.point_features import parse_int_list, wrap_record
    from lynceus.processing.tiler import _laz_backend

    out_path = clean_out_path(tile, ctx, "reclassified")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    mode = str(ctx.get("mode") or "map").strip()
    clear_flags = bool(ctx.get("clear_flags", False))
    protected = list(parse_int_list(ctx.get("protect_classes", "")))

    cloud, header, scales, offsets = read_cloud(point_src(tile, ctx))
    fmt_id = int(header.point_format.id)
    lut = _build_lut(mode, ctx, fmt_id, protected)

    rec = wrap_record(cloud, header, scales, offsets)
    cls = np.asarray(rec.classification)
    roi = _roi_mask(ctx, header, rec)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)

    new_header = laspy.LasHeader(version=str(header.version), point_format=fmt_id)
    new_header.offsets = np.asarray(offsets).copy()
    new_header.scales = np.asarray(scales).copy()
    for extra in list(header.point_format.extra_dimensions):
        new_header.add_extra_dim(
            laspy.ExtraBytesParams(
                name=extra.name,
                type=extra.dtype,
                description=getattr(extra, "description", "") or "",
            )
        )
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    provenance.fill_las_header(new_header, prov_doc)

    # Single memcpy of the packed record preserves all dimensions & X/Y/Z bits.
    out_rec = laspy.ScaleAwarePointRecord(
        cloud.copy(),
        point_format=new_header.point_format,
        scales=new_header.scales,
        offsets=new_header.offsets,
    )
    if cls.shape[0] > 0:
        if roi is None:
            new_cls = lut[cls]
            out_rec.classification = new_cls
            if clear_flags:
                eligible = ~np.isin(cls, protected) if protected else np.ones(cls.shape[0], dtype=bool)
            else:
                eligible = None
        elif np.any(roi):
            new_cls = cls.copy()
            new_cls[roi] = lut[cls[roi]]
            out_rec.classification = new_cls
            if clear_flags:
                eligible = roi & (~np.isin(cls, protected) if protected else True)
            else:
                eligible = None
        else:
            eligible = None

        if clear_flags and eligible is not None and np.any(eligible):
            dims = set(out_rec.point_format.dimension_names)
            for flag in ("withheld", "synthetic", "key_point", "overlap"):
                if flag in dims:
                    arr = np.asarray(out_rec[flag]).copy()
                    arr[eligible] = 0
                    out_rec[flag] = arr

    with laspy.open(out_path, mode="w", header=new_header, laz_backend=_laz_backend()) as writer:
        writer.write_points(out_rec)
    provenance.write_sidecar(out_path, prov_doc)
    return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}
