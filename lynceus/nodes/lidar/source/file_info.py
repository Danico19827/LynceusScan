# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- File Info (LiDAR source inspector).

Barrier-only: reads each connected LiDAR source once and writes a
structured, typed, hierarchical JSON report (header facts, CRS, channels,
classifications, flags, flight lines, VLRs, derived densities and QA
verdicts). One streaming pass with bounded memory; one report per loader.
"""

from __future__ import annotations

import math

import numpy as np

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.lidar.source.file_info"
NODE_NAME = "File Info"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>File Info</b> -- LiDAR Survey Audit<br><br>"
    "Inspects a point cloud file and creates a detailed quality-control "
    "report in JSON format without changing any points.<br><br>"
    "<b>How it works:</b> Scans the connected source file from top to bottom "
    "using low memory and summarizes format version, coordinate system (CRS), "
    "available attributes (intensity, scan angle, return numbers), point "
    "classes, flight lines, occupied survey area, true point density, and "
    "ASPRS/USGS quality checks.<br><br>"
    "<b>Tips:</b> Connect this right after <i>Load LAS/LAZ</i> when opening "
    "an unfamiliar survey to verify whether ground points are already "
    "classified, whether units are metric, and whether flight lines align."
)

INPUTS = (PortType.POINT_CLOUD,)
OUTPUTS = ()

PROCESSING_SPECS = {
    "barrier_task": "barrier_file_info",
    "output_globs": ("*_file_info.json",),
    "config_schema": {},
}

# Normative thresholds (ASPRS/USGS; fixed spec, no operator tuning).
WITHHELD_WARN_PCT = 2.0
NPS_QL1_M = 0.35
NPD_QL1_PTS_M2 = 8.0
ASPECT_CORRIDOR_RATIO = 4.0
RAM_FACTOR = 4
RESOLUTION_PLACES = 6
FOOTPRINT_CELL_M = 2.0
FOOTPRINT_MAX_CELLS = 16_000_000
# Inter-strip consistency (planar-patch RMSD): coarse cells, planarity
# gate, verdict threshold per ASPRS 2024 (RMSDz <= 8 cm).
STRIP_CELL_M = 5.0
STRIP_MIN_PTS = 5
STRIP_PLANAR_M = 0.5
STRIP_RMSD_M = 0.08
STRIP_CELL_CAP = 1_000_000




def _r4(value):
    """Round floats for byte-stable JSON (None-safe)."""
    if value is None:
        return None
    try:
        return round(float(value), RESOLUTION_PLACES)
    except (TypeError, ValueError):
        return None


def _version_tuple(version) -> tuple | None:
    try:
        return tuple(int(p) for p in str(version).split("."))
    except (TypeError, ValueError):
        return None


def _crs_details(header):
    """(wkt_or_none, epsg_or_none, wkt_valid)."""
    wkt = None
    for vlr in header.vlrs:
        try:
            if getattr(vlr, "record_id", None) != 2112:
                continue
            raw = bytes(vlr.bytes)
        except Exception:
            continue
        try:
            text = raw.decode("utf-8", errors="replace").strip()
        except Exception:
            continue
        if text:
            wkt = text
            break
    if not wkt:
        try:
            from lynceus.processing.tiler import _crs_from_rasterio

            wkt = _crs_from_rasterio(header)
        except Exception:
            wkt = None
    if not wkt:
        return None, None, False
    try:
        from rasterio.crs import CRS

        crs = CRS.from_string(wkt)
    except Exception:
        return wkt, None, False
    try:
        epsg = crs.to_epsg()
    except Exception:
        epsg = None
    return wkt, epsg, True


def _crs_linear_unit(wkt: str | None) -> str:
    """Return canonical axis linear unit ('m', 'ft', 'deg', or 'unknown')."""
    if not wkt:
        return "unknown"
    try:
        from rasterio.crs import CRS

        crs = CRS.from_string(wkt)
    except Exception:
        return "unknown"
    if crs.is_geographic:
        return "deg"
    try:
        units = str(crs.linear_units or "").strip().lower()
    except Exception:
        units = ""
    if units in ("metre", "meter", "m", "metres", "meters"):
        return "m"
    if "foot" in units or "feet" in units or units in ("ft", "us survey foot"):
        return "ft"
    return units or "unknown"


def _header_channel_meta(header, dims, pdrf: int, path: str) -> dict:
    """Presence flags and GPS/waveform details for one point format."""
    has_gps = "gps_time" in dims
    has_intensity = "intensity" in dims
    has_rgb = {"red", "green", "blue"} <= dims
    has_nir = "nir" in dims
    has_waveform = pdrf in (9, 10) or "waveform" in dims
    has_channel = "scanner_channel" in dims
    has_angle = "scan_angle" in dims
    has_rank = "scan_angle_rank" in dims
    has_returns = "return_number" in dims
    has_class = "classification" in dims
    gps_type = None
    if has_gps:
        try:
            gps_type = (
                "adjusted_standard"
                if int(header.global_encoding.gps_time_type) == 1
                else "week_time"
            )
        except Exception:
            gps_type = None
    wdp = False
    if has_waveform:
        from pathlib import Path as _Path

        try:
            wdp = _Path(path).with_suffix(".wdp").is_file()
        except Exception:
            wdp = False
    return {
        "has_gps": has_gps,
        "has_intensity": has_intensity,
        "has_rgb": has_rgb,
        "has_nir": has_nir,
        "has_waveform": has_waveform,
        "has_channel": has_channel,
        "has_angle": has_angle,
        "has_rank": has_rank,
        "has_returns": has_returns,
        "has_class": has_class,
        "gps_type": gps_type,
        "wdp": wdp,
    }


def _file_header_meta(header, path: str) -> dict:
    """Header, channel and VLR metadata for one LAS/LAZ source."""
    fmt = header.point_format
    dims = set(fmt.dimension_names)
    version = str(header.version)
    pdrf = int(fmt.id)
    total = int(header.point_count)
    try:
        record_len = int(fmt.size)
    except Exception:
        record_len = 0
    try:
        created = header.creation_date
        day_of_year = int(created.timetuple().tm_yday)
        year = int(created.year)
    except Exception:
        day_of_year, year = None, None
    generator = (
        str(getattr(header, "generating_software", "") or "").strip()
        or str(getattr(header, "system_identifier", "") or "").strip()
    )

    vlrs = list(header.vlrs)
    try:
        evlrs = list(header.evlrs)
    except Exception:
        evlrs = []
    vlr_count, evlr_count = len(vlrs), len(evlrs)
    from lynceus.processing.tiler import _has_copc_vlr

    copc = _has_copc_vlr(vlrs) or _has_copc_vlr(evlrs)
    extra = []
    try:
        for dim in fmt.extra_dimensions:
            extra.append({
                "name": str(getattr(dim, "name", "")),
                "data_type": str(getattr(dim, "dtype", "")),
                "description": str(getattr(dim, "description", "") or ""),
            })
    except Exception:
        extra = []

    try:
        by_return = [int(v) for v in header.number_of_points_by_return]
    except Exception:
        by_return = []
    by_return = (by_return + [0] * 15)[:15]

    channel = _header_channel_meta(header, dims, pdrf, path)
    has_gps = channel["has_gps"]
    has_intensity = channel["has_intensity"]
    has_rgb = channel["has_rgb"]
    has_nir = channel["has_nir"]
    has_waveform = channel["has_waveform"]
    has_channel = channel["has_channel"]
    has_angle = channel["has_angle"]
    has_rank = channel["has_rank"]
    has_returns = channel["has_returns"]
    has_class = channel["has_class"]
    gps_type = channel["gps_type"]
    wdp = channel["wdp"]

    return {
        "fmt": fmt,
        "dims": dims,
        "version": version,
        "pdrf": pdrf,
        "total": total,
        "record_len": record_len,
        "day_of_year": day_of_year,
        "year": year,
        "generator": generator,
        "vlr_count": vlr_count,
        "evlr_count": evlr_count,
        "copc": copc,
        "extra": extra,
        "by_return": by_return,
        "has_gps": has_gps,
        "has_intensity": has_intensity,
        "has_rgb": has_rgb,
        "has_nir": has_nir,
        "has_waveform": has_waveform,
        "has_channel": has_channel,
        "has_angle": has_angle,
        "has_rank": has_rank,
        "has_returns": has_returns,
        "has_class": has_class,
        "gps_type": gps_type,
        "wdp": wdp,
    }


def _scan_gps(chunk, state: dict) -> None:
    g = np.asarray(chunk.gps_time, dtype=np.float64)
    state["gps_min"] = min(state["gps_min"], float(g.min()))
    state["gps_max"] = max(state["gps_max"], float(g.max()))


def _scan_intensity(chunk, state: dict) -> None:
    iv = np.asarray(chunk.intensity)
    if state["int_depth"] is None:
        state["int_depth"] = int(iv.dtype.itemsize * 8)
    lo, hi = int(iv.min()), int(iv.max())
    state["int_min"] = lo if state["int_min"] is None else min(state["int_min"], lo)
    state["int_max"] = hi if state["int_max"] is None else max(state["int_max"], hi)


def _scan_channel(chunk, state: dict) -> None:
    ch = np.asarray(chunk.scanner_channel)
    state["ch_counts"] += np.bincount(ch[ch <= 3], minlength=4)[:4]


def _scan_angle(chunk, state: dict, has_angle: bool, has_rank: bool) -> None:
    if has_angle:
        raw = np.asarray(chunk.scan_angle, dtype=np.float32)
        sample = raw[:min(raw.size, 1 << 16)]
        if sample.size and np.nanmax(np.abs(sample)) > 90.0:
            raw = raw * np.float32(0.006)
    elif has_rank:
        raw = np.asarray(chunk.scan_angle_rank, dtype=np.float32)
    else:
        return
    finite = raw[np.isfinite(raw)]
    if not finite.size:
        return
    state["ang_sum"] += float(finite.sum())
    state["ang_n"] += int(finite.size)
    state["ang_min"] = min(state["ang_min"], float(finite.min()))
    state["ang_max"] = max(state["ang_max"], float(finite.max()))
    state["ang_extreme"] += int((np.abs(finite) > 30.0).sum())


def _scan_classification(chunk, state: dict) -> None:
    cls = np.asarray(chunk.classification)
    state["class_hist"] += np.bincount(cls, minlength=256)[:256]
    state["ground_count"] += int((cls == 2).sum())


def _scan_flags(chunk, state: dict, dims) -> None:
    for flag in state["flag_counts"]:
        if flag in dims:
            state["flag_counts"][flag] += int(
                np.asarray(getattr(chunk, flag)).sum())


def _scan_returns(chunk, state: dict, dims) -> None:
    rn = np.asarray(chunk.return_number)
    state["first_returns"] += int((rn == 1).sum())
    clean = np.ones(rn.shape, dtype=bool)
    if "overlap" in dims:
        clean &= ~np.asarray(chunk.overlap, dtype=bool)
    if "withheld" in dims:
        clean &= ~np.asarray(chunk.withheld, dtype=bool)
    state["first_clean"] += int(((rn == 1) & clean).sum())


def _scan_lines(chunk, state: dict) -> None:
    line_ids = np.asarray(chunk.point_source_id, dtype=np.uint16)
    state["line_counts"] += np.bincount(line_ids, minlength=1 << 16)


def _strip_keys(chunk, ox: float, oy: float) -> tuple:
    """Pack (line, cell col, cell row) triples for one chunk."""
    sx = np.asarray(chunk.x, dtype=np.float64)
    sy = np.asarray(chunk.y, dtype=np.float64)
    sz = np.asarray(chunk.z, dtype=np.float64)
    ps = np.asarray(chunk.point_source_id)
    cc = np.floor((sx - ox) / STRIP_CELL_M).astype(np.int64)
    cr = np.floor((sy - oy) / STRIP_CELL_M).astype(np.int64)
    c0, r0 = int(cc.min()), int(cr.min())
    cspan = int(cc.max()) - c0 + 1
    rspan = int(cr.max()) - r0 + 1
    max_code = ((65535 * cspan + cspan - 1) * rspan) + rspan - 1
    if max_code <= np.iinfo(np.int64).max:
        packed = (ps.astype(np.int64) * cspan + (cc - c0)) * rspan + (cr - r0)
        uk, inv, ct = np.unique(packed, return_inverse=True, return_counts=True)
        packed_keys = True
    else:
        keys = np.stack([ps.astype(np.int64), cc, cr], axis=1)
        uk, inv, ct = np.unique(
            keys, axis=0, return_inverse=True, return_counts=True)
        packed_keys = False
    sums = np.bincount(inv, weights=sz)
    mn = np.full(len(uk), np.inf)
    np.minimum.at(mn, inv, sz)
    mx = np.full(len(uk), float("-inf"))
    np.maximum.at(mx, inv, sz)
    return uk, ct, sums, mn, mx, packed_keys, c0, r0, cspan, rspan


def _strip_merge(strip: dict, uk, ct, sums, mn, mx, packed_keys: bool,
                 c0: int, r0: int, cspan: int, rspan: int) -> bool:
    """Merge one chunk's strip cells; return True when the cap truncates."""
    for _code, _nn, _ss, _lo, _hi in zip(uk, ct, sums, mn, mx, strict=False):
        if packed_keys:
            quotient, row_offset = divmod(int(_code), rspan)
            line, col_offset = divmod(quotient, cspan)
            key = (line, c0 + col_offset, r0 + row_offset)
        else:
            key = (int(_code[0]), int(_code[1]), int(_code[2]))
        if key in strip:
            entry = strip[key]
            entry[0] += int(_nn)
            entry[1] += float(_ss)
            entry[2] = min(entry[2], float(_lo))
            entry[3] = max(entry[3], float(_hi))
        elif len(strip) < STRIP_CELL_CAP:
            strip[key] = [int(_nn), float(_ss), float(_lo), float(_hi)]
        else:
            return True
    return False


def _scan_strip(chunk, state: dict) -> None:
    keys = _strip_keys(chunk, state["_ox"], state["_oy"])
    state["strip_truncated"] = _strip_merge(state["strip"], *keys)


def _scan_points_spatial(chunk, state: dict) -> None:
    """Track true scanned XYZ extrema and 2D occupied footprint cells."""
    sx = np.asarray(chunk.x, dtype=np.float64)
    sy = np.asarray(chunk.y, dtype=np.float64)
    sz = np.asarray(chunk.z, dtype=np.float64)
    finite = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sz)
    if not finite.any():
        return
    fx = sx[finite]
    fy = sy[finite]
    fz = sz[finite]
    state["pt_min"][0] = min(state["pt_min"][0], float(fx.min()))
    state["pt_min"][1] = min(state["pt_min"][1], float(fy.min()))
    state["pt_min"][2] = min(state["pt_min"][2], float(fz.min()))
    state["pt_max"][0] = max(state["pt_max"][0], float(fx.max()))
    state["pt_max"][1] = max(state["pt_max"][1], float(fy.max()))
    state["pt_max"][2] = max(state["pt_max"][2], float(fz.max()))

    occ = state["occ"]
    if occ is None:
        return
    ox, oy = state["_occ_ox"], state["_occ_oy"]
    hx1, hy1 = state["_occ_x1"], state["_occ_y1"]
    cell_m = state["occ_cell_m"]
    nrows, ncols = occ.shape
    eps = 1e-6
    in_hdr = (fx >= ox - eps) & (fx <= hx1 + eps) & (fy >= oy - eps) & (fy <= hy1 + eps)
    if not in_hdr.all():
        state["occ_oob"] = True
    fx_in = fx[in_hdr]
    fy_in = fy[in_hdr]
    if fx_in.size == 0:
        return
    cc = np.floor((fx_in - ox) / cell_m).astype(np.int64)
    cr = np.floor((fy_in - oy) / cell_m).astype(np.int64)
    cc = np.clip(cc, 0, ncols - 1)
    cr = np.clip(cr, 0, nrows - 1)
    occ[cr, cc] = True


def _scan_chunk(chunk, state: dict, meta: dict) -> None:
    if len(chunk.array) == 0:
        return
    dims = meta["dims"]
    state["counted"] += len(chunk.array)
    _scan_points_spatial(chunk, state)
    if meta["has_gps"]:
        _scan_gps(chunk, state)
    if meta["has_intensity"]:
        _scan_intensity(chunk, state)
    if meta["has_channel"]:
        _scan_channel(chunk, state)
    if meta["has_angle"] or meta["has_rank"]:
        _scan_angle(chunk, state, meta["has_angle"], meta["has_rank"])
    if meta["has_class"]:
        _scan_classification(chunk, state)
    _scan_flags(chunk, state, dims)
    if meta["has_returns"]:
        _scan_returns(chunk, state, dims)
    if state["line_counts"] is not None:
        _scan_lines(chunk, state)
    if state["has_lines"] and not state["strip_truncated"]:
        _scan_strip(chunk, state)


def _scan_cloud(reader, header, meta: dict) -> dict:
    """Single streaming pass over the source accumulating QA facts."""
    dims = meta["dims"]
    has_lines = "point_source_id" in dims
    try:
        ox, oy = float(header.mins[0]), float(header.mins[1])
        hx1, hy1 = float(header.maxs[0]), float(header.maxs[1])
    except Exception:
        ox, oy, hx1, hy1 = 0.0, 0.0, 0.0, 0.0
    dx, dy = hx1 - ox, hy1 - oy
    occ = None
    occ_cell_m = FOOTPRINT_CELL_M
    if (
        meta["total"] > 0
        and math.isfinite(dx)
        and math.isfinite(dy)
        and dx > 0.0
        and dy > 0.0
    ):
        bbox_area = dx * dy
        if bbox_area > FOOTPRINT_MAX_CELLS * (FOOTPRINT_CELL_M ** 2):
            occ_cell_m = max(
                FOOTPRINT_CELL_M,
                float(math.ceil(math.sqrt(bbox_area / FOOTPRINT_MAX_CELLS))),
            )
        ncols = max(1, int(math.ceil(dx / occ_cell_m)))
        nrows = max(1, int(math.ceil(dy / occ_cell_m)))
        occ = np.zeros((nrows, ncols), dtype=np.bool_)
    state = {
        "gps_min": np.inf,
        "gps_max": float("-inf"),
        "int_min": None,
        "int_max": None,
        "int_depth": None,
        "ch_counts": np.zeros(4, dtype=np.int64),
        "ang_sum": 0.0,
        "ang_n": 0,
        "ang_min": np.inf,
        "ang_max": float("-inf"),
        "ang_extreme": 0,
        "class_hist": np.zeros(256, dtype=np.int64),
        "flag_counts": {"withheld": 0, "overlap": 0,
                        "synthetic": 0, "key_point": 0},
        "first_returns": 0,
        "first_clean": 0,
        "ground_count": 0,
        "has_lines": has_lines,
        "line_counts": np.zeros(1 << 16, dtype=np.int64) if has_lines else None,
        "_ox": ox,
        "_oy": oy,
        "_occ_ox": ox,
        "_occ_oy": oy,
        "_occ_x1": hx1,
        "_occ_y1": hy1,
        "occ_cell_m": occ_cell_m,
        "occ": occ,
        "occ_oob": False,
        "pt_min": [np.inf, np.inf, np.inf],
        "pt_max": [float("-inf"), float("-inf"), float("-inf")],
        "strip": {},
        "strip_truncated": False,
        "counted": 0,
    }
    for chunk in reader.chunk_iterator(2_000_000):
        _scan_chunk(chunk, state, meta)
    return state


def _density_per_m2(count: int, area: float):
    return _r4(count / area) if area > 0 else None


def _spatial_summary(header, state: dict | None = None) -> dict:
    """Bounds, scales, offsets, footprint area and aspect for the report."""
    mins = [float(v) for v in header.mins[:3]]
    maxs = [float(v) for v in header.maxs[:3]]
    scales = [float(v) for v in header.scales[:3]]
    offsets = [float(v) for v in header.offsets[:3]]
    dx, dy, dz = maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2]
    bbox_area = dx * dy if dx > 0 and dy > 0 else 0.0

    occ = state.get("occ") if state else None
    counted = int(state.get("counted", 0)) if state else 0
    footprint_cell_m = None
    if bbox_area > 0 and counted > 0 and occ is not None:
        cell_m = float(state["occ_cell_m"])
        footprint_cell_m = cell_m
        raw_occ = float(np.count_nonzero(occ)) * (cell_m * cell_m)
        coverage_area = min(bbox_area, raw_occ) if raw_occ > 0 else bbox_area
    elif bbox_area > 0 and counted > 0 and state is None:
        coverage_area = bbox_area
    else:
        coverage_area = 0.0

    fill_ratio = _r4(coverage_area / bbox_area) if bbox_area > 0 else None
    if bbox_area > 0:
        aspect = max(dx, dy) / min(dx, dy)
        aspect_label = (
            "LINEAR_CORRIDOR" if aspect >= ASPECT_CORRIDOR_RATIO
            else "BLOCK_POLYGON"
        )
    else:
        aspect, aspect_label = None, None

    scanned_bbox = None
    header_bounds_match = None
    if state and counted > 0:
        pmin = state["pt_min"]
        pmax = state["pt_max"]
        if all(math.isfinite(v) for v in pmin + pmax):
            scanned_bbox = {
                "x_min": _r4(pmin[0]),
                "x_max": _r4(pmax[0]),
                "y_min": _r4(pmin[1]),
                "y_max": _r4(pmax[1]),
                "z_min": _r4(pmin[2]),
                "z_max": _r4(pmax[2]),
            }
            tol_x = max(0.01, 2.0 * (scales[0] if len(scales) > 0 else 0.001))
            tol_y = max(0.01, 2.0 * (scales[1] if len(scales) > 1 else 0.001))
            tol_z = max(0.01, 2.0 * (scales[2] if len(scales) > 2 else 0.001))
            header_bounds_match = (
                abs(pmin[0] - mins[0]) <= tol_x
                and abs(pmax[0] - maxs[0]) <= tol_x
                and abs(pmin[1] - mins[1]) <= tol_y
                and abs(pmax[1] - maxs[1]) <= tol_y
                and abs(pmin[2] - mins[2]) <= tol_z
                and abs(pmax[2] - maxs[2]) <= tol_z
            )

    return {
        "mins": mins,
        "maxs": maxs,
        "scales": scales,
        "offsets": offsets,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "area": coverage_area,
        "bbox_area": bbox_area,
        "coverage_area": coverage_area,
        "footprint_cell_m": footprint_cell_m,
        "footprint_fill_ratio": fill_ratio,
        "aspect": aspect,
        "aspect_label": aspect_label,
        "scanned_bounding_box": scanned_bbox,
        "header_bounds_match_points": header_bounds_match,
    }


def _acquisition_summary(meta: dict, state: dict, spatial: dict) -> dict:
    """GPS duration/rate and USGS density/spacing verdict inputs."""
    duration = None
    rate = None
    if (meta["has_gps"] and state["gps_max"] >= state["gps_min"]
            and state["counted"]):
        duration = _r4(state["gps_max"] - state["gps_min"])
        if duration:
            rate = _r4(meta["total"] / duration)
    usgs_npd = None
    usgs_nps = None
    if meta["has_returns"] and spatial["area"] > 0:
        exact_npd = state["first_clean"] / spatial["area"]
        usgs_npd = _r4(exact_npd)
        if usgs_npd:
            usgs_nps = _r4(exact_npd ** -0.5)
    compliant = (
        usgs_nps is not None and usgs_npd is not None
        and usgs_nps <= NPS_QL1_M and usgs_npd >= NPD_QL1_PTS_M2
    )
    return {
        "duration": duration,
        "rate": rate,
        "usgs_npd": usgs_npd,
        "usgs_nps": usgs_nps,
        "compliant": compliant,
    }


def _strip_consistency(strip: dict, has_lines: bool,
                       strip_truncated: bool) -> tuple:
    """Planar-patch RMSD between overlapping strip means."""
    strip_cells: dict[tuple, list] = {}
    if has_lines and not strip_truncated:
        for (_line, c, r), (n, s, lo, hi) in strip.items():
            if n >= STRIP_MIN_PTS and hi - lo <= STRIP_PLANAR_M:
                strip_cells.setdefault((c, r), []).append(s / n)
    strip_sq, strip_pairs = 0.0, 0
    for means in strip_cells.values():
        if len(means) >= 2:
            for i in range(len(means)):
                for j in range(i + 1, len(means)):
                    strip_sq += (means[i] - means[j]) ** 2
                    strip_pairs += 1
    strip_rmsdz = _r4((strip_sq / strip_pairs) ** 0.5) if strip_pairs else None
    strip_ok = (
        strip_rmsdz is not None and strip_rmsdz <= STRIP_RMSD_M
        if strip_pairs and not strip_truncated else None
    )
    return strip_rmsdz, strip_pairs, strip_ok


def _qa_summary(header, meta: dict, state: dict, acquisition: dict) -> dict:
    """Class/line/flag/CRS verdicts."""
    version_t = _version_tuple(meta["version"])
    modern = version_t is not None and version_t >= (1, 4)
    class_dict = {str(k): int(v) for k, v in enumerate(state["class_hist"]) if v}
    line_ids = (np.flatnonzero(state["line_counts"])
                if state["line_counts"] is not None else ())
    line_distribution = {
        str(int(line_id)): int(state["line_counts"][line_id])
        for line_id in line_ids
    }
    reserved_alert = bool(
        modern and (class_dict.get("8", 0) > 0 or class_dict.get("12", 0) > 0)
    )
    withheld_pct = (
        _r4(100.0 * state["flag_counts"]["withheld"] / meta["total"])
        if meta["total"] else None
    )
    wkt, epsg, wkt_valid = _crs_details(header)
    return {
        "version_t": version_t,
        "modern": modern,
        "class_dict": class_dict,
        "line_distribution": line_distribution,
        "reserved_alert": reserved_alert,
        "withheld_pct": withheld_pct,
        "wkt": wkt,
        "epsg": epsg,
        "wkt_valid": wkt_valid,
        "gps_adjusted": meta["gps_type"] == "adjusted_standard",
        "compliant": acquisition["compliant"],
    }


def _channel_leaves(meta: dict, state: dict, spatial: dict, qa: dict) -> dict:
    """Conditional channel leaves of the report."""
    scales = spatial["scales"]
    counted = state["counted"]
    ang_n = state["ang_n"]
    return {
        "resolution_limit": _r4(min(scales)) if scales else None,
        "gps_min": (_r4(state["gps_min"])
                    if meta["has_gps"] and counted else None),
        "gps_max": (_r4(state["gps_max"])
                    if meta["has_gps"] and counted else None),
        "ang_min": _r4(state["ang_min"]) if ang_n else None,
        "ang_max": _r4(state["ang_max"]) if ang_n else None,
        "ang_mean": _r4(state["ang_sum"] / ang_n) if ang_n else None,
        "ang_extreme_pct": (
            _r4(100.0 * state["ang_extreme"] / ang_n) if ang_n else None
        ),
        "scan_angle_available": bool(meta["has_angle"] or meta["has_rank"]),
    }


def _classification_leaves(meta: dict, state: dict, spatial: dict,
                           qa: dict) -> dict:
    """Conditional classification/derived leaves of the report."""
    total = meta["total"]
    area = spatial["area"]
    flag_counts = state["flag_counts"]
    first_returns = state["first_returns"]
    pct = {
        "pct_withheld": (_r4(100.0 * flag_counts["withheld"] / total)
                         if total else None),
        "pct_overlap": (_r4(100.0 * flag_counts["overlap"] / total)
                        if total else None),
        "pct_keypoint": (_r4(100.0 * flag_counts["key_point"] / total)
                         if total else None),
        "pct_synthetic": (_r4(100.0 * flag_counts["synthetic"] / total)
                          if total else None),
    }
    return {
        "max_allowed": 15 if qa["modern"] else 5,
        "multi_return_pct": (
            _r4(100.0 * (total - first_returns) / first_returns)
            if meta["has_returns"] and first_returns > 0 else None
        ),
        **pct,
        "mean_spacing": (
            _r4((1.0 / (total / area)) ** 0.5)
            if area > 0 and total > 0 else None
        ),
        "high_noise": bool(
            qa["withheld_pct"] is not None
            and qa["withheld_pct"] > WITHHELD_WARN_PCT
        ),
    }


def _inspect_file(path: str) -> dict:
    """Build the 7-block report for one source file (single pass)."""
    import laspy
    from laspy import DecompressionSelection

    from lynceus.processing.tiler import _laz_backend

    decompression_selection = (
        DecompressionSelection.XY_RETURNS_CHANNEL
        | DecompressionSelection.Z
        | DecompressionSelection.CLASSIFICATION
        | DecompressionSelection.FLAGS
        | DecompressionSelection.INTENSITY
        | DecompressionSelection.SCAN_ANGLE
        | DecompressionSelection.POINT_SOURCE_ID
        | DecompressionSelection.GPS_TIME
    )
    with laspy.open(
        path,
        laz_backend=_laz_backend(),
        decompression_selection=decompression_selection,
    ) as reader:
        header = reader.header
        meta = _file_header_meta(header, path)
        version = meta["version"]
        pdrf = meta["pdrf"]
        total = meta["total"]
        record_len = meta["record_len"]
        day_of_year = meta["day_of_year"]
        year = meta["year"]
        generator = meta["generator"]
        vlr_count = meta["vlr_count"]
        evlr_count = meta["evlr_count"]
        copc = meta["copc"]
        extra = meta["extra"]
        by_return = meta["by_return"]
        has_gps = meta["has_gps"]
        has_intensity = meta["has_intensity"]
        has_rgb = meta["has_rgb"]
        has_nir = meta["has_nir"]
        has_waveform = meta["has_waveform"]
        has_channel = meta["has_channel"]
        gps_type = meta["gps_type"]
        wdp = meta["wdp"]

        state = _scan_cloud(reader, header, meta)
        int_min = state["int_min"]
        int_max = state["int_max"]
        int_depth = state["int_depth"]
        ch_counts = state["ch_counts"]
        ground_count = state["ground_count"]

    spatial = _spatial_summary(header, state)
    mins = spatial["mins"]
    maxs = spatial["maxs"]
    scales = spatial["scales"]
    offsets = spatial["offsets"]
    bbox_area = spatial["bbox_area"]
    coverage_area = spatial["coverage_area"]
    dz = spatial["dz"]
    aspect = spatial["aspect"]
    aspect_label = spatial["aspect_label"]

    acquisition = _acquisition_summary(meta, state, spatial)
    duration = acquisition["duration"]
    rate = acquisition["rate"]
    usgs_npd = acquisition["usgs_npd"]
    usgs_nps = acquisition["usgs_nps"]
    compliant = acquisition["compliant"]

    strip_rmsdz, strip_pairs, strip_ok = _strip_consistency(
        state["strip"], state["has_lines"], state["strip_truncated"])
    qa = _qa_summary(header, meta, state, acquisition)
    channel_leaves = _channel_leaves(meta, state, spatial, qa)
    class_leaves = _classification_leaves(meta, state, spatial, qa)
    class_dict = qa["class_dict"]
    line_distribution = qa["line_distribution"]
    reserved_alert = qa["reserved_alert"]
    wkt = qa["wkt"]
    epsg = qa["epsg"]
    wkt_valid = qa["wkt_valid"]
    gps_adjusted = qa["gps_adjusted"]
    coord_unit = _crs_linear_unit(wkt)

    return {
        "file_info": {
            "las_version": version,
            "pdrf_id": pdrf,
            "total_points": total,
            "record_length_bytes": record_len,
            "generator_software": generator,
            "creation_date": {"day_of_year": day_of_year, "year": year},
            "raw_size_bytes": total * record_len,
            "processing_ram_estimate_bytes": total * record_len * RAM_FACTOR,
        },
        "spatial_crs": {
            "crs_wkt": wkt,
            "epsg_code": epsg,
            "coordinate_units": coord_unit,
            "bounding_box": {
                "x_min": _r4(mins[0]), "x_max": _r4(maxs[0]),
                "y_min": _r4(mins[1]), "y_max": _r4(maxs[1]),
                "z_min": _r4(mins[2]), "z_max": _r4(maxs[2]),
            },
            "bounding_box_source": "las_header",
            "scanned_bounding_box": spatial["scanned_bounding_box"],
            "scale": {"scale_x": float(scales[0]), "scale_y": float(scales[1]),
                      "scale_z": float(scales[2])},
            "offset": {"offset_x": float(offsets[0]), "offset_y": float(offsets[1]),
                       "offset_z": float(offsets[2])},
            "theoretical_resolution_limit": channel_leaves["resolution_limit"],
        },
        "channel_attributes": {
            "gps_time": {
                "present": bool(has_gps),
                "type": gps_type,
                "min": channel_leaves["gps_min"],
                "max": channel_leaves["gps_max"],
            },
            "intensity": {
                "present": bool(has_intensity),
                "bit_depth": int_depth,
                "min": int_min,
                "max": int_max,
                "linearly_normalized": None,
            },
            "color_rgb": bool(has_rgb),
            "infrared_nir": bool(has_nir),
            "waveform": {"present": bool(has_waveform), "external_wdp": bool(wdp)},
            "scanner_channel": {
                "present": bool(has_channel),
                "distribution": {str(k): int(v) for k, v in enumerate(ch_counts)},
            },
            "scan_angle": {
                "available": channel_leaves["scan_angle_available"],
                "min": channel_leaves["ang_min"],
                "max": channel_leaves["ang_max"],
                "mean": channel_leaves["ang_mean"],
                "extreme_pct": channel_leaves["ang_extreme_pct"],
            },
        },
        "classification_flags": {
            "class_histogram": class_dict,
            "returns": {
                "counts_1_to_15": by_return,
                "max_allowed": class_leaves["max_allowed"],
                "multi_return_pct": class_leaves["multi_return_pct"],
            },
            "qa_flags": {
                "pct_withheld": class_leaves["pct_withheld"],
                "pct_overlap": class_leaves["pct_overlap"],
                "pct_keypoint": class_leaves["pct_keypoint"],
                "pct_synthetic": class_leaves["pct_synthetic"],
            },
            "flight_lines": {
                "total_unique": len(line_distribution),
                "points_per_line": line_distribution,
            },
        },
        "vlr_metadata": {
            "vlr_count": vlr_count,
            "evlr_count": evlr_count,
            "extra_bytes": {"present": bool(extra), "attributes": extra},
            "copc_ready": bool(copc),
        },
        "derived_metrics": {
            "bbox_area_m2": _r4(bbox_area),
            "coverage_area_m2": _r4(coverage_area),
            "footprint_cell_size_m": _r4(spatial["footprint_cell_m"]),
            "footprint_fill_ratio": spatial["footprint_fill_ratio"],
            "elevation_range_m": _r4(dz),
            "area_aspect": aspect_label,
            "area_aspect_ratio": _r4(aspect),
            "flight_duration_s": duration,
            "acquisition_rate_pts_s": rate,
            "mean_density_pts_m2": _density_per_m2(total, coverage_area),
            "mean_spacing_m": class_leaves["mean_spacing"],
            "usgs_npd_pts_m2": usgs_npd,
            "usgs_nps_m": usgs_nps,
            "ground_class2_density_pts_m2": _density_per_m2(
                ground_count, coverage_area
            ),
            "metric_sources": {
                "bbox_area_m2": "las_header",
                "coverage_area_m2": "point_scan",
                "footprint_cell_size_m": "point_scan",
                "footprint_fill_ratio": "hybrid",
                "elevation_range_m": "las_header",
                "area_aspect": "las_header",
                "area_aspect_ratio": "las_header",
                "flight_duration_s": "point_scan",
                "acquisition_rate_pts_s": "hybrid",
                "mean_density_pts_m2": "hybrid",
                "mean_spacing_m": "hybrid",
                "usgs_npd_pts_m2": "point_scan",
                "usgs_nps_m": "point_scan",
                "ground_class2_density_pts_m2": "point_scan",
            },
        },
        "qa_qc_checks": {
            "crs_wkt_valid": bool(wkt_valid),
            "gps_time_adjusted": bool(gps_adjusted),
            "header_bounds_match_points": spatial["header_bounds_match_points"],
            "reserved_classes_alert": bool(reserved_alert),
            "high_noise_withheld_alert": class_leaves["high_noise"],
            "usgs_nps_compliant": bool(compliant),
            "strip_rmsdz_m": strip_rmsdz,
            "strip_pairs_evaluated": strip_pairs,
            "strip_consistency_ok": strip_ok,
        },
    }


def barrier_file_info(ctx: dict) -> dict:
    """Inspect each connected LiDAR source into a JSON report."""
    import json

    from pathlib import Path

    from lynceus.nodes._paths import fs_safe_scope

    sources = ctx.get("provenance", {}).get("sources", []) or []
    if not sources:
        raise RuntimeError("File Info requires a LiDAR source: wire a loader")
    session = Path(ctx["session_dir"])
    node_iid = str(ctx.get("node_iid") or "file_info")
    out_dir = session / fs_safe_scope(node_iid)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"node": NODE_ID, "kind": "File Info"}
    files = []
    for index, source in enumerate(sorted(sources, key=lambda s: s.get("iid", ""))):
        raw = source.get("file", "") or ""
        if not raw or not Path(raw).is_file():
            raise RuntimeError(f"File Info: source file not found: {raw or '(none)'}")
        tag = source.get("tag", "") or source.get("iid", "") or f"src{index}"
        out_path = out_dir / f"{fs_safe_scope(tag)}_file_info.json"
        doc = _inspect_file(str(raw))
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(doc, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        files.append(str(out_path))
    payload["file"] = files[0]
    for pos, path in enumerate(files[1:], start=2):
        payload[f"file_{pos}"] = path
    return payload
