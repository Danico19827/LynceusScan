# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared point-cloud source resolution and cleaning I/O helpers.

This module is NOT a node: the registry discovery (AST) skips modules
without ``NODE_NAME``, so it can be imported by both the cleaning nodes
and any downstream node that consumes a (possibly transformed) stream.

Every tile-task that writes a transformed POINT_CLOUD declares its output
directory via ``PROCESSING_SPECS["point_cloud_dir"]`` (relative to
``session_dir``). ``build_dag`` propagates the immediate provider's folder
as ``ctx["point_source_dir"]``; ``point_src`` resolves the file to read, in
order:

1. the immediate provider's ``point_cloud_dir`` (cleaning / classification
   chain),
2. the legacy ``classified/`` folder when the ``classified`` flag is set,
3. the raw tile file.
"""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np

from lynceus.processing.tiler import _laz_backend
from lynceus.processing import provenance

# ASPRS noise classes used by the cleaning nodes.
NOISE_LOW_CLASS = 7    # low point / noise
NOISE_HIGH_CLASS = 18  # high noise
GROUND_CLASS = 2       # never overwritten by tagging

# Sentinel the tiler uses when the source carries no CRS.
UNKNOWN_CRS = "Unknown"


def clean_crs(value) -> str | None:
    """Normalize a session CRS for writers (None when unknown).

    Mirrors ``write_geotiff``: GeoTIFF writers already fall back to None
    on unparseable CRS, while GPKG writers crash on the sentinel string.
    """
    if value in (None, "", UNKNOWN_CRS):
        return None
    return value


class MissingDimension(RuntimeError):
    """Raised when a cleaning node needs a dimension the source lacks."""


def quality_mask(record) -> np.ndarray | None:
    """Vendor QA exclusion (None when the dimension is absent).

    Withheld points (ASPRS 1.4, bit 2) are flagged by the vendor for
    exclusion from terrain and metric computation; they are culled
    unconditionally (no opt-out: the flag is vendor QA, not operator
    criteria). Returns None on legacy clouds without the dimension.
    """
    import numpy as np

    dims = set(record.point_format.dimension_names)
    if "withheld" not in dims:
        return None
    return ~np.asarray(record.withheld, dtype=bool)


DATUM_POLICIES = ("drop", "keep")
"""Missing-datum policies shared by Normalize/Denormalize Heights.

``drop`` removes the points from the transformed stream (the standard:
absolute elevations must never travel as heights). ``keep`` preserves
them with their incoming Z and warns explicitly, an opt-in for exports.
"""


_DATUM_BLOCK = 1_048_576
"""Points sampled per block by :func:`dtm_datum_reference`.

The index arithmetic (fractional positions, integer cells, gathers) runs
over a block, never over the whole tile: a 280M-point tile used to need
several 2.1 GiB ``int64`` temporaries just to place the samples, and
those were what actually blew the run up. Only ``ref``/``filled`` scale
with the tile, and they are the result.
"""


def dtm_datum_reference(
    xs, ys, dtm_path: str, owner: str = "", fill_m: float = 0.0
):
    """Sample a DTM mosaic with bilinear interpolation.

    Returns ``(ref, filled)``: ``ref`` is a float64 array aligned with
    ``xs``/``ys`` with NaN where any of the 4 interpolation corners falls
    outside coverage or has no data; ``filled`` marks the points whose
    datum exists only because the NODATA gap fill reached them.

    Bilinear (not nearest-cell) because nearest stairsteps slopes by up
    to half a cell. GeoTIFF cells are pixel-is-area (value at the
    center), so the fractional position subtracts half a cell. The read
    is windowed to the point extent plus one cell (plus the fill radius)
    and the sampling runs in blocks of ``_DATUM_BLOCK`` points: memory is
    bounded by the window plus the output, not by the tile's per-point
    index arrays. Shared by Normalize/Denormalize Heights.

    ``fill_m`` extends NODATA cells from the nearest valid one up to that
    distance (the same rule the DTM producer applies to its holes) so the
    bilinear edge ring and small gaps still have a datum. It never
    extrapolates outside the raster and 0 keeps the DTM exactly as
    written.
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ref = np.full(xs.shape, np.nan)
    filled = np.zeros(xs.shape, dtype=bool)
    if xs.size == 0:
        return ref, filled
    tag = f"{owner}: " if owner else ""
    try:
        import rasterio
        from rasterio.windows import Window
    except Exception as exc:
        raise RuntimeError(
            f"{tag}DTM sampling unavailable ({exc})"
        ) from exc
    try:
        with rasterio.open(str(dtm_path)) as src:
            tr = src.transform
            if tr.b != 0 or tr.d != 0:
                raise RuntimeError(f"{tag}rotated DTM unsupported")
            nodata = src.nodata
            height, width = src.shape

            def cell_positions(lo: int, hi: int):
                """Fractional (col, row) cell positions for points[lo:hi]."""
                cols_f = (xs[lo:hi] - tr.c) / tr.a - 0.5
                if tr.e > 0:
                    rows_f = (ys[lo:hi] - tr.f) / tr.e - 0.5
                else:
                    rows_f = (tr.f - ys[lo:hi]) / (-tr.e) - 0.5
                return cols_f, rows_f

            # Pass 1 -- window from the point extent. The min/max scan is
            # blocked too: the whole-tile floor() used to allocate int64
            # arrays for every point.
            c_min = r_min = None
            c_max = r_max = None
            for lo in range(0, xs.size, _DATUM_BLOCK):
                cols_f, rows_f = cell_positions(lo, lo + _DATUM_BLOCK)
                x0 = np.floor(cols_f)
                y0 = np.floor(rows_f)
                c_lo, c_hi = int(x0.min()), int(x0.max())
                r_lo, r_hi = int(y0.min()), int(y0.max())
                c_min = c_lo if c_min is None else min(c_min, c_lo)
                c_max = c_hi if c_max is None else max(c_max, c_hi)
                r_min = r_lo if r_min is None else min(r_min, r_lo)
                r_max = r_hi if r_max is None else max(r_max, r_hi)
            # The fill must reach valid cells just outside the point
            # extent, so the read window grows by the radius in cells.
            res = max(abs(tr.a), abs(tr.e))
            margin = 0
            if fill_m > 0 and res > 0:
                margin = int(np.ceil(float(fill_m) / res))
            c0 = max(c_min - margin, 0)
            r0 = max(r_min - margin, 0)
            c1 = min(c_max + 1 + margin, width - 1)
            r1 = min(r_max + 1 + margin, height - 1)
            if c1 < c0 or r1 < r0:
                return ref, filled
            band = src.read(
                1, window=Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
            ).astype(np.float64)
            valid = np.isfinite(band)
            if nodata is not None and np.isfinite(float(nodata)):
                valid &= band != float(nodata)
            band[~valid] = np.nan
            recovered = np.zeros(band.shape, dtype=bool)
            if fill_m > 0 and not valid.all() and valid.any():
                from lynceus.processing.raster import fill_holes

                band = fill_holes(
                    band, res, float(fill_m), nodata=np.nan, valid=valid
                )
                recovered = np.isfinite(band) & ~valid
                valid = np.isfinite(band)
            # Pass 2 -- bilinear sample, block by block.
            rows_band, cols_band = band.shape
            for lo in range(0, xs.size, _DATUM_BLOCK):
                cols_f, rows_f = cell_positions(lo, lo + _DATUM_BLOCK)
                x0 = np.floor(cols_f)
                y0 = np.floor(rows_f)
                fx = cols_f - x0
                fy = rows_f - y0
                ax_all = x0.astype(np.int64) - c0
                ay_all = y0.astype(np.int64) - r0
                ok = (
                    (ax_all >= 0) & (ax_all + 1 < cols_band)
                    & (ay_all >= 0) & (ay_all + 1 < rows_band)
                )
                if not ok.any():
                    continue
                idx = np.flatnonzero(ok)
                ax = ax_all[idx]
                ay = ay_all[idx]
                bx = ax + 1
                by = ay + 1
                good = (
                    valid[ay, ax] & valid[ay, bx]
                    & valid[by, ax] & valid[by, bx]
                )
                if not good.any():
                    continue
                hit = idx[good]
                ax, ay = ax[good], ay[good]
                bx, by = bx[good], by[good]
                fx_i, fy_i = fx[hit], fy[hit]
                v00 = band[ay, ax]
                v10 = band[ay, bx]
                v01 = band[by, ax]
                v11 = band[by, bx]
                ref[lo + hit] = (
                    v00 * (1 - fx_i) * (1 - fy_i)
                    + v10 * fx_i * (1 - fy_i)
                    + v01 * (1 - fx_i) * fy_i
                    + v11 * fx_i * fy_i
                )
                if recovered.any():
                    filled[lo + hit] = (
                        recovered[ay, ax] | recovered[ay, bx]
                        | recovered[by, ax] | recovered[by, bx]
                    )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"{tag}DTM sampling failed ({exc})") from exc
    return ref, filled


def bilinear_dtm_reference(xs, ys, dtm_path: str, owner: str = ""):
    """Datum-only view of :func:`dtm_datum_reference` (no gap fill).

    Kept for callers that only need the sampled surface (vegetation
    metrics, ABA): the DTM travels exactly as written.
    """
    ref, _filled = dtm_datum_reference(xs, ys, dtm_path, owner)
    return ref


def apply_ground_datum(
    record,
    ref,
    *,
    mode: str,
    policy: str,
    filled=None,
    owner: str = "",
) -> dict:
    """Shift Z by the ground datum and resolve the points that lack one.

    ``mode`` is ``"normalize"`` (Z - datum) or ``"denormalize"`` (Z +
    datum). Points whose datum is not finite follow ``policy``: ``drop``
    removes them from the transformed stream, ``keep`` preserves their
    incoming Z with an explicit warning.

    Returns ``keep`` (boolean mask the caller applies to the cloud, or
    ``None`` when no point is dropped), ``counters`` for the payload and
    the engine-side ``warnings``.
    """
    if mode not in ("normalize", "denormalize"):
        raise ValueError(f"unknown datum mode {mode!r}")
    if policy not in DATUM_POLICIES:
        raise ValueError(
            f"unknown datum policy {policy!r} "
            f"(expected {' or '.join(DATUM_POLICIES)})"
        )
    z = np.asarray(record.z, dtype=np.float64)
    datum = np.asarray(ref, dtype=np.float64)
    has_datum = np.isfinite(datum)
    sign = -1.0 if mode == "normalize" else 1.0
    if has_datum.any():
        # Apply the shift block by block: ``z[has_datum]`` over a 280M-point
        # tile copies the selected Z and datum three times (~5 GiB extra)
        # before writing back, while the arithmetic is purely elementwise.
        for lo in range(0, z.size, _DATUM_BLOCK):
            mask = has_datum[lo:lo + _DATUM_BLOCK]
            if not mask.any():
                continue
            block = z[lo:lo + _DATUM_BLOCK]
            datum_block = datum[lo:lo + _DATUM_BLOCK]
            block[mask] = block[mask] + sign * datum_block[mask]
        record.z = z
    missing = int((~has_datum).sum())
    recovered = 0
    if filled is not None:
        recovered = int((np.asarray(filled, dtype=bool) & has_datum).sum())
    tag = f"{owner}: " if owner else ""
    counters = {
        "normalized" if mode == "normalize" else "restored": int(
            has_datum.sum()
        ),
        "dropped_no_datum": missing if policy == "drop" else 0,
        "kept_no_datum": missing if policy == "keep" else 0,
        "filled": recovered,
    }
    warnings = []
    if missing and policy == "drop":
        warnings.append(
            f"{tag}{missing} points without ground datum dropped"
        )
    elif missing:
        warnings.append(
            f"{tag}{missing} points without ground datum kept with their "
            "incoming Z (not heights above ground)"
        )
    keep = has_datum if (policy == "drop" and missing) else None
    return {"keep": keep, "counters": counters, "warnings": warnings}


def point_src(tile: dict, ctx: dict) -> str:
    """Resolve the point-cloud file a tile-task should read (see module docstring).

    The extension follows the run's intermediate format (``ctx["intermediate_ext"]``,
    default ``laz``); falls back to the raw tile file from the tiler.
    """
    ext = ctx.get("intermediate_ext", "laz")
    session_dir = Path(ctx["session_dir"])
    provider_dir = ctx.get("point_source_dir")
    if provider_dir:
        candidate = session_dir / provider_dir / f"{tile['tile_id']}.{ext}"
        if candidate.exists():
            return str(candidate)
    if ctx.get("classified"):
        candidate = session_dir / "classified" / f"{tile['tile_id']}.{ext}"
        if candidate.exists():
            return str(candidate)
    return tile["file"]


def clean_out_path(tile: dict, ctx: dict, folder: str) -> str:
    """Output path for a transformed POINT_CLOUD tile-task."""
    from lynceus.nodes._paths import scoped_dir

    ext = ctx.get("intermediate_ext", "laz")
    return str(scoped_dir(ctx, folder) / f"{tile['tile_id']}.{ext}")


def read_cloud(src: str) -> tuple:
    """Read a whole LAZ into memory; return (cloud, header, scales, offsets).

    Tiles are bounded by design, so one full read per tile is the same
    pattern used by Classify Ground (single decompression pass).
    """
    parts: list[np.ndarray] = []
    with laspy.open(src, laz_backend=_laz_backend()) as reader:
        header = reader.header
        for chunk in reader.chunk_iterator(2_000_000):
            parts.append(np.asanyarray(chunk.array))
        scales = header.scales.copy()
        offsets = header.offsets.copy()
    cloud = np.concatenate(parts) if len(parts) > 1 else (
        parts[0]
        if parts
        else laspy.ScaleAwarePointRecord.zeros(
            0,
            point_format=header.point_format,
            scales=scales,
            offsets=offsets,
        ).array
    )
    return cloud, header, scales, offsets


def write_clean_laz(
    out_path: str,
    cloud,
    header,
    scales,
    offsets,
    metadata: dict | None = None,
) -> None:
    """Write a (possibly filtered/reclassified) cloud back to LAZ."""
    if cloud.size == 0 and getattr(cloud, "dtype", None) is not None \
            and cloud.dtype.names is None:
        # Plain `np.empty(0)` (no structured dtype) cannot build a point
        # record; normalize to a proper empty record so downstream keeps
        # propagating empties instead of raising.
        cloud = laspy.ScaleAwarePointRecord.zeros(
            0,
            point_format=header.point_format,
            scales=scales,
            offsets=offsets,
        ).array
    record = laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )
    new_header = laspy.LasHeader(
        version=header.version, point_format=header.point_format
    )
    new_header.offsets = offsets
    new_header.scales = scales
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    if metadata:
        provenance.fill_las_header(new_header, metadata)
    with laspy.open(
        str(out_path), mode="w", header=new_header, laz_backend=_laz_backend()
    ) as writer:
        writer.write_points(record)


def _copy_with_sidecar(src: str, out_path: str, prov_doc: dict) -> None:
    """Identity fast path: copy bytes + stamp this node's sidecar.

    Used when a node changes nothing (no-op mask, pass-through, empty
    source): LAZ decompression/recompression dominates tile time, so the
    bytes travel untouched. The embedded stamp stays truthful (it describes
    whoever last modified the bytes — the upstream node), while this node's
    document lands in the `<file>.meta.json` sidecar.
    """
    import shutil

    from lynceus.processing import provenance

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out_path)
    provenance.write_sidecar(out_path, prov_doc, {"copied_from": str(src)})


def run_clean(
    tile: dict,
    ctx: dict,
    module_id: str,
    folder: str,
    mask_fn,
    cls_value: int = NOISE_LOW_CLASS,
    force_remove: bool = False,
    protect_ground: bool = True,
) -> dict:
    """Generic cleaning tile-task.

    ``mask_fn(record) -> np.ndarray[bool]`` selects the points to KEEP
    (True = inside range / not noise). When ``action == "remove"`` (or
    ``force_remove``) the masked-out points are dropped; otherwise they are
    tagged with ``cls_value`` (non-destructive, default noise class 7).

    Tagging never overwrites ground (class 2) unless ``protect_ground`` is
    False: an explicit operator opt-in for vendor clouds where noise was
    mislabeled as ground and must be retagged before removal. The remove
    path is unaffected by this flag.

    If ``mask_fn`` raises :class:`MissingDimension`, the tile is passed
    through unchanged with a warning so the pipeline does not break.
    Vendor-withheld points are always excluded from the kept set
    (see :func:`quality_mask`).
    Identity results (nothing tagged/removed) travel as a byte copy instead
    of a recompress (see :func:`_copy_with_sidecar`).
    """
    out_path = clean_out_path(tile, ctx, folder)
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": module_id, "output": out_path}

    action = ctx.get("action", "classify")
    if action not in ("classify", "remove"):
        raise ValueError(
            f"{module_id}: unknown action {action!r} "
            "(expected 'classify' or 'remove')"
        )
    remove = force_remove or action == "remove"
    if not remove and int(cls_value) == GROUND_CLASS:
        raise ValueError(
            f"{module_id}: target_class must not be {GROUND_CLASS} (ground); "
            "tagging would create ground from outliers"
        )
    if not remove and int(cls_value) in (8, 12):
        raise ValueError(
            f"{module_id}: target_class must not be {int(cls_value)} "
            "(ASPRS-reserved in LAS 1.4+); tagging would corrupt the "
            "standard classification"
        )

    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    src = point_src(tile, ctx)
    cloud, header, scales, offsets = read_cloud(src)
    if cloud.shape[0] == 0:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": module_id,
            "output": out_path,
            "warnings": [f"{tile['tile_id']}: no points in source; empty tile written"],
        }
    record = laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )

    try:
        keep = np.asarray(mask_fn(record), dtype=bool)
    except MissingDimension as exc:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": module_id,
            "output": out_path,
            "warnings": [f"{tile['tile_id']}: {exc}"],
        }
    vendor = quality_mask(record)
    if vendor is not None:
        keep = keep & vendor

    notkeep = ~keep
    if remove:
        dropped = int(notkeep.sum())
        if dropped == 0:
            _copy_with_sidecar(src, out_path, prov_doc)
            return {
                "tile_id": tile["tile_id"],
                "node": module_id,
                "output": out_path,
                "removed": 0,
            }
        cloud = cloud[keep]
    else:
        # Tagging never overwrites ground (class 2) unless the operator
        # opted out via protect_ground: the masks select noise/outliers,
        # but a point that already is ground stays by default.
        cls = np.asarray(record.classification)
        if protect_ground:
            tagged = notkeep & (cls != GROUND_CLASS)
        else:
            tagged = notkeep
        tagged_count = int(tagged.sum())
        if tagged_count == 0:
            _copy_with_sidecar(src, out_path, prov_doc)
            return {
                "tile_id": tile["tile_id"],
                "node": module_id,
                "output": out_path,
                "removed": 0,
                "tagged_noise": 0,
                "warnings": [
                    f"{tile['tile_id']}: no points outside the range to tag"
                ],
            }
        record.classification[tagged] = int(cls_value)
        ground_retagged = int((tagged & (cls == GROUND_CLASS)).sum())

    write_clean_laz(out_path, cloud, header, scales, offsets, metadata=prov_doc)
    result = {
        "tile_id": tile["tile_id"],
        "node": module_id,
        "output": out_path,
        "removed": dropped if remove else 0,
    }
    if not remove:
        result["tagged_noise"] = tagged_count
        result["ground_retagged"] = ground_retagged
        if ground_retagged:
            result["warnings"] = [
                f"{tile['tile_id']}: {ground_retagged} ground (class 2) "
                f"points retagged as {int(cls_value)}"
            ]
    return result


DATUM_CONFIG_SCHEMA = {
    "datum_policy": {
        "type": "str",
        "default": "drop",
        "label": "Points outside DTM coverage",
        "options": [
            ("Drop points without ground reference (safe)", "drop"),
            ("Keep un-normalized points with original Z", "keep"),
        ],
        "option_hints": {
            "drop": "Safest option: excludes edge points lacking a DTM height so absolute meters never disguise themselves as height above ground.",
            "keep": "Keeps every point in the file; points missing DTM coverage remain in raw elevation with a warning.",
        },
        "description": "What happens to points falling on empty (NoData) pixels or outside the wired DTM.",
        "impact": "Keep set to Drop when computing forestry metrics or canopy heights so un-normalized points do not skew percentiles.",
        "group": "Missing Ground Reference",
    },
    "datum_fill_m": {
        "type": "float",
        "default": 0.0,
        "minimum": 0.0,
        "maximum": 50.0,
        "label": "DTM edge tolerance (m)",
        "description": "Distance in meters to borrow ground height from the nearest valid DTM cell across tiny raster holes.",
        "impact": "Setting 0.5-1.5 m helps recover points along diagonal edges; large values invent flat ground inside real voids and flatten hillside heights.",
        "group": "Missing Ground Reference",
        "advanced": True,
    },
}


def run_height_datum(
    tile: dict,
    ctx: dict,
    *,
    node_id: str,
    folder: str,
    mode: str,
    missing_dtm_hint: str,
) -> dict:
    """Shared tile runner for Normalize Heights and Denormalize Heights."""
    out_path = clean_out_path(tile, ctx, folder)
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": node_id, "output": out_path}

    dtm_path = (
        ctx.get("dtm_mosaic_path")
        or ctx.get("in1_path")
        or ctx.get("raster_path")
        or ""
    )
    if not dtm_path or not Path(dtm_path).is_file():
        raise RuntimeError(
            f"{node_id}: DTM product missing at {dtm_path!r}; {missing_dtm_hint}"
        )

    prov_doc = provenance.build_provenance(ctx, Path(out_path).name)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    src = point_src(tile, ctx)
    cloud, header, scales, offsets = read_cloud(src)
    if cloud.shape[0] == 0:
        _copy_with_sidecar(src, out_path, prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": node_id,
            "output": out_path,
            "warnings": [
                f"{tile['tile_id']}: no points in source; empty tile written"
            ],
        }
    record = laspy.ScaleAwarePointRecord(
        cloud, header.point_format, scales=scales, offsets=offsets
    )
    x = np.asarray(record.x, dtype=np.float64)
    y = np.asarray(record.y, dtype=np.float64)

    ref, filled = dtm_datum_reference(
        x,
        y,
        str(dtm_path),
        node_id,
        fill_m=float(ctx.get("datum_fill_m", 0.0) or 0.0),
    )
    vendor = quality_mask(record)
    withheld = 0 if vendor is None else int((~vendor).sum())
    applied = apply_ground_datum(
        record,
        ref,
        mode=mode,
        policy=str(ctx.get("datum_policy", "drop")),
        filled=filled,
        owner=tile["tile_id"],
    )
    out_cloud = cloud if applied["keep"] is None else cloud[applied["keep"]]
    result = {
        "tile_id": tile["tile_id"],
        "node": node_id,
        "output": out_path,
        **applied["counters"],
        "withheld": withheld,
    }
    if applied["warnings"]:
        result["warnings"] = applied["warnings"]
    write_clean_laz(
        out_path, out_cloud, header, scales, offsets, metadata=prov_doc
    )
    return result


def range_clean_schema(
    *,
    min_key: str,
    min_spec: dict,
    max_key: str,
    max_spec: dict,
    action_impact: str,
    target_impact: str,
) -> dict:
    """Build the 5-field config_schema for a range-cleaning node."""
    return {
        min_key: min_spec,
        max_key: max_spec,
        "action": {
            "type": "str",
            "default": "classify",
            "options": ["classify", "remove"],
            "description": "How to handle out-of-range points.",
            "impact": action_impact,
            "group": "Behavior",
        },
        "protect_ground": {
            "type": "bool",
            "default": True,
            "description": "Keep ground points (class 2) untouched when tagging.",
            "impact": "On (default) preserves current behavior: ground is never retagged, even outside the range. Off lets the node retag ground as noise so a later remove can delete it — bare-earth products lose those points and degrade with a warning.",
            "group": "Behavior",
        },
        "target_class": {
            "type": "int",
            "default": 7,
            "minimum": 0,
            "maximum": 31,
            "description": "LAS class assigned to out-of-range points when action=classify.",
            "impact": target_impact,
            "group": "Output",
        },
    }


def run_range_clean(
    tile: dict,
    ctx: dict,
    module_id: str,
    folder: str,
    attr: str,
    min_key: str,
    max_key: str,
    default_min: float | int,
    default_max: float | int,
    *,
    clamp_bounds: tuple[int, int] | None = None,
) -> dict:
    """Run a [min, max] range filter on a point record attribute."""
    def mask_fn(record) -> np.ndarray:
        vals = np.asarray(getattr(record, attr))
        if clamp_bounds is not None:
            lo_b, hi_b = clamp_bounds
            lo = max(lo_b, min(hi_b, int(ctx.get(min_key, default_min))))
            hi = max(lo_b, min(hi_b, int(ctx.get(max_key, default_max))))
        else:
            lo = ctx.get(min_key, default_min)
            hi = ctx.get(max_key, default_max)
        return (vals >= lo) & (vals <= hi)

    return run_clean(
        tile,
        ctx,
        module_id,
        folder,
        mask_fn,
        cls_value=int(ctx.get("target_class", 7)),
        protect_ground=bool(ctx.get("protect_ground", True)),
    )