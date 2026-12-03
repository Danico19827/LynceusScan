# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""GeoTIFF I/O, streaming bounds, and VRT mosaic builder without Qt."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import os
from pathlib import Path
import zlib

import numpy as np
from affine import Affine
from rasterio.merge import merge as rio_merge

logger = logging.getLogger(__name__)

NODATA = -9999.0

GTIFF_CREATION = {"bigtiff": "YES"}
"""Shared GeoTIFF creation options: BigTIFF removes the 4 GiB classic
limit that killed 0.3 m mosaics mid-write (Fairbanks 20261014: three
derivatives dead at exactly 4096 MB). One place so no future writer
repeats it; universally readable (GDAL/QGIS/viewer)."""

_GDAL_DTYPE = {
    "uint8": "Byte",
    "uint16": "UInt16",
    "int16": "Int16",
    "uint32": "UInt32",
    "int32": "Int32",
    "float32": "Float32",
    "float64": "Float64",
}
"""rasterio dtype name to GDAL VRT ``dataType`` (the VRT mosaic only spans
the plain numeric types the pipeline writes; anything else is skipped)."""

_VALID_BOX_TAG = "lynceus_valid_box"
_VALID_OCC_TAG = "lynceus_occ"
_DEFAULT_OCC_BLOCK = 1024


def _valid_mask(arr: np.ndarray, nodata) -> tuple[np.ndarray, bool]:
    """Return ``(arr != nodata, all_valid_finite)`` for band-1 validity."""
    if nodata is None:
        if arr.dtype.kind in "fc":
            mask = np.isfinite(arr)
            return mask, True
        return np.ones(arr.shape, dtype=bool), True
    try:
        nd = float(nodata)
    except (TypeError, ValueError):
        nd = None
    if nd is not None and not math.isfinite(nd):
        mask = np.isfinite(arr) if arr.dtype.kind in "fc" else np.ones(arr.shape, dtype=bool)
        return mask, True
    mask = arr != nodata
    if arr.dtype.kind in "fc" and mask.any():
        all_fin = bool(np.isfinite(arr[mask]).all())
    else:
        all_fin = True
    return mask, all_fin


def _array_valid_occ(
    mask: np.ndarray, block: int = _DEFAULT_OCC_BLOCK
) -> set[tuple[int, int]]:
    """Coarse ``(bc, br)`` block indices holding at least one True cell."""
    h, w = mask.shape
    occ: set[tuple[int, int]] = set()
    if h <= 0 or w <= 0 or block <= 0 or not mask.any():
        return occ
    for r0 in range(0, h, block):
        band = mask[r0 : min(h, r0 + block), :]
        if not band.any():
            continue
        br = r0 // block
        for c0 in range(0, w, block):
            if band[:, c0 : min(w, c0 + block)].any():
                occ.add((c0 // block, br))
    return occ


def _array_valid_box_and_occ(
    array: np.ndarray, nodata, block: int = _DEFAULT_OCC_BLOCK
) -> tuple[tuple[int, int, int, int] | None, set[tuple[int, int]], bool]:
    """Compute exact valid box, coarse occupancy, and finiteness for an array."""
    band = array[0] if array.ndim > 2 else array
    mask, all_fin = _valid_mask(band, nodata)
    if not mask.any():
        return None, set(), all_fin
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    occ = _array_valid_occ(mask, block) if (band.shape[0] >= block or band.shape[1] >= block) else {(0, 0)}
    return box, occ, all_fin


def _encode_valid_occ(
    occ: set[tuple[int, int]],
    width: int,
    height: int,
    nodata: float,
    block: int = _DEFAULT_OCC_BLOCK,
    *,
    all_finite: bool = True,
) -> str | None:
    """Compact compressed bitset encoding coarse block occupancy."""
    if nodata is None:
        return None
    try:
        nd = float(nodata)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(nd) or block <= 0 or width <= 0 or height <= 0:
        return None
    nbx = (width + block - 1) // block
    nby = (height + block - 1) // block
    grid = np.zeros((nby, nbx), dtype=np.uint8)
    for bc, br in occ:
        if 0 <= bc < nbx and 0 <= br < nby:
            grid[br, bc] = 1
    packed = np.packbits(grid, axis=None).tobytes()
    b64 = base64.b64encode(zlib.compress(packed, level=1)).decode("ascii")
    return json.dumps(
        {
            "w": int(width),
            "h": int(height),
            "nd": nd,
            "bs": int(block),
            "fin": bool(all_finite),
            "b64": b64,
        },
        separators=(",", ":"),
    )


def _decode_valid_occ(
    raw_tag: str | None,
    width: int,
    height: int,
    nodata,
    *,
    require_finite: bool = False,
) -> tuple[set[tuple[int, int]], int] | None:
    """Decode and validate ``lynceus_occ`` metadata tag against raster grid/nodata."""
    if not raw_tag or nodata is None:
        return None
    try:
        nd = float(nodata)
        if not math.isfinite(nd):
            return None
        doc = json.loads(raw_tag)
        if (
            int(doc["w"]) != int(width)
            or int(doc["h"]) != int(height)
            or float(doc["nd"]) != nd
        ):
            return None
        if require_finite and not bool(doc.get("fin", False)):
            return None
        bs = int(doc["bs"])
        if bs <= 0:
            return None
        nbx = (width + bs - 1) // bs
        nby = (height + bs - 1) // bs
        raw = zlib.decompress(base64.b64decode(doc["b64"]))
        bits = np.unpackbits(
            np.frombuffer(raw, dtype=np.uint8), count=nby * nbx
        ).reshape(nby, nbx)
        br_idx, bc_idx = np.nonzero(bits)
        return set(zip(bc_idx.tolist(), br_idx.tolist(), strict=True)), bs
    except Exception:
        return None


def _read_valid_box_tag(
    raw_tag: str | None,
    width: int,
    height: int,
    nodata,
    *,
    require_finite: bool = False,
) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Parse self-validating valid-box metadata tag. Returns ``(hit, box)``."""
    if not raw_tag or nodata is None:
        return False, None
    try:
        nd = float(nodata)
        if not math.isfinite(nd):
            return False, None
        doc = json.loads(raw_tag)
        if (
            int(doc["w"]) != int(width)
            or int(doc["h"]) != int(height)
            or float(doc["nd"]) != nd
        ):
            return False, None
        if require_finite and not bool(doc.get("fin", False)):
            return False, None
        box = doc.get("box")
        if box is None:
            return True, None
        if len(box) != 4:
            return False, None
        c0, r0, c1, r1 = (int(v) for v in box)
        if not (0 <= c0 < c1 <= int(width) and 0 <= r0 < r1 <= int(height)):
            return False, None
        return True, (c0, r0, c1, r1)
    except Exception:
        return False, None


def _stamp_valid_metadata(
    dst,
    width: int,
    height: int,
    nodata,
    valid_box: tuple[int, int, int, int] | None,
    occ: set[tuple[int, int]] | None = None,
    occ_block: int = _DEFAULT_OCC_BLOCK,
    *,
    all_finite: bool = True,
) -> None:
    """Persist self-validating box/occupancy tags on an open rasterio writer."""
    if nodata is None:
        return
    try:
        nd = float(nodata)
    except (TypeError, ValueError):
        return
    if not math.isfinite(nd):
        return
    tags = {
        _VALID_BOX_TAG: json.dumps(
            {
                "w": int(width),
                "h": int(height),
                "nd": nd,
                "fin": bool(all_finite),
                "box": list(valid_box) if valid_box is not None else None,
            },
            separators=(",", ":"),
        )
    }
    if occ is not None:
        occ_raw = _encode_valid_occ(
            occ, width, height, nd, occ_block, all_finite=all_finite
        )
        if occ_raw is not None:
            tags[_VALID_OCC_TAG] = occ_raw
    try:
        dst.update_tags(**tags)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Could not write GeoTIFF valid-box metadata: %s", exc)


def _record_window_valid(
    band1_arr: np.ndarray,
    wc0: int,
    wr0: int,
    occ: set[tuple[int, int]],
    box_state: list,
    nodata,
    block: int = _DEFAULT_OCC_BLOCK,
) -> bool:
    """Update output ``box_state = [oc0, or0, oc1, or1, all_fin]`` and ``occ``."""
    wh, ww = band1_arr.shape
    mask, all_fin = _valid_mask(band1_arr, nodata)
    if not mask.any():
        return False
    if not all_fin:
        box_state[4] = False
    r_hits = np.flatnonzero(mask.any(axis=1)) + wr0
    c_hits = np.flatnonzero(mask.any(axis=0)) + wc0
    box_state[0] = min(box_state[0], int(c_hits[0]))
    box_state[1] = min(box_state[1], int(r_hits[0]))
    box_state[2] = max(box_state[2], int(c_hits[-1]) + 1)
    box_state[3] = max(box_state[3], int(r_hits[-1]) + 1)

    gr = wr0
    end_r = wr0 + wh
    while gr < end_r:
        br = gr // block
        next_r = min(end_r, (br + 1) * block)
        band = mask[gr - wr0 : next_r - wr0, :]
        if band.any():
            gc = wc0
            end_c = wc0 + ww
            while gc < end_c:
                bc = gc // block
                next_c = min(end_c, (bc + 1) * block)
                if band[:, gc - wc0 : next_c - wc0].any():
                    occ.add((bc, br))
                gc = next_c
        gr = next_r
    return True


def _build_geotiff_overviews(dst, width: int, height: int) -> None:
    """Build power-of-2 internal overviews when a raster exceeds 512 px."""
    if max(width, height) <= 512:
        return
    try:
        from rasterio.enums import Resampling

        factors: list[int] = []
        factor = 2
        while max(width // factor, height // factor) > 256:
            factors.append(factor)
            factor *= 2
        if not factors:
            factors = [2]
        dst.build_overviews(factors, Resampling.average)
        dst.update_tags(ns="rio_overview", resampling="average")
    except Exception as exc:
        logger.debug("Could not build GeoTIFF overviews: %s", exc)


def write_geotiff(
    path: str | Path,
    array: np.ndarray,
    transform: Affine,
    crs: str | None = None,
    nodata: float = NODATA,
    metadata: dict | None = None,
) -> None:
    """Writes a single-band float32 GeoTIFF.

    Deflate + floating point predictor: much smaller files and faster I/O
    (write, merge, re-read on re-runs) at the cost of cheap CPU. When
    ``metadata`` (a provenance document) is given it is embedded as a
    dataset tag, best-effort.
    """
    import json

    import rasterio
    from rasterio.crs import CRS

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    crs_obj = None
    if crs:
        try:
            crs_obj = CRS.from_user_input(crs)
        except Exception:
            crs_obj = None
    extra_opts: dict[str, object] = {}
    if array.shape[0] >= 256 and array.shape[1] >= 256:
        extra_opts.update({"tiled": True, "blockxsize": 256, "blockysize": 256})
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs=crs_obj,
        transform=transform,
        nodata=nodata,
        compress="deflate",
        predictor="3",
        zlevel=1,
        **extra_opts,
        **GTIFF_CREATION,
    ) as dst:
        dst.write(array.astype(np.float32), 1)
        vbox, vocc, vfin = _array_valid_box_and_occ(
            array, nodata, _DEFAULT_OCC_BLOCK
        )
        _stamp_valid_metadata(
            dst,
            int(array.shape[1]),
            int(array.shape[0]),
            nodata,
            vbox,
            vocc,
            _DEFAULT_OCC_BLOCK,
            all_finite=vfin,
        )
        _build_geotiff_overviews(dst, int(array.shape[1]), int(array.shape[0]))
        if metadata:
            try:
                dst.update_tags(
                    **{"lynceus_provenance": json.dumps(metadata, ensure_ascii=True)}
                )
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Could not write GeoTIFF provenance tag: %s", exc)


def load_dem_masked(
    path: str | Path,
    fallback_nodata: float = NODATA,
) -> tuple:
    """Read a DEM honoring the file's own NODATA tag (plus NaN, always).

    External rasters tag voids their own way (``-3.4e38``, untagged zeros,
    NaN...): comparing against a fixed default treats voids as valid ground
    and Horn happily computes ~90-degree slopes over them, so products show
    data outside the scanned zone. The returned array is float64 with every
    invalid cell remapped to ``fallback_nodata``; the output nodata is always
    the fallback, keeping downstream math and file tags on the house
    convention. Returns ``(array, transform, crs_str, nodata)``.
    """
    import rasterio

    from lynceus.processing import raster as _raster

    with rasterio.open(str(path)) as src:
        tag = src.nodata
        _raster._guard_raster_alloc(src.width, src.height, 1, path)
        raw = src.read(1).astype(np.float64)
        transform, crs_str = src.transform, (
            str(src.crs) if src.crs else None
        )
    valid = np.isfinite(raw)
    if tag is not None:
        try:
            valid &= raw != float(tag)
        except (TypeError, ValueError):
            pass
    work = np.where(valid, raw, float(fallback_nodata))
    return work, transform, crs_str, float(fallback_nodata)


def read_geotiff(
    path: str | Path,
) -> tuple[np.ndarray, Affine, str | None]:
    """Read band 1 and return (array, transform, crs_str)."""
    import rasterio

    from lynceus.processing import raster as _raster

    with rasterio.open(str(path)) as src:
        _raster._guard_raster_alloc(src.width, src.height, 1, path)
        array = src.read(1).astype(np.float32)
        return array, src.transform, (str(src.crs) if src.crs else None)


def read_geotiff_bands(
    path: str | Path, indices: list[int] | tuple[int, ...],
) -> tuple[np.ndarray, Affine, str | None]:
    """Read selected 1-based bands and return ((bands, h, w), transform, crs).

    Raises RuntimeError on missing files, out-of-range indices or unreadable
    data (fail loud: a vegetation index on the wrong bands is worse than
    no index).
    """
    import rasterio

    from lynceus.processing import raster as _raster

    indices = [int(i) for i in indices]
    if not indices or any(i < 1 for i in indices):
        raise RuntimeError(
            f"Band indices must be 1-based positives: {list(indices)}"
        )
    try:
        with rasterio.open(str(path)) as src:
            count = src.count
            bad = [i for i in indices if i > count]
            if bad:
                raise RuntimeError(
                    f"{Path(path).name} has {count} band(s); "
                    f"no such band(s): {bad}"
                )
            _raster._guard_raster_alloc(src.width, src.height, len(indices), path)
            array = src.read(indices).astype(np.float32)
            return array, src.transform, (str(src.crs) if src.crs else None)
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Cannot read bands {list(indices)} from {Path(path).name} ({exc})"
        ) from exc


def _crop_to_valid(
    array: np.ndarray, transform: Affine, nodata: float
) -> tuple[np.ndarray, Affine]:
    """Crops to the bbox of valid cells: there is nothing outside the scan.

    Returns (cropped_array, offset_transform); with no valid data returns
    the input as-is.
    """
    valid = array != nodata
    if not valid.any():
        return array, transform
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    r0, c0 = int(rows[0]), int(cols[0])
    r1, c1 = int(rows[-1]) + 1, int(cols[-1]) + 1
    return array[r0:r1, c0:c1], transform * Affine.translation(c0, r0)


def _valid_bounds(
    array: np.ndarray, transform: Affine, nodata: float
) -> tuple[float, float, float, float] | None:
    """World bounds (left, bottom, right, top) of the valid area, or None."""
    valid = array != nodata
    if not valid.any():
        return None
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    t_win = transform * Affine.translation(int(cols[0]), int(rows[0]))
    n_cols = int(cols[-1]) - int(cols[0]) + 1
    n_rows = int(rows[-1]) - int(rows[0]) + 1
    return (
        t_win.c,
        t_win.f + n_rows * t_win.e,
        t_win.c + n_cols * t_win.a,
        t_win.f,
    )


def align_to_grid(
    array: np.ndarray,
    transform: Affine,
    shape: tuple[int, int],
    target_transform: Affine,
    fill: float,
) -> np.ndarray:
    """Remaps an array onto the target grid (same cell and alignment).

    The mosaics derive from the same tiler grid: only the crop changes,
    so an integer cell offset suffices; uncovered areas keep the fill.
    """
    out = np.full(shape, fill, dtype=array.dtype)
    inv = ~target_transform
    c_off, r_off = inv * (transform.c, transform.f)
    c0, r0 = int(round(float(c_off))), int(round(float(r_off)))
    h, w = array.shape
    dc0, dr0 = max(0, c0), max(0, r0)
    dc1, dr1 = min(shape[1], c0 + w), min(shape[0], r0 + h)
    if dc1 <= dc0 or dr1 <= dr0:
        return out
    out[dr0:dr1, dc0:dc1] = array[dr0 - r0 : dr1 - r0, dc0 - c0 : dc1 - c0]
    return out


def merge_geotiffs(
    paths: list[str | Path],
    crs: str | None,
    out_path: str | Path,
    nodata: float = NODATA,
    metadata: dict | None = None,
    return_array: bool = False,
    method: str = "first",
):
    """Merges aligned GeoTIFFs (exact mosaic, no resampling) into a single one.

    The mosaic is cropped to the data bbox: tile-grid margins without points
    are left outside the file. ``metadata`` is forwarded to ``write_geotiff``.
    With ``return_array=True`` the merged (cropped) array is returned instead
    of written, so barriers can post-process before the single write:
    ``(array, transform, crs)``. ``method`` selects the overlap winner
    (``first``/``last``/``min``/``max``, passed to ``rasterio.merge``).
    """
    datasets = [str(p) for p in paths]
    if not datasets:
        raise ValueError("No tile rasters to merge")
    crs = crs or None
    dest, transform = rio_merge(datasets, nodata=nodata, dtype="float32",
                                method=method)
    cropped, crop_transform = _crop_to_valid(dest[0], transform, nodata)
    if return_array:
        return cropped, crop_transform, crs
    write_geotiff(
        out_path, cropped, crop_transform, crs=crs, nodata=nodata, metadata=metadata
    )
    return str(out_path)


def _mosaic_plan(sources: list[str | Path]) -> dict:
    """Shared mosaic introspection: homogeneity, union grid, placements.

    Returns a plan dict (sorted sources, union extent, per-source integer
    pixel offsets, WKT, dtypes) or ``{"skipped": reason}`` on any mismatch —
    the multi-CRS edge included. One planner feeds the VRT writer, the
    windowed merger and the fit checks, so all three agree on what "same
    grid" means. Pixel data is never read here.
    """
    import rasterio

    ordered = sorted({str(Path(s)) for s in sources})
    if not ordered:
        return {"skipped": "no sources"}
    def _read_info(src_path: str) -> dict:
        with rasterio.open(src_path) as src:
            tags = src.tags()
            return {
                "path": src_path,
                "width": int(src.width),
                "height": int(src.height),
                "transform": src.transform,
                "crs": src.crs,
                "dtypes": tuple(src.dtypes),
                "count": int(src.count),
                "nodata": src.nodata,
                "blocks": [tuple(b) for b in src.block_shapes],
                "_valid_box_tag": tags.get(_VALID_BOX_TAG),
            }

    try:
        if len(ordered) >= 32:
            workers = min(4, max(1, (os.cpu_count() or 4) // 2))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                infos = list(ex.map(_read_info, ordered))
        else:
            infos = [_read_info(src_path) for src_path in ordered]
    except Exception as exc:
        return {"skipped": f"unreadable source ({exc})"}
    first = infos[0]
    if first["crs"] is None:
        return {"skipped": "sources carry no CRS"}
    try:
        if not first["crs"].is_projected:
            return {"skipped": "geographic CRS has no meter grid"}
    except Exception:
        return {"skipped": "unusable CRS"}
    for info in infos[1:]:
        if info["crs"] != first["crs"]:
            return {"skipped": "CRS differs between sources"}
    res_x = abs(float(first["transform"].a))
    res_y = abs(float(first["transform"].e))
    if not (res_x > 0 and res_y > 0):
        return {"skipped": "degenerate resolution"}
    for info in infos[1:]:
        t = info["transform"]
        if not (
            math.isclose(abs(float(t.a)), res_x, rel_tol=1e-9)
            and math.isclose(abs(float(t.e)), res_y, rel_tol=1e-9)
        ):
            return {"skipped": "resolution differs between sources"}
        if info["dtypes"] != first["dtypes"]:
            return {"skipped": "dtype differs between sources"}
        if info["count"] != first["count"]:
            return {"skipped": "band count differs between sources"}
        if (info["nodata"] is None) != (first["nodata"] is None) or (
            info["nodata"] is not None
            and info["nodata"] != first["nodata"]
        ):
            return {"skipped": "nodata differs between sources"}
    try:
        gdal_dtype = [_GDAL_DTYPE[d] for d in first["dtypes"]]
    except KeyError:
        return {"skipped": f"unsupported dtype {first['dtypes']}"}
    west = min(i["transform"].c for i in infos)
    north = max(i["transform"].f for i in infos)
    east = max(i["transform"].c + i["transform"].a * i["width"]
               for i in infos)
    south = min(i["transform"].f + i["transform"].e * i["height"]
                for i in infos)
    width = int(round((east - west) / res_x))
    height = int(round((north - south) / res_y))
    if width <= 0 or height <= 0:
        return {"skipped": "empty union extent"}
    placements = []
    for info in infos:
        t = info["transform"]
        x_off = (t.c - west) / res_x
        y_off = (north - t.f) / res_y
        if abs(x_off - round(x_off)) > 1e-6 or abs(y_off - round(y_off)) > 1e-6:
            return {"skipped": "sources are not grid-aligned"}
        placements.append((int(round(x_off)), int(round(y_off))))
    try:
        wkt = first["crs"].to_wkt()
    except Exception as exc:
        return {"skipped": f"CRS has no WKT ({exc})"}
    return {
        "sources": ordered,
        "infos": infos,
        "width": width,
        "height": height,
        "west": west,
        "north": north,
        "res_x": res_x,
        "res_y": res_y,
        "crs": first["crs"],
        "wkt": wkt,
        "nodata": first["nodata"],
        "dtypes": first["dtypes"],
        "gdal_dtype": gdal_dtype,
        "count": first["count"],
        "placements": placements,
    }


def build_vrt_mosaic(
    sources: list[str | Path], out_path: str | Path
) -> dict:
    """Assemble a mosaic VRT over same-grid rasters without copying bytes.

    The VRT references every source with a relative path, so the file stays
    valid wherever the session folder moves and rebuilding it is
    byte-identical (sorted sources, fixed formatting). Reading through the
    VRT matches :func:`merge_geotiffs` with ``method="first"``: sources are
    listed bottom-to-top in reverse-sorted order so the first-sorted source
    wins overlaps, and void pixels fall through to the source beneath
    (``VRTComplexSource`` + NODATA) exactly like the physical merge. The
    merge crops to valid bounds while the VRT keeps the union, so the two
    agree on the common region, not on the canvas size.

    Homogeneity is enforced (projected CRS, resolution, dtype, band count,
    nodata tag, integer grid alignment); any mismatch — the multi-CRS edge
    included — returns ``{"skipped": reason}`` instead of writing a wrong
    mosaic. Success returns ``{"file": str(out_path)}``.
    """
    import os
    import xml.etree.ElementTree as ET

    plan = _mosaic_plan(sources)
    if "skipped" in plan:
        return plan
    ordered = plan["sources"]
    infos = plan["infos"]
    width, height = plan["width"], plan["height"]
    west, north = plan["west"], plan["north"]
    res_x, res_y = plan["res_x"], plan["res_y"]
    wkt = plan["wkt"]
    gdal_dtype = plan["gdal_dtype"]
    placements = plan["placements"]
    out_path = Path(out_path)
    try:
        rels = [
            Path(os.path.relpath(p, out_path.parent)).as_posix()
            for p in ordered
        ]
    except ValueError as exc:
        return {"skipped": f"sources outside the session ({exc})"}

    root = ET.Element(
        "VRTDataset", {"rasterXSize": str(width), "rasterYSize": str(height)})
    srs = ET.SubElement(root, "SRS")
    srs.text = wkt
    gt = ET.SubElement(root, "GeoTransform")
    gt.text = (
        f"{west:.16g}, {res_x:.16g}, 0, {north:.16g}, 0, {-res_y:.16g}")
    nodata = plan["nodata"]
    for band in range(1, plan["count"] + 1):
        band_el = ET.SubElement(root, "VRTRasterBand", {
            "dataType": gdal_dtype[band - 1], "band": str(band)})
        if nodata is not None:
            nd = ET.SubElement(band_el, "NoDataValue")
            nd.text = repr(float(nodata))
        # Reverse-sorted: the VRT renders later sources on top, so the
        # first-sorted source wins overlaps (merge_geotiffs method="first").
        # ComplexSource + NODATA makes the winner's void pixels transparent
        # so the source beneath shows through; SimpleSource would stamp its
        # NODATA over valid data (stitch gaps along segment overlaps).
        for info, rel, (x_off, y_off) in reversed(
            list(zip(infos, rels, placements, strict=False))
        ):
            src_el = ET.SubElement(
                band_el,
                "ComplexSource" if nodata is not None else "SimpleSource",
            )
            fn = ET.SubElement(
                src_el, "SourceFilename", {"relativeToVRT": "1"})
            fn.text = rel
            sb = ET.SubElement(src_el, "SourceBand")
            sb.text = str(band)
            bw, bh = info["blocks"][band - 1]
            ET.SubElement(src_el, "SourceProperties", {
                "RasterXSize": str(info["width"]),
                "RasterYSize": str(info["height"]),
                "DataType": gdal_dtype[band - 1],
                "BlockXSize": str(min(bw, info["width"])),
                "BlockYSize": str(min(bh, info["height"])),
            })
            ET.SubElement(src_el, "SrcRect", {
                "xOff": "0", "yOff": "0",
                "xSize": str(info["width"]), "ySize": str(info["height"])})
            ET.SubElement(src_el, "DstRect", {
                "xOff": str(x_off), "yOff": str(y_off),
                "xSize": str(info["width"]), "ySize": str(info["height"])})
            if nodata is not None:
                nd_src = ET.SubElement(src_el, "NODATA")
                nd_src.text = repr(float(nodata))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree)
    tree.write(str(out_path), encoding="utf-8", xml_declaration=True)
    return {"file": str(out_path)}


def _scan_strip_batch(
    path: str,
    nodata,
    width: int,
    height: int,
    starts: list[int],
    strip: int,
    block: int | None,
) -> tuple[tuple[int, int, int, int] | None, set[tuple[int, int]], bool]:
    """Scan a subset of row strips using one thread-local rasterio reader."""
    import rasterio
    from rasterio.windows import Window

    r0, c0 = height, width
    r1, c1 = -1, -1
    occ: set[tuple[int, int]] = set()
    ncb = (width + block - 1) // block if block else 0
    all_fin = True
    with rasterio.open(path) as src:
        for start in starts:
            rows = min(strip, height - start)
            arr = src.read(1, window=Window(0, start, width, rows))
            mask, chunk_fin = _valid_mask(arr, nodata)
            if not chunk_fin:
                all_fin = False
            if not mask.any():
                continue
            hit_rows = np.flatnonzero(mask.any(axis=1)) + start
            hit_cols = np.flatnonzero(mask.any(axis=0))
            r0 = min(r0, int(hit_rows[0]))
            r1 = max(r1, int(hit_rows[-1]))
            c0 = min(c0, int(hit_cols[0]))
            c1 = max(c1, int(hit_cols[-1]))
            if block:
                br = start // block
                for bc in range(ncb):
                    if mask[:, bc * block : min(width, (bc + 1) * block)].any():
                        occ.add((bc, br))
    box = (c0, r0, c1 + 1, r1 + 1) if r1 >= 0 else None
    return box, occ, all_fin


def _valid_box_streaming(path: str, nodata, strip: int = 1024):
    """Pixel box (c0, r0, c1, r1, exclusive) of valid band-1 cells, or None.

    Uses embedded self-validating ``lynceus_valid_box`` metadata when present
    and falls back to bounded strip streaming (threaded on tall rasters).
    """
    import rasterio

    with rasterio.open(path) as src:
        width, height = int(src.width), int(src.height)
        tags = src.tags()
    hit, tag_box = _read_valid_box_tag(
        tags.get(_VALID_BOX_TAG), width, height, nodata
    )
    if hit:
        return tag_box

    starts = list(range(0, height, strip))
    if len(starts) >= 4:
        workers = min(4, max(1, (os.cpu_count() or 4) // 2))
        batches = [starts[i::workers] for i in range(workers) if starts[i::workers]]
        with ThreadPoolExecutor(max_workers=len(batches)) as ex:
            parts = list(
                ex.map(
                    lambda s: _scan_strip_batch(
                        path, nodata, width, height, s, strip, None
                    ),
                    batches,
                )
            )
    else:
        parts = [_scan_strip_batch(path, nodata, width, height, starts, strip, None)]
    valid_boxes = [p[0] for p in parts if p[0] is not None]
    if not valid_boxes:
        return None
    return (
        min(b[0] for b in valid_boxes),
        min(b[1] for b in valid_boxes),
        max(b[2] for b in valid_boxes),
        max(b[3] for b in valid_boxes),
    )


def _valid_box_and_occ_streaming(
    path: str, nodata, block: int = _DEFAULT_OCC_BLOCK
) -> tuple[tuple[int, int, int, int] | None, set[tuple[int, int]], int, bool]:
    """Return ``(valid_box, occ_set, block_size, all_finite)`` in zero or one pass."""
    import rasterio

    with rasterio.open(path) as src:
        width, height = int(src.width), int(src.height)
        tags = src.tags()
    hit_box, tag_box = _read_valid_box_tag(
        tags.get(_VALID_BOX_TAG), width, height, nodata
    )
    occ_dec = _decode_valid_occ(tags.get(_VALID_OCC_TAG), width, height, nodata)
    if hit_box and occ_dec is not None:
        doc_fin, _ = _read_valid_box_tag(
            tags.get(_VALID_BOX_TAG), width, height, nodata, require_finite=True
        )
        return tag_box, occ_dec[0], occ_dec[1], doc_fin

    starts = list(range(0, height, block))
    if len(starts) >= 4:
        workers = min(4, max(1, (os.cpu_count() or 4) // 2))
        batches = [starts[i::workers] for i in range(workers) if starts[i::workers]]
        with ThreadPoolExecutor(max_workers=len(batches)) as ex:
            parts = list(
                ex.map(
                    lambda s: _scan_strip_batch(
                        path, nodata, width, height, s, block, block
                    ),
                    batches,
                )
            )
    else:
        parts = [_scan_strip_batch(path, nodata, width, height, starts, block, block)]
    valid_boxes = [p[0] for p in parts if p[0] is not None]
    occ: set[tuple[int, int]] = set()
    all_fin = True
    for _, sub_occ, sub_fin in parts:
        occ |= sub_occ
        all_fin &= sub_fin
    if not valid_boxes:
        return None, occ, block, all_fin
    box = (
        min(b[0] for b in valid_boxes),
        min(b[1] for b in valid_boxes),
        max(b[2] for b in valid_boxes),
        max(b[3] for b in valid_boxes),
    )
    return box, occ, block, all_fin


def _mosaic_source_boxes(plan: dict, nodata) -> list:
    """Per-source valid boxes in union pixels (void sources omitted).

    Reads embedded valid-box tags first (zero pixel decompression) and scans
    only untagged sources concurrently across threads.
    """
    boxes = []
    missing: list[tuple[str, tuple[int, int]]] = []
    for info, (ox, oy) in zip(plan["infos"], plan["placements"], strict=False):
        hit, tag_box = _read_valid_box_tag(
            info.get("_valid_box_tag"), info["width"], info["height"], nodata
        )
        if hit:
            if tag_box is not None:
                boxes.append(
                    (
                        tag_box[0] + ox,
                        tag_box[1] + oy,
                        tag_box[2] + ox,
                        tag_box[3] + oy,
                    )
                )
        else:
            missing.append((info["path"], (ox, oy)))
    if missing:
        if len(missing) >= 8:
            workers = min(6, max(1, (os.cpu_count() or 4) // 2))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                scanned = list(
                    ex.map(lambda item: _valid_box_streaming(item[0], nodata), missing)
                )
        else:
            scanned = [_valid_box_streaming(item[0], nodata) for item in missing]
        for (_, (ox, oy)), box in zip(missing, scanned, strict=True):
            if box is not None:
                boxes.append(
                    (box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)
                )
    return boxes


def _box_hits(box, c0: int, r0: int, c1: int, r1: int) -> bool:
    """Whether a half-open pixel box intersects ``(c0, r0, c1, r1)``."""
    return box[0] < c1 and box[2] > c0 and box[1] < r1 and box[3] > r0


def _mosaic_valid_box(plan: dict, nodata) -> tuple | None:
    """Union of the sources' valid boxes in union pixels, or None.

    Merged validity is the union of source validity (first-wins keeps any
    valid cell), so this box is exactly what the direct merge crops to.
    """
    boxes = _mosaic_source_boxes(plan, nodata)
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def _open_tiled_output(path: Path, width: int, height: int, transform,
                       crs, nodata, count: int, dtype: str,
                       metadata: dict | None = None,
                       num_threads: str | int | None = None,
                       blocksize: int = 256,
                       zlevel: int = 1):
    """Create a tiled, compressed GeoTIFF for windowed writes."""
    import rasterio
    from rasterio.crs import CRS

    crs_obj = None
    if crs is not None and not hasattr(crs, "to_wkt"):
        try:
            crs_obj = CRS.from_user_input(crs)
        except Exception:
            crs_obj = None
    else:
        crs_obj = crs
    predictor = 3 if np.dtype(dtype).kind == "f" else 2
    if num_threads is None:
        if os.environ.get("OMP_NUM_THREADS") == "1":
            gdal_threads = str(min(4, max(1, (os.cpu_count() or 4) // 2)))
        else:
            gdal_threads = "ALL_CPUS"
    else:
        gdal_threads = str(num_threads)
    bsize = max(16, int(blocksize))
    return rasterio.open(
        str(path), "w", driver="GTiff", height=height, width=width,
        count=count, dtype=dtype, crs=crs_obj, transform=transform,
        nodata=nodata, tiled=True, blockxsize=bsize, blockysize=bsize,
        compress="deflate", predictor=predictor, zlevel=int(zlevel),
        sparse_ok=True, num_threads=gdal_threads,
        **GTIFF_CREATION,
    )


def _stamp_provenance_tag(dst, metadata: dict | None) -> None:
    import json

    if not metadata:
        return
    try:
        dst.update_tags(
            **{"lynceus_provenance": json.dumps(metadata, ensure_ascii=True)})
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Could not stamp GeoTIFF provenance tag: %s", exc)


def _raster_shape(path: str | Path):
    """Cheap (width, height, transform, crs, nodata) without pixel reads."""
    import rasterio

    with rasterio.open(str(path)) as src:
        return (int(src.width), int(src.height), src.transform, src.crs,
                src.nodata)
