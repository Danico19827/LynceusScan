# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Fetch Basemap Orthomosaic (high-res georeferenced RGB GeoTIFF from XYZ tiles)."""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.imagery.fetch_basemap_ortho"
NODE_NAME = "Fetch Basemap Orthomosaic"
NODE_CATEGORY = "Geospatial/Imagery"
NODE_SUBCATEGORY = "Source"

NODE_DESCRIPTION = (
    "<b>Fetch Basemap Orthomosaic</b> -- High-Resolution RGB Orthomosaic GeoTIFF<br><br>"
    "Downloads and stitches georeferenced high-resolution XYZ basemap imagery "
    "(<b>Esri World Imagery &lt;1 m</b>, EOX Sentinel-2 10 m, OpenStreetMap, OpenTopoMap, "
    "or CyclOSM) clipped to any connected <b>AOI</b> vector or raster.<br><br>"
    "<b>How it works:</b> Fetches only the map tiles covering your study area, warps "
    "them cleanly into your project's metric CRS (or auto UTM), optionally clips to "
    "the exact polygon outline, and outputs a ready-to-use 3-band RGB GeoTIFF.<br><br>"
    "<b>Tips:</b> Visual RGB only (no NIR/SWIR bands) — ideal as a high-res backdrop "
    "for <b>Terrain Mesh 3D</b> overlays, QGIS maps, or RGB indices (<i>VARI</i> / <i>GLI</i>)."
)

INPUTS = (
    PortDef(
        PortType.DATA,
        name="AOI",
        required=True,
        accepts=(PortType.VECTOR, PortType.RASTER),
    ),
)
OUTPUTS = (PortDef(PortType.RASTER, name="Orthomosaic"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_fetch_basemap_ortho",
    "requires_network": True,
    "input_ports": ("data",),
    "output_files": {"raster": "orthomosaic.tif"},
    "output_port": "raster",
    "output_globs": ("orthomosaic.tif", "orthomosaic.bands.json"),
    "qml": {"orthomosaic.tif": "rgb"},
    "memory_factor": 2.0,
    "config_schema": {
        "basemap": {
            "type": "str",
            "default": "satellite",
            "label": "Basemap source",
            "options": [
                ("Satellite Hi-Res (Esri World Imagery)", "satellite"),
                ("Satellite 10 m (EOX Sentinel-2 Cloudless)", "satellite_eox"),
                ("Satellite Daily (NASA VIIRS)", "satellite_daily"),
                ("Streets (OpenStreetMap)", "osm"),
                ("Topographic (OpenTopoMap)", "topo"),
                ("Terrain & Paths (CyclOSM)", "cyclosm"),
            ],
            "option_hints": {
                "satellite": "Sub-meter high-resolution RGB satellite/aerial mosaic (visual RGB only).",
                "satellite_eox": "Cloud-free 10 m Sentinel-2 annual RGB mosaic.",
                "satellite_daily": "Daily global NASA VIIRS true-color pass (~250 m, ideal for exact event dates & active fires, Z1-9).",
                "osm": "Crisp OpenStreetMap street & label map.",
                "topo": "Topographic map with contours and terrain shading.",
                "cyclosm": "Detailed terrain, trails, and elevation shading.",
            },
            "description": "Public XYZ tile provider used to build the georeferenced RGB orthomosaic.",
            "group": "Source",
        },
        "date": {
            "type": "str",
            "default": "",
            "label": "Imagery date (YYYY-MM-DD, blank = latest)",
            "description": (
                "Optional historical capture date (YYYY-MM-DD or YYYY). Esri uses the "
                "nearest Wayback archive release; EOX Sentinel-2 selects annual mosaic "
                "(2018-2024). Leave blank for latest."
            ),
            "group": "Source",
        },
        "zoom": {
            "type": "int",
            "default": 16,
            "minimum": 0,
            "maximum": 18,
            "step": 1,
            "label": "Zoom level (1-18, 0 = Auto)",
            "description": (
                "XYZ tile zoom level (1-18). Keeps constant sharp detail across any "
                "territory size via windowed streaming. Set to 0 only if you want "
                "legacy auto-zoom."
            ),
            "impact": "Z16 (~2.4 m/px), Z17 (~1.2 m/px), Z18 (~0.6 m/px). Larger areas stream in chunks with low RAM.",
            "group": "Resolution",
        },
        "max_tiles": {
            "type": "int",
            "default": 256,
            "minimum": 16,
            "maximum": 2048,
            "step": 32,
            "label": "Auto-zoom tile budget",
            "description": "Maximum number of 256x256 tiles fetched when Zoom is set to 0 (Auto).",
            "impact": "Only applies when Zoom is set to 0 (Auto); fixed zoom levels never downgrade resolution.",
            "group": "Resolution",
            "advanced": True,
        },
        "clip_to_aoi": {
            "type": "bool",
            "default": True,
            "label": "Clip strictly to AOI outline",
            "description": "Mask pixels outside the connected AOI polygon or valid (non-NoData) raster footprint to NoData (transparent).",
            "group": "Area",
        },
        "target_crs": {
            "type": "str",
            "default": "",
            "label": "Target CRS (blank = match AOI / auto UTM)",
            "description": "Optional output EPSG code (leave blank to match your AOI CRS or local UTM).",
            "group": "Grid",
        },
    },
}

_TILE_SIZE = 256
_WIN_SIZE = 2048
_TILE_CACHE_CAP = 512
_PREFETCH_CHUNKS = 3
_HTTP_WORKERS = 48


def pick_ortho_zoom(
    lonlat_bounds: tuple[float, float, float, float],
    *,
    requested_zoom: int = 0,
    max_tiles: int = 256,
) -> tuple[int, int, int, int, int]:
    """Return ``(zoom, tx_min, tx_max, ty_min, ty_max)`` covering *lonlat_bounds*."""
    from lynceus.ui.viewers.basemap import _lonlat_to_tile

    lon0, lat0, lon1, lat1 = (float(v) for v in lonlat_bounds)
    if requested_zoom > 0:
        z = max(1, min(18, int(requested_zoom)))
        x0, y1 = _lonlat_to_tile(lon0, lat0, z)
        x1, y0 = _lonlat_to_tile(lon1, lat1, z)
        return z, min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)

    cap = max(4, int(max_tiles))
    best = (1, 0, 0, 0, 0)
    for z in range(18, 0, -1):
        x0, y1 = _lonlat_to_tile(lon0, lat0, z)
        x1, y0 = _lonlat_to_tile(lon1, lat1, z)
        tx_min, tx_max = min(x0, x1), max(x0, x1)
        ty_min, ty_max = min(y0, y1), max(y0, y1)
        count = (tx_max - tx_min + 1) * (ty_max - ty_min + 1)
        best = (z, tx_min, tx_max, ty_min, ty_max)
        if count <= cap:
            return best
    return best


def barrier_fetch_basemap_ortho(ctx: dict) -> dict:
    """Stream, warp, and clip an XYZ basemap into a full-resolution RGB GeoTIFF."""
    import numpy as np
    from affine import Affine
    from rasterio.features import geometry_mask
    from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.download_progress import report_download_progress
    from lynceus.processing.imagery import (
        _resolve_stac_aoi,
        write_bands_sidecar,
    )
    from lynceus.processing.raster_io import _open_tiled_output
    from lynceus.ui.viewers.basemap import (
        _WEBMERCATOR_HALF,
        KeepAliveTileClient,
        _decode_tile_rgb,
        _fetch_tile_bytes,
        _lonlat_to_tile,
        _tile_bounds_3857,
        get_basemap_preset,
        resolve_basemap_template,
    )

    basemap_id = str(ctx.get("basemap", "satellite") or "satellite").strip()
    date_str = str(ctx.get("date", "") or "").strip()
    preset = get_basemap_preset(basemap_id)
    url_template, attribution = resolve_basemap_template(
        basemap_id,
        date_str,
        wayback_releases=ctx.get("_wayback_releases"),
    )
    if not url_template:
        raise RuntimeError(
            f"{NODE_NAME}: unsupported basemap source {basemap_id!r}."
        )

    bbox_wgs84, target_crs, native_bounds, clip_geoms = _resolve_stac_aoi(ctx)
    raw_zoom = ctx.get("zoom")
    req_zoom = 16 if raw_zoom is None else int(raw_zoom)
    max_tiles = int(ctx.get("max_tiles", 256) or 256)
    clip_to_aoi = bool(ctx.get("clip_to_aoi", True))
    custom_fetcher = ctx.get("_tile_fetcher")

    if req_zoom > 0:
        zoom = max(1, min(preset.max_zoom, req_zoom))
    else:
        zoom, *_ = pick_ortho_zoom(
            bbox_wgs84, requested_zoom=0, max_tiles=max_tiles
        )
        zoom = min(zoom, preset.max_zoom)

    if native_bounds is not None:
        dst_minx, dst_miny, dst_maxx, dst_maxy = native_bounds
    else:
        dst_minx, dst_miny, dst_maxx, dst_maxy = transform_bounds(
            "EPSG:4326", target_crs, *bbox_wgs84, densify_pts=8
        )

    # Full native tile ground resolution across the entire territory (no pixel cap).
    merc_bounds = transform_bounds(
        "EPSG:4326", "EPSG:3857", *bbox_wgs84, densify_pts=8
    )
    tile_mpp_merc = (2.0 * _WEBMERCATOR_HALF) / (_TILE_SIZE * (1 << zoom))
    dst_w = max(16, int(round((merc_bounds[2] - merc_bounds[0]) / max(tile_mpp_merc, 1e-6))))
    dst_h = max(16, int(round((merc_bounds[3] - merc_bounds[1]) / max(tile_mpp_merc, 1e-6))))

    dst_tr = Affine(
        (dst_maxx - dst_minx) / dst_w,
        0.0,
        dst_minx,
        0.0,
        -(dst_maxy - dst_miny) / dst_h,
        dst_maxy,
    )

    prep_clip = None
    prep_clip_3857 = None
    if clip_to_aoi and clip_geoms:
        try:
            from shapely.geometry import (
                box as shapely_box,
                mapping as shapely_mapping,
                shape as shapely_shape,
            )
            from shapely.ops import unary_union
            from shapely.prepared import prep as shapely_prep

            clip_union = unary_union([shapely_shape(g) for g in clip_geoms])
            prep_clip = shapely_prep(clip_union)
            try:
                clip_3857_geojson = transform_geom(
                    target_crs, "EPSG:3857", shapely_mapping(clip_union)
                )
                prep_clip_3857 = shapely_prep(shapely_shape(clip_3857_geojson))
            except Exception:
                prep_clip_3857 = None
        except Exception:
            prep_clip = None
            prep_clip_3857 = None

    windows: list[tuple[int, int, int, int, bool]] = []
    for r0 in range(0, dst_h, _WIN_SIZE):
        bh = min(_WIN_SIZE, dst_h - r0)
        for c0 in range(0, dst_w, _WIN_SIZE):
            bw = min(_WIN_SIZE, dst_w - c0)
            is_interior = False
            if prep_clip is not None:
                wx0, wy1 = dst_tr * (c0, r0)
                wx1, wy0 = dst_tr * (c0 + bw, r0 + bh)
                w_box = shapely_box(min(wx0, wx1), min(wy0, wy1), max(wx0, wx1), max(wy0, wy1))
                if not prep_clip.intersects(w_box):
                    continue
                is_interior = bool(prep_clip.contains(w_box))
            windows.append((c0, r0, bw, bh, is_interior))

    if not windows:
        raise RuntimeError(
            f"{NODE_NAME}: connected AOI polygon has empty intersection with output grid."
        )

    dl_label = f"{preset.label} ({date_str}, Z{zoom})" if date_str else f"{preset.label} (Z{zoom})"
    total_win = len(windows)
    report_download_progress(
        ctx, dl_label, 0, total_win, unit="chunks", force=True
    )

    out_path = Path(scoped_file(ctx, "orthomosaic.tif"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    prov_doc = provenance.build_provenance(ctx, "orthomosaic.tif")

    any_tile = False
    seen_tiles: set[tuple[int, int]] = set()
    pad_x = 2.0 * abs(dst_tr.a)
    pad_y = 2.0 * abs(dst_tr.e)
    pad_3857 = 4.0 * tile_mpp_merc
    warp_threads = min(4, max(1, os.cpu_count() or 2))

    chunk_coords_list: list[list[tuple[int, int]]] = []
    chunk_win_trs: list[Affine] = []
    for c0, r0, bw, bh, is_interior in windows:
        win_tr = dst_tr * Affine.translation(c0, r0)
        chunk_win_trs.append(win_tr)
        wx0, wy1 = win_tr * (0, 0)
        wx1, wy0 = win_tr * (bw, bh)
        lon0, lat0, lon1, lat1 = transform_bounds(
            target_crs,
            "EPSG:4326",
            min(wx0, wx1) - pad_x,
            min(wy0, wy1) - pad_y,
            max(wx0, wx1) + pad_x,
            max(wy0, wy1) + pad_y,
            densify_pts=8,
        )
        w_tx0, w_ty1 = _lonlat_to_tile(lon0, lat0, zoom)
        w_tx1, w_ty0 = _lonlat_to_tile(lon1, lat1, zoom)
        w_tx_min, w_tx_max = min(w_tx0, w_tx1), max(w_tx0, w_tx1)
        w_ty_min, w_ty_max = min(w_ty0, w_ty1), max(w_ty0, w_ty1)

        coords: list[tuple[int, int]] = []
        for ty in range(w_ty_min, w_ty_max + 1):
            for tx in range(w_tx_min, w_tx_max + 1):
                if (not is_interior) and prep_clip_3857 is not None:
                    tb0, tb1, tb2, tb3 = _tile_bounds_3857(tx, ty, zoom)
                    tbox = shapely_box(
                        tb0 - pad_3857,
                        tb1 - pad_3857,
                        tb2 + pad_3857,
                        tb3 + pad_3857,
                    )
                    if not prep_clip_3857.intersects(tbox):
                        continue
                coords.append((tx, ty))
        chunk_coords_list.append(coords)

    tile_cache: OrderedDict[tuple[int, int], np.ndarray | None] = OrderedDict()
    inflight: dict[tuple[int, int], Future] = {}
    cache_lock = threading.Lock()

    client_ctx = (
        KeepAliveTileClient(timeout=8.0) if custom_fetcher is None else nullcontext(None)
    )

    try:
        with (
            client_ctx as http_client,
            _open_tiled_output(
                tmp_path,
                dst_w,
                dst_h,
                dst_tr,
                target_crs,
                0,
                3,
                "uint8",
                metadata=prov_doc,
                blocksize=512,
                zlevel=1,
            ) as dst,
            ThreadPoolExecutor(max_workers=_HTTP_WORKERS) as pool,
        ):
            def _fetch_and_decode(coord: tuple[int, int]) -> np.ndarray | None:
                tx, ty = coord
                url = url_template.format(z=zoom, x=tx, y=ty)
                if custom_fetcher is not None:
                    raw = custom_fetcher(url, None)
                else:
                    raw = _fetch_tile_bytes(
                        url,
                        None,
                        use_disk_cache=False,
                        http_client=http_client,
                    )
                if not raw:
                    arr = None
                else:
                    rgb = _decode_tile_rgb(raw)
                    if rgb is None:
                        arr = None
                    else:
                        th = min(rgb.shape[0], _TILE_SIZE)
                        tw = min(rgb.shape[1], _TILE_SIZE)
                        chw = np.ascontiguousarray(rgb[:th, :tw, :3].transpose(2, 0, 1))
                        # Reserve 0 as transparent NoData; clamp valid 0 -> 1 once on decode.
                        np.maximum(chw, 1, out=chw)
                        arr = chw
                with cache_lock:
                    tile_cache[coord] = arr
                    tile_cache.move_to_end(coord)
                    if len(tile_cache) > _TILE_CACHE_CAP:
                        tile_cache.popitem(last=False)
                return arr

            chunk_futures: dict[int, list[tuple[tuple[int, int], np.ndarray | None, Future | None]]] = {}

            def _submit_chunk(c_idx: int) -> None:
                if c_idx >= total_win or c_idx in chunk_futures:
                    return
                coords = chunk_coords_list[c_idx]
                entries: list[tuple[tuple[int, int], np.ndarray | None, Future | None]] = []
                with cache_lock:
                    for coord in coords:
                        seen_tiles.add(coord)
                        if coord in tile_cache:
                            tile_cache.move_to_end(coord)
                            entries.append((coord, tile_cache[coord], None))
                        else:
                            fut = inflight.get(coord)
                            if fut is None:
                                fut = pool.submit(_fetch_and_decode, coord)
                                inflight[coord] = fut
                            entries.append((coord, None, fut))
                chunk_futures[c_idx] = entries

            for pre_i in range(min(_PREFETCH_CHUNKS, total_win)):
                _submit_chunk(pre_i)

            for i in range(total_win):
                entries = chunk_futures.pop(i)
                c0, r0, bw, bh, is_interior = windows[i]
                win_tr = chunk_win_trs[i]

                resolved_tiles: list[tuple[tuple[int, int], np.ndarray]] = []
                for coord, cached_arr, fut in entries:
                    if fut is not None:
                        arr = fut.result()
                        with cache_lock:
                            inflight.pop(coord, None)
                    else:
                        arr = cached_arr
                    if arr is not None:
                        resolved_tiles.append((coord, arr))

                # Keep the network pipeline saturated ahead of CPU warp & write.
                _submit_chunk(i + _PREFETCH_CHUNKS)

                if resolved_tiles:
                    any_tile = True
                    a_tx_min = min(c[0] for c, _ in resolved_tiles)
                    a_tx_max = max(c[0] for c, _ in resolved_tiles)
                    a_ty_min = min(c[1] for c, _ in resolved_tiles)
                    a_ty_max = max(c[1] for c, _ in resolved_tiles)
                    a_nx = a_tx_max - a_tx_min + 1
                    a_ny = a_ty_max - a_ty_min + 1

                    win_mosaic = np.zeros(
                        (3, a_ny * _TILE_SIZE, a_nx * _TILE_SIZE), dtype=np.uint8
                    )
                    for (tx, ty), tile_chw in resolved_tiles:
                        col = tx - a_tx_min
                        row = ty - a_ty_min
                        th, tw = tile_chw.shape[1], tile_chw.shape[2]
                        mr0, mc0 = row * _TILE_SIZE, col * _TILE_SIZE
                        win_mosaic[:, mr0 : mr0 + th, mc0 : mc0 + tw] = tile_chw

                    m_minx, _, _, m_maxy = _tile_bounds_3857(a_tx_min, a_ty_min, zoom)
                    _, m_miny, m_maxx, _ = _tile_bounds_3857(a_tx_max, a_ty_max, zoom)
                    src_tr = Affine(
                        (m_maxx - m_minx) / win_mosaic.shape[2],
                        0.0,
                        m_minx,
                        0.0,
                        -(m_maxy - m_miny) / win_mosaic.shape[1],
                        m_maxy,
                    )
                    win_rgb = np.zeros((3, bh, bw), dtype=np.uint8)
                    reproject(
                        source=win_mosaic,
                        destination=win_rgb,
                        src_transform=src_tr,
                        src_crs="EPSG:3857",
                        dst_transform=win_tr,
                        dst_crs=target_crs,
                        resampling=Resampling.bilinear,
                        src_nodata=0,
                        dst_nodata=0,
                        num_threads=warp_threads,
                    )
                    if clip_to_aoi and clip_geoms and not is_interior:
                        outside = geometry_mask(
                            clip_geoms,
                            out_shape=(bh, bw),
                            transform=win_tr,
                            invert=False,
                        )
                        win_rgb[:, outside] = 0
                    dst.write(win_rgb, window=Window(c0, r0, bw, bh))

                report_download_progress(
                    ctx, dl_label, i + 1, total_win, unit="chunks", force=(i + 1 == total_win)
                )

            if not any_tile:
                raise RuntimeError(
                    f"{NODE_NAME}: could not download any tiles from '{preset.label}'. "
                    "Check your internet connection and try again."
                )

            dst.set_band_description(1, "Red")
            dst.set_band_description(2, "Green")
            dst.set_band_description(3, "Blue")
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    write_bands_sidecar(
        out_path,
        {
            "bands": [
                {"index": 1, "name": "red"},
                {"index": 2, "name": "green"},
                {"index": 3, "name": "blue"},
            ],
            "basemap": basemap_id,
            "date": date_str,
            "zoom": zoom,
            "attribution": attribution,
        },
    )
    res_m = abs(dst_tr.a) if not math.isnan(dst_tr.a) else 0.0
    provenance.write_sidecar(
        out_path,
        prov_doc,
        {
            "basemap": basemap_id,
            "basemap_label": preset.label,
            "date": date_str,
            "attribution": attribution,
            "zoom": zoom,
            "tiles": len(seen_tiles),
            "chunks": total_win,
            "resolution": round(res_m, 4),
            "target_crs": target_crs,
            "clipped_to_aoi": bool(clip_to_aoi and clip_geoms),
        },
    )
    return {
        "file": str(out_path),
        "kind": "RGB Orthomosaic",
        "node": NODE_ID,
        "display_name": (
            f"{preset.id.upper()} {date_str} Z{zoom} \u00b7 orthomosaic.tif"
            if date_str
            else f"{preset.id.upper()} Z{zoom} \u00b7 orthomosaic.tif"
        ),
    }
