# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- DTM generation from classified point cloud.

Tile task: rasterizes min-Z of ground points (core-masked) per tile.
Barrier task: merges all DTM tiles, applies hole-filling and smoothing.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

from lynceus.nodes._point_source import clean_crs, point_src
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.lidar.terrain.generate_dtm"
NODE_NAME = "Generate DTM"
NODE_CATEGORY = "Geospatial/LiDAR"

NODE_SUBCATEGORY = "Terrain"

NODE_DESCRIPTION = (
    "<b>Generate DTM</b> -- Bare-Earth Elevation Model<br><br>"
    "Creates a terrain elevation raster representing bare earth (ground level) "
    "from points classified as ground (ASPRS class 2), ignoring trees, crops, "
    "and buildings.<br><br>"
    "<b>How it works:</b> Divides the survey into a regular grid, picks the "
    "representative ground height in each cell, optionally fills small empty "
    "gaps under dense canopy, and applies light smoothing to produce a seamless "
    "GeoTIFF.<br><br>"
    "<b>Tips:</b> Run <i>Classify Ground</i> before this node if your LAS/LAZ "
    "file does not already contain class 2 ground points. Turn off <i>Fill "
    "gaps</i> if you want lakes and rivers to stay empty instead of being "
    "bridged over."
)

INPUTS = (
    PortType.POINT_CLOUD,
    PortDef(PortType.VECTOR, name="Breaklines / Water", required=False),
)
OUTPUTS = (PortType.RASTER,)

PROCESSING_SPECS = {
    "tile_task": "tile_generate_dtm",
    "barrier_task": "barrier_generate_dtm",
    "input_port": "point_cloud",
    "output_port": "raster",
    "requires": {"classified": True},
    # Streams 2M-point chunks into a small grid accumulator (no full cloud held).
    "tile_weight_factor": 0.25,
    # Accumulator working set (RASTER_GRID_BYTES_PER_CELL): the tile grid
    # scales with tile AREA at resolution, not with points.
    "grid_bytes_per_cell": 32,
    "grid_resolution_keys": ("resolution",),
    # Dispatch working set in cell copies (merge + fill + smooth): the
    # gate budgets the direct need when it fits, the window peak when
    # it streams.
    "merge_copies": 20.0,
    "qml": {"dtm_mosaic.tif": "dtm"},
    "config_schema": {
        "resolution": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.01,
            "maximum": 5.0,
            "label": "Grid cell size (m)",
            "description": "Pixel resolution of the output elevation raster in meters.",
            "impact": "Smaller pixels capture ditches, terraces, and road curbs in sharper detail but create larger files and leave more empty cells if ground points are sparse.",
            "group": "Grid",
        },
        "interpolation_method": {
            "type": "str",
            "default": "min",
            "label": "Height per cell",
            "options": [
                ("Lowest point in cell (standard DTM)", "min"),
                ("Distance-weighted average (IDW, smooth)", "idw"),
                ("Median elevation (noise-resistant)", "median"),
                ("Average elevation", "mean"),
                ("TIN linear interpolation (Delaunay)", "tin"),
            ],
            "option_hints": {
                "min": "Takes the lowest ground return in each pixel -- standard choice that resists leftover low vegetation.",
                "idw": "Blends neighboring ground elevations smoothly; reduces sharp pixel steps on flat terrain.",
                "median": "Takes the middle ground height per pixel; resists isolated low-point outliers better than Minimum.",
                "mean": "Averages all ground points inside each pixel; smooths sensor noise when ground points are dense.",
                "tin": "Builds a 2D Delaunay triangulation of ground points and linearly interpolates exact sloped facets across cells -- ideal for engineering earthworks and 3D breaklines.",
            },
            "description": "How ground points inside each pixel are combined into one terrain height.",
            "impact": "Minimum best ignores unremoved low vegetation; IDW or Median produces smoother contours when bare-earth points are clean.",
            "group": "Grid",
        },
        "hole_fill_enabled": {
            "type": "bool",
            "default": True,
            "label": "Fill small gaps",
            "description": "Fills isolated empty pixels under thick trees or buildings using nearby valid ground.",
            "impact": "Produces a continuous surface without tiny pinholes. Disable if you prefer strictly measured pixels with no gap interpolation.",
            "group": "Hole Filling",
        },
        "hole_fill_max_dist_m": {
            "type": "float",
            "default": 3.0,
            "minimum": 0.0,
            "maximum": 20.0,
            "label": "Max fill distance (m)",
            "description": "Maximum distance in meters to bridge empty pixels without ground returns.",
            "impact": "Increase under dense forest canopy to close wider gaps; keep small near shorelines or quarries so true voids are not filled in.",
            "group": "Hole Filling",
            "visible_when": {"hole_fill_enabled": True},
        },
        "smooth_enabled": {
            "type": "bool",
            "default": True,
            "label": "Smooth terrain surface",
            "description": "Applies light Gaussian smoothing to soften point-to-point micro-roughness.",
            "impact": "Produces cleaner contour lines and slope/aspect maps. Disable if you need raw unsmoothed pixel heights for engineering cuts.",
            "group": "Smoothing",
        },
        "smooth_sigma": {
            "type": "float",
            "default": 1.0,
            "minimum": 0.0,
            "maximum": 5.0,
            "label": "Smoothing radius (cells)",
            "description": "Strength of smoothing measured in grid pixels (0 = off).",
            "impact": "Values of 0.5-1.5 clean subtle scan-line striping; higher values smooth rocky clutter but can soften narrow berms and ditches.",
            "group": "Smoothing",
            "visible_when": {"smooth_enabled": True},
        },
        "crop_to_valid": {
            "type": "bool",
            "default": True,
            "label": "Trim empty borders",
            "description": "Crops empty margin rows and columns around irregular or diagonal surveys.",
            "impact": "Keeps GeoTIFF files compact and faster to open in QGIS. Disable only if you must align exact rectangular block extents.",
            "group": "Output",
            "advanced": True,
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -99999.0,
            "maximum": 99999.0,
            "label": "Empty-cell value (NoData)",
            "description": "Numeric code written to pixels that still contain no elevation data.",
            "impact": "Almost all GIS tools (QGIS, ArcGIS) expect -9999.0. Change only to match an external specification.",
            "group": "Advanced",
            "advanced": True,
        },
    },
    "input_globs": ("dtm/**/*.tif",),
    "output_files": {"raster": "dtm_mosaic.tif"},
}




_ELEV_ATTR_CANDIDATES = ("z", "elevation", "elev", "water_level", "height")


def _extract_attr_z(row, col_name: str | None) -> float | None:
    if col_name is None:
        return None
    raw = row[col_name]
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


@functools.lru_cache(maxsize=16)
def _load_breaklines_and_water_cached(
    vector_path: str,
    mtime_ns: int,
    target_crs: str,
) -> tuple[tuple, tuple, tuple]:
    """Load breaklines (LineString), water polygons, and 3D points in ``target_crs``."""
    del mtime_ns  # Cache invalidation key only.
    import pyogrio
    import pyproj

    gdf = pyogrio.read_dataframe(vector_path)
    if gdf.empty:
        return (), (), ()

    valid = gdf.geometry.notna() & ~gdf.geometry.is_empty
    gdf = gdf.loc[valid]
    if gdf.empty:
        return (), (), ()

    if target_crs and gdf.crs is not None:
        src_crs = pyproj.CRS.from_user_input(gdf.crs)
        dst_crs = pyproj.CRS.from_user_input(target_crs)
        if src_crs != dst_crs:
            gdf = gdf.to_crs(dst_crs)

    cols_lower = {str(c).lower(): str(c) for c in gdf.columns if c != "geometry"}
    z_col = None
    for cand in _ELEV_ATTR_CANDIDATES:
        if cand in cols_lower:
            z_col = cols_lower[cand]
            break

    lines: list[tuple] = []
    water_polys: list[tuple] = []
    points_3d: list[tuple[float, float, float]] = []

    for _, row in gdf.iterrows():
        geom = row.geometry
        z_attr = _extract_attr_z(row, z_col)
        gtype = getattr(geom, "geom_type", "")
        if gtype in ("LineString", "MultiLineString"):
            lines.append((geom, z_attr))
        elif gtype in ("Polygon", "MultiPolygon"):
            water_polys.append((geom, z_attr))
        elif gtype == "Point":
            zv = float(geom.z) if getattr(geom, "has_z", False) else z_attr
            if zv is not None and math.isfinite(zv):
                points_3d.append((float(geom.x), float(geom.y), float(zv)))
        elif gtype == "MultiPoint":
            for pt in geom.geoms:
                zv = float(pt.z) if getattr(pt, "has_z", False) else z_attr
                if zv is not None and math.isfinite(zv):
                    points_3d.append((float(pt.x), float(pt.y), float(zv)))
    return tuple(lines), tuple(water_polys), tuple(points_3d)


def _load_breaklines_and_water(
    vector_path: str, target_crs: str | None
) -> tuple[tuple, tuple, tuple]:
    path = Path(vector_path)
    if not path.is_file():
        raise RuntimeError(
            f"{NODE_ID}: wired Breaklines / Water vector not found: {vector_path}"
        )
    return _load_breaklines_and_water_cached(
        str(path), path.stat().st_mtime_ns, target_crs or ""
    )


def _sample_breakline_points(
    lines: tuple,
    points_3d: tuple,
    bbox: tuple[float, float, float, float],
    step_m: float,
):
    """Sample dense (x, y, z) vertices from 3D breaklines inside ``bbox``."""
    import numpy as np

    x_min, y_min, x_max, y_max = bbox
    step = max(float(step_m), 0.05)
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    def _add_linestring(ls, z_attr: float | None) -> None:
        lx0, ly0, lx1, ly1 = ls.bounds
        if lx1 < x_min or lx0 > x_max or ly1 < y_min or ly0 > y_max:
            return
        coords = list(ls.coords)
        if len(coords) < 2:
            return
        has_z = bool(getattr(ls, "has_z", False))
        for p0, p1 in zip(coords[:-1], coords[1:], strict=True):
            z0 = float(p0[2]) if has_z and len(p0) >= 3 else z_attr
            z1 = float(p1[2]) if has_z and len(p1) >= 3 else z_attr
            if z0 is None or z1 is None:
                continue
            if not (math.isfinite(z0) and math.isfinite(z1)):
                continue
            dx = float(p1[0]) - float(p0[0])
            dy = float(p1[1]) - float(p0[1])
            seg_len = math.hypot(dx, dy)
            n_seg = max(1, int(math.ceil(seg_len / step)))
            for k in range(n_seg + 1):
                frac = k / float(n_seg)
                px = float(p0[0]) + frac * dx
                py = float(p0[1]) + frac * dy
                if x_min <= px <= x_max and y_min <= py <= y_max:
                    xs.append(px)
                    ys.append(py)
                    zs.append(z0 + frac * (z1 - z0))

    for geom, z_attr in lines:
        if getattr(geom, "geom_type", "") == "MultiLineString":
            for part in geom.geoms:
                _add_linestring(part, z_attr)
        else:
            _add_linestring(geom, z_attr)

    for px, py, pz in points_3d:
        if x_min <= px <= x_max and y_min <= py <= y_max:
            xs.append(px)
            ys.append(py)
            zs.append(pz)

    if not xs:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(zs, dtype=np.float64),
    )


def _rasterize_tin(
    x,
    y,
    z,
    transform,
    cols: int,
    rows: int,
    nodata: float,
    *,
    bx=None,
    by=None,
    bz=None,
):
    """Interpolate a DTM grid via 2D Delaunay TIN barycentric linear interpolation.

    Co-located ground points (1e-4 m tolerance) keep minimum bare-earth Z, while
    3D breakline samples ``(bx, by, bz)`` take precedence over co-located ground
    returns so surveyed ridges, crowns, and banks are honored faithfully.
    """
    import numpy as np
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    has_bl = bx is not None and len(bx) > 0
    if len(x) > 0:
        qx = np.rint(x * 1e4).astype(np.int64)
        qy = np.rint(y * 1e4).astype(np.int64)
        gkeys, inv = np.unique(
            np.column_stack((qx, qy)), axis=0, return_inverse=True
        )
        n_g = int(gkeys.shape[0])
        ux = np.empty(n_g, dtype=np.float64)
        uy = np.empty(n_g, dtype=np.float64)
        uz = np.full(n_g, np.inf, dtype=np.float64)
        ux[inv] = x
        uy[inv] = y
        np.minimum.at(uz, inv, z)
    else:
        ux = np.empty(0, dtype=np.float64)
        uy = np.empty(0, dtype=np.float64)
        uz = np.empty(0, dtype=np.float64)

    if has_bl:
        all_x = np.concatenate([ux, bx])
        all_y = np.concatenate([uy, by])
        all_z = np.concatenate([uz, bz])
        aqx = np.rint(all_x * 1e4).astype(np.int64)
        aqy = np.rint(all_y * 1e4).astype(np.int64)
        # Breaklines are appended last, so assigning sequentially lets them
        # override any co-located ground point cleanly.
        _, ainv = np.unique(
            np.column_stack((aqx, aqy)), axis=0, return_inverse=True
        )
        n_unique = int(ainv.max()) + 1 if ainv.size else 0
        ux = np.empty(n_unique, dtype=np.float64)
        uy = np.empty(n_unique, dtype=np.float64)
        uz = np.empty(n_unique, dtype=np.float64)
        ux[ainv] = all_x
        uy[ainv] = all_y
        uz[ainv] = all_z
    else:
        n_unique = int(ux.size)

    if n_unique < 3:
        raise ValueError("Fewer than 3 unique XY ground points for TIN triangulation")

    tri = Delaunay(np.column_stack((ux, uy)))
    interp = LinearNDInterpolator(tri, uz, fill_value=np.nan)

    cx = transform.c + (np.arange(cols, dtype=np.float64) + 0.5) * transform.a
    cy_all = transform.f + (np.arange(rows, dtype=np.float64) + 0.5) * transform.e

    grid = np.full((rows, cols), nodata, dtype=np.float32)
    strip = 256
    for r0 in range(0, rows, strip):
        r1 = min(rows, r0 + strip)
        gx, gy = np.meshgrid(cx, cy_all[r0:r1])
        vals = interp(gx, gy)
        finite = np.isfinite(vals)
        if finite.any():
            patch = np.where(finite, vals, nodata).astype(np.float32)
            grid[r0:r1, :] = patch
    return grid


def _polygon_vertex_z(poly) -> float | None:
    """Return median finite Z of a 3D Polygon/MultiPolygon exterior vertices."""
    import numpy as np

    if not getattr(poly, "has_z", False):
        return None
    zs: list[float] = []
    parts = list(poly.geoms) if getattr(poly, "geom_type", "") == "MultiPolygon" else [poly]
    for part in parts:
        for coord in part.exterior.coords:
            if len(coord) >= 3 and math.isfinite(float(coord[2])):
                zs.append(float(coord[2]))
    if not zs:
        return None
    return float(np.median(zs))


def _flatten_water_polygons(
    grid,
    transform,
    nodata: float,
    water_polys: tuple,
):
    """Flatten DTM elevation inside each water polygon to a uniform level."""
    import numpy as np
    from rasterio.features import geometry_mask
    from scipy.ndimage import binary_dilation

    if not water_polys:
        return grid

    rows, cols = grid.shape
    west = float(transform.c)
    north = float(transform.f)
    east = west + float(transform.a) * cols
    south = north + float(transform.e) * rows
    x_lo, x_hi = min(west, east), max(west, east)
    y_lo, y_hi = min(south, north), max(south, north)

    out = grid.copy()
    valid = np.isfinite(out) & (out != nodata)

    for poly, z_attr in water_polys:
        px0, py0, px1, py1 = poly.bounds
        if px1 < x_lo or px0 > x_hi or py1 < y_lo or py0 > y_hi:
            continue
        mask = geometry_mask(
            [poly],
            out_shape=(rows, cols),
            transform=transform,
            invert=True,
            all_touched=False,
        )
        if not mask.any():
            mask = geometry_mask(
                [poly],
                out_shape=(rows, cols),
                transform=transform,
                invert=True,
                all_touched=True,
            )
        if not mask.any():
            continue

        water_z = _polygon_vertex_z(poly)
        if water_z is None and z_attr is not None and math.isfinite(z_attr):
            water_z = float(z_attr)
        if water_z is None:
            shoreline = binary_dilation(mask, iterations=2) & ~mask & valid
            if shoreline.any():
                water_z = float(np.median(out[shoreline]))
            else:
                interior_valid = mask & valid
                if interior_valid.any():
                    water_z = float(np.median(out[interior_valid]))
        if water_z is not None and math.isfinite(water_z):
            out[mask] = np.float32(water_z)
            valid[mask] = True
    return out


def _tile_crs_for_vector(src: str, ctx: dict) -> str | None:
    """Resolve point-cloud CRS string for vector reprojection."""
    import laspy

    try:
        with laspy.open(src) as fh:
            parsed = fh.header.parse_crs()
            if parsed is not None:
                return str(parsed)
    except Exception:
        pass
    return clean_crs(ctx.get("crs"))


def tile_generate_dtm(tile: dict, ctx: dict) -> dict:
    """Rasterize bare-earth DTM for a single tile.

    Uses ground points (class 2) when available -- from the upstream
    Classify Ground node or auto-detected in the source cloud. Otherwise
    it degrades and computes from all points, warning the user. Supports
    Delaunay TIN linear interpolation (``tin``) and optional 3D breaklines
    or flat water polygons via the ``Breaklines / Water`` vector port.
    """
    import laspy
    import numpy as np

    from lynceus.processing import provenance
    from lynceus.processing.raster import (
        GROUND_CLASS,
        RASTER_GRID_BYTES_PER_CELL,
        TileAccumulator,
        tile_grid_fits,
        tile_grid_geometry,
        write_geotiff,
        write_windowed_tile_raster,
    )
    from lynceus.processing.tiler import _laz_backend

    from lynceus.nodes._paths import tile_raster_path

    out_path = tile_raster_path(tile, ctx, "dtm")
    if Path(out_path).exists():
        return {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, f"{tile['tile_id']}.tif")
    src = point_src(tile, ctx)
    interp_method = str(
        ctx.get("interpolation_method")
        if "interpolation_method" in ctx
        else ctx.get("method", "min")
    )
    resolution = float(ctx.get("resolution", 1.0))
    nodata = float(ctx.get("nodata_value", -9999.0))
    grid_budget = ctx.get("_raster_grid_memory_budget_bytes")
    transform, cols, rows = tile_grid_geometry(tile, resolution)
    fits, _ = tile_grid_fits(cols, rows, RASTER_GRID_BYTES_PER_CELL, grid_budget)

    vector_path = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    lines: tuple = ()
    water_polys: tuple = ()
    points_3d: tuple = ()
    bx = np.empty(0, dtype=np.float64)
    by = np.empty(0, dtype=np.float64)
    bz = np.empty(0, dtype=np.float64)
    if vector_path:
        target_crs = _tile_crs_for_vector(src, ctx)
        lines, water_polys, points_3d = _load_breaklines_and_water(
            vector_path, target_crs
        )
        west = float(transform.c)
        north = float(transform.f)
        east = west + float(transform.a) * cols
        south = north + float(transform.e) * rows
        pad = max(resolution * 2.0, 2.0)
        bx, by, bz = _sample_breakline_points(
            lines,
            points_3d,
            (min(west, east) - pad, min(south, north) - pad,
             max(west, east) + pad, max(south, north) + pad),
            step_m=min(resolution * 0.5, 0.5),
        )

    ground_found = False
    total_points = 0
    extra_warnings: list[str] = []
    backend = _laz_backend()

    if interp_method == "tin":
        gx_parts: list[np.ndarray] = []
        gy_parts: list[np.ndarray] = []
        gz_parts: list[np.ndarray] = []
        ax_parts: list[np.ndarray] = []
        ay_parts: list[np.ndarray] = []
        az_parts: list[np.ndarray] = []

        west = float(transform.c)
        north = float(transform.f)
        east = west + float(transform.a) * cols
        south = north + float(transform.e) * rows
        x_lo, x_hi = min(west, east), max(west, east)
        y_lo, y_hi = min(south, north), max(south, north)

        with laspy.open(src, laz_backend=backend) as reader:
            dims = reader.header.point_format.dimension_names
            has_class = "classification" in dims
            has_withheld = "withheld" in dims
            for chunk in reader.chunk_iterator(2_000_000):
                x = np.asarray(chunk.x, dtype=np.float64)
                y = np.asarray(chunk.y, dtype=np.float64)
                z = np.asarray(chunk.z, dtype=np.float64)
                ok = (
                    ~np.asarray(chunk.withheld, dtype=bool)
                    if has_withheld
                    else np.ones(x.size, dtype=bool)
                )
                in_core = ok & (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)
                total_points += int(in_core.sum())
                if has_class:
                    cls = np.asarray(chunk.classification)
                    gmask = ok & (cls == GROUND_CLASS)
                    if gmask.any():
                        ground_found = True
                        gx_parts.append(x[gmask])
                        gy_parts.append(y[gmask])
                        gz_parts.append(z[gmask])
                if not ground_found and ok.any():
                    ax_parts.append(x[ok])
                    ay_parts.append(y[ok])
                    az_parts.append(z[ok])

        if ground_found:
            tx = np.concatenate(gx_parts)
            ty = np.concatenate(gy_parts)
            tz = np.concatenate(gz_parts)
        elif ax_parts:
            tx = np.concatenate(ax_parts)
            ty = np.concatenate(ay_parts)
            tz = np.concatenate(az_parts)
        else:
            tx = np.empty(0, dtype=np.float64)
            ty = np.empty(0, dtype=np.float64)
            tz = np.empty(0, dtype=np.float64)

        total_tin_pts = int(tx.size + bx.size)
        if total_tin_pts >= 3:
            try:
                grid = _rasterize_tin(
                    tx,
                    ty,
                    tz,
                    transform,
                    cols,
                    rows,
                    nodata,
                    bx=bx if bx.size > 0 else None,
                    by=by if by.size > 0 else None,
                    bz=bz if bz.size > 0 else None,
                )
            except Exception as exc:
                extra_warnings.append(
                    f"TIN triangulation degenerated ({exc}); fell back to min-Z per cell."
                )
                acc_fb = TileAccumulator(
                    tile, resolution, "min", memory_budget_bytes=grid_budget
                )
                fx = np.concatenate([tx, bx]) if bx.size > 0 else tx
                fy = np.concatenate([ty, by]) if bx.size > 0 else ty
                fz = np.concatenate([tz, bz]) if bx.size > 0 else tz
                m = acc_fb.extent_mask(fx, fy)
                if m.any():
                    acc_fb.add(fx[m], fy[m], fz[m])
                grid, transform = acc_fb.result()
        elif total_tin_pts > 0:
            extra_warnings.append(
                "Fewer than 3 ground points in tile for TIN; fell back to min-Z per cell."
            )
            acc_fb = TileAccumulator(
                tile, resolution, "min", memory_budget_bytes=grid_budget
            )
            fx = np.concatenate([tx, bx]) if bx.size > 0 else tx
            fy = np.concatenate([ty, by]) if bx.size > 0 else ty
            fz = np.concatenate([tz, bz]) if bx.size > 0 else tz
            m = acc_fb.extent_mask(fx, fy)
            if m.any():
                acc_fb.add(fx[m], fy[m], fz[m])
            grid, transform = acc_fb.result()
        else:
            grid = np.full((rows, cols), nodata, dtype=np.float32)

        if water_polys:
            grid = _flatten_water_polygons(grid, transform, nodata, water_polys)

        write_geotiff(
            out_path, grid, transform, crs=ctx.get("crs"), nodata=nodata,
            metadata=prov_doc,
        )
    elif fits:
        acc = TileAccumulator(
            tile, resolution, interp_method, memory_budget_bytes=grid_budget
        )
        with laspy.open(src, laz_backend=backend) as reader:
            has_class = "classification" in reader.header.point_format.dimension_names
            has_withheld = "withheld" in reader.header.point_format.dimension_names
            for chunk in reader.chunk_iterator(2_000_000):
                x = np.asarray(chunk.x)
                y = np.asarray(chunk.y)
                z = np.asarray(chunk.z)
                mask = acc.extent_mask(x, y)
                if has_withheld:
                    # Vendor-withheld points are excluded from surfaces.
                    mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                total_points += int(mask.sum())
                if has_class:
                    cls = np.asarray(chunk.classification)
                    gmask = mask & (cls == GROUND_CLASS)
                    if gmask.any():
                        ground_found = True
                        acc.add(x[gmask], y[gmask], z[gmask])

        if not ground_found:
            # Degraded second pass over all points (rare): a single accumulator
            # stays resident in the common case instead of two always allocated.
            del acc
            acc_all = TileAccumulator(
                tile, resolution, interp_method, memory_budget_bytes=grid_budget
            )
            with laspy.open(src, laz_backend=backend) as reader:
                has_withheld = (
                    "withheld" in reader.header.point_format.dimension_names
                )
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    z = np.asarray(chunk.z)
                    mask = acc_all.extent_mask(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if mask.any():
                        acc_all.add(x[mask], y[mask], z[mask])
            acc = acc_all

        if bx.size > 0:
            bm = acc.extent_mask(bx, by)
            if bm.any():
                acc.add(bx[bm], by[bm], bz[bm])

        grid, transform = acc.result()
        if bx.size > 0:
            # Stamp 3D breakline vertex heights directly onto traversed cells.
            bm = acc.extent_mask(bx, by)
            if bm.any():
                bc = np.clip(
                    np.floor((bx[bm] - transform.c) / transform.a).astype(np.int64),
                    0,
                    cols - 1,
                )
                br = np.clip(
                    np.floor((transform.f - by[bm]) / (-transform.e)).astype(np.int64),
                    0,
                    rows - 1,
                )
                grid[br, bc] = bz[bm].astype(np.float32)
        if water_polys:
            grid = _flatten_water_polygons(grid, transform, nodata, water_polys)

        write_geotiff(
            out_path, grid, transform, crs=ctx.get("crs"), nodata=nodata,
            metadata=prov_doc,
        )
    else:
        state = {"ground_found": False, "total_points": 0}

        def _ground_chunks(extent_fn):
            state["ground_found"] = False
            state["total_points"] = 0
            with laspy.open(src, laz_backend=backend) as reader:
                dims = reader.header.point_format.dimension_names
                has_class = "classification" in dims
                has_withheld = "withheld" in dims
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    z = np.asarray(chunk.z)
                    mask = extent_fn(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    state["total_points"] += int(mask.sum())
                    if has_class:
                        cls = np.asarray(chunk.classification)
                        gmask = mask & (cls == GROUND_CLASS)
                        if gmask.any():
                            state["ground_found"] = True
                            yield x[gmask], y[gmask], z[gmask]
            if bx.size > 0:
                bm = extent_fn(bx, by)
                if bm.any():
                    yield bx[bm], by[bm], bz[bm]

        def _all_chunks(extent_fn):
            with laspy.open(src, laz_backend=backend) as reader:
                has_withheld = (
                    "withheld" in reader.header.point_format.dimension_names
                )
                for chunk in reader.chunk_iterator(2_000_000):
                    x = np.asarray(chunk.x)
                    y = np.asarray(chunk.y)
                    z = np.asarray(chunk.z)
                    mask = extent_fn(x, y)
                    if has_withheld:
                        mask = mask & ~np.asarray(chunk.withheld, dtype=bool)
                    if mask.any():
                        yield x[mask], y[mask], z[mask]
            if bx.size > 0:
                bm = extent_fn(bx, by)
                if bm.any():
                    yield bx[bm], by[bm], bz[bm]

        write_windowed_tile_raster(
            out_path,
            transform,
            cols,
            rows,
            _ground_chunks,
            reducer=interp_method,
            crs=ctx.get("crs"),
            nodata=nodata,
            metadata=prov_doc,
            memory_budget_bytes=grid_budget,
        )
        ground_found = state["ground_found"]
        total_points = state["total_points"]
        if not ground_found and total_points > 0:
            write_windowed_tile_raster(
                out_path,
                transform,
                cols,
                rows,
                _all_chunks,
                reducer=interp_method,
                crs=ctx.get("crs"),
                nodata=nodata,
                metadata=prov_doc,
                memory_budget_bytes=grid_budget,
            )

    result = {"tile_id": tile["tile_id"], "node": NODE_ID, "output": out_path}
    warnings: list[str] = list(extra_warnings)
    if not ground_found:
        if total_points == 0:
            warnings.append(
                "Tile has no points in its core; DTM written as all-NODATA."
            )
        else:
            warnings.append(
                "No ground (class 2) points found; DTM computed from all "
                "points. If ground was classified with a custom class, check "
                "the output_class of Classify Ground."
            )
    if warnings:
        result["warnings"] = warnings
    return result


def barrier_generate_dtm(ctx: dict) -> dict:
    """Merge all DTM tiles, then apply hole-filling, smoothing, water flattening and crop."""
    from lynceus.processing import provenance
    from lynceus.processing.raster import finish_mosaic, read_geotiff, write_geotiff

    prov_doc = provenance.build_provenance(ctx, "dtm_mosaic.tif")
    from lynceus.nodes._paths import scoped_dir, scoped_file

    paths = sorted(scoped_dir(ctx, "dtm").glob("*.tif"))
    if not paths:
        raise RuntimeError("No DTM tiles generated")
    nodata = float(ctx.get("nodata_value", -9999.0))
    out_path = scoped_file(ctx, "dtm_mosaic.tif")
    fill_dist = 0.0
    if ctx.get("hole_fill_enabled", True):
        fill_dist = ctx.get("hole_fill_max_dist_m", 3.0)
    sigma = 0.0
    if ctx.get("smooth_enabled", True):
        sigma = ctx.get("smooth_sigma", 1.0)
    finish_mosaic(
        paths, out_path, crs=ctx.get("crs"), nodata=nodata, metadata=prov_doc,
        fill_dist_m=fill_dist, smooth_sigma=sigma,
        resolution=ctx.get("resolution", 1.0),
        crop_to_valid=ctx.get("crop_to_valid", True),
        memory_budget_bytes=ctx.get("_raster_grid_memory_budget_bytes"),
        notes=ctx.setdefault("_bounded_notes", []),
    )

    vector_path = str(ctx.get("vector_path") or ctx.get("in1_path") or "").strip()
    if vector_path:
        arr, tr, crs_str = read_geotiff(out_path)
        target_crs = crs_str or clean_crs(ctx.get("crs"))
        _, water_polys, _ = _load_breaklines_and_water(vector_path, target_crs)
        if water_polys:
            flattened = _flatten_water_polygons(arr, tr, nodata, water_polys)
            write_geotiff(
                out_path,
                flattened,
                tr,
                crs=crs_str or ctx.get("crs"),
                nodata=nodata,
                metadata=prov_doc,
            )

    return {"file": out_path, "kind": "DTM", "node": NODE_ID}



