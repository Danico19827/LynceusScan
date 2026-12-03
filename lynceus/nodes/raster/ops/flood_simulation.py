# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Flood & Flow Simulation 3D (georeferenced water accumulation & flow)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from lynceus.nodes._paths import scoped_file
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.flood_simulation"
NODE_NAME = "Flood & Flow Simulation 3D"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Terrain"

PORT_TYPE_DEFS = [
    {
        "id": "mesh_3d",
        "display_name": "3D Mesh",
        "color": "#50b8e7",
        "parent": "data",
        "viewer_kind": "mesh_3d",
    },
]

NODE_DESCRIPTION = (
    "<b>Flood &amp; Flow Simulation 3D</b> -- Hydrological Water Accumulation &amp; Animated Flow<br><br>"
    "Simulates how water spreads, accumulates in topographic depressions, and "
    "flows downslope from hydrology vectors (streams, canals, reservoirs, or "
    "discharge points) over a bare-earth DTM.<br><br>"
    "<b>Outputs:</b><br>"
    "• <b>3D Simulation (GLB):</b> Interactive georeferenced 3D terrain + animated "
    "water surface with pulsating flow direction.<br>"
    "• <b>Flood Depth (GeoTIFF):</b> Water depth in meters with QGIS blue ramp.<br>"
    "• <b>Flood Extent (GPKG):</b> Georeferenced inundation polygons.<br>"
    "• <b>Flow Vectors (GPKG):</b> Directed flow arrows with velocity (m/s).<br><br>"
    "<b>Tips:</b> Wire <i>Stream Network</i> or any river/channel vector layer "
    "into <b>Water Source</b>, then open the 3D Simulation to explore water "
    "levels and flow direction interactively."
)

INPUTS = (
    PortDef(PortType.RASTER, name="DTM"),
    PortDef(PortType.VECTOR, name="Water Source", required=False),
    PortDef(PortType.RASTER, name="Overlay", required=False),
)
OUTPUTS = (
    PortDef("mesh_3d", name="3D Simulation"),
    PortDef(PortType.RASTER, name="Flood Depth"),
    PortDef(PortType.VECTOR, name="Flood Extent"),
)

PROCESSING_SPECS = {
    "barrier_task": "barrier_flood_simulation",
    "input_ports": ("raster", "vector"),
    "output_files": {
        "mesh_3d": "flood_simulation.glb",
        "raster": "flood_depth.tif",
        "vector": "flood_extent.gpkg",
    },
    "output_port": "mesh_3d",
    "output_globs": (
        "flood_simulation.glb",
        "flood_depth.tif",
        "flood_depth.qml",
        "flood_extent.gpkg",
        "flow_vectors.gpkg",
    ),
    "qml": {"flood_depth.tif": {"self_styled": True}},
    "memory_factor": 6.0,
    "config_schema": {
        "simulation_mode": {
            "type": "str",
            "default": "overflow",
            "label": "Hydraulic simulation mode",
            "options": [
                ("Connected Overflow + Downslope Cascade", "overflow"),
                ("Runoff Volume Filling from Ground Up (m³)", "volume"),
                ("Direct Rainfall & Depression Ponding (mm)", "rainfall"),
            ],
            "option_hints": {
                "overflow": "Raises water along source vectors by Water Depth and spreads hydraulically into connected lows and downslope valleys.",
                "volume": "Fills from the lowest ground (or source vectors) upward until the target water volume (m³) is reached.",
                "rainfall": "Applies rain across the terrain (or source polygon), routes runoff down slopes, and pools water in depressions.",
            },
            "description": "Physical model used to compute water accumulation and extent.",
            "impact": "Overflow models river flooding; Volume fills from the ground up; Rainfall models storm runoff & ponding.",
            "group": "Simulation",
        },
        "rainfall_mm": {
            "type": "float",
            "default": 80.0,
            "minimum": 1.0,
            "maximum": 2000.0,
            "step": 10.0,
            "label": "Rainfall depth (mm)",
            "description": "Uniform storm rainfall depth applied over the terrain (or Water Source polygon).",
            "impact": "Controls total runoff volume draining down slopes into depressions.",
            "group": "Simulation",
            "visible_when": {"simulation_mode": "rainfall"},
        },
        "infiltration_mm": {
            "type": "float",
            "default": 10.0,
            "minimum": 0.0,
            "maximum": 500.0,
            "step": 5.0,
            "label": "Initial soil infiltration (mm)",
            "description": "Rain absorbed by dry soil before surface runoff and ponding begin.",
            "impact": "0 mm for saturated/impervious ground; 10–30 mm for dry agricultural soils.",
            "group": "Simulation",
            "visible_when": {"simulation_mode": "rainfall"},
        },
        "runoff_coeff": {
            "type": "float",
            "default": 0.70,
            "minimum": 0.05,
            "maximum": 1.0,
            "step": 0.05,
            "label": "Runoff coefficient (0–1)",
            "description": "Fraction of excess rainfall that becomes surface runoff.",
            "impact": "0.2–0.4 for forest/pasture; 0.7–0.95 for compacted soil or urban surfaces.",
            "group": "Simulation",
            "visible_when": {"simulation_mode": "rainfall"},
        },
        "min_pond_depth_m": {
            "type": "float",
            "default": 0.05,
            "minimum": 0.005,
            "maximum": 2.0,
            "step": 0.01,
            "label": "Minimum pond depth for polygons (m)",
            "description": "Ignores micro-puddles shallower than this depth when exporting Flood Extent polygons.",
            "impact": "0.05 m (5 cm) removes LiDAR micro-roughness noise in QGIS/CAD exports.",
            "group": "Output",
        },
        "min_pond_area_m2": {
            "type": "float",
            "default": 10.0,
            "minimum": 0.0,
            "maximum": 100000.0,
            "step": 5.0,
            "label": "Minimum pond area (m²)",
            "description": "Filters out tiny isolated puddle polygons smaller than this area.",
            "impact": "Keeps Flood Extent focused on actionable waterlogging zones.",
            "group": "Output",
        },
        "water_depth_m": {
            "type": "float",
            "default": 1.5,
            "minimum": 0.05,
            "maximum": 100.0,
            "step": 0.25,
            "label": "Source water depth / stage (m)",
            "description": "Water column height above the DTM along the input vectors.",
            "impact": "Higher values overtop banks and flood wider adjacent lowlands (can also be adjusted live in the 3D viewer).",
            "group": "Simulation",
            "visible_when": {"simulation_mode": "overflow"},
        },
        "volume_m3": {
            "type": "float",
            "default": 50000.0,
            "minimum": 10.0,
            "maximum": 1e9,
            "step": 5000.0,
            "label": "Total water volume (m³)",
            "description": "Total runoff volume routed downslope from the input vectors into depressions.",
            "impact": "Fills low basins progressively until their spill point is reached.",
            "group": "Simulation",
            "visible_when": {"simulation_mode": "volume"},
        },
        "manning_n": {
            "type": "float",
            "default": 0.035,
            "minimum": 0.01,
            "maximum": 0.25,
            "step": 0.005,
            "label": "Manning's roughness (n)",
            "description": "Surface friction coefficient controlling estimated flow velocity (m/s).",
            "impact": "0.030-0.040 for natural channels; 0.060-0.120 for vegetated floodplains.",
            "group": "Hydraulics",
        },
        "head_loss_per_m": {
            "type": "float",
            "default": 0.0015,
            "minimum": 0.0,
            "maximum": 0.1,
            "step": 0.0005,
            "label": "Hydraulic head loss (m/m)",
            "description": "Gentle water-surface slope attenuation per meter of lateral spread.",
            "impact": "Keeps flood propagation physically bounded over long flat plains.",
            "group": "Hydraulics",
            "visible_when": {"simulation_mode": "overflow"},
        },
        "max_grid_dim": {
            "type": "int",
            "default": 256,
            "minimum": 64,
            "maximum": 512,
            "step": 64,
            "label": "Simulation grid resolution (px)",
            "description": "Maximum grid dimension for the 2D Shallow-Water hydrodynamic solver.",
            "impact": "256 solves 2D shallow-water waves in ~1–2 s with crisp hydraulic detail.",
            "group": "Mesh",
        },
    },
}


def barrier_flood_simulation(ctx: dict) -> dict:
    """Run georeferenced flood & flow simulation from DTM + hydrology vectors."""
    import geopandas as gpd
    import pyogrio
    import pyproj
    from rasterio.features import rasterize, shapes
    from rasterio.transform import from_origin
    from shapely.geometry import LineString, shape

    from lynceus.processing import provenance
    from lynceus.processing.qml_style import generate_qml
    from lynceus.processing.raster_io import write_geotiff
    from lynceus.processing.raster.mesh_3d import (
        Mesh3DScene,
        build_water_mesh_arrays,
        read_raster_decimated,
        sample_overlay_colors,
        simulate_flood_from_vectors,
        triangulate_grid,
        write_glb,
    )

    session = Path(ctx["session_dir"])
    dtm_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    vec_raw = str(ctx.get("in1_path") or ctx.get("vector_path") or "").strip()
    overlay_raw = str(ctx.get("in2_path") or "").strip()

    dtm_path = Path(dtm_raw) if dtm_raw else session / "dtm_mosaic.tif"
    vec_path = Path(vec_raw) if vec_raw and Path(vec_raw).is_file() else None
    overlay_path = Path(overlay_raw) if overlay_raw and Path(overlay_raw).is_file() else None

    if not dtm_path.is_file():
        raise RuntimeError("Flood & Flow Simulation 3D requires a DTM raster input.")

    mode = str(ctx.get("simulation_mode", "overflow") or "overflow")
    if mode == "overflow" and vec_path is None:
        raise RuntimeError("Connected Overflow mode requires a Water Source vector input.")
    water_depth_m = float(ctx.get("water_depth_m", 1.5) or 1.5)
    volume_m3 = float(ctx.get("volume_m3", 50000.0) or 50000.0)
    rainfall_mm = float(ctx.get("rainfall_mm", 80.0) or 80.0)
    infiltration_mm = float(ctx.get("infiltration_mm", 10.0) or 0.0)
    runoff_coeff = float(ctx.get("runoff_coeff", 0.70) or 0.70)
    min_pond_depth_m = max(0.001, float(ctx.get("min_pond_depth_m", 0.05) or 0.05))
    min_pond_area_m2 = max(0.0, float(ctx.get("min_pond_area_m2", 10.0) or 0.0))
    manning_n = float(ctx.get("manning_n", 0.035) or 0.035)
    head_loss = float(ctx.get("head_loss_per_m", 0.0015) or 0.0015)
    max_dim = int(ctx.get("max_grid_dim", 256) or 256)

    z_grid, x0, y0, dx, dy, crs_str = read_raster_decimated(dtm_path, max_dim=max_dim)
    rows, cols = z_grid.shape
    valid = np.isfinite(z_grid)
    if not valid.any():
        raise RuntimeError("Flood & Flow Simulation 3D: DTM contains no valid pixels.")

    sim_transform = from_origin(x0 - 0.5 * dx, y0 + 0.5 * dy, dx, dy)

    if vec_path is not None:
        gdf = pyogrio.read_dataframe(str(vec_path))
        if gdf.empty:
            raise RuntimeError("Flood & Flow Simulation 3D: Water Source vector layer has 0 features.")
        if crs_str and gdf.crs is not None:
            dst_crs = pyproj.CRS.from_user_input(crs_str)
            src_crs = pyproj.CRS.from_user_input(gdf.crs)
            if dst_crs != src_crs:
                gdf = gdf.to_crs(dst_crs)

        geoms = [g for g in gdf.geometry.tolist() if g is not None and not g.is_empty]
        if not geoms:
            raise RuntimeError("Flood & Flow Simulation 3D: Water Source contains only empty geometries.")

        source_mask = rasterize(
            [(g, 1) for g in geoms],
            out_shape=(rows, cols),
            transform=sim_transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        ).astype(bool)
    else:
        source_mask = None

    depth_m, wse_m, flow_vx, flow_vy, stats = simulate_flood_from_vectors(
        z_grid,
        valid,
        source_mask,
        dx,
        dy,
        mode=mode,
        water_depth_m=water_depth_m,
        volume_m3=volume_m3,
        rainfall_mm=rainfall_mm,
        infiltration_mm=infiltration_mm,
        runoff_coeff=runoff_coeff,
        manning_n=manning_n,
        head_loss_per_m=head_loss,
        cascade_downslope=True,
        min_depth_m=min_pond_depth_m,
    )

    # 1. Write Flood Depth GeoTIFF + QML
    nodata_out = -9999.0
    wet = valid & (depth_m > 0.001)
    depth_out = np.full((rows, cols), nodata_out, dtype=np.float32)
    depth_out[wet] = depth_m[wet]
    out_tif = Path(scoped_file(ctx, "flood_depth.tif"))
    prov_tif = provenance.build_provenance(ctx, "flood_depth.tif")
    write_geotiff(
        out_tif,
        depth_out,
        sim_transform,
        crs=crs_str,
        nodata=nodata_out,
        metadata=prov_tif,
    )
    if wet.any():
        generate_qml(str(out_tif), ramp_key="twi")

    # 2. Write Flood Extent Polygons (GPKG) with exact per-pond volume, depth, WSE & hazard class
    from scipy.ndimage import label as cc_label

    pond_mask = valid & (depth_m >= min_pond_depth_m)
    extent_geoms = []
    extent_ids = []
    extent_areas = []
    extent_areas_ha = []
    extent_max_d = []
    extent_mean_d = []
    extent_vol = []
    extent_wse = []
    extent_hazard = []

    def _hazard_label(d_max: float) -> str:
        if d_max >= 1.5:
            return "Extreme (>1.5m)"
        if d_max >= 0.5:
            return "High (0.5-1.5m)"
        if d_max >= 0.15:
            return "Moderate (0.15-0.5m)"
        return "Low (<0.15m)"

    if pond_mask.any():
        labeled, n_comp = cc_label(pond_mask, structure=np.ones((3, 3), dtype=np.int8))
        cell_area = dx * dy
        # Compute exact stats per connected component
        comp_stats: dict[int, tuple[float, float, float, float]] = {}
        for cid in range(1, n_comp + 1):
            cmask = labeled == cid
            c_area = float(np.count_nonzero(cmask)) * cell_area
            if c_area < min_pond_area_m2:
                labeled[cmask] = 0
                continue
            d_vals = depth_m[cmask]
            w_vals = wse_m[cmask]
            comp_stats[cid] = (
                float(np.max(d_vals)),
                float(np.mean(d_vals)),
                float(np.sum(d_vals)) * cell_area,
                float(np.nanmean(w_vals)) if np.isfinite(w_vals).any() else 0.0,
            )

        pond_seq = 0
        for geom_dict, val in shapes(labeled.astype(np.int32), mask=labeled > 0, transform=sim_transform):
            cid = int(val)
            if cid not in comp_stats:
                continue
            poly = shape(geom_dict)
            if poly.is_empty or poly.area < min_pond_area_m2:
                continue
            pond_seq += 1
            d_max, d_mean, vol_c, wse_c = comp_stats[cid]
            extent_geoms.append(poly)
            extent_ids.append(pond_seq)
            extent_areas.append(round(float(poly.area), 2))
            extent_areas_ha.append(round(float(poly.area) / 10000.0, 4))
            extent_max_d.append(round(d_max, 3))
            extent_mean_d.append(round(d_mean, 3))
            extent_vol.append(round(vol_c, 2))
            extent_wse.append(round(wse_c, 2))
            extent_hazard.append(_hazard_label(d_max))

    out_extent = Path(scoped_file(ctx, "flood_extent.gpkg"))
    out_extent.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {
            "pond_id": extent_ids,
            "area_m2": extent_areas,
            "area_ha": extent_areas_ha,
            "max_depth_m": extent_max_d,
            "mean_depth_m": extent_mean_d,
            "volume_m3": extent_vol,
            "wse_m": extent_wse,
            "hazard_class": extent_hazard,
        },
        geometry=extent_geoms,
        crs=crs_str or None,
    ).to_file(str(out_extent), driver="GPKG")

    # 3. Write Flow Vectors (GPKG)
    stride = max(2, min(rows, cols) // 36)
    arrow_geoms = []
    arrow_speeds = []
    arrow_depths = []
    arrow_az = []
    arrow_len = max(dx, dy) * stride * 0.65
    for r in range(stride // 2, rows, stride):
        for c in range(stride // 2, cols, stride):
            if not wet[r, c]:
                continue
            vx = float(flow_vx[r, c])
            vy = float(flow_vy[r, c])
            spd = math.hypot(vx, vy)
            if spd < 1e-4:
                continue
            ux, uy = vx / spd, vy / spd
            px = x0 + c * dx
            py = y0 - r * dy
            pz = float(wse_m[r, c])
            arrow_geoms.append(
                LineString([(px, py, pz), (px + ux * arrow_len, py + uy * arrow_len, pz)])
            )
            arrow_speeds.append(round(spd, 3))
            arrow_depths.append(round(float(depth_m[r, c]), 3))
            az = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0
            arrow_az.append(round(az, 1))

    out_vectors = Path(scoped_file(ctx, "flow_vectors.gpkg"))
    gpd.GeoDataFrame(
        {
            "velocity_ms": arrow_speeds,
            "depth_m": arrow_depths,
            "azimuth_deg": arrow_az,
        },
        geometry=arrow_geoms,
        crs=crs_str or None,
    ).to_file(str(out_vectors), driver="GPKG")

    # 4. Build Georeferenced 3D Simulation Mesh (.glb)
    z_min = float(np.nanmin(z_grid[valid]))
    z_max = float(np.nanmax(z_grid[valid]))
    cx = x0 + 0.5 * (cols - 1) * dx
    cy = y0 - 0.5 * (rows - 1) * dy
    z0 = z_min
    x_local_origin = x0 - cx
    y_local_origin = y0 - cy

    colors_grid = (
        sample_overlay_colors(overlay_path, rows, cols, x0, y0, dx, dy, crs_str)
        if overlay_path
        else None
    )
    t_pos, t_nrm, t_col, t_idx = triangulate_grid(
        z_grid,
        x_local_origin,
        y_local_origin,
        dx,
        dy,
        z_offset=z0,
        colors_grid=colors_grid,
        valid_mask=valid,
    )

    z_local = (z_grid - z0).astype(np.float32)
    wse_local = np.where(np.isfinite(wse_m), wse_m - z0, np.nan).astype(np.float32)
    w_pos, w_nrm, w_flow, w_dep, w_idx = build_water_mesh_arrays(
        z_local,
        wse_local,
        flow_vx,
        flow_vy,
        x_local_origin,
        y_local_origin,
        dx,
        dy,
    )

    minx = x0 - 0.5 * dx
    maxx = x0 + (cols - 0.5) * dx
    maxy = y0 + 0.5 * dy
    miny = y0 - (rows - 0.5) * dy

    scene = Mesh3DScene(
        terrain_positions=t_pos,
        terrain_normals=t_nrm,
        terrain_colors=t_col,
        terrain_indices=t_idx,
        origin_xyz=(cx, cy, z0),
        crs=crs_str or "",
        bounds=(minx, miny, maxx, maxy),
        cell_size=(dx, dy),
        grid_shape=(rows, cols),
        z_min=z_min,
        z_max=z_max,
        has_water=True,
        terrain_grid_z=z_local,
        water_grid_wse=wse_local,
        flow_grid_vx=flow_vx,
        flow_grid_vy=flow_vy,
        water_positions=w_pos,
        water_normals=w_nrm,
        water_flow_uv=w_flow,
        water_depth_uv=w_dep,
        water_indices=w_idx,
        water_stats=stats,
    )
    out_glb = Path(scoped_file(ctx, "flood_simulation.glb"))
    write_glb(scene, out_glb)

    prov_glb = provenance.build_provenance(ctx, "flood_simulation.glb")
    provenance.write_sidecar(
        out_glb,
        prov_glb,
        {
            "source_dtm": str(dtm_path),
            "source_vector": str(vec_path),
            "simulation_mode": mode,
            "crs": crs_str,
            "origin_xyz": list(scene.origin_xyz),
            "water_stats": stats,
        },
    )

    return {
        "file": str(out_glb),
        "mesh_3d": str(out_glb),
        "raster": str(out_tif),
        "vector": str(out_extent),
        "flow_vectors": str(out_vectors),
        "kind": "3D Flood & Flow Simulation",
        "node": NODE_ID,
        "display_name": "Flood & Flow Simulation 3D",
        **stats,
    }
