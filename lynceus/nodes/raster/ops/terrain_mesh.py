# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Terrain Mesh 3D (continuous georeferenced 3D mesh from elevation raster)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes._paths import scoped_file
from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.raster.ops.terrain_mesh"
NODE_NAME = "Terrain Mesh 3D"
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
    "<b>Terrain Mesh 3D</b> -- Continuous Georeferenced 3D Surface Mesh<br><br>"
    "Converts any Digital Terrain Model (DTM), DSM, or CHM raster into a "
    "continuous, georeferenced 3D triangle mesh (<code>.glb</code>, plus optional "
    "<code>.ply</code> or <code>.obj</code>) for interactive 3D inspection and "
    "export.<br><br>"
    "<b>How it works:</b> Triangulates valid elevation cells into a smooth surface "
    "with vertex normals, preserving CRS and local-to-world origin metadata, and "
    "optionally drapes an RGB orthophoto or analysis raster onto the surface.<br><br>"
    "<b>Tips:</b> Wire an orthophoto, hillshade, or TWI raster into the optional "
    "<b>Overlay</b> port to drape real colors over the 3D terrain."
)

INPUTS = (
    PortDef(PortType.RASTER, name="Elevation"),
    PortDef(PortType.RASTER, name="Overlay", required=False),
)
OUTPUTS = (PortDef("mesh_3d", name="3D Mesh"),)

PROCESSING_SPECS = {
    "barrier_task": "barrier_terrain_mesh",
    "input_ports": ("raster",),
    "output_files": {"mesh_3d": "terrain_mesh.glb"},
    "output_port": "mesh_3d",
    "output_globs": ("terrain_mesh.glb", "terrain_mesh.ply", "terrain_mesh.obj"),
    "memory_factor": 3.0,
    "config_schema": {
        "max_grid_dim": {
            "type": "int",
            "default": 512,
            "minimum": 64,
            "maximum": 1536,
            "step": 64,
            "label": "Max mesh grid resolution (px)",
            "description": "Maximum width/height of the triangulated grid (larger rasters are downsampled).",
            "impact": "512 gives ~500k triangles for smooth 60 FPS 3D interaction; increase for finer detail.",
            "group": "Mesh",
        },
        "color_mode": {
            "type": "str",
            "default": "elevation",
            "label": "Default surface coloring (without Overlay)",
            "options": [
                ("Hypsometric elevation ramp", "elevation"),
                ("Shaded relief (hillshade)", "hillshade"),
            ],
            "description": "Vertex color ramp applied when no Overlay raster is connected.",
            "impact": "Ignored when an Overlay raster (orthophoto, TWI, etc.) is wired.",
            "group": "Appearance",
        },
        "smooth_passes": {
            "type": "int",
            "default": 0,
            "minimum": 0,
            "maximum": 3,
            "step": 1,
            "label": "Terrain smoothing passes",
            "description": "Optional 3x3 smoothing passes to soften LiDAR micro-jitter.",
            "impact": "0 preserves exact elevation; 1–2 yields cleaner 3D prints and architectural surfaces.",
            "group": "Mesh",
        },
        "extra_export": {
            "type": "str",
            "default": "none",
            "label": "Additional export format",
            "options": [
                ("GLB only (recommended)", "none"),
                ("Also export binary PLY (.ply)", "ply"),
                ("Also export Wavefront OBJ (.obj)", "obj"),
            ],
            "description": "Optionally write a secondary .ply or .obj mesh file alongside terrain_mesh.glb.",
            "impact": "Useful for external CAD, MeshLab, or Blender workflows.",
            "group": "Export",
        },
    },
}


def barrier_terrain_mesh(ctx: dict) -> dict:
    """Build a georeferenced continuous 3D terrain mesh (.glb) from an elevation raster."""
    from lynceus.processing import provenance
    from lynceus.processing.raster.mesh_3d import (
        build_terrain_mesh_scene,
        write_glb,
        write_obj,
        write_ply,
    )

    session = Path(ctx["session_dir"])
    dem_raw = str(ctx.get("in0_path") or ctx.get("raster_path") or "").strip()
    dem_path = Path(dem_raw) if dem_raw else session / "dtm_mosaic.tif"
    if not dem_path.is_file():
        raise RuntimeError("Terrain Mesh 3D requires an Elevation raster input.")

    overlay_raw = str(ctx.get("in1_path") or "").strip()
    overlay_path = Path(overlay_raw) if overlay_raw and Path(overlay_raw).is_file() else None

    max_dim = int(ctx.get("max_grid_dim", 512) or 512)
    color_mode = str(ctx.get("color_mode", "elevation") or "elevation")
    smooth_passes = int(ctx.get("smooth_passes", 0) or 0)
    extra_export = str(ctx.get("extra_export", "none") or "none")

    scene = build_terrain_mesh_scene(
        dem_path,
        overlay_path=overlay_path,
        max_grid_dim=max_dim,
        color_mode=color_mode,
        smooth_passes=smooth_passes,
    )

    out_glb = Path(scoped_file(ctx, "terrain_mesh.glb"))
    write_glb(scene, out_glb)

    prov_doc = provenance.build_provenance(ctx, "terrain_mesh.glb")
    provenance.write_sidecar(
        out_glb,
        prov_doc,
        {
            "source_dem": str(dem_path),
            "source_overlay": str(overlay_path) if overlay_path else None,
            "crs": scene.crs,
            "origin_xyz": list(scene.origin_xyz),
            "grid_shape": list(scene.grid_shape),
            "vertices": int(scene.terrain_positions.shape[0]),
            "triangles": int(scene.terrain_indices.size // 3),
        },
    )

    payload: dict = {
        "file": str(out_glb),
        "mesh_3d": str(out_glb),
        "kind": "3D Terrain Mesh",
        "node": NODE_ID,
        "display_name": "Terrain Mesh 3D",
        "vertices": int(scene.terrain_positions.shape[0]),
        "triangles": int(scene.terrain_indices.size // 3),
        "crs": scene.crs,
    }

    if extra_export == "ply":
        out_ply = Path(scoped_file(ctx, "terrain_mesh.ply"))
        write_ply(scene, out_ply)
        payload["ply_file"] = str(out_ply)
    elif extra_export == "obj":
        out_obj = Path(scoped_file(ctx, "terrain_mesh.obj"))
        write_obj(scene, out_obj)
        payload["obj_file"] = str(out_obj)

    return payload
