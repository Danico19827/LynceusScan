# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Input Vector (GeoPackage, GeoJSON, Shapefile, FlatGeobuf, FileGDB, GeoParquet, GPX, KML/KMZ)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import tempfile
import zipfile

from lynceus.nodes.ports import PortType

NODE_ID = "lynceus.nodes.vector.input_vector"
NODE_NAME = "Input Vector"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Input"

NODE_DESCRIPTION = (
    "<b>Input Vector</b> -- Import Polygons, Lines, or Points<br><br>"
    "Loads an external vector dataset (GeoPackage, GeoJSON, Shapefile, FlatGeobuf, "
    "Esri FileGDB <code>.gdb</code>, GeoParquet, GPX, KML, or KMZ) into your workflow "
    "for clipping rasters, calculating zonal statistics, or exporting to other formats.<br><br>"
    "<b>How it works:</b> Reads the vector features and attributes from your "
    "selected file or FileGDB folder and stages them cleanly as GeoPackage.<br><br>"
    "<b>Tips:</b> Leave <b>Layer name</b> blank to open the first spatial layer "
    "automatically, or pick a specific layer in multi-layer GeoPackages, FileGDBs, or GPX/KML files."
)

INPUTS = ()
OUTPUTS = (PortType.VECTOR,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_input_vector",
    "output_port": "vector",
    "output_globs": ("*/vector.gpkg",),
    "input_file_key": "file_path",
    "session_file": "vector.gpkg",
    "file_filters": (
        "Vector files (*.gpkg *.geojson *.json *.shp *.fgb *.parquet *.geoparquet *.gpx *.kml *.kmz *.gdb *.gdbtable)"
    ),
    "memory_factor": 2.0,
    "config_schema": {
        "layer_name": {
            "type": "str",
            "default": "",
            "label": "Layer name (multi-layer files / FileGDB)",
            "description": "Name of a specific layer inside a GeoPackage, FileGDB (.gdb), GPX, or KML (leave blank for the first layer).",
            "impact": "Only needed when your source contains several layers; raises an error if the named layer does not exist.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _resolve_vector_source(raw_path: str) -> Path:
    src = Path(raw_path)
    if src.is_file() and src.parent.suffix.lower() == ".gdb":
        return src.parent
    return src


def _extract_kmz_to_dir(kmz_path: Path, tmp_dir: Path) -> Path:
    with zipfile.ZipFile(kmz_path, "r") as zf:
        kml_members = [
            m
            for m in zf.infolist()
            if not m.is_dir() and m.filename.lower().endswith(".kml")
        ]
        if not kml_members:
            raise RuntimeError(f"{NODE_NAME}: KMZ archive contains no .kml file: {kmz_path.name}")
        target_member = next(
            (m for m in kml_members if Path(m.filename).name.lower() == "doc.kml"),
            kml_members[0],
        )
        member_path = Path(target_member.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise RuntimeError(f"{NODE_NAME}: unsafe KMZ entry rejected: {target_member.filename}")
        out_kml = (tmp_dir / member_path.name).resolve()
        out_kml.relative_to(tmp_dir.resolve())
        with zf.open(target_member, "r") as src_f, out_kml.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
        return out_kml


def barrier_input_vector(ctx: dict) -> dict:
    """Validate and stage an external vector dataset as a canonical GeoPackage."""
    import geopandas as gpd
    import pyogrio

    from lynceus.nodes._paths import node_dir_name
    from lynceus.processing import provenance

    session = Path(ctx["session_dir"])
    src_raw = str(ctx.get("file_path", "") or "").strip()
    if not src_raw:
        raise RuntimeError(f"{NODE_NAME}: file not found: (none selected)")
    src = _resolve_vector_source(src_raw)
    is_gdb_dir = src.is_dir() and src.suffix.lower() == ".gdb"
    if not src.is_file() and not is_gdb_dir:
        raise RuntimeError(f"{NODE_NAME}: file not found: {src_raw}")

    requested_layer = str(ctx.get("layer_name", "") or "").strip()
    suf = src.suffix.lower()
    dst = session / node_dir_name(ctx) / "vector.gpkg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("vector.tmp.gpkg")
    warnings: list[str] = []

    if suf in {".parquet", ".geoparquet"}:
        if importlib.util.find_spec("pyarrow") is None:
            raise RuntimeError(
                f"{NODE_NAME}: reading GeoParquet requires the optional package 'pyarrow'. "
                "Install it with: pip install pyarrow"
            )
        gdf = gpd.read_parquet(str(src))
        if gdf.crs is None:
            warnings.append(
                "Imported vector layer has no coordinate reference system (CRS); "
                "reprojection to other products will assume matching coordinates."
            )
        if len(gdf) == 0:
            warnings.append("Imported vector layer contains 0 features.")
        chosen_layer = requested_layer or src.stem
        try:
            pyogrio.write_dataframe(gdf, str(tmp), driver="GPKG", layer=chosen_layer)
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        feat_count = len(gdf)
    else:
        with tempfile.TemporaryDirectory(prefix="lynceus_kmz_") as kmz_tmp:
            read_target = _extract_kmz_to_dir(src, Path(kmz_tmp)) if suf == ".kmz" else src
            try:
                raw_layers = pyogrio.list_layers(str(read_target))
            except Exception as exc:
                raise RuntimeError(f"Not a readable vector file: {src.name} ({exc})") from exc

            layers: list[tuple[str, str | None]] = [
                (str(row[0]), None if row[1] in (None, "", "None") else str(row[1]))
                for row in raw_layers
            ]
            if not layers:
                raise RuntimeError(f"Vector file contains no layers: {src.name}")

            geom_layers = [(name, gtype) for name, gtype in layers if gtype is not None]
            if requested_layer:
                matched = [gtype for name, gtype in layers if name == requested_layer]
                if not matched:
                    avail = ", ".join(name for name, _ in layers)
                    raise RuntimeError(
                        f"{NODE_NAME}: layer {requested_layer!r} not found in {src.name}. "
                        f"Available layers: {avail}"
                    )
                if matched[0] is None:
                    raise RuntimeError(
                        f"{NODE_NAME}: layer {requested_layer!r} in {src.name} has no vector geometry"
                    )
                chosen_layer = requested_layer
            else:
                if not geom_layers:
                    raise RuntimeError(
                        f"{NODE_NAME}: {src.name} contains no spatial geometry layers"
                    )
                chosen_layer = geom_layers[0][0]
                if len(geom_layers) > 1:
                    for cand_name, _ in geom_layers:
                        try:
                            cand_info = pyogrio.read_info(str(read_target), layer=cand_name)
                            cnt = int(cand_info.get("features", 0) or 0)
                            if cnt > 0 or (
                                cnt < 0
                                and len(
                                    pyogrio.read_dataframe(
                                        str(read_target),
                                        layer=cand_name,
                                        max_features=1,
                                    )
                                )
                                > 0
                            ):
                                chosen_layer = cand_name
                                break
                        except Exception:
                            continue

            info = pyogrio.read_info(str(read_target), layer=chosen_layer)
            if not info.get("crs"):
                warnings.append(
                    "Imported vector layer has no coordinate reference system (CRS); "
                    "reprojection to other products will assume matching coordinates."
                )
            feat_count = int(info.get("features", 0) or 0)
            if feat_count == 0:
                warnings.append("Imported vector layer contains 0 features.")

            try:
                if (
                    suf == ".gpkg"
                    and len(layers) == 1
                    and (not requested_layer or requested_layer == chosen_layer)
                ):
                    shutil.copyfile(str(read_target), str(tmp))
                else:
                    gdf = pyogrio.read_dataframe(str(read_target), layer=chosen_layer)
                    pyogrio.write_dataframe(gdf, str(tmp), driver="GPKG", layer=chosen_layer)
                    feat_count = len(gdf)
                tmp.replace(dst)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    prov_doc = provenance.build_provenance(ctx, "vector.gpkg")
    provenance.embed_gpkg_metadata(dst, prov_doc)
    provenance.write_sidecar(
        dst,
        prov_doc,
        {
            "source_file": str(src),
            "layer": chosen_layer,
            "features": feat_count,
        },
    )

    payload: dict = {
        "file": str(dst),
        "kind": "Vector",
        "node": NODE_ID,
        "source_file": str(src),
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
