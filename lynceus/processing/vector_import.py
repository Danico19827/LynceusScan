# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Load external or upstream vector files as WGS84 GeoJSON for the map editor.

Maintains the GUI Single-PROJ-Stack invariant:
- Never imports ``geopandas``, ``pyogrio``, or ``pyproj`` at module level.
- Reads ``.gpkg`` and ``.geojson`` directly via ``vector_table`` + ``rasterio.warp``.
- Reads other formats (``.shp``, ``.fgb``, ``.kml``, ``.kmz``, ``.parquet``, ``.gdb``)
  in a short-lived ``spawn`` worker subprocess so the second PROJ library never
  loads into the GUI process.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import tempfile
import zipfile
from pathlib import Path
from typing import Any

_LABEL_EXACT_PRIORITY = (
    "label",
    "name",
    "nombre",
    "nam",
    "provincia",
    "province",
    "departamento",
    "departamen",
    "department",
    "municipio",
    "municipality",
    "partido",
    "comuna",
    "localidad",
    "region",
    "state",
    "admin",
    "fna",
    "gna",
    "title",
    "id_nombre",
)

_LABEL_SUBSTR_HINTS = (
    "nombre",
    "name",
    "prov",
    "depart",
    "muni",
    "comuna",
    "region",
    "label",
)

_MAX_VERTEX_WARN_LIMIT = 1500


def pick_feature_label(props: dict[str, Any] | None, index: int) -> str:
    """Pick the most descriptive attribute value as a polygon display label."""
    if not isinstance(props, dict) or not props:
        return f"Polygon {index + 1}"

    clean: dict[str, str] = {}
    lower_map: dict[str, str] = {}
    for k, v in props.items():
        if v is None:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        text = str(v).strip()
        if not text or text.lower() in ("nan", "none", "null"):
            continue
        k_str = str(k)
        clean[k_str] = text
        lower_map[k_str.lower()] = k_str

    for cand in _LABEL_EXACT_PRIORITY:
        orig_k = lower_map.get(cand)
        if orig_k is not None and clean.get(orig_k):
            return clean[orig_k][:64]

    for k_low, orig_k in lower_map.items():
        if any(tok in k_low for tok in _LABEL_SUBSTR_HINTS):
            return clean[orig_k][:64]

    for val in clean.values():
        if 1 <= len(val) <= 64:
            return val
    return f"Polygon {index + 1}"


def _clean_props(raw_props: dict[str, Any] | None, index: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(raw_props, dict):
        for k, v in raw_props.items():
            if v is None:
                continue
            if isinstance(v, (int, bool, str)):
                out[str(k)] = v
            elif isinstance(v, float):
                if math.isfinite(v):
                    out[str(k)] = v
            else:
                out[str(k)] = str(v)
    out["label"] = pick_feature_label(out, index)
    return out


def _explode_to_polygons(geom, shapely_mod) -> list:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom]
    if gt in ("MultiPolygon", "GeometryCollection"):
        out = []
        for part in geom.geoms:
            out.extend(_explode_to_polygons(part, shapely_mod))
        return out
    return []


def _lines_to_polygons(geoms: list, shapely_mod) -> list:
    lines = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type in ("LineString", "LinearRing"):
            lines.append(g)
        elif g.geom_type in ("MultiLineString", "GeometryCollection"):
            for part in g.geoms:
                if part.geom_type in ("LineString", "LinearRing") and not part.is_empty:
                    lines.append(part)
    if not lines:
        return []
    polys = list(shapely_mod.polygonize(lines).geoms)
    if polys:
        return polys
    # Fallback: close individual nearly-closed line rings if polygonize found none.
    closed: list = []
    for ln in lines:
        coords = list(ln.coords)
        if len(coords) >= 3:
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            if len(coords) >= 4:
                poly = shapely_mod.Polygon(coords)
                if not poly.is_empty and poly.area > 0:
                    closed.append(poly)
    return closed


def _build_wgs84_fc(
    geoms_wgs84: list,
    props_list: list[dict[str, Any]],
    *,
    max_features: int = 500,
) -> dict[str, Any]:
    import shapely
    from shapely.geometry import mapping

    features: list[dict[str, Any]] = []
    any_poly = any(
        g is not None and not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")
        for g in geoms_wgs84
    )

    if any_poly:
        for geom, props in zip(geoms_wgs84, props_list, strict=True):
            for poly in _explode_to_polygons(geom, shapely):
                if not poly.is_valid:
                    poly = shapely.make_valid(poly)
                for p in _explode_to_polygons(poly, shapely):
                    ring = list(p.exterior.coords)
                    if len(ring) > _MAX_VERTEX_WARN_LIMIT:
                        p = p.simplify(0.0002, preserve_topology=True)
                    mapped = mapping(p)
                    if mapped.get("type") == "Polygon" and mapped.get("coordinates"):
                        features.append(
                            {
                                "type": "Feature",
                                "properties": _clean_props(props, len(features)),
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [
                                        [[float(c[0]), float(c[1])] for c in ring_pts]
                                        for ring_pts in mapped["coordinates"]
                                    ],
                                },
                            }
                        )
                        if len(features) >= max_features:
                            break
            if len(features) >= max_features:
                break
    else:
        polys = _lines_to_polygons(geoms_wgs84, shapely)
        for poly in polys[:max_features]:
            if len(list(poly.exterior.coords)) > _MAX_VERTEX_WARN_LIMIT:
                poly = poly.simplify(0.0002, preserve_topology=True)
            mapped = mapping(poly)
            if mapped.get("type") == "Polygon" and mapped.get("coordinates"):
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"label": f"Contour {len(features) + 1}"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[float(c[0]), float(c[1])] for c in ring_pts]
                                for ring_pts in mapped["coordinates"]
                            ],
                        },
                    }
                )

    return {"type": "FeatureCollection", "features": features}


def _extract_kmz_kml(kmz_path: Path, tmp_dir: Path) -> Path:
    with zipfile.ZipFile(kmz_path, "r") as zf:
        kml_members = [
            m
            for m in zf.infolist()
            if not m.is_dir() and m.filename.lower().endswith(".kml")
        ]
        if not kml_members:
            raise RuntimeError(f"KMZ archive contains no .kml file: {kmz_path.name}")
        target = next(
            (m for m in kml_members if Path(m.filename).name.lower() == "doc.kml"),
            kml_members[0],
        )
        member_path = Path(target.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise RuntimeError(f"Unsafe KMZ entry rejected: {target.filename}")
        out_kml = (tmp_dir / member_path.name).resolve()
        out_kml.relative_to(tmp_dir.resolve())
        with zf.open(target, "r") as src_f, out_kml.open("wb") as dst_f:
            dst_f.write(src_f.read())
        return out_kml


def _spawn_read_any_vector_worker(
    src_path_str: str, layer_name: str, max_features: int, q: mp.Queue
) -> None:
    """Worker entrypoint running in isolated spawn process (safe for pyogrio/geopandas)."""
    try:
        import pyogrio
        from shapely.geometry import shape

        src = Path(src_path_str)
        if src.is_file() and src.parent.suffix.lower() == ".gdb":
            src = src.parent

        if src.is_file() and src.suffix.lower() == ".kmz":
            with tempfile.TemporaryDirectory() as td:
                kml = _extract_kmz_kml(src, Path(td))
                gdf = pyogrio.read_dataframe(str(kml))
        else:
            read_kw = {"layer": layer_name} if layer_name else {}
            gdf = pyogrio.read_dataframe(str(src), **read_kw)

        src_crs = ""
        if gdf.crs is not None:
            epsg = gdf.crs.to_epsg()
            src_crs = f"EPSG:{epsg}" if epsg else gdf.crs.to_wkt()
            if src_crs != "EPSG:4326":
                gdf = gdf.to_crs("EPSG:4326")

        geom_col = gdf.geometry.name
        attr_cols = [c for c in gdf.columns if c != geom_col]
        geoms = []
        props_list = []
        for _idx, row in gdf.iterrows():
            g = row[geom_col]
            geoms.append(shape(g) if isinstance(g, dict) else g)
            props_list.append({col: row[col] for col in attr_cols})

        fc = _build_wgs84_fc(geoms, props_list, max_features=max_features)
        q.put(("ok", (fc, src_crs)))
    except Exception as exc:
        q.put(("err", str(exc)))


def load_vector_as_wgs84_geojson(
    path: str | Path,
    *,
    layer_name: str = "",
    max_features: int = 500,
) -> tuple[dict[str, Any], str]:
    """Read a vector dataset as a WGS84 polygon GeoJSON FeatureCollection + source CRS.

    Uses ``vector_table`` + ``rasterio.warp`` for ``.gpkg`` / ``.geojson`` in-process,
    and an isolated ``spawn`` subprocess for Shapefile/KML/FGB/GDB/Parquet so the
    GUI process never loads a conflicting PROJ stack.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Vector file not found: {src}")

    low = src.suffix.lower()
    if low in (".gpkg", ".geojson", ".json") and not layer_name:
        from rasterio.warp import transform_geom
        from shapely.geometry import mapping, shape

        from lynceus.processing.vector_table import read_vector_features

        vf = read_vector_features(src, with_geometry=True)
        src_crs = str(vf.crs_label or "").strip()
        geoms_raw = list(vf.geometries) if vf.geometries is not None else []
        geoms_wgs84: list = []
        props_list: list[dict[str, Any]] = []
        need_reproj = bool(src_crs and src_crs.upper() != "EPSG:4326")
        for idx, g in enumerate(geoms_raw):
            props = {f: vf.columns[f][idx] for f in vf.fields if f in vf.columns}
            props_list.append(props)
            if g is None or g.is_empty:
                geoms_wgs84.append(None)
                continue
            if need_reproj:
                try:
                    wgs_dict = transform_geom(src_crs, "EPSG:4326", mapping(g))
                    geoms_wgs84.append(shape(wgs_dict))
                except Exception:
                    geoms_wgs84.append(g)
            else:
                geoms_wgs84.append(g)
        fc = _build_wgs84_fc(geoms_wgs84, props_list, max_features=max_features)
        return fc, src_crs

    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    proc = ctx.Process(
        target=_spawn_read_any_vector_worker,
        args=(str(src), str(layer_name or ""), int(max_features), q),
        daemon=True,
    )
    proc.start()
    try:
        status, payload = q.get(timeout=45.0)
    except Exception as exc:
        proc.terminate()
        raise RuntimeError(f"Timed out reading vector file: {src.name}") from exc
    finally:
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.terminate()
    if status == "err":
        raise RuntimeError(str(payload))
    return payload
