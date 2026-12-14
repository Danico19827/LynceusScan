# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""QGIS project export for a finished processing session (Qt-free).

A session produces GIS products with QML sidecars, but opening them one by
one in QGIS loses the grouping, renderers and cartographic context. This
module writes a single ``lynceus.qgz`` project per session with relative
paths, embedded renderers, layer groups and a small manifest.

Design:
- No PyQGIS/QGIS runtime dependency: the project is XML + a ZIP container,
  built with the standard library. It targets the QGIS 4.2 schema (the
  current desktop generation, ``4.2.1``) and opens in 3.40+ as well.
- Only session-owned GIS products are exported: GeoTIFF/VRT, GPKG/GeoJSON
  and CSV tables. Point clouds, images, JSON metadata and external source
  files stay out of the project (v1).
- Embedded renderers come from the existing ``<product>.qml`` sidecars;
  a missing/corrupt sidecar falls back to QGIS defaults.
- Paths are relative to the project, so moving/copying the session folder
  keeps the project working.
- The project is generated after the end-of-run sweep, from the catalog on
  disk, so it never references deleted intermediates.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

from lynceus.processing.products import OutputProduct, products_from_session

PROJECT_NAME = "lynceus.qgz"
MANIFEST_NAME = "qgis_project_manifest.json"
PROJECT_VERSION = "4.2.1-Belém do Pará"
_EXPORTABLE_VIEWERS = {
    "raster",
    "vector",
    "table_csv",
    "point_cloud",
    "point_cloud_3d",
}


@dataclass
class _Layer:
    product: OutputProduct
    rel_path: str
    source: str
    layer_id: str
    name: str
    group: tuple[str, ...]
    provider: str
    kind: str
    crs: object | None = None
    bounds: tuple[float, float, float, float] | None = None
    geometry: str = ""
    wkb_type: str = ""
    style_xml: str | None = None
    labeling_xml: str | None = None
    style_error: str = ""
    visible: bool = True


@dataclass
class _Skipped:
    path: str
    reason: str


@dataclass
class _BuildResult:
    project: Path
    manifest: Path
    layers: list[_Layer] = field(default_factory=list)
    skipped: list[_Skipped] = field(default_factory=list)


def build_qgis_project(
    session_dir: str | os.PathLike,
    *,
    products: list[OutputProduct] | None = None,
    title: str | None = None,
) -> Path | None:
    """Write ``lynceus.qgz`` and its manifest for one session.

    Returns the project path when at least one exportable GIS product exists,
    else ``None``. Existing project/manifest files are replaced atomically;
    a failed write is raised to the caller (the controller treats it as a
    best-effort post-run step).
    """
    result = build_session_project(
        session_dir, products=products, title=title
    )
    return result.project if result is not None else None


def build_session_project(
    session_dir: str | os.PathLike,
    *,
    products: list[OutputProduct] | None = None,
    title: str | None = None,
) -> _BuildResult | None:
    """Build a session project and return the in-memory build details."""
    root = Path(session_dir).resolve()
    if not root.is_dir():
        return None
    if products is None:
        products = products_from_session(root)
    layers, skipped = _collect_layers(root, products)
    if not layers:
        return None
    layers.sort(key=_carto_sort_key)

    project_crs = _session_crs(root)
    crs_source = "session" if project_crs is not None else ""
    if project_crs is None:
        for layer in layers:
            if layer.crs is not None:
                project_crs = layer.crs
                crs_source = "layer"
                break
    if project_crs is None:
        # LiDAR sessions without a CRS still need a usable canvas. EPSG:3857
        # keeps metre-scale local/projected coordinates valid (unlike 4326,
        # where 500000 would be an invalid latitude) and QGIS treats
        # unreferenced rasters as belonging to the project CRS.
        project_crs = _fallback_crs()
        crs_source = "fallback" if project_crs is not None else ""
    extent = _project_extent(layers, project_crs)
    session_name = root.name or "session"
    project_title = title or f"LynceusScan — {session_name}"
    now = datetime.now(UTC).astimezone().replace(microsecond=0)
    xml = _project_xml(project_title, project_crs, layers, extent, now, root)
    project_path = root / PROJECT_NAME
    _write_qgz(project_path, xml)
    manifest_path = root / MANIFEST_NAME
    _write_manifest(
        manifest_path,
        root,
        project_title,
        project_crs,
        crs_source,
        extent,
        layers,
        skipped,
        now,
    )
    return _BuildResult(
        project=project_path, manifest=manifest_path,
        layers=layers, skipped=skipped,
    )


_BACKDROP_TOKENS = (
    "basemap",
    "ortho",
    "satellite",
    "rgb",
    "dtm",
    "dsm",
    "hillshade",
    "dem",
)


def _carto_sort_key(layer: _Layer) -> tuple[int, int, str]:
    """Order layers top-to-bottom: vectors > point clouds > thematic rasters > backdrops > tables."""
    if layer.provider == "ogr":
        geom = (layer.geometry or "").lower()
        sub = 0 if "point" in geom else (1 if "line" in geom else 2)
        return (0, sub, layer.name.lower())
    if layer.provider == "pdal":
        return (1, 0, layer.name.lower())
    if layer.provider == "gdal":
        low = f"{layer.name} {layer.rel_path} {layer.kind}".lower()
        is_backdrop = any(tok in low for tok in _BACKDROP_TOKENS)
        return (3 if is_backdrop else 2, 0, layer.name.lower())
    return (4, 0, layer.name.lower())


def _collect_layers(
    root: Path, products: list[OutputProduct]
) -> tuple[list[_Layer], list[_Skipped]]:
    layers: list[_Layer] = []
    skipped: list[_Skipped] = []
    seen_paths: set[tuple[str, str]] = set()
    has_segments = any(_is_segment(p) for p in products)
    name_counts: dict[str, int] = {}

    for product in products:
        path = product.path
        if product.payload_key == "source":
            skipped.append(_Skipped(path or product.name, "external source"))
            continue
        if product.viewer not in _EXPORTABLE_VIEWERS:
            skipped.append(
                _Skipped(path or product.name, f"unsupported viewer: {product.viewer}")
            )
            continue
        if not path:
            skipped.append(_Skipped(product.name, "missing path"))
            continue
        file_path = Path(path)
        if not file_path.is_file():
            skipped.append(_Skipped(path, "file not found"))
            continue
        try:
            rel = file_path.resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            skipped.append(_Skipped(path, "outside the session folder"))
            continue
        key = (rel, product.payload_key)
        if key in seen_paths:
            continue
        seen_paths.add(key)

        kind = _kind_for(product.viewer, file_path)
        if kind is None:
            skipped.append(_Skipped(path, "unsupported extension"))
            continue
        group = _group_for(product, has_segments)
        name = _dedupe_name(name_counts, product.name or file_path.name)
        layer_id = "lynceus_" + hashlib.sha1(
            f"{rel}|{product.iid}|{product.payload_key}|{product.segment}".encode()
        ).hexdigest()[:24]
        provider = (
            "delimitedtext"
            if kind == "table"
            else (
                "gdal"
                if kind == "raster"
                else ("pdal" if kind == "point_cloud" else "ogr")
            )
        )
        delim = _sniff_csv_delimiter(file_path) if kind == "table" else ","
        source = _datasource(rel, kind, delimiter=delim)
        crs, bounds, geometry, wkb_type = _spatial_metadata(file_path, kind)
        if not _usable_crs(crs):
            crs = None
        style_xml, labeling_xml, style_error = _style_and_labeling(
            file_path, kind
        )
        layers.append(
            _Layer(
                product=product,
                rel_path=rel,
                source=source,
                layer_id=layer_id,
                name=name,
                group=group,
                provider=provider,
                kind=kind,
                crs=crs,
                bounds=bounds,
                geometry=geometry,
                wkb_type=wkb_type,
                style_xml=style_xml,
                labeling_xml=labeling_xml,
                style_error=style_error,
            )
        )
    # Segmented sessions keep the per-segment layers for inspection but show
    # only the final (consolidated or VRT) layers by default: stacking every
    # segment at once makes independent renderers/scales look like seams.
    has_final = any(not _is_segment(layer.product) for layer in layers)
    if has_final:
        for layer in layers:
            layer.visible = not _is_segment(layer.product)
    return layers, skipped


def _is_segment(product: OutputProduct) -> bool:
    label = (product.segment or "").strip().lower()
    return bool(label) and not label.startswith("consolidated")


def _kind_for(viewer: str, path: Path) -> str | None:
    ext = path.suffix.lower()
    if viewer == "raster" and ext in {".tif", ".tiff", ".vrt"}:
        return "raster"
    if viewer == "vector" and ext in {".gpkg", ".geojson"}:
        return "vector"
    if viewer == "table_csv" and ext in {".csv", ".txt"}:
        return "table"
    if viewer in {"point_cloud", "point_cloud_3d"} and ext in {".las", ".laz"}:
        return "point_cloud"
    return None


def _group_for(product: OutputProduct, has_segments: bool) -> tuple[str, ...]:
    node_name = product.node_name or "Products"
    if _is_segment(product):
        return ("Segments", product.segment or "Segment", node_name)
    if has_segments:
        return ("Consolidated", node_name)
    return ("Products", node_name)


def _dedupe_name(
    counts: dict[str, int],
    name: str,
) -> str:
    """Make layer names unique project-wide.

    QGIS keys layers by name in several places (layer styles, shortcuts),
    so two layers called ``dtm.tif`` in different groups are still
    ambiguous. Suffixing every repeat keeps the layer tree readable.
    """
    count = counts.get(name, 0) + 1
    counts[name] = count
    return name if count == 1 else f"{name} ({count})"


def _sniff_csv_delimiter(path: Path) -> str:
    """Detect common CSV delimiters (comma, semicolon, tab) from the header."""
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            header = f.readline(4096)
    except OSError:
        return ","
    for cand in (";", "\t", ","):
        if cand in header:
            if cand == ";" and "," not in header:
                return ";"
            if cand == "\t" and "," not in header and ";" not in header:
                return "\t"
    # Fall back to dominant count among ;, \t, ,
    counts = {c: header.count(c) for c in (",", ";", "\t")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _datasource(rel: str, kind: str, delimiter: str = ",") -> str:
    encoded = quote(rel, safe="/._-~()")
    if kind == "table":
        delim_enc = quote(delimiter, safe="")
        return (
            f"file:./{encoded}?type=csv&delimiter={delim_enc}"
            "&geomType=none&xField=&yField="
        )
    return f"./{encoded}"


def _spatial_metadata(
    path: Path, kind: str
) -> tuple[object | None, tuple[float, float, float, float] | None, str, str]:
    if kind == "raster":
        return _raster_metadata(path)
    if kind == "point_cloud":
        return _point_cloud_metadata(path)
    if kind == "vector" and path.suffix.lower() == ".gpkg":
        return _gpkg_metadata(path)
    if kind == "vector":
        # GeoJSON is WGS84 by convention; QGIS reads the source CRS itself.
        try:
            from rasterio.crs import CRS

            return CRS.from_epsg(4326), None, "Polygon", "Polygon"
        except Exception:
            return None, None, "", ""
    return None, None, "", ""


def _point_cloud_metadata(path: Path):
    try:
        from lynceus.processing.point_counts import read_header

        header = read_header(path)
        if header is None:
            return None, None, "", ""
        bounds = header.get("bounds")
        crs = None
        crs_wkt = str(header.get("crs_wkt") or "").strip()
        crs_epsg = header.get("crs_epsg")
        if crs_epsg is not None or crs_wkt:
            try:
                from rasterio.crs import CRS

                if crs_epsg is not None:
                    crs = CRS.from_epsg(int(crs_epsg))
                elif crs_wkt:
                    crs = CRS.from_wkt(crs_wkt)
            except Exception:
                crs = None
        return crs, bounds, "", ""
    except Exception:
        return None, None, "", ""


def _raster_metadata(path: Path):
    try:
        import rasterio

        with rasterio.open(path) as dataset:
            crs = dataset.crs
            bounds = dataset.bounds
            if bounds is None:
                return crs, None, "", ""
            return crs, (bounds.left, bounds.bottom, bounds.right, bounds.top), "", ""
    except Exception:
        return None, None, "", ""


def _gpkg_metadata(path: Path):
    from lynceus.processing.gpkg_sqlite import open_gpkg_ro

    try:
        with open_gpkg_ro(path) as con:
            row = con.execute(
                "SELECT min_x, min_y, max_x, max_y, srs_id FROM gpkg_contents "
                "WHERE data_type = 'features' ORDER BY table_name LIMIT 1"
            ).fetchone()
            if row is None:
                return None, None, "", ""
            min_x, min_y, max_x, max_y, srs_id = row
            bounds = None
            if None not in (min_x, min_y, max_x, max_y):
                bounds = (float(min_x), float(min_y), float(max_x), float(max_y))
            geom = con.execute(
                "SELECT geometry_type_name FROM gpkg_geometry_columns "
                "ORDER BY table_name LIMIT 1"
            ).fetchone()
            geometry = str(geom[0]).title() if geom and geom[0] else "Unknown"
            wkb_type = geometry if geometry != "Unknown" else ""
            crs = None
            srs = con.execute(
                "SELECT organization, organization_coordsys_id, definition "
                "FROM gpkg_spatial_ref_sys WHERE srs_id = ?",
                (srs_id,),
            ).fetchone()
            if srs:
                org, code, definition = srs
                try:
                    from rasterio.crs import CRS

                    if str(org).upper() == "EPSG" and code:
                        crs = CRS.from_epsg(int(code))
                    elif definition:
                        crs = CRS.from_wkt(str(definition))
                except Exception:
                    crs = None
            return crs, bounds, geometry, wkb_type
    except Exception:
        return None, None, "", ""


def _style_and_labeling(
    path: Path, kind: str
) -> tuple[str | None, str | None, str]:
    if kind in {"table", "point_cloud"}:
        return None, None, ""
    qml = path.with_suffix(".qml")
    if not qml.is_file():
        return None, None, ""
    try:
        root = ET.fromstring(qml.read_text(encoding="utf-8"))
    except (OSError, ValueError, ET.ParseError) as exc:
        return None, None, f"unreadable QML: {exc}"
    if kind == "raster":
        pipe = root if root.tag == "pipe" else root.find(".//pipe")
        if pipe is None:
            return None, None, "QML has no raster pipe"
        _ensure_raster_pipe(pipe)
        return ET.tostring(pipe, encoding="unicode"), None, ""
    renderer = root if root.tag == "renderer-v2" else root.find(".//renderer-v2")
    labeling = root if root.tag == "labeling" else root.find(".//labeling")
    labeling_xml = (
        ET.tostring(labeling, encoding="unicode")
        if labeling is not None
        else None
    )
    if renderer is None:
        return None, labeling_xml, "QML has no vector renderer"
    return ET.tostring(renderer, encoding="unicode"), labeling_xml, ""


def _style_xml(path: Path, kind: str) -> tuple[str | None, str]:
    style_xml, _labeling_xml, err = _style_and_labeling(path, kind)
    return style_xml, err


def _ensure_raster_pipe(pipe: ET.Element) -> None:
    """Complete a QML ``<pipe>`` with the QGIS 4 pipeline stages.

    The renderer comes from the product's ``.qml``; the surrounding stages
    (resampling provider, brightness/contrast, resampling stage) are the
    same defaults QGIS 4 writes, so the layer looks exactly like the QML
    preview and survives a project re-save untouched.
    """
    provider = pipe.find("provider")
    if provider is None:
        provider = ET.Element("provider")
        pipe.insert(0, provider)
    if provider.find("resampling") is None:
        ET.SubElement(
            provider,
            "resampling",
            {
                "enabled": "false",
                "maxOversampling": "2",
                "zoomedInResamplingMethod": "nearestNeighbour",
                "zoomedOutResamplingMethod": "nearestNeighbour",
            },
        )
    renderer = pipe.find("rasterrenderer")
    if renderer is not None and "nodataColor" not in renderer.attrib:
        renderer.set("nodataColor", "")
    specs = (
        ("brightnesscontrast", {"brightness": "0", "contrast": "0", "gamma": "1"}),
        (
            "huesaturation",
            {
                "colorizeBlue": "128", "colorizeGreen": "128",
                "colorizeOn": "0", "colorizeRed": "255",
                "colorizeStrength": "100", "grayscaleMode": "0",
                "invertColors": "0", "saturation": "0",
            },
        ),
        ("rasterresampler", {"maxOversampling": "2"}),
    )
    for tag, attrs in specs:
        if pipe.find(tag) is None:
            element = ET.SubElement(pipe, tag)
            element.attrib.update(attrs)
    stage = pipe.find("resamplingStage")
    if stage is None:
        stage = ET.SubElement(pipe, "resamplingStage")
    stage.text = "resamplingFilter"


def _fallback_crs():
    """Display CRS for sessions whose source/product CRS is unknown."""
    try:
        from rasterio.crs import CRS

        return CRS.from_epsg(3857)
    except Exception:
        return None


def _session_crs(root: Path):
    try:
        meta = json.loads((root / "session_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    value = meta.get("crs") if isinstance(meta, dict) else None
    if not value:
        return None
    try:
        from rasterio.crs import CRS

        crs = CRS.from_user_input(value)
        return crs if _usable_crs(crs) else None
    except Exception:
        return None


def _session_identity(root: Path) -> tuple[str, str]:
    """``("saveUser", "saveUserFull")`` for the project header.

    Preferences > Operator travels in ``session_meta.json``; without it the
    OS account name is used so the project header is never empty.
    """
    name = ""
    try:
        meta = json.loads((root / "session_meta.json").read_text(encoding="utf-8"))
        operator = meta.get("operator") if isinstance(meta, dict) else None
        if isinstance(operator, dict):
            name = str(operator.get("name") or "").strip()
    except (OSError, ValueError):
        name = ""
    fallback = ""
    try:
        fallback = getpass.getuser()
    except Exception:
        fallback = ""
    full = name or fallback
    user = full.split()[0].lower() if full else fallback.lower()
    return user, full


def _usable_crs(crs) -> bool:
    """Reject local/undefined CRSs that QGIS cannot georeference."""
    if crs is None:
        return False
    try:
        if crs.to_epsg():
            return True
        return bool(crs.is_geographic or crs.is_projected)
    except Exception:
        return False


def _same_crs(left, right) -> bool:
    if left is None or right is None:
        return False
    try:
        left_epsg = left.to_epsg()
        right_epsg = right.to_epsg()
        if left_epsg and right_epsg:
            return int(left_epsg) == int(right_epsg)
        return left.to_wkt() == right.to_wkt()
    except Exception:
        return False


def _project_extent(layers: list[_Layer], project_crs):
    xs_min: list[float] = []
    ys_min: list[float] = []
    xs_max: list[float] = []
    ys_max: list[float] = []
    for layer in layers:
        if layer.bounds is None:
            continue
        # Layers without a CRS share the project coordinate space (QGIS
        # treats unreferenced rasters as project-CRS data). A layer with a
        # different, known CRS is left out instead of mixing apples/oranges.
        if (
            layer.crs is not None
            and project_crs is not None
            and not _same_crs(layer.crs, project_crs)
        ):
            continue
        xmin, ymin, xmax, ymax = layer.bounds
        xs_min.append(xmin)
        ys_min.append(ymin)
        xs_max.append(xmax)
        ys_max.append(ymax)
    if not xs_min:
        return None
    return (min(xs_min), min(ys_min), max(xs_max), max(ys_max))


def _srs_xml(crs, indent: int = 4) -> str:
    pad = " " * indent
    if crs is None:
        return _empty_srs(indent)
    wkt = ""
    proj4 = ""
    epsg = None
    geographic = False
    proj = ""
    try:
        wkt = crs.to_wkt(version="WKT2_2019")
        proj4 = (crs.to_proj4() or "").replace("=True", "")
        epsg = crs.to_epsg()
        geographic = bool(crs.is_geographic)
        proj = str(crs.to_dict().get("proj", ""))
    except Exception:
        pass
    authid = f"EPSG:{epsg}" if epsg else ""
    srid = str(epsg or 0)
    description = authid or "Unknown CRS"
    inner = pad + "  "
    return (
        f'{pad}<spatialrefsys nativeFormat="Wkt">\n'
        f"{inner}<wkt>{escape(wkt)}</wkt>\n"
        f"{inner}<proj4>{escape(proj4)}</proj4>\n"
        f"{inner}<srsid>0</srsid>\n"
        f"{inner}<srid>{srid}</srid>\n"
        f"{inner}<authid>{escape(authid)}</authid>\n"
        f"{inner}<description>{escape(description)}</description>\n"
        f"{inner}<projectionacronym>{escape(proj)}</projectionacronym>\n"
        f"{inner}<ellipsoidacronym></ellipsoidacronym>\n"
        f"{inner}<geographicflag>{'true' if geographic else 'false'}</geographicflag>\n"
        f"{pad}</spatialrefsys>"
    )


def _empty_srs(indent: int = 4) -> str:
    pad = " " * indent
    inner = pad + "  "
    return (
        f'{pad}<spatialrefsys nativeFormat="Wkt">\n'
        f"{inner}<wkt></wkt>\n"
        f"{inner}<proj4></proj4>\n"
        f"{inner}<srsid>0</srsid>\n"
        f"{inner}<srid>0</srid>\n"
        f"{inner}<authid></authid>\n"
        f"{inner}<description></description>\n"
        f"{inner}<projectionacronym></projectionacronym>\n"
        f"{inner}<ellipsoidacronym></ellipsoidacronym>\n"
        f"{inner}<geographicflag>false</geographicflag>\n"
        f"{pad}</spatialrefsys>"
    )


def _default_view_extent_xml(project_crs, extent) -> str:
    """QGIS 4 view extent; opens the project zoomed to its layers."""
    if project_crs is None or extent is None:
        return ""
    xmin, ymin, xmax, ymax = extent
    return (
        f'\n    <DefaultViewExtent xmax="{xmax:.6f}" xmin="{xmin:.6f}" '
        f'ymax="{ymax:.6f}" ymin="{ymin:.6f}">\n'
        f"{_srs_xml(project_crs, 6)}\n"
        "    </DefaultViewExtent>"
    )


def _project_xml(
    title: str,
    project_crs,
    layers: list[_Layer],
    extent: tuple[float, float, float, float] | None,
    now: datetime,
    root: Path,
) -> str:
    srs = _srs_xml(project_crs)
    tree = _tree_xml(layers)
    layer_xml = "\n".join(_layer_xml(layer) for layer in layers)
    order = "\n".join(
        f'    <layer id={quoteattr(layer.layer_id)}/>'
        for layer in reversed(layers)
    )
    view_extent = _default_view_extent_xml(project_crs, extent)
    created = now.isoformat(timespec="seconds")
    stamp = now.strftime("%Y-%m-%dT%H:%M:%S")
    user, user_full = _session_identity(root)
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis projectname={quoteattr(title)} saveDateTime="{stamp}" saveUser={quoteattr(user)} saveUserFull={quoteattr(user_full)} version="{PROJECT_VERSION}">
  <homePath path=""/>
  <title>{escape(title)}</title>
  <transaction mode="Disabled"/>
  <projectFlags set="0"/>
  <projectCrs>
{srs}
  </projectCrs>
  <verticalCrs>
{_empty_srs(4)}
  </verticalCrs>
  <elevation-shading-renderer combined-method="0" edl-distance="0.5" edl-distance-unit="0" edl-is-active="1" edl-strength="1000" hillshading-is-active="0" hillshading-is-multidirectional="0" hillshading-z-factor="1" is-active="0" light-altitude="45" light-azimuth="315"/>
{tree}
  <snapping-settings enabled="0" intersection-snapping="0" maxScale="0" minScale="0" mode="2" scaleDependencyMode="0" self-snapping="0" tolerance="12" type="1" unit="1">
    <individual-layer-settings/>
  </snapping-settings>
  <relations/>
  <polymorphicRelations/>
{_main_annotation_layer_xml()}
  <projectlayers>
{layer_xml}
  </projectlayers>
  <layerorder>
{order}
  </layerorder>
  <labelEngineSettings/>
  <properties name="properties">
    <properties name="Digitizing">
      <properties name="AvoidIntersectionsMode" type="int">0</properties>
    </properties>
    <properties name="Gui">
      <properties name="CanvasColorBluePart" type="int">255</properties>
      <properties name="CanvasColorGreenPart" type="int">255</properties>
      <properties name="CanvasColorRedPart" type="int">255</properties>
      <properties name="SelectionColorAlphaPart" type="int">255</properties>
      <properties name="SelectionColorBluePart" type="int">0</properties>
      <properties name="SelectionColorGreenPart" type="int">255</properties>
      <properties name="SelectionColorRedPart" type="int">255</properties>
    </properties>
    <properties name="Measurement">
      <properties name="AreaUnits" type="QString">m2</properties>
      <properties name="DistanceUnits" type="QString">meters</properties>
      <properties name="ScaleMethod" type="QString">HorizontalMiddle</properties>
    </properties>
    <properties name="PAL">
      <properties name="CandidatesLinePerCM" type="double">5</properties>
      <properties name="CandidatesPolygonPerCM" type="double">2.5</properties>
      <properties name="DrawLabelMetrics" type="bool">false</properties>
      <properties name="DrawRectOnly" type="bool">false</properties>
      <properties name="DrawUnplaced" type="bool">false</properties>
      <properties name="PlacementEngineVersion" type="int">1</properties>
      <properties name="SearchMethod" type="int">0</properties>
      <properties name="ShowingAllLabels" type="bool">false</properties>
      <properties name="ShowingCandidates" type="bool">false</properties>
      <properties name="ShowingPartialsLabels" type="bool">true</properties>
      <properties name="TextFormat" type="int">0</properties>
      <properties name="UnplacedColor" type="QString">255,0,0,255,rgb:1,0,0,1</properties>
    </properties>
    <properties name="Paths">
      <properties name="Absolute" type="bool">false</properties>
    </properties>
    <properties name="PositionPrecision">
      <properties name="Automatic" type="bool">true</properties>
      <properties name="DecimalPlaces" type="int">2</properties>
    </properties>
    <properties name="SpatialRefSys">
      <properties name="ProjectionsEnabled" type="int">1</properties>
    </properties>
  </properties>
  <dataDefinedServerProperties>
    <Option type="Map">
      <Option name="name" type="QString" value=""/>
      <Option name="properties"/>
      <Option name="type" type="QString" value="collection"/>
    </Option>
  </dataDefinedServerProperties>
  <visibility-presets/>
  <transformContext/>
  <projectMetadata>
    <identifier>{escape(title)}</identifier>
    <parentidentifier></parentidentifier>
    <language></language>
    <type></type>
    <title>{escape(title)}</title>
    <abstract>Generated by LynceusScan from a completed processing session.</abstract>
    <links/>
    <dates>
      <date type="Created" value="{created}"/>
    </dates>
    <author>LynceusScan</author>
    <creation>{created}</creation>
  </projectMetadata>
  <Annotations/>
  <Layouts/>
  <ElevationProfiles/>
  <SelectiveMaskingSourceSets/>
  <mapViewDocks3D/>
  <Bookmarks/>
  <Sensors/>
  <ProjectViewSettings UseProjectScales="0" rotation="0">
    <Scales/>{view_extent}
  </ProjectViewSettings>
  <ProjectStyleSettings DefaultSymbolOpacity="1" RandomizeDefaultSymbolColor="1" colorModel="Rgb" iccProfileId="attachment:///" projectStyleId="">
    <databases/>
  </ProjectStyleSettings>
  <ProjectTimeSettings cumulativeTemporalRange="0" frameRate="1" timeStep="1" timeStepUnit="h" totalMovieFrames="100"/>
  <ElevationProperties FilterInvertSlider="0">
    <terrainProvider type="flat">
      <TerrainProvider offset="0" scale="1"/>
    </terrainProvider>
  </ElevationProperties>
  <ProjectDisplaySettings CoordinateAxisOrder="Default" CoordinateType="MapCrs">
    <BearingFormat id="bearing">
      <Option type="Map">
        <Option name="decimal_separator" type="invalid"/>
        <Option name="decimals" type="int" value="6"/>
        <Option name="direction_format" type="int" value="0"/>
        <Option name="rounding_type" type="int" value="0"/>
        <Option name="show_plus" type="bool" value="false"/>
        <Option name="show_thousand_separator" type="bool" value="true"/>
        <Option name="show_trailing_zeros" type="bool" value="false"/>
        <Option name="thousand_separator" type="invalid"/>
      </Option>
    </BearingFormat>
    <GeographicCoordinateFormat id="geographiccoordinate">
      <Option type="Map">
        <Option name="angle_format" type="QString" value="DecimalDegrees"/>
        <Option name="decimal_separator" type="invalid"/>
        <Option name="decimals" type="int" value="6"/>
        <Option name="rounding_type" type="int" value="0"/>
        <Option name="show_leading_degree_zeros" type="bool" value="false"/>
        <Option name="show_leading_zeros" type="bool" value="false"/>
        <Option name="show_plus" type="bool" value="false"/>
        <Option name="show_suffix" type="bool" value="false"/>
        <Option name="show_thousand_separator" type="bool" value="true"/>
        <Option name="show_trailing_zeros" type="bool" value="false"/>
        <Option name="thousand_separator" type="invalid"/>
      </Option>
    </GeographicCoordinateFormat>
    <CoordinateCustomCrs>
{_coordinate_crs_srs()}
    </CoordinateCustomCrs>
  </ProjectDisplaySettings>
  <ProjectGpsSettings autoAddTrackVertices="0" autoCommitFeatures="0" destinationFollowsActiveLayer="1" destinationLayer="">
    <timeStampFields/>
  </ProjectGpsSettings>
</qgis>"""


def _coordinate_crs_srs() -> str:
    """WGS84 block QGIS 4 writes inside ProjectDisplaySettings."""
    try:
        from rasterio.crs import CRS

        return _srs_xml(CRS.from_epsg(4326), 6)
    except Exception:
        return _empty_srs(6)


def _main_annotation_layer_xml() -> str:
    """Empty annotation layer QGIS 4 always keeps in the project."""
    return f"""  <main-annotation-layer autoRefreshMode="Disabled" autoRefreshTime="0" hasScaleBasedVisibilityFlag="0" layerType="Annotation" legendPlaceholderImage="" maxScale="0" minScale="1e+08" refreshOnNotifyEnabled="0" refreshOnNotifyMessage="" styleCategories="AllStyleCategories" type="annotation">
    <id>Annotations_lynceus</id>
    <datasource></datasource>
    <layername>Annotations</layername>
    <srs>
{_empty_srs(6)}
    </srs>
    <resourceMetadata>
      <identifier></identifier>
      <parentidentifier></parentidentifier>
      <language></language>
      <type></type>
      <title></title>
      <abstract></abstract>
      <links/>
      <dates/>
      <fees></fees>
      <encoding></encoding>
      <crs>
{_empty_srs(10)}
      </crs>
      <extent/>
    </resourceMetadata>
    <items/>
    <flags>
      <Identifiable>1</Identifiable>
      <Removable>1</Removable>
      <Searchable>1</Searchable>
      <Private>0</Private>
    </flags>
    <customproperties>
      <Option/>
    </customproperties>
    <layerOpacity>1</layerOpacity>
    <blendMode>0</blendMode>
    <paintEffect/>
  </main-annotation-layer>"""


def _tree_xml(layers: list[_Layer]) -> str:
    tree: dict = {}
    for layer in layers:
        node = tree
        for group in layer.group:
            node = node.setdefault(group, {})
        node.setdefault("__layers__", []).append(layer)

    def visible(node: dict) -> bool:
        if any(layer.visible for layer in node.get("__layers__", [])):
            return True
        return any(
            visible(child)
            for name, child in node.items()
            if name != "__layers__"
        )

    def render(node: dict, depth: int) -> str:
        pad = "  " * depth
        parts: list[str] = []
        for name, child in node.items():
            if name == "__layers__":
                for layer in child:
                    checked = "Qt::Checked" if layer.visible else "Qt::Unchecked"
                    parts.append(
                        f"{pad}<layer-tree-layer checked=\"{checked}\" "
                        f"expanded=\"1\" id={quoteattr(layer.layer_id)} "
                        "legend_exp=\"\" legend_split_behavior=\"0\" "
                        f"name={quoteattr(layer.name)} patch_size=\"-1,-1\" "
                        f"providerKey={quoteattr(layer.provider)} "
                        f"source={quoteattr(layer.source)}>"
                        f"\n{pad}  <customproperties>\n{pad}    <Option/>"
                        f"\n{pad}  </customproperties>"
                        f"\n{pad}</layer-tree-layer>"
                    )
                continue
            checked = "Qt::Checked" if visible(child) else "Qt::Unchecked"
            expanded = "1" if visible(child) else "0"
            parts.append(
                f"{pad}<layer-tree-group checked=\"{checked}\" "
                f"expanded=\"{expanded}\" groupLayer=\"\" "
                f"name={quoteattr(name)} wms-group-request-mode=\"Normal\">"
                f"\n{pad}  <customproperties>\n{pad}    <Option/>"
                f"\n{pad}  </customproperties>"
            )
            parts.append(render(child, depth + 1))
            parts.append(f"{pad}</layer-tree-group>")
        return "\n".join(part for part in parts if part)

    custom_order = "\n".join(
        f"      <item>{escape(layer.layer_id)}</item>" for layer in layers
    )
    order_block = (
        '\n    <custom-order enabled="1">'
        + ("\n" + custom_order if custom_order else "")
        + "\n    </custom-order>"
    )
    return (
        "  <layer-tree-group>\n"
        "    <customproperties>\n"
        "      <Option/>\n"
        "    </customproperties>\n"
        + render(tree, 2)
        + order_block
        + "\n  </layer-tree-group>"
    )


_LAYER_FLAGS = """      <flags>
        <Identifiable>1</Identifiable>
        <Removable>1</Removable>
        <Searchable>1</Searchable>
        <Private>0</Private>
      </flags>"""

_OPTION_MAP_EMPTY = """<Option type="Map">
          <Option name="name" type="QString" value=""/>
          <Option name="properties"/>
          <Option name="type" type="QString" value="collection"/>
        </Option>"""

_DEFAULT_RASTER_PIPE = """<pipe>
        <provider>
          <resampling enabled="false" maxOversampling="2" zoomedInResamplingMethod="nearestNeighbour" zoomedOutResamplingMethod="nearestNeighbour"/>
        </provider>
        <rasterrenderer alphaBand="-1" gradient="BlackToWhite" grayBand="1" nodataColor="" opacity="1" type="singlebandgray">
          <rasterTransparency/>
          <minMaxOrigin>
            <limits>MinMax</limits>
            <extent>WholeRaster</extent>
            <statAccuracy>Estimated</statAccuracy>
            <cumulativeCutLower>0.02</cumulativeCutLower>
            <cumulativeCutUpper>0.98</cumulativeCutUpper>
            <stdDevFactor>2</stdDevFactor>
          </minMaxOrigin>
        </rasterrenderer>
        <brightnesscontrast brightness="0" contrast="0" gamma="1"/>
        <huesaturation colorizeBlue="128" colorizeGreen="128" colorizeOn="0" colorizeRed="255" colorizeStrength="100" grayscaleMode="0" invertColors="0" saturation="0"/>
        <rasterresampler maxOversampling="2"/>
        <resamplingStage>resamplingFilter</resamplingStage>
      </pipe>"""

_VECTOR_TAIL = """      <geometryOptions geometryPrecision="0" removeDuplicateNodes="0">
        <activeChecks type="StringList">
          <Option type="QString" value=""/>
        </activeChecks>
        <checkConfiguration/>
      </geometryOptions>
      <legend showLabelLegend="0" type="default-vector"/>
      <referencedLayers/>
      <referencingLayers/>
      <attributeactions/>
      <attributetableconfig actionWidgetStyle="dropDown" sortExpression="" sortOrder="0">
        <columns/>
      </attributetableconfig>
      <conditionalstyles>
        <rowstyles/>
        <fieldstyles/>
      </conditionalstyles>
      <storedexpressions/>
      <editform tolerant="1"></editform>
      <editforminit/>
      <editforminitcodesource>0</editforminitcodesource>
      <editforminitfilepath></editforminitfilepath>
      <editforminitcode><![CDATA[]]></editforminitcode>
      <featformsuppress>0</featformsuppress>
      <editorlayout>generatedlayout</editorlayout>
      <editable/>
      <labelOnTop/>
      <reuseLastValuePolicy/>
      <dataDefinedFieldProperties/>
      <widgets/>
      <previewExpression></previewExpression>
      <mapTip enabled="1"></mapTip>"""


def _layer_xml(layer: _Layer) -> str:
    srs_block = f"\n      <srs>\n{_srs_xml(layer.crs, 8)}\n      </srs>"
    extent_block = ""
    if layer.bounds is not None:
        xmin, ymin, xmax, ymax = layer.bounds
        extent_block = (
            "\n      <extent>\n"
            f"        <xmin>{xmin:.6f}</xmin>\n"
            f"        <ymin>{ymin:.6f}</ymin>\n"
            f"        <xmax>{xmax:.6f}</xmax>\n"
            f"        <ymax>{ymax:.6f}</ymax>\n"
            "      </extent>"
        )
    if layer.kind == "raster":
        attrs = (
            'hasScaleBasedVisibilityFlag="0" layerType="Raster" maxScale="0" '
            'minScale="1e+08" type="raster"'
        )
    elif layer.kind == "point_cloud":
        attrs = (
            'hasScaleBasedVisibilityFlag="0" layerType="PointCloud" maxScale="0" '
            'minScale="1e+08" sync3DRendererTo2DRenderer="1" type="pointcloud"'
        )
    else:
        geometry = (layer.geometry or "Unknown") if layer.kind == "vector" else (
            "No geometry"
        )
        wkb = (layer.wkb_type or "Unknown") if layer.kind == "vector" else (
            "NoGeometry"
        )
        labels_enabled = "1" if layer.labeling_xml else "0"
        attrs = (
            f'geometry={quoteattr(geometry)} hasScaleBasedVisibilityFlag="0" '
            f'labelsEnabled="{labels_enabled}" layerType="Vector" maxScale="0" '
            'minScale="1e+08" readOnly="0" simplifyAlgorithm="0" '
            'simplifyDrawingHints="1" simplifyDrawingTol="1" simplifyLocal="1" '
            f'simplifyMaxScale="1" symbologyReferenceScale="-1" type="vector" '
            f"wkbType={quoteattr(wkb)}"
        )
    head = f"""    <maplayer autoRefreshMode="Disabled" autoRefreshTime="0" {attrs} legendPlaceholderImage="" refreshOnNotifyEnabled="0" refreshOnNotifyMessage="" styleCategories="AllStyleCategories">
      <id>{escape(layer.layer_id)}</id>
      <datasource>{escape(layer.source)}</datasource>
      <layername>{escape(layer.name)}</layername>{srs_block}{extent_block}
      <resourceMetadata>
        <identifier></identifier>
        <parentidentifier></parentidentifier>
        <language></language>
        <type>dataset</type>
        <title></title>
        <abstract></abstract>
        <links/>
        <dates/>
        <fees></fees>
        <encoding></encoding>
        <crs>
{_srs_xml(layer.crs, 10)}
        </crs>
        <extent/>
      </resourceMetadata>"""
    if layer.kind == "raster":
        pipe = layer.style_xml or _DEFAULT_RASTER_PIPE
        body = f"""      <provider>gdal</provider>
      <noData>
        <noDataList bandNo="1" useSrcNoData="1"/>
      </noData>
      <map-layer-style-manager current="default">
        <map-layer-style name="default"/>
      </map-layer-style-manager>
{_LAYER_FLAGS}
      <temporal bandNumber="1" enabled="0" fetchMode="0" mode="0">
        <fixedRange>
          <start></start>
          <end></end>
        </fixedRange>
      </temporal>
      <elevation band="1" enabled="0" mode="RepresentsElevationSurface" symbology="Line" zoffset="0" zscale="1"/>
      <customproperties>
        <Option type="Map">
          <Option name="identify/format" type="QString" value="Value"/>
        </Option>
      </customproperties>
      <mapTip enabled="1"></mapTip>
      <pipe-data-defined-properties>
        {_OPTION_MAP_EMPTY}
      </pipe-data-defined-properties>
      {pipe}
      <blendMode>0</blendMode>
      <legend/>"""
    elif layer.kind == "point_cloud":
        body = f"""      <provider encoding="UTF-8">{layer.provider}</provider>
      <map-layer-style-manager current="default">
        <map-layer-style name="default"/>
      </map-layer-style-manager>
{_LAYER_FLAGS}
      <customproperties>
        <Option/>
      </customproperties>
      <elevation zoffset="0" zscale="1"/>
      <renderer maximumScreenError="0.3" maximumScreenErrorUnit="MM" pointSize="1" pointSizeUnit="MM" pointSymbol="1" type="extent"/>
      <blendMode>0</blendMode>
      <layerOpacity>1</layerOpacity>"""
    else:
        renderer = layer.style_xml or ""
        labeling = f"\n      {layer.labeling_xml}" if layer.labeling_xml else ""
        body = f"""      <provider encoding="UTF-8">{layer.provider}</provider>
      <vectorjoins/>
      <layerDependencies/>
      <dataDependencies/>
      <expressionfields/>
      <map-layer-style-manager current="default">
        <map-layer-style name="default"/>
      </map-layer-style-manager>
      <auxiliaryLayer/>
{_LAYER_FLAGS}
      <temporal accumulate="0" durationField="" durationUnit="min" enabled="0" endExpression="" endField="" fixedDuration="0" limitMode="0" mode="0" startExpression="" startField="">
        <fixedRange>
          <start></start>
          <end></end>
        </fixedRange>
      </temporal>
      <elevation binding="Centroid" clamping="Terrain" customToleranceEnabled="1" extrusion="0" extrusionEnabled="0" respectLayerSymbol="1" showMarkerSymbolInSurfacePlots="0" symbology="Line" type="IndividualFeatures" zoffset="0" zscale="1"/>
      {renderer}{labeling}
      <selection mode="Default">
        <selectionColor invalid="1"/>
      </selection>
      <customproperties>
        <Option/>
      </customproperties>
      <blendMode>0</blendMode>
      <featureBlendMode>0</featureBlendMode>
      <layerOpacity>1</layerOpacity>
{_VECTOR_TAIL}"""
    return head + "\n" + body + "\n    </maplayer>"


def _write_qgz(path: Path, xml: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo("lynceus.qgs", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, xml.encode("utf-8"))
    temp.replace(path)


def _write_manifest(
    path: Path,
    root: Path,
    title: str,
    project_crs,
    crs_source: str,
    extent,
    layers: list[_Layer],
    skipped: list[_Skipped],
    now: datetime,
) -> None:
    authid = ""
    if project_crs is not None:
        try:
            epsg = project_crs.to_epsg()
            authid = f"EPSG:{epsg}" if epsg else ""
        except Exception:
            authid = ""
    manifest = {
        "schema": 1,
        "project": PROJECT_NAME,
        "title": title,
        "generated_at": now.isoformat(timespec="seconds"),
        "qgis_version": PROJECT_VERSION,
        "crs": authid,
        "crs_source": crs_source or None,
        "extent": list(extent) if extent else None,
        "layers": [
            {
                "name": layer.name,
                "group": list(layer.group),
                "path": layer.rel_path,
                "kind": layer.kind,
                "iid": layer.product.iid,
                "segment": layer.product.segment,
                "visible": layer.visible,
                "style_embedded": bool(layer.style_xml),
                "style_error": layer.style_error or None,
            }
            for layer in layers
        ],
        "skipped": [
            {"path": item.path, "reason": item.reason} for item in skipped
        ],
        "counts": {
            "layers": len(layers),
            "raster": sum(1 for layer in layers if layer.kind == "raster"),
            "vector": sum(1 for layer in layers if layer.kind == "vector"),
            "table": sum(1 for layer in layers if layer.kind == "table"),
            "point_cloud": sum(
                1 for layer in layers if layer.kind == "point_cloud"
            ),
            "skipped": len(skipped),
        },
    }
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp.replace(path)
