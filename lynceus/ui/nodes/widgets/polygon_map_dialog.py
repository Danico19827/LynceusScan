# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Interactive 2D satellite-map polygon digitizer & vertex editor (Qt UI).

Uses pure Web Mercator (EPSG:3857) XYZ tiles via ``lynceus.ui.viewers.basemap``
without importing geopandas/pyproj/GDAL in the GUI process (preserving the
single-PROJ-stack invariant).
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt, Signal, Slot
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lynceus.nodes.vector.draw_polygons import (
    auto_utm_epsg,
    circle_ring_lonlat,
    empty_feature_collection,
    feature_area_m2,
    format_area,
    normalize_feature_collection,
    rectangle_ring_lonlat,
    resolve_target_crs,
    smooth_ring_chaikin,
    split_polygon_ring_by_line,
)
from lynceus.plugins.locale import t
from lynceus.ui.viewers.basemap import (
    BASEMAP_PRESETS,
    _fetch_tile_bytes,
    basemap_supports_date,
    get_basemap_preset,
    resolve_basemap_template,
)

_TILE_SIZE = 256
_MIN_ZOOM = 2
_MAX_ZOOM = 23
_EARTH_RADIUS_M = 6378137.0
_WEBMERCATOR_HALF_M = 20037508.342789244

_PALETTE = (
    "#5aa9e6",
    "#7fc97f",
    "#f0a860",
    "#e07a9a",
    "#b08ee8",
    "#5fd0c4",
    "#e8d26a",
)


def lonlat_to_norm_merc(lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 lon/lat to normalized [0, 1] Web Mercator coordinates."""
    lat_c = max(-85.05112878, min(85.05112878, float(lat)))
    nx = (float(lon) + 180.0) / 360.0
    ny = (1.0 - math.asinh(math.tan(math.radians(lat_c))) / math.pi) / 2.0
    return nx, ny


def lonlat_to_world_px(lon: float, lat: float, zoom: float) -> tuple[float, float]:
    """Convert WGS84 lon/lat to global Web Mercator pixel coordinates at *zoom*."""
    lat_c = max(-85.05112878, min(85.05112878, float(lat)))
    scale = _TILE_SIZE * (2.0 ** zoom)
    wx = (float(lon) + 180.0) / 360.0 * scale
    lat_rad = math.radians(lat_c)
    wy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * scale
    return wx, wy


def world_px_to_lonlat(wx: float, wy: float, zoom: float) -> tuple[float, float]:
    """Convert global Web Mercator pixel coordinates at *zoom* to WGS84 lon/lat."""
    scale = _TILE_SIZE * (2.0 ** zoom)
    lon = (float(wx) / scale) * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * (float(wy) / scale)
    lat = math.degrees(math.atan(math.sinh(n)))
    return max(-180.0, min(180.0, lon)), max(-85.05112878, min(85.05112878, lat))


def _haversine_m(lon0: float, lat0: float, lon1: float, lat1: float) -> float:
    p1, p2 = math.radians(lat0), math.radians(lat1)
    dp = math.radians(lat1 - lat0)
    dl = math.radians(lon1 - lon0)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _color_for_index(idx: int) -> QColor:
    return QColor(_PALETTE[idx % len(_PALETTE)])


def _feature_outer_ring(feature: dict) -> list[tuple[float, float]]:
    geom = feature.get("geometry") or {}
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon" and coords and coords[0]:
        pts = [(float(p[0]), float(p[1])) for p in coords[0]]
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]
        return pts
    return []


def _make_polygon_feature(
    ring: list[tuple[float, float]],
    label: str,
    *,
    properties: dict | None = None,
    holes: list | None = None,
) -> dict:
    pts = [[float(x), float(y)] for x, y in ring]
    if pts and pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    props = dict(properties) if isinstance(properties, dict) else {}
    props["label"] = label
    coords = [pts]
    if holes:
        coords.extend(copy.deepcopy(holes))
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {"type": "Polygon", "coordinates": coords},
    }


def _point_in_poly_px(pt: QPointF, poly: list[QPointF]) -> bool:
    if len(poly) < 3:
        return False
    inside = False
    x, y = pt.x(), pt.y()
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i].x(), poly[i].y()
        xj, yj = poly[j].x(), poly[j].y()
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


class _InteractiveMapCanvas(QWidget):
    """Slippy XYZ satellite map with polygon drawing, vertex editing, and split."""

    features_changed = Signal()
    selection_changed = Signal(int)
    cursor_moved = Signal(float, float, int)
    _tile_fetched = Signal(str, str, int, int, int, object, str)
    _custom_raster_ready = Signal(object, object, object)

    def __init__(
        self,
        basemap_id: str = "satellite",
        basemap_date: str = "",
        tile_fetcher=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(560, 440)

        self._basemap_id = basemap_id or "satellite"
        self._basemap_date = str(basemap_date or "").strip()
        self._tile_fetcher = tile_fetcher
        self._zoom: int = 11
        # Default view: Jujuy / NW Argentina region if empty; auto-fits features when present.
        self._center_lon: float = -65.2995
        self._center_lat: float = -24.1858

        self._tool: str = "polygon"  # select | polygon | freehand | rect | circle | cut
        self._fill_enabled: bool = True

        self._features: list[dict] = []
        self._norm_cache: list[
            tuple[list[tuple[float, float]], tuple[float, float, float, float], tuple[float, float], str]
        ] | None = None
        self._selected_idx: int = -1
        self._selected_indices: set[int] = set()
        self._undo_stack: list[list[dict]] = []
        self._redo_stack: list[list[dict]] = []

        # Interactive transient state
        self._draft_pts: list[tuple[float, float]] = []
        self._cursor_lonlat: tuple[float, float] | None = None
        self._drag_origin: QPointF | None = None
        self._drag_lonlat_start: tuple[float, float] | None = None
        self._drag_lonlat_now: tuple[float, float] | None = None
        self._box_select_start: QPointF | None = None
        self._box_select_now: QPointF | None = None
        self._box_select_additive: bool = False
        self._panning: bool = False
        self._pan_last_pos: QPointF | None = None
        self._dragging_vertex: int | None = None
        self._vertex_undo_pushed: bool = False

        # Async XYZ tile cache (GUI-thread QPixmaps)
        self._pixmaps: dict[tuple[str, str, int, int, int], QPixmap] = {}
        self._pending_tiles: set[tuple[str, str, int, int, int]] = set()
        self._resolved_template_cache: dict[tuple[str, str], tuple[str, str]] = {}
        self._tpl_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=6)
        self._tile_fetched.connect(
            self._on_tile_fetched, Qt.ConnectionType.QueuedConnection
        )

        # Optional local georeferenced GeoTIFF orthomosaic background
        self._custom_raster_path: str | None = None
        self._custom_raster_bounds_3857: tuple[float, float, float, float] | None = None
        self._custom_raster_bounds_4326: tuple[float, float, float, float] | None = None
        self._custom_raster_stretch: list[tuple[float, float]] | None = None
        self._custom_raster_qml: list[tuple[float, tuple[int, int, int]]] | None = None
        self._custom_raster_single_band: bool = False
        self._custom_raster_cache_key: tuple | None = None
        self._custom_raster_rendering_key: tuple | None = None
        self._custom_raster_pixmap: QPixmap | None = None
        self._custom_raster_pixmap_bounds_3857: tuple[float, float, float, float] | None = None
        self._custom_raster_pending_req: tuple | None = None
        self._custom_raster_timer = QTimer(self)
        self._custom_raster_timer.setSingleShot(True)
        self._custom_raster_timer.setInterval(55)
        self._custom_raster_timer.timeout.connect(self._dispatch_custom_raster_render)
        self._custom_raster_ready.connect(
            self._on_custom_raster_ready, Qt.ConnectionType.QueuedConnection
        )

    def shutdown(self) -> None:
        self._cancelled.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -- public API ---------------------------------------------------------

    def set_basemap(self, basemap_id: str) -> None:
        self._basemap_id = basemap_id or "satellite"
        self.update()

    def basemap(self) -> str:
        return self._basemap_id

    def set_basemap_date(self, basemap_date: str) -> None:
        self._basemap_date = str(basemap_date or "").strip()
        self.update()

    def basemap_date(self) -> str:
        return self._basemap_date

    def set_custom_raster(self, path: str | None, *, fit: bool = True) -> None:
        """Load or clear a local georeferenced raster (GeoTIFF/VRT) as high-res background."""
        self._custom_raster_timer.stop()
        self._custom_raster_pending_req = None
        self._custom_raster_cache_key = None
        self._custom_raster_rendering_key = None
        self._custom_raster_pixmap = None
        self._custom_raster_pixmap_bounds_3857 = None
        if not path:
            self._custom_raster_path = None
            self._custom_raster_bounds_3857 = None
            self._custom_raster_bounds_4326 = None
            self._custom_raster_stretch = None
            self._custom_raster_qml = None
            self._custom_raster_single_band = False
            self.update()
            return

        import numpy as np
        import rasterio
        from rasterio.warp import transform_bounds
        from lynceus.nodes.lidar.clean.colorize_cloud import (
            _global_stretch_bounds,
            _parse_qml_stops,
        )

        p_str = str(path)
        with rasterio.open(p_str) as ds:
            if ds.crs is None:
                raise RuntimeError(
                    t("Raster has no coordinate reference system (CRS) and cannot be placed on the map.")
                )
            b3857 = transform_bounds(ds.crs, "EPSG:3857", *ds.bounds, densify_pts=8)
            b4326 = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=8)
            single = ds.count == 1
            read_bands = (1,) if single else (1, 2, 3) if ds.count >= 3 else (1,)
            if not single and ds.count < 3:
                single = True
            stretch, _ = _global_stretch_bounds(ds, read_bands, ds.nodata)
            qml = _parse_qml_stops(p_str) if single else None

        self._custom_raster_path = p_str
        self._custom_raster_bounds_3857 = tuple(float(v) for v in b3857)
        self._custom_raster_bounds_4326 = tuple(float(v) for v in b4326)
        self._custom_raster_stretch = [(float(lo), float(hi)) for lo, hi in stretch]
        self._custom_raster_qml = qml
        self._custom_raster_single_band = single
        if fit and self._custom_raster_bounds_4326 is not None:
            minx, miny, maxx, maxy = self._custom_raster_bounds_4326
            if all(math.isfinite(v) for v in (minx, miny, maxx, maxy)):
                self._center_lon = (minx + maxx) / 2.0
                self._center_lat = (miny + maxy) / 2.0
                w_px = max(320, self.width())
                h_px = max(240, self.height())
                for z in range(_MAX_ZOOM, _MIN_ZOOM - 1, -1):
                    x0, y0 = lonlat_to_world_px(minx, maxy, z)
                    x1, y1 = lonlat_to_world_px(maxx, miny, z)
                    if abs(x1 - x0) <= w_px * 0.85 and abs(y1 - y0) <= h_px * 0.85:
                        self._zoom = z
                        break
                else:
                    self._zoom = _MIN_ZOOM
        # Trigger immediate render for current viewport
        _ = np  # keep numpy imported cleanly if needed later
        self.update()

    def custom_raster_path(self) -> str | None:
        return self._custom_raster_path

    def set_tool(self, tool: str) -> None:
        self._tool = tool
        self._draft_pts.clear()
        self._drag_lonlat_start = None
        self._drag_lonlat_now = None
        self._box_select_start = None
        self._box_select_now = None
        self._dragging_vertex = None
        if tool == "select":
            self.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def set_fill_enabled(self, enabled: bool) -> None:
        self._fill_enabled = bool(enabled)
        self.update()

    def set_features(self, features: list[dict], fit: bool = True) -> None:
        self._features = copy.deepcopy(features)
        self._norm_cache = None
        self._selected_idx = 0 if self._features else -1
        self._selected_indices = {0} if self._features else set()
        self._undo_stack.clear()
        self._redo_stack.clear()
        if fit and self._features:
            self.fit_all_features()
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def features(self) -> list[dict]:
        return copy.deepcopy(self._features)

    def raw_features(self) -> list[dict]:
        return self._features

    def import_features(
        self, new_features: list[dict], *, replace: bool = False
    ) -> None:
        if not new_features:
            return
        self._push_undo()
        self._norm_cache = None
        copied = copy.deepcopy(new_features)
        if replace:
            self._features = copied
            self._selected_idx = 0
            self._selected_indices = {0}
        else:
            start = len(self._features)
            self._features.extend(copied)
            self._selected_idx = start
            self._selected_indices = {start}
        self.fit_all_features()
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def selected_index(self) -> int:
        return self._selected_idx

    def selected_indices(self) -> set[int]:
        return set(self._selected_indices)

    def select_feature(self, idx: int) -> None:
        if -1 <= idx < len(self._features):
            self._selected_idx = idx
            self._selected_indices = {idx} if idx >= 0 else set()
            self.selection_changed.emit(self._selected_idx)
            self.update()

    def select_features(self, indices: set[int] | list[int], primary: int | None = None) -> None:
        valid = {i for i in indices if 0 <= i < len(self._features)}
        self._selected_indices = valid
        if primary is not None and primary in valid:
            self._selected_idx = primary
        elif valid:
            self._selected_idx = min(valid)
        else:
            self._selected_idx = -1
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def rename_feature(self, idx: int, label: str) -> None:
        if 0 <= idx < len(self._features):
            self._push_undo()
            self._features[idx].setdefault("properties", {})["label"] = label
            self.features_changed.emit()
            self.update()

    def delete_selected(self) -> None:
        targets = sorted(
            (i for i in self._selected_indices if 0 <= i < len(self._features)),
            reverse=True,
        )
        if not targets and 0 <= self._selected_idx < len(self._features):
            targets = [self._selected_idx]
        if not targets:
            return
        self._push_undo()
        self._norm_cache = None
        for idx in targets:
            self._features.pop(idx)
        if self._features:
            next_idx = min(targets[-1], len(self._features) - 1)
            self._selected_idx = next_idx
            self._selected_indices = {next_idx}
        else:
            self._selected_idx = -1
            self._selected_indices = set()
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def smooth_selected(self) -> None:
        if not (0 <= self._selected_idx < len(self._features)):
            return
        ring = _feature_outer_ring(self._features[self._selected_idx])
        if len(ring) < 3:
            return
        smoothed = smooth_ring_chaikin(ring, iterations=1)
        if len(smoothed) < 4:
            return
        self._push_undo()
        feat = self._features[self._selected_idx]
        props = feat.get("properties") or {}
        label = props.get("label", f"Polygon {self._selected_idx + 1}")
        holes = (feat.get("geometry") or {}).get("coordinates", [])[1:]
        self._features[self._selected_idx] = _make_polygon_feature(
            smoothed, label, properties=props, holes=holes
        )
        self.features_changed.emit()
        self.update()

    def undo(self) -> None:
        if not self._undo_stack:
            return
        self._redo_stack.append(copy.deepcopy(self._features))
        self._features = self._undo_stack.pop()
        self._norm_cache = None
        if self._selected_idx >= len(self._features):
            self._selected_idx = len(self._features) - 1
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def redo(self) -> None:
        if not self._redo_stack:
            return
        self._undo_stack.append(copy.deepcopy(self._features))
        self._features = self._redo_stack.pop()
        self._norm_cache = None
        if self._selected_idx >= len(self._features):
            self._selected_idx = len(self._features) - 1
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def center_on(self, lon: float, lat: float, zoom: int | None = None) -> None:
        self._center_lon = max(-180.0, min(180.0, float(lon)))
        self._center_lat = max(-85.0, min(85.0, float(lat)))
        if zoom is not None:
            self._zoom = max(_MIN_ZOOM, min(_MAX_ZOOM, int(zoom)))
        self.update()

    def fit_bounds(
        self, min_lon: float, min_lat: float, max_lon: float, max_lat: float
    ) -> None:
        cx = (min_lon + max_lon) / 2.0
        cy = (min_lat + max_lat) / 2.0
        w = max(200, self.width())
        h = max(200, self.height())
        best_z = _MIN_ZOOM
        for z in range(_MAX_ZOOM, _MIN_ZOOM - 1, -1):
            x0, y0 = lonlat_to_world_px(min_lon, max_lat, z)
            x1, y1 = lonlat_to_world_px(max_lon, min_lat, z)
            if (x1 - x0) <= w * 0.78 and (y1 - y0) <= h * 0.78:
                best_z = z
                break
        self.center_on(cx, cy, best_z)

    def fit_feature(self, idx: int) -> None:
        if not (0 <= idx < len(self._features)):
            return
        ring = _feature_outer_ring(self._features[idx])
        if not ring:
            return
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        self.fit_bounds(min(lons), min(lats), max(lons), max(lats))

    def fit_all_features(self) -> None:
        lons: list[float] = []
        lats: list[float] = []
        for feat in self._features:
            for lon, lat in _feature_outer_ring(feat):
                lons.append(lon)
                lats.append(lat)
        if lons and lats:
            self.fit_bounds(min(lons), min(lats), max(lons), max(lats))

    # -- coordinate transforms ----------------------------------------------

    def _screen_to_lonlat(self, pos: QPointF) -> tuple[float, float]:
        cx, cy = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
        wx = cx + (pos.x() - self.width() / 2.0)
        wy = cy + (pos.y() - self.height() / 2.0)
        return world_px_to_lonlat(wx, wy, self._zoom)

    def _lonlat_to_screen(self, lon: float, lat: float) -> QPointF:
        cx, cy = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
        wx, wy = lonlat_to_world_px(lon, lat, self._zoom)
        return QPointF(
            self.width() / 2.0 + (wx - cx),
            self.height() / 2.0 + (wy - cy),
        )

    def _push_undo(self) -> None:
        self._undo_stack.append(copy.deepcopy(self._features))
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._norm_cache = None

    @staticmethod
    def _build_norm_entry(
        feat: dict, idx: int
    ) -> tuple[list[tuple[float, float]], tuple[float, float, float, float], tuple[float, float], str]:
        ring = _feature_outer_ring(feat)
        label = str((feat.get("properties") or {}).get("label") or f"Polygon {idx + 1}")
        if len(ring) < 3:
            return [], (0.0, 0.0, 0.0, 0.0), (0.0, 0.0), label
        npts = [lonlat_to_norm_merc(lon, lat) for lon, lat in ring]
        xs = [p[0] for p in npts]
        ys = [p[1] for p in npts]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        center = (sum(xs) / len(npts), sum(ys) / len(npts))
        return npts, bbox, center, label

    def _ensure_norm_cache(
        self,
    ) -> list[
        tuple[list[tuple[float, float]], tuple[float, float, float, float], tuple[float, float], str]
    ]:
        if self._norm_cache is None:
            self._norm_cache = [
                self._build_norm_entry(feat, idx)
                for idx, feat in enumerate(self._features)
            ]
        return self._norm_cache

    def _next_label(self) -> str:
        return f"Polygon {len(self._features) + 1}"

    # -- tile fetching ------------------------------------------------------

    def _request_tile(
        self, preset_id: str, date_str: str, z: int, tx: int, ty: int
    ) -> None:
        key = (preset_id, date_str, z, tx, ty)
        if key in self._pixmaps or key in self._pending_tiles:
            return
        if self._tile_fetcher is None and os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        preset = get_basemap_preset(preset_id)
        if not preset.url_template:
            return
        self._pending_tiles.add(key)
        fetcher = self._tile_fetcher or _fetch_tile_bytes

        def _worker() -> None:
            if self._cancelled.is_set():
                return
            with self._tpl_lock:
                tpl_entry = self._resolved_template_cache.get((preset_id, date_str))
            if tpl_entry is None:
                tpl_entry = resolve_basemap_template(preset_id, date_str)
                with self._tpl_lock:
                    self._resolved_template_cache[(preset_id, date_str)] = tpl_entry
            url_tpl, attr = tpl_entry
            if not url_tpl:
                return
            url = url_tpl.format(z=z, x=tx, y=ty)
            raw = fetcher(url, self._cancelled)
            if not self._cancelled.is_set():
                self._tile_fetched.emit(preset_id, date_str, z, tx, ty, raw, attr)

        try:
            self._pool.submit(_worker)
        except RuntimeError:
            self._pending_tiles.discard(key)

    @Slot(str, str, int, int, int, object, str)
    def _on_tile_fetched(
        self,
        preset_id: str,
        date_str: str,
        z: int,
        tx: int,
        ty: int,
        raw: object,
        attr: str,
    ) -> None:
        key = (preset_id, date_str, z, tx, ty)
        self._pending_tiles.discard(key)
        if isinstance(raw, (bytes, bytearray)) and raw:
            pm = QPixmap()
            if pm.loadFromData(bytes(raw)):
                if len(self._pixmaps) > 512:
                    self._pixmaps.pop(next(iter(self._pixmaps)))
                self._pixmaps[key] = pm
                preset = get_basemap_preset(self._basemap_id)
                active_date = (
                    self._basemap_date if basemap_supports_date(self._basemap_id) else ""
                )
                target_z = min(self._zoom, preset.max_zoom)
                if (
                    preset_id == self._basemap_id
                    and date_str == active_date
                    and z == target_z
                ):
                    self.update()

    # -- painting -----------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0d1321"))

        self._paint_tiles(painter)
        self._paint_custom_raster(painter)
        self._paint_features(painter)
        self._paint_draft(painter)
        self._paint_attribution(painter)
        painter.end()

    def _viewport_bounds_3857(self) -> tuple[float, float, float, float]:
        scale = _TILE_SIZE * (2.0 ** self._zoom)
        cx, cy = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
        half_w = max(1.0, self.width() / 2.0)
        half_h = max(1.0, self.height() / 2.0)
        left_px = cx - half_w
        right_px = cx + half_w
        top_px = cy - half_h
        bottom_px = cy + half_h
        mx0 = (left_px / scale) * (2.0 * _WEBMERCATOR_HALF_M) - _WEBMERCATOR_HALF_M
        mx1 = (right_px / scale) * (2.0 * _WEBMERCATOR_HALF_M) - _WEBMERCATOR_HALF_M
        my1 = _WEBMERCATOR_HALF_M - (top_px / scale) * (2.0 * _WEBMERCATOR_HALF_M)
        my0 = _WEBMERCATOR_HALF_M - (bottom_px / scale) * (2.0 * _WEBMERCATOR_HALF_M)
        return mx0, my0, mx1, my1

    def _merc3857_rect_to_screen(self, b3857: tuple[float, float, float, float]) -> QRectF:
        vx0, vy0, vx1, vy1 = self._viewport_bounds_3857()
        vw = max(1e-6, vx1 - vx0)
        vh = max(1e-6, vy1 - vy0)
        bx0, by0, bx1, by1 = b3857
        sx0 = ((bx0 - vx0) / vw) * self.width()
        sx1 = ((bx1 - vx0) / vw) * self.width()
        sy0 = ((vy1 - by1) / vh) * self.height()
        sy1 = ((vy1 - by0) / vh) * self.height()
        return QRectF(sx0, sy0, sx1 - sx0, sy1 - sy0)

    def _paint_custom_raster(self, painter: QPainter) -> None:
        if not self._custom_raster_path or self._custom_raster_bounds_3857 is None:
            return
        w = max(1, self.width())
        h = max(1, self.height())
        vx0, vy0, vx1, vy1 = self._viewport_bounds_3857()
        rx0, ry0, rx1, ry1 = self._custom_raster_bounds_3857
        if rx1 < vx0 or rx0 > vx1 or ry1 < vy0 or ry0 > vy1:
            return

        if (
            self._custom_raster_pixmap is not None
            and self._custom_raster_pixmap_bounds_3857 is not None
        ):
            target_rect = self._merc3857_rect_to_screen(self._custom_raster_pixmap_bounds_3857)
            painter.drawPixmap(target_rect, self._custom_raster_pixmap, QRectF(self._custom_raster_pixmap.rect()))

        req_key = (
            self._custom_raster_path,
            self._zoom,
            round(vx0, 3),
            round(vy1, 3),
            w,
            h,
        )
        if req_key != self._custom_raster_cache_key and req_key != self._custom_raster_rendering_key:
            self._custom_raster_pending_req = (req_key, (vx0, vy0, vx1, vy1), w, h)
            if not self._custom_raster_timer.isActive():
                self._custom_raster_timer.start()

    def _dispatch_custom_raster_render(self) -> None:
        req = self._custom_raster_pending_req
        if req is None or not self._custom_raster_path:
            return
        req_key, b3857, w, h = req
        self._custom_raster_rendering_key = req_key
        path = self._custom_raster_path
        single = self._custom_raster_single_band
        stretch = self._custom_raster_stretch
        qml = self._custom_raster_qml

        def _worker() -> None:
            if self._cancelled.is_set():
                return
            try:
                img = self._render_custom_raster_qimage(path, b3857, w, h, single, stretch, qml)
            except Exception:
                img = None
            if not self._cancelled.is_set():
                self._custom_raster_ready.emit(req_key, img, b3857)

        self._pool.submit(_worker)

    @staticmethod
    def _render_custom_raster_qimage(
        path: str,
        b3857: tuple[float, float, float, float],
        w: int,
        h: int,
        single_band: bool,
        stretch: list[tuple[float, float]] | None,
        qml_stops: list[tuple[float, tuple[int, int, int]]] | None,
    ) -> QImage | None:
        import numpy as np
        import rasterio
        from affine import Affine
        from rasterio.enums import ColorInterp, Resampling
        from rasterio.vrt import WarpedVRT

        vx0, vy0, vx1, vy1 = b3857
        px_x = (vx1 - vx0) / max(1, w)
        px_y = (vy1 - vy0) / max(1, h)
        dst_tr = Affine(px_x, 0.0, vx0, 0.0, -px_y, vy1)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)

        with rasterio.open(path) as src:
            with WarpedVRT(
                src,
                crs="EPSG:3857",
                transform=dst_tr,
                width=w,
                height=h,
                resampling=Resampling.bilinear,
            ) as vrt:
                if single_band:
                    arr = vrt.read(1).astype(np.float32)
                    valid = np.isfinite(arr)
                    if vrt.nodata is not None and math.isfinite(float(vrt.nodata)):
                        valid &= arr != float(vrt.nodata)
                    if not valid.any():
                        return None
                    if qml_stops:
                        xs = np.array([s[0] for s in qml_stops], dtype=np.float32)
                        rs = np.array([s[1][0] for s in qml_stops], dtype=np.float32)
                        gs = np.array([s[1][1] for s in qml_stops], dtype=np.float32)
                        bs = np.array([s[1][2] for s in qml_stops], dtype=np.float32)
                        rgba[..., 0] = np.clip(np.interp(arr, xs, rs), 0, 255).astype(np.uint8)
                        rgba[..., 1] = np.clip(np.interp(arr, xs, gs), 0, 255).astype(np.uint8)
                        rgba[..., 2] = np.clip(np.interp(arr, xs, bs), 0, 255).astype(np.uint8)
                    else:
                        from lynceus.processing.qml_style import RAMPS

                        lo, hi = stretch[0] if stretch else (float(np.min(arr[valid])), float(np.max(arr[valid])))
                        span = max(1e-6, hi - lo)
                        norm = np.clip((arr - lo) / span, 0.0, 1.0)
                        dtm_stops = RAMPS["dtm"]["stops"]
                        xs = np.array([s[0] for s in dtm_stops], dtype=np.float32)
                        rs = np.array([int(s[1][1:3], 16) for s in dtm_stops], dtype=np.float32)
                        gs = np.array([int(s[1][3:5], 16) for s in dtm_stops], dtype=np.float32)
                        bs = np.array([int(s[1][5:7], 16) for s in dtm_stops], dtype=np.float32)
                        rgba[..., 0] = np.clip(np.interp(norm, xs, rs), 0, 255).astype(np.uint8)
                        rgba[..., 1] = np.clip(np.interp(norm, xs, gs), 0, 255).astype(np.uint8)
                        rgba[..., 2] = np.clip(np.interp(norm, xs, bs), 0, 255).astype(np.uint8)
                    rgba[..., 3] = np.where(valid, np.uint8(255), np.uint8(0))
                else:
                    has_alpha = (
                        vrt.count >= 4
                        and len(vrt.colorinterp) >= 4
                        and vrt.colorinterp[3] == ColorInterp.alpha
                    )
                    read_bands = [1, 2, 3, 4] if has_alpha else [1, 2, 3]
                    arr = vrt.read(read_bands)
                    alpha_band = arr[3] if has_alpha else None
                    rgb = arr[:3]
                    if str(vrt.dtypes[0]).lower() == "uint8":
                        rgba[..., 0] = rgb[0]
                        rgba[..., 1] = rgb[1]
                        rgba[..., 2] = rgb[2]
                        if alpha_band is not None:
                            rgba[..., 3] = alpha_band
                        else:
                            mask_arr = vrt.read_masks(1)
                            valid = mask_arr > 0
                            if vrt.nodata is not None and math.isfinite(float(vrt.nodata)):
                                nd = int(vrt.nodata)
                                valid &= ~((rgb[0] == nd) & (rgb[1] == nd) & (rgb[2] == nd))
                            rgba[..., 3] = np.where(valid, np.uint8(255), np.uint8(0))
                    else:
                        rgb_f = rgb.astype(np.float32)
                        mask_arr = vrt.read_masks(1)
                        valid = (mask_arr > 0) & np.all(np.isfinite(rgb_f), axis=0)
                        if vrt.nodata is not None and math.isfinite(float(vrt.nodata)):
                            nd = np.float32(vrt.nodata)
                            valid &= ~np.all(rgb_f == nd, axis=0)
                        for c in range(3):
                            lo, hi = stretch[c] if (stretch and len(stretch) >= 3) else (0.0, 1.0)
                            span = max(1e-6, hi - lo)
                            rgba[..., c] = np.clip((rgb_f[c] - lo) / span * 255.0, 0, 255).astype(np.uint8)
                        rgba[..., 3] = np.where(valid, np.uint8(255), np.uint8(0))

        img = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        return img.copy()

    @Slot(object, object, object)
    def _on_custom_raster_ready(self, req_key, img, b3857) -> None:
        if req_key[0] != self._custom_raster_path:
            return
        self._custom_raster_rendering_key = None
        if img is not None and not img.isNull():
            self._custom_raster_cache_key = req_key
            self._custom_raster_pixmap = QPixmap.fromImage(img)
            self._custom_raster_pixmap_bounds_3857 = b3857
            self.update()

    def _paint_tiles(self, painter: QPainter) -> None:
        if self._basemap_id == "none":
            return
        z = self._zoom
        n = 1 << z
        cx, cy = lonlat_to_world_px(self._center_lon, self._center_lat, z)
        half_w = self.width() / 2.0
        half_h = self.height() / 2.0
        left = cx - half_w
        top = cy - half_h
        right = cx + half_w
        bottom = cy + half_h

        tx0 = int(math.floor(left / _TILE_SIZE))
        tx1 = int(math.floor(right / _TILE_SIZE))
        ty0 = max(0, int(math.floor(top / _TILE_SIZE)))
        ty1 = min(n - 1, int(math.floor(bottom / _TILE_SIZE)))

        preset = get_basemap_preset(self._basemap_id)
        tile_z = min(z, preset.max_zoom)
        active_date = self._basemap_date if basemap_supports_date(self._basemap_id) else ""
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                wx = tx % n
                sx = tx * _TILE_SIZE - left
                sy = ty * _TILE_SIZE - top
                if tile_z == z:
                    key = (self._basemap_id, active_date, z, wx, ty)
                    pm = self._pixmaps.get(key)
                    if pm is not None:
                        painter.drawPixmap(int(round(sx)), int(round(sy)), pm)
                    else:
                        self._request_tile(self._basemap_id, active_date, z, wx, ty)
                        painter.setPen(QPen(QColor("#1e293b"), 1))
                        painter.drawRect(int(round(sx)), int(round(sy)), _TILE_SIZE, _TILE_SIZE)
                else:
                    scale_factor = 1 << (z - tile_z)
                    ptx = wx // scale_factor
                    pty = ty // scale_factor
                    key = (self._basemap_id, active_date, tile_z, ptx, pty)
                    pm = self._pixmaps.get(key)
                    if pm is not None:
                        sub_size = _TILE_SIZE / scale_factor
                        sub_x = (wx % scale_factor) * sub_size
                        sub_y = (ty % scale_factor) * sub_size
                        painter.drawPixmap(
                            QRectF(sx, sy, _TILE_SIZE, _TILE_SIZE),
                            pm,
                            QRectF(sub_x, sub_y, sub_size, sub_size),
                        )
                    else:
                        self._request_tile(self._basemap_id, active_date, tile_z, ptx, pty)
                        painter.setPen(QPen(QColor("#1e293b"), 1))
                        painter.drawRect(int(round(sx)), int(round(sy)), _TILE_SIZE, _TILE_SIZE)

    def _paint_features(self, painter: QPainter) -> None:
        cache = self._ensure_norm_cache()
        if not cache:
            return

        scale = _TILE_SIZE * (2.0 ** self._zoom)
        cx_w, cy_w = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
        left = cx_w - self.width() / 2.0
        top = cy_w - self.height() / 2.0
        right = left + self.width()
        bottom = top + self.height()

        pill_font = QFont()
        pill_font.setPointSize(9)
        pill_font.setBold(True)
        pill_fm = QFontMetrics(pill_font)
        pill_bg = QBrush(QColor(11, 15, 26, 185))
        pill_fg = QColor("#e6e9f0")

        for idx, (npts, (nx0, ny0, nx1, ny1), (ncx, ncy), label) in enumerate(cache):
            if len(npts) < 3:
                continue
            sx0 = nx0 * scale - left
            sx1 = nx1 * scale - left
            sy0 = ny0 * scale - top
            sy1 = ny1 * scale - top
            if sx1 < 0.0 or sx0 > self.width() or sy1 < 0.0 or sy0 > self.height():
                continue

            is_sel = idx in self._selected_indices
            is_primary = idx == self._selected_idx and len(self._selected_indices) == 1
            if is_sel or len(npts) <= 64:
                pts = [
                    QPointF(nx * scale - left, ny * scale - top)
                    for nx, ny in npts
                ]
            else:
                pts = []
                last_x = -1e9
                last_y = -1e9
                for nx, ny in npts:
                    px = nx * scale - left
                    py = ny * scale - top
                    if abs(px - last_x) + abs(py - last_y) >= 1.5:
                        pts.append(QPointF(px, py))
                        last_x, last_y = px, py
                if len(pts) < 3:
                    pts = [
                        QPointF(nx * scale - left, ny * scale - top)
                        for nx, ny in npts
                    ]

            poly = QPolygonF(pts)
            col = _color_for_index(idx)
            pen = QPen(QColor("#ffffff") if is_sel else col, 2.5 if is_sel else 2.0)
            painter.setPen(pen)
            if self._fill_enabled:
                fill = QColor(col)
                fill.setAlpha(72 if is_sel else 48)
                painter.setBrush(QBrush(fill))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(poly)

            # Label at centroid (skip tiny polygons on zoomed-out views for speed/clarity)
            if is_sel or max(sx1 - sx0, sy1 - sy0) >= 28.0:
                lcx = ncx * scale - left
                lcy = ncy * scale - top
                if -60.0 <= lcx <= right - left + 60.0 and -30.0 <= lcy <= bottom - top + 30.0:
                    painter.setFont(pill_font)
                    w = pill_fm.horizontalAdvance(label) + 12
                    h = pill_fm.height() + 4
                    rect = QRectF(lcx - w / 2.0, lcy - h / 2.0, w, h)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(pill_bg)
                    painter.drawRoundedRect(rect, 4, 4)
                    painter.setPen(pill_fg)
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

            # Vertex & edge-midpoint handles for the single selected polygon in Select mode
            if is_primary and self._tool == "select":
                if len(pts) <= 300:
                    mid_pen = QPen(QColor("#0b0f1a"), 1.2)
                    mid_brush = QBrush(QColor("#c9a86a"))
                    painter.setPen(mid_pen)
                    painter.setBrush(mid_brush)
                    for i in range(len(pts)):
                        p0 = pts[i]
                        p1 = pts[(i + 1) % len(pts)]
                        mid = QPointF((p0.x() + p1.x()) / 2.0, (p0.y() + p1.y()) / 2.0)
                        painter.drawRect(QRectF(mid.x() - 3.5, mid.y() - 3.5, 7, 7))

                if len(pts) <= 800:
                    v_pen = QPen(QColor("#0b0f1a"), 1.6)
                    v_brush = QBrush(QColor("#ffffff"))
                    painter.setPen(v_pen)
                    painter.setBrush(v_brush)
                    for p in pts:
                        painter.drawEllipse(p, 5.0, 5.0)

    def _paint_draft(self, painter: QPainter) -> None:
        if self._tool == "polygon" and self._draft_pts:
            pts = [self._lonlat_to_screen(lon, lat) for lon, lat in self._draft_pts]
            if self._cursor_lonlat is not None:
                pts.append(self._lonlat_to_screen(*self._cursor_lonlat))
            path = QPainterPath()
            path.moveTo(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            painter.setPen(QPen(QColor("#f5d061"), 2.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            painter.setPen(QPen(QColor("#0b0f1a"), 1.4))
            painter.setBrush(QBrush(QColor("#f5d061")))
            for i, p in enumerate(pts[:-1] if self._cursor_lonlat else pts):
                r = 6.0 if i == 0 and len(self._draft_pts) >= 3 else 4.0
                painter.drawEllipse(p, r, r)

        elif self._tool == "freehand" and len(self._draft_pts) >= 2:
            pts = [self._lonlat_to_screen(lon, lat) for lon, lat in self._draft_pts]
            poly = QPolygonF(pts)
            painter.setPen(QPen(QColor("#7fc97f"), 2.0))
            if self._fill_enabled:
                painter.setBrush(QBrush(QColor(127, 201, 127, 55)))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(poly)

        elif (
            self._tool in ("rect", "circle")
            and self._drag_lonlat_start is not None
            and self._drag_lonlat_now is not None
        ):
            lon0, lat0 = self._drag_lonlat_start
            lon1, lat1 = self._drag_lonlat_now
            if self._tool == "rect":
                ring = rectangle_ring_lonlat(lon0, lat0, lon1, lat1)
            else:
                radius_m = _haversine_m(lon0, lat0, lon1, lat1)
                ring = circle_ring_lonlat(lon0, lat0, max(5.0, radius_m))
            pts = [self._lonlat_to_screen(x, y) for x, y in ring[:-1]]
            painter.setPen(QPen(QColor("#5aa9e6"), 2.0, Qt.PenStyle.DashLine))
            if self._fill_enabled:
                painter.setBrush(QBrush(QColor(90, 169, 230, 55)))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF(pts))
            if self._tool == "circle":
                r_m = _haversine_m(lon0, lat0, lon1, lat1)
                lbl = f"r = {r_m:,.0f} m" if r_m < 1000 else f"r = {r_m / 1000.0:,.2f} km"
                self._paint_pill_label(
                    painter, self._lonlat_to_screen(lon0, lat0), lbl
                )

        elif self._tool == "cut" and self._draft_pts:
            pts = [self._lonlat_to_screen(lon, lat) for lon, lat in self._draft_pts]
            if self._cursor_lonlat is not None:
                pts.append(self._lonlat_to_screen(*self._cursor_lonlat))
            path = QPainterPath()
            path.moveTo(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            painter.setPen(QPen(QColor("#e07a7a"), 2.2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        elif (
            self._tool == "select"
            and self._box_select_start is not None
            and self._box_select_now is not None
        ):
            box = QRectF(self._box_select_start, self._box_select_now).normalized()
            painter.setPen(QPen(QColor("#5aa9e6"), 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(QColor(90, 169, 230, 45)))
            painter.drawRect(box)

    @staticmethod
    def _paint_pill_label(painter: QPainter, pos: QPointF, text: str) -> None:
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(text) + 12
        h = fm.height() + 4
        rect = QRectF(pos.x() - w / 2.0, pos.y() - h / 2.0, w, h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(11, 15, 26, 185)))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor("#e6e9f0"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_attribution(self, painter: QPainter) -> None:
        preset = get_basemap_preset(self._basemap_id)
        active_date = self._basemap_date if basemap_supports_date(self._basemap_id) else ""
        with self._tpl_lock:
            tpl_entry = self._resolved_template_cache.get((self._basemap_id, active_date))
        attr_text = (tpl_entry[1] if tpl_entry else "") or preset.attribution
        if not attr_text:
            return
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(attr_text) + 14
        h = fm.height() + 4
        rect = QRectF(self.width() - w - 8, self.height() - h - 6, w, h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(11, 15, 26, 175)))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor("#aeb7c6"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, attr_text)

    # -- mouse & keyboard interaction ---------------------------------------

    def _hit_selected_vertex(self, pos: QPointF) -> int | None:
        if not (0 <= self._selected_idx < len(self._features)):
            return None
        ring = _feature_outer_ring(self._features[self._selected_idx])
        for i, (lon, lat) in enumerate(ring):
            sp = self._lonlat_to_screen(lon, lat)
            if math.hypot(sp.x() - pos.x(), sp.y() - pos.y()) <= 9.0:
                return i
        return None

    def _hit_selected_midpoint(self, pos: QPointF) -> int | None:
        if not (0 <= self._selected_idx < len(self._features)):
            return None
        ring = _feature_outer_ring(self._features[self._selected_idx])
        n = len(ring)
        if n < 3:
            return None
        for i in range(n):
            p0 = self._lonlat_to_screen(*ring[i])
            p1 = self._lonlat_to_screen(*ring[(i + 1) % n])
            mx, my = (p0.x() + p1.x()) / 2.0, (p0.y() + p1.y()) / 2.0
            if math.hypot(mx - pos.x(), my - pos.y()) <= 8.0:
                return i
        return None

    def _polygons_in_screen_rect(self, rect: QRectF) -> set[int]:
        """Return indices of polygons intersecting the screen-space selection box."""
        cache = self._ensure_norm_cache()
        if not cache:
            return set()
        scale = _TILE_SIZE * (2.0 ** self._zoom)
        cx_w, cy_w = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
        left = cx_w - self.width() / 2.0
        top = cy_w - self.height() / 2.0
        rx0, ry0, rx1, ry1 = rect.left(), rect.top(), rect.right(), rect.bottom()
        hits: set[int] = set()
        for idx, (npts, (nx0, ny0, nx1, ny1), (ncx, ncy), _lbl) in enumerate(cache):
            if len(npts) < 3:
                continue
            sx0 = nx0 * scale - left
            sx1 = nx1 * scale - left
            sy0 = ny0 * scale - top
            sy1 = ny1 * scale - top
            if sx1 < rx0 or sx0 > rx1 or sy1 < ry0 or sy0 > ry1:
                continue
            # Enclosed entirely or centroid inside
            if (sx0 >= rx0 and sx1 <= rx1 and sy0 >= ry0 and sy1 <= ry1) or (
                rx0 <= (ncx * scale - left) <= rx1 and ry0 <= (ncy * scale - top) <= ry1
            ):
                hits.add(idx)
                continue
            # Any vertex inside the box
            for nx, ny in npts:
                px = nx * scale - left
                py = ny * scale - top
                if rx0 <= px <= rx1 and ry0 <= py <= ry1:
                    hits.add(idx)
                    break
            else:
                # Or any box corner inside the polygon (e.g. box inside a huge polygon)
                pts = [QPointF(nx * scale - left, ny * scale - top) for nx, ny in npts]
                for cx_b, cy_b in ((rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)):
                    if _point_in_poly_px(QPointF(cx_b, cy_b), pts):
                        hits.add(idx)
                        break
        return hits

    def _hit_polygon(self, pos: QPointF) -> int:
        cache = self._ensure_norm_cache()
        scale = _TILE_SIZE * (2.0 ** self._zoom)
        cx_w, cy_w = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
        left = cx_w - self.width() / 2.0
        top = cy_w - self.height() / 2.0
        px, py = pos.x(), pos.y()
        for idx in range(len(cache) - 1, -1, -1):
            npts, (nx0, ny0, nx1, ny1), _center, _lbl = cache[idx]
            if len(npts) < 3:
                continue
            if not (nx0 * scale - left <= px <= nx1 * scale - left and ny0 * scale - top <= py <= ny1 * scale - top):
                continue
            pts = [QPointF(nx * scale - left, ny * scale - top) for nx, ny in npts]
            if _point_in_poly_px(pos, pts):
                return idx
        return -1

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        step = 1 if delta > 0 else -1
        new_zoom = max(_MIN_ZOOM, min(_MAX_ZOOM, self._zoom + step))
        if new_zoom == self._zoom:
            return
        pos = event.position()
        lon_before, lat_before = self._screen_to_lonlat(pos)
        self._zoom = new_zoom
        # Keep the point under the cursor anchored while zooming.
        wx_after, wy_after = lonlat_to_world_px(lon_before, lat_before, self._zoom)
        new_cx = wx_after - (pos.x() - self.width() / 2.0)
        new_cy = wy_after - (pos.y() - self.height() / 2.0)
        self._center_lon, self._center_lat = world_px_to_lonlat(
            new_cx, new_cy, self._zoom
        )
        self.cursor_moved.emit(lon_before, lat_before, self._zoom)
        self.update()

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        lon, lat = self._screen_to_lonlat(pos)

        # Middle or right-button drag pans in any tool (except right-click delete vertex in select)
        if event.button() == Qt.MouseButton.RightButton:
            if self._tool == "select":
                v_idx = self._hit_selected_vertex(pos)
                if v_idx is not None:
                    self._delete_vertex(v_idx)
                    return
            if self._tool in ("polygon", "cut") and self._draft_pts:
                self._draft_pts.pop()
                self.update()
                return
            self._panning = True
            self._pan_last_pos = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last_pos = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self._tool == "select":
            mods = event.modifiers()
            additive = bool(
                mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
            )
            if len(self._selected_indices) <= 1:
                v_idx = self._hit_selected_vertex(pos)
                if v_idx is not None:
                    self._dragging_vertex = v_idx
                    self._vertex_undo_pushed = False
                    return
                mid_idx = self._hit_selected_midpoint(pos)
                if mid_idx is not None:
                    self._insert_vertex_after(mid_idx, (lon, lat))
                    self._dragging_vertex = mid_idx + 1
                    self._vertex_undo_pushed = True
                    return
            hit = self._hit_polygon(pos)
            if hit != -1:
                if additive:
                    next_sel = set(self._selected_indices)
                    if hit in next_sel:
                        next_sel.remove(hit)
                        self.select_features(next_sel)
                    else:
                        next_sel.add(hit)
                        self.select_features(next_sel, primary=hit)
                else:
                    self.select_feature(hit)
                return
            # Left-drag on empty map in Select mode performs marquee box selection
            self._box_select_start = pos
            self._box_select_now = pos
            self._box_select_additive = additive
            self.update()

        elif self._tool == "polygon":
            if len(self._draft_pts) >= 3:
                first_px = self._lonlat_to_screen(*self._draft_pts[0])
                if math.hypot(first_px.x() - pos.x(), first_px.y() - pos.y()) <= 11.0:
                    self._commit_polygon(self._draft_pts)
                    return
            self._draft_pts.append((lon, lat))
            self.update()

        elif self._tool == "freehand":
            self._draft_pts = [(lon, lat)]
            self.update()

        elif self._tool in ("rect", "circle"):
            self._drag_lonlat_start = (lon, lat)
            self._drag_lonlat_now = (lon, lat)
            self.update()

        elif self._tool == "cut":
            self._draft_pts.append((lon, lat))
            self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        lon, lat = self._screen_to_lonlat(pos)
        self._cursor_lonlat = (lon, lat)
        self.cursor_moved.emit(lon, lat, self._zoom)

        if self._panning and self._pan_last_pos is not None:
            dx = pos.x() - self._pan_last_pos.x()
            dy = pos.y() - self._pan_last_pos.y()
            self._pan_last_pos = pos
            cx, cy = lonlat_to_world_px(self._center_lon, self._center_lat, self._zoom)
            self._center_lon, self._center_lat = world_px_to_lonlat(
                cx - dx, cy - dy, self._zoom
            )
            self.update()
            return

        if self._tool == "select" and self._dragging_vertex is not None:
            self._move_vertex(self._dragging_vertex, (lon, lat))
            return

        if self._tool == "select" and self._box_select_start is not None:
            self._box_select_now = pos
            self.update()
            return

        if self._tool == "freehand" and self._draft_pts and (
            event.buttons() & Qt.MouseButton.LeftButton
        ):
            last_px = self._lonlat_to_screen(*self._draft_pts[-1])
            if math.hypot(last_px.x() - pos.x(), last_px.y() - pos.y()) >= 8.0:
                self._draft_pts.append((lon, lat))
                self.update()
            return

        if self._tool in ("rect", "circle") and self._drag_lonlat_start is not None:
            self._drag_lonlat_now = (lon, lat)
            self.update()
            return

        if self._tool in ("polygon", "cut") and self._draft_pts:
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self._pan_last_pos = None
            self.setCursor(
                Qt.CursorShape.ArrowCursor
                if self._tool == "select"
                else Qt.CursorShape.CrossCursor
            )
            return

        if self._dragging_vertex is not None:
            self._dragging_vertex = None
            self._vertex_undo_pushed = False
            self.features_changed.emit()
            return

        if self._tool == "select" and self._box_select_start is not None:
            p0 = self._box_select_start
            p1 = self._box_select_now or event.position()
            additive = self._box_select_additive
            self._box_select_start = None
            self._box_select_now = None
            self._box_select_additive = False
            box = QRectF(p0, p1).normalized()
            if box.width() < 4.0 and box.height() < 4.0:
                if not additive:
                    self.select_features(set())
                else:
                    self.update()
                return
            hits = self._polygons_in_screen_rect(box)
            if additive:
                hits = set(self._selected_indices) | hits
            self.select_features(hits)
            return

        if self._tool == "freehand" and self._draft_pts:
            pts = list(self._draft_pts)
            self._draft_pts.clear()
            if len(pts) >= 3:
                smoothed = smooth_ring_chaikin(pts, iterations=1)
                self._commit_polygon(smoothed)
            self.update()
            return

        if (
            self._tool in ("rect", "circle")
            and self._drag_lonlat_start is not None
            and self._drag_lonlat_now is not None
        ):
            lon0, lat0 = self._drag_lonlat_start
            lon1, lat1 = self._drag_lonlat_now
            self._drag_lonlat_start = None
            self._drag_lonlat_now = None
            if _haversine_m(lon0, lat0, lon1, lat1) >= 2.0:
                if self._tool == "rect":
                    ring = rectangle_ring_lonlat(lon0, lat0, lon1, lat1)
                else:
                    ring = circle_ring_lonlat(
                        lon0, lat0, _haversine_m(lon0, lat0, lon1, lat1)
                    )
                self._commit_polygon(ring)
            self.update()

    def mouseDoubleClickEvent(self, _event) -> None:
        if self._tool == "polygon" and len(self._draft_pts) >= 3:
            self._commit_polygon(self._draft_pts)
        elif self._tool == "cut" and len(self._draft_pts) >= 2:
            self._apply_cut(self._draft_pts)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._tool == "polygon" and len(self._draft_pts) >= 3:
                self._commit_polygon(self._draft_pts)
                return
            if self._tool == "cut" and len(self._draft_pts) >= 2:
                self._apply_cut(self._draft_pts)
                return
        elif key == Qt.Key.Key_Escape:
            self._draft_pts.clear()
            self._drag_lonlat_start = None
            self._drag_lonlat_now = None
            self.update()
            return
        elif key == Qt.Key.Key_Backspace and self._draft_pts:
            self._draft_pts.pop()
            self.update()
            return
        elif key == Qt.Key.Key_Delete and self._tool == "select":
            self.delete_selected()
            return
        super().keyPressEvent(event)

    # -- geometry mutations -------------------------------------------------

    def _commit_polygon(self, ring: list[tuple[float, float]]) -> None:
        pts = list(ring)
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]
        self._draft_pts.clear()
        if len(pts) < 3:
            return
        self._push_undo()
        feat = _make_polygon_feature(pts, self._next_label())
        self._features.append(feat)
        self._norm_cache = None
        self._selected_idx = len(self._features) - 1
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def _move_vertex(self, v_idx: int, lonlat: tuple[float, float]) -> None:
        if not (0 <= self._selected_idx < len(self._features)):
            return
        ring = _feature_outer_ring(self._features[self._selected_idx])
        if not (0 <= v_idx < len(ring)):
            return
        if not self._vertex_undo_pushed:
            self._push_undo()
            self._vertex_undo_pushed = True
        ring[v_idx] = lonlat
        feat = self._features[self._selected_idx]
        props = feat.get("properties") or {}
        label = props.get("label", f"Polygon {self._selected_idx + 1}")
        holes = (feat.get("geometry") or {}).get("coordinates", [])[1:]
        self._features[self._selected_idx] = _make_polygon_feature(
            ring, label, properties=props, holes=holes
        )
        if self._norm_cache is not None and 0 <= self._selected_idx < len(self._norm_cache):
            self._norm_cache[self._selected_idx] = self._build_norm_entry(
                self._features[self._selected_idx], self._selected_idx
            )
        self.update()

    def _insert_vertex_after(self, edge_idx: int, lonlat: tuple[float, float]) -> None:
        if not (0 <= self._selected_idx < len(self._features)):
            return
        ring = _feature_outer_ring(self._features[self._selected_idx])
        if not (0 <= edge_idx < len(ring)):
            return
        self._push_undo()
        ring.insert(edge_idx + 1, lonlat)
        feat = self._features[self._selected_idx]
        props = feat.get("properties") or {}
        label = props.get("label", f"Polygon {self._selected_idx + 1}")
        holes = (feat.get("geometry") or {}).get("coordinates", [])[1:]
        self._features[self._selected_idx] = _make_polygon_feature(
            ring, label, properties=props, holes=holes
        )
        self.features_changed.emit()
        self.update()

    def _delete_vertex(self, v_idx: int) -> None:
        if not (0 <= self._selected_idx < len(self._features)):
            return
        ring = _feature_outer_ring(self._features[self._selected_idx])
        if len(ring) <= 3 or not (0 <= v_idx < len(ring)):
            return
        self._push_undo()
        ring.pop(v_idx)
        feat = self._features[self._selected_idx]
        props = feat.get("properties") or {}
        label = props.get("label", f"Polygon {self._selected_idx + 1}")
        holes = (feat.get("geometry") or {}).get("coordinates", [])[1:]
        self._features[self._selected_idx] = _make_polygon_feature(
            ring, label, properties=props, holes=holes
        )
        self.features_changed.emit()
        self.update()

    def _apply_cut(self, line_pts: list[tuple[float, float]]) -> None:
        pts = list(line_pts)
        self._draft_pts.clear()
        if not (0 <= self._selected_idx < len(self._features)) or len(pts) < 2:
            self.update()
            return
        ring = _feature_outer_ring(self._features[self._selected_idx])
        parts = split_polygon_ring_by_line(ring, pts)
        if len(parts) < 2:
            self.update()
            return
        self._push_undo()
        props = self._features[self._selected_idx].get("properties") or {}
        base_label = props.get("label", f"Polygon {self._selected_idx + 1}")
        new_feats = [
            _make_polygon_feature(p, f"{base_label} ({i + 1})", properties=props)
            for i, p in enumerate(parts)
        ]
        self._features[self._selected_idx : self._selected_idx + 1] = new_feats
        self.features_changed.emit()
        self.selection_changed.emit(self._selected_idx)
        self.update()


class PolygonMapDialog(QDialog):
    """Modal interactive satellite-map dialog for creating & editing polygons."""

    _geocode_ready = Signal(float, float, str)

    def __init__(
        self,
        features_geojson: dict | None = None,
        basemap: str = "satellite",
        basemap_date: str = "",
        target_crs: str = "auto",
        title: str | None = None,
        tile_fetcher=None,
        reload_fn=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title or t("Draw Polygons on Satellite Map"))
        self.resize(1120, 720)
        self._reload_fn = reload_fn

        fc = normalize_feature_collection(features_geojson)
        self._target_crs_setting = str(target_crs or "auto").strip() or "auto"
        self._cached_summary_count = 0
        self._cached_summary_area_m2 = 0.0
        self._cached_active_crs = "auto"
        self._canvas = _InteractiveMapCanvas(
            basemap_id=basemap or "satellite",
            basemap_date=basemap_date,
            tile_fetcher=tile_fetcher,
            parent=self,
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- Top toolbar: tools, style, basemap, go-to location ---
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_buttons: dict[str, QToolButton] = {}
        tools = (
            ("select", t("Select / Edit"), t("Select polygons, drag vertices, click midpoints to add, right-click vertex to delete")),
            ("polygon", t("Polygon"), t("Click to place vertices, double-click or Enter to close")),
            ("freehand", t("Freehand"), t("Click and drag to draw a smooth freehand polygon")),
            ("rect", t("Rectangle"), t("Click and drag to draw a rectangle")),
            ("circle", t("Circle"), t("Click center and drag radius to draw a circle")),
            ("cut", t("Split / Cut"), t("Draw a cut line across the selected polygon (double-click to split)")),
        )
        for key, label, tip in tools:
            btn = QToolButton(self)
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, k=key: self._canvas.set_tool(k))
            self._tool_group.addButton(btn)
            self._tool_buttons[key] = btn
            bar.addWidget(btn)
        self._tool_buttons["polygon"].setChecked(True)

        smooth_btn = QToolButton(self)
        smooth_btn.setText(t("Smooth"))
        smooth_btn.setToolTip(t("Smooth corners of the selected polygon into curves"))
        smooth_btn.clicked.connect(self._canvas.smooth_selected)
        bar.addWidget(smooth_btn)

        self._fill_check = QCheckBox(t("Fill"), self)
        self._fill_check.setChecked(True)
        self._fill_check.setToolTip(t("Toggle filled polygons vs. transparent outlines"))
        self._fill_check.toggled.connect(self._canvas.set_fill_enabled)
        bar.addWidget(self._fill_check)

        bar.addStretch(1)

        self._basemap_combo = QComboBox(self)
        for preset in BASEMAP_PRESETS:
            self._basemap_combo.addItem(t(preset.label), preset.id)
        idx = self._basemap_combo.findData(basemap or "satellite")
        if idx >= 0:
            self._basemap_combo.setCurrentIndex(idx)
        self._basemap_combo.currentIndexChanged.connect(self._on_basemap_changed)
        bar.addWidget(self._basemap_combo)

        self._basemap_date_edit = QLineEdit(self)
        self._basemap_date_edit.setPlaceholderText(t("YYYY-MM-DD (Latest)"))
        self._basemap_date_edit.setFixedWidth(140)
        self._basemap_date_edit.setClearButtonEnabled(True)
        self._basemap_date_edit.setText(str(basemap_date or "").strip())
        self._basemap_date_edit.setToolTip(
            t("Historical satellite date (YYYY-MM-DD or YYYY). Blank = latest.")
        )
        self._basemap_date_edit.setVisible(basemap_supports_date(basemap or "satellite"))
        self._basemap_date_edit.editingFinished.connect(self._on_basemap_date_changed)
        self._basemap_date_edit.returnPressed.connect(self._on_basemap_date_changed)
        self._basemap_date_edit.textChanged.connect(
            lambda txt: self._on_basemap_date_changed()
            if not txt.strip() and self._canvas.basemap_date()
            else None
        )
        bar.addWidget(self._basemap_date_edit)

        self._custom_raster_btn = QPushButton(t("Load GeoTIFF..."), self)
        self._custom_raster_btn.setAutoDefault(False)
        self._custom_raster_btn.setDefault(False)
        self._custom_raster_btn.setToolTip(
            t("Load a local georeferenced orthomosaic or raster (.tif, .vrt, .jp2) as high-resolution background")
        )
        self._custom_raster_btn.clicked.connect(self._on_load_custom_raster)
        bar.addWidget(self._custom_raster_btn)

        self._clear_raster_btn = QPushButton("✕", self)
        self._clear_raster_btn.setAutoDefault(False)
        self._clear_raster_btn.setDefault(False)
        self._clear_raster_btn.setFixedWidth(28)
        self._clear_raster_btn.setToolTip(t("Clear custom GeoTIFF background"))
        self._clear_raster_btn.setVisible(False)
        self._clear_raster_btn.clicked.connect(self._on_clear_custom_raster)
        bar.addWidget(self._clear_raster_btn)

        self._goto_edit = QLineEdit(self)
        self._goto_edit.setPlaceholderText(t("Place or lat, lon..."))
        self._goto_edit.setFixedWidth(185)
        self._goto_edit.returnPressed.connect(self._on_goto)
        bar.addWidget(self._goto_edit)

        goto_btn = QPushButton(t("Go"), self)
        goto_btn.setAutoDefault(False)
        goto_btn.setDefault(False)
        goto_btn.clicked.connect(self._on_goto)
        bar.addWidget(goto_btn)

        root.addLayout(bar)

        # --- Center: map canvas + right sidebar ---
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._canvas, 1)

        side = QVBoxLayout()
        side.setSpacing(6)
        side_title = QLabel(t("Polygons"), self)
        side_title.setObjectName("inspectorTitle")
        side.addWidget(side_title)

        self._feature_list = QListWidget(self)
        self._feature_list.setFixedWidth(250)
        self._feature_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._feature_list.itemSelectionChanged.connect(self._on_list_selection_changed)
        self._feature_list.itemDoubleClicked.connect(
            lambda _it: self._canvas.fit_feature(self._feature_list.currentRow())
        )
        side.addWidget(self._feature_list, 1)

        lbl_row = QHBoxLayout()
        lbl_row.addWidget(QLabel(t("Label:"), self))
        self._label_edit = QLineEdit(self)
        self._label_edit.setPlaceholderText(t("e.g. Trees, AOI..."))
        self._label_edit.editingFinished.connect(self._on_label_edited)
        self._label_edit.returnPressed.connect(self._on_label_edited)
        lbl_row.addWidget(self._label_edit, 1)
        side.addLayout(lbl_row)

        side_btns = QHBoxLayout()
        zoom_btn = QPushButton(t("Zoom to all"), self)
        zoom_btn.setAutoDefault(False)
        zoom_btn.setDefault(False)
        zoom_btn.clicked.connect(self._canvas.fit_all_features)
        side_btns.addWidget(zoom_btn)

        del_btn = QPushButton(t("Delete"), self)
        del_btn.setAutoDefault(False)
        del_btn.setDefault(False)
        del_btn.clicked.connect(self._canvas.delete_selected)
        side_btns.addWidget(del_btn)
        side.addLayout(side_btns)

        undo_row = QHBoxLayout()
        undo_btn = QPushButton(t("Undo"), self)
        undo_btn.setAutoDefault(False)
        undo_btn.setDefault(False)
        undo_btn.clicked.connect(self._canvas.undo)
        redo_btn = QPushButton(t("Redo"), self)
        redo_btn.setAutoDefault(False)
        redo_btn.setDefault(False)
        redo_btn.clicked.connect(self._canvas.redo)
        undo_row.addWidget(undo_btn)
        undo_row.addWidget(redo_btn)
        side.addLayout(undo_row)

        io_row = QHBoxLayout()
        self._import_btn = QPushButton(t("Import Vector..."), self)
        self._import_btn.setAutoDefault(False)
        self._import_btn.setDefault(False)
        self._import_btn.setToolTip(
            t("Load polygons or closed boundaries from GeoPackage, Shapefile, GeoJSON, or KML")
        )
        self._import_btn.clicked.connect(self._on_import_vector)
        io_row.addWidget(self._import_btn)
        if callable(self._reload_fn):
            reload_btn = QPushButton(t("Reload Input"), self)
            reload_btn.setAutoDefault(False)
            reload_btn.setDefault(False)
            reload_btn.setToolTip(t("Discard edits and reload polygons from the connected upstream vector"))
            reload_btn.clicked.connect(self._on_reload_input)
            io_row.addWidget(reload_btn)
        side.addLayout(io_row)

        crs_row = QHBoxLayout()
        crs_row.addWidget(QLabel(t("CRS:"), self))
        self._crs_combo = QComboBox(self)
        self._crs_combo.setEditable(True)
        self._crs_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._crs_combo.setToolTip(
            t(
                "Auto assigns the standard WGS 84 / UTM zone for your polygons, "
                "or type any EPSG code (e.g. EPSG:4326, EPSG:5345)."
            )
        )
        self._crs_combo.addItem(t("Auto (UTM)"), "auto")
        self._crs_combo.addItem("EPSG:4326 (WGS 84)", "EPSG:4326")
        self._crs_combo.addItem("EPSG:3857 (Web Mercator)", "EPSG:3857")
        if callable(self._reload_fn) or self._target_crs_setting.lower() == "match":
            self._crs_combo.addItem(t("Match input CRS"), "match")
        self._init_crs_selection(self._target_crs_setting)
        self._crs_combo.currentTextChanged.connect(self._on_crs_changed)
        crs_row.addWidget(self._crs_combo, 1)
        side.addLayout(crs_row)

        body.addLayout(side)
        root.addLayout(body, 1)

        # --- Bottom bar: coordinates + summary + OK/Cancel ---
        footer = QHBoxLayout()
        self._status_lbl = QLabel(t("EPSG:4326 · Ready"), self)
        self._status_lbl.setObjectName("hintLabel")
        footer.addWidget(self._status_lbl, 1)

        cancel_btn = QPushButton(t("Cancel"), self)
        cancel_btn.setAutoDefault(False)
        cancel_btn.setDefault(False)
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton(t("Apply Polygons"), self)
        ok_btn.setAutoDefault(False)
        ok_btn.setDefault(False)
        ok_btn.clicked.connect(self.accept)
        self._ok_btn = ok_btn
        footer.addWidget(cancel_btn)
        footer.addWidget(ok_btn)
        root.addLayout(footer)

        self._canvas.features_changed.connect(self._sync_list)
        self._canvas.selection_changed.connect(self._sync_selection)
        self._canvas.cursor_moved.connect(self._on_cursor_moved)
        self._geocode_ready.connect(
            self._on_geocode_ready, Qt.ConnectionType.QueuedConnection
        )

        QShortcut(QKeySequence.StandardKey.Undo, self, self._canvas.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self._canvas.redo)

        self._canvas.set_features(fc["features"], fit=bool(fc["features"]))
        if fc["features"]:
            self._tool_buttons["select"].setChecked(True)
            self._canvas.set_tool("select")

    def closeEvent(self, event) -> None:
        self._canvas.shutdown()
        super().closeEvent(event)

    def accept(self) -> None:
        self._canvas.shutdown()
        super().accept()

    def reject(self) -> None:
        self._canvas.shutdown()
        super().reject()

    def keyPressEvent(self, event) -> None:
        # Enter applies the active control's setting and never accepts/closes the dialog.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            crs_edit = self._crs_combo.lineEdit()
            if self._basemap_date_edit.hasFocus():
                self._on_basemap_date_changed()
            elif self._goto_edit.hasFocus():
                self._on_goto()
            elif self._label_edit.hasFocus():
                self._on_label_edited()
            elif self._crs_combo.hasFocus() or (crs_edit is not None and crs_edit.hasFocus()):
                self._on_crs_changed(self._crs_combo.currentText())
            event.accept()
            return
        super().keyPressEvent(event)

    def result_geojson(self) -> dict:
        feats = self._canvas.features()
        if not feats:
            return empty_feature_collection()
        return {"type": "FeatureCollection", "features": feats}

    def selected_basemap(self) -> str:
        return self._canvas.basemap()

    def selected_basemap_date(self) -> str:
        return self._canvas.basemap_date()

    def selected_crs(self) -> str:
        return self._target_crs_setting

    def _init_crs_selection(self, raw_crs: str) -> None:
        cleaned = str(raw_crs or "auto").strip() or "auto"
        if cleaned.lower() == "auto":
            self._crs_combo.setCurrentIndex(0)
            return
        idx = self._crs_combo.findData(cleaned.lower() if cleaned.lower() == "match" else cleaned)
        if idx >= 0:
            self._crs_combo.setCurrentIndex(idx)
        else:
            self._crs_combo.setEditText(cleaned)

    def _on_crs_changed(self, text: str) -> None:
        idx = self._crs_combo.currentIndex()
        if idx >= 0 and self._crs_combo.itemText(idx) == text:
            data = self._crs_combo.itemData(idx)
            if data:
                self._target_crs_setting = str(data)
                return
        cleaned = text.strip()
        if not cleaned or cleaned.lower().startswith("auto"):
            self._target_crs_setting = "auto"
        elif cleaned.lower().startswith("match"):
            self._target_crs_setting = "match"
        else:
            self._target_crs_setting = cleaned.split()[0]

    def _refresh_auto_crs_label(self) -> str:
        feats = self._canvas.raw_features()
        if feats:
            auto_code = resolve_target_crs({"type": "FeatureCollection", "features": feats}, "auto")
        else:
            auto_code = auto_utm_epsg(
                self._canvas._center_lon, self._canvas._center_lat
            )
        was_auto = self._target_crs_setting.lower() == "auto"
        self._crs_combo.blockSignals(True)
        self._crs_combo.setItemText(0, f"{t('Auto')} ({auto_code})")
        if was_auto:
            self._crs_combo.setCurrentIndex(0)
        self._crs_combo.blockSignals(False)
        return auto_code if was_auto else self._target_crs_setting

    # -- slots --------------------------------------------------------------

    def import_vector_file(self, path: str, *, replace: bool | None = None) -> int:
        """Load polygons from an external vector file into the map editor."""
        from lynceus.processing.vector_import import load_vector_as_wgs84_geojson

        fc_in, _src_crs = load_vector_as_wgs84_geojson(path)
        feats = fc_in.get("features") or []
        if not feats:
            raise ValueError(t("No polygons or closed contours found in the selected vector file."))
        do_replace = True
        if replace is not None:
            do_replace = bool(replace)
        elif self._canvas.features():
            msg = QMessageBox(self)
            msg.setWindowTitle(t("Import Vector"))
            msg.setText(
                t("Found {n} polygon(s). Replace existing polygons or append?").format(
                    n=len(feats)
                )
            )
            rep_btn = msg.addButton(t("Replace"), QMessageBox.ButtonRole.AcceptRole)
            app_btn = msg.addButton(t("Append"), QMessageBox.ButtonRole.ActionRole)
            can_btn = msg.addButton(t("Cancel"), QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked is can_btn:
                return 0
            do_replace = clicked is rep_btn
            _ = app_btn
        self._canvas.import_features(feats, replace=do_replace)
        return len(feats)

    def _on_import_vector(self) -> None:
        filters = (
            "Vector files (*.gpkg *.geojson *.json *.shp *.fgb *.kml *.kmz *.parquet *.geoparquet)"
            ";;All files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(self, t("Import Vector"), "", filters)
        if not path:
            return
        try:
            count = self.import_vector_file(path)
            if count > 0:
                self._status_lbl.setText(
                    t("Imported {n} polygon(s) from {name}").format(
                        n=count, name=Path(path).name
                    )
                )
        except Exception as exc:
            QMessageBox.warning(self, t("Import Vector"), str(exc))

    def _on_reload_input(self) -> None:
        if not callable(self._reload_fn):
            return
        try:
            fc = normalize_feature_collection(self._reload_fn())
            feats = fc.get("features") or []
            if not feats:
                QMessageBox.information(
                    self,
                    t("Reload Input"),
                    t("Upstream vector returned 0 polygons."),
                )
                return
            self._canvas.import_features(feats, replace=True)
            self._status_lbl.setText(
                t("Loaded {n} polygon(s) from connected input").format(n=len(feats))
            )
        except Exception as exc:
            QMessageBox.warning(self, t("Reload Input"), str(exc))

    def _on_basemap_changed(self, _index: int) -> None:
        preset_id = self._basemap_combo.currentData()
        if preset_id:
            pid = str(preset_id)
            self._basemap_date_edit.setVisible(basemap_supports_date(pid))
            self._canvas.set_basemap(pid)

    def _on_basemap_date_changed(self) -> None:
        cleaned = self._basemap_date_edit.text().strip()
        if cleaned != self._canvas.basemap_date():
            self._canvas.set_basemap_date(cleaned)

    def _on_load_custom_raster(self) -> None:
        filters = (
            "Georeferenced Raster (*.tif *.tiff *.vrt *.jp2 *.img)"
            ";;All files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(
            self, t("Load Georeferenced Background"), "", filters
        )
        if not path:
            return
        self.load_custom_raster(path)

    def load_custom_raster(self, path: str) -> None:
        try:
            self._canvas.set_custom_raster(path, fit=True)
            name = Path(path).name
            self._custom_raster_btn.setText(name if len(name) <= 22 else name[:19] + "...")
            self._custom_raster_btn.setToolTip(str(path))
            self._clear_raster_btn.setVisible(True)
            # Switch basemap to "none" so high-res raster is the clean sole background
            # (user can still pick Satellite/OSM from the combo for surrounding context).
            none_idx = self._basemap_combo.findData("none")
            if none_idx >= 0:
                self._basemap_combo.setCurrentIndex(none_idx)
            self._status_lbl.setText(
                t("Loaded georeferenced background: {name}").format(name=name)
            )
        except Exception as exc:
            QMessageBox.warning(self, t("Load Georeferenced Background"), str(exc))

    def _on_clear_custom_raster(self) -> None:
        self._canvas.set_custom_raster(None)
        self._custom_raster_btn.setText(t("Load GeoTIFF..."))
        self._custom_raster_btn.setToolTip(
            t("Load a local georeferenced orthomosaic or raster (.tif, .vrt, .jp2) as high-resolution background")
        )
        self._clear_raster_btn.setVisible(False)
        if self._basemap_combo.currentData() == "none":
            sat_idx = self._basemap_combo.findData("satellite")
            if sat_idx >= 0:
                self._basemap_combo.setCurrentIndex(sat_idx)

    def _sync_list(self) -> None:
        feats = self._canvas.raw_features()
        sel = self._canvas.selected_index()
        self._feature_list.blockSignals(True)
        self._feature_list.clear()
        total_m2 = 0.0
        for idx, feat in enumerate(feats):
            label = str((feat.get("properties") or {}).get("label") or f"Polygon {idx + 1}")
            area = feature_area_m2(feat)
            total_m2 += area
            v_count = len(_feature_outer_ring(feat))
            item = QListWidgetItem(
                f"{label}  ·  {format_area(area)} ({v_count} vtx)"
            )
            self._feature_list.addItem(item)
        if 0 <= sel < self._feature_list.count():
            self._feature_list.setCurrentRow(sel)
        self._feature_list.blockSignals(False)
        self._sync_selection(sel)
        active_crs = self._refresh_auto_crs_label()
        self._cached_summary_count = len(feats)
        self._cached_summary_area_m2 = total_m2
        self._cached_active_crs = active_crs
        self._status_lbl.setText(
            f"{t('Output CRS')}: {active_crs}  ·  {len(feats)} {t('polygon(s)')}  ·  {format_area(total_m2)}"
        )

    def _sync_selection(self, idx: int) -> None:
        self._feature_list.blockSignals(True)
        feats = self._canvas.raw_features()
        selected = self._canvas.selected_indices()
        count = self._feature_list.count()
        if 0 <= idx < count:
            self._feature_list.setCurrentRow(idx)
        else:
            self._feature_list.setCurrentRow(-1)
        self._feature_list.clearSelection()
        for r in sorted(selected):
            if 0 <= r < count:
                it = self._feature_list.item(r)
                if it is not None:
                    it.setSelected(True)
        if len(selected) == 1 and 0 <= idx < count and idx < len(feats):
            lbl = str((feats[idx].get("properties") or {}).get("label") or "")
            self._label_edit.setEnabled(True)
            self._label_edit.setText(lbl)
        else:
            self._label_edit.setText("")
            self._label_edit.setEnabled(False)
        self._feature_list.blockSignals(False)

    def _on_list_selection_changed(self) -> None:
        rows = {
            idx.row()
            for idx in self._feature_list.selectionModel().selectedRows()
        }
        curr = self._feature_list.currentRow()
        self._canvas.select_features(rows, primary=curr if curr in rows else None)

    def _on_label_edited(self) -> None:
        idx = self._canvas.selected_index()
        text = self._label_edit.text().strip()
        if idx >= 0 and text:
            self._canvas.rename_feature(idx, text)

    def _on_cursor_moved(self, lon: float, lat: float, zoom: int) -> None:
        self._status_lbl.setText(
            f"Lat {lat:.5f}, Lon {lon:.5f}  ·  Z{zoom}  ·  "
            f"CRS: {self._cached_active_crs}  ·  {self._cached_summary_count} "
            f"{t('polygon(s)')} ({format_area(self._cached_summary_area_m2)})"
        )

    def _on_goto(self) -> None:
        query = self._goto_edit.text().strip()
        if not query:
            return
        # Direct "lat, lon" coordinates
        parts = [p.strip() for p in query.replace(";", ",").split(",") if p.strip()]
        if len(parts) == 2:
            try:
                lat, lon = float(parts[0]), float(parts[1])
                if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                    self._canvas.center_on(lon, lat, zoom=14)
                    return
            except ValueError:
                pass
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        self._status_lbl.setText(f"{t('Searching')}: {query}...")

        def _search() -> None:
            try:
                url = (
                    "https://nominatim.openstreetmap.org/search?format=json&limit=1&q="
                    + urllib.parse.quote(query)
                )
                req = urllib.request.Request(
                    url, headers={"User-Agent": "LynceusScan/1.0 (Map Digitizer)"}
                )
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if data:
                    self._geocode_ready.emit(
                        float(data[0]["lon"]),
                        float(data[0]["lat"]),
                        str(data[0].get("display_name") or query),
                    )
            except Exception:
                pass

        threading.Thread(target=_search, daemon=True).start()

    @Slot(float, float, str)
    def _on_geocode_ready(self, lon: float, lat: float, label: str) -> None:
        self._canvas.center_on(lon, lat, zoom=13)
        self._status_lbl.setText(label)
