# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the 11 new spectral indices, Band Composite (RGB) node, and redesigned QML ramps."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from lynceus.nodes.imagery.band_composite import (
    COMPOSITE_PRESETS,
    NODE_ID as COMPOSITE_NODE_ID,
    barrier_band_composite,
)
from lynceus.nodes.raster.ops.vegetation_index import (
    _INDEX_TO_RAMP,
    barrier_vegetation_index,
)
from lynceus.plugins.registry import manager
from lynceus.processing.imagery import detect_rgb_composites, write_bands_sidecar
from lynceus.processing.qml_style import RAMPS


def _write_7band_satellite_tif(path: Path) -> Path:
    """Create a synthetic 7-band calibrated satellite raster (B,G,R,RE,NIR,SWIR1,SWIR2)."""
    h, w = 16, 16
    rng = np.random.default_rng(42)
    bands = np.stack(
        [
            rng.uniform(0.03, 0.12, (h, w)),  # 1: blue
            rng.uniform(0.05, 0.18, (h, w)),  # 2: green
            rng.uniform(0.04, 0.22, (h, w)),  # 3: red
            rng.uniform(0.12, 0.30, (h, w)),  # 4: rededge
            rng.uniform(0.25, 0.55, (h, w)),  # 5: nir
            rng.uniform(0.10, 0.35, (h, w)),  # 6: swir16
            rng.uniform(0.05, 0.25, (h, w)),  # 7: swir22
        ],
        axis=0,
    ).astype(np.float32)

    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=7,
        dtype="float32",
        crs="EPSG:32720",
        transform=from_origin(267000.0, 7326000.0, 10.0, 10.0),
        nodata=-9999.0,
    ) as dst:
        dst.write(bands)

    write_bands_sidecar(
        path,
        {
            "bands": [
                {"index": 1, "name": "blue"},
                {"index": 2, "name": "green"},
                {"index": 3, "name": "red"},
                {"index": 4, "name": "rededge"},
                {"index": 5, "name": "nir"},
                {"index": 6, "name": "swir16"},
                {"index": 7, "name": "swir22"},
            ]
        },
    )
    return path


class RedesignedRampsAndNewIndicesTests(unittest.TestCase):
    def test_dtm_uses_hypsometric_relief_ramp_and_aspect_is_unique(self) -> None:
        dtm_colors = [c for _v, c, _l in RAMPS["dtm"]["stops"]]
        self.assertEqual(
            dtm_colors,
            ["#3d7042", "#859e57", "#b89e70", "#948070", "#e6e6eb"],
        )
        # Aspect compass 0..315 deg should have 8 distinct colors (360 wraps to 0)
        aspect_colors = [c for _v, c, _l in RAMPS["aspect"]["stops"]]
        self.assertEqual(aspect_colors[0], aspect_colors[-1])
        self.assertEqual(len(set(aspect_colors[:-1])), 8)

    def test_all_new_spectral_indices_run_and_have_valid_ramps(self) -> None:
        new_indices = (
            "cire",
            "msavi2",
            "mndwi",
            "ndti",
            "ndsi",
            "nbr2",
            "bai",
            "bsi",
            "si",
            "clay",
            "iron_oxide",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sat = _write_7band_satellite_tif(tmp_path / "sat.tif")
            for idx_name in new_indices:
                with self.subTest(index=idx_name):
                    out = barrier_vegetation_index(
                        {
                            "session_dir": tmp,
                            "node_iid": f"idx_{idx_name}",
                            "imagery_path": str(sat),
                            "index": idx_name,
                            "auto_bands": True,
                        }
                    )
                    tif = Path(out["file"])
                    self.assertTrue(tif.is_file())
                    self.assertTrue(tif.with_suffix(".qml").is_file())
                    with rasterio.open(str(tif)) as ds:
                        arr = ds.read(1)
                        valid = arr[arr != -9999.0]
                        self.assertGreater(valid.size, 0)
                        self.assertTrue(np.all(np.isfinite(valid)))
                    ramp_key = _INDEX_TO_RAMP.get(idx_name, "ndvi")
                    self.assertIn(ramp_key, RAMPS)

    def test_detect_rgb_composites_and_band_composite_node(self) -> None:
        manager.discover()
        info = manager.node_info(COMPOSITE_NODE_ID)
        self.assertIsNotNone(info)
        self.assertEqual(info.name, "Band Composite (RGB)")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sat = _write_7band_satellite_tif(tmp_path / "sat.tif")
            opts = {k for k, _lbl, _trip in detect_rgb_composites(sat)}
            for expected in COMPOSITE_PRESETS:
                self.assertIn(expected, opts)

            for preset in ("active_fire", "smoke_penetration", "agriculture", "geology"):
                res = barrier_band_composite(
                    {
                        "session_dir": tmp,
                        "node_iid": f"comp_{preset}",
                        "imagery_path": str(sat),
                        "preset": preset,
                    }
                )
                out_tif = Path(res["file"])
                self.assertTrue(out_tif.is_file())
                with rasterio.open(str(out_tif)) as ds:
                    self.assertEqual(ds.count, 3)
                    self.assertEqual(ds.dtypes[0], "uint8")
                    arr = ds.read()
                    self.assertGreater(int(arr.max()), 10)

    def test_failure_report_collapses_downstream_cascade_and_humanizes(self) -> None:
        from lynceus.ui.nodes.notice_tray import failure_report_text

        text = failure_report_text(
            failed=4,
            failed_nodes={
                "n0": "No sentinel-2-l2a satellite pass found on 2024-10-05",
                "n1": "blocked by failed dependency",
                "n2": "blocked by failed dependency",
                "n3": "blocked by failed dependency",
            },
            names={"n0": "Fetch Satellite Imagery", "n1": "NDVI", "n2": "NDWI", "n3": "BAI"},
        )
        lines = text.splitlines()
        self.assertIn("1 node(s) failed (3 downstream skipped)", lines[0])
        self.assertIn("Fetch Satellite Imagery", lines[1])
        self.assertNotIn("blocked by failed dependency", text)

        mem_text = failure_report_text(
            failed=1,
            failed_nodes={"n0": "MemoryError: unable to allocate 4 GiB"},
            names={"n0": "Heavy Node"},
        )
        self.assertIn("Out of memory", mem_text)

    def test_fetch_basemap_ortho_from_vector_and_raster_aoi(self) -> None:
        import io
        from PIL import Image

        from lynceus.nodes.imagery.fetch_basemap_ortho import (
            NODE_ID as ORTHO_NODE_ID,
            barrier_fetch_basemap_ortho,
            pick_ortho_zoom,
        )
        from lynceus.nodes.vector.draw_polygons import (
            barrier_draw_polygons,
            rectangle_ring_lonlat,
        )

        manager.discover()
        info = manager.node_info(ORTHO_NODE_ID)
        self.assertIsNotNone(info)
        self.assertEqual(info.name, "Fetch Basemap Orthomosaic")

        # Small parcel picks sharp high zoom within budget
        z, x0, x1, y0, y1 = pick_ortho_zoom(
            (-65.305, -24.190, -65.300, -24.185), max_tiles=64
        )
        self.assertGreaterEqual(z, 15)
        self.assertLessEqual((x1 - x0 + 1) * (y1 - y0 + 1), 64)

        # Synthetic 256x256 PNG tile bytes (no real network)
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (120, 180, 90)).save(buf, format="PNG")
        tile_png = buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            rect = rectangle_ring_lonlat(-65.305, -24.190, -65.300, -24.185)
            vec_out = barrier_draw_polygons(
                {
                    "session_dir": tmp,
                    "node_iid": "aoi_vec",
                    "features_geojson": {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"label": "Parcel"},
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [[[x, y] for x, y in rect]],
                                },
                            }
                        ],
                    },
                    "target_crs": "auto",
                }
            )

            res = barrier_fetch_basemap_ortho(
                {
                    "session_dir": tmp,
                    "node_iid": "ortho_1",
                    "in0_path": vec_out["file"],
                    "basemap": "satellite",
                    "zoom": 15,
                    "clip_to_aoi": True,
                    "_tile_fetcher": lambda _url, _c: tile_png,
                }
            )
            out_tif = Path(res["file"])
            self.assertTrue(out_tif.is_file())
            self.assertEqual(res["kind"], "RGB Orthomosaic")
            with rasterio.open(str(out_tif)) as ds:
                self.assertEqual(ds.count, 3)
                self.assertEqual(ds.dtypes[0], "uint8")
                self.assertIn("32720", str(ds.crs))
                arr = ds.read()
                self.assertGreater(int(arr.max()), 50)

    def test_basemap_date_resolver_and_historical_ortho_streaming(self) -> None:
        import io
        import json
        from PIL import Image

        from lynceus.nodes.imagery.fetch_basemap_ortho import barrier_fetch_basemap_ortho
        from lynceus.nodes.vector.draw_polygons import (
            barrier_draw_polygons,
            rectangle_ring_lonlat,
        )
        from lynceus.ui.viewers.basemap import (
            EOX_DEFAULT_YEAR,
            EOX_MAX_YEAR,
            EOX_MIN_YEAR,
            basemap_supports_date,
            load_wayback_releases,
            normalize_basemap_date,
            resolve_basemap_template,
        )

        self.assertTrue(basemap_supports_date("satellite"))
        self.assertTrue(basemap_supports_date("satellite_eox"))
        self.assertFalse(basemap_supports_date("osm"))
        self.assertEqual(normalize_basemap_date("2022"), "2022-12-31")
        self.assertEqual(normalize_basemap_date("2022-05"), "2022-05-28")
        self.assertEqual(normalize_basemap_date("2022-05-14"), "2022-05-14")
        self.assertEqual(normalize_basemap_date("latest"), "")

        sample_json = json.dumps(
            {
                "100": {
                    "itemTitle": "World Imagery (Wayback 2021-03-10)",
                    "itemURL": "https://wb.example/tile/100/{level}/{row}/{col}",
                },
                "200": {
                    "itemTitle": "World Imagery (Wayback 2023-08-20)",
                    "itemURL": "https://wb.example/tile/200/{level}/{row}/{col}",
                },
            }
        ).encode("utf-8")
        releases = load_wayback_releases(fetcher=lambda _u: sample_json)
        self.assertEqual(releases[0][0], "2023-08-20")
        self.assertEqual(releases[1][0], "2021-03-10")
        self.assertIn("{z}/{y}/{x}", releases[0][2])

        # Esri Wayback: exact, nearest-before, older-than-oldest, latest, empty fallback
        url, attr = resolve_basemap_template("satellite", "2022-06-15", wayback_releases=releases)
        self.assertIn("/100/", url)
        self.assertIn("2021-03-10", attr)

        url, attr = resolve_basemap_template("satellite", "2023-08-20", wayback_releases=releases)
        self.assertIn("/200/", url)
        self.assertIn("2023-08-20", attr)

        url, attr = resolve_basemap_template("satellite", "2010-01-01", wayback_releases=releases)
        self.assertIn("/100/", url)

        url_latest, attr_latest = resolve_basemap_template("satellite", "", wayback_releases=releases)
        self.assertIn("arcgisonline.com", url_latest)
        self.assertEqual(attr_latest, "Esri World Imagery")

        url_off, attr_off = resolve_basemap_template("satellite", "2022-06-15", wayback_releases=[])
        self.assertIn("arcgisonline.com", url_off)
        self.assertIn("Wayback unavailable", attr_off)

        # EOX annual year resolution & clamping
        u_eox, a_eox = resolve_basemap_template("satellite_eox", "2020-07-01")
        self.assertIn("s2cloudless-2020_3857", u_eox)
        self.assertIn("2020", a_eox)
        u_min, _ = resolve_basemap_template("satellite_eox", "2012")
        self.assertIn(f"s2cloudless-{EOX_MIN_YEAR}_3857", u_min)
        u_max, _ = resolve_basemap_template("satellite_eox", "2030")
        self.assertIn(f"s2cloudless-{EOX_MAX_YEAR}_3857", u_max)
        u_def, _ = resolve_basemap_template("satellite_eox", "")
        self.assertIn(f"s2cloudless-{EOX_DEFAULT_YEAR}_3857", u_def)

        # Multi-window (>2048px) full-res streaming orthomosaic with historical date
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (90, 150, 210)).save(buf, format="PNG")
        tile_png = buf.getvalue()
        seen_urls: list[str] = []

        def _mock_fetch(url: str, _cancel) -> bytes:
            if len(seen_urls) < 4:
                seen_urls.append(url)
            return tile_png

        with tempfile.TemporaryDirectory() as tmp:
            # ~11 km wide AOI at Z15 (~4.77 m/px) -> >2048 px -> multiple streamed windows!
            rect = rectangle_ring_lonlat(-65.35, -24.22, -65.24, -24.12)
            vec_out = barrier_draw_polygons(
                {
                    "session_dir": tmp,
                    "node_iid": "aoi_big",
                    "features_geojson": {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"label": "BigParcel"},
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [[[x, y] for x, y in rect]],
                                },
                            }
                        ],
                    },
                    "target_crs": "auto",
                }
            )
            res = barrier_fetch_basemap_ortho(
                {
                    "session_dir": tmp,
                    "node_iid": "ortho_hist",
                    "in0_path": vec_out["file"],
                    "basemap": "satellite",
                    "date": "2022-06-15",
                    "zoom": 15,
                    "clip_to_aoi": True,
                    "_wayback_releases": releases,
                    "_tile_fetcher": _mock_fetch,
                }
            )
            out_tif = Path(res["file"])
            self.assertTrue(out_tif.is_file())
            self.assertTrue(any("/100/" in u for u in seen_urls))
            with rasterio.open(str(out_tif)) as ds:
                self.assertGreater(ds.width, 2048)
                self.assertGreater(ds.height, 2048)
            bands_meta = json.loads(
                (out_tif.parent / "orthomosaic.bands.json").read_text(encoding="utf-8")
            )
            self.assertEqual(bands_meta["date"], "2022-06-15")
            self.assertIn("2021-03-10", bands_meta["attribution"])

    def test_qt_viewers_date_picker_visibility(self) -> None:
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog
        from lynceus.ui.viewers.map_2d import Map2DViewer

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        viewer = Map2DViewer()
        self.assertFalse(viewer._basemap_date_edit.isVisibleTo(viewer))
        viewer.set_basemap("satellite")
        self.assertTrue(viewer._basemap_date_edit.isVisibleTo(viewer))
        viewer.set_basemap_date("2022-06-15")
        self.assertEqual(viewer._basemap_date, "2022-06-15")
        self.assertEqual(viewer._basemap_date_edit.text(), "2022-06-15")
        viewer.set_basemap("osm")
        self.assertFalse(viewer._basemap_date_edit.isVisibleTo(viewer))
        viewer.set_basemap("satellite_eox")
        self.assertTrue(viewer._basemap_date_edit.isVisibleTo(viewer))
        viewer.set_basemap("none")
        self.assertFalse(viewer._basemap_date_edit.isVisibleTo(viewer))
        viewer.close()

        dlg = PolygonMapDialog(basemap="satellite", basemap_date="2021-05-01")
        self.assertTrue(dlg._basemap_date_edit.isVisibleTo(dlg))
        self.assertEqual(dlg.selected_basemap_date(), "2021-05-01")
        idx_osm = dlg._basemap_combo.findData("osm")
        dlg._basemap_combo.setCurrentIndex(idx_osm)
        self.assertFalse(dlg._basemap_date_edit.isVisibleTo(dlg))
        idx_eox = dlg._basemap_combo.findData("satellite_eox")
        dlg._basemap_combo.setCurrentIndex(idx_eox)
        self.assertTrue(dlg._basemap_date_edit.isVisibleTo(dlg))
        idx_daily = dlg._basemap_combo.findData("satellite_daily")
        dlg._basemap_combo.setCurrentIndex(idx_daily)
        self.assertTrue(dlg._basemap_date_edit.isVisibleTo(dlg))
        dlg.close()

    def test_satellite_daily_and_polygon_dialog_enter_does_not_close(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication

        from lynceus.ui.nodes.widgets.polygon_map_dialog import PolygonMapDialog
        from lynceus.ui.viewers.basemap import (
            basemap_supports_date,
            get_basemap_preset,
            resolve_basemap_template,
        )

        self.assertTrue(basemap_supports_date("satellite_daily"))
        self.assertEqual(get_basemap_preset("satellite_daily").max_zoom, 9)
        url, attr = resolve_basemap_template("satellite_daily", "2024-10-03")
        self.assertIn("2024-10-03", url)
        self.assertEqual(attr, "NASA GIBS VIIRS (2024-10-03)")

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        dlg = PolygonMapDialog(basemap="satellite_daily", basemap_date="")
        self.assertFalse(dlg._ok_btn.isDefault())
        self.assertFalse(dlg._ok_btn.autoDefault())
        dlg.show()
        dlg._basemap_date_edit.setFocus()
        dlg._basemap_date_edit.setText("2024-10-03")
        QTest.keyClick(dlg._basemap_date_edit, Qt.Key.Key_Return)
        app.processEvents()
        self.assertEqual(dlg.selected_basemap_date(), "2024-10-03")
        self.assertEqual(dlg.result(), 0)
        dlg.close()

    def test_keepalive_tile_client_and_ortho_dedup_interior_chunks(self) -> None:
        import http.server
        import io
        import threading
        from PIL import Image

        from lynceus.nodes.imagery.fetch_basemap_ortho import barrier_fetch_basemap_ortho
        from lynceus.nodes.vector.draw_polygons import (
            barrier_draw_polygons,
            rectangle_ring_lonlat,
        )
        from lynceus.ui.viewers.basemap import KeepAliveTileClient

        # 1. Verify KeepAliveTileClient reuses 1 TCP socket across multiple requests.
        accept_count = 0

        class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                payload = f"tile:{self.path}".encode("ascii")
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args) -> None:
                pass

        class _CountingServer(http.server.ThreadingHTTPServer):
            def get_request(self):
                nonlocal accept_count
                accept_count += 1
                return super().get_request()

        srv = _CountingServer(("127.0.0.1", 0), _KeepAliveHandler)
        port = srv.server_address[1]
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            with KeepAliveTileClient(timeout=5.0) as client:
                for idx in range(5):
                    body = client.fetch(f"http://127.0.0.1:{port}/tile/{idx}.png")
                    self.assertEqual(body, f"tile:/tile/{idx}.png".encode("ascii"))
            self.assertEqual(accept_count, 1)
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. Multi-chunk (>4096px) AOI exercises both interior and boundary chunks and
        #    never fetches the same shared border tile URL more than once.
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (40, 160, 80)).save(buf, format="PNG")
        tile_png = buf.getvalue()
        url_counts: dict[str, int] = {}
        cnt_lock = threading.Lock()

        def _counting_fetch(url: str, _cancel) -> bytes:
            with cnt_lock:
                url_counts[url] = url_counts.get(url, 0) + 1
            return tile_png

        with tempfile.TemporaryDirectory() as tmp:
            # ~0.12 deg wide x 0.12 deg tall at Z16 -> ~5500 x 5500 px -> 3x3 = 9 chunks (interior + borders).
            rect = rectangle_ring_lonlat(-65.36, -24.24, -65.24, -24.12)
            vec_out = barrier_draw_polygons(
                {
                    "session_dir": tmp,
                    "node_iid": "aoi_3x3",
                    "features_geojson": {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"label": "Parcel3x3"},
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [[[x, y] for x, y in rect]],
                                },
                            }
                        ],
                    },
                    "target_crs": "auto",
                }
            )
            res = barrier_fetch_basemap_ortho(
                {
                    "session_dir": tmp,
                    "node_iid": "ortho_fast",
                    "in0_path": vec_out["file"],
                    "basemap": "satellite",
                    "zoom": 16,
                    "clip_to_aoi": True,
                    "_tile_fetcher": _counting_fetch,
                }
            )
            out_tif = Path(res["file"])
            self.assertTrue(out_tif.is_file())
            self.assertGreater(len(url_counts), 0)
            self.assertEqual(
                max(url_counts.values()),
                1,
                "Expected each tile URL to be fetched at most once across chunk boundaries",
            )
            with rasterio.open(str(out_tif)) as ds:
                self.assertGreater(ds.width, 4096)
                self.assertGreater(ds.height, 4096)
                # Center interior chunk pixel must be populated (non-zero).
                cx, cy = ds.width // 2, ds.height // 2
                center_win = ds.read(window=rasterio.windows.Window(cx, cy, 4, 4))
                self.assertGreater(int(center_win.min()), 0)


if __name__ == "__main__":
    unittest.main()
