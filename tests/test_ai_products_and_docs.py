# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for AI product reading/analysis, vision gating, node docs, and domain prompt."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from affine import Affine
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lynceus.ai.products_io import (
    list_session_products,
    model_supports_vision,
    read_product,
    resolve_product_path,
)
from lynceus.ai.prompts import build_system_prompt, plain_description
from lynceus.ai.providers import ProviderResponse, ToolCall, run_agent_turn
from lynceus.ai.secrets import set_ai_settings, set_api_key
from lynceus.processing.products import OutputProduct
from lynceus.processing.raster import write_geotiff


class VisionCapabilityAndPromptTests(unittest.TestCase):
    def test_vision_capability_matrix(self) -> None:
        self.assertFalse(model_supports_vision("deepseek", "deepseek-chat"))
        self.assertFalse(model_supports_vision("deepseek", "deepseek-reasoner"))
        self.assertTrue(model_supports_vision("gemini", "gemini-2.5-flash"))
        self.assertFalse(model_supports_vision("gemini", "text-embedding-004"))
        self.assertTrue(model_supports_vision("anthropic", "claude-3-5-sonnet-latest"))
        self.assertFalse(model_supports_vision("anthropic", "claude-2.1"))
        self.assertTrue(model_supports_vision("openai", "gpt-4o-mini"))
        self.assertFalse(model_supports_vision("openai", "gpt-3.5-turbo"))
        self.assertFalse(model_supports_vision("ollama", "qwen2.5:7b"))
        self.assertTrue(model_supports_vision("ollama", "qwen2.5vl:7b"))
        self.assertTrue(model_supports_vision("ollama", "llava:latest"))

    def test_system_prompt_domain_scope_and_html_cleaning(self) -> None:
        cleaned = plain_description("<b>Hello</b><br>Line &amp; <i>two</i>")
        self.assertEqual(cleaned, "Hello\nLine & two")

        p_text = build_system_prompt("deepseek", "deepseek-chat")
        self.assertIn("LynceusScan", p_text)
        self.assertIn("get_node_schema", p_text)
        self.assertIn("read_product", p_text)
        self.assertIn("text-only", p_text)
        self.assertIn("vegetation_full", p_text)
        self.assertIn("auto_bands", p_text)
        self.assertIn("z_valid_pct", p_text)
        self.assertIn("bbox_area_m2", p_text)
        self.assertIn("masked_pct", p_text)

        p_vis = build_system_prompt("gemini", "gemini-2.5-flash")
        self.assertIn("vision IS supported", p_vis)


class ProductsReaderTests(unittest.TestCase):
    def test_read_json_small_and_large_with_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small = root / "quality_report.json"
            small.write_text(json.dumps({"trees": 42, "status": "ok"}), encoding="utf-8")
            out = read_product(small)
            self.assertEqual(out["format"], "json")
            self.assertFalse(out["truncated"])
            self.assertEqual(out["data"]["trees"], 42)

            large = root / "big.json"
            large.write_text(
                json.dumps({"items": [{"v": i, "txt": "x" * 20} for i in range(200)]}),
                encoding="utf-8",
            )
            out_large = read_product(large, max_chars=800)
            self.assertTrue(out_large["truncated"])
            self.assertIn("items", out_large["structure"])

    def test_read_csv_metrics_filtering_pagination_and_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "treetops_stats.csv"
            csv_path.write_text(
                "tree_id,species,height_m\n"
                "1,pine,12.5\n"
                "2,pine,17.5\n"
                "3,oak,-9999.0\n"
                "4,oak,15.0\n",
                encoding="utf-8",
            )
            csv_path.with_suffix(".meta.json").write_text(
                json.dumps({"node_id": "forestry.treetops"}), encoding="utf-8"
            )

            out = read_product(csv_path, max_rows=2, offset=1)
            self.assertEqual(out["total_rows"], 4)
            self.assertEqual(out["returned_rows"], 2)
            self.assertEqual(out["sample_rows"][0]["tree_id"], "2")
            h_stats = out["numeric_summary"]["height_m"]
            self.assertEqual(h_stats["valid_count"], 3)
            self.assertEqual(h_stats["missing_or_nodata"], 1)
            self.assertEqual(h_stats["min"], 12.5)
            self.assertEqual(h_stats["max"], 17.5)
            self.assertEqual(h_stats["mean"], 15.0)
            self.assertEqual(out["categorical_summary"]["species"]["unique"], 2)
            self.assertEqual(out["sidecar_meta"]["node_id"], "forestry.treetops")

            filtered = read_product(csv_path, search="oak")
            self.assertEqual(filtered["matched_rows"], 2)

    def test_read_txt_and_geojson_and_gpkg_without_geopandas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            txt = root / "notes.txt"
            txt.write_text("alpha\nbeta warning\ngamma\n", encoding="utf-8")
            t_out = read_product(txt, search="warning")
            self.assertEqual(t_out["total_lines"], 3)
            self.assertEqual(t_out["matched_lines"], 1)
            self.assertIn("beta warning", t_out["content"])

            gj = root / "plots.geojson"
            gj.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "geometry": {"type": "Point", "coordinates": [0, 0]},
                                "properties": {"plot_id": "A", "height_m": 10.0},
                            },
                            {
                                "type": "Feature",
                                "geometry": {"type": "Point", "coordinates": [1, 1]},
                                "properties": {"plot_id": "B", "height_m": 20.0},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            g_out = read_product(gj)
            self.assertEqual(g_out["feature_count"], 2)
            self.assertEqual(g_out["numeric_summary"]["height_m"]["mean"], 15.0)

            # Minimal GPKG built strictly via stdlib sqlite3
            gpkg = root / "crowns.gpkg"
            con = sqlite3.connect(gpkg)
            try:
                con.execute(
                    "CREATE TABLE gpkg_spatial_ref_sys ("
                    "srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT, "
                    "organization_coordsys_id INTEGER, definition TEXT)"
                )
                con.execute(
                    "INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS 84', 4326, 'EPSG', 4326, '')"
                )
                con.execute(
                    "CREATE TABLE gpkg_contents ("
                    "table_name TEXT PRIMARY KEY, data_type TEXT, srs_id INTEGER)"
                )
                con.execute(
                    "INSERT INTO gpkg_contents VALUES ('crowns', 'features', 4326)"
                )
                con.execute(
                    "CREATE TABLE gpkg_geometry_columns ("
                    "table_name TEXT, column_name TEXT, srs_id INTEGER)"
                )
                con.execute(
                    "INSERT INTO gpkg_geometry_columns VALUES ('crowns', 'geom', 4326)"
                )
                con.execute(
                    "CREATE TABLE crowns (fid INTEGER PRIMARY KEY, geom BLOB, area_m2 REAL)"
                )
                wkb_pt = struct.pack("<BIdd", 1, 1, 1.0, 2.0)
                con.execute("INSERT INTO crowns VALUES (1, ?, 12.5)", (wkb_pt,))
                con.execute("INSERT INTO crowns VALUES (2, ?, 17.5)", (wkb_pt,))
                con.commit()
            finally:
                con.close()

            before_gpd = "geopandas" in sys.modules
            gpkg_out = read_product(gpkg)
            self.assertEqual(gpkg_out["feature_count"], 2)
            self.assertEqual(gpkg_out["numeric_summary"]["area_m2"]["mean"], 15.0)
            if not before_gpd:
                self.assertNotIn("geopandas", sys.modules)

    def test_read_raster_and_image_vision_gating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = root / "chm.tif"
            arr = np.array([[2.0, 4.0], [-9999.0, 6.0]], dtype=np.float32)
            write_geotiff(
                tif,
                arr,
                Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 500002.0),
                crs="EPSG:32621",
                nodata=-9999.0,
            )

            r_no_vis = read_product(tif, include_image=True, vision_supported=False)
            self.assertFalse(r_no_vis["vision_attached"])
            self.assertNotIn("_image_attachment", r_no_vis)
            self.assertAlmostEqual(r_no_vis["bands"][0]["mean"], 4.0, places=2)
            self.assertAlmostEqual(r_no_vis["bands"][0]["valid_pct"], 75.0, places=1)

            r_vis = read_product(tif, include_image=True, vision_supported=True)
            self.assertTrue(r_vis["vision_attached"])
            self.assertIn("_image_attachment", r_vis)
            self.assertEqual(r_vis["_image_attachment"]["mime_type"], "image/png")

            png = root / "preview.png"
            Image.fromarray(np.full((40, 30, 3), 120, dtype=np.uint8), mode="RGB").save(
                png
            )
            i_no_vis = read_product(png, vision_supported=False)
            self.assertFalse(i_no_vis["vision_attached"])
            self.assertNotIn("_image_attachment", i_no_vis)
            self.assertEqual(i_no_vis["width"], 30)

            i_vis = read_product(png, vision_supported=True, max_image_px=20)
            self.assertTrue(i_vis["vision_attached"])
            self.assertEqual(i_vis["_image_attachment"]["mime_type"], "image/png")

            # 10-band Sentinel-2 raster with .bands.json reports all 10 named bands without truncating at 4.
            import rasterio

            s2_tif = root / "satellite_imagery.tif"
            band_names = (
                "blue",
                "green",
                "red",
                "rededge",
                "rededge2",
                "rededge3",
                "nir",
                "swir16",
                "swir22",
                "scl",
            )
            with rasterio.open(
                str(s2_tif),
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=len(band_names),
                dtype="float32",
                crs="EPSG:5346",
                transform=Affine(10.0, 0.0, 3654480.0, 0.0, -10.0, 7388000.0),
                nodata=-9999.0,
            ) as dst:
                for b_idx, b_name in enumerate(band_names, start=1):
                    dst.write(np.full((2, 2), float(b_idx) * 0.05, dtype=np.float32), b_idx)
                    dst.set_band_description(b_idx, b_name)
            s2_tif.with_suffix(".bands.json").write_text(
                json.dumps(
                    {
                        "sensor": "sentinel-2-l2a",
                        "bands": [
                            {"index": i, "name": n, "is_qa": n == "scl"}
                            for i, n in enumerate(band_names, start=1)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            s2_info = read_product(s2_tif, vision_supported=False)
            self.assertEqual(s2_info["band_count"], 10)
            self.assertFalse(s2_info["bands_truncated"])
            self.assertEqual(len(s2_info["bands"]), 10)
            self.assertEqual(s2_info["bands"][2]["band"], 3)
            self.assertEqual(s2_info["bands"][2]["name"], "red")
            self.assertEqual(s2_info["bands"][6]["band"], 7)
            self.assertEqual(s2_info["bands"][6]["name"], "nir")
            self.assertEqual(s2_info["bands"][6]["valid_cells"], 4)
            self.assertEqual(s2_info["total_grid_cells"], 4)
            self.assertTrue(s2_info["bands"][9]["is_qa"])
            self.assertIn("coverage_note", r_no_vis)

    def test_list_and_resolve_session_products(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            (session / "session_meta.json").write_text("{}", encoding="utf-8")
            (session / "quality_report.json").write_text('{"ok": true}', encoding="utf-8")
            stats = session / "treetops_stats.csv"
            stats.write_text("metric,value\ncount,5\n", encoding="utf-8")
            live = [
                OutputProduct(
                    iid="n1",
                    node_name="Treetops",
                    name="treetops_stats.csv",
                    viewer="table_csv",
                    path=str(stats),
                    size=stats.stat().st_size,
                )
            ]
            listing = list_session_products(live_products=live)
            names = {Path(p["path"]).name for p in listing["products"]}
            self.assertIn("treetops_stats.csv", names)
            self.assertIn("quality_report.json", names)

            resolved = resolve_product_path("quality_report.json", live_products=live)
            self.assertEqual(resolved.resolve(), (session / "quality_report.json").resolve())


class MultimodalProviderForwardingTests(unittest.TestCase):
    def _dummy_tool_response(self):
        return iter(
            [
                ProviderResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="read_product",
                            arguments={"path": "img.png"},
                        )
                    ],
                    raw_message={"role": "assistant", "tool_calls": []},
                ),
                ProviderResponse(
                    text="Analysis complete.",
                    tool_calls=[],
                    raw_message={"role": "assistant", "content": "Analysis complete."},
                ),
            ]
        )

    def test_deepseek_never_receives_images_and_history_strips_attachments(self) -> None:
        seen_messages: list = []

        def fake_openai(*, messages, **_kw):
            seen_messages.append([dict(m) if isinstance(m, dict) else m for m in messages])
            return next(resps)

        resps = self._dummy_tool_response()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with patch.dict(
                os.environ, {"LYNCEUS_SECRETS_PATH": str(Path(tmp) / "secrets.json")}
            ):
                set_ai_settings("deepseek", "deepseek-chat")
                set_api_key("deepseek", "sk-ds-1234")
                with patch(
                    "lynceus.ai.providers._call_openai_compat", side_effect=fake_openai
                ):
                    reply, hist = run_agent_turn(
                        user_prompt="Inspect img.png",
                        history=[],
                        system_prompt="sys",
                        tools=[],
                        tool_executor=lambda _n, _a: {
                            "width": 100,
                            "_image_attachment": {"mime_type": "image/png", "data_b64": "AAAA"},
                        },
                    )
                self.assertEqual(reply, "Analysis complete.")
                self.assertNotIn("image_url", str(seen_messages))
                self.assertNotIn("_image_attachment", str(hist))
                self.assertNotIn("AAAA", str(hist))

    def test_openai_vision_forwards_image_url_cleanly(self) -> None:
        captured_payloads: list = []

        def fake_post(_url, payload, _headers, timeout=90):
            captured_payloads.append(payload)
            if len(captured_payloads) == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "t1",
                                        "function": {
                                            "name": "read_product",
                                            "arguments": '{"path":"img.png"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Looks bright."}}]}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with patch.dict(
                os.environ, {"LYNCEUS_SECRETS_PATH": str(Path(tmp) / "secrets.json")}
            ):
                set_ai_settings("openai", "gpt-4o-mini")
                set_api_key("openai", "sk-oa-1234")
                with patch("lynceus.ai.providers._post_json", side_effect=fake_post):
                    reply, hist = run_agent_turn(
                        user_prompt="Inspect img.png",
                        history=[],
                        system_prompt="sys",
                        tools=[],
                        tool_executor=lambda _n, _a: {
                            "width": 100,
                            "_image_attachment": {"mime_type": "image/png", "data_b64": "BBBB"},
                        },
                    )
                self.assertEqual(reply, "Looks bright.")
                second_msgs = captured_payloads[1]["messages"]
                self.assertFalse(any("_image_attachment" in m for m in second_msgs if isinstance(m, dict)))
                self.assertTrue(any("data:image/png;base64,BBBB" in json.dumps(m) for m in second_msgs))
                self.assertNotIn("_image_attachment", json.dumps(hist))

    def test_gemini_and_anthropic_forward_image_attachments(self) -> None:
        gem_payloads: list = []

        def fake_gem_post(_url, payload, _headers, timeout=90):
            gem_payloads.append(payload)
            if len(gem_payloads) == 1:
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"functionCall": {"name": "read_product", "args": {"path": "img.png"}}}
                                ]
                            }
                        }
                    ]
                }
            return {"candidates": [{"content": {"parts": [{"text": "Gemini saw it."}]}}]}

        anth_payloads: list = []

        def fake_anth_post(_url, payload, _headers, timeout=90):
            anth_payloads.append(payload)
            if len(anth_payloads) == 1:
                return {
                    "content": [
                        {"type": "tool_use", "id": "a1", "name": "read_product", "input": {"path": "img.png"}}
                    ]
                }
            return {"content": [{"type": "text", "text": "Claude saw it."}]}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with patch.dict(
                os.environ, {"LYNCEUS_SECRETS_PATH": str(Path(tmp) / "secrets.json")}
            ):
                set_ai_settings("gemini", "gemini-2.5-flash")
                set_api_key("gemini", "gm-1234")
                with patch("lynceus.ai.providers._post_json", side_effect=fake_gem_post):
                    reply, hist = run_agent_turn(
                        user_prompt="Inspect img.png",
                        history=[],
                        system_prompt="sys",
                        tools=[],
                        tool_executor=lambda _n, _a: {
                            "width": 10,
                            "_image_attachment": {"mime_type": "image/png", "data_b64": "CCCC"},
                        },
                    )
                self.assertEqual(reply, "Gemini saw it.")
                self.assertIn('"inlineData"', json.dumps(gem_payloads[1]))
                self.assertNotIn("_image_attachment", json.dumps(hist))

                set_ai_settings("anthropic", "claude-3-5-sonnet-latest")
                set_api_key("anthropic", "an-1234")
                with patch("lynceus.ai.providers._post_json", side_effect=fake_anth_post):
                    reply2, hist2 = run_agent_turn(
                        user_prompt="Inspect img.png",
                        history=[],
                        system_prompt="sys",
                        tools=[],
                        tool_executor=lambda _n, _a: {
                            "width": 10,
                            "_image_attachment": {"mime_type": "image/png", "data_b64": "DDDD"},
                        },
                    )
                self.assertEqual(reply2, "Claude saw it.")
                self.assertIn('"type": "image"', json.dumps(anth_payloads[1]))
                self.assertNotIn("_image_attachment", json.dumps(hist2))


class BridgeAndMcpProductsTests(unittest.TestCase):
    def test_bridge_node_docs_and_live_product_reading(self) -> None:
        from PySide6.QtWidgets import QApplication

        from lynceus.cli import _bootstrap
        from lynceus.ui.ai_assistant import UIActionBridge
        from lynceus.ui.nodes.canvas import NodeCanvasView

        _bootstrap()
        _app = QApplication.instance() or QApplication([])
        canvas = NodeCanvasView()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sdir = Path(tmp)
                csv_file = sdir / "summary.csv"
                csv_file.write_text("col,val\na,10\nb,20\n", encoding="utf-8")
                dock = SimpleNamespace(
                    products=SimpleNamespace(
                        _products=[
                            OutputProduct(
                                iid="n1",
                                node_name="TestNode",
                                name="summary.csv",
                                viewer="table_csv",
                                path=str(csv_file),
                                size=csv_file.stat().st_size,
                            )
                        ]
                    ),
                    current_qgis_project=lambda: sdir / "lynceus.qgz",
                )
                bridge = UIActionBridge(
                    SimpleNamespace(canvasView=canvas, outputDock=dock)
                )

                schema_names = {t["name"] for t in bridge.tool_schemas()}
                self.assertIn("list_products", schema_names)
                self.assertIn("read_product", schema_names)
                self.assertIn("list_sessions", schema_names)

                nodes = bridge.execute("list_nodes", {"search": "classify"})
                self.assertGreater(nodes["count"], 0)
                self.assertIn("summary", nodes["nodes"][0])

                schema = bridge.execute(
                    "get_node_schema",
                    {"node_id": "lynceus.nodes.lidar.terrain.classify_ground", "strategy": "csf"},
                )
                self.assertTrue(schema.get("description"))
                self.assertNotIn("<b>", schema["description"])
                self.assertTrue(any(s.get("description") for s in schema["strategies"]))
                self.assertIn("config_schema", schema)
                self.assertGreater(len(schema["config_schema"]), 0)
                first_param = next(iter(schema["config_schema"].values()))
                self.assertTrue(first_param.get("description"))

                prods = bridge.execute("list_products", {})
                self.assertGreaterEqual(prods["count"], 1)

                read_res = bridge.execute("read_product", {"path": "summary.csv"})
                self.assertEqual(read_res["numeric_summary"]["val"]["mean"], 15.0)
        finally:
            canvas.close()

    def test_mcp_exposes_node_docs_and_product_tools_with_image_block(self) -> None:
        from lynceus import mcp_server

        listed = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tool_names = {t["name"] for t in listed["result"]["tools"]}
        self.assertIn("list_products", tool_names)
        self.assertIn("read_product", tool_names)

        schema_resp = mcp_server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "get_node_schema",
                    "arguments": {"node_id": "lynceus.nodes.lidar.terrain.generate_dtm"},
                },
            }
        )
        schema_data = json.loads(schema_resp["result"]["content"][0]["text"])
        self.assertTrue(schema_data["description"])

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "img.png"
            Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8), mode="RGB").save(img)
            img_resp = mcp_server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "read_product",
                        "arguments": {"path": str(img), "include_image": True},
                    },
                }
            )
            blocks = img_resp["result"]["content"]
            self.assertEqual(len(blocks), 2)
            self.assertEqual(blocks[0]["type"], "text")
            self.assertEqual(blocks[1]["type"], "image")
            self.assertEqual(blocks[1]["mimeType"], "image/png")
            self.assertNotIn("_image_attachment", blocks[0]["text"])


if __name__ == "__main__":
    unittest.main()
