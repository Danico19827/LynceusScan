# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for extended MCP tools in lynceus.mcp_tools."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lynceus import mcp_server


def _call(tool_name: str, arguments: dict | None = None) -> tuple[bool, dict | str]:
    resp = mcp_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        }
    )
    assert resp is not None
    result = resp["result"]
    text = result["content"][0]["text"]
    if result["isError"]:
        return True, text
    return False, json.loads(text)


class McpExtendedToolsTests(unittest.TestCase):
    def test_tools_list_includes_extended_tools(self) -> None:
        resp = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert resp is not None
        names = {t["name"] for t in resp["result"]["tools"]}
        for expected in (
            "create_project",
            "get_project",
            "add_node",
            "remove_node",
            "update_node_config",
            "connect_nodes",
            "disconnect_nodes",
            "inspect_cloud_header",
            "inspect_raster_info",
            "preflight_project",
            "list_installed_extensions",
            "list_catalog_extensions",
            "install_extension",
            "get_preferences",
            "set_preferences",
        ):
            self.assertIn(expected, names)

    def test_project_edit_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = str(Path(tmp) / "demo.lynx")
            err, data = _call("create_project", {"project_path": proj, "name": "Demo"})
            self.assertFalse(err, data)

            err, n1 = _call(
                "add_node",
                {"project_path": proj, "node_id": "lynceus.nodes.lidar.source.load_las_laz", "iid": "src1"},
            )
            self.assertFalse(err, n1)
            err, n2 = _call(
                "add_node",
                {"project_path": proj, "node_id": "lynceus.nodes.lidar.terrain.generate_dtm", "iid": "dtm1"},
            )
            self.assertFalse(err, n2)

            err, upd = _call(
                "update_node_config",
                {"project_path": proj, "iid": "dtm1", "config": {"resolution": 1.0}},
            )
            self.assertFalse(err, upd)
            self.assertEqual(upd["config"]["resolution"], 1.0)

            err, bad = _call(
                "connect_nodes",
                {"project_path": proj, "src_iid": "src1", "dst_iid": "dtm1", "out_type": "raster", "in_type": "point_cloud"},
            )
            self.assertTrue(bad and err)

            err, conn = _call(
                "connect_nodes",
                {"project_path": proj, "src_iid": "src1", "dst_iid": "dtm1", "out_type": "point_cloud", "in_type": "point_cloud"},
            )
            self.assertFalse(err, conn)

            err, doc = _call("get_project", {"project_path": proj})
            self.assertFalse(err, doc)
            self.assertEqual(len(doc["nodes"]), 2)
            self.assertEqual(len(doc["edges"]), 1)

            err, rm = _call("remove_node", {"project_path": proj, "iid": "dtm1"})
            self.assertFalse(err, rm)
            self.assertEqual(rm["edges_removed"], 1)

    def test_install_extension_requires_confirmation(self) -> None:
        err, data = _call("install_extension", {"extension_id": "example.ext"})
        self.assertFalse(err, data)
        self.assertFalse(data["installed"])
        self.assertTrue(data["requires_confirmation"])

    def test_set_preferences_rejects_unknown_and_out_of_range(self) -> None:
        err, msg = _call("set_preferences", {"updates": {"not_allowed_key": 123}})
        self.assertTrue(err)
        self.assertIn("not allowed", msg)

        err, msg = _call("set_preferences", {"updates": {"cpu_percent": 999}})
        self.assertTrue(err)
        self.assertIn("<=", msg)


if __name__ == "__main__":
    unittest.main()
