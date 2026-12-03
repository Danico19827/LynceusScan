# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Unit tests for the Qt-free MCP stdio server (lynceus.mcp_server)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from lynceus.mcp_server import handle_request, serve_stdio


class McpProtocolTests(unittest.TestCase):
    def test_initialize_and_tools_list(self) -> None:
        init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "lynceusscan")
        tools_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertIn("list_nodes", names)
        self.assertIn("get_node_schema", names)
        self.assertIn("validate_project", names)
        self.assertIn("run_project", names)
        self.assertIn("list_sessions", names)

    def test_list_nodes_and_get_schema(self) -> None:
        resp = handle_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "list_nodes", "arguments": {"category": "LiDAR"}},
        })
        self.assertFalse(resp["result"]["isError"])
        data = json.loads(resp["result"]["content"][0]["text"])
        self.assertGreater(data["count"], 5)

        schema_resp = handle_request({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "get_node_schema",
                "arguments": {"node_id": "lynceus.nodes.lidar.terrain.classify_ground", "strategy": "csf"},
            },
        })
        self.assertFalse(schema_resp["result"]["isError"])
        schema = json.loads(schema_resp["result"]["content"][0]["text"])
        self.assertEqual(schema["id"], "lynceus.nodes.lidar.terrain.classify_ground")
        self.assertTrue(schema["inputs"])
        self.assertTrue(schema["outputs"])

    def test_sessions_list_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "src" / "20261114_120000"
            sdir.mkdir(parents=True)
            (sdir / "session_meta.json").write_text(
                json.dumps({"pipeline_status": "completed", "tiles": 4, "total_points": 1000}),
                encoding="utf-8",
            )
            (sdir / "session_state.json").write_text(
                json.dumps({"pipeline_status": "completed", "completed_nodes": ["A"], "failed_nodes": []}),
                encoding="utf-8",
            )
            list_resp = handle_request({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "list_sessions", "arguments": {"output_root": tmp}},
            })
            listed = json.loads(list_resp["result"]["content"][0]["text"])
            self.assertEqual(listed["count"], 1)
            self.assertEqual(listed["sessions"][0]["tiles"], 4)

            sum_resp = handle_request({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "get_session_summary", "arguments": {"session_dir": str(sdir)}},
            })
            summary = json.loads(sum_resp["result"]["content"][0]["text"])
            self.assertEqual(summary["meta"]["total_points"], 1000)

    def test_stdio_loop_handles_notifications_and_ping(self) -> None:
        stdin = io.StringIO(
            '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            '{"jsonrpc":"2.0","id":9,"method":"ping"}\n'
        )
        stdout = io.StringIO()
        rc = serve_stdio(stdin=stdin, stdout=stdout)
        self.assertEqual(rc, 0)
        lines = stdout.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["id"], 9)


if __name__ == "__main__":
    unittest.main()
