# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the localhost LiveBridge and MCP live_* tools."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QObject, Qt, Signal
from PySide6.QtWidgets import QApplication

from lynceus import mcp_server
from lynceus.live_protocol import send_live_command
from lynceus.ui.live_bridge import LiveBridge


class _FakeItem:
    def __init__(self, iid: str, node_id: str) -> None:
        self._iid = iid
        self._node_id = node_id
        self._cfg: dict = {}

    @property
    def iid(self) -> str:
        return self._iid

    def node_id(self) -> str:
        return self._node_id

    def pipeline_config(self) -> dict:
        return dict(self._cfg)

    def set_pipeline_config(self, cfg: dict) -> None:
        self._cfg = dict(cfg)


class _FakeCanvas:
    def __init__(self) -> None:
        self._item_by_iid: dict[str, _FakeItem] = {}
        self._run_active = False
        self.project_name = "TestProj"
        self._seq = 0

    def add_node(self, node_id: str, pos=None) -> _FakeItem:
        self._seq += 1
        item = _FakeItem(f"n{self._seq}", node_id)
        self._item_by_iid[item.iid] = item
        return item

    def _remove_node(self, item: _FakeItem) -> None:
        self._item_by_iid.pop(item.iid, None)

    def serialize_graph(self) -> dict:
        return {
            "nodes": [
                {"iid": i.iid, "id": i.node_id(), "config": {"pipeline": i.pipeline_config()}}
                for i in self._item_by_iid.values()
            ],
            "edges": [],
        }

    def run_pipeline(self) -> None:
        self._run_active = True

    def cancel_pipeline(self) -> None:
        self._run_active = False


class _FakeMainWindow:
    def __init__(self) -> None:
        self.canvasView = _FakeCanvas()
        self._project_path = "C:/tmp/test.lynx"


class _DoneSignal(QObject):
    done = Signal()


def _run_call_on_thread(app: QApplication, fn):
    del app
    box: dict = {}
    loop = QEventLoop()
    sig = _DoneSignal()
    sig.done.connect(loop.quit, Qt.ConnectionType.QueuedConnection)

    def _worker() -> None:
        try:
            box["result"] = fn()
        except Exception as exc:
            box["error"] = exc
        finally:
            sig.done.emit()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    loop.exec()
    t.join(timeout=2.0)
    if "error" in box:
        raise box["error"]
    return box["result"]


class LiveBridgeTests(unittest.TestCase):
    def test_live_bridge_auth_and_actions(self) -> None:
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            sess_file = Path(tmp) / "live_session.json"
            with (
                mock.patch("lynceus.live_protocol.live_session_path", return_value=sess_file),
                mock.patch("lynceus.ui.live_bridge.live_session_path", return_value=sess_file),
            ):
                win = _FakeMainWindow()
                bridge = LiveBridge(win)
                bridge.start()
                sess = {"port": bridge.port, "token": bridge.token}
                try:
                    self.assertTrue(sess_file.is_file())

                    # Wrong token is rejected.
                    with self.assertRaises(RuntimeError) as ctx:
                        _run_call_on_thread(
                            app,
                            lambda: send_live_command(
                                "status",
                                timeout=3.0,
                                session={"port": bridge.port, "token": "bad-token"},
                            ),
                        )
                    self.assertIn("Unauthorized", str(ctx.exception))

                    status = _run_call_on_thread(
                        app, lambda: send_live_command("status", timeout=3.0, session=sess)
                    )
                    self.assertEqual(status["project_name"], "TestProj")
                    self.assertEqual(status["node_count"], 0)

                    added = _run_call_on_thread(
                        app,
                        lambda: send_live_command(
                            "add_node",
                            {
                                "node_id": "lynceus.nodes.lidar.source.load_las_laz",
                                "config": {"tile_size_m": 200.0},
                            },
                            timeout=3.0,
                            session=sess,
                        ),
                    )
                    self.assertTrue(added["added"])
                    iid = added["iid"]

                    graph = _run_call_on_thread(
                        app, lambda: send_live_command("get_graph", timeout=3.0, session=sess)
                    )
                    self.assertEqual(len(graph["nodes"]), 1)
                    self.assertEqual(graph["nodes"][0]["config"]["pipeline"]["tile_size_m"], 200.0)

                    _run_call_on_thread(
                        app,
                        lambda: send_live_command("remove_node", {"iid": iid}, timeout=3.0, session=sess),
                    )
                    graph2 = _run_call_on_thread(
                        app, lambda: send_live_command("get_graph", timeout=3.0, session=sess)
                    )
                    self.assertEqual(len(graph2["nodes"]), 0)
                finally:
                    bridge.stop()
                self.assertFalse(sess_file.is_file())

    def test_mcp_exposes_live_tools(self) -> None:
        resp = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert resp is not None
        names = {t["name"] for t in resp["result"]["tools"]}
        for expected in (
            "live_status",
            "live_get_graph",
            "live_add_node",
            "live_connect_nodes",
            "live_move_node",
            "live_run_pipeline",
        ):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
