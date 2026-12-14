# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Authenticated localhost bridge allowing MCP clients to control the open GUI."""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import socketserver
import threading
from typing import Any

from PySide6.QtCore import QObject, QPointF, Qt, Signal

from lynceus import __version__
from lynceus.live_protocol import live_session_path

logger = logging.getLogger(__name__)


class _BridgeServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class _PendingCall:
    def __init__(self, action: str, params: dict[str, Any]) -> None:
        self.action = action
        self.params = params
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: str | None = None


class LiveBridge(QObject):
    """Receives localhost JSON commands and executes them on the Qt main thread."""

    _dispatch_requested = Signal(object)

    def __init__(self, main_window: Any) -> None:
        super().__init__(main_window if isinstance(main_window, QObject) else None)
        self._main_window = main_window
        self._token = secrets.token_urlsafe(32)
        self._server: _BridgeServer | None = None
        self._thread: threading.Thread | None = None
        self._dispatch_requested.connect(
            self._execute_on_main_thread, Qt.ConnectionType.QueuedConnection
        )

    @property
    def port(self) -> int:
        if self._server is None:
            return 0
        return int(self._server.server_address[1])

    @property
    def token(self) -> str:
        return self._token

    def start(self) -> int:
        """Start listening on 127.0.0.1 ephemeral port and write live_session.json."""
        if self._server is not None:
            return self.port
        bridge = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                try:
                    raw = self.rfile.readline(1024 * 1024)
                    if not raw:
                        return
                    req = json.loads(raw.decode("utf-8"))
                    tok = str(req.get("token") or "")
                    if not hmac.compare_digest(tok, bridge._token):
                        resp = {"ok": False, "error": "Unauthorized"}
                    else:
                        call = _PendingCall(
                            str(req.get("action") or ""),
                            req.get("params") if isinstance(req.get("params"), dict) else {},
                        )
                        bridge._dispatch_requested.emit(call)
                        if not call.event.wait(timeout=15.0):
                            resp = {"ok": False, "error": "Timed out waiting for Qt main thread"}
                        elif call.error is not None:
                            resp = {"ok": False, "error": call.error}
                        else:
                            resp = {"ok": True, "result": call.result or {}}
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                self.wfile.write((json.dumps(resp, ensure_ascii=False, default=str) + "\n").encode("utf-8"))

        self._server = _BridgeServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="LynceusLiveBridge",
            daemon=True,
        )
        self._thread.start()
        self._write_session_file()
        logger.info("LiveBridge listening on 127.0.0.1:%s", self.port)
        return self.port

    def stop(self) -> None:
        """Shut down the bridge and remove live_session.json."""
        self._remove_session_file()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        self._thread = None

    def _write_session_file(self) -> None:
        path = live_session_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "port": self.port,
                    "token": self._token,
                    "pid": os.getpid(),
                    "version": __version__,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _remove_session_file(self) -> None:
        path = live_session_path()
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if int(data.get("pid") or -1) == os.getpid():
                    path.unlink(missing_ok=True)
        except Exception:
            pass

    def _execute_on_main_thread(self, call: _PendingCall) -> None:
        try:
            call.result = self._handle_action(call.action, call.params)
        except Exception as exc:
            call.error = str(exc)
        finally:
            call.event.set()

    def _canvas(self):
        return getattr(self._main_window, "canvasView", None) or getattr(
            self._main_window, "canvas", None
        )

    @staticmethod
    def _item_iid(item: Any) -> str:
        val = getattr(item, "iid", "")
        return str(val() if callable(val) else val)

    def _handle_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        canvas = self._canvas()
        if canvas is None:
            raise RuntimeError("Canvas is not initialized")

        if action == "status":
            graph = canvas.serialize_graph()
            return {
                "running": bool(getattr(canvas, "_run_active", False)),
                "project_path": str(getattr(self._main_window, "_project_path", "") or ""),
                "project_name": str(getattr(canvas, "project_name", "") or ""),
                "node_count": len(graph.get("nodes") or []),
                "edge_count": len(graph.get("edges") or []),
                "version": __version__,
            }
        if action == "get_graph":
            return canvas.serialize_graph()
        if action == "add_node":
            node_id = str(params.get("node_id") or "").strip()
            if not node_id:
                raise ValueError("node_id is required")
            pos = None
            if params.get("x") is not None or params.get("y") is not None:
                pos = QPointF(float(params.get("x") or 0.0), float(params.get("y") or 0.0))
            item = canvas.add_node(node_id, pos)
            cfg = params.get("config")
            if isinstance(cfg, dict) and cfg:
                self._apply_config(canvas, item, cfg)
            return {"added": True, "iid": self._item_iid(item), "node_id": item.node_id()}
        if action == "move_node":
            iid = str(params.get("iid") or "").strip()
            item = canvas._item_by_iid.get(iid)
            if item is None:
                raise ValueError(f"Node instance not found: {iid}")
            x = float(params.get("x") if params.get("x") is not None else item.pos().x())
            y = float(params.get("y") if params.get("y") is not None else item.pos().y())
            item.setPos(QPointF(x, y))
            if hasattr(canvas, "_set_dirty"):
                canvas._set_dirty(True)
            return {"moved": True, "iid": iid, "x": x, "y": y}
        if action == "remove_node":
            iid = str(params.get("iid") or "").strip()
            item = canvas._item_by_iid.get(iid)
            if item is None:
                raise ValueError(f"Node instance not found: {iid}")
            canvas._remove_node(item)
            return {"removed": True, "iid": iid}
        if action == "update_node_config":
            iid = str(params.get("iid") or "").strip()
            cfg = params.get("config")
            if not iid or not isinstance(cfg, dict):
                raise ValueError("iid and config (object) are required")
            item = canvas._item_by_iid.get(iid)
            if item is None:
                raise ValueError(f"Node instance not found: {iid}")
            self._apply_config(canvas, item, cfg)
            return {"updated": True, "iid": iid, "config": dict(item.pipeline_config())}
        if action == "connect_nodes":
            src_iid = str(params.get("src_iid") or "").strip()
            dst_iid = str(params.get("dst_iid") or "").strip()
            out_type = str(params.get("out_type") or "").strip()
            in_type = str(params.get("in_type") or "").strip()
            src_item = canvas._item_by_iid.get(src_iid)
            dst_item = canvas._item_by_iid.get(dst_iid)
            if src_item is None or dst_item is None:
                raise ValueError("src_iid or dst_iid not found on canvas")
            src_port = next((p for p in src_item.outputs() if p.port_type == out_type), None)
            dst_port = next((p for p in dst_item.inputs() if p.port_type == in_type), None)
            if src_port is None:
                raise ValueError(f"Source {src_iid} has no output port '{out_type}'")
            if dst_port is None:
                raise ValueError(f"Target {dst_iid} has no input port '{in_type}'")
            canvas._create_connection(src_port, dst_port)
            return {"connected": True, "src_iid": src_iid, "dst_iid": dst_iid, "out_type": out_type, "in_type": in_type}
        if action == "disconnect_nodes":
            src_iid = str(params.get("src_iid") or "").strip()
            dst_iid = str(params.get("dst_iid") or "").strip()
            out_type = str(params.get("out_type") or "").strip()
            in_type = str(params.get("in_type") or "").strip()
            removed = 0
            for conn in list(getattr(canvas, "_connections", [])):
                s = conn.source_port
                t = conn.target_port
                if (
                    self._item_iid(s.parentItem()) == src_iid
                    and self._item_iid(t.parentItem()) == dst_iid
                    and (not out_type or s.port_type == out_type)
                    and (not in_type or t.port_type == in_type)
                ):
                    canvas._disconnect(conn)
                    removed += 1
            return {"disconnected": True, "edges_removed": removed}
        if action == "run_pipeline":
            canvas.run_pipeline()
            return {"started": True}
        if action == "cancel_pipeline":
            canvas.cancel_pipeline()
            return {"cancelling": True}
        if action == "save_project":
            ppath = getattr(self._main_window, "_project_path", None)
            if not ppath:
                raise RuntimeError("No project file path set (save the project once in the GUI first).")
            self._main_window._save_to(ppath)
            return {"saved": True, "project_path": str(ppath)}
        raise ValueError(f"Unknown live action: {action}")

    @staticmethod
    def _apply_config(canvas: Any, item: Any, updates: dict[str, Any]) -> None:
        current = dict(item.pipeline_config())
        current.update(updates)
        item.set_pipeline_config(current)
        if hasattr(canvas, "_set_dirty"):
            canvas._set_dirty(True)
