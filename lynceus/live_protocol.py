# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Localhost IPC protocol for live MCP control of a running LynceusScan GUI.

Qt-free: shared by both the GUI bridge (``lynceus.ui.live_bridge``) and the
MCP server (``lynceus.mcp_tools``).
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

from lynceus.plugins.store import data_root


def live_session_path() -> Path:
    """Path where a running LynceusScan window advertises its local bridge."""
    return data_root() / "live_session.json"


def read_live_session() -> dict[str, Any] | None:
    """Return ``{port, token, pid}`` for the active GUI window, or None."""
    path = live_session_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    port = data.get("port")
    token = data.get("token")
    if not isinstance(port, int) or port <= 0 or not isinstance(token, str) or not token:
        return None
    return data


def send_live_command(
    action: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: float = 10.0,
    session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one authenticated JSON command to the running LynceusScan bridge."""
    info = session if session is not None else read_live_session()
    if info is None:
        raise RuntimeError(
            "No running LynceusScan live bridge found. Open LynceusScan first."
        )
    payload = json.dumps(
        {
            "token": str(info["token"]),
            "action": str(action),
            "params": dict(params or {}),
        },
        ensure_ascii=False,
    ).encode("utf-8") + b"\n"

    with socket.create_connection(("127.0.0.1", int(info["port"])), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
    raw = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError("Empty response from LynceusScan live bridge.")
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(str(resp.get("error") or "Live bridge command failed"))
    return resp.get("result") or {}
