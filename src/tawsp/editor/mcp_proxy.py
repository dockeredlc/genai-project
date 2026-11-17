"""Stdio MCP server that forwards the editor's tool calls to the running training process.

Claude Code launches this script (``backend = "claude_code"``); it speaks MCP JSON-RPC on
stdin/stdout and relays ``tools/list`` and ``tools/call`` over a Unix socket to the
round's :class:`~tawsp.editor.workspace.EditorWorkspace`, which lives in the training
process and enforces every budget and check. The script is deliberately standalone (no
``tawsp`` or torch imports): it is run by file path, so it starts fast and holds no state.

    python mcp_proxy.py <socket path>        (token in $TAWSP_WS_TOKEN)
"""

from __future__ import annotations

import json
import os
import socket
import sys

SERVER_INFO = {"name": "tawsp-workspace", "version": "1"}


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


class Relay:
    def __init__(self, path: str, token: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.f = self.sock.makefile("rwb")
        self.token = token

    def ask(self, req: dict) -> dict:
        self.f.write((json.dumps({**req, "token": self.token}) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise ConnectionError("training process closed the workspace connection")
        return json.loads(line)


def handle(relay: Relay, msg: dict) -> dict | None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:  # notification (e.g. notifications/initialized): no reply
        return None
    try:
        if method == "initialize":
            result = {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            r = relay.ask({"op": "list"})
            if "error" in r:
                raise RuntimeError(r["error"])
            result = {"tools": [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]} for t in r["tools"]]}
        elif method == "tools/call":
            r = relay.ask({"op": "call", "name": params.get("name"), "args": params.get("arguments") or {}})
            if "error" in r and "result" not in r:
                raise RuntimeError(r["error"])
            result = {"content": [{"type": "text", "text": json.dumps(r["result"], default=str)}], "isError": bool(r.get("is_error"))}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    except Exception as e:  # noqa: BLE001 - report to the client instead of dying
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main(argv: list[str]) -> int:
    relay = Relay(argv[1], os.environ.get("TAWSP_WS_TOKEN", ""))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        reply = handle(relay, msg)
        if reply is not None:
            _send(reply)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
