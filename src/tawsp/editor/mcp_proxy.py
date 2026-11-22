"""Stdio MCP server that forwards the editor's tool calls to the running training process.

The editor's CLI launches this script: Claude Code on the host (``backend = "claude_code"``,
over a Unix socket) or the Codex CLI inside the editor container (``backend = "codex"``, over
TCP to the host). It speaks MCP JSON-RPC on stdin/stdout and relays ``tools/list`` and
``tools/call`` to the round's :class:`~tawsp.editor.workspace.EditorWorkspace`, which lives in
the training process and enforces every budget and check. The script is deliberately
standalone (stdlib only, no ``tawsp`` or torch imports): it is run by file path, is copied into
the editor image as is, starts fast and holds no state.

    python mcp_proxy.py <socket path | tcp://host:port>     (token in $TAWSP_WS_TOKEN)
    python mcp_proxy.py                                     (address in $TAWSP_WS_ADDR)
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time

SERVER_INFO = {"name": "tawsp-workspace", "version": "1"}
CONNECT_ATTEMPTS = 20
CONNECT_PAUSE_S = 0.5


def _send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def _connect(addr: str) -> socket.socket:
    last: Exception | None = None
    for _ in range(CONNECT_ATTEMPTS):
        try:
            if addr.startswith("tcp://"):
                host, _, port = addr[len("tcp://"):].rpartition(":")
                return socket.create_connection((host, int(port)), timeout=30)
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(addr)
            return s
        except OSError as e:  # the training process listens before the editor starts; retry briefly anyway
            last = e
            time.sleep(CONNECT_PAUSE_S)
    raise ConnectionError(f"cannot reach the training process at {addr}: {last}")


class Relay:
    def __init__(self, addr: str, token: str):
        self.sock = _connect(addr)
        self.sock.settimeout(None)  # tool calls (probes) may take a while; the host enforces the round deadline
        self.f = self.sock.makefile("rwb")
        self.token = token

    def ask(self, req: dict) -> dict:
        self.f.write((json.dumps({**req, "token": self.token}) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise ConnectionError("training process closed the workspace connection")
        return json.loads(line)


def _tool(t: dict) -> dict:
    out = {"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
    if t.get("annotations"):
        out["annotations"] = t["annotations"]
    return out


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
            result = {"tools": [_tool(t) for t in r["tools"]]}
        elif method == "tools/call":
            r = relay.ask({"op": "call", "name": params.get("name"), "args": params.get("arguments") or {}})
            if "error" in r and "result" not in r:
                raise RuntimeError(r["error"])
            result = {"content": [{"type": "text", "text": json.dumps(r["result"], default=str)}], "isError": bool(r.get("is_error"))}
        elif method in ("resources/list", "resources/templates/list", "prompts/list"):
            key = {"resources/list": "resources", "resources/templates/list": "resourceTemplates", "prompts/list": "prompts"}[method]
            result = {key: []}  # the workspace exposes tools only
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    except Exception as e:  # noqa: BLE001 - report to the client instead of dying
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main(argv: list[str]) -> int:
    addr = argv[1] if len(argv) > 1 else os.environ.get("TAWSP_WS_ADDR", "")
    if not addr:
        sys.stderr.write("mcp_proxy: no workspace address (argument or $TAWSP_WS_ADDR)\n")
        return 2
    relay = Relay(addr, os.environ.get("TAWSP_WS_TOKEN", ""))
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
