"""Host side of the editor bridge: serves one round's workspace tools to :mod:`mcp_proxy`.

The proxy runs wherever the editor's CLI runs (inside the Codex container for ``backend =
"codex"``) and forwards ``list`` / ``call`` requests, one JSON object per line, each carrying the
round's random token. Everything is executed here, in the training process, by the
:class:`~tawsp.editor.workspace.EditorWorkspace`, which enforces every budget and check.
The bridge is polled from the editor's monitoring loop, so tool calls run on the training
thread and never concurrently.
"""

from __future__ import annotations

import hmac
import json
import selectors
import socket
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .workspace import EditorWorkspace

# MCP tool annotations (hints for the client's approval logic; the workspace enforces the rules itself)
WRITE_TOOLS = {"submit_candidate", "finish_round"}


def annotated_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for s in specs:
        ro = s["name"] not in WRITE_TOOLS
        out.append({**s, "annotations": {"readOnlyHint": ro, "destructiveHint": False, "idempotentHint": ro,
                                         "openWorldHint": False}})
    return out


class WorkspaceBridge:
    """A one-round TCP server (``bind`` host, OS-chosen port) or Unix-socket server (``unix_path``)."""

    def __init__(self, ws: "EditorWorkspace", token: str, *, bind: str | None = "127.0.0.1", unix_path: str | None = None):
        self.ws = ws
        self.token = token
        self.specs = annotated_specs(ws.specs)
        if unix_path is not None:
            self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.srv.bind(unix_path)
            self.port: int | None = None
        else:
            self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.srv.bind((bind or "127.0.0.1", 0))
            self.port = int(self.srv.getsockname()[1])
        self.srv.listen(4)
        self.srv.setblocking(False)
        self.sel = selectors.DefaultSelector()
        self.sel.register(self.srv, selectors.EVENT_READ, None)
        self.stats = {"connections": 0, "list": 0, "call": 0, "unauthorized": 0, "bad_request": 0}

    # ------------------------------------------------------------------ protocol
    def handle(self, line: bytes) -> dict[str, Any]:
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            self.stats["bad_request"] += 1
            return {"error": "bad request"}
        if not isinstance(req, dict) or not hmac.compare_digest(str(req.get("token", "")), self.token):
            self.stats["unauthorized"] += 1
            return {"error": "unauthorized"}
        if req.get("op") == "list":
            self.stats["list"] += 1
            return {"tools": self.specs}
        if req.get("op") == "call":
            self.stats["call"] += 1
            result, is_error = self.ws.call(str(req.get("name")), req.get("args"))
            return {"result": result, "is_error": is_error}
        self.stats["bad_request"] += 1
        return {"error": f"unknown op {req.get('op')!r}"}

    # ------------------------------------------------------------------ serving
    def poll(self, timeout: float = 0.2) -> None:
        """Accept connections and answer every complete request line that has arrived."""
        for key, _ in self.sel.select(timeout=timeout):
            if key.data is None:
                conn, _ = self.srv.accept()
                conn.setblocking(False)
                self.sel.register(conn, selectors.EVENT_READ, {"buf": b""})
                self.stats["connections"] += 1
                continue
            conn, st = key.fileobj, key.data
            try:
                chunk = conn.recv(1 << 16)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                chunk = b""
            if not chunk:
                self.sel.unregister(conn)
                conn.close()
                continue
            st["buf"] += chunk
            if len(st["buf"]) > (16 << 20):  # 16 MB without a newline: not our proxy
                self.sel.unregister(conn)
                conn.close()
                continue
            while b"\n" in st["buf"]:
                line, st["buf"] = st["buf"].split(b"\n", 1)
                reply = (json.dumps(self.handle(line), default=str) + "\n").encode()
                conn.setblocking(True)
                try:
                    conn.sendall(reply)
                finally:
                    conn.setblocking(False)

    def close(self) -> None:
        for key in list(self.sel.get_map().values()):
            try:
                key.fileobj.close()  # type: ignore[union-attr]
            except OSError:
                pass
        self.sel.close()
