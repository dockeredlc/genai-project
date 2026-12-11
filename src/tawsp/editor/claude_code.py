"""Editor backend: a fresh, isolated, headless Claude Code session per round.

Same editor as :mod:`tawsp.editor.claude` (same model, effort, system prompt, round
brief and 10 workspace tools with the same budgets), but the session runs through the
Claude Code CLI (``claude -p``), so usage counts against the user's Claude subscription
instead of API billing.

Isolation (checked, not assumed):

* ``--system-prompt``: our editor system prompt replaces Claude Code's.
* ``--tools ""``: no built-in tools at all (no files, no shell, no web, no subagents).
* ``--strict-mcp-config`` + ``--mcp-config``: the only tools are the workspace's, served by
  :mod:`tawsp.editor.mcp_proxy` and executed here, in the training process.
* an empty temporary working directory (no project files, CLAUDE.md or memories),
  ``--no-session-persistence``, hooks and plugins switched off via ``--settings``.
* the session's ``init`` event is inspected: if it reports any tool other than the
  workspace's, or another model, the session is stopped and the round fails closed.

``ANTHROPIC_API_KEY`` is removed from the session's environment so the subscription,
not the API key, is used. Token usage is archived per round; ``usd`` is recorded as 0
(subscription) and the API-equivalent price as ``usd_api_equivalent``.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import selectors
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils import write_json
from .claude import EditorAPIError
from .prompts import prompt_fingerprint, render_round_brief, render_system_prompt

if TYPE_CHECKING:
    from ..config import Config
    from .workspace import EditorWorkspace

SERVER = "wsp"
PROXY = Path(__file__).with_name("mcp_proxy.py")
# Claude Code always offers these two for any MCP server; they only list/read MCP
# *resources*, and the workspace server exposes none.
MCP_RESOURCE_TOOLS = {"ListMcpResourcesTool", "ReadMcpResourceTool"}
HARNESS_NOTE = (
    "\n\n(Harness note: your tools are provided through an MCP server named \"wsp\" and appear as "
    "mcp__wsp__<tool>, e.g. mcp__wsp__list_matrices and mcp__wsp__finish_round. They are exactly the "
    "tools described in your instructions; there are no others.)"
)
DROP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")
DONE_GRACE_S = 120.0  # after finish_round, time allowed for the final message before stopping


def _user_plugins() -> list[str]:
    try:
        d = json.loads((Path.home() / ".claude" / "settings.json").read_text())
        return sorted((d.get("enabledPlugins") or {}).keys())
    except Exception:  # noqa: BLE001
        return []


class ClaudeCodeEditor:
    backend = "claude_code"

    def __init__(self, cfg: "Config"):
        self.cfg = cfg
        self.ecfg = cfg.editor
        self.bin = self.ecfg.claude_code_bin

    # ------------------------------------------------------------------ setup
    def _binary(self) -> str:
        path = shutil.which(self.bin) or (self.bin if Path(self.bin).exists() else None)
        if path is None:
            raise EditorAPIError(f"Claude Code CLI not found: '{self.bin}' (set editor.claude_code_bin)")
        return path

    def preflight(self) -> None:
        out = subprocess.run([self._binary(), "--version"], capture_output=True, text=True, timeout=60, env=self._env())
        if out.returncode != 0:
            raise EditorAPIError(f"'{self.bin} --version' failed: {out.stderr.strip()[:300]}")
        self.version = out.stdout.strip()
        if "CLAUDE_CODE_OAUTH_TOKEN" in os.environ:
            return  # long-lived token from `claude setup-token`
        st = subprocess.run([self._binary(), "auth", "status"], capture_output=True, text=True, timeout=60, env=self._env())
        try:
            logged_in = json.loads(st.stdout).get("loggedIn")
        except (json.JSONDecodeError, AttributeError):
            logged_in = None  # unknown format: let the first round report any problem
        if logged_in is False:
            raise EditorAPIError("Claude Code is not logged in: run `claude auth login` once (or `claude setup-token` "
                                 "and export CLAUDE_CODE_OAUTH_TOKEN for long unattended runs)")

    @staticmethod
    def _env() -> dict[str, str]:
        return {k: v for k, v in os.environ.items() if k not in DROP_ENV}

    def _command(self, binary: str, system_text: str, brief: str, mcp_path: Path, tool_names: list[str],
                 summaries: bool = False) -> list[str]:
        settings = {"disableAllHooks": True, "enabledPlugins": {p: False for p in _user_plugins()}}
        # Part 3: readable summaries of the thinking. Unattended (-p) runs return it empty otherwise; the
        # showThinkingSummaries setting is not enough there (checked on Claude Code 2.1.287), the flag is.
        display = ["--thinking-display", "summarized"] if summaries else []
        return [
            binary, "-p", brief,
            "--system-prompt", system_text,
            "--tools", "",
            "--disable-slash-commands",  # the user's own skills and plugin commands stay out of the session
            "--mcp-config", str(mcp_path), "--strict-mcp-config",
            "--allowedTools", *[f"mcp__{SERVER}__{n}" for n in tool_names],
            "--model", self.ecfg.model,
            "--effort", self.ecfg.effort,
            "--output-format", "stream-json", "--verbose", *display,
            "--no-session-persistence",
            "--settings", json.dumps(settings),
        ]

    # ------------------------------------------------------------------ workspace server
    @staticmethod
    def _handle(ws: "EditorWorkspace", line: bytes, token: str) -> dict[str, Any]:
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            return {"error": "bad request"}
        if not hmac.compare_digest(str(req.get("token", "")), token):
            return {"error": "unauthorized"}
        if req.get("op") == "list":
            return {"tools": ws.specs}
        if req.get("op") == "call":
            result, is_error = ws.call(str(req.get("name")), req.get("args"))
            return {"result": result, "is_error": is_error}
        return {"error": f"unknown op {req.get('op')!r}"}

    def _check_init(self, ev: dict[str, Any], allowed: set[str]) -> str | None:
        tools = set(ev.get("tools") or [])
        extra = sorted(tools - allowed - MCP_RESOURCE_TOOLS)
        if extra:
            return f"isolation check failed: session offers non-workspace tools {extra}"
        missing = sorted(allowed - tools)
        if missing:
            return f"workspace tools missing from the session: {missing} (mcp_servers={ev.get('mcp_servers')})"
        model = str(ev.get("model") or "")
        if model and not model.startswith(self.ecfg.model):
            return f"session model {model!r} != configured {self.ecfg.model!r}"
        return None

    # ------------------------------------------------------------------ one round
    def run_round(self, ws: "EditorWorkspace", archive_dir: Path | None) -> dict[str, Any]:
        binary = self._binary()
        system_text = render_system_prompt(ws)
        brief = render_round_brief(ws) + HARNESS_NOTE
        names = [s["name"] for s in ws.specs]
        allowed = {f"mcp__{SERVER}__{n}" for n in names}
        fingerprint = prompt_fingerprint(system_text, ws.specs)
        if ws.live is not None:  # for the app: exactly what Claude is given this round (no console line)
            ws.live.emit("prompt", system=system_text, brief=brief,
                         tools=[{"name": t["name"], "description": t["description"]} for t in ws.specs])
        token = secrets.token_hex(16)

        tmp = Path(tempfile.mkdtemp(prefix="tawsp-cc-"))
        cwd = tmp / "cwd"
        cwd.mkdir()
        sock_path = str(tmp / "ws.sock")
        mcp_path = tmp / "mcp.json"
        mcp_path.write_text(json.dumps({"mcpServers": {SERVER: {
            "type": "stdio", "command": sys.executable, "args": [str(PROXY), sock_path], "env": {"TAWSP_WS_TOKEN": token}}}}))
        os.chmod(mcp_path, 0o600)
        out_path, err_path = tmp / "stdout.jsonl", tmp / "stderr.txt"

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(4)
        srv.setblocking(False)
        sel = selectors.DefaultSelector()
        sel.register(srv, selectors.EVENT_READ, None)

        stop, error, init_ev, result_ev = "ended_without_finish", None, None, None
        events: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        deadline = time.monotonic() + float(self.ecfg.claude_code_timeout_s)
        done_at: float | None = None
        offset, pending = 0, b""
        with open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
            proc = subprocess.Popen(self._command(binary, system_text, brief, mcp_path, names,
                                                  summaries=bool(getattr(ws, "steer", False))), cwd=cwd,
                                    stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr, env=self._env())
            try:
                while True:
                    # serve tool calls
                    for key, _ in sel.select(timeout=0.2):
                        if key.data is None:
                            conn, _ = srv.accept()
                            conn.setblocking(False)
                            sel.register(conn, selectors.EVENT_READ, {"buf": b""})
                            continue
                        conn, st = key.fileobj, key.data
                        try:
                            chunk = conn.recv(1 << 16)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            sel.unregister(conn)
                            conn.close()
                            continue
                        st["buf"] += chunk
                        while b"\n" in st["buf"]:
                            line, st["buf"] = st["buf"].split(b"\n", 1)
                            reply = (json.dumps(self._handle(ws, line, token), default=str) + "\n").encode()
                            conn.setblocking(True)
                            conn.sendall(reply)
                            conn.setblocking(False)
                    # watch the session's event stream
                    with open(out_path, "rb") as fr:
                        fr.seek(offset)
                        data = fr.read()
                    offset += len(data)
                    pending += data
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        events.append(ev)
                        if ws.live is not None:
                            ws.live.editor_event(ev, "claude_code")
                        if ev.get("type") == "system" and ev.get("subtype") == "init" and init_ev is None:
                            init_ev = ev
                            bad = self._check_init(ev, allowed)
                            if bad:
                                error, stop = bad, "isolation_error"
                        elif ev.get("type") == "result":
                            result_ev = ev
                    if error:
                        break
                    if proc.poll() is not None:
                        break
                    now = time.monotonic()
                    if ws.done and done_at is None:
                        done_at = now
                    if done_at is not None and now - done_at > DONE_GRACE_S:
                        break
                    if now > deadline:
                        error, stop = f"round exceeded {self.ecfg.claude_code_timeout_s:.0f} s", "timeout"
                        break
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                for key in list(sel.get_map().values()):
                    key.fileobj.close()
                sel.close()
        # pick up anything written after the last scan
        for line in (pending + out_path.read_bytes()[offset:]).split(b"\n"):
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append(ev)
            if ev.get("type") == "result":
                result_ev = ev
        stderr_tail = err_path.read_text(errors="replace")[-4000:]
        wall = time.perf_counter() - t0
        shutil.rmtree(tmp, ignore_errors=True)

        if error is None:
            if ws.done:
                stop = "done"
            elif result_ev is None or result_ev.get("is_error") or proc.returncode not in (0, None):
                msg = (result_ev or {}).get("result") or stderr_tail.strip()[-600:] or f"exit code {proc.returncode}"
                error, stop = f"Claude Code session failed: {msg}", "api_error"
            if init_ev is None and error is None:
                error, stop = "no init event from Claude Code; isolation could not be verified", "isolation_error"

        usage = (result_ev or {}).get("usage") or {}
        model_usage = (result_ev or {}).get("modelUsage") or {}
        totals = {
            "input_tokens": int(usage.get("input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0),
            "cache_write_tokens": int(usage.get("cache_creation_input_tokens", 0) or 0),
            "cache_read_tokens": int(usage.get("cache_read_input_tokens", 0) or 0),
            "usd": 0.0,  # billed to the Claude subscription, not the API
            "usd_api_equivalent": float((result_ev or {}).get("total_cost_usd") or 0.0),
            "api_latency_seconds": float((result_ev or {}).get("duration_api_ms") or 0.0) / 1000.0,
            "turns": int((result_ev or {}).get("num_turns") or 0),
            "fallback_turns": 0,
            "usd_exact": False,
        }
        other_models = sorted(m for m in model_usage if not m.startswith(self.ecfg.model))
        meta = {
            "backend": self.backend,
            "model": self.ecfg.model,
            "effort": self.ecfg.effort,
            "claude_code_version": getattr(self, "version", None),
            "session_model": (init_ev or {}).get("model"),
            "session_tools": (init_ev or {}).get("tools"),
            "session_mcp_servers": (init_ev or {}).get("mcp_servers"),
            "other_models_used": other_models,
            "auth": "Claude subscription (ANTHROPIC_API_KEY removed from the session env)",
            **fingerprint,
            "stop": stop,
            "error": error,
            "wall_seconds": round(wall, 2),
            "totals": totals,
        }
        if archive_dir is not None:
            write_json(Path(archive_dir) / "editor_transcript.json",
                       {"meta": meta, "system": system_text, "brief": brief, "tools": ws.specs, "events": events,
                        "stderr_tail": stderr_tail})
        if error is not None:
            raise EditorAPIError(error)  # the run stops; it resumes from the pre-round checkpoint
        return {"stop": stop, "cost": totals, "meta": meta}
