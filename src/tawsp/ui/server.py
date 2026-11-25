"""Editor UI: a local, read-mostly web page for watching editor rounds (`tawsp ui`).

Serves on 127.0.0.1 only. It reads the round archives under the runs folder (``live.jsonl`` while a round
runs; workspace_log.json / editor_transcript.json / round.json afterwards) and can switch the editor in the
study config (backend, model, effort) - but only while no frozen protocol exists, because the editor is part
of the frozen recipe. It never reads Codex or Claude login files.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..editor.live import FILENAME as LIVE, summarize_event

HERE = Path(__file__).resolve().parent
SERVER_STARTED = time.time()


def _reexec() -> None:
    """Replace this process with a fresh server running the code now on disk: same pid, port, cwd and arguments.

    Jobs run in their own sessions and are tracked by pid and log, so they keep running and stay visible."""
    argv = list(sys.orig_argv[1:]) or list(sys.argv)
    if "--no-browser" not in argv:
        argv.append("--no-browser")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *argv])


def _ui_version() -> dict[str, Any]:
    """The page's version (it is re-read from disk on every load) and whether this server runs older Python code."""
    import hashlib

    page = HERE / "index.html"
    code = [*HERE.glob("*.py"), HERE.parent / "editor" / "live.py", HERE.parent / "config.py"]
    stale = any(f.exists() and f.stat().st_mtime > SERVER_STARTED + 1 for f in code)
    return {"ui_version": hashlib.sha1(page.read_bytes()).hexdigest()[:12] if page.exists() else None, "server_stale": stale}
BACKENDS = {
    "codex": {"label": "GPT", "via": "Codex CLI · ChatGPT plan", "family": "gpt",
              "models": ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol",
                         "gpt-6-luna"], "efforts": ["low", "medium", "high", "xhigh"]},
    "claude_code": {"label": "Claude", "via": "Claude Code · subscription", "family": "claude",
                    "models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-haiku-5-5"],
                    "efforts": ["low", "medium", "high", "xhigh", "max"]},
    "claude": {"label": "Claude API", "via": "Anthropic API · needs ANTHROPIC_API_KEY", "family": "claude",
               "models": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-haiku-5-5"],
                    "efforts": ["low", "medium", "high", "xhigh", "max"]},
    "scripted": {"label": "Scripted", "via": "deterministic stand-in · no LLM", "family": "scripted", "models": [], "efforts": ["high"]},
}
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
# 'ultra' is left out on purpose (Codex delegates to subagents at that effort; see configs/wt2_main.json).
MARKERS = (LIVE, "workspace_log.json", "editor_transcript.json")
SKIP_DIRS = {"snapshots", "proposals", "__pycache__", "data", "cache"}
LIVE_FRESH_S = 180.0


_KEPT: dict[str, tuple[float, bool | None]] = {}


def _kept(p: Path) -> bool | None:
    """Whether a round kept an edit (None: no outcome yet); re-read only when the file changes."""
    try:
        m = p.stat().st_mtime
    except OSError:
        return None
    hit = _KEPT.get(str(p))
    if hit and hit[0] == m:
        return hit[1]
    rnd = _read_json(p)
    kept = bool(rnd.get("accepted_edit")) if isinstance(rnd, dict) else None
    _KEPT[str(p)] = (m, kept)
    return kept


def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _read_live(p: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line being written right now
    except OSError:
        pass
    return out


def _json_value(v: Any) -> str:
    if isinstance(v, float) and v != 0 and 1e-4 <= abs(v) < 1e-2:  # learning rates read best as 1.6e-3
        return f"{v:.1e}".replace("e-0", "e-")
    return json.dumps(v)


def _block_span(text: str, block: str) -> tuple[int, int] | None:
    """Start and end index of the JSON object value of top-level key ``block`` (braces inside strings ignored)."""
    import re

    m = re.search(r'"%s"\s*:\s*\{' % re.escape(block), text)
    if not m:
        return None
    j = m.end() - 1
    depth, k, in_str, esc = 0, j, False, False
    while k < len(text):
        ch = text[k]
        if in_str:
            esc = (not esc) and ch == "\\"
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return j, k
        k += 1
    return None


def _patch_block(text: str, block: str, want: dict[str, Any]) -> str:
    """Set keys inside one top-level block of a JSON config, keeping the file's hand formatting."""
    import re

    span = _block_span(text, block)
    if span is not None:
        j, k = span
        inner = text[j + 1:k]
        for key, val in want.items():
            pat = re.compile(r'("%s"\s*:\s*)("(?:[^"\\]|\\.)*"|-?[0-9.eE+\-]+|true|false|null)' % re.escape(key))
            if pat.search(inner):
                inner = pat.sub(lambda m: m.group(1) + _json_value(val), inner, count=1)
            else:
                cut = len(inner.rstrip())
                inner = inner[:cut] + (", " if inner.strip() else "") + json.dumps(key) + ": " + _json_value(val) + inner[cut:]
        out = text[:j + 1] + inner + text[k:]
        try:
            got = json.loads(out).get(block) or {}
            if all(got.get(kk) == vv for kk, vv in want.items()):
                return out
        except json.JSONDecodeError:
            pass
    cfg = json.loads(text)
    cfg.setdefault(block, {}).update(want)
    return json.dumps(cfg, indent=2) + "\n"


def _patch_editor_block(text: str, want: dict[str, Any]) -> str:
    return _patch_block(text, "editor", want)


class State:
    def __init__(self, runs_root: Path, config_path: Path, protocol_path: Path):
        self.runs = runs_root.resolve()
        self.config_path = config_path.resolve()
        self.protocol_path = protocol_path
        self._scan: tuple[float, list[dict[str, Any]]] = (0.0, [])
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ discovery
    def round_dirs(self) -> list[dict[str, Any]]:
        with self._lock:
            if time.time() - self._scan[0] < 2.0:
                return self._scan[1]
            found: list[dict[str, Any]] = []
            if self.runs.exists():
                for root, dirs, files in os.walk(self.runs):
                    dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
                    if any(m in files for m in MARKERS):
                        found.append(self._describe(Path(root)))
                        dirs[:] = []
            found.sort(key=lambda r: r["mtime"], reverse=True)
            self._scan = (time.time(), found)
            return found

    def _describe(self, d: Path) -> dict[str, Any]:
        rel = d.relative_to(self.runs)
        parts = rel.parts
        mtime = max((f.stat().st_mtime for f in d.iterdir() if f.is_file()), default=d.stat().st_mtime)
        step = None
        for p in reversed(parts):
            if p.startswith("step_"):
                try:
                    step = int(p.split("_", 1)[1].split("-", 1)[0])
                except ValueError:
                    pass
                break
        seed = next((p.split("_", 1)[1] for p in parts if p.startswith("seed_")), None)
        failed = "_failed" in parts
        study = parts[0] if parts else ""
        group = "/".join(p for p in parts[1:] if not p.startswith(("seed_", "step_")) and p not in ("rounds", "_failed"))
        kept = _kept(d / "round.json")  # the judge's outcome, when there is one: was an edit kept?
        return {"id": rel.as_posix(), "study": study, "group": group or "-", "seed": seed, "step": step,
                "mtime": mtime, "status": self._status(d, mtime, failed), "backend": self._backend(d), "kept": kept}

    @staticmethod
    def _status(d: Path, mtime: float, failed: bool) -> str:
        if failed:
            return "failed"
        live = d / LIVE
        if live.exists():
            evs = _read_live(live)
            end = next((e for e in reversed(evs) if e.get("kind") == "round_end"), None)
            if end is None:
                return "live" if time.time() - mtime < LIVE_FRESH_S else "stalled"
            if end.get("stop") == "error":
                return "failed"
            if not (d / "round.json").exists() and not (d / "summary.json").exists() and time.time() - mtime < 3 * 3600:
                return "selecting"
        return "done"

    @staticmethod
    def _backend(d: Path) -> str | None:
        live = d / LIVE
        if live.exists():
            with open(live, encoding="utf-8") as f:
                first = f.readline()
            try:
                return json.loads(first).get("backend")
            except (json.JSONDecodeError, AttributeError):
                pass
        for name in ("workspace_log.json",):
            j = _read_json(d / name)
            if isinstance(j, dict):
                return (j.get("editor") or {}).get("backend")
        return None

    def resolve(self, rid: str) -> Path:
        p = (self.runs / rid).resolve()
        if self.runs != p and self.runs not in p.parents:
            raise PermissionError("outside the runs folder")
        if not p.is_dir():
            raise FileNotFoundError(rid)
        return p

    # ------------------------------------------------------------------ one round
    def round(self, rid: str) -> dict[str, Any]:
        d = self.resolve(rid)
        live = d / LIVE
        wl = _read_json(d / "workspace_log.json")
        tr = _read_json(d / "editor_transcript.json")
        rnd = _read_json(d / "round.json")
        if rnd is None:  # editor-check archives keep the round record inside summary.json
            s = _read_json(d / "summary.json")
            if isinstance(s, dict):
                rnd = s.get("round") if isinstance(s.get("round"), dict) else (s if "candidates" in s else None)
        if live.exists():
            events, source = _read_live(live), "live"
        else:
            events, source = self._reconstruct(wl, tr), "archive"
        meta = (tr or {}).get("meta") if isinstance(tr, dict) else None
        return {"id": rid, "info": self._describe(d), "events": events, "source": source, "round": rnd,
                "budgets": (wl or {}).get("budgets") if isinstance(wl, dict) else None,
                "candidates": (wl or {}).get("candidates") if isinstance(wl, dict) else None,
                "finish_note": (wl or {}).get("finish_note") if isinstance(wl, dict) else None,
                "meta": {k: meta.get(k) for k in ("backend", "model", "effort", "codex_version", "stop", "error",
                                                    "wall_seconds", "totals")} if isinstance(meta, dict) else None}

    @staticmethod
    def _reconstruct(wl: Any, tr: Any) -> list[dict[str, Any]]:
        """Events of a round archived before live.jsonl existed: transcript order, tool calls slotted in."""
        calls = list((wl or {}).get("calls") or []) if isinstance(wl, dict) else []
        meta = (tr or {}).get("meta") or {} if isinstance(tr, dict) else {}
        backend = meta.get("backend") or ((wl or {}).get("editor") or {}).get("backend") or "scripted"
        evs: list[dict[str, Any]] = [{"kind": "round_start", "backend": backend, "model": meta.get("model"),
                                      "effort": meta.get("effort"), "step": (wl or {}).get("step"),
                                      "budgets": {"inspection_calls_left": ((wl or {}).get("budgets") or {}).get("inspection_budget"),
                                                  "probe_batches_left": ((wl or {}).get("budgets") or {}).get("probe_budget"),
                                                  "submissions_left": ((wl or {}).get("budgets") or {}).get("max_candidates"),
                                                  "candidates_accepted": 0}}]
        ci = 0
        for ev in (tr or {}).get("events") or [] if isinstance(tr, dict) else []:
            if not isinstance(ev, dict):
                continue
            is_tool = False
            if backend == "codex":
                item = ev.get("item") or {}
                is_tool = ev.get("type") == "item.completed" and isinstance(item, dict) and item.get("type") == "mcp_tool_call"
            elif backend == "claude_code" and ev.get("type") == "assistant":
                n = sum(1 for b in (ev.get("message") or {}).get("content") or [] if isinstance(b, dict) and b.get("type") == "tool_use")
                for kind, data in summarize_event(ev, backend):
                    evs.append({"kind": kind, **data})
                for _ in range(n):
                    if ci < len(calls):
                        evs.append({"kind": "tool", **calls[ci]})
                        ci += 1
                continue
            if is_tool and ci < len(calls):
                evs.append({"kind": "tool", **calls[ci]})
                ci += 1
                continue
            for kind, data in summarize_event(ev, backend):
                evs.append({"kind": kind, **data})
        evs += [{"kind": "tool", **c} for c in calls[ci:]]
        evs.append({"kind": "round_end", "stop": meta.get("stop") or "done", "wall_seconds": meta.get("wall_seconds"),
                    "cost": meta.get("totals") or {}})
        return evs

    # ------------------------------------------------------------------ editor + usage
    def editor(self) -> dict[str, Any]:
        cfg = _read_json(self.config_path) or {}
        ed = cfg.get("editor") or {}
        frozen = self.protocol_path.exists()
        return {"config": str(self.config_path), "backend": ed.get("backend", "claude"), "model": ed.get("model"),
                "effort": ed.get("effort", "high"), "frozen": frozen, "protocol": str(self.protocol_path),
                "backends": BACKENDS, "efforts": EFFORTS}

    def set_editor(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.protocol_path.exists():
            raise PermissionError("the protocol is frozen: the editor is part of the frozen recipe and cannot change")
        backend = body.get("backend")
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}")
        model, effort = str(body.get("model") or "").strip(), str(body.get("effort") or "high")
        if effort not in EFFORTS:
            raise ValueError(f"unknown effort {effort!r}")
        fam = BACKENDS[backend]["family"]
        if fam in ("gpt", "claude") and not model.startswith(fam):
            raise ValueError(f"model {model!r} does not belong to the {BACKENDS[backend]['label']} editor")
        text = self.config_path.read_text()
        want = {"backend": backend, "effort": effort, **({"model": model} if model else {})}
        new = _patch_editor_block(text, want)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(new)
        tmp.replace(self.config_path)
        return self.editor()

    def usage(self) -> dict[str, Any]:
        """Latest plan-limit report and token totals over every round that has a live log."""
        latest, totals = None, {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0, "rounds": 0}
        by_backend: dict[str, dict[str, int]] = {}
        for r in self.round_dirs():
            p = self.runs / r["id"] / LIVE
            if not p.exists():
                continue
            evs = _read_live(p)
            backend = (evs[0].get("backend") if evs else None) or "?"
            agg = by_backend.setdefault(backend, {"input_tokens": 0, "output_tokens": 0, "rounds": 0})
            agg["rounds"] += 1
            totals["rounds"] += 1
            for e in evs:
                if e.get("kind") == "usage":
                    u = e.get("usage") or {}
                    # Claude reports cache writes/reads apart from input_tokens; OpenAI counts them inside it
                    i = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) \
                        + int(u.get("cache_read_input_tokens") or 0)
                    o = int(u.get("output_tokens") or 0)
                    totals["input_tokens"] += i
                    totals["output_tokens"] += o
                    totals["cached_tokens"] += int(u.get("cached_input_tokens") or u.get("cache_read_tokens")
                                                   or u.get("cache_read_input_tokens") or 0)
                    totals["reasoning_tokens"] += int(u.get("reasoning_output_tokens") or 0)
                    agg["input_tokens"] += i
                    agg["output_tokens"] += o
                elif e.get("kind") == "limits" and (latest is None or e.get("t", 0) > latest.get("t", 0)):
                    latest = e
        return {"limits": latest, "totals": totals, "by_backend": by_backend}


class Handler(BaseHTTPRequestHandler):
    state: State
    plan: Any = None  # ui.plan.Plan, or None when the UI is not started from a repository checkout
    team: Any = None  # ui.teamlive.TeamLive: the live view shared with the team through git

    def log_message(self, *a: Any) -> None:  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode(), "application/json; charset=utf-8")

    def _local_host(self) -> bool:
        """Only answer requests addressed to this machine (a DNS-rebinding page would use its own host name)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def do_GET(self) -> None:  # noqa: N802
        if not self._local_host():
            return self._json({"error": "this UI only answers on 127.0.0.1"}, 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/state":
                self._json({"editor": self.state.editor(), "rounds": self.state.round_dirs(), "usage": self.state.usage(),
                            "now": time.time(), "plan_available": self.plan is not None, **_ui_version()})
            elif u.path == "/api/config" and self.plan is not None:
                self._json(self.plan.config_view())
            elif u.path == "/api/round":
                self._json(self.state.round(q.get("id", [""])[0]))
            elif u.path == "/api/plan" and self.plan is not None:
                self._json(self.plan.snapshot())
            elif u.path == "/api/team":
                self._json(self.team.status() if self.team is not None else {"available": False})
            elif u.path == "/api/job" and self.plan is not None:
                self._json(self.plan.jobs.get(q.get("id", [""])[0]))
            else:
                self._json({"error": "not found"}, 404)
        except PermissionError as e:
            self._json({"error": str(e)}, 403)
        except FileNotFoundError as e:
            self._json({"error": f"not found: {e}"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        # Same-origin only. A page on another site cannot send the custom header without a CORS preflight, which
        # this server never approves, and the Host check stops DNS-rebinding pages.
        origin = self.headers.get("Origin")
        if not self._local_host() or (origin is not None and urlparse(origin).netloc != self.headers.get("Host", "")):
            return self._json({"error": "cross-origin request refused"}, 403)
        if self.headers.get("X-TAWSP") != "1" or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._json({"error": "requests must come from the TA-WSP page"}, 403)
        try:
            n = min(int(self.headers.get("Content-Length") or 0), 20_000)
            body = json.loads(self.rfile.read(n) or b"{}")
            if path == "/api/editor":
                return self._json(self.state.set_editor(body))
            if path == "/api/team" and self.team is not None:  # share this Mac's live status with the team, or stop
                return self._json(self.team.set_sharing(bool(body.get("share"))))
            if path == "/api/shutdown":  # the app's Quit; jobs run in their own sessions and keep going
                self._json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return None
            if path == "/api/restart":  # pick up new code (after "Get latest") without a terminal
                self._json({"ok": True})
                threading.Timer(0.3, _reexec).start()
                return None
            plan = self.plan
            if plan is None:
                return self._json({"error": "the plan is only available when the UI runs from the repository"}, 404)
            if path == "/api/job":
                key = str(body.get("step") or "")
                if key in ("freeze", "test_eval", "share") and body.get("confirm") is not True:
                    raise ValueError("this step needs an explicit confirmation")
                if key == "freeze" and plan.protocol_path.exists():
                    raise PermissionError("the protocol is already frozen")
                if key in ("core", "report", "test_eval", "full", "full_report", "part3_ceiling", "part3_practice", "part3_test", "part3_report") and not plan.protocol_path.exists():
                    raise PermissionError("freeze the protocol first: evaluation seeds stay closed until then")
                extra = {"NOTES": plan.freeze_notes()} if key == "freeze" else None
                job = plan.jobs.start(key, extra)
                if key in ("image", "check"):
                    threading.Thread(target=self._docker_after, args=(plan, job["id"]), daemon=True).start()
                return self._json(job)
            if path == "/api/job/cancel":
                return self._json(plan.jobs.cancel(str(body.get("id") or "")))
            if path == "/api/decisions":
                return self._json(plan.save_decisions(body))
            if path == "/api/manual":
                return self._json(plan.set_manual(str(body.get("step") or ""), bool(body.get("done"))))
            if path == "/api/terminal":
                plan.open_terminal(str(body.get("action") or ""))
                if body.get("action") == "login":
                    t = threading.Timer(90, plan.docker_refresh)
                    t.daemon = True  # never keeps a stopped server alive
                    t.start()
                return self._json({"ok": True})
            if path == "/api/open-config":
                return self._json({"opened_in": plan.open_config()})
            if path == "/api/docker-refresh":
                plan.docker_refresh()
                return self._json({"ok": True})
            return self._json({"error": "not found"}, 404)
        except PermissionError as e:
            self._json({"error": str(e)}, 409)
        except RuntimeError as e:
            self._json({"error": str(e)}, 409)
        except (ValueError, json.JSONDecodeError) as e:
            self._json({"error": str(e)}, 400)

    @staticmethod
    def _docker_after(plan: Any, jid: str) -> None:
        """Re-check the image and login once a build or a live check has finished."""
        while True:
            time.sleep(10)
            job = next((j for j in plan.jobs.jobs if j["id"] == jid), None)
            plan.jobs.refresh()
            if job is None or job["status"] != "running":
                plan.docker_refresh()
                return


def serve(runs_root: str | Path, config_path: str | Path, protocol_path: str | Path = "protocol/frozen_protocol.json",
          port: int = 8765, open_browser: bool = True) -> None:
    state = State(Path(runs_root), Path(config_path), Path(protocol_path))
    plan = None
    root = Path.cwd()
    if (root / "scripts" / "prepare_freeze.sh").exists():
        from .plan import Plan

        plan = Plan(root, Path(runs_root), Path(config_path), Path(protocol_path))
        from .share import import_

        if (root / "plan" / "results").exists():
            n = len(import_(Path(runs_root).resolve(), root / "plan" / "results"))
            if n:
                print(f"loaded {n} shared result file(s) from plan/results/ into {runs_root}/", flush=True)
    team = None
    if plan is not None and not os.environ.get("TAWSP_NO_TEAM_LIVE"):  # e.g. a second, preview-only UI
        from .teamlive import TeamLive

        team = TeamLive(plan)
    handler = type("H", (Handler,), {"state": state, "plan": plan, "team": team})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"TA-WSP UI: {url}  (runs: {state.runs}, config: {state.config_path}; Ctrl-C to stop)", flush=True)
    if plan is None:
        print("note: not started from the repository root, so the plan and its run buttons are off", flush=True)
    if open_browser:
        t = threading.Timer(0.4, lambda: webbrowser.open(url))
        t.daemon = True
        t.start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
