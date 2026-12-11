"""Live event stream of an editor round, for the editor UI (`tawsp ui`).

Each round with an archive directory gets ``live.jsonl``: one JSON object per line, appended as things
happen (round start, every workspace tool call, the editor's messages and reasoning, token usage, plan
usage limits when the editor's CLI reports them, round end). It is a read-only side channel: nothing in
training or selection reads it, a write failure never stops a round, and the archived end-of-round files
(workspace_log.json, editor_transcript.json, round.json) remain the record of truth.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

FILENAME = "live.jsonl"
_TEXT_MAX = 4000
NAMES = {"codex": "GPT", "claude_code": "Claude", "claude": "Claude"}
COND_NAMES = {"adamw": "Plain AdamW", "adamw_matched_tawsp_seconds": "AdamW, equal compute", "immediate_wsp": "Immediate WSP (LLM)",
              "tawsp": "TA-WSP (LLM)", "random_lookahead": "Random + lookahead", "gradient_lookahead": "Gradient + lookahead",
              "jump_lookahead": "Jump + lookahead", "jump_immediate": "Jump + immediate", "random_immediate": "Random + immediate",
              "scripted_lookahead": "Scripted + lookahead", "editor_check": "Live editor check",
              "rule_steer": "Jump rule, pushes kept (Part 3)", "claude_steer": "Claude, pushes kept (Part 3)"}


def cond_name(c: str) -> str:
    return COND_NAMES.get(c, c)
HEARTBEAT_S = 60.0
THINKING_EVERY_S = 20.0  # at most one "thinking" progress event this often (Claude Code reports a count every second)


def say(tag: str, msg: str) -> None:
    """One readable progress line on stdout (the UI console and runs/logs/ui_jobs/*.log show it live).
    Set TAWSP_QUIET=1 to silence."""
    if os.environ.get("TAWSP_QUIET"):
        return
    print(f"{time.strftime('%H:%M:%S')} [{tag}] {msg}", flush=True)


def mmss(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def _short(s: Any, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def plural(n: Any, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


def _budget_text(b: dict[str, Any] | None, steer: bool = False) -> str:
    if not b:
        return ""
    return (f"left: {plural(b.get('inspection_calls_left'), 'look')}, "
            f"{plural(b.get('probe_batches_left'), 'activation batch' if steer else 'test batch', 'activation batches' if steer else 'test batches')}, "
            f"{plural(b.get('submissions_left'), 'attempt' if steer else 'suggestion')}")


def readable(kind: str, data: dict[str, Any], who: str = "editor") -> str | None:
    """The console line for a live event (None: nothing worth printing)."""
    if kind == "round_start" and data.get("steer"):
        b = data.get("budgets") or {}
        model = f" {data.get('model')} ({data.get('effort')})" if data.get("model") else ""
        return (f"{'extra round (watcher)' if data.get('alarm') else 'push round'} at update {data.get('step')} of "
                f"{data.get('total_steps')}, seed {data.get('seed')} · editor: {who}{model} · one push or a pass · budget: "
                f"{b.get('inspection_calls_left')} looks, {b.get('probe_batches_left')} activation batches, "
                f"{b.get('submissions_left')} attempts")
    if kind == "round_start":
        b = data.get("budgets") or {}
        model = f" {data.get('model')} ({data.get('effort')})" if data.get("model") else ""
        return (f"round {int(data.get('round_index') or 0) + 1}/{data.get('rounds_total')} at update {data.get('step')} "
                f"of {data.get('total_steps')}, seed {data.get('seed')} · editor: {who}{model} · budget: "
                f"{b.get('inspection_calls_left')} looks, {b.get('probe_batches_left')} test batches, "
                f"{b.get('submissions_left')} suggestions")
    if kind == "tool":
        return data.get("line") or f"tool {data.get('tool')}"
    if kind == "message":
        return f"{who} says: {_short(data.get('text'), 600)}"
    if kind == "reasoning":
        return f"{who} is thinking: {_short(data.get('text'), 300)}"
    if kind == "usage":
        u = data.get("usage") or {}
        cached = int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
        tot_in = int(u.get("input_tokens") or 0) + cached
        cached = cached or int(u.get("cached_input_tokens") or 0)
        return f"tokens: {tot_in:,} in ({cached:,} cached), {int(u.get('output_tokens') or 0):,} out"
    if kind == "limits":
        return f"plan usage reported: {_short(json.dumps(data.get('limits'), default=str), 300)}"
    if kind == "editor_error":
        return f"ERROR from {who}: {_short(data.get('text'), 600)}"
    if kind == "round_end":
        if data.get("stop") == "error":
            return f"editor round FAILED after {mmss(data.get('wall_seconds') or 0)}: {_short(data.get('error'), 600)}"
        n = data.get("candidates")
        if data.get("steer"):
            return (f"editor finished ({data.get('stop')}) after {mmss(data.get('wall_seconds') or 0)}: "
                    + ("a push, applied and kept (no judge)" if n else "a pass, training continues unchanged"))
        return (f"editor finished ({data.get('stop')}) after {mmss(data.get('wall_seconds') or 0)} with "
                f"{n} suggestion{'' if n == 1 else 's'}; next: each one is judged against making no edit")
    return None


def _clip(s: Any, n: int = _TEXT_MAX) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + f"… [{len(s) - n} more characters]"


class LiveLog:
    """Writes live.jsonl for the UI and prints each event as a readable console line. While the editor works
    without producing events (long thinking), a heartbeat line appears every minute."""

    def __init__(self, path: str | Path | None, echo: bool = True):
        self.path = Path(path) if path is not None else None
        self.t0 = time.time()
        self.echo = echo
        self.who = "editor"
        self._last = time.time()
        self._stop: threading.Event | None = None
        self._think_at = 0.0  # when the last "thinking" progress event was written
        self._think_tokens: int | None = None  # Claude Code's running count for the current stretch of thinking

    def _print(self, msg: str) -> None:
        self._last = time.time()
        if self.echo:
            say(f"{self.who} {mmss(time.time() - self.t0)}", msg)

    def _heartbeat(self, stop: threading.Event) -> None:
        while not stop.wait(5):
            if time.time() - self._last >= HEARTBEAT_S:
                size = f", about {self._think_tokens:,} tokens so far" if self._think_tokens else ""
                self._print(f"still working… nothing new for {mmss(time.time() - self._last)} "
                            f"({self.who} is {'thinking' + size if self._think_tokens else 'probably thinking'})")

    def emit(self, kind: str, **data: Any) -> None:
        if kind == "round_start":
            self.t0 = time.time()
            self.who = NAMES.get(str(data.get("backend")), str(data.get("backend") or "editor"))
            if self.echo and self._stop is None:
                self._stop = threading.Event()
                threading.Thread(target=self._heartbeat, args=(self._stop,), daemon=True).start()
        line = readable(kind, data, self.who)
        if line:
            self._print(line)
        if kind == "round_end" and self._stop is not None:
            self._stop.set()
            self._stop = None
        if self.path is None:
            return
        rec = {"t": round(time.time(), 3), "dt": round(time.time() - self.t0, 3), "kind": kind, **data}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass  # the UI is a convenience; never let it affect a round

    def editor_event(self, ev: dict[str, Any], backend: str) -> None:
        """Forward the readable parts of an editor CLI event (Codex `exec --json` or Claude Code stream-json)."""
        if not isinstance(ev, dict):
            return
        if ev.get("type") == "system" and ev.get("subtype") == "thinking_tokens":  # Claude Code, while it thinks
            self._think_tokens = int(ev.get("estimated_tokens") or 0)
            if time.time() - self._think_at >= THINKING_EVERY_S:  # throttled: keeps the round "live" in the app
                self._think_at = time.time()
                self.emit("thinking", tokens=self._think_tokens)
            return
        if ev.get("type") == "assistant":
            self._think_tokens = None  # a new message or tool call ends the stretch
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            tools = ev.get("tools") or []
            self._print(f"session started: model {ev.get('model')}, {len(tools)} tools "
                        f"({'only our workspace tools' if all(str(t).startswith('mcp__wsp__') for t in tools) else 'UNEXPECTED: ' + ', '.join(map(str, tools))}), "
                        f"MCP servers: {', '.join(str(m.get('name')) for m in ev.get('mcp_servers') or [] if isinstance(m, dict))}")
        for kind, data in summarize_event(ev, backend):
            self.emit(kind, **data)


def find_rate_limits(obj: Any, depth: int = 0) -> dict[str, Any] | None:
    """The first ``rate_limit*`` object anywhere in an event (shapes differ between CLIs and versions)."""
    if depth > 6:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "rate_limit" in str(k).lower() and isinstance(v, dict) and v:
                return v
        for v in obj.values():
            hit = find_rate_limits(v, depth + 1)
            if hit:
                return hit
    elif isinstance(obj, list):
        for v in obj[:50]:
            hit = find_rate_limits(v, depth + 1)
            if hit:
                return hit
    return None


def summarize_event(ev: dict[str, Any], backend: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    t = str(ev.get("type", ""))
    if backend == "codex":
        item = ev.get("item") if isinstance(ev.get("item"), dict) else None
        if t == "item.completed" and item:
            kind = item.get("type") or item.get("item_type")
            if kind == "agent_message":
                out.append(("message", {"text": _clip(item.get("text"))}))
            elif kind == "reasoning":
                out.append(("reasoning", {"text": _clip(item.get("text") or item.get("summary"))}))
            elif kind == "error":
                out.append(("editor_error", {"text": _clip(item.get("message"))}))
        elif t == "turn.completed":
            out.append(("usage", {"usage": ev.get("usage") or {}}))
        elif t == "turn.failed":
            out.append(("editor_error", {"text": _clip((ev.get("error") or {}).get("message") or ev.get("error"))}))
        elif t == "error":
            out.append(("editor_error", {"text": _clip(ev.get("message"))}))
    elif backend == "claude_code":
        if t == "assistant":
            for block in (ev.get("message") or {}).get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and str(block.get("text", "")).strip():
                    out.append(("message", {"text": _clip(block.get("text"))}))
                elif block.get("type") == "thinking" and str(block.get("thinking", "")).strip():
                    out.append(("reasoning", {"text": _clip(block.get("thinking"))}))
        elif t == "result":
            out.append(("usage", {"usage": ev.get("usage") or {}, "usd": ev.get("total_cost_usd")}))
    limits = find_rate_limits(ev)
    if limits:
        out.append(("limits", {"backend": backend, "limits": limits}))
    return out
