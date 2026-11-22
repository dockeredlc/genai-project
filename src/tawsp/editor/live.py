"""Live event stream of an editor round, for the editor UI (`tawsp ui`).

Each round with an archive directory gets ``live.jsonl``: one JSON object per line, appended as things
happen (round start, every workspace tool call, the editor's messages and reasoning, token usage, plan
usage limits when the editor's CLI reports them, round end). It is a read-only side channel: nothing in
training or selection reads it, a write failure never stops a round, and the archived end-of-round files
(workspace_log.json, editor_transcript.json, round.json) remain the record of truth.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

FILENAME = "live.jsonl"
_TEXT_MAX = 4000


def _clip(s: Any, n: int = _TEXT_MAX) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + f"… [{len(s) - n} more characters]"


class LiveLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path is not None else None
        self.t0 = time.time()

    def emit(self, kind: str, **data: Any) -> None:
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
        if self.path is None or not isinstance(ev, dict):
            return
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
