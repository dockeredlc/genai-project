"""Claude as the weight editor: a manual, append-only tool-use loop with full archival.

Why a manual loop rather than the SDK tool runner: the experiment needs
(i) hard, per-round budget enforcement and immediate termination once the last
submission is used; (ii) a byte-exact, replayable archive of every request and
response, including token usage and latency per turn; and (iii) a frozen
protocol with no beta-helper dependency. The loop is append-only: it never edits
earlier messages, and thinking blocks are passed back unchanged.

Request shape (claude-opus-5-5): adaptive thinking (always on for this model)
with summarized display so the editor's reasoning is archived. Effort is set
explicitly. Streaming, with every tool input validated by the workspace before
execution. Eager tool-input streaming is optional (``editor.eager_input_streaming``)
and off by default: tool inputs here are small, and its client-side JSON-retry
path would lose the usage record of the failed attempt. Prompt caching covers the
frozen system prompt and the growing conversation.

Refusal fallback (``editor.fallbacks``, server-side, on by default): after a
mid-output fallback, thinking/tool_use blocks before the last ``fallback`` block
are omitted when echoing, the ``fallback`` block stays in place, and only tool
calls after it are executed. Usage is summed over ``usage.iterations`` (the
per-attempt billing record). Turns served by a fallback model are flagged so
analysis can exclude them.

Failures: transient API errors (429, 5xx, 529 overloaded, connection/timeouts)
are retried with exponential backoff on top of the SDK's own retries. Any API
failure that survives them raises :class:`EditorAPIError`, so the run stops
and can resume from its pre-round checkpoint. A round never proceeds with a pool
that was truncated by infrastructure problems.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils import write_json
from .prompts import prompt_fingerprint, render_round_brief, render_system_prompt

if TYPE_CHECKING:
    from ..config import Config
    from .workspace import EditorWorkspace

FALLBACK_BETA = "server-side-fallback-2026-07-01"
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
# USD per MTok (input, output, cache write 5m, cache read) for models a fallback may serve.
# The configured editor model is priced from EditorConfig; these only price fallback attempts.
FALLBACK_PRICES = {
    "claude-opus-5": (5.0, 25.0, 6.25, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 6.25, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 2.50, 0.10),
    "claude-sonnet-5": (2.0, 10.0, 2.50, 0.20),
}
NUDGE = (
    "Please continue with the tools: submit candidate patches with submit_candidate, "
    "or call finish_round if you do not want to propose (more) edits."
)


class EditorAPIError(RuntimeError):
    pass


def _to_plain(obj: Any) -> Any:
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_retryable(e: Exception) -> bool:
    if getattr(e, "status_code", None) in RETRYABLE_STATUS:
        return True
    try:
        import anthropic

        return isinstance(e, anthropic.APIConnectionError)  # includes APITimeoutError
    except Exception:  # noqa: BLE001
        return False


def split_fallback(content: list[Any]) -> tuple[list[Any], list[Any]]:
    """(blocks to echo back, blocks produced by the serving model) per the fallback contract."""
    marks = [i for i, b in enumerate(content) if _get(b, "type") == "fallback"]
    if not marks:
        return list(content), list(content)
    k = marks[-1]
    echo = [b for i, b in enumerate(content) if i >= k or _get(b, "type") == "text"]
    return echo, list(content[k + 1 :])


class ClaudeEditor:
    backend = "claude"

    def __init__(self, cfg: "Config", client: Any | None = None):
        self.cfg = cfg
        self.ecfg = cfg.editor
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=self.ecfg.request_timeout_s, max_retries=self.ecfg.max_retries)
        self.client = client
        self.json_retries = 0
        self.api_retries_used = 0

    def preflight(self) -> dict[str, Any]:
        """Zero-token check that credentials work and the frozen model is available.

        Runs before any training, so a missing key fails in seconds rather than at
        step 500 of a run.
        """
        try:
            m = self.client.models.retrieve(self.ecfg.model)
        except Exception as e:  # noqa: BLE001 - re-raised with an actionable message
            raise EditorAPIError(
                f"Claude editor preflight failed for model {self.ecfg.model!r} ({type(e).__name__}: {e}). "
                "Set ANTHROPIC_API_KEY (or run `ant auth login`), or use --set editor.backend=scripted for an offline check."
            ) from e
        return {"model": getattr(m, "id", self.ecfg.model), "max_input_tokens": getattr(m, "max_input_tokens", None)}

    # ------------------------------------------------------------------ request
    def _params(self, system_text: str, tools: list[dict[str, Any]], messages: list[Any]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.ecfg.model,
            "max_tokens": self.ecfg.max_tokens,
            "system": [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
            "tools": tools,
            "messages": messages,
            "thinking": {"type": "adaptive", "display": self.ecfg.thinking_display},
            "output_config": {"effort": self.ecfg.effort},
            "cache_control": {"type": "ephemeral"},  # automatic caching of the growing prefix
        }
        if self.ecfg.fallbacks:
            params["fallbacks"] = self.ecfg.fallbacks
            params["betas"] = [FALLBACK_BETA]
        return params

    def _call(self, params: dict[str, Any]) -> Any:
        json_failures = 0
        attempt = 0
        while True:
            try:
                with self.client.beta.messages.stream(**params) as stream:
                    return stream.get_final_message()
            except ValueError as e:  # only with eager tool-input streaming: unparseable JSON
                json_failures += 1
                self.json_retries += 1  # that attempt's usage is not recoverable; counted instead
                if json_failures >= 3:
                    raise EditorAPIError(f"tool-input JSON could not be parsed after 3 attempts: {e}") from e
            except Exception as e:  # noqa: BLE001 - classified below; non-retryable errors re-raise
                if not _is_retryable(e) or attempt >= self.ecfg.api_retries:
                    raise EditorAPIError(f"{type(e).__name__}: {e}") from e
                delay = min(self.ecfg.api_backoff_s * (2**attempt), 900.0) * (0.75 + 0.5 * random.random())
                attempt += 1
                self.api_retries_used += 1
                time.sleep(delay)

    def _price(self, model: str | None) -> tuple[tuple[float, float, float, float], bool]:
        e = self.ecfg
        if model is None or model == e.model:
            return (e.price_input, e.price_output, e.price_cache_write, e.price_cache_read), True
        if model in FALLBACK_PRICES:
            return FALLBACK_PRICES[model], True
        return (e.price_input, e.price_output, e.price_cache_write, e.price_cache_read), False

    def _usage(self, msg: Any) -> dict[str, Any]:
        """Token usage and USD for one response, summed over every attempt in ``usage.iterations``."""
        u = _get(msg, "usage")
        iterations = list(_get(u, "iterations", None) or [])
        served = _get(msg, "model", None)
        parts = iterations if iterations else [u]
        tot = {"input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0}
        usd = 0.0
        exact = True
        for part in parts:
            inp = int(_get(part, "input_tokens", 0) or 0)
            out = int(_get(part, "output_tokens", 0) or 0)
            cw = int(_get(part, "cache_creation_input_tokens", 0) or 0)
            cr = int(_get(part, "cache_read_input_tokens", 0) or 0)
            kind = _get(part, "type", "message")
            model = _get(part, "model", None) or (served if kind == "fallback_message" else self.ecfg.model)
            (pi, po, pw, pr), known = self._price(model)
            exact = exact and known
            usd += (inp * pi + out * po + cw * pw + cr * pr) / 1e6
            tot["input_tokens"] += inp
            tot["output_tokens"] += out
            tot["cache_write_tokens"] += cw
            tot["cache_read_tokens"] += cr
        fallback = any(_get(it, "type", "") == "fallback_message" for it in iterations) or any(
            _get(b, "type", "") == "fallback" for b in (_get(msg, "content", []) or [])
        )
        return {
            **tot,
            "usd": usd,
            "usd_exact": exact,
            "attempts": len(parts),
            "served_by_fallback": bool(fallback),
            "model": served,
        }

    # ------------------------------------------------------------------ loop
    def run_round(self, ws: "EditorWorkspace", archive_dir: Path | None) -> dict[str, Any]:
        system_text = render_system_prompt(ws)
        self.json_retries = 0
        self.api_retries_used = 0
        if self.ecfg.eager_input_streaming:
            tools = [{**spec, "eager_input_streaming": True} for spec in ws.specs]
        else:
            tools = [dict(spec) for spec in ws.specs]
        fingerprint = prompt_fingerprint(system_text, ws.specs)
        messages: list[Any] = [{"role": "user", "content": render_round_brief(ws)}]
        turns: list[dict[str, Any]] = []
        totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_write_tokens": 0,
            "cache_read_tokens": 0,
            "usd": 0.0,
            "api_latency_seconds": 0.0,
            "turns": 0,
            "fallback_turns": 0,
            "usd_exact": True,
        }
        stop = "max_turns"
        nudges = 0
        error: str | None = None
        try:
            for _ in range(self.ecfg.max_turns):
                t0 = time.perf_counter()
                msg = self._call(self._params(system_text, tools, messages))
                latency = time.perf_counter() - t0
                usage = self._usage(msg)
                for k in ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens", "usd"):
                    totals[k] += usage[k]
                totals["api_latency_seconds"] += latency
                totals["turns"] += 1
                totals["fallback_turns"] += int(usage["served_by_fallback"])
                totals["usd_exact"] = totals["usd_exact"] and usage["usd_exact"]
                content = list(_get(msg, "content", []) or [])
                echo, live = split_fallback(content)
                stop_reason = _get(msg, "stop_reason")
                turns.append(
                    {
                        "latency_s": round(latency, 3),
                        "stop_reason": stop_reason,
                        "usage": usage,
                        "request_id": getattr(msg, "_request_id", None),
                        "response": _to_plain(msg),
                    }
                )
                messages.append({"role": "assistant", "content": echo})
                if ws.live is not None:  # editor UI side channel (same event shape as Claude Code's stream-json)
                    plain = turns[-1]["response"] if isinstance(turns[-1]["response"], dict) else {}
                    ws.live.editor_event({"type": "assistant", "message": {"content": plain.get("content") or []}},
                                         "claude_code")
                    ws.live.emit("usage", usage={k: usage[k] for k in ("input_tokens", "output_tokens",
                                                                        "cache_read_tokens", "cache_write_tokens")},
                                 usd=usage["usd"])

                if stop_reason == "refusal":
                    stop = "refusal"
                    break
                # only the serving model's tool calls run; a declined partial's calls never do
                tool_uses = [b for b in live if _get(b, "type") == "tool_use"]
                if stop_reason == "max_tokens" and tool_uses:
                    # a truncated tool input may still parse; never execute it
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": _get(tu, "id"),
                                    "is_error": True,
                                    "content": json.dumps({"error": "output hit max_tokens; this call may be truncated. Retry it more concisely."}),
                                }
                                for tu in tool_uses
                            ],
                        }
                    )
                    continue
                if stop_reason == "pause_turn":
                    continue
                if not tool_uses:
                    if ws.done:
                        stop = "done"
                        break
                    if nudges < self.ecfg.max_nudges:
                        nudges += 1
                        messages.append({"role": "user", "content": NUDGE})
                        continue
                    stop = "ended_without_finish"
                    break
                results = []
                for tu in tool_uses:
                    tool_input = _get(tu, "input")
                    result, is_error = ws.call(_get(tu, "name"), tool_input if isinstance(tool_input, dict) else None)
                    block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": _get(tu, "id"),
                        "content": json.dumps(result, default=str),
                    }
                    if is_error:
                        block["is_error"] = True
                    results.append(block)
                messages.append({"role": "user", "content": results})
                if ws.done:
                    stop = "done"
                    break
        except Exception as e:  # noqa: BLE001 - archive whatever happened, then surface it
            error = f"{type(e).__name__}: {e}"
            stop = "api_error"
        totals["json_retries"] = self.json_retries
        totals["api_retries"] = self.api_retries_used

        meta = {
            "backend": "claude",
            "model": self.ecfg.model,
            "effort": self.ecfg.effort,
            "max_tokens": self.ecfg.max_tokens,
            "thinking_display": self.ecfg.thinking_display,
            "fallbacks": self.ecfg.fallbacks,
            "eager_input_streaming": self.ecfg.eager_input_streaming,
            "sdk_version": _sdk_version(),
            **fingerprint,
            "stop": stop,
            "error": error,
            "totals": totals,
        }
        if archive_dir is not None:
            write_json(
                Path(archive_dir) / "editor_transcript.json",
                {"meta": meta, "system": system_text, "tools": tools, "messages": _to_plain(messages), "turns": turns},
            )
        if stop == "api_error":
            # never continue with a pool truncated by an infrastructure failure: the run stops
            # here and resumes from its pre-round checkpoint (the transcript above is kept)
            raise EditorAPIError(error or "editor failed")
        return {"stop": stop, "cost": totals, "meta": meta}


def _sdk_version() -> str | None:
    try:
        import anthropic

        return anthropic.__version__
    except Exception:  # noqa: BLE001
        return None
