"""The Claude editor loop against a fake Anthropic client (no network, no API key)."""

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from tawsp.editor.claude import FALLBACK_BETA, ClaudeEditor
from tawsp.editor.workspace import EditorWorkspace
from tawsp.proposers import RoundContext
from tawsp.trainer import Trainer

SPEC = [{"matrix": "L1.mlp.fc", "B": "-S[0] * U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 0.5}]


@dataclass
class Block:
    type: str
    id: str = ""
    name: str = ""
    input: Any = None
    text: str = ""
    thinking: str = ""

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v not in ("", None)}


@dataclass
class Usage:
    input_tokens: int = 1000
    output_tokens: int = 200
    cache_creation_input_tokens: int = 500
    cache_read_input_tokens: int = 3000
    iterations: list = field(default_factory=list)


@dataclass
class Msg:
    content: list
    stop_reason: str = "tool_use"
    model: str = "claude-opus-5-5"
    usage: Usage = field(default_factory=Usage)

    def to_dict(self):
        return {"content": [b.to_dict() for b in self.content], "stop_reason": self.stop_reason, "model": self.model}


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests: list[dict] = []
        outer = self

        class _Messages:
            def stream(self, **params):
                outer.requests.append({**params, "messages": list(params["messages"])})
                return _Stream(outer.script.pop(0))

        class _Beta:
            messages = _Messages()

        self.beta = _Beta()


def tu(i, name, inp):
    return Block("tool_use", id=f"tu{i}", name=name, input=inp)


@pytest.fixture
def ctx(cfg, corpus, tmp_path):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(10)
    return RoundContext(tr, cfg, tr.step, 0, 3, 5, [], tmp_path, tag="t")


def test_full_round(ctx, cfg, tmp_path):
    script = [
        Msg([Block("thinking", thinking="plan"), tu(1, "list_matrices", {}), tu(2, "get_training_diagnostics", {})]),
        Msg([tu(3, "probe_patch", {"edits": SPEC, "num_batches": 2})]),
        Msg([Block("text", text="submitting"), tu(4, "submit_candidate", {"edits": SPEC, "rationale": "shrink"})]),
        Msg([tu(5, "finish_round", {"note": "done"})]),
    ]
    client = FakeClient(script)
    ws = EditorWorkspace(ctx)
    out = ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert out["stop"] == "done" and len(ws.candidates) == 1
    assert out["cost"]["turns"] == 4 and out["cost"]["input_tokens"] == 4000
    assert out["cost"]["usd"] > 0
    # request shape
    r0 = client.requests[0]
    assert r0["model"] == "claude-opus-5-5" and r0["thinking"]["type"] == "adaptive"
    assert r0["output_config"] == {"effort": cfg.editor.effort}
    assert r0["fallbacks"] == "default" and r0["betas"] == [FALLBACK_BETA]
    assert not any(t.get("eager_input_streaming") for t in r0["tools"])  # opt-in
    assert r0["system"][0]["cache_control"] == {"type": "ephemeral"} and r0["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in r0 and "tool_choice" not in r0
    # append-only history: every request extends the previous one
    for a, b in zip(client.requests, client.requests[1:]):
        assert b["messages"][: len(a["messages"])] == a["messages"]
    # tool results answer every tool_use id in order, in a single user message
    second = client.requests[1]["messages"]
    results = second[-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu1", "tu2"]
    archive = json.loads((tmp_path / "editor_transcript.json").read_text())
    assert archive["meta"]["prompt_version"] and len(archive["turns"]) == 4
    assert archive["meta"]["system_sha256"] and archive["meta"]["tools_sha256"]


def test_refusal_stops(ctx, cfg):
    client = FakeClient([Msg([Block("text", text="no")], stop_reason="refusal")])
    ws = EditorWorkspace(ctx)
    out = ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert out["stop"] == "refusal" and ws.candidates == []


def test_truncated_tool_call_not_executed(ctx, cfg):
    client = FakeClient(
        [
            Msg([tu(1, "submit_candidate", {"edits": SPEC, "rationale": "x"})], stop_reason="max_tokens"),
            Msg([tu(2, "finish_round", {})]),
        ]
    )
    ws = EditorWorkspace(ctx)
    ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert ws.candidates == [] and ws.attempts == []
    err = client.requests[1]["messages"][-1]["content"][0]
    assert err["is_error"] and err["tool_use_id"] == "tu1"


def test_nudge_then_stop(ctx, cfg):
    client = FakeClient([Msg([Block("text", text="hmm")], stop_reason="end_turn"), Msg([Block("text", text="bye")], stop_reason="end_turn")])
    ws = EditorWorkspace(ctx)
    out = ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert out["stop"] == "ended_without_finish" and len(client.requests) == 2
    assert isinstance(client.requests[1]["messages"][-1]["content"], str)


def test_fallback_turn_flagged(ctx, cfg):
    u = Usage(iterations=[{"type": "message"}, {"type": "fallback_message"}])
    client = FakeClient([Msg([tu(1, "finish_round", {})], usage=u)])
    ws = EditorWorkspace(ctx)
    out = ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert out["cost"]["fallback_turns"] == 1


def test_invalid_tool_input_returns_error(ctx, cfg):
    client = FakeClient([Msg([tu(1, "submit_candidate", "not-json")]), Msg([tu(2, "finish_round", {})])])
    ws = EditorWorkspace(ctx)
    ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    res = client.requests[1]["messages"][-1]["content"][0]
    assert res["is_error"] and ws.attempts_left == cfg.edit.max_candidates


def test_preflight_fails_fast_with_clear_message(cfg):
    from tawsp.editor.claude import EditorAPIError

    class _NoAuth:
        class models:
            @staticmethod
            def retrieve(model):
                raise RuntimeError("401 authentication_error")

    with pytest.raises(EditorAPIError, match="ANTHROPIC_API_KEY"):
        ClaudeEditor(cfg, client=_NoAuth()).preflight()

    class _Ok:
        class models:
            @staticmethod
            def retrieve(model):
                return type("M", (), {"id": model, "max_input_tokens": 1_000_000})()

    assert ClaudeEditor(cfg, client=_Ok()).preflight()["model"] == cfg.editor.model


def test_eager_streaming_opt_in(ctx, cfg):
    cfg.editor.eager_input_streaming = True
    client = FakeClient([Msg([tu(1, "finish_round", {})])])
    ClaudeEditor(cfg, client=client).run_round(EditorWorkspace(ctx), ctx.archive_dir)
    assert all(t["eager_input_streaming"] for t in client.requests[0]["tools"])


def test_mid_output_fallback_boundary(ctx, cfg):
    """Declined partial's thinking/tool_use are not echoed or executed; the fallback block stays."""
    content = [
        Block("thinking", thinking="declined reasoning"),
        tu(1, "submit_candidate", {"edits": SPEC, "rationale": "from the declined model"}),
        Block("fallback"),
        Block("text", text="continuing"),
        tu(2, "list_matrices", {}),
    ]
    u = Usage(iterations=[{"type": "message", "input_tokens": 100, "output_tokens": 10},
                          {"type": "fallback_message", "input_tokens": 200, "output_tokens": 20}])
    client = FakeClient([Msg(content, usage=u, model="claude-opus-4-8"), Msg([tu(3, "finish_round", {})])])
    ws = EditorWorkspace(ctx)
    out = ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert ws.attempts == [] and ws.candidates == []  # the declined submission never ran
    echoed = client.requests[1]["messages"][-2]["content"]
    assert [b.type for b in echoed] == ["fallback", "text", "tool_use"]
    assert [r["tool_use_id"] for r in client.requests[1]["messages"][-1]["content"]] == ["tu2"]
    assert out["cost"]["input_tokens"] == 300 + 1000 and out["cost"]["fallback_turns"] == 1


class _Err(Exception):
    def __init__(self, status):
        super().__init__(f"status {status}")
        self.status_code = status


def test_transient_api_errors_are_retried(ctx, cfg):
    cfg.editor.api_backoff_s = 0.0
    client = FakeClient([Msg([tu(1, "finish_round", {})])])
    real = client.beta.messages.stream
    calls = {"n": 0}

    def flaky(**params):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _Err(529)
        return real(**params)

    client.beta.messages.stream = flaky
    out = ClaudeEditor(cfg, client=client).run_round(EditorWorkspace(ctx), ctx.archive_dir)
    assert out["stop"] == "done" and out["cost"]["api_retries"] == 1


def test_api_failure_aborts_round_even_with_candidates(ctx, cfg):
    from tawsp.editor.claude import EditorAPIError

    client = FakeClient([Msg([tu(1, "submit_candidate", {"edits": SPEC, "rationale": "ok"})])])
    real = client.beta.messages.stream
    calls = {"n": 0}

    def then_fail(**params):
        calls["n"] += 1
        if calls["n"] == 2:
            raise _Err(400)  # not retryable
        return real(**params)

    client.beta.messages.stream = then_fail
    ws = EditorWorkspace(ctx)
    with pytest.raises(EditorAPIError):
        ClaudeEditor(cfg, client=client).run_round(ws, ctx.archive_dir)
    assert len(ws.candidates) == 1  # a partial pool is never used: the round fails instead
