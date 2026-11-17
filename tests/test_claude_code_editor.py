"""The claude_code backend end to end, with a fake `claude` CLI that behaves like Claude
Code: it launches the MCP server from --mcp-config, talks MCP to it, and prints a
stream-json event log. Exercises the socket server, the stdio MCP proxy and parsing."""

import json
import os
import stat
import sys
import textwrap

import pytest

from tawsp.editor.claude import EditorAPIError
from tawsp.editor.claude_code import ClaudeCodeEditor
from tawsp.editor.workspace import EditorWorkspace
from tawsp.proposers import RoundContext
from tawsp.trainer import Trainer

FAKE = textwrap.dedent(
    """
    import json, os, subprocess, sys
    argv = sys.argv[1:]
    if "--version" in argv:
        print("9.9.9 (Fake Claude Code)")
        sys.exit(0)
    if argv[:2] == ["auth", "status"]:
        print(json.dumps({"loggedIn": os.environ.get("FAKE_LOGGED_IN", "1") == "1"}))
        sys.exit(0)
    cfg = json.load(open(argv[argv.index("--mcp-config") + 1]))["mcpServers"]["wsp"]
    model = argv[argv.index("--model") + 1]
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and "--system-prompt" in argv
    mode = os.environ.get("FAKE_MODE", "ok")
    p = subprocess.Popen([cfg["command"], *cfg["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         env={**os.environ, **cfg["env"]}, text=True)
    n = 0
    def rpc(method, params=None):
        global n
        n += 1
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params or {}}) + "\\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())
    def emit(ev):
        print(json.dumps(ev), flush=True)
    assert rpc("initialize", {"protocolVersion": "2025-06-18"})["result"]["serverInfo"]["name"] == "tawsp-workspace"
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\\n"); p.stdin.flush()
    names = [t["name"] for t in rpc("tools/list")["result"]["tools"]]
    tools = ["mcp__wsp__" + x for x in names] + ["ListMcpResourcesTool"] + (["Bash"] if mode == "extra_tool" else [])
    emit({"type": "system", "subtype": "init", "model": model, "tools": tools, "mcp_servers": [{"name": "wsp", "status": "connected"}],
          "has_api_key": "ANTHROPIC_API_KEY" in os.environ})
    if mode == "fail":
        emit({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "usage limit reached"})
        sys.exit(1)
    r1 = rpc("tools/call", {"name": "list_matrices", "arguments": {}})["result"]
    emit({"type": "user", "tool_result": r1})
    r2 = rpc("tools/call", {"name": "finish_round", "arguments": {"note": "fake"}})["result"]
    emit({"type": "user", "tool_result": r2})
    emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": 3, "total_cost_usd": 0.12,
          "duration_api_ms": 1500, "result": "done", "modelUsage": {model: {}},
          "usage": {"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 20}})
    """
)


@pytest.fixture
def fake_cli(tmp_path):
    path = tmp_path / "fake_claude"
    path.write_text(f"#!{sys.executable}\n" + FAKE)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.fixture
def ctx(cfg, corpus, tmp_path):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(10)
    return RoundContext(tr, cfg, tr.step, 0, 3, 5, [], tmp_path, tag="t")


def _editor(cfg, fake_cli):
    cfg.editor.backend = "claude_code"
    cfg.editor.claude_code_bin = fake_cli
    return ClaudeCodeEditor(cfg)


def test_round_runs_through_mcp_and_is_isolated(ctx, cfg, fake_cli, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    ws = EditorWorkspace(ctx)
    out = _editor(cfg, fake_cli).run_round(ws, tmp_path)
    assert out["stop"] == "done" and ws.done
    assert [c["tool"] for c in ws.calls] == ["list_matrices", "finish_round"]
    assert out["cost"]["input_tokens"] == 100 and out["cost"]["cache_read_tokens"] == 20
    assert out["cost"]["usd"] == 0.0 and out["cost"]["usd_api_equivalent"] == pytest.approx(0.12)
    tr = json.loads((tmp_path / "editor_transcript.json").read_text())
    init = next(e for e in tr["events"] if e.get("subtype") == "init")
    assert init["has_api_key"] is False  # the subscription is used, never the API key
    assert "mcp__wsp__finish_round" in tr["brief"]
    assert tr["meta"]["backend"] == "claude_code" and tr["meta"]["stop"] == "done"


def test_extra_tools_fail_closed(ctx, cfg, fake_cli, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "extra_tool")
    with pytest.raises(EditorAPIError, match="isolation"):
        _editor(cfg, fake_cli).run_round(EditorWorkspace(ctx), tmp_path)
    assert json.loads((tmp_path / "editor_transcript.json").read_text())["meta"]["stop"] == "isolation_error"


def test_session_failure_stops_the_run(ctx, cfg, fake_cli, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fail")
    with pytest.raises(EditorAPIError, match="usage limit"):
        _editor(cfg, fake_cli).run_round(EditorWorkspace(ctx), tmp_path)


def test_backend_is_an_llm_condition(cfg, fake_cli):
    from tawsp.proposers import EditorProposer

    cfg.editor.claude_code_bin = fake_cli
    prop = EditorProposer("claude_code", cfg)  # preflight runs `<bin> --version`
    assert prop.is_llm and prop.name == "llm"


def test_preflight_catches_a_logged_out_cli(cfg, fake_cli, monkeypatch):
    monkeypatch.setenv("FAKE_LOGGED_IN", "0")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    with pytest.raises(EditorAPIError, match="claude auth login"):
        _editor(cfg, fake_cli).preflight()


def test_operational_fields_do_not_change_the_recipe_hash(cfg):
    h = cfg.hash()
    cfg.editor.claude_code_bin, cfg.editor.claude_code_timeout_s = "/elsewhere/claude", 10.0
    assert cfg.hash() == h
