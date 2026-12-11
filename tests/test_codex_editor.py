"""The codex backend end to end, with a fake `docker` CLI. In round mode the fake behaves like `codex exec
--json` inside the editor container: it reads the prompt from stdin, launches the real mcp_proxy.py with the
TAWSP_WS_* variables, talks MCP to it (over TCP to the training process) and prints a JSONL event log."""

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from tawsp.config import Config
from tawsp.editor.claude import EditorAPIError
from tawsp.editor.codex import DISABLED_FEATURES, CodexEditor, build_sha256, check_event, dockerfile_codex_version
from tawsp.editor.workspace import EditorWorkspace
from tawsp.patches import current_weights
from tawsp.proposers import RoundContext
from tawsp.trainer import Trainer

PROXY = Path(__file__).resolve().parents[1] / "src" / "tawsp" / "editor" / "mcp_proxy.py"

FAKE = textwrap.dedent(
    """
    import json, os, signal, subprocess, sys, time
    argv = sys.argv[1:]
    mode = os.environ.get("FAKE_MODE", "ok")
    with open(os.environ["FAKE_DOCKER_LOG"], "a") as f:
        f.write(json.dumps(argv) + "\\n")
    cmd = argv[0] if argv else ""
    if cmd == "version":
        print("28.5.1"); sys.exit(0)
    if cmd == "image" and argv[1] == "inspect":
        fmt = argv[argv.index("--format") + 1]
        print(json.dumps({"tawsp.build_sha256": os.environ["FAKE_BUILD_SHA"]}) if "Labels" in fmt else "sha256:fakeimage")
        sys.exit(0)
    if cmd == "stop":
        try:
            os.kill(int(open(os.environ["FAKE_PIDFILE"]).read()), signal.SIGTERM)
        except (OSError, ValueError):
            pass
        sys.exit(0)
    if cmd == "rm":
        sys.exit(0)
    if "round" not in argv:
        if argv[-2:] == ["login", "status"]:
            ok = os.environ.get("FAKE_LOGGED_IN", "1") == "1"
            print("Logged in using ChatGPT" if ok else "Not logged in"); sys.exit(0 if ok else 1)
        if argv[-1] == "--version":
            print("codex-cli 0.171.0"); sys.exit(0)
        sys.exit(0)
    open(os.environ["FAKE_PIDFILE"], "w").write(str(os.getpid()))
    args = argv[argv.index("round") + 1:]
    token = os.environ["TAWSP_WS_TOKEN"]
    assert token not in " ".join(argv), "the token must not be on the command line"
    assert "--ignore-user-config" in args and "--json" in args and "--ephemeral" in args
    disabled = [args[i + 1] for i, a in enumerate(args) if a == "--disable"]
    assert "shell_tool" in disabled and "web_search_request" in disabled
    prompt = sys.stdin.read()
    assert "<editor_instructions>" in prompt and "finish_round" in prompt
    def emit(ev):
        print(json.dumps(ev), flush=True)
    emit({"type": "thread.started", "thread_id": "th_fake"})
    emit({"type": "turn.started"})
    if mode == "fail":
        emit({"type": "turn.failed", "error": {"message": "You've hit your usage limit."}}); sys.exit(1)
    if mode == "nomcp":
        emit({"type": "item.completed", "item": {"id": "m0", "type": "agent_message", "text": "no tools?"}})
        emit({"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5}})
        sys.exit(0)
    p = subprocess.Popen([sys.executable, os.environ["FAKE_PROXY"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    n = 0
    def rpc(method, params=None):
        global n
        n += 1
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params or {}}) + "\\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())
    assert rpc("initialize", {"protocolVersion": "2025-06-18"})["result"]["serverInfo"]["name"] == "tawsp-workspace"
    ann = {t["name"]: t.get("annotations", {}) for t in rpc("tools/list")["result"]["tools"]}
    assert ann["list_matrices"]["readOnlyHint"] is True and ann["submit_candidate"]["readOnlyHint"] is False
    if mode == "shell":
        emit({"type": "item.started", "item": {"id": "c1", "type": "command_execution", "command": "ls /", "status": "in_progress"}})
        time.sleep(60)  # the harness must stop the container
        sys.exit(0)
    for name, a in (("list_matrices", {}), ("get_movement", {}), ("finish_round", {"note": "fake"})):
        r = rpc("tools/call", {"name": name, "arguments": a})["result"]
        emit({"type": "item.completed", "item": {"id": "t_" + name, "type": "mcp_tool_call", "server": "wsp", "tool": name,
                                                 "arguments": a, "status": "completed", "result": r}})
    emit({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "done"}})
    emit({"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 200,
                                              "reasoning_output_tokens": 50}})
    """
)


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    path = tmp_path / "fake_docker"
    path.write_text(f"#!{sys.executable}\n" + FAKE)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(tmp_path / "docker_calls.jsonl"))
    monkeypatch.setenv("FAKE_PIDFILE", str(tmp_path / "round.pid"))
    monkeypatch.setenv("FAKE_PROXY", str(PROXY))
    monkeypatch.setenv("FAKE_BUILD_SHA", build_sha256())
    return str(path)


@pytest.fixture
def ctx(cfg, corpus, tmp_path):
    tr = Trainer(cfg, corpus, 0, "cpu")
    W0 = current_weights(tr.model)
    tr.run_steps(10)
    return RoundContext(tr, cfg, tr.step, 0, 3, 5, [], tmp_path, tag="t", anchor_step=0, anchor_weights=W0)


def _editor(cfg, fake_docker):
    cfg.editor.backend = "codex"
    cfg.editor.model = "gpt-test"
    cfg.editor.docker_bin = fake_docker
    cfg.editor.codex_bridge_host = "127.0.0.1"  # no host.docker.internal outside Docker
    ed = CodexEditor(cfg)
    ed.preflight()
    return ed


def test_round_runs_through_the_container_bridge(ctx, cfg, fake_docker, tmp_path):
    ws = EditorWorkspace(ctx)
    out = _editor(cfg, fake_docker).run_round(ws, tmp_path)
    assert out["stop"] == "done" and ws.done
    assert [c["tool"] for c in ws.calls] == ["list_matrices", "get_movement", "finish_round"]
    assert out["cost"]["input_tokens"] == 1000 and out["cost"]["cache_read_tokens"] == 400 and out["cost"]["usd"] == 0.0
    tr = json.loads((tmp_path / "editor_transcript.json").read_text())
    meta = tr["meta"]
    assert meta["backend"] == "codex" and meta["codex_version"] == "codex-cli 0.171.0" and meta["image_id"] == "sha256:fakeimage"
    assert meta["bridge"]["list"] == 1 and meta["bridge"]["call"] == 3 and meta["bridge"]["unauthorized"] == 0
    cmd = tr["docker_command"]
    assert "--read-only" in cmd and "--cap-drop" in cmd and "TAWSP_WS_TOKEN" in cmd
    assert cmd[cmd.index("-m") + 1] == "gpt-test"
    assert {f for i, f in enumerate(cmd) if i and cmd[i - 1] == "--disable"} == set(DISABLED_FEATURES)
    assert not any("/Users" in c or "data_cache" in c or "runs" == c for c in cmd)  # nothing from the host is mounted


def test_non_workspace_capability_fails_closed(ctx, cfg, fake_docker, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "shell")
    with pytest.raises(EditorAPIError, match="command_execution"):
        _editor(cfg, fake_docker).run_round(EditorWorkspace(ctx), tmp_path)
    meta = json.loads((tmp_path / "editor_transcript.json").read_text())["meta"]
    assert meta["stop"] == "isolation_error"
    calls = [json.loads(line) for line in Path(os.environ["FAKE_DOCKER_LOG"]).read_text().splitlines()]
    assert any(c[0] == "stop" for c in calls)  # the container was stopped


def test_usage_limit_stops_the_run(ctx, cfg, fake_docker, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "fail")
    with pytest.raises(EditorAPIError, match="usage limit"):
        _editor(cfg, fake_docker).run_round(EditorWorkspace(ctx), tmp_path)


def test_session_without_workspace_tools_fails(ctx, cfg, fake_docker, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "nomcp")
    with pytest.raises(EditorAPIError, match="never listed"):
        _editor(cfg, fake_docker).run_round(EditorWorkspace(ctx), tmp_path)


def test_preflight_catches_stale_image_and_missing_login(cfg, fake_docker, monkeypatch):
    monkeypatch.setenv("FAKE_BUILD_SHA", "0" * 64)
    with pytest.raises(EditorAPIError, match="tawsp codex build"):
        _editor(cfg, fake_docker)
    monkeypatch.setenv("FAKE_BUILD_SHA", build_sha256())
    monkeypatch.setenv("FAKE_LOGGED_IN", "0")
    with pytest.raises(EditorAPIError, match="tawsp codex login"):
        _editor(cfg, fake_docker)


def test_backend_is_an_llm_condition(cfg, fake_docker):
    from tawsp.proposers import EditorProposer

    cfg.editor.docker_bin, cfg.editor.codex_bridge_host = fake_docker, "127.0.0.1"
    prop = EditorProposer("codex", cfg)  # runs the preflight
    assert prop.is_llm and prop.name == "llm"


def test_event_policy():
    ok = {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "wsp", "tool": "list_matrices"}}
    assert check_event(ok, "gpt-x") is None
    assert check_event({"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}}, "gpt-x") is None
    for bad in ("command_execution", "file_change", "web_search", "collab_tool_call"):
        assert "isolation" in check_event({"type": "item.started", "item": {"type": bad}}, "gpt-x")
    other = {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "github", "tool": "x"}}
    assert "github" in check_event(other, "gpt-x")
    assert "model" in check_event({"type": "thread.started", "model": "gpt-other"}, "gpt-x")


def test_image_pin_and_operational_fields(cfg):
    assert dockerfile_codex_version() == "0.171.0"
    assert Config().editor.codex_image.endswith(":" + dockerfile_codex_version())
    assert len(build_sha256()) == 64
    h = cfg.hash()
    cfg.editor.codex_volume, cfg.editor.docker_bin, cfg.editor.codex_timeout_s = "other-volume", "/x/docker", 1.0
    cfg.editor.codex_bridge_bind, cfg.editor.codex_bridge_host = "0.0.0.0", "172.17.0.1"
    assert cfg.hash() == h


def test_new_editor_fields_keep_existing_recipe_hashes():
    """Adding the codex fields must not invalidate the pilot and preview runs: the hash must equal the
    hash of the same config without those fields (i.e. what it was before they existed)."""
    from tawsp.utils import sha256_json

    cfg = Config.load(Path(__file__).resolve().parents[1] / "configs" / "pilot_v1.json")
    d = cfg.to_dict()
    for k in ("codex_image", "codex_extra_args", "codex_volume", "codex_timeout_s", "docker_bin",
              "codex_bridge_bind", "codex_bridge_host", "movement_example", "submissions", "notebook"):
        del d["editor"][k]
    del d["steer"]  # Part 3's section, left out of the hash while steering is off
    for section, key in (("data", "shard_repo"), ("data", "train_shards"), ("data", "eval_tokens"),
                         ("model", "attention"), ("optim", "min_lr_ratio"), ("optim", "fused"),
                         ("train", "precision"), ("train", "compile")):  # Part 4's settings, left out of the hash at their defaults
        del d[section][key]
    for dotted in Config.NON_RECIPE:
        section, _, key = dotted.partition(".")
        d[section].pop(key, None)
    assert sha256_json(d) == cfg.hash()
