"""Editor UI: live log, server endpoints, editor switching rules."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tawsp.editor.live import LiveLog, find_rate_limits, summarize_event
from tawsp.ui.server import Handler, State, _patch_editor_block

CFG = """{
  "_note": "kept as written",
  "train": {"total_steps": 200, "eval_every": 50},
  "editor": {
    "backend": "codex", "model": "gpt-6.2-sol", "effort": "high",
    "codex_extra_args": []
  }
}
"""


def test_live_log_never_raises_and_appends(tmp_path: Path) -> None:
    LiveLog(None).emit("tool", tool="x")  # no archive: a no-op
    log = LiveLog(tmp_path / "r" / "live.jsonl")
    log.emit("round_start", backend="codex")
    log.editor_event({"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}}, "codex")
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "r" / "live.jsonl").read_text().splitlines()]
    assert kinds == ["round_start", "message"]


def test_event_summaries_and_rate_limits() -> None:
    ev = {"type": "turn.completed", "usage": {"input_tokens": 5}, "rate_limits": {"primary": {"used_percent": 40}}}
    kinds = [k for k, _ in summarize_event(ev, "codex")]
    assert kinds == ["usage", "limits"]
    cc = {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "x"}]}}
    assert [k for k, _ in summarize_event(cc, "claude_code")] == ["reasoning", "message"]
    assert find_rate_limits({"a": [{"rate_limit_info": {"status": "allowed"}}]}) == {"status": "allowed"}
    assert find_rate_limits({"a": 1}) is None


def test_editor_switch_keeps_formatting_and_respects_freeze(tmp_path: Path) -> None:
    out = _patch_editor_block(CFG, {"backend": "claude_code", "model": "claude-opus-5-5", "effort": "high"})
    assert out.replace("claude_code", "codex").replace("claude-opus-5-5", "gpt-6.2-sol") == CFG
    cfg, prot = tmp_path / "c.json", tmp_path / "frozen.json"
    cfg.write_text(CFG)
    st = State(tmp_path, cfg, prot)
    with pytest.raises(ValueError):  # a GPT model on the Claude editor
        st.set_editor({"backend": "claude_code", "model": "gpt-6.2-sol", "effort": "high"})
    assert st.set_editor({"backend": "claude_code", "model": "claude-opus-5-5", "effort": "max"})["backend"] == "claude_code"
    prot.write_text("{}")
    with pytest.raises(PermissionError):
        st.set_editor({"backend": "codex", "model": "gpt-6.2-sol", "effort": "high"})


def test_server_endpoints(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    rd = runs / "study" / "cond" / "seed_201" / "rounds" / "step_1000"
    log = LiveLog(rd / "live.jsonl")
    log.emit("round_start", backend="codex", budgets={"inspection_calls_left": 20})
    log.emit("tool", tool="list_matrices", is_error=False, budget_after={"inspection_calls_left": 19})
    log.emit("limits", backend="codex", limits={"primary": {"used_percent": 10}})
    cfg = tmp_path / "c.json"
    cfg.write_text(CFG)
    st = State(runs, cfg, tmp_path / "frozen.json")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (Handler,), {"state": st}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        state = json.load(urllib.request.urlopen(base + "/api/state"))
        assert [r["id"] for r in state["rounds"]] == ["study/cond/seed_201/rounds/step_1000"]
        assert state["rounds"][0]["status"] == "live" and state["usage"]["limits"]["limits"]["primary"]["used_percent"] == 10
        rnd = json.load(urllib.request.urlopen(base + "/api/round?id=study/cond/seed_201/rounds/step_1000"))
        assert [e["kind"] for e in rnd["events"]] == ["round_start", "tool", "limits"]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/round?id=../../")
        assert e.value.code == 403
        req = urllib.request.Request(base + "/api/editor", data=b'{"backend": "claude_code", "model": "claude-opus-5-5"}',
                                     headers={"Content-Type": "application/json", "Origin": "http://elsewhere.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403 and '"codex"' in cfg.read_text()
        assert b"TA-WSP Editor" in urllib.request.urlopen(base + "/").read()
    finally:
        httpd.shutdown()


# ------------------------------------------------------------------------------------------------- the plan
def _plan_repo(tmp_path: Path, spec=None):
    from tawsp.ui.plan import Plan

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "wt2_main.json").write_text(
        '{\n  "optim": {"lr": 1.6e-3, "weight_decay": 0.01},\n  "editor": {\n    "backend": "codex", "model": "gpt-6.2-sol", "effort": "high"\n  },\n'
        '  "study": {"name": "wt2_main", "eval_seeds": [1, 2]}\n}\n')
    (tmp_path / "runs").mkdir()
    return Plan(tmp_path, tmp_path / "runs", tmp_path / "configs" / "wt2_main.json", Path("protocol/frozen_protocol.json"),
                spec=spec, docker_checks=False)


def _wait(plan, jid: str, timeout: float = 20.0) -> dict:
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        job = plan.jobs.get(jid)["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_plan_snapshot_on_an_empty_repo(tmp_path: Path) -> None:
    plan = _plan_repo(tmp_path)
    snap = plan.snapshot()
    st = {k: v["status"] for k, v in snap["steps"].items()}
    assert st["lr"] == "ready" and st["decide"] == "todo"
    assert st["core_a"] == st["core_gpt"] == st["core_b"] == "blocked" and st["test_eval"] == "blocked"
    assert snap["frozen"] is False and snap["core"]["seeds"] == [1, 2]
    assert len(snap["core"]["grid"]) == 8 * 2 and len(snap["core"]["pools"]) == 4 * 2


def test_plan_jobs_run_fail_and_stop(tmp_path: Path) -> None:
    spec = {"echo": {"title": "Echo", "argv": ["bash", "-c", "echo hello; exit 3"]},
            "sleep": {"title": "Sleep", "argv": ["bash", "-c", "sleep 30"]}}
    plan = _plan_repo(tmp_path, spec)
    job = _wait(plan, plan.jobs.start("echo")["id"])
    assert job["status"] == "failed" and job["returncode"] == 3
    log = plan.jobs.get(job["id"])["log"]
    assert "hello" in log and "[ui] exit code 3" in log
    with pytest.raises(ValueError):
        plan.jobs.start("rm")
    sl = plan.jobs.start("sleep")
    with pytest.raises(RuntimeError):  # one job at a time
        plan.jobs.start("echo")
    assert plan.jobs.cancel(sl["id"])["status"] == "cancelled"
    assert plan.snapshot()["running"] == []


def test_plan_decisions_and_manual_steps(tmp_path: Path) -> None:
    plan = _plan_repo(tmp_path)
    with pytest.raises(ValueError):
        plan.save_decisions({"lr": "1e-2", "movement_example": "none"})
    prog = plan.save_decisions({"lr": "3.2e-3", "movement_example": "both", "note": "pilot rule"})
    cfg = json.loads((tmp_path / "configs" / "wt2_main.json").read_text())
    assert cfg["optim"]["lr"] == 3.2e-3 and cfg["editor"]["movement_example"] == "both"
    assert '"lr": 3.2e-3' in (tmp_path / "configs" / "wt2_main.json").read_text()  # hand formatting kept
    assert prog["decisions"]["lr"] == "3.2e-3" and prog["decisions"]["editor"]["model"] == "gpt-6.2-sol"
    assert "movement example 'both'" in plan.freeze_notes()
    assert plan.set_manual("poster", True)["manual"]["poster"]["done"] is True
    with pytest.raises(ValueError):
        plan.set_manual("lr", True)
    (tmp_path / "protocol").mkdir()
    (tmp_path / "protocol" / "frozen_protocol.json").write_text("{}")
    with pytest.raises(PermissionError):
        plan.save_decisions({"lr": "1.6e-3", "movement_example": "continue"})
    assert plan.snapshot()["steps"]["core_a"]["status"] == "ready"


def test_plan_http_guards(tmp_path: Path) -> None:
    plan = _plan_repo(tmp_path, {"echo": {"title": "Echo", "argv": ["bash", "-c", "echo hi"]}})
    st = State(tmp_path / "runs", tmp_path / "configs" / "wt2_main.json", tmp_path / "protocol" / "frozen_protocol.json")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (Handler,), {"state": st, "plan": plan}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(path: str, body: dict, header: bool = True) -> tuple[int, dict]:
        h = {"Content-Type": "application/json", **({"X-TAWSP": "1"} if header else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=h)) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    try:
        assert post("/api/job", {"step": "echo"}, header=False)[0] == 403  # not from the page
        assert post("/api/job", {"step": "core"})[0] == 409  # evaluation seeds stay closed before the freeze
        assert post("/api/job", {"step": "freeze"})[0] == 400  # needs an explicit confirmation
        code, job = post("/api/job", {"step": "echo"})
        assert code == 200 and _wait(plan, job["id"])["status"] == "done"
        assert "steps" in json.load(urllib.request.urlopen(base + "/api/plan"))
    finally:
        httpd.shutdown()
