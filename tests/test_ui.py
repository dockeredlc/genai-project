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
        assert b"TA-WSP Editor" in urllib.request.urlopen(base + "/full").read()  # the detailed page (/ is the simple one)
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
    assert cfg["editor"]["submissions"] == "optional" and prog["decisions"]["submissions"] == "optional"
    with pytest.raises(ValueError):
        plan.save_decisions({"lr": "3.2e-3", "movement_example": "both", "submissions": "some"})
    prog = plan.save_decisions({"lr": "3.2e-3", "movement_example": "both", "submissions": "all"})
    cfg = json.loads((tmp_path / "configs" / "wt2_main.json").read_text())
    assert cfg["editor"]["submissions"] == "all" and "suggestions per round 'all'" in plan.freeze_notes()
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


def test_live_progress_for_each_stage(tmp_path: Path) -> None:
    """Every runnable stage reports what it is doing from its files, without crashing on partial data."""
    import time as _t

    plan = _plan_repo(tmp_path)
    runs, logs = tmp_path / "runs", tmp_path / "runs" / "logs" / "ui_jobs"
    logs.mkdir(parents=True)

    def job(key: str, log_text: str = "") -> dict:
        log = logs / f"{key}.log"
        log.write_text(log_text)
        return {"id": key, "key": key, "title": key, "status": "running", "started": _t.time() - 60, "log": str(log)}

    def metrics(d: Path, steps: list[int]) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "sel_nll": 6.0, "wall_seconds": 0.2 * s + 2}) + "\n" for s in steps))

    metrics(runs / "wt2_main__pilot_lr0.0032" / "adamw" / "seed_101", [0, 250, 500])
    lr = plan.live(job("lr"))
    assert lr["items"][0]["state"] == "running" and 0 < lr["fraction"] < 1 and lr["eta_s"] > 0 and "update 500" in lr["now"]
    metrics(runs / "wt2_preview_v2" / "adamw" / "seed_201", [0, 1000])
    pv = plan.live(job("preview"))
    assert len(pv["items"]) == 11 and "AdamW, seed 201" in pv["now"]
    lp = plan.live(job("preview_llm"))  # the editor's part: Experiment B first, then the 4 editor runs
    assert len(lp["items"]) == 5 and lp["now"].startswith("Experiment B") and lp["eta_s"] > 0
    pool = runs / "wt2_preview_v2" / "shared" / "llm" / "seed_201"
    (pool / "pool").mkdir(parents=True)
    (pool / "pool" / "proposals.json").write_text(json.dumps([{}, {}, {}]))
    ends = "".join(f"05:3{i}:00 [Exp. B · llm pool · seed 201] candidate {i} (no edit): final perplexity 248.00 on the audit text\n"
                   for i in range(2))
    lp = plan.live(job("preview_llm", ends))  # Experiment B writes nothing per branch, so the bar counts finished ones in the log
    assert lp["items"][0]["text"] == "2 of 7 trained to the end" and lp["now"].endswith("2 of 7 done") and 0 < lp["fraction"] < 1
    (pool / "summary.json").write_text("{}")
    metrics(runs / "wt2_preview_v2" / "tawsp" / "seed_201", [0, 500])
    lp = plan.live(job("preview_llm"))
    assert lp["items"][0]["state"] == "done" and lp["now"] == "TA-WSP, seed 201: update 500 of 2,000"
    assert plan.snapshot()["preview"]["llm_grid"]["tawsp|201"]["status"] in ("running", "partial")
    rd = runs / "nino_replication" / "seed_1"
    rd.mkdir(parents=True)
    (rd / "curve.jsonl").write_text(json.dumps({"completed_steps": 999, "val_ppl": 650.0, "wall_seconds": 900}) + "\n")
    rp = plan.live(job("replicate"))
    assert rp["items"][0]["state"] == "running" and rp["fraction"] > 0
    metrics(runs / "wt2_main" / "adamw" / "seed_1", [0, 50])
    core = plan.live(job("core"))
    assert [i["label"] for i in core["items"]][0] == "Exp. A without LLM" and "seed 1" in core["now"]
    ck = runs / "wt2_preview_v2" / "editor_check" / "seed_201" / "step_1000-x"
    ck.mkdir(parents=True)
    (ck / "live.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"kind": "round_start", "budgets": {"inspection_calls_left": 20}},
        {"kind": "tool", "tool": "matrix_stats", "budget_after": {"inspection_calls_left": 19}},
        {"kind": "tool", "tool": "submit_candidate", "budget_after": {"inspection_calls_left": 19}}]) + "\n")
    chk = plan.live(job("check"))
    assert chk["round_id"].endswith("step_1000-x") and "1 of 3 candidates" in chk["now"]
    assert plan.live(job("tests", "....  [ 52%]\n"))["fraction"] == 0.52
    assert plan.live(job("image", "#7 [3/6] RUN npm i\n"))["fraction"] == 0.5
    assert plan.live(job("freeze"))["now"].startswith("Freezing")


def test_share_export_and_import(tmp_path: Path) -> None:
    """Results travel through plan/results/: small files only, and a teammate's own results are never overwritten."""
    from tawsp.ui.share import export, import_, pending

    mine, shared, theirs = tmp_path / "mine" / "runs", tmp_path / "plan" / "results", tmp_path / "theirs" / "runs"
    (mine / "wt2_main" / "pilot").mkdir(parents=True)
    (mine / "wt2_main" / "pilot" / "lr_decision.json").write_text('{"best_lr": 0.0016}')
    run = mine / "wt2_main" / "tawsp" / "seed_1"
    (run / "rounds" / "step_500").mkdir(parents=True)
    (run / "summary.json").write_text("{}")
    (run / "final_model.pt").write_bytes(b"x" * 100)  # checkpoints are never shared
    (run / "rounds" / "step_500" / "live.jsonl").write_text('{"kind": "round_start"}\n')
    assert set(pending(mine, shared)) == {"wt2_main/pilot/lr_decision.json", "wt2_main/tawsp/seed_1/summary.json",
                                          "wt2_main/tawsp/seed_1/rounds/step_500/live.jsonl"}
    assert len(export(mine, shared)) == 3 and pending(mine, shared) == []
    assert not (shared / "wt2_main" / "tawsp" / "seed_1" / "final_model.pt").exists()
    # a teammate with one result of their own
    (theirs / "wt2_main" / "pilot").mkdir(parents=True)
    (theirs / "wt2_main" / "pilot" / "lr_decision.json").write_text('{"best_lr": "theirs"}')
    copied = import_(theirs, shared)
    assert len(copied) == 2 and json.loads((theirs / "wt2_main" / "pilot" / "lr_decision.json").read_text()) == {"best_lr": "theirs"}
    assert import_(theirs, shared) == []  # nothing new
    (shared / "wt2_main" / "tawsp" / "seed_1" / "summary.json").write_text('{"updated": true}')  # the team shares an update
    assert import_(theirs, shared) == ["wt2_main/tawsp/seed_1/summary.json"]
    assert json.loads((theirs / "wt2_main" / "tawsp" / "seed_1" / "summary.json").read_text()) == {"updated": True}


def test_config_view_reports_fingerprint_and_freeze_match(tmp_path: Path) -> None:
    plan = _plan_repo(tmp_path)
    v = plan.config_view()
    assert v["error"] is None and v["hash"] and v["frozen"] is False and v["matches"] is None
    assert v["effective"]["optim"]["lr"] == 1.6e-3 and v["effective"]["editor"]["movement_example"] == "continue"
    (tmp_path / "protocol").mkdir()
    (tmp_path / "protocol" / "frozen_protocol.json").write_text(json.dumps({"config_hash": v["hash"]}))
    assert plan.config_view()["matches"] is True
    plan.config_path.write_text(plan.config_path.read_text().replace("1.6e-3", "3.2e-3"))
    assert plan.config_view()["matches"] is False  # changed after the freeze


def test_editor_check_follows_the_selected_editor(tmp_path: Path) -> None:
    """Claude through the user's account: the check reads `claude auth status` (no Docker, no email shown)."""
    plan = _plan_repo(tmp_path)
    fake = tmp_path / "fake_claude"
    fake.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo "9.9.9 (Claude Code)"; exit 0; fi\n'
                    'echo \'{"loggedIn": true, "authMethod": "claude.ai", "email": "someone@example.com", "subscriptionType": "max"}\'\n')
    fake.chmod(0o755)
    text = plan.config_path.read_text().replace('"backend": "codex"', f'"backend": "claude_code", "claude_code_bin": "{fake}"')
    plan.config_path.write_text(text)
    d = plan.docker_check()
    assert d["backend"] == "claude_code" and d["login"] is True and d["cli"] == "9.9.9 (Claude Code)"
    assert d["login_text"] == "Claude account, Max plan" and "example.com" not in json.dumps(d)
    snap = plan.snapshot()
    assert snap["steps"]["gpt"]["headline"].startswith("Claude through your account")

    fake.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo "9.9.9"; exit 0; fi\necho \'{"loggedIn": false}\'\n')
    assert plan.docker_check()["login"] is False
    plan.config_path.write_text(text.replace(str(fake), str(tmp_path / "missing")))
    d = plan.docker_check()
    assert d["login"] is False and "not installed" in d["error"]


def test_jobs_survive_a_server_restart(tmp_path: Path) -> None:
    """After the server re-executes itself its jobs are children it no longer has Popen objects for."""
    plan = _plan_repo(tmp_path, {"slow": {"title": "Slow", "argv": ["bash", "-c", "sleep 0.5; exit 5"]}})
    job = plan.jobs.start("slow")
    plan.jobs.procs.clear()  # what a restart (exec) leaves behind
    plan.jobs.refresh()
    assert plan.jobs.get(job["id"])["job"]["status"] == "running"
    done = _wait(plan, job["id"])
    assert done["status"] == "failed" and done["returncode"] == 5  # reaped, not left as a "running" zombie


def test_shutdown_endpoint_stops_the_server(tmp_path: Path) -> None:
    st = State(tmp_path / "runs", tmp_path / "configs" / "wt2_main.json", tmp_path / "protocol" / "frozen_protocol.json")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (Handler,), {"state": st, "plan": None}))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/api/shutdown"
    try:
        with pytest.raises(urllib.error.HTTPError) as e:  # a page on another site cannot stop it
            urllib.request.urlopen(urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}))
        assert e.value.code == 403
        req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json", "X-TAWSP": "1"})
        with urllib.request.urlopen(req) as r:
            assert json.load(r) == {"ok": True}
        th.join(timeout=5)
        assert not th.is_alive()
    finally:
        httpd.server_close()


def test_prompt_tokens_count_claude_cache_but_not_twice_for_codex() -> None:
    from tawsp.ui.plan import prompt_tokens

    claude = {"input_tokens": 8, "cache_write_tokens": 10036, "cache_read_tokens": 24410, "output_tokens": 1623}
    assert prompt_tokens(claude, "claude_code") == 34454  # Claude reports cached input apart from input_tokens
    codex = {"input_tokens": 30000, "cache_read_tokens": 24000, "cache_write_tokens": 0}
    assert prompt_tokens(codex, "codex") == 30000  # OpenAI's input_tokens already include the cached part


def test_check_data_explains_each_suggestion(tmp_path: Path) -> None:
    """Step 3's page: each suggestion's gain over no edit (positive = better), the broken try, and the history."""
    plan = _plan_repo(tmp_path)
    base = tmp_path / "runs" / "wt2_preview_v2" / "editor_check" / "seed_201"
    for name, kept_gain in (("step_1000-20261123-120000", None), ("step_1000-20261123-130000", 0.0017)):
        d = base / name
        d.mkdir(parents=True)
        cands = [{"index": 0, "patch_id": "noop", "sel_nll_u0": 5.80, "sel_nll_uh": 5.79, "selected": kept_gain is None}]
        if kept_gain is not None:
            cands += [{"index": 1, "patch_id": "llm-s1000-c0", "matrices": ["L0.attn.q"], "sel_nll_u0": 5.7975, "sel_nll_uh": 5.79 - kept_gain, "selected": True},
                      {"index": 2, "patch_id": "llm-s1000-c1", "matrices": ["L0.attn.k"], "sel_nll_u0": 5.801, "sel_nll_uh": 5.7905, "selected": False}]
        (d / "summary.json").write_text(json.dumps({
            "backend": "claude_code", "model": "claude-opus-5-5", "effort": "high", "editor_stop": "done", "wall_seconds": 99.0,
            "accepted_edit": kept_gain is not None, "round": {"horizon": 50, "n_candidates": len(cands) - 1, "candidates": cands},
            "proposal_cost": {"editor_wall_seconds": 60.0, "inspection_calls_used": 8, "probe_batches_used": 8, "attempts_used": 3,
                              "input_tokens": 10, "cache_read_tokens": 1000, "cache_write_tokens": 100, "output_tokens": 50}}))
        (d / "workspace_log.json").write_text(json.dumps({"attempts": [
            {"valid": True, "candidate_index": 0, "rationale": "continue the movement"},
            {"valid": True, "candidate_index": 1, "rationale": "sharpen attention"},
            {"valid": False, "error": "scale_to_cap must be in (0, 1]"}], "finish_note": None}))
    c = plan.check_data()
    assert c["found"] and c["accepted"] and c["n_checks"] == 2 and len(c["history"]) == 2
    s1, s2 = c["suggestions"]
    assert s1["kept"] and s1["why"] == "continue the movement" and abs(s1["after"] - 0.0017) < 1e-9 and abs(s1["now"] - 0.0025) < 1e-9
    assert not s2["kept"] and s2["why"] == "sharpen attention" and s2["after"] < 0  # worse than no edit after 50 updates
    assert c["broken"] == ["scale_to_cap must be in (0, 1]"] and abs(c["noop_drop"] - 0.01) < 1e-9
    assert c["input_tokens"] == 1110 and c["history"][1]["suggestions"] == []  # the older round: nothing suggested


def test_cli_prints_no_raw_data_in_app_jobs(monkeypatch, capsys) -> None:
    from tawsp import cli

    monkeypatch.setenv("TAWSP_UI", "1")
    cli._print({"criterion": "lowest mean", "table": [1, 2]})
    out = capsys.readouterr().out
    assert "criterion" not in out and "explains" in out
    monkeypatch.delenv("TAWSP_UI")
    cli._print({"criterion": "lowest mean"})
    assert '"criterion"' in capsys.readouterr().out


def test_team_live_publishes_to_its_own_branch_and_reads_teammates(tmp_path: Path) -> None:
    """The live view goes through git only: one snapshot commit on live/<name>, read back by a teammate's app."""
    import subprocess

    from tawsp.ui.teamlive import TeamLive

    repo, remote = tmp_path / "repo", tmp_path / "remote.git"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for k, v in (("user.name", "Ana Teammate"), ("user.email", "ana@example.com")):
        subprocess.run(["git", "-C", str(repo), "config", k, v], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    plan = _plan_repo(repo)
    a = TeamLive(plan, start=False)
    a.publish()
    assert a.branch == "live/ana-teammate" and a.pushed_at and a.push_error is None
    heads = subprocess.run(["git", "-C", str(remote), "for-each-ref", "--format=%(refname)"], capture_output=True, text=True).stdout.split()
    assert heads == ["refs/heads/live/ana-teammate"]  # nothing else is pushed: no main, no history
    b = TeamLive(plan, start=False)
    b.who, b.branch = "Bo", "live/bo"
    b._fetch()
    assert [o["who"] for o in b.others] == ["Ana Teammate"] and "steps" in b.others[0] and b.fetch_error is None
    a._fetch()
    assert a.others == []  # one's own branch is not shown back
    a.set_sharing(False)
    assert a.status()["sharing"] is False


def test_part3_progress_and_status(tmp_path: Path) -> None:
    """Part 3, step 1 counts finished and diverged rule runs per rhythm and names the run in progress; the step's
    headline follows the furthest step reached, and the step waits for part 1's freeze."""
    import time as _t

    plan = _plan_repo(tmp_path)
    logs = tmp_path / "runs" / "logs" / "ui_jobs"
    logs.mkdir(parents=True)
    (logs / "p3.log").write_text("")
    ceil = tmp_path / "runs" / "wt2_part3_ceiling"
    for s in (201, 202, 203, 204):
        (ceil / "adamw" / f"seed_{s}").mkdir(parents=True)
        (ceil / "adamw" / f"seed_{s}" / "summary.json").write_text("{}")
    for combo, name in (("cap10_every500", "summary.json"), ("cap100_every500", "diverged.json")):
        d = ceil / "combos" / combo / "rule_steer" / "seed_201"
        d.mkdir(parents=True)
        (d / name).write_text("{}")
    cur = ceil / "combos" / "cap20_every250" / "rule_steer" / "seed_203"
    cur.mkdir(parents=True)
    (cur / "metrics.jsonl").write_text(json.dumps({"step": 500, "sel_nll": 6.0, "wall_seconds": 90.0}) + "\n")
    lv = plan.live({"id": "p3", "key": "part3_ceiling", "title": "p3", "status": "running", "started": _t.time() - 60,
                    "log": str(logs / "p3.log")})
    assert [i["text"] for i in lv["items"]] == ["4 of 4 seeds", "2 of 16 runs (4 caps × 4 seeds)", "0 of 16 runs (4 caps × 4 seeds)",
                                                "0 of 16 runs (4 caps × 4 seeds)"]
    assert lv["now"] == "The rule, cap 20%, a push every 250 updates, seed 203: update 500 of 2,000"
    assert 6 / 52 < lv["fraction"] < 7 / 52
    snap = plan.snapshot()
    assert snap["steps"]["part3"]["status"] == "blocked" and snap["steps"]["part3"]["headline"] == "Step 1 (the rule alone): 6 of 52 runs"
    cells = snap["part3"]["ceiling"]["cells"]
    assert cells["cap100_every500|201"]["status"] == "diverged" and cells["cap20_every250|203"]["status"] == "running"
    assert snap["part3"]["practice"]["study"] == "wt2_part3_practice" and snap["part3"]["test"]["report"] is None


def test_team_live_reads_a_snapshot_named_with_a_windows_carriage_return(tmp_path: Path) -> None:
    """The first Windows version wrote the file as 'status.json\\r'; such snapshots stay readable."""
    import subprocess

    from tawsp.ui.teamlive import TeamLive

    repo, remote = tmp_path / "repo", tmp_path / "remote.git"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for k, v in (("user.name", "Bo"), ("user.email", "bo@example.com")):
        subprocess.run(["git", "-C", str(repo), "config", k, v], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    git = lambda *a, data=None: subprocess.run(["git", "-C", str(repo), *a], input=data, capture_output=True, check=True).stdout.decode().strip()  # noqa: E731
    blob = git("hash-object", "-w", "--stdin", data=b'{"v": 1, "who": "Win Teammate", "at": 1, "running": false}')
    tree = git("mktree", data=f"100644 blob {blob}\tstatus.json\r\n".encode())
    git("push", "-q", "origin", f"{git('commit-tree', tree, '-m', 'x')}:refs/heads/live/win-teammate")
    t = TeamLive(_plan_repo(repo), start=False)
    t._fetch()
    assert [o["who"] for o in t.others] == ["Win Teammate"] and t.fetch_error is None


def test_the_front_page_is_the_simple_one_and_the_detailed_page_stays(tmp_path: Path) -> None:
    """/ is the simple page (what runs now, what we found, what is next); /full keeps the detailed one."""
    plan = _plan_repo(tmp_path)
    st = State(tmp_path / "runs", tmp_path / "configs" / "wt2_main.json", tmp_path / "protocol" / "frozen_protocol.json")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (Handler,), {"state": st, "plan": plan}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        front = urllib.request.urlopen(base + "/").read().decode()
        full = urllib.request.urlopen(base + "/full").read().decode()
        assert "/api/simple" in front and "detailed view" in front and "/api/simple" not in full
        d = json.load(urllib.request.urlopen(base + "/api/simple"))
        assert d["next"] and [f["part"] for f in d["found"]] == ["Part 4"]  # nothing else has results in this folder
        assert d["live"] is None and d["session_runs"]["practice"] == ["claude_steer", "rule_steer"]
    finally:
        httpd.shutdown()
