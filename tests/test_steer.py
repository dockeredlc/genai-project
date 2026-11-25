"""Part 3 (steering): one push or a pass every steer.every updates, applied and kept; no judge, no copies, no undo.

Covers the run loop (pushes kept, the watcher's extra rounds, bit-exact resume), the editor's view (one push ends the
round, the weight path and R, the instructions and round notes), the measuring rule, step 1's driver and the lock."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tawsp.config import CONDITIONS, Config
from tawsp.experiments import freeze_protocol, run_policy, run_steer_ceiling, watch_check
from tawsp.patches import current_weights
from tawsp.steer_report import lead, reach, smoothed, steer_report, to_markdown
from tawsp.utils import read_json, read_jsonl, sha256_json, sha256_text

ROOT = Path(__file__).resolve().parents[1]


def steer_cfg(cfg: Config, every: int = 20, margin: float = 0.0) -> Config:
    c = cfg.copy()
    c.train.total_steps = 60
    c.steer.every, c.steer.path_every, c.steer.alarm_after, c.steer.alarm_margin = every, 10, 10, margin
    c.editor.backend = "scripted"
    return c


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "runs"


# ----------------------------------------------------------------------------- part 1 stays as it was

def test_steering_off_leaves_part1_recipe_prompt_and_tools_unchanged() -> None:
    from tawsp.editor.prompts import PROMPT_VERSION, SYSTEM_TEMPLATE
    from tawsp.editor.workspace import TOOL_SPECS
    from tawsp.expr import LANGUAGE_REFERENCE

    prot = read_json(ROOT / "protocol" / "frozen_protocol.json")
    cfg = Config.load(str(ROOT / "configs" / "wt2_main.json"), [])
    assert cfg.steer.every == 0 and cfg.hash() == prot["config_hash"]
    assert sha256_text(SYSTEM_TEMPLATE) == prot["system_template_sha256"] and PROMPT_VERSION == prot["prompt_version"]
    assert sha256_json(TOOL_SPECS) == prot["tool_specs_sha256"]
    assert sha256_text(LANGUAGE_REFERENCE) == prot["language_reference_sha256"]
    assert "steer_sha256" not in prot


# ----------------------------------------------------------------------------- the run loop

def test_rule_pushes_every_round_at_the_cap_and_keeps_them(cfg, corpus, root) -> None:
    c = steer_cfg(cfg)
    plain = run_policy(c, "adamw", 3, out_root=root, corpus=corpus, device="cpu", verbose=False)
    s = run_policy(c, "rule_steer", 3, out_root=root, corpus=corpus, device="cpu", verbose=False)
    st = s["steer"]
    assert st["push_steps"] == [20, 40] and st["pushes"] == 2 and st["passes"] == 0 and not st["watcher"]
    assert all(abs(r["max_share_of_cap"] - 1.0) < 1e-6 for r in s["rounds"])
    led = s["ledger"]["student_updates"]
    assert led == {"main": 60, "rejected_branches": 0}  # no judge: nothing is trained twice
    assert s["final"]["audit_nll"] != plain["final"]["audit_nll"]
    rd = root / "tiny" / "rule_steer" / "seed_3" / "rounds" / "step_20"
    rec = read_json(rd / "round.json")
    assert rec["steer"] and rec["pushed"] and rec["kind"] == "scheduled"
    assert not (rd / "proposals.npz").exists() and not (rd / "proposals").exists()  # the rule's push is recomputable
    phases = [(r["step"], r["phase"]) for r in read_jsonl(root / "tiny" / "rule_steer" / "seed_3" / "metrics.jsonl")]
    assert (20, "post_round") in phases and (40, "post_round") in phases


def test_a_push_changes_the_run_by_exactly_the_checked_amount(cfg, corpus) -> None:
    from tawsp.proposers import JumpProposer
    from tawsp.selection import KEPT_WEIGHTS_KEY, steer_round
    from tawsp.trainer import Trainer

    c = steer_cfg(cfg)
    tr = Trainer(c, corpus, 0, "cpu")
    anchor = current_weights(tr.model)
    tr.run_steps(20)
    before = current_weights(tr.model)
    rec = steer_round(tr, JumpProposer(), c, 0, 2, [], anchor_step=0, anchor_weights=anchor)
    after = current_weights(tr.model)
    assert rec["pushed"] and tr.step == 20
    for n in rec["matrices"]:
        rel = np.linalg.norm(after[n] - before[n]) / np.linalg.norm(before[n])
        assert rel == pytest.approx(c.edit.rho, rel=1e-5)
    untouched = set(before) - set(rec["matrices"])
    assert all(np.array_equal(after[n], before[n]) for n in untouched)
    assert all(np.array_equal(rec[KEPT_WEIGHTS_KEY][n], after[n]) for n in after)


def test_claude_pushes_once_per_round_and_the_watcher_calls_extra_rounds(cfg, corpus, root, monkeypatch) -> None:
    import tawsp.experiments as ex

    c = steer_cfg(cfg, margin=0.05)
    real = ex.watch_check
    monkeypatch.setattr(ex, "watch_check", lambda log, p, s, m: {**real(log, p, s, m), "alarm": True})
    s = run_policy(c, "claude_steer", 5, out_root=root, corpus=corpus, device="cpu", verbose=False)
    st = s["steer"]
    kinds = [(r["step"], r["kind"], r["pushed"]) for r in s["rounds"]]
    # scheduled rounds at 20 and 40 push; each push is checked 10 updates later and (forced here) raises an alarm; the
    # scripted editor passes on alarm rounds, so no further checks follow
    assert kinds == [(20, "scheduled", True), (30, "alarm", False), (40, "scheduled", True), (50, "alarm", False)]
    assert st["alarms"] == 2 and st["extra_rounds"] == 2 and st["pushes"] == 2 and st["passes"] == 2 and st["watcher"]
    assert [w["step"] for w in st["watch_checks"]] == [30, 50]
    rec = read_json(root / "tiny" / "claude_steer" / "seed_5" / "rounds" / "step_30" / "round.json")
    assert rec["alarm"]["push_step"] == 20 and rec["alarm"]["kind"] == "alarm"
    assert (root / "tiny" / "claude_steer" / "seed_5" / "rounds" / "step_20" / "proposals.npz").exists() or \
        (root / "tiny" / "claude_steer" / "seed_5" / "rounds" / "step_20" / "proposals").exists()


def test_watcher_is_off_without_a_margin_and_for_the_rule(cfg, corpus, root) -> None:
    s = run_policy(steer_cfg(cfg, margin=0.0), "claude_steer", 6, out_root=root, corpus=corpus, device="cpu", verbose=False)
    assert not s["steer"]["watcher"] and s["steer"]["watch_checks"] == []
    assert not CONDITIONS["rule_steer"].get("watcher") and CONDITIONS["claude_steer"].get("watcher")


def test_watch_check_compares_with_the_loss_right_before_the_push() -> None:
    log = [{"step": 50, "loss": 5.0}, {"step": 100, "loss": 4.9}, {"step": 150, "loss": 5.05}, {"step": 200, "loss": 5.1}]
    w = watch_check(log, 100, 200, 0.08)
    assert w["before"] == 4.9 and w["measured"] == 5.1 and w["rise"] == pytest.approx(0.2) and w["alarm"]
    assert not watch_check(log, 100, 150, 0.2)["alarm"]
    assert watch_check(log, 100, 250, 0.08) == {**watch_check(log, 100, 250, 0.08), "rise": None, "alarm": False}


def test_resume_after_a_failed_push_round_is_bit_exact(cfg, corpus, root, monkeypatch) -> None:
    import tawsp.editor.scripted as sc
    import tawsp.experiments as ex

    c = steer_cfg(cfg, margin=0.05)
    real_check = ex.watch_check
    monkeypatch.setattr(ex, "watch_check", lambda log, p, s, m: {**real_check(log, p, s, m), "alarm": s == 30})
    ref = run_policy(c, "claude_steer", 4, out_root=root / "ref", corpus=corpus, device="cpu", verbose=False)
    real = sc.ScriptedEditor.run_round
    fails = {"left": 1}

    def outage_on_the_alarm_round(self, ws, archive_dir):
        if ws.step == 30 and fails["left"]:
            fails["left"] -= 1
            raise RuntimeError("simulated outage")
        return real(self, ws, archive_dir)

    monkeypatch.setattr(sc.ScriptedEditor, "run_round", outage_on_the_alarm_round)
    with pytest.raises(RuntimeError, match="outage"):
        run_policy(c, "claude_steer", 4, out_root=root / "res", corpus=corpus, device="cpu", verbose=False)
    run_dir = root / "res" / "tiny" / "claude_steer" / "seed_4"
    assert (run_dir / "resume.pt").exists()
    out = run_policy(c, "claude_steer", 4, out_root=root / "res", corpus=corpus, device="cpu", verbose=False)
    assert out["resumed"] and any((run_dir / "rounds" / "_failed").iterdir())
    a = torch.load(root / "ref" / "tiny" / "claude_steer" / "seed_4" / "final_model.pt")
    b = torch.load(run_dir / "final_model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert [(r["step"], r["kind"], r["pushed"]) for r in out["rounds"]] == [(r["step"], r["kind"], r["pushed"]) for r in ref["rounds"]]
    assert out["steer"]["watch_checks"] == ref["steer"]["watch_checks"]
    strip = lambda rows: [(r["step"], r["phase"], r["audit_nll"]) for r in rows]  # noqa: E731
    assert strip(read_jsonl(run_dir / "metrics.jsonl")) == strip(read_jsonl(root / "ref" / "tiny" / "claude_steer" / "seed_4" / "metrics.jsonl"))


def test_steering_needs_a_rhythm_on_the_log_grid(cfg, corpus, root) -> None:
    c = steer_cfg(cfg)
    c.steer.every = 25  # not a multiple of train.log_every = 10
    with pytest.raises(ValueError, match="multiple of train.log_every"):
        run_policy(c, "rule_steer", 1, out_root=root, corpus=corpus, device="cpu", verbose=False)
    c.steer.every = 0
    with pytest.raises(ValueError, match="steer.every must be > 0"):
        run_policy(c, "rule_steer", 1, out_root=root, corpus=corpus, device="cpu", verbose=False)


# ----------------------------------------------------------------------------- what Claude sees and can do

def _workspace(cfg, corpus, steps: int = 30, path_every: int = 10, history=None, alarm=None):
    from tawsp.editor.workspace import EditorWorkspace
    from tawsp.proposers import RoundContext
    from tawsp.trainer import Trainer

    c = steer_cfg(cfg, margin=0.05)
    c.steer.path_every = path_every
    tr = Trainer(c, corpus, 0, "cpu")
    path = {}
    for _ in range(steps):
        if tr.step % 10 == 0:
            path[tr.step] = {n: w.astype(np.float32) for n, w in current_weights(tr.model).items()}
        tr.train_step()
    ctx = RoundContext(tr, c, tr.step, 1, 2, 0, history or [], None, "claude_steer", anchor_step=20,
                       anchor_weights=path[20], steer=True, path=path, alarm=alarm, watcher=True)
    return EditorWorkspace(ctx, source="llm"), tr, path


def test_one_valid_push_ends_the_round_and_a_pass_is_finish(cfg, corpus) -> None:
    ws, _, _ = _workspace(cfg, corpus)
    assert ws.steer and ws.attempts_left == ws.cfg.steer.attempts
    bad, err = ws.call("submit_candidate", {"edits": [{"matrix": "nope", "B": "U[:, 0:1]", "A": "Vt[0:1, :]"}], "rationale": "x"})
    assert err and "nothing was changed" in bad["error"] and not ws.done
    name = next(iter(ws.weights))
    ok, err = ws.call("submit_candidate", {"edits": [{"matrix": name, "B": "RU[:, 0:1] * RS[0]", "A": "RVt[0:1, :]", "scale_to_cap": 0.5}],
                                           "rationale": "continue the latest stretch"})
    assert not err and ok["push"] == "accepted" and ws.done and len(ws.candidates) == 1
    again, err = ws.call("submit_candidate", {"edits": [{"matrix": name, "B": "U[:, 0:1]", "A": "Vt[0:1, :]"}], "rationale": "y"})
    assert err and len(ws.candidates) == 1
    ws2, _, _ = _workspace(cfg, corpus)
    res, err = ws2.call("finish_round", {"note": "pass"})
    assert not err and res["passed"] and ws2.done and not ws2.candidates


def test_the_weight_path_ends_now_and_marks_pushes_inside_a_stretch(cfg, corpus) -> None:
    history = [{"step": 15, "kind": "scheduled", "pushed": True, "matrices": ["L0.attn.q"], "max_share_of_cap": 0.5, "rationale": "r"},
               {"step": 20, "kind": "scheduled", "pushed": True, "matrices": ["L0.attn.q"], "max_share_of_cap": 0.5, "rationale": "r"}]
    ws, tr, path = _workspace(cfg, corpus, steps=30, path_every=10, history=history)
    res, err = ws.call("get_path", {})
    assert not err and res["stretches"] == ["0-10", "10-20", "20-30"]
    # a point is taken after the push at its update, so the push at 20 is in 10-20, not in 20-30; 15 is inside 10-20
    assert res["stretches_with_your_pushes"] == ["10-20"]
    row = next(r for r in res["matrices"] if r["name"] == "L0.attn.q")
    W, P20 = tr.model.state_dict(), path[20]
    latest = np.linalg.norm(ws.weights["L0.attn.q"] - P20["L0.attn.q"]) / np.linalg.norm(ws.weights["L0.attn.q"])
    assert row["relative_move_per_stretch"][-1] == pytest.approx(latest, rel=1e-3)
    assert np.allclose(ws.recent["L0.attn.q"], ws.weights["L0.attn.q"] - P20["L0.attn.q"])
    one, err = ws.call("get_path", {"matrix": "L0.attn.q"})
    assert not err and len(one["matrices"][0]["stretches"]) == 3 and "cosine_with_M" in one["matrices"][0]["stretches"][0]
    del W


def test_steering_instructions_and_round_notes(cfg, corpus) -> None:
    from tawsp.editor.prompts import SYSTEM_TEMPLATE, render_round_brief, render_system_prompt

    alarm = {"push_step": 20, "step": 30, "after": 10, "before": 3.1, "measured": 3.3, "rise": 0.2, "margin": 0.05, "alarm": True, "kind": "alarm"}
    history = [{"step": 20, "kind": "scheduled", "pushed": True, "matrices": ["L0.attn.q"], "max_share_of_cap": 0.5, "rationale": "speed up q"}]
    ws, _, _ = _workspace(cfg, corpus, history=history, alarm=alarm)
    sp = render_system_prompt(ws)
    assert "Every 20 updates, training pauses and you may make one push" in sp
    assert "in as few updates as possible" in sp and "There is no judge" in sp and "no undo" in sp
    assert "A watcher also checks the training loss 10 updates after each push" in sp and "more than 0.05" in sp
    assert "get_path" in sp and "R is the movement" in sp
    assert "the harness compares every admissible candidate" not in sp and sp != SYSTEM_TEMPLATE
    brief = render_round_brief(ws)
    assert brief.startswith("This is an extra round, called by the watcher.")
    assert "update 20: pushed 1 matrix, the largest change 50% of its cap - your rationale: speed up q" in brief
    assert "20*:" in brief  # the curve marks the value right before the push
    assert "a new pass over it begins about every" in brief
    assert "held-out" not in brief.split("Your rounds")[0].replace("held-out next-token", "")
    ws.watcher = False
    assert "A watcher" not in render_system_prompt(ws)


# ----------------------------------------------------------------------------- the measuring rule

def test_reach_is_the_last_crossing_and_is_interpolated() -> None:
    steps = [0, 50, 100, 150, 200]
    assert reach(steps, [5.0, 4.0, 3.0, 2.0, 1.0], 2.5) == pytest.approx(125.0)
    assert reach(steps, [5.0, 2.0, 3.0, 2.0, 1.0], 2.5) == pytest.approx(125.0)  # a dip that does not last does not count
    assert reach(steps, [5.0, 4.0, 3.0, 2.0, 3.0], 2.5) is None
    assert smoothed([3.0, 6.0, 9.0, 12.0]) == [3.0, 4.5, 6.0, 9.0]


def _rows(vals, step=50):
    return [{"step": i * step, "audit_nll": v, "sel_nll": v} for i, v in enumerate(vals)]


def test_updates_sooner_for_a_run_ahead_and_a_run_behind() -> None:
    plain = _rows([10, 8, 7, 6, 5.5, 5.2, 5.0])  # smoothed end: (5.5 + 5.2 + 5.0) / 3 = 5.2333
    ahead = _rows([10, 8, 6.5, 5.6, 5.1, 4.9, 4.8])
    r = lead(ahead, plain)
    assert r["ends_better"] and r["adamw_reach"] == pytest.approx(300.0) and r["updates_sooner"] > 0
    sm = smoothed([10, 8, 6.5, 5.6, 5.1, 4.9, 4.8])
    assert r["run_reach"] == pytest.approx(reach(list(range(0, 301, 50)), sm, r["quality"]))
    behind = _rows([10, 8, 7.5, 6.5, 6.0, 5.6, 5.4])
    b = lead(behind, plain)
    assert not b["ends_better"] and b["updates_sooner"] < 0 and b["run_reach"] == pytest.approx(300.0)
    assert lead(plain, plain)["updates_sooner"] == 0.0


# ----------------------------------------------------------------------------- step 1, the report and the lock

def test_ceiling_driver_runs_every_cap_and_rhythm_and_records_divergence(cfg, corpus, root, monkeypatch) -> None:
    import tawsp.experiments as ex

    c = steer_cfg(cfg)
    c.study.name, c.study.eval_seeds = "ceil", [1]
    with pytest.raises(ValueError, match="practice seeds only"):
        run_steer_ceiling(c, [1], [0.1], [20], out_root=root, corpus=corpus, device="cpu")
    real = ex.run_policy

    def blow_up_at_the_largest_cap(cfg_, cond, seed, **kw):
        if cond == "rule_steer" and cfg_.edit.rho == 5.0:
            raise FloatingPointError("non-finite training loss at step 21")
        return real(cfg_, cond, seed, **{**kw, "verbose": False})

    monkeypatch.setattr(ex, "run_policy", blow_up_at_the_largest_cap)
    rep = run_steer_ceiling(c, [7, 8], [0.05, 5.0], [20, 30], out_root=root, corpus=corpus, device="cpu")
    base = root / "ceil"
    assert sorted(p.name for p in (base / "combos").iterdir()) == ["cap500_every20", "cap500_every30", "cap5_every20", "cap5_every30"]
    rows = {r["combo"]: r for r in rep["rows"]}
    assert rows["cap5_every20"]["seeds"] == [7, 8] and rows["cap500_every20"]["diverged_seeds"] == [7, 8]
    assert (base / "combos" / "cap500_every30" / "rule_steer" / "seed_7" / "diverged.json").exists()
    assert (base / "ceiling_report.md").exists() and rep["watcher_calibration"]["n"] > 0
    adamw_cfg = read_json(base / "adamw" / "seed_7" / "config.json")["config"]
    assert adamw_cfg["steer"]["every"] == 0  # the AdamW reference does not depend on the placeholders


def test_steer_report_pairs_runs_with_plain_adamw(cfg, corpus, root) -> None:
    c = steer_cfg(cfg, margin=0.05)
    for s in (1, 2):
        for cond in ("adamw", "rule_steer", "claude_steer"):
            run_policy(c, cond, s, out_root=root, corpus=corpus, device="cpu", verbose=False)
    rep = steer_report(root / "tiny")
    m = rep["methods"]
    assert set(m) == {"rule_steer", "claude_steer"} and m["rule_steer"]["seeds"] == [1, 2]
    assert m["claude_steer"]["updates_sooner"]["n"] == 2 and rep["claude_vs_rule_updates_sooner"]["n"] == 2
    assert m["rule_steer"]["pushes"] == 4 and m["rule_steer"]["extra_compute_updates_mean"] == pytest.approx(0.0)
    text = to_markdown(rep)
    assert "How \"updates sooner\" is measured" in text and "Claude minus the rule" in text
    json.dumps(rep)  # the report is plain JSON


def test_the_lock_holds_the_steering_instructions(cfg, corpus, root, tmp_path, monkeypatch) -> None:
    import tawsp.editor.prompts as pr
    import tawsp.experiments as ex

    monkeypatch.setattr(ex, "prepare_corpus", lambda c: corpus)
    c = steer_cfg(cfg)
    prot = freeze_protocol(c, tmp_path / "p3.json")
    assert prot["steer_sha256"] == pr.steer_fingerprint()
    run_policy(c, "rule_steer", 2, out_root=root, corpus=corpus, device="cpu", protocol=prot, verbose=False)
    monkeypatch.setattr(pr, "STEER_TEMPLATE", pr.STEER_TEMPLATE + " Be bold.")
    with pytest.raises(RuntimeError, match="steering editor"):
        run_policy(c, "rule_steer", 3, out_root=root, corpus=corpus, device="cpu", protocol=prot, verbose=False)
    plain = cfg.copy()
    assert "steer_sha256" not in freeze_protocol(plain, tmp_path / "p1.json")
