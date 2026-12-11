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


@pytest.mark.parametrize("extras", [False, True])
def test_resume_after_a_failed_push_round_is_bit_exact(cfg, corpus, root, monkeypatch, extras) -> None:
    import tawsp.editor.scripted as sc
    import tawsp.experiments as ex

    c = steer_cfg(cfg, margin=0.05)
    c.steer.gradients = c.steer.positions = extras  # the gradient average is part of the saved state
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

def _workspace(cfg, corpus, steps: int = 30, path_every: int = 10, history=None, alarm=None, uncapped: bool = False,
               extras: bool = False):
    from tawsp.editor.workspace import EditorWorkspace
    from tawsp.proposers import RoundContext
    from tawsp.trainer import Trainer

    c = steer_cfg(cfg, margin=0.05)
    c.steer.path_every, c.steer.uncapped = path_every, uncapped
    c.steer.gradients = c.steer.positions = extras
    tr = Trainer(c, corpus, 0, "cpu")
    pos = corpus.context if extras else None
    if extras:
        tr.track_gradients(pos, path_every)
    path = {}
    for _ in range(steps):
        if tr.step % 10 == 0:
            path[tr.step] = {n: w.astype(np.float32) for n, w in current_weights(tr.model, pos).items()}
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
    with pytest.raises(ValueError, match="no size cap"):
        render_system_prompt(ws)  # the instructions say there is no cap
    ws.uncapped = True
    with pytest.raises(ValueError, match="describe G, Gavg"):
        render_system_prompt(ws)  # they describe the gradient variables and the editable position embeddings
    ws.gradients = ws.positions = True
    with pytest.raises(ValueError, match="written for other settings"):
        render_system_prompt(ws)  # and they are written for the Part 3 settings, not this tiny run's
    assert sp_check_tools(ws)
    brief = render_round_brief(ws)
    assert brief.startswith("This is an extra round, called by the watcher.")
    assert "update 20: pushed 1 matrix, the largest change 50% of its cap - your rationale: speed up q" in brief
    assert "20*:" in brief  # the curve marks the value right before the push
    assert "a new pass over it begins about every" in brief and "training batches for activation_stats" in brief
    assert "of T" not in brief and "updates left" not in brief and "next at" not in brief  # the run's length is hidden
    assert brief.startswith("This is an extra round") and "Round 2, at update 30. Scheduled rounds come every 20 updates." in brief
    assert "held-out" not in brief.split("Your rounds")[0].replace("held-out next-token", "")
    ws.watcher = False  # the instructions describe the watcher, so the editor never runs without it
    with pytest.raises(ValueError, match="describe the watcher"):
        render_system_prompt(ws)


def sp_check_tools(ws) -> bool:
    names = [t["name"] for t in ws.specs]
    res, err = ws.call("probe_patch", {"edits": [], "num_batches": 1})
    return "probe_patch" not in names and "get_path" in names and err and "unknown tool" in res["error"]


def test_part3_instructions_are_the_teams_text_word_for_word(corpus) -> None:
    from tawsp.config import Config
    from tawsp.editor.prompts import STEER_TEMPLATE, render_system_prompt

    cfg = Config.load(str(ROOT / "configs" / "wt2_part3.json"), [])
    assert cfg.steer.uncapped and cfg.steer.every == 250

    class WS:  # just what the renderer reads
        pass

    ws = WS()
    ws.cfg, ws.context_len, ws.sequences_per_update, ws.steer, ws.watcher, ws.uncapped = cfg, 256, 32, True, True, True
    ws.gradients = ws.positions = True
    ws.train_blocks = np.zeros((9343, 1))
    text = render_system_prompt(ws)
    assert text == STEER_TEMPLATE == (ROOT / "src" / "tawsp" / "editor" / "steer_instructions.txt").read_text()
    assert "There is no Frobenius-norm cap." in text and "You have to finish as fast as possible." in text
    assert "There are 19 editable matrices in total." in text and "    pos_emb       : 256 x 64" in text
    assert "Gavg = mean of the training-batch gradients over the latest 100 updates" in text
    assert "    sin(x)\n    cos(x)\n    pi()" in text and "Each expression may be at most 16,000 characters long." in text
    assert not any(x in text for x in ("2000", "1750", "1752", "T = ", "18 editable"))  # the run's length is not told
    ws.positions = False
    with pytest.raises(ValueError, match="describe G, Gavg"):
        render_system_prompt(ws)
    ws.positions = True
    ws.cfg = Config.load(str(ROOT / "configs" / "wt2_part3.json"), ["steer.every=100"])
    with pytest.raises(ValueError, match="written for other settings"):
        render_system_prompt(ws)


def test_claude_has_no_cap_but_the_rule_keeps_it(cfg, corpus) -> None:
    from tawsp.proposers import JumpProposer
    from tawsp.selection import steer_round
    from tawsp.trainer import Trainer

    ws2, _, _ = _workspace(cfg, corpus, uncapped=True)
    assert "scale_to_cap" not in str([t for t in ws2.specs if t["name"] == "submit_candidate"])
    res, err = ws2.call("submit_candidate", {"edits": [{"matrix": "L0.attn.q", "B": "10 * S[0] * U[:, 0:1]", "A": "Vt[0:1, :]"}],
                                             "rationale": "replace the query matrix"})
    assert not err and res["norms"]["L0.attn.q"]["relative_to_W"] > 1.0  # far beyond the old 5% cap
    c = steer_cfg(cfg)
    c.steer.uncapped = True
    tr = Trainer(c, corpus, 0, "cpu")
    anchor = current_weights(tr.model)
    tr.run_steps(20)
    rec = steer_round(tr, JumpProposer(), c, 0, 2, [], anchor_step=0, anchor_weights=anchor)
    assert rec["capped"] and rec["max_relative_change"] == pytest.approx(c.edit.rho, rel=1e-5)  # the rule keeps its cap

# ----------------------------------------------------------------------------- gradients, AdamW's state, position rows


def test_the_gradient_average_only_reads_and_survives_a_resume(cfg, corpus) -> None:
    from tawsp.model import POSITION_MATRIX
    from tawsp.trainer import Trainer

    c, n = steer_cfg(cfg), corpus.context
    plain, tracked = Trainer(c, corpus, 0, "cpu"), Trainer(c, corpus, 0, "cpu")
    tracked.track_gradients(n, 20)
    seen: list[dict[str, torch.Tensor]] = []

    def grab(t) -> None:  # the gradients AdamW just used
        g = {k: p.grad.detach().double().clone() for k, p in t.editable.items()}
        seen.append({**g, POSITION_MATRIX: t.model.wpe.weight.grad[:n].detach().double().clone()})

    plain.run_steps(30)
    tracked.run_steps(30, on_step=grab)
    assert all(torch.equal(a, b) for a, b in zip(plain.model.state_dict().values(), tracked.model.state_dict().values()))
    avg, k = tracked.grad_average()
    assert k == 20 and set(avg) == set(seen[0])
    for name, g in avg.items():  # the mean over the last 20 updates
        np.testing.assert_allclose(g, (sum(x[name] for x in seen[10:]) / 20).numpy(), rtol=1e-5, atol=1e-9)
    again = Trainer(c, corpus, 0, "cpu")
    again.track_gradients(n, 20)
    again.restore(tracked.snapshot())
    back, _ = again.grad_average()
    assert all(np.array_equal(back[x], avg[x]) for x in avg)
    assert plain.grad_average() is None and "grad_track" not in plain.snapshot().diag  # off: nothing changes


def test_claude_gets_gradients_adams_state_and_the_position_rows(cfg, corpus) -> None:
    import copy

    from tawsp.editor.prompts import render_round_brief
    from tawsp.editor.workspace import EditorWorkspace
    from tawsp.model import POSITION_MATRIX, editable_matrices
    from tawsp.patches import apply_patch, verify_applied_difference
    from tawsp.proposers import RoundContext
    from tawsp.trainer import Trainer, states_equal

    c, n = steer_cfg(cfg, margin=0.05), corpus.context
    c.steer.uncapped = c.steer.gradients = c.steer.positions = True
    c.edit.max_rank, c.edit.max_matrices = c.model.d_model, 3
    c.optim.schedule, c.optim.warmup_steps = "constant", 0
    tr = Trainer(c, corpus, 0, "cpu")
    tr.track_gradients(n, c.steer.path_every)
    path = {}
    for _ in range(30):
        if tr.step % 10 == 0:
            path[tr.step] = {k: w.astype(np.float32) for k, w in current_weights(tr.model, n).items()}
        before = current_weights(tr.model, n)
        tr.train_step()
    s0 = tr.snapshot()
    ctx = RoundContext(tr, c, tr.step, 1, 2, 0, [], None, "claude_steer", anchor_step=20, anchor_weights=path[20],
                       steer=True, path=path, alarm=None, watcher=True)
    ws = EditorWorkspace(ctx, source="llm")
    assert states_equal(s0, tr.snapshot())  # reading the gradients and AdamW's state changes nothing
    assert ws.weights[POSITION_MATRIX].shape == (n, c.model.d_model) and ws.gavg_updates == 10
    # G: the gradient of the mean training loss over the probe batches, at the current weights (no dropout)
    m = copy.deepcopy(tr.model).eval()
    batches = [ws._probe_batch(j) for j in range(len(ws.probe_idx))]
    total = sum(b.shape[0] * (b.shape[1] - 1) for b in batches)
    (sum(m.loss_sum(b)[0] for b in batches) / total).backward()
    for name, p in [*editable_matrices(m).items(), (POSITION_MATRIX, m.wpe.weight)]:
        want = (p.grad[:n] if name == POSITION_MATRIX else p.grad).double().numpy()
        np.testing.assert_allclose(ws.grads[name], want, rtol=1e-4, atol=1e-8)
    # P: the step AdamW's latest update applied, without weight decay
    for name, p in [("L0.attn.q", editable_matrices(tr.model)["L0.attn.q"]), (POSITION_MATRIX, tr.model.wpe.weight)]:
        wd = next(g["weight_decay"] for g in tr.optimizer.param_groups if any(q is p for q in g["params"]))
        moved = ws.weights[name] - before[name] * (1 - c.optim.lr * wd)
        assert np.linalg.norm(ws.adam["P"][name] - moved) <= 1e-3 * np.linalg.norm(moved)
    # every new variable works in a push, and the position rows the student uses can be edited
    res, err = ws.call("submit_candidate", {"edits": [
        {"matrix": POSITION_MATRIX, "B": "-0.01 * norm(W) * G / norm(G)", "A": "eye(d_model)"},
        {"matrix": "L0.attn.q", "B": "100 * P + 0 * (Gavg + m + v + GU @ diag(GS) @ GVt)", "A": "eye(d_model)"}],
        "rationale": "use the new variables"})
    assert not err and ws.done, res
    push = ws.candidates[0]
    sd0 = {k: v.detach().clone() for k, v in tr.model.state_dict().items()}
    w0 = current_weights(tr.model, n)
    apply_patch(tr.model, push)
    sd1 = {k: v.detach().clone() for k, v in tr.model.state_dict().items()}
    assert verify_applied_difference(sd0, sd1, push, tr.model, c.edit, w0, capped=False) == []
    assert torch.equal(sd1["wpe.weight"][n:], sd0["wpe.weight"][n:]) and not torch.equal(sd1["wpe.weight"][:n], sd0["wpe.weight"][:n])
    # the editor is not told how long the run lasts or how many rounds it gets
    brief = render_round_brief(ws)
    assert "of T" not in brief and "updates left" not in brief and "next at" not in brief and POSITION_MATRIX in brief
    assert not {"total_steps_T", "updates_remaining_after_this_round", "rounds_total"} & set(ws.get_training_diagnostics())
    lm = ws.list_matrices()
    assert lm["matrices"][-1]["name"] == POSITION_MATRIX and "position_embedding_row_norm_mean" not in lm["uneditable_parameter_summary"]
    # nothing Claude sees calls the uneditable parameters frozen: training still updates them
    assert "frozen" not in json.dumps(ws.specs).lower() and "not frozen" in lm["uneditable_note"]
    assert "frozen" not in json.dumps(lm).lower().replace("not frozen", "")


def test_part3_formulas_have_sin_cos_pi_and_a_longer_limit(cfg, corpus) -> None:
    from tawsp.expr import ExprError, evaluate_array

    ws, _, _ = _workspace(cfg, corpus)
    pad = " + 0.000000000000000000000000000000000000000 * arange(d_model)" * 100  # ~6,300 characters in all
    res, err = ws.call("submit_candidate", {"edits": [{"matrix": "L0.attn.q", "B": "0.001 * cos(2 * pi() * arange(d_model) / 7)" + pad,
                                                       "A": "sin(pi() / 2 * ones(d_model))"}], "rationale": "a wave"})
    assert not err, res
    D = ws.candidates[0].edits[0].delta()
    np.testing.assert_allclose(D[:, 0], 0.001 * np.cos(2 * np.pi * np.arange(D.shape[0]) / 7), atol=1e-12)
    with pytest.raises(ExprError, match="unknown"):
        evaluate_array("sin(1.0)", {})  # Part 1's language is unchanged
    with pytest.raises(ExprError, match="longer than 4000"):
        evaluate_array("1" + " + 1" * 1500, {})


def test_part3_asks_claude_code_for_thinking_summaries(cfg) -> None:
    from tawsp.editor.claude_code import ClaudeCodeEditor

    ed = ClaudeCodeEditor(cfg)
    on = ed._command("claude", "sys", "brief", Path("m.json"), ["get_path"], summaries=True)
    assert on[on.index("--thinking-display") + 1] == "summarized"
    assert "--thinking-display" not in ed._command("claude", "sys", "brief", Path("m.json"), ["get_path"])


def test_thinking_counts_as_activity_and_is_throttled(tmp_path) -> None:
    from tawsp.editor.live import LiveLog

    log = LiveLog(tmp_path / "live.jsonl", echo=False)
    tick = lambda n: log.editor_event({"type": "system", "subtype": "thinking_tokens", "estimated_tokens": n}, "claude_code")  # noqa: E731
    tick(100)
    tick(200)  # within 20 s of the last one: not written
    log._think_at -= 60  # as if a minute passed
    tick(5000)
    recs = [json.loads(x) for x in (tmp_path / "live.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["tokens"]) for r in recs] == [("thinking", 100), ("thinking", 5000)]
    log.editor_event({"type": "assistant", "message": {"content": []}}, "claude_code")
    assert log._think_tokens is None  # a message or tool call ends the stretch


def test_the_new_switches_leave_the_rule_alone(cfg, corpus, root) -> None:
    c = steer_cfg(cfg)
    on = c.copy()
    on.steer.gradients = on.steer.positions = True
    run_policy(c, "rule_steer", 3, out_root=root / "off", corpus=corpus, device="cpu", verbose=False)
    run_policy(on, "rule_steer", 3, out_root=root / "on", corpus=corpus, device="cpu", verbose=False)
    a = torch.load(root / "off" / "tiny" / "rule_steer" / "seed_3" / "final_model.pt")
    b = torch.load(root / "on" / "tiny" / "rule_steer" / "seed_3" / "final_model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)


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


def test_the_second_reading_uses_the_value_just_before_a_push() -> None:
    from tawsp.steer_report import curve

    rows = [{"step": 0, "phase": "init", "audit_nll": 9.0}, {"step": 50, "phase": "train", "audit_nll": 6.0},
            {"step": 50, "phase": "post_round", "audit_nll": 6.5}, {"step": 100, "phase": "final", "audit_nll": 5.0}]
    assert curve(rows, "audit_nll") == ([0, 50, 100], [9.0, 6.5, 5.0])  # the rule: the value after the push
    assert curve(rows, "audit_nll", before_push=True) == ([0, 50, 100], [9.0, 6.0, 5.0])
    plain = _rows([10, 8, 7, 6, 5.5, 5.2, 5.0])
    spiky = _rows([10, 8, 6.5, 5.6, 5.1, 4.9, 4.8])
    for r in spiky[2::2]:  # a push at every other evaluation; right after it the loss is briefly much higher
        r.update(phase="train")
    spiky += [{"step": r["step"], "phase": "post_round", "audit_nll": r["audit_nll"] + 1.0, "sel_nll": r["sel_nll"] + 1.0}
              for r in spiky[2:5:2]]
    assert lead(spiky, plain, before_push=True)["updates_sooner"] == lead(_rows([10, 8, 6.5, 5.6, 5.1, 4.9, 4.8]), plain)["updates_sooner"]
    assert lead(spiky, plain)["updates_sooner"] < lead(spiky, plain, before_push=True)["updates_sooner"]


def test_the_app_shows_a_part3_round_its_run_and_what_the_editor_was_given(cfg, corpus, root, monkeypatch) -> None:
    import tawsp.experiments as ex
    from tawsp.ui.server import State

    c = steer_cfg(cfg, margin=0.05)
    real = ex.watch_check
    monkeypatch.setattr(ex, "watch_check", lambda log, p, s, m: {**real(log, p, s, m), "alarm": s == 30})
    for cond in ("adamw", "claude_steer"):
        run_policy(c, cond, 5, out_root=root, corpus=corpus, device="cpu", verbose=False)
    # the archive of a Claude Code round keeps what it was sent; the scripted stand-in does not, so add one by hand
    from tawsp.editor.prompts import render_system_prompt

    from tawsp.editor.prompts import STEER_TEMPLATE

    first_two = "\n\n".join(STEER_TEMPLATE.split("\n\n")[:2])
    rd = root / "tiny" / "claude_steer" / "seed_5" / "rounds" / "step_20"
    (rd / "editor_transcript.json").write_text(json.dumps({"meta": {"backend": "claude_code"}, "system": first_two,
                                                           "brief": "Round 1 at update 20 of T = 60.", "tools": [{"name": "get_path", "description": "The weight path."}]}))
    st = State(root, ROOT / "configs" / "wt2_part3.json", ROOT / "protocol" / "frozen_protocol.json")
    R = st.round("tiny/claude_steer/seed_5/rounds/step_20")
    assert R["steer"] and R["round"]["pushed"]
    run = R["run"]
    assert [(r["step"], r["kind"], r["pushed"]) for r in run["rounds"]] == [(20, "scheduled", True), (30, "alarm", False), (40, "scheduled", True)]
    assert run["T"] == 60 and run["every"] == 20 and run["done"] and run["curve"] and len(run["lead"]) == len(run["curve"]) + 1
    P = R["prompt"]
    assert [p["text"][:9] for p in P["paragraphs"]] == ["# WEIGHT-", "## 1. MIS"] and not any(p["part3"] for p in P["paragraphs"])
    assert P["off_tools"] == ["probe_patch"] and P["tools"][0]["name"] == "get_path"
    listed = {r["id"]: r for r in st.round_dirs()}
    assert listed["tiny/claude_steer/seed_5/rounds/step_30"]["extra"] and not listed["tiny/claude_steer/seed_5/rounds/step_20"]["extra"]
    assert listed["tiny/claude_steer/seed_5/rounds/step_20"]["kept"] is True and listed["tiny/claude_steer/seed_5/rounds/step_30"]["kept"] is False


def test_step12_shows_the_last_decision_and_the_lead_while_claude_runs(cfg, corpus, tmp_path) -> None:
    from tawsp.ui.plan import Plan

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "wt2_main.json").write_text('{"study": {"name": "wt2_main", "eval_seeds": [1, 2]}}')
    runs = tmp_path / "runs"
    c = steer_cfg(cfg, margin=0.05)
    c.study.name = "wt2_part3_practice"
    for cond in ("adamw", "claude_steer"):
        run_policy(c, cond, 201, out_root=runs, corpus=corpus, device="cpu", verbose=False)
    run_dir = runs / "wt2_part3_practice" / "claude_steer" / "seed_201"
    plan = Plan(tmp_path, runs, tmp_path / "configs" / "wt2_main.json", Path("protocol/frozen_protocol.json"), docker_checks=False)
    facts, rid = plan._steer_facts(run_dir)
    labels = [f["label"] for f in facts]
    assert labels[0] == "Now" and labels[1] == "Last decision" and labels[2] in ("Ahead of plain training", "Behind plain training")
    assert facts[1]["text"].startswith("update 40: pushed") and "Claude never sees this" in facts[2]["text"]
    assert rid == "wt2_part3_practice/claude_steer/seed_201/rounds/step_40"
