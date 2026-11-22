"""Jump baseline in Experiments A and B, the movement anchor, and the evaluation-seed guard."""

import numpy as np
import pytest

from tawsp.config import CONDITIONS, CORE_CONDITIONS, NON_LLM_CONDITIONS
from tawsp.experiments import run_policy, run_shared
from tawsp.patches import check_patch, current_weights, load_patches
from tawsp.proposers import JumpProposer, RandomProposer, RoundContext, make_proposer
from tawsp.selection import KEPT_WEIGHTS_KEY, run_round
from tawsp.trainer import Trainer
from tawsp.utils import read_json


def _evals(corpus):
    return {k: corpus.evals[k] for k in ("selection", "audit")}


def test_jump_conditions_are_registered():
    assert CONDITIONS["jump_lookahead"]["proposer"] == "jump" and CONDITIONS["jump_lookahead"]["horizon"] == "lookahead"
    assert CONDITIONS["jump_immediate"]["proposer"] == "jump" and CONDITIONS["jump_immediate"]["horizon"] == 0
    assert {"jump_lookahead", "jump_immediate"} <= set(CORE_CONDITIONS)
    assert "tawsp" not in NON_LLM_CONDITIONS and "jump_lookahead" in NON_LLM_CONDITIONS
    assert isinstance(make_proposer("jump", None), JumpProposer)  # type: ignore[arg-type]


def test_full_rank_jump_follows_the_run_and_respects_the_cap(cfg, corpus):
    cfg.edit.max_rank, cfg.edit.max_matrices = cfg.model.d_model, 999  # full rank, every matrix (main-study shape)
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(5)
    W_prev = current_weights(tr.model)
    tr.run_steps(10)
    W = current_weights(tr.model)
    ctx = RoundContext(tr, cfg, tr.step, 0, 3, 5, [], None, anchor_step=5, anchor_weights=W_prev)
    res = JumpProposer().propose(ctx)
    assert res.info["anchor_step"] == 5 and res.info["lag"] == 10
    assert [p.meta["fraction"] for p in res.patches] == cfg.edit.magnitudes
    for p in res.patches:
        assert p.source == "jump" and set(p.matrices) == set(W)  # all matrices
        chk = check_patch(p, W, cfg.edit)
        assert chk.ok, chk.message()
        for e in p.edits:
            move = W[e.matrix] - W_prev[e.matrix]
            d = e.delta()
            cos = float((d * move).sum() / (np.linalg.norm(d) * np.linalg.norm(move)))
            assert cos > 0.999  # full rank: exactly the movement direction
            assert np.linalg.norm(d) == pytest.approx(p.meta["fraction"] * cfg.edit.rho * np.linalg.norm(W[e.matrix]), rel=1e-6)


def test_jump_needs_an_anchor(cfg, corpus):
    tr = Trainer(cfg, corpus, 0, "cpu")
    with pytest.raises(RuntimeError, match="anchor"):
        JumpProposer().propose(RoundContext(tr, cfg, 0, 0, 3, 5, [], None))


@pytest.mark.parametrize("h", [0, 5])
def test_round_returns_the_kept_weights_at_t(cfg, corpus, h):
    tr = Trainer(cfg, corpus, 1, "cpu")
    tr.run_steps(10)
    W_t = current_weights(tr.model)
    cfg.edit.tie_z = 0.0
    rec = run_round(tr, RandomProposer(), cfg, _evals(corpus), h, 0, 3, [], None)
    kept = rec.pop(KEPT_WEIGHTS_KEY)
    if h == 0:  # immediate: the trainer now holds exactly theta_t + winning edit
        now = current_weights(tr.model)
        assert all(np.allclose(kept[n], now[n], atol=1e-6) for n in kept)
    if not rec["accepted_edit"]:
        assert all(np.array_equal(kept[n], W_t[n]) for n in kept)
    else:
        changed = {n for n in kept if not np.array_equal(kept[n], W_t[n])}
        assert changed == set(rec["winner"]["matrices"])


def test_jump_runs_in_experiment_a_with_moving_anchor(cfg, corpus, tmp_path):
    root = tmp_path / "runs"
    for cond in ("jump_lookahead", "jump_immediate"):
        s = run_policy(cfg, cond, 0, out_root=root, corpus=corpus, device="cpu", verbose=False)
        assert s["final"]["step"] == cfg.train.total_steps and s["acceptance"]["rounds"] == 3
        anchors = []
        for t in cfg.edit.rounds:
            rd = root / "tiny" / cond / "seed_0" / "rounds" / f"step_{t}"
            anchors.append(read_json(rd / "round.json")["proposal_info"]["anchor_step"])
            pool = load_patches(rd / "proposals")
            assert pool and all(p.source == "jump" for p in pool)
        assert anchors == [0, 10, 20]  # initialization, then the previous round


def test_experiment_b_jump_pool(cfg, corpus, tmp_path):
    root = tmp_path / "runs"
    run_policy(cfg, "adamw", 0, out_root=root, corpus=corpus, device="cpu", verbose=False)  # snapshots at 10, 20
    s = run_shared(cfg, 0, "jump", out_root=root, corpus=corpus, device="cpu", verbose=False)
    pool = [c for c in s["candidates"] if c["kind"] == "pool"]
    assert len(pool) == cfg.edit.max_candidates and all(c["source"] == "jump" for c in pool)
    cost = read_json(root / "tiny" / "shared" / "jump" / "seed_0" / "pool" / "proposal_cost.json")
    assert cost["info"]["anchor_step"] == 10  # previous round before shared_step = 20


def test_cli_refuses_evaluation_seeds_without_protocol():
    from tawsp.cli import main

    with pytest.raises(SystemExit, match="evaluation seeds"):
        main(["run", "--condition", "adamw", "--seed", "1"])
    with pytest.raises(SystemExit, match="evaluation seeds"):
        main(["study", "--seeds", "2-3", "--conditions", "adamw"])
    with pytest.raises(SystemExit, match="evaluation seeds"):
        main(["shared", "--pool", "jump", "--seeds", "4"])


def test_freeze_refuses_to_overwrite(cfg, corpus, tmp_path, monkeypatch):
    import tawsp.experiments as ex

    monkeypatch.setattr(ex, "prepare_corpus", lambda c: corpus)
    path = tmp_path / "protocol" / "frozen_protocol.json"
    first = ex.freeze_protocol(cfg, path)
    assert "language_reference_sha256" in first and "jump_lookahead" in first["conditions"]
    with pytest.raises(RuntimeError, match="already exists"):
        ex.freeze_protocol(cfg, path)
    second = ex.freeze_protocol(cfg, path, force=True)
    assert second["protocol_hash"] and any((path.parent / "_archive").iterdir())


def test_codex_image_is_checked_against_the_protocol(cfg, corpus, tmp_path, monkeypatch):
    import tawsp.experiments as ex

    monkeypatch.setattr(ex, "prepare_corpus", lambda c: corpus)
    cfg.editor.backend = "codex"
    monkeypatch.setattr("tawsp.editor.codex.image_provenance", lambda c: {"codex_image": c.editor.codex_image, "codex_extra_args": []})
    prot = ex.freeze_protocol(cfg, tmp_path / "p.json")
    assert ex._check_protocol(cfg, prot)["frozen"]
    other = cfg.copy()
    other.editor.codex_image = "tawsp-codex-editor:9.9.9"
    assert other.hash() == cfg.hash()  # not in the recipe hash ...
    with pytest.raises(RuntimeError, match="editor image"):  # ... but checked against the protocol
        ex._check_protocol(other, prot)
