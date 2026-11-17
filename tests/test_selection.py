import numpy as np
import pytest

from tawsp.patches import Patch, apply_patch, current_weights
from tawsp.proposers import ProposalResult, Proposer, RandomProposer
from tawsp.selection import history_entry, run_round, select_index
from tawsp.trainer import Trainer, states_equal


def test_select_index_ties_favor_noop():
    assert select_index([1.0, 1.0, 2.0]) == 0
    assert select_index([1.0, 0.9, 0.8]) == 2
    assert select_index([1.0, 0.8, 0.8]) == 1  # first of tied edits
    assert select_index([1.0, 0.999], tie_margin=0.01) == 0
    assert select_index([1.0, 1.5, 3.0]) == 0


class _FixedProposer(Proposer):
    name = "fixed"

    def __init__(self, patches):
        self.patches = patches

    def propose(self, ctx):
        return ProposalResult(self.patches)


class _Mutator(Proposer):
    name = "mutator"

    def propose(self, ctx):
        ctx.trainer.run_steps(1)
        return ProposalResult([])


def _evals(corpus):
    return {k: corpus.evals[k] for k in ("selection", "audit")}


def test_lookahead_round_retains_winning_branch(cfg, corpus, tmp_path):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(10)
    s = tr.snapshot()
    rec = run_round(tr, RandomProposer(), cfg, _evals(corpus), 5, 0, 3, [], tmp_path / "r")
    assert tr.step == 15
    cands = rec["candidates"]
    win = cands[rec["winner_index"]]
    assert win["criterion"] <= cands[0]["criterion"]
    assert all(win["criterion"] <= c["criterion"] or c["index"] == 0 for c in cands if not c.get("excluded"))
    # replay the winning branch independently
    ref = Trainer(cfg, corpus, 0, "cpu")
    ref.restore(s)
    if rec["accepted_edit"]:
        from tawsp.patches import load_patches

        pool = load_patches(tmp_path / "r" / "proposals")
        apply_patch(ref.model, pool[rec["winner_index"] - 1])
    ref.run_steps(5)
    assert states_equal(ref.snapshot(), tr.snapshot())
    # accounting: winner's 5 steps are main steps, the other branches' are rejected
    n = rec["n_candidates"] + 1
    assert tr.ledger.buckets["main_step"].count == 15
    assert tr.ledger.buckets["rejected_branch_step"].count == (n - 1) * 5
    assert (tmp_path / "r" / "round.json").exists() and (tmp_path / "r" / "proposals.npz").exists()


def test_immediate_round(cfg, corpus):
    tr = Trainer(cfg, corpus, 1, "cpu")
    tr.run_steps(10)
    s = tr.snapshot()
    W = current_weights(tr.model)
    rec = run_round(tr, RandomProposer(), cfg, _evals(corpus), 0, 0, 3, [])
    assert tr.step == 10
    assert tr.ledger.buckets["rejected_branch_step"].count == 0
    if not rec["accepted_edit"]:
        assert states_equal(s, tr.snapshot())
    else:
        now = current_weights(tr.model)
        changed = [n for n in W if not np.array_equal(W[n], now[n])]
        assert set(changed) == set(rec["winner"]["matrices"])


def test_empty_pool_equals_plain_training(cfg, corpus):
    a = Trainer(cfg, corpus, 2, "cpu")
    a.run_steps(20)
    b = Trainer(cfg, corpus, 2, "cpu")
    b.run_steps(10)
    rec = run_round(b, _FixedProposer([]), cfg, _evals(corpus), 5, 0, 1, [])
    assert not rec["accepted_edit"] and b.step == 15
    b.run_steps(5)
    assert states_equal(a.snapshot(), b.snapshot())


def test_harmful_patch_is_rejected(cfg, corpus):
    tr = Trainer(cfg, corpus, 3, "cpu")
    tr.run_steps(30)
    W = current_weights(tr.model)
    from tawsp.patches import MatrixEdit, rescale_edit

    # flip the dominant direction of every MLP input matrix at the cap: should hurt
    bad = []
    for n in ("L0.mlp.fc", "L1.mlp.fc"):
        U, S, Vt = np.linalg.svd(W[n], full_matrices=False)
        bad.append(Patch([rescale_edit(MatrixEdit(n, -U[:, :1] * S[0], Vt[:1]), W[n], 1.0, 1.0)], patch_id=n))
    cfg.edit.rho = 1.0
    rec = run_round(tr, _FixedProposer(bad), cfg, _evals(corpus), 0, 0, 1, [])
    assert not rec["accepted_edit"]


def test_proposer_must_not_touch_trainer(cfg, corpus):
    tr = Trainer(cfg, corpus, 4, "cpu")
    tr.run_steps(3)
    with pytest.raises(RuntimeError, match="modified the trainer"):
        run_round(tr, _Mutator(), cfg, _evals(corpus), 2, 0, 1, [])


def test_history_hides_heldout_scores(cfg, corpus):
    tr = Trainer(cfg, corpus, 5, "cpu")
    tr.run_steps(10)
    rec = run_round(tr, RandomProposer(), cfg, _evals(corpus), 2, 0, 1, [])
    h = history_entry(rec)
    text = str(h)
    assert "nll" not in text and "criterion" not in text and "G_" not in text


def test_paired_se_recorded_and_significance_gate(cfg, corpus):
    tr = Trainer(cfg, corpus, 6, "cpu")
    tr.run_steps(10)
    s = tr.snapshot()
    rec = run_round(tr, RandomProposer(), cfg, _evals(corpus), 3, 0, 1, [])
    noop = rec["candidates"][0]
    for c in rec["candidates"][1:]:
        assert abs(c["improvement"] - (noop["criterion"] - c["criterion"])) < 1e-9
        assert c["improvement_se"] > 0
    cfg.edit.tie_z = 1e9  # nothing can be significant at this threshold
    tr.restore(s)
    rec2 = run_round(tr, RandomProposer(), cfg, _evals(corpus), 3, 0, 1, [])
    assert not rec2["accepted_edit"] and rec2["immediate_choice_same_pool"] == 0


def test_diverging_candidate_is_excluded_not_fatal(cfg, corpus):
    tr = Trainer(cfg, corpus, 7, "cpu")
    tr.run_steps(10)
    calls = {"n": 0}
    real = tr.run_steps

    def second_branch_diverges(n, category="main_step", on_step=None):
        calls["n"] += 1
        if calls["n"] == 2:  # branch 0 is the no-op, branch 1 the first candidate
            raise FloatingPointError("non-finite training loss (injected)")
        return real(n, category, on_step)

    tr.run_steps = second_branch_diverges
    rec = run_round(tr, RandomProposer(), cfg, _evals(corpus), 3, 0, 1, [])
    c = rec["candidates"][1]
    assert c.get("excluded") and "non-finite" in c.get("diverged", "")
    assert rec["winner_index"] != 1 and tr.step == 13
    assert len([x for x in rec["candidates"] if not x.get("excluded")]) == len(rec["candidates"]) - 1


def test_diverging_noop_is_fatal(cfg, corpus):
    tr = Trainer(cfg, corpus, 8, "cpu")
    tr.run_steps(10)

    def boom(n, category="main_step", on_step=None):
        raise FloatingPointError("no-op diverged")

    tr.run_steps = boom
    with pytest.raises(FloatingPointError):
        run_round(tr, RandomProposer(), cfg, _evals(corpus), 3, 0, 1, [])
