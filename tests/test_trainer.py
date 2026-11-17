import numpy as np
import torch

from tawsp.patches import MatrixEdit, Patch, apply_patch, current_weights, rescale_edit
from tawsp.trainer import Trainer, load_state_file, states_equal


def test_exact_noop_continuation(cfg, corpus):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(7)
    s = tr.snapshot()
    tr.run_steps(6)
    a = tr.snapshot()
    tr.restore(s)
    tr.run_steps(6)
    assert states_equal(a, tr.snapshot())


def test_matches_uninterrupted_training(cfg, corpus):
    a = Trainer(cfg, corpus, 1, "cpu")
    a.run_steps(13)
    b = Trainer(cfg, corpus, 1, "cpu")
    b.run_steps(5)
    s = b.snapshot()
    b.run_steps(3)  # wander off, then come back
    b.restore(s)
    b.run_steps(8)
    assert states_equal(a.snapshot(), b.snapshot())


def test_branch_independence_and_snapshot_isolation(cfg, corpus):
    tr = Trainer(cfg, corpus, 2, "cpu")
    tr.run_steps(5)
    s = tr.snapshot()
    ref = {k: v.clone() for k, v in s.optim["state"][0].items()}
    tr.run_steps(4)
    first = tr.snapshot()
    tr.restore(s)
    W = current_weights(tr.model)
    e = rescale_edit(MatrixEdit("L0.mlp.fc", np.ones((32, 1)), np.ones((1, 16))), W["L0.mlp.fc"], 0.05, 1.0)
    apply_patch(tr.model, Patch([e]))
    tr.run_steps(4)
    edited = tr.snapshot()
    tr.restore(s)
    tr.run_steps(4)
    assert states_equal(first, tr.snapshot())
    assert not states_equal(first, edited)
    for k, v in ref.items():  # AdamW moments in the snapshot were never aliased/mutated
        assert torch.equal(v, s.optim["state"][0][k])


def test_minibatches_and_dropout_identical_across_branches(cfg, corpus):
    a = Trainer(cfg, corpus, 3, "cpu")
    b = Trainer(cfg, corpus, 3, "cpu")
    assert all(np.array_equal(a.sampler.indices(k), b.sampler.indices(k)) for k in range(20))
    torch.manual_seed(999)  # unrelated global RNG use must not matter
    la = [a.train_step() for _ in range(3)]
    lb = [b.train_step() for _ in range(3)]
    assert la == lb


def test_save_load_resume(tmp_path, cfg, corpus):
    a = Trainer(cfg, corpus, 4, "cpu")
    a.run_steps(6)
    a.save(tmp_path / "s.pt")
    a.run_steps(5)
    b = Trainer(cfg, corpus, 4, "cpu")
    b.load(tmp_path / "s.pt")
    assert b.step == 6 and load_state_file(tmp_path / "s.pt").step == 6
    b.run_steps(5)
    assert states_equal(a.snapshot(), b.snapshot())


def test_ledger_and_logs(cfg, corpus):
    tr = Trainer(cfg, corpus, 5, "cpu")
    tr.run_steps(20)
    assert tr.ledger.buckets["main_step"].count == 20
    tokens = cfg.train.batch_size * corpus.context
    assert tr.ledger.buckets["main_step"].token_passes == 20 * 3 * tokens
    assert [e["step"] for e in tr.train_log] == [10, 20]
    assert set(tr.train_log[0]["grad_norm"]) == set(tr.editable)
    assert tr.lr_at(0) == tr.lr_at(1000) == cfg.optim.lr
