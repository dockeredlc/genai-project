import numpy as np
import torch

from tawsp.patches import apply_patch, check_patch, current_weights
from tawsp.proposers import GradientProposer, RandomProposer, RoundContext, sign_flip, svd_randomize
from tawsp.trainer import Trainer
from tawsp.data import probe_indices


def _ctx(tr, cfg, step=None):
    return RoundContext(tr, cfg, tr.step if step is None else step, 0, 1, 5, [], None, tag="t")


def test_random_proposer(cfg, corpus):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(5)
    W = current_weights(tr.model)
    a = RandomProposer().propose(_ctx(tr, cfg)).patches
    b = RandomProposer().propose(_ctx(tr, cfg)).patches
    assert len(a) == cfg.edit.max_candidates
    for p, q, frac in zip(a, b, cfg.edit.magnitudes):
        chk = check_patch(p, W, cfg.edit)
        assert chk.ok and 1 <= len(p.edits) <= 2
        assert all(abs(v["fraction_of_cap"] - frac) < 1e-6 for v in chk.norms.values())
        assert all(np.array_equal(e.B, f.B) for e, f in zip(p.edits, q.edits))
    c = RandomProposer().propose(_ctx(tr, cfg, step=6)).patches
    assert any(not np.array_equal(p.edits[0].B, q.edits[0].B) or p.matrices != q.matrices for p, q in zip(a, c))


def test_gradient_proposer_descends(cfg, corpus):
    tr = Trainer(cfg, corpus, 1, "cpu")
    tr.run_steps(10)
    W = current_weights(tr.model)
    res = GradientProposer().propose(_ctx(tr, cfg))
    assert tr.ledger.buckets["proposal_backward"].count == 1
    top = res.info["selected_matrices"]
    rel = res.info["rel_grad_norm"]
    assert sorted(rel, key=lambda n: -rel[n])[:2] == top
    for p in res.patches:
        chk = check_patch(p, W, cfg.edit)
        assert chk.ok and p.matrices == top
    # the smallest gradient patch lowers the loss on the batch it was computed from
    idx = probe_indices(corpus.train_blocks.shape[0], cfg.edit.probe_batch_size, tr.seed, "gradient-control", tr.step, 0)
    batch = corpus.train_batch(idx, "cpu")
    tr.model.eval()
    with torch.no_grad():
        s0, n = tr.model.loss_sum(batch)
        apply_patch(tr.model, res.patches[0])
        s1, _ = tr.model.loss_sum(batch)
    assert s1 < s0


def test_svd_randomize_preserves_location_and_spectrum(cfg, corpus):
    tr = Trainer(cfg, corpus, 2, "cpu")
    p = RandomProposer().propose(_ctx(tr, cfg)).patches[2]
    q = svd_randomize(p, np.random.default_rng(0))
    assert q.matrices == p.matrices and q.meta["parent"] == p.patch_id
    for e, f in zip(p.edits, q.edits):
        se = np.linalg.svd(e.delta(), compute_uv=False)[:2]
        sf = np.linalg.svd(f.delta(), compute_uv=False)[:2]
        assert np.allclose(se, sf)
        cos = abs(np.sum(e.delta() * f.delta())) / (np.linalg.norm(e.delta()) * np.linalg.norm(f.delta()))
        assert cos < 0.9
    n = sign_flip(p)
    assert np.allclose(n.edits[0].delta(), -p.edits[0].delta())
