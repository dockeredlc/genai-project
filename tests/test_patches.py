import numpy as np
import pytest
import torch

from tawsp.model import build_model
from tawsp.patches import (
    MatrixEdit,
    Patch,
    apply_patch,
    check_patch,
    current_weights,
    load_patches,
    rescale_edit,
    save_patches,
    verify_applied_difference,
)


@pytest.fixture
def setup(cfg):
    m = build_model(cfg.model, 0)
    return m, current_weights(m)


def _edit(W, name, r=2, frac=0.5, rho=0.05, seed=0):
    rng = np.random.default_rng(seed)
    e = MatrixEdit(name, rng.standard_normal((W[name].shape[0], r)), rng.standard_normal((r, W[name].shape[1])))
    return rescale_edit(e, W[name], rho, frac)


def test_valid_patch(cfg, setup):
    _, W = setup
    p = Patch([_edit(W, "L0.attn.q"), _edit(W, "L1.mlp.fc", r=1)])
    chk = check_patch(p, W, cfg.edit)
    assert chk.ok, chk.errors
    assert abs(chk.norms["L0.attn.q"]["fraction_of_cap"] - 0.5) < 1e-9
    assert chk.norms["L1.mlp.fc"]["numerical_rank"] == 1


@pytest.mark.parametrize(
    "make,needle",
    [
        (lambda W: Patch([_edit(W, "L0.attn.q", frac=1.0)] + [MatrixEdit("L0.attn.k", np.ones((16, 1)), np.ones((1, 16)))]), "exceeds the cap"),
        (lambda W: Patch([MatrixEdit("L0.attn.q", np.ones((15, 1)), np.ones((1, 16)))]), "need B"),
        (lambda W: Patch([MatrixEdit("L0.attn.q", np.ones((16, 3)) * 1e-6, np.ones((3, 16)))]), "inner dimension"),
        (lambda W: Patch([_edit(W, n) for n in ("L0.attn.q", "L0.attn.k", "L0.attn.v")]), "at most 2"),
        (lambda W: Patch([_edit(W, "L0.attn.q"), _edit(W, "L0.attn.q", seed=1)]), "appears twice"),
        (lambda W: Patch([MatrixEdit("wte", np.zeros((1, 1)), np.zeros((1, 1)))]), "not an editable"),
        (lambda W: Patch([MatrixEdit("L0.attn.q", np.full((16, 1), np.nan), np.ones((1, 16)))]), "non-finite"),
        (lambda W: Patch([MatrixEdit("L0.attn.q", np.zeros((16, 1)), np.ones((1, 16)))]), "exactly zero"),
    ],
)
def test_inadmissible(cfg, setup, make, needle):
    _, W = setup
    chk = check_patch(make(W), W, cfg.edit)
    assert not chk.ok
    assert any(needle in e for e in chk.errors), chk.errors


def test_rescale_hits_fraction_inside_cap(setup):
    _, W = setup
    e = _edit(W, "L1.mlp.proj", frac=1.0, rho=0.05)
    fro = np.linalg.norm(e.delta())
    cap = 0.05 * np.linalg.norm(W["L1.mlp.proj"])
    assert fro <= cap and abs(fro / cap - 1) < 1e-9


def test_apply_and_tensor_audit(cfg, setup):
    m, W = setup
    p = Patch([_edit(W, "L0.mlp.fc"), _edit(W, "L1.attn.o", r=1)])
    before = {k: v.clone() for k, v in m.state_dict().items()}
    apply_patch(m, p)
    after = {k: v.clone() for k, v in m.state_dict().items()}
    assert verify_applied_difference(before, after, p, m, cfg.edit, W) == []
    # undeclared change is caught
    with torch.no_grad():
        m.blocks[1].ln_2.weight.mul_(1.01)
    tampered = {k: v.clone() for k, v in m.state_dict().items()}
    probs = verify_applied_difference(before, tampered, p, m, cfg.edit, W)
    assert any("non-target" in x for x in probs)
    # a declared matrix changed by a full-rank amount is caught
    m2 = build_model(cfg.model, 0)
    b2 = {k: v.clone() for k, v in m2.state_dict().items()}
    with torch.no_grad():
        m2.blocks[0].mlp.fc.weight.add_(torch.randn_like(m2.blocks[0].mlp.fc.weight) * 1e-4)
    a2 = {k: v.clone() for k, v in m2.state_dict().items()}
    probs = verify_applied_difference(b2, a2, Patch([_edit(W, "L0.mlp.fc")]), m2, cfg.edit, W)
    assert any("rank" in x for x in probs)


def test_save_load_roundtrip(tmp_path, setup):
    _, W = setup
    ps = [Patch([_edit(W, "L0.attn.v")], source="llm", patch_id="a", meta={"rationale": "r"}), Patch([_edit(W, "L1.mlp.fc"), _edit(W, "L1.attn.k")], patch_id="b")]
    save_patches(tmp_path / "pool", ps)
    back = load_patches(tmp_path / "pool")
    assert [p.patch_id for p in back] == ["a", "b"] and back[0].meta["rationale"] == "r"
    for p, q in zip(ps, back):
        for e, f in zip(p.edits, q.edits):
            assert e.matrix == f.matrix and np.array_equal(e.B, f.B) and np.array_equal(e.A, f.A)
