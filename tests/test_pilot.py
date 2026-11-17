import numpy as np

from tawsp.config import Config
from tawsp.patches import check_patch
from tawsp.pilot import trajectory_patches


def test_trajectory_patches_follow_the_path_within_limits():
    rng = np.random.default_rng(0)
    cfg = Config()
    cfg.edit.rho, cfg.edit.max_rank, cfg.edit.max_matrices = 0.1, 2, 2
    names = ["L0.attn.q", "L0.attn.k", "L1.mlp.fc"]
    shapes = {"L0.attn.q": (8, 8), "L0.attn.k": (8, 8), "L1.mlp.fc": (16, 8)}
    W_prev = {n: rng.standard_normal(shapes[n]) for n in names}
    move = {n: 0.01 * rng.standard_normal(shapes[n]) for n in names}
    move["L1.mlp.fc"] += np.outer(rng.standard_normal(16), rng.standard_normal(8))  # moved most, mostly rank 1
    move["L0.attn.k"] *= 30
    W_now = {n: W_prev[n] + move[n] for n in names}

    patches = trajectory_patches(cfg, W_now, W_prev, step=1000)
    assert [p.meta["fraction"] for p in patches] == cfg.edit.magnitudes[: cfg.edit.max_candidates]
    for p in patches:
        assert set(p.matrices) == {"L1.mlp.fc", "L0.attn.k"}  # the two that moved most
        assert check_patch(p, W_now, cfg.edit).ok
        for e in p.edits:
            d = e.delta()
            assert np.linalg.matrix_rank(d, tol=1e-9) <= 2
            assert np.linalg.norm(d) <= p.meta["fraction"] * cfg.edit.rho * np.linalg.norm(W_now[e.matrix]) + 1e-12
            cos = float((d * move[e.matrix]).sum() / (np.linalg.norm(d) * np.linalg.norm(move[e.matrix])))
            assert cos > 0.5  # continues in the direction training was going
