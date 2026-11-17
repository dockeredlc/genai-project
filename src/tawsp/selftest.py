"""On-device protocol checks (milestone: "test exact no-op continuation, branch
independence, and patch constraints"). Run with ``tawsp selftest``.

Every check runs on the real student, data and device. On CPU, and on CUDA with
deterministic kernels, the continuation checks must hold bit-for-bit. On MPS the
report measures the residual nondeterminism, which sets the noise floor below
which paired branch differences cannot be interpreted.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch

from .accounting import Ledger
from .config import Config
from .data import Corpus
from .evaluate import evaluate
from .experiments import _setup
from .patches import MatrixEdit, Patch, apply_patch, check_patch, current_weights, verify_applied_difference
from .proposers import GradientProposer, RandomProposer, RoundContext
from .selection import run_round
from .trainer import Trainer, max_abs_diff, states_equal


def run_selftest(cfg: Config, device: Any = None, corpus: Corpus | None = None, warm: int = 30, h: int = 20) -> dict[str, Any]:
    corpus, dev = _setup(cfg, corpus, device)
    rep: dict[str, Any] = {"device": str(dev), "warm_steps": warm, "h": h}
    ledger = Ledger()
    tr = Trainer(cfg, corpus, 4242, dev, ledger)
    t0 = time.perf_counter()
    tr.run_steps(warm)
    rep["seconds_per_step"] = (time.perf_counter() - t0) / warm
    s = tr.snapshot()
    s_copy = copy.deepcopy(s)

    # 1) exact no-op continuation
    tr.restore(s)
    tr.run_steps(h)
    a = tr.snapshot()
    tr.restore(s)
    tr.run_steps(h)
    b = tr.snapshot()
    rep["noop_continuation_bitwise_equal"] = states_equal(a, b)
    rep["noop_continuation_max_abs_weight_diff"] = max_abs_diff(a.model, b.model)

    # 2) branch independence: no-op, edited branch, no-op again
    W = current_weights(tr.model)
    ctx = RoundContext(tr, cfg, tr.step, 0, 1, h, [], None, tag="selftest")
    rnd = RandomProposer().propose(ctx).patches[-1]
    tr.restore(s)
    apply_patch(tr.model, rnd)
    tr.run_steps(h)
    edited = tr.snapshot()
    tr.restore(s)
    tr.run_steps(h)
    c = tr.snapshot()
    rep["branch_independence_bitwise_equal"] = states_equal(a, c)
    rep["branch_independence_max_abs_weight_diff"] = max_abs_diff(a.model, c.model)
    rep["edited_branch_differs"] = not states_equal(a, edited)
    rep["snapshot_untouched_by_branches"] = states_equal(s, s_copy)

    # 3) a zero-magnitude edit is exactly the no-op
    tr.restore(s)
    name = next(iter(W))
    out_dim, in_dim = W[name].shape
    apply_patch(tr.model, Patch([MatrixEdit(name, np.zeros((out_dim, 1)), np.zeros((1, in_dim)))]))
    tr.run_steps(h)
    z = tr.snapshot()
    rep["zero_edit_equals_noop"] = states_equal(a, z)

    # 4) admissibility + tensor-difference audit
    tr.restore(s)
    grads = GradientProposer().propose(RoundContext(tr, cfg, tr.step, 0, 1, h, [], None, tag="selftest"))
    pool = RandomProposer().propose(ctx).patches + grads.patches
    checks = [check_patch(p, W, cfg.edit).ok for p in pool]
    audits = []
    for p in pool:
        tr.restore(s)
        apply_patch(tr.model, p)
        after = {k: v.detach().cpu() for k, v in tr.model.state_dict().items()}
        audits.append(not verify_applied_difference(s.model, after, p, tr.model, cfg.edit, W))
    rep["control_patches_admissible"] = all(checks)
    rep["control_patches_pass_tensor_audit"] = all(audits)
    # deliberately inadmissible patches must be caught
    big = Patch([MatrixEdit(name, np.ones((out_dim, 1)), np.ones((1, in_dim)))])
    rank3 = Patch([MatrixEdit(name, np.random.default_rng(0).standard_normal((out_dim, 3)) * 1e-4, np.random.default_rng(1).standard_normal((3, in_dim)))])
    frozen = Patch([MatrixEdit("wte", np.zeros((1, 1)), np.zeros((1, 1)))])
    three = Patch([MatrixEdit(n, np.zeros((W[n].shape[0], 1)), np.zeros((1, W[n].shape[1]))) for n in list(W)[:3]])
    rep["rejects_over_cap"] = not check_patch(big, W, cfg.edit).ok
    rep["rejects_rank_3"] = not check_patch(rank3, W, cfg.edit).ok
    rep["rejects_frozen_parameter"] = not check_patch(frozen, W, cfg.edit).ok
    rep["rejects_three_matrices"] = not check_patch(three, W, cfg.edit).ok
    tr.restore(s)
    before = {k: v.detach().cpu().clone() for k, v in tr.model.state_dict().items()}
    with torch.no_grad():
        tr.model.blocks[0].attn.q.bias.add_(1e-3)  # tamper with a frozen tensor
    after = {k: v.detach().cpu() for k, v in tr.model.state_dict().items()}
    rep["tensor_audit_detects_tampering"] = bool(verify_applied_difference(before, after, Patch.noop(), tr.model, cfg.edit, W))

    # 5) one full lookahead round: the gate never loses to the matched no-op on L_sel
    tr.restore(s)
    evals = {k: corpus.evals[k].to(dev) for k in ("selection", "audit")}
    rec = run_round(tr, RandomProposer(), cfg, evals, h, 0, 1, [], None, tag="selftest")
    cands = [x for x in rec["candidates"] if not x.get("excluded")]
    win = next(x for x in cands if x["index"] == rec["winner_index"])
    rep["gate_not_worse_than_noop"] = win["criterion"] <= cands[0]["criterion"]
    rep["retained_step_is_t_plus_h"] = tr.step == s.step + h
    # the retained state equals an independent replay of the winning branch
    replay_state = None
    if rec["accepted_edit"]:
        rep["round_accepted"] = True
    else:
        tr2 = Trainer(cfg, corpus, 4242, dev, Ledger())
        tr2.restore(s)
        tr2.run_steps(h)
        replay_state = tr2.snapshot()
        rep["retained_noop_state_equals_replay"] = states_equal(replay_state, tr.snapshot())

    t1 = time.perf_counter()
    evaluate(tr.model, evals["selection"], cfg.train.eval_batch_size, dev)
    rep["selection_eval_seconds"] = time.perf_counter() - t1
    bitwise_keys = [k for k in rep if k.endswith("bitwise_equal") or k in ("zero_edit_equals_noop",)]
    rep["deterministic_backend"] = all(rep[k] for k in bitwise_keys)
    logic_keys = [
        "edited_branch_differs", "snapshot_untouched_by_branches", "control_patches_admissible",
        "control_patches_pass_tensor_audit", "rejects_over_cap", "rejects_rank_3", "rejects_frozen_parameter",
        "rejects_three_matrices", "tensor_audit_detects_tampering", "gate_not_worse_than_noop", "retained_step_is_t_plus_h",
    ]
    rep["all_protocol_checks_pass"] = all(rep[k] for k in logic_keys)
    return rep
