"""One editing round: propose, branch, continue, select (proposal Eq. 2).

    D_t = {0, d_1, d_2, d_3}
    d*_{t,h} = argmin_{d in D_t} L_sel( U_h(theta_t + d, s_t) ),   ties -> no-op

Each candidate branch starts from the *same* full training state s_t (weights,
AdamW moments and step counts, schedule and sampler position, RNG). Branches
receive identical minibatches and dropout masks because both are pure functions of
``(seed, step)``. The selected branch's complete state after its h-step
continuation is retained, and those h updates count toward the budget T (moved
from ``rejected_branch_step`` to ``main_step`` in the ledger).

Diagnostics recorded in every round (never used for selection): selection-set NLL
at u=0 for lookahead runs, which shows what immediate selection would have chosen
from the same pool, and audit-set NLL at u=0 and u=h, which gives G(0) and G(h).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from .accounting import Bucket, Ledger
from .config import Config
from .data import EvalSet
from .evaluate import evaluate, paired_improvement
from .patches import Patch, apply_patch, check_patch, current_weights, save_patches, verify_applied_difference
from .proposers import Proposer, RoundContext
from .trainer import Trainer, states_equal
from .utils import write_json

KEPT_WEIGHTS_KEY = "_kept_weights_at_t"


def _bucket_copy(ledger: Ledger, cat: str) -> Bucket:
    b = ledger.buckets[cat]
    return Bucket(b.count, b.tokens, b.token_passes, b.seconds)


def select_index(scores: list[float], tie_margin: float = 0.0, eligible: list[bool] | None = None) -> int:
    """argmin with ties (and near-ties within ``tie_margin``) resolved toward the no-op at index 0.

    ``eligible[i] = False`` removes edit i from consideration (used by the optional
    significance gate); index 0 (no-op) is always eligible.
    """
    best = 0
    for i in range(1, len(scores)):
        if eligible is not None and not eligible[i]:
            continue
        if scores[i] < scores[0] - tie_margin and scores[i] < scores[best]:
            best = i
    return best


def _significance(blocks: list[dict[str, Any]], z: float, margin: float) -> tuple[list[dict[str, float]], list[bool]]:
    stats_, ok = [], []
    for i, b in enumerate(blocks):
        if i == 0:
            stats_.append({})
            ok.append(True)
            continue
        imp, se = paired_improvement(blocks[0], b)
        stats_.append({"improvement": imp, "improvement_se": se, "improvement_z": imp / se if se > 0 else float("inf")})
        ok.append(z <= 0 or imp > max(margin, z * se))
    return stats_, ok


def run_round(
    trainer: Trainer,
    proposer: Proposer,
    cfg: Config,
    evals: dict[str, EvalSet],
    horizon: int,
    round_index: int,
    rounds_total: int,
    history: list[dict[str, Any]],
    archive_dir: Path | None = None,
    tag: str = "",
    anchor_step: int | None = None,
    anchor_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Returns the round record (also archived as ``round.json``). The returned dict additionally
    holds ``KEPT_WEIGHTS_KEY``: the run's editable weights at step t as kept (theta_t plus the
    winning edit), in memory only. It is the next round's movement anchor."""
    ledger = trainer.ledger
    ecfg = cfg.edit
    t = trainer.step
    bs = cfg.train.eval_batch_size
    dev = trainer.device
    s_t = trainer.snapshot()
    weights_t = current_weights(trainer.model)
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)

    ctx = RoundContext(trainer, cfg, t, round_index, rounds_total, horizon, list(history), archive_dir, tag,
                       anchor_step=anchor_step, anchor_weights=anchor_weights)
    proposal = proposer.propose(ctx)
    if not states_equal(s_t, trainer.snapshot()):
        raise RuntimeError(f"proposer '{proposer.name}' modified the trainer state")

    # defense in depth: re-check admissibility against theta_t and cap the pool size
    candidates: list[Patch] = [Patch.noop()]
    rejected: list[dict[str, Any]] = []
    for p in proposal.patches:
        chk = check_patch(p, weights_t, ecfg)
        if p.is_noop:
            continue
        if not chk.ok or len(candidates) > ecfg.max_candidates:
            rejected.append({"patch_id": p.patch_id, "reason": chk.message() if not chk.ok else "pool size cap"})
            continue
        p.meta.setdefault("norms", chk.norms)
        candidates.append(p)
    if archive_dir is not None:
        save_patches(archive_dir / "proposals", candidates[1:])
    from .editor.live import mmss, say

    def label(i: int) -> str:
        return "no edit" if i == 0 else f"suggestion {i} ({candidates[i].source})"

    for r in rejected:
        say("judge", f"{r['patch_id']} not judged: {r['reason']}")
    say("judge", f"update {t}: judging {len(candidates) - 1} suggestion(s) against making no edit"
                 + (f"; each gets {horizon} more training updates, then its held-out loss is measured" if horizon else ""))
    t_judge = time.time()

    results: list[dict[str, Any]] = []
    blocks_u0: dict[int, dict[str, Any]] = {}
    blocks_crit: dict[int, dict[str, Any]] = {}
    branch_states: dict[int, Any] = {}
    branch_costs: dict[int, Bucket] = {}
    for i, cand in enumerate(candidates):
        trainer.restore(s_t)
        apply_patch(trainer.model, cand)
        after = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
        problems = verify_applied_difference(s_t.model, after, cand, trainer.model, ecfg, weights_t)
        res: dict[str, Any] = {
            "index": i,
            **cand.summary(weights_t),
            "verify_problems": problems,
        }
        if problems:
            res["excluded"] = True
            results.append(res)
            continue
        try:
            cat0 = "selection_eval" if horizon == 0 else "candidate_audit_eval"
            ev0 = evaluate(trainer.model, evals["selection"], bs, dev, ledger, cat0, per_block=True)
            blocks_u0[i] = ev0
            res["sel_nll_u0"] = ev0["nll"]
            rel = "" if i == 0 or "sel_nll_u0" not in results[0] else f" ({ev0['nll'] - results[0]['sel_nll_u0']:+.4f} vs no edit)"
            say("judge", f"{label(i)}: held-out loss right away {ev0['nll']:.4f}{rel}"
                         + (f"; training {horizon} updates…" if horizon else ""))
            if ecfg.record_candidate_audit:
                res["audit_nll_u0"] = evaluate(trainer.model, evals["audit"], bs, dev, ledger, "candidate_audit_eval")["nll"]
            if horizon > 0:
                before = _bucket_copy(ledger, "rejected_branch_step")
                try:
                    trainer.run_steps(horizon, category="rejected_branch_step")
                finally:  # count the branch's compute even if it diverged
                    after_b = ledger.buckets["rejected_branch_step"]
                    branch_costs[i] = Bucket(
                        after_b.count - before.count,
                        after_b.tokens - before.tokens,
                        after_b.token_passes - before.token_passes,
                        after_b.seconds - before.seconds,
                    )
                evh = evaluate(trainer.model, evals["selection"], bs, dev, ledger, "selection_eval", per_block=True)
                blocks_crit[i] = evh
                res["sel_nll_uh"] = evh["nll"]
                if ecfg.record_candidate_audit:
                    res["audit_nll_uh"] = evaluate(trainer.model, evals["audit"], bs, dev, ledger, "candidate_audit_eval")["nll"]
                res["criterion"] = res["sel_nll_uh"]
                rel = "" if i == 0 or "sel_nll_uh" not in results[0] else f" ({evh['nll'] - results[0]['sel_nll_uh']:+.4f} vs no edit)"
                say("judge", f"{label(i)}: held-out loss after {horizon} updates {evh['nll']:.4f}{rel}")
            else:
                res["criterion"] = res["sel_nll_u0"]
                blocks_crit[i] = ev0
            if not math.isfinite(res["criterion"]):
                raise FloatingPointError("non-finite selection NLL")
            if horizon > 0:
                branch_states[i] = trainer.snapshot()
        except FloatingPointError as e:
            if i == 0:  # the no-op itself diverged: a genuine training failure, not a bad edit
                raise
            res["excluded"] = True
            res["diverged"] = str(e)
            say("judge", f"{label(i)}: training diverged, excluded ({e})")
        results.append(res)

    valid = [r for r in results if not r.get("excluded")]
    # paired standard errors of each edit's improvement over the no-op (recorded always;
    # gate only when edit.tie_z > 0)
    sig, eligible = _significance([blocks_crit[r["index"]] for r in valid], ecfg.tie_z, ecfg.tie_margin)
    for r, st in zip(valid, sig):
        r.update(st)
    best_pos = select_index([r["criterion"] for r in valid], ecfg.tie_margin, eligible)
    winner_idx = valid[best_pos]["index"]
    winner = candidates[winner_idx]
    if winner_idx == 0:
        say("judge", f"KEPT: no edit (no suggestion beat it{' by a clear margin' if ecfg.tie_z > 0 else ''}) · judging took {mmss(time.time() - t_judge)}")
    else:
        gain = results[0]["criterion"] - valid[best_pos]["criterion"]
        say("judge", f"KEPT: {label(winner_idx)}, {gain:.4f} lower held-out loss than no edit · judging took {mmss(time.time() - t_judge)}")
    # counterfactual: what immediate selection would choose from the same pool (diagnostic)
    sig0, elig0 = _significance([blocks_u0[r["index"]] for r in valid], ecfg.tie_z, ecfg.tie_margin)
    for r, st in zip(valid, sig0):
        if st:
            r["improvement_z_u0"] = st["improvement_z"]
    imm_choice = valid[select_index([r["sel_nll_u0"] for r in valid], ecfg.tie_margin, elig0)]["index"]

    if horizon > 0:
        trainer.restore(branch_states[winner_idx])
        c = branch_costs[winner_idx]
        ledger.move("rejected_branch_step", "main_step", count=c.count, tokens=c.tokens, passes=c.token_passes, seconds=c.seconds)
    else:
        trainer.restore(s_t)
        apply_patch(trainer.model, winner)
    assert trainer.step == t + horizon

    noop = results[0]
    for r in results:
        if r.get("excluded"):
            continue
        r["G_audit_u0"] = (noop.get("audit_nll_u0", float("nan")) - r.get("audit_nll_u0", float("nan")))
        if horizon > 0:
            r["G_audit_uh"] = noop.get("audit_nll_uh", float("nan")) - r.get("audit_nll_uh", float("nan"))
        r["selected"] = r["index"] == winner_idx

    record = {
        "step": t,
        "round_index": round_index,
        "horizon": horizon,
        "proposer": proposer.name,
        "n_proposed": len(proposal.patches),
        "n_candidates": len(candidates) - 1,
        "rejected_by_harness": rejected,
        "winner_index": winner_idx,
        "accepted_edit": not winner.is_noop,
        "winner": winner.summary(weights_t),
        "immediate_choice_same_pool": imm_choice,
        "candidates": results,
        "proposal_cost": proposal.cost,
        "proposal_info": proposal.info,
        "attempts": proposal.attempts,
    }
    if archive_dir is not None:
        write_json(archive_dir / "round.json", record)
    kept = {n: w.copy() for n, w in weights_t.items()}
    for e in winner.edits:
        kept[e.matrix] = kept[e.matrix] + e.delta()
    record[KEPT_WEIGHTS_KEY] = kept  # in memory only (not archived): next round's movement anchor
    return record


PUSH_ARRAYS_MAX_BYTES = 256 * 2**20


def steer_round(
    trainer: Trainer,
    proposer: Proposer,
    cfg: Config,
    round_index: int,
    rounds_total: int,
    history: list[dict[str, Any]],
    *,
    kind: str = "scheduled",
    alarm: dict[str, Any] | None = None,
    path: dict[int, dict[str, Any]] | None = None,
    watcher: bool = False,
    archive_dir: Path | None = None,
    tag: str = "",
    anchor_step: int | None = None,
    anchor_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Part 3 (steering): one push or a pass, applied to the run and kept. No judge, no copies, no undo.

    The proposer's first admissible patch is the push (the editor's workspace accepts one; the rule makes one). It is
    checked against theta_t again here, applied, and verified to have changed exactly the checked matrices by exactly
    the checked amount. Nothing is evaluated on held-out text. Returns the round record (archived as ``round.json``)
    plus ``KEPT_WEIGHTS_KEY``: the weights after the push, in memory only (the next round's movement anchor)."""
    from .editor.live import say

    ecfg = cfg.edit
    t = trainer.step
    s_t = trainer.snapshot()
    # Claude may also edit the position rows the student uses (steer.positions); the rule never does
    pos_rows = trainer.corpus.context if getattr(cfg.steer, "positions", False) and proposer.name != "jump" else None
    weights_t = current_weights(trainer.model, pos_rows)
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
    ctx = RoundContext(trainer, cfg, t, round_index, rounds_total, 0, list(history), archive_dir, tag,
                       anchor_step=anchor_step, anchor_weights=anchor_weights,
                       steer=True, path=path, alarm=alarm, watcher=watcher)
    proposal = proposer.propose(ctx)
    if not states_equal(s_t, trainer.snapshot()):
        raise RuntimeError(f"proposer '{proposer.name}' modified the trainer state")
    capped = not (getattr(cfg.steer, "uncapped", False) and proposer.name != "jump")  # the rule always keeps its cap

    push: Patch | None = None
    rejected: list[dict[str, Any]] = []
    for p in proposal.patches:
        if p.is_noop:
            continue
        chk = check_patch(p, weights_t, ecfg, capped=capped)
        if push is not None or not chk.ok:
            rejected.append({"patch_id": p.patch_id, "reason": chk.message() if not chk.ok else "one push per round"})
            continue
        p.meta.setdefault("norms", chk.norms)
        push = p
    for r in rejected:
        say("push", f"{r['patch_id']} not applied: {r['reason']}")
    problems: list[str] = []
    if push is not None:
        apply_patch(trainer.model, push)
        after = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
        problems = verify_applied_difference(s_t.model, after, push, trainer.model, ecfg, weights_t, capped=capped)
        if problems:  # never keep a change other than the one checked (a harness fault, not the editor's choice)
            trainer.restore(s_t)
            say("push", f"NOT APPLIED: the change did not match the checked push ({'; '.join(problems)[:300]})")
            push = None
    if archive_dir is not None and push is not None and proposer.name != "jump":  # the rule's push is a function of
        # the run, recomputable exactly; not stored (disk). Part 4: a full-rank push on a 125M-parameter model can be
        # gigabytes of factors, so above PUSH_ARRAYS_MAX_BYTES only its expressions and sizes are kept (round.json and
        # the transcript), and a note says so.
        nbytes = sum(e.B.nbytes + e.A.nbytes for e in push.edits)
        if nbytes <= PUSH_ARRAYS_MAX_BYTES:
            save_patches(archive_dir / "proposals", [push])
        else:
            write_json(archive_dir / "proposals_not_stored.json", {"bytes": int(nbytes), "limit": PUSH_ARRAYS_MAX_BYTES,
                                                                   "matrices": push.matrices})

    summ = push.summary(weights_t) if push is not None else None
    rel = {m: float(v) for m, v in ((summ or {}).get("relative_norms") or {}).items()}  # ||dW||_F / ||W||_F
    share = {m: v / ecfg.rho for m, v in rel.items()}
    last = trainer.train_log[-1] if trainer.train_log else None
    record = {
        "step": t,
        "steer": True,
        "kind": kind,
        "round_index": round_index,
        "proposer": proposer.name,
        "pushed": push is not None,
        "accepted_edit": push is not None,  # the name earlier tables and the app use for "an edit was kept"
        "push": summ,
        "matrices": push.matrices if push is not None else [],
        "share_of_cap": share,
        "max_share_of_cap": max(share.values()) if share else None,
        "capped": capped,
        "relative_change": rel,
        "max_relative_change": max(rel.values()) if rel else None,
        "mean_relative_change": sum(rel.values()) / len(rel) if rel else None,
        "mean_share_of_cap": sum(share.values()) / len(share) if share else None,
        "rationale": push.meta.get("rationale") if push is not None else None,
        "n_submitted": sum(1 for p in proposal.patches if not p.is_noop),
        "rejected_by_harness": rejected,
        "verify_problems": problems,
        "alarm": alarm,
        "train_loss_before": float(last["loss"]) if last is not None and int(last["step"]) == t else None,
        "proposal_cost": proposal.cost,
        "proposal_info": proposal.info,
        "attempts": proposal.attempts,
    }
    if push is not None:
        say("push", f"update {t}: {proposer.name} pushed {len(record['matrices'])} matrices, the largest change "
                    f"{record['max_relative_change'] * 100:.1f}% of its matrix's size"
                    + ("" if not capped else f" ({record['max_share_of_cap'] * 100:.0f}% of its cap)") + "; kept (no judge, no undo)")
    else:
        say("push", f"update {t}: {proposer.name} passed; training continues unchanged")
    if archive_dir is not None:
        write_json(archive_dir / "round.json", record)
    record[KEPT_WEIGHTS_KEY] = current_weights(trainer.model, pos_rows)  # in memory only: next round's movement anchor
    return record


def steer_history_entry(record: dict[str, Any]) -> dict[str, Any]:
    """What the editor learns about its own earlier rounds: when it pushed or passed, which matrices, how large, its
    rationale, and whether the watcher called the round. No held-out scores (there are none in steering)."""
    return {k: record.get(k) for k in ("step", "kind", "pushed", "matrices", "max_share_of_cap", "capped",
                                       "max_relative_change", "rationale")}


def history_entry(record: dict[str, Any], reveal: bool = True) -> dict[str, Any]:
    """What the editor may learn about past rounds: which edit (if any) was kept - no held-out scores.

    With ``reveal=False`` (``editor.reveal_kept_edit``) only the step and pool size are shared.
    """
    if not reveal:
        return {"step": record["step"], "n_candidates": record["n_candidates"], "accepted": "not disclosed"}
    if not record["accepted_edit"]:
        return {"step": record["step"], "accepted": None, "n_candidates": record["n_candidates"]}
    w = record["winner"]
    return {
        "step": record["step"],
        "n_candidates": record["n_candidates"],
        "accepted": {"matrices": w.get("matrices", []), "rationale": w.get("rationale"), "source": w.get("source")},
    }
