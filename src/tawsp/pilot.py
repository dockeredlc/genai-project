"""Pilot (separate seeds): learning-rate selection and edit-size (rho) calibration.

LR: AdamW runs to T for each lr in ``study.lr_grid``; choose the lr with the lowest
mean final *selection-set* NLL (the audit set never selects settings).

rho (proposal Sec. 4, "Edit-size calibration"): at t = ``study.calib_step`` on each
pilot seed, apply the random-control and gradient-control patches (no LLM calls) at
every rho in ``study.rho_grid``, then measure the selection-set NLL change relative
to the matched no-op after u in ``study.rho_horizons`` updates. Operational rule:

    measurable(rho)  :=  mean_{seeds, patches} |dNLL(u=0)|  >  SD_seeds[ L_noop(t) ]
    non_harmful(rho) :=  mean_{seeds, patches}  dNLL(u=250) <=  harm_tolerance (default 0)
    rho*             :=  smallest rho with measurable and non_harmful

Random and gradient patches are pooled, as in the proposal text. Per-family numbers
and a "gated" variant (the lookahead gate applied to each seed's pool) are reported
alongside. If no rho qualifies, the report says so and the initial rho is kept. Any
null result is then scoped to the tested range.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .accounting import Ledger
from .config import Config
from .data import Corpus
from .evaluate import evaluate
from .experiments import _setup, run_dir_for, run_policy, study_root
from .patches import MatrixEdit, Patch, apply_patch, current_weights, verify_applied_difference
from .proposers import GradientProposer, RandomProposer, RoundContext, _rank_r_direction
from .selection import select_index
from .trainer import Trainer
from .utils import read_json, write_json


def lr_study_cfg(cfg: Config, lr: float) -> Config:
    c = cfg.copy()
    c.optim.lr = float(lr)
    c.study.name = f"{cfg.study.name}__pilot_lr{lr:g}"
    return c


def pilot_lr(
    cfg: Config,
    seeds: list[int] | None = None,
    lrs: list[float] | None = None,
    *,
    out_root: str | Path | None = None,
    device: Any = None,
) -> dict[str, Any]:
    seeds = seeds or cfg.study.pilot_seeds
    lrs = lrs or cfg.study.lr_grid
    corpus, dev = _setup(cfg, None, device)
    rows = []
    for lr in lrs:
        c = lr_study_cfg(cfg, lr)
        for s in seeds:
            summ = run_policy(c, "adamw", s, out_root=out_root, corpus=corpus, device=dev)
            rows.append({"lr": lr, "seed": s, "sel_nll": summ["final"]["sel_nll"], "audit_nll": summ["final"]["audit_nll"]})
    table = []
    for lr in lrs:
        v = np.array([r["sel_nll"] for r in rows if r["lr"] == lr])
        table.append({"lr": lr, "mean_sel_nll": float(v.mean()), "sd_sel_nll": float(v.std(ddof=1)) if len(v) > 1 else None, "n": len(v)})
    chosen = min(table, key=lambda r: r["mean_sel_nll"])["lr"]
    report = {"criterion": "lowest mean final selection-set NLL", "seeds": seeds, "rows": rows, "table": table, "chosen_lr": chosen}
    write_json(study_root(cfg, out_root) / "pilot" / "lr_report.json", report)
    return report


def trajectory_patches(cfg: Config, W_now: dict[str, np.ndarray], W_prev: dict[str, np.ndarray], step: int) -> list[Patch]:
    """'Jump along the path': extrapolate the recent training trajectory W_now - W_prev.

    Same constraints and presets as the gradient control: the ``max_matrices`` matrices
    that moved most (relative to their norm), the rank-``max_rank`` truncation of each
    matrix's movement, scaled to ``magnitudes`` x the cap. The jump continues in the
    direction training was already going, i.e. along its slow, consistent directions.
    """
    e = cfg.edit
    move = {n: W_now[n] - W_prev[n] for n in W_now}
    rel = {n: float(np.linalg.norm(move[n]) / max(np.linalg.norm(W_now[n]), 1e-30)) for n in move}
    top = sorted(rel, key=lambda n: -rel[n])[: e.max_matrices]
    unit, captured = {}, {}
    for n in top:
        D = _rank_r_direction(move[n], e.max_rank)
        captured[n] = float(np.linalg.norm(D) ** 2 / max(np.linalg.norm(move[n]) ** 2, 1e-30))
        unit[n] = D / max(np.linalg.norm(D), 1e-30)
    patches = []
    for k, frac in enumerate(e.magnitudes[: e.max_candidates]):
        edits = []
        for n in top:
            D = unit[n] * (frac * e.rho * np.linalg.norm(W_now[n]) * (1 - 1e-12))
            U, S, Vt = np.linalg.svd(D, full_matrices=False)
            r = e.max_rank
            edits.append(MatrixEdit(n, U[:, :r] * S[:r], Vt[:r]))
        patches.append(Patch(edits, source="trajectory", patch_id=f"trajectory-s{step}-{k}",
                             meta={"fraction": float(frac), "rel_move": {n: rel[n] for n in top}, "rank_energy_captured": captured}))
    return patches


def pilot_rho(
    cfg: Config,
    seeds: list[int] | None = None,
    rhos: list[float] | None = None,
    horizons: list[int] | None = None,
    *,
    lr: float | None = None,
    out_root: str | Path | None = None,
    device: Any = None,
    harm_tolerance: float = 0.0,
    corpus: Corpus | None = None,
    report_name: str = "rho_report",
    families: tuple[str, ...] = ("random", "gradient"),
    prev_step: int | None = None,
) -> dict[str, Any]:
    seeds = seeds or cfg.study.pilot_seeds
    rhos = rhos or cfg.study.rho_grid
    horizons = sorted(horizons or cfg.study.rho_horizons)
    base_cfg = lr_study_cfg(cfg, lr) if lr is not None else cfg
    corpus, dev = _setup(cfg, corpus, device)
    evals = {"selection": corpus.evals["selection"].to(dev)}
    t = cfg.study.calib_step
    bs = cfg.train.eval_batch_size
    records: list[dict[str, Any]] = []
    noop: dict[int, dict[int, float]] = {}

    for seed in seeds:
        ledger = Ledger()
        trainer = Trainer(base_cfg, corpus, seed, dev, ledger)
        snap = run_dir_for(base_cfg, "adamw", seed, out_root) / "snapshots" / f"step_{t}.pt"
        if snap.exists():
            trainer.load(snap)
        else:
            trainer.run_steps(t)
        s_t = trainer.snapshot()
        W_prev = None
        if "trajectory" in families:
            ps = prev_step if prev_step is not None else t - 500
            snap_prev = run_dir_for(base_cfg, "adamw", seed, out_root) / "snapshots" / f"step_{ps}.pt"
            if not snap_prev.exists():
                raise FileNotFoundError(f"trajectory edits need the step-{ps} snapshot: {snap_prev}")
            tp = Trainer(base_cfg, corpus, seed, dev, Ledger())
            tp.load(snap_prev)
            W_prev = current_weights(tp.model)
            del tp

        def trajectory() -> dict[int, float]:
            out = {u: float("nan") for u in horizons}
            try:
                for u in horizons:
                    trainer.run_steps(u - (trainer.step - t), category="rejected_branch_step")
                    out[u] = evaluate(trainer.model, evals["selection"], bs, dev, ledger, "selection_eval")["nll"]
            except FloatingPointError:
                pass  # diverged: remaining horizons stay NaN and are counted as diverged
            return out

        trainer.restore(s_t)
        noop[seed] = trajectory()
        if not all(np.isfinite(list(noop[seed].values()))):
            raise FloatingPointError(f"no-op calibration branch diverged for seed {seed}")
        for rho in rhos:
            c = base_cfg.copy()
            c.edit.rho = float(rho)
            trainer.restore(s_t)
            ctx = RoundContext(trainer, c, t, 0, 1, max(horizons), [], None, tag="pilot")
            W = current_weights(trainer.model)
            pool = []
            if "random" in families:
                pool += [("random", p) for p in RandomProposer().propose(ctx).patches]
            if "gradient" in families:
                pool += [("gradient", p) for p in GradientProposer().propose(ctx).patches]
            if "trajectory" in families:
                pool += [("trajectory", p) for p in trajectory_patches(c, W, W_prev, t)]
            for family, patch in pool:
                trainer.restore(s_t)
                apply_patch(trainer.model, patch)
                after = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
                problems = verify_applied_difference(s_t.model, after, patch, trainer.model, c.edit, W)
                if problems:
                    raise RuntimeError(f"audit failed: {problems}")
                traj = trajectory()
                records.append(
                    {
                        "seed": seed,
                        "rho": rho,
                        "family": family,
                        "patch_id": patch.patch_id,
                        "fraction": patch.meta.get("fraction"),
                        "meta": {k: v for k, v in patch.meta.items() if k in ("rel_move", "rank_energy_captured", "rel_grad_norm")},
                        "matrices": patch.matrices,
                        "nll": {str(u): traj[u] for u in horizons},
                        "delta": {str(u): traj[u] - noop[seed][u] for u in horizons},
                    }
                )
            print(f"[pilot-rho] seed {seed} rho {rho}: mean dNLL(u=0) "
                  f"{np.mean([r['delta'][str(horizons[0])] for r in records if r['seed'] == seed and r['rho'] == rho]):+.5f}", flush=True)

    report = summarize_rho(records, noop, seeds, rhos, horizons, harm_tolerance, cfg.edit.horizon)
    report["calib_step"] = t
    report["lr"] = base_cfg.optim.lr
    report["max_rank"] = cfg.edit.max_rank
    report["families"] = list(families)
    write_json(study_root(cfg, out_root) / "pilot" / f"{report_name}.json", report)
    return report


def summarize_rho(
    records: list[dict[str, Any]],
    noop: dict[int, dict[int, float]],
    seeds: list[int],
    rhos: list[float],
    horizons: list[int],
    harm_tolerance: float,
    gate_h: int,
) -> dict[str, Any]:
    u0, u_end = str(horizons[0]), str(horizons[-1])
    sd_noop = {
        str(u): float(np.std([noop[s][u] for s in seeds], ddof=1)) if len(seeds) > 1 else float("nan") for u in horizons
    }
    table = []
    for rho in rhos:
        rs = [r for r in records if r["rho"] == rho]
        row: dict[str, Any] = {"rho": rho, "n_patches": len(rs)}
        row["n_diverged"] = int(sum(1 for r in rs if not np.isfinite(r["delta"][u_end])))
        for u in horizons:
            d = np.array([r["delta"][str(u)] for r in rs], dtype=float)
            # a diverged branch is the worst possible outcome: count it as +inf harm, never drop it silently
            row[f"mean_delta_u{u}"] = float(np.nan_to_num(d, nan=np.inf).mean()) if len(d) else None
            row[f"mean_abs_delta_u{u}"] = float(np.abs(np.nan_to_num(d, nan=np.inf)).mean()) if len(d) else None
            for fam in ("random", "gradient", "trajectory"):
                df = np.array([r["delta"][str(u)] for r in rs if r["family"] == fam], dtype=float)
                row[f"{fam}_mean_delta_u{u}"] = float(np.nan_to_num(df, nan=np.inf).mean()) if len(df) else None
        # gated variant: per seed, apply the lookahead gate (u = gate_h) to the pooled candidates
        gated = []
        if str(gate_h) in rs[0]["delta"] if rs else False:
            for s in seeds:
                cand = [r for r in rs if r["seed"] == s]
                scores = [noop[s][gate_h]] + [r["nll"][str(gate_h)] if np.isfinite(r["nll"][str(gate_h)]) else np.inf for r in cand]
                k = select_index(scores)
                gated.append(0.0 if k == 0 else cand[k - 1]["delta"][u_end])
            row[f"gated_mean_delta_u{u_end}"] = float(np.mean(gated))
            row["gated_acceptance"] = float(np.mean([g != 0.0 for g in gated]))
        row["measurable"] = bool(row[f"mean_abs_delta_u{u0}"] > sd_noop[u0])
        row["non_harmful"] = bool(row[f"mean_delta_u{u_end}"] <= harm_tolerance)
        table.append(row)
    ok = [r["rho"] for r in table if r["measurable"] and r["non_harmful"]]
    chosen = min(ok) if ok else None
    return {
        "rule": {
            "measurable": f"mean |dNLL_sel(u={u0})| over seeds and random+gradient patches > seed-to-seed SD of the no-op selection NLL at t",
            "non_harmful": f"mean dNLL_sel(u={u_end}) <= {harm_tolerance}",
            "choice": "smallest rho satisfying both; otherwise keep the initial rho and scope null results to the tested range",
        },
        "seeds": seeds,
        "horizons": horizons,
        "sd_noop": sd_noop,
        "noop_nll": {str(s): {str(u): v for u, v in noop[s].items()} for s in seeds},
        "table": table,
        "qualifying_rhos": ok,
        "chosen_rho": chosen,
        "records": records,
    }


def load_reports(cfg: Config, out_root: str | Path | None = None) -> dict[str, Any]:
    root = study_root(cfg, out_root) / "pilot"
    out = {}
    for name in ("lr_report", "rho_report"):
        p = root / f"{name}.json"
        if p.exists():
            out[name] = read_json(p)
    return out
