"""Experiment runners.

* :func:`run_policy` - Experiment A: one (condition, seed) training run with repeated
  editing rounds at ``edit.rounds``.
* :func:`run_shared` - Experiment B: fork the AdamW checkpoint at t=1000, generate
  one frozen pool, give the *same* pool to immediate and lookahead selection, and
  train no-op, pool patches and their SVD-preserving random twins to T.
* :func:`run_compute_matched` - AdamW continued until its measured student compute
  equals a reference condition's.
* :func:`freeze_protocol` / :func:`run_test_eval` - the frozen-protocol workflow
  (test-set evaluation only after every decision is frozen).
"""

from __future__ import annotations

import json
import math
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .editor.live import cond_name, mmss, say
from .accounting import Ledger
from .config import CONDITIONS, Config, condition_config, condition_horizon
from .data import Corpus, prepare_corpus
from .evaluate import evaluate
from .patches import Patch, apply_patch, check_patch, current_weights, load_patches, save_patches, verify_applied_difference
from .proposers import RoundContext, make_proposer, svd_randomize
from .selection import KEPT_WEIGHTS_KEY, _significance, history_entry, run_round, select_index, steer_history_entry, steer_round
from .trainer import Trainer, TrainState, states_equal
from .utils import (
    append_jsonl,
    atomic_torch_save,
    code_fingerprint,
    configure_determinism,
    env_info,
    memory_text,
    np_rng,
    read_json,
    read_jsonl,
    release_memory,
    resolve_device,
    sha256_file,
    write_json,
)

# ----------------------------------------------------------------------------- paths


def study_root(cfg: Config, out_root: str | Path | None = None) -> Path:
    return Path(out_root or cfg.study.out_dir) / cfg.study.name


def run_dir_for(cfg: Config, condition: str, seed: int, out_root: str | Path | None = None) -> Path:
    return study_root(cfg, out_root) / condition / f"seed_{seed}"


def _setup(cfg: Config, corpus: Corpus | None, device: torch.device | str | None) -> tuple[Corpus, torch.device]:
    dev = torch.device(device) if device is not None else resolve_device(cfg.train.device)
    configure_determinism(cfg.train.deterministic, fast_matmul=getattr(cfg.train, "precision", "fp32") != "fp32")
    return (corpus if corpus is not None else prepare_corpus(cfg.data)), dev


def _check_protocol(cfg: Config, protocol: dict[str, Any] | None) -> dict[str, Any]:
    if protocol is None:
        return {"frozen": False}
    from .editor.prompts import PROMPT_VERSION, SYSTEM_TEMPLATE
    from .editor.workspace import TOOL_SPECS
    from .expr import LANGUAGE_REFERENCE
    from .utils import sha256_json, sha256_text

    problems = []
    if cfg.hash() != protocol["config_hash"]:
        problems.append("config hash differs from the frozen protocol")
    if sha256_text(SYSTEM_TEMPLATE) != protocol["system_template_sha256"] or PROMPT_VERSION != protocol["prompt_version"]:
        problems.append("editor prompt differs from the frozen protocol")
    if sha256_json(TOOL_SPECS) != protocol["tool_specs_sha256"]:
        problems.append("editor tool specs differ from the frozen protocol")
    if "language_reference_sha256" in protocol and sha256_text(LANGUAGE_REFERENCE) != protocol["language_reference_sha256"]:
        problems.append("editor expression-language reference differs from the frozen protocol")
    if "steer_sha256" in protocol:  # Part 3's lock: the steering editor's instructions, round notes and path tool
        from .editor.prompts import steer_fingerprint

        if steer_fingerprint(getattr(cfg.steer, "instructions", "part3")) != protocol["steer_sha256"]:
            problems.append("the steering editor's instructions, round notes or path tool differ from the frozen protocol")
    frozen_editor = protocol.get("editor") or {}
    if cfg.editor.backend == "codex" and "codex_image" in frozen_editor:
        if cfg.editor.codex_image != frozen_editor["codex_image"]:
            problems.append(f"editor image {cfg.editor.codex_image} differs from the frozen {frozen_editor['codex_image']}")
        if list(cfg.editor.codex_extra_args) != list(frozen_editor.get("codex_extra_args", [])):
            problems.append("editor.codex_extra_args differ from the frozen protocol")
    if problems:
        raise RuntimeError("protocol violation: " + "; ".join(problems))
    code_ok = code_fingerprint() == protocol.get("code_fingerprint")
    if not code_ok:
        warnings.warn("code fingerprint differs from the frozen protocol (recorded in the run summary)")
    return {"frozen": True, "protocol_hash": protocol["protocol_hash"], "code_matches_protocol": code_ok}


# ----------------------------------------------------------------------------- Experiment A


def _archive(path: Path) -> Path | None:
    """Move an earlier (partial, stale or forced-over) result aside instead of deleting it."""
    if not path.exists():
        return None
    dest = path.parent / "_archive" / f"{path.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))
    return dest


def _assert_reusable(summary: dict[str, Any], cfg: Config, protocol: dict[str, Any] | None, where: Path) -> None:
    """A finished result is reused only if it was produced by this exact recipe (and protocol)."""
    if summary.get("config_hash") != cfg.hash():
        raise RuntimeError(
            f"{where} was produced with a different config (hash {str(summary.get('config_hash'))[:12]} vs "
            f"{cfg.hash()[:12]}). Re-run with --force (the old result is archived) or use another study.name."
        )
    if protocol is not None and (summary.get("protocol") or {}).get("protocol_hash") != protocol["protocol_hash"]:
        raise RuntimeError(
            f"{where} was not produced under frozen protocol {protocol['protocol_hash'][:12]}; re-run it with --force."
        )


def _as_tensors(tree: Any) -> Any:
    """numpy arrays as tensors sharing their memory, so torch.save writes them straight to the file. Pickled numpy arrays
    are copied several times in memory on the way: a GPT-3 Small checkpoint had 2.25 GB of them (the weight path and the
    movement anchor), 3.3 GB once pickled, and the copies got the run killed on Kaggle's 31 GB (Nov 26)."""
    if isinstance(tree, dict):
        return {k: _as_tensors(v) for k, v in tree.items()}
    if isinstance(tree, np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a read-only array: it is only read
            return torch.from_numpy(np.ascontiguousarray(tree))
    return tree


def _as_numpy(tree: Any) -> Any:
    """The inverse of _as_tensors, for a checkpoint read back (older checkpoints hold numpy already)."""
    if isinstance(tree, dict):
        return {k: _as_numpy(v) for k, v in tree.items()}
    if torch.is_tensor(tree):
        return tree.numpy()
    return tree


def _path_point_needed(k: int, coming: list[int], sc: Any, log_every: int) -> bool:
    """Part 4 (steer.path_store_every above 0) keeps only the weight-path points a coming round R reads: the path
    tool's stretch ends R - path_every, R - 2 path_every, ... back to R - 6 path_every (which also give the R
    variables), and R - train.log_every (the position embeddings' last move). The first Part 4 runs kept a fixed grid
    of multiples of path_store_every instead, so every round off that grid (updates 250, 750, 1,250 and 1,750) had no
    path to show and no R variables; found on Nov 27 during the T4 test."""
    pe = int(sc.path_every)
    return any(0 < r - k <= 6 * pe and ((r - k) % pe == 0 or r - k == log_every) for r in coming)


def _save_resume(path: Path, **blob: Any) -> None:
    for key in ("anchor_weights", "weight_path"):  # the large numpy parts
        if blob.get(key) is not None:
            blob[key] = _as_tensors(blob[key])
    atomic_torch_save(blob, path)
    del blob
    release_memory()


OUT_OF_TIME = 75  # exit status of a run stopped by TAWSP_DEADLINE (its checkpoint is written; run it again to go on)


def _out_of_time() -> bool:
    """Part 4 on Kaggle: a session ends at 12 hours and keeps its files only if the script ends by itself. With
    TAWSP_DEADLINE (seconds since the epoch) in the environment, a run stops at the next update after that moment."""
    import os

    d = os.environ.get("TAWSP_DEADLINE")
    return bool(d) and time.time() > float(d)


def run_policy(
    cfg: Config,
    condition: str,
    seed: int,
    *,
    out_root: str | Path | None = None,
    corpus: Corpus | None = None,
    device: torch.device | str | None = None,
    force: bool = False,
    protocol: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """One (condition, seed) run.

    Before every editing round a full checkpoint (``resume.pt``: training state,
    ledger, round history, metrics offset) is written. If a round fails, e.g. on an
    API outage, calling this again resumes from that checkpoint, and the failed
    round's partial archive is moved to ``rounds/_failed/``. Student compute of a
    failed attempt is not counted in the ledger; its editor usage stays in its
    archived transcript. ``--force`` archives the previous run instead of deleting it.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition}; choose from {list(CONDITIONS)}")
    base_cfg, cfg = cfg, condition_config(cfg, condition)  # Part 4's plain-AdamW lengths train for another length
    run_dir = run_dir_for(cfg, condition, seed, out_root)
    if (run_dir / "summary.json").exists() and not force:
        summ = read_json(run_dir / "summary.json")
        _assert_reusable(summ, cfg, protocol, run_dir)
        if verbose:
            print(f"[skip] {run_dir} already complete")
        return summ
    prot = _check_protocol(base_cfg, protocol)  # the lock holds the study's settings, not a length's
    resume_path = run_dir / "resume.pt"
    resume: dict[str, Any] | None = None
    if force:
        _archive(run_dir)
    elif run_dir.exists():
        if resume_path.exists():
            blob = torch.load(resume_path, map_location="cpu", weights_only=False)
            if blob.get("config_hash") == cfg.hash() and blob.get("protocol_hash") == prot.get("protocol_hash"):
                resume = blob
        if resume is None:
            _archive(run_dir)  # partial run without a usable checkpoint: keep it, start fresh
    run_dir.mkdir(parents=True, exist_ok=True)

    corpus, dev = _setup(cfg, corpus, device)
    evals = {k: corpus.evals[k].to(dev) for k in ("selection", "audit")}
    ledger = Ledger.from_dict(resume["ledger"]) if resume else Ledger()
    trainer = Trainer(cfg, corpus, seed, dev, ledger)
    horizon = condition_horizon(cfg, condition)
    proposer = make_proposer(CONDITIONS[condition]["proposer"], cfg, seed=seed, condition=condition)
    T = cfg.train.total_steps
    bs = cfg.train.eval_batch_size
    write_json(
        run_dir / "config.json",
        {"condition": condition, "seed": seed, "config_hash": cfg.hash(), "protocol": prot, "config": cfg.to_dict()},
    )
    write_json(run_dir / "env.json", {**env_info(dev), "data_fingerprint": corpus.manifest.get("fingerprint")})

    t_start = time.time() - (float(resume["wall_seconds"]) if resume else 0.0)
    t_proc, start_step = time.time(), [None]  # for the time-left estimate in the progress lines
    metrics_path = run_dir / "metrics.jsonl"
    n_rows = 0

    def log_eval(phase: str) -> dict[str, Any]:
        nonlocal n_rows
        sel = evaluate(trainer.model, evals["selection"], bs, dev, ledger, "trajectory_eval")
        aud = evaluate(trainer.model, evals["audit"], bs, dev, ledger, "trajectory_eval")
        row = {
            "step": trainer.step,
            "phase": phase,
            "sel_nll": sel["nll"],
            "audit_nll": aud["nll"],
            "method_seconds": ledger.method_seconds,
            "method_token_passes": ledger.method_token_passes,
            "student_updates": ledger.buckets["main_step"].count + ledger.buckets["rejected_branch_step"].count,
            "train_loss_recent": float(np.mean(trainer.recent_losses(cfg.train.log_every))) if trainer.recent_losses(1) else None,
            "wall_seconds": time.time() - t_start,
        }
        append_jsonl(metrics_path, row)
        n_rows += 1
        if start_step[0] is None:
            start_step[0] = trainer.step
        if verbose:  # progress for the log (the UI console shows it); stdout only, never part of a result
            done_now = trainer.step - start_step[0]
            el = time.time() - t_proc
            left = f", about {mmss(el / done_now * (T - trainer.step))} left" if done_now > 0 and trainer.step < T else ""
            say(f"{cond_name(condition)} · seed {seed}", f"update {trainer.step:,} of {T:,} · perplexity {math.exp(min(sel['nll'], 50)):.1f} "
                f"on held-out text (lower is better) · {mmss(row['wall_seconds'])} so far{left}")
        return row

    # Part 3 (steering): one push or a pass every steer.every updates, always kept; the watcher may add rounds.
    steer = bool(CONDITIONS[condition].get("steer"))
    sc = cfg.steer
    watcher = steer and bool(CONDITIONS[condition].get("watcher")) and sc.alarm_margin > 0
    # Claude only (the rule keeps exactly what it had): the position rows it may edit, and the gradient average
    claude_steer = steer and proposer is not None and proposer.name != "jump"
    pos_rows = trainer.corpus.context if claude_steer and getattr(sc, "positions", False) else None
    if claude_steer and getattr(sc, "gradients", False):
        trainer.track_gradients(pos_rows, sc.path_every)  # before a resume restores it
    if steer:
        check_steer_config(cfg)
        rounds = list(range(sc.every, T, sc.every))
    else:
        rounds = sorted(r for r in cfg.edit.rounds if 0 < r < T) if proposer is not None else []
    path: dict[int, dict[str, np.ndarray]] = {}  # steering: the run's editable weights every train.log_every updates
    watch: dict[int, int] = {}  # steering: update at which to check -> the push it checks
    watch_log: list[dict[str, Any]] = []
    # movement anchor: editable weights as kept at the previous round (initialization before the first)
    anchor_step: int | None = None
    anchor_weights: dict[str, np.ndarray] | None = None
    if resume:
        trainer.restore(TrainState(**resume["state"]))
        pending = list(resume["pending"])
        history = list(resume["history"])
        round_records = list(resume["round_records"])
        anchor_step, anchor_weights = resume.get("anchor_step"), _as_numpy(resume.get("anchor_weights"))
        path = dict(_as_numpy(resume.get("weight_path")) or {})
        watch, watch_log = dict(resume.get("watch") or {}), list(resume.get("watch_log") or [])
        rows = read_jsonl(metrics_path)[: int(resume["n_metrics_rows"])]
        metrics_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        n_rows = len(rows)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        failed_steps = list(pending) + [t_ for t_ in watch if steer]  # steering: a round the watcher called may have failed
        for t_ in failed_steps:
            d = run_dir / "rounds" / f"step_{t_}"
            if d.exists():
                (run_dir / "rounds" / "_failed").mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(run_dir / "rounds" / "_failed" / f"step_{t_}-{stamp}"))
        if verbose:
            print(f"[{condition} s{seed}] resuming at step {trainer.step} (rounds left: {pending})", flush=True)
    else:
        log_eval("init")
        pending = list(rounds)
        history = []
        round_records = []
        if proposer is not None:
            anchor_step, anchor_weights = trainer.step, current_weights(trainer.model, pos_rows)
    save_snaps = condition in cfg.train.snapshot_conditions
    while trainer.step < T:
        if _out_of_time():  # stop cleanly: everything this run needs to go on is in its checkpoint
            _save_resume(
                resume_path,
                state=trainer.snapshot("cpu").__dict__,
                ledger=ledger.to_dict(),
                history=history,
                round_records=round_records,
                pending=list(pending),
                n_metrics_rows=n_rows,
                wall_seconds=time.time() - t_start,
                config_hash=cfg.hash(),
                protocol_hash=prot.get("protocol_hash"),
                anchor_step=anchor_step,
                anchor_weights=anchor_weights,
                weight_path=path,
                watch=watch,
                watch_log=watch_log,
            )
            say(f"{cond_name(condition)} · seed {seed}", f"out of time at update {trainer.step:,} of {T:,}: checkpoint "
                                                         "written; run it again to go on")
            raise SystemExit(OUT_OF_TIME)
        steered_here = False  # a push round ran at this update (its checkpoint was written just before it)
        if steer:  # Part 3: no judge, so nothing here moves the run forward but training itself
            s = trainer.step
            sched = bool(pending) and pending[0] == s
            check = watch_check(trainer.train_log, watch[s], s, sc.alarm_margin) if s in watch else None
            alarm = check if check is not None and check["alarm"] else None
            if sched or alarm is not None:
                _save_resume(
                    resume_path,
                    state=trainer.snapshot("cpu").__dict__,
                    ledger=ledger.to_dict(),
                    history=history,
                    round_records=round_records,
                    pending=list(pending),
                    n_metrics_rows=n_rows,
                    wall_seconds=time.time() - t_start,
                    config_hash=cfg.hash(),
                    protocol_hash=prot.get("protocol_hash"),
                    anchor_step=anchor_step,
                    anchor_weights=anchor_weights,
                    weight_path=path,
                    watch=watch,
                    watch_log=watch_log,
                )
            if check is not None:
                watch.pop(s)
                watch_log.append(check)
                if verbose and check["rise"] is not None:
                    say("watcher", f"update {s}: training loss {check['measured']:.4f}, {check['rise']:+.4f} since the push at "
                                   f"update {check['push_step']}" + (f": above the alarm level {sc.alarm_margin:g}, extra round"
                                   if alarm is not None else f" (alarm level {sc.alarm_margin:g}): fine"))
            if sched:
                pending.pop(0)
            if sched or alarm is not None:
                assert proposer is not None
                kind = "scheduled" if sched else "alarm"
                if verbose:
                    say(f"{cond_name(condition)} · seed {seed}",
                        (f"push round {rounds.index(s) + 1} of {len(rounds)}" if sched else "extra round (watcher)")
                        + f" at update {s:,}: {proposer.name} pushes or passes; a push is kept, with no judge and no undo")
                rec = steer_round(
                    trainer, proposer, cfg, len(round_records), len(rounds), history, kind=kind,
                    alarm=None if alarm is None else {**alarm, "kind": kind}, path=path, watcher=watcher,
                    archive_dir=run_dir / "rounds" / f"step_{s}", tag=condition,
                    anchor_step=anchor_step, anchor_weights=anchor_weights,
                )
                anchor_step, anchor_weights = s, rec.pop(KEPT_WEIGHTS_KEY)
                history.append(steer_history_entry(rec))
                round_records.append(_compact_steer_round(rec))
                if rec["pushed"]:
                    log_eval("post_round")
                    if watcher and s + sc.alarm_after < T:
                        watch[s + sc.alarm_after] = s
                del rec
                steered_here = True
                release_memory()
                mem = memory_text()
                if verbose and mem:
                    say("memory", mem)
            if int(getattr(sc, "path_store_every", 0) or 0):  # Part 4: only the points a coming round reads
                coming = [r for r in [*pending, *watch] if r > s]  # scheduled rounds; the watcher's checks (an extra round)
                for old in [k for k in path if not _path_point_needed(k, coming, sc, cfg.train.log_every)]:
                    del path[old]
                if s not in path and _path_point_needed(s, coming, sc, cfg.train.log_every):  # taken after any push at s
                    path[s] = {n: w.astype(np.float32) for n, w in current_weights(trainer.model, pos_rows).items()}
            elif s % cfg.train.log_every == 0 and s not in path:  # taken after any push at s
                path[s] = {n: w.astype(np.float32) for n, w in current_weights(trainer.model, pos_rows).items()}
                for old in [k for k in path if k < s - 6 * sc.path_every]:
                    del path[old]
        while not steer and pending and pending[0] < trainer.step:  # a lookahead jumped past a round step
            skipped = pending.pop(0)
            round_records.append({"step": skipped, "skipped": True})
        if not steer and pending and trainer.step == pending[0]:
            t = pending[0]
            assert proposer is not None and horizon is not None
            if t + horizon > T:
                pending.pop(0)
                round_records.append({"step": t, "skipped": True, "reason": "t + h > T"})
                continue
            _save_resume(
                resume_path,
                state=trainer.snapshot("cpu").__dict__,
                ledger=ledger.to_dict(),
                history=history,
                round_records=round_records,
                pending=list(pending),
                n_metrics_rows=n_rows,
                wall_seconds=time.time() - t_start,
                config_hash=cfg.hash(),
                protocol_hash=prot.get("protocol_hash"),
                anchor_step=anchor_step,
                anchor_weights=anchor_weights,
            )
            pending.pop(0)
            if verbose:
                say(f"{cond_name(condition)} · seed {seed}", f"editing round {rounds.index(t) + 1} of {len(rounds)} at update {t:,}: "
                    f"{proposer.name} suggests edits; each is judged " + (f"after {horizon} more updates" if horizon else "right away"))
            rec = run_round(
                trainer, proposer, cfg, evals, horizon, rounds.index(t), len(rounds), history,
                archive_dir=run_dir / "rounds" / f"step_{t}", tag=condition,
                anchor_step=anchor_step, anchor_weights=anchor_weights,
            )
            anchor_step, anchor_weights = t, rec.pop(KEPT_WEIGHTS_KEY)
            history.append(history_entry(rec, reveal=cfg.editor.reveal_kept_edit))
            round_records.append(_compact_round(rec))
            log_eval("post_round")
            del rec
            release_memory()
            continue
        re_every = int(getattr(cfg.train, "resume_every", 0) or 0)
        if re_every and trainer.step % re_every == 0 and 0 < trainer.step < T and trainer.step not in pending \
                and trainer.step not in watch and not steered_here:  # Part 4: a checkpoint now and then
            _save_resume(
                resume_path,
                state=trainer.snapshot("cpu").__dict__,
                ledger=ledger.to_dict(),
                history=history,
                round_records=round_records,
                pending=list(pending),
                n_metrics_rows=n_rows,
                wall_seconds=time.time() - t_start,
                config_hash=cfg.hash(),
                protocol_hash=prot.get("protocol_hash"),
                anchor_step=anchor_step,
                anchor_weights=anchor_weights,
                weight_path=path,
                watch=watch,
                watch_log=watch_log,
            )
        try:
            trainer.train_step()
        except FloatingPointError as e:
            if steer:  # an unlimited push can break training: record it as a result, then stop the run
                write_json(run_dir / "diverged.json", {"condition": condition, "seed": seed, "step": trainer.step,
                                                       "error": str(e), "config_hash": cfg.hash(),
                                                       "rounds": round_records})
            raise
        if trainer.step % cfg.train.eval_every == 0 and trainer.step < T:  # step T is logged as "final"
            row = log_eval("train")
            if verbose and trainer.step % (cfg.train.eval_every * 10) == 0:
                print(
                    f"[{condition} s{seed}] step {trainer.step}/{T} sel {row['sel_nll']:.4f} audit {row['audit_nll']:.4f} "
                    f"({row['wall_seconds']:.0f}s)",
                    flush=True,
                )
        if save_snaps and trainer.step in cfg.train.snapshot_steps:
            trainer.save(run_dir / "snapshots" / f"step_{trainer.step}.pt", extra={"condition": condition, "seed": seed})

    final_row = log_eval("final")
    atomic_torch_save({k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}, run_dir / "final_model.pt")
    if condition == "adamw":
        trainer.save(run_dir / "final_state.pt", extra={"condition": condition, "seed": seed})
    accepted = sum(1 for r in round_records if r.get("accepted_edit"))
    executed = sum(1 for r in round_records if not r.get("skipped"))
    summary = {
        "condition": condition,
        "seed": seed,
        "config_hash": cfg.hash(),
        **({"study_config_hash": base_cfg.hash(), "total_steps": T} if cfg is not base_cfg else {}),
        "protocol": prot,
        "horizon": horizon,
        "resumed": bool(resume),
        "final": {
            "step": trainer.step,
            "sel_nll": final_row["sel_nll"],
            "sel_ppl": float(np.exp(final_row["sel_nll"])),
            "audit_nll": final_row["audit_nll"],
            "audit_ppl": float(np.exp(final_row["audit_nll"])),
        },
        "rounds": round_records,
        "acceptance": {"rounds": executed, "accepted": accepted, "rate": accepted / executed if executed else None},
        "ledger": ledger.to_dict(),
        "wall_seconds": time.time() - t_start,
    }
    if steer:
        summary["steer"] = {
            "every": sc.every,
            "rho": cfg.edit.rho,
            "watcher": watcher,
            "alarm_after": sc.alarm_after,
            "alarm_margin": sc.alarm_margin,
            "rounds": executed,
            "scheduled_rounds": sum(1 for r in round_records if r.get("kind") == "scheduled"),
            "extra_rounds": sum(1 for r in round_records if r.get("kind") == "alarm"),
            "pushes": accepted,
            "passes": executed - accepted,
            "push_steps": [r["step"] for r in round_records if r.get("pushed")],
            "watch_checks": watch_log,
            "alarms": sum(1 for c in watch_log if c.get("alarm")),
        }
    write_json(run_dir / "summary.json", summary)
    resume_path.unlink(missing_ok=True)
    if verbose:
        say(f"{cond_name(condition)} · seed {seed}",
            f"FINISHED in {mmss(summary['wall_seconds'])} · final perplexity {summary['final']['audit_ppl']:.2f} on the audit text "
            f"(lower is better)" + ((f" · pushed in {accepted} of {executed} rounds" if steer else
                                     f" · an edit was kept in {accepted} of {executed} rounds") if executed else ""))
    return summary


def check_steer_config(cfg: Config) -> None:
    sc, le = cfg.steer, cfg.train.log_every
    problems = []
    if sc.every <= 0:
        problems.append("steer.every must be > 0 for a steering condition")
    for k in ("every", "path_every", "alarm_after"):
        v = getattr(sc, k)
        if v <= 0 or v % le:
            problems.append(f"steer.{k} = {v} must be a positive multiple of train.log_every = {le}")
    if sc.attempts < 1:
        problems.append("steer.attempts must be >= 1")
    if problems:
        raise ValueError("; ".join(problems))


def watch_check(train_log: list[dict[str, Any]], push_step: int, step: int, margin: float) -> dict[str, Any]:
    """The watcher (Part 3): the training loss at ``step`` (the mean over the last train.log_every updates) against the
    same mean right before the push at ``push_step``. Training loss only; an alarm when it rose by more than margin."""
    by = {int(e["step"]): float(e["loss"]) for e in train_log}
    before, now = by.get(int(push_step)), by.get(int(step))
    out: dict[str, Any] = {"push_step": int(push_step), "step": int(step), "after": int(step) - int(push_step),
                           "before": before, "measured": now, "margin": float(margin)}
    if before is None or now is None:
        return {**out, "rise": None, "alarm": False}
    return {**out, "rise": now - before, "alarm": bool(now - before > margin)}


def _compact_steer_round(rec: dict[str, Any]) -> dict[str, Any]:
    keys = ("step", "kind", "proposer", "pushed", "accepted_edit", "matrices", "share_of_cap", "max_share_of_cap", "capped",
            "relative_change", "max_relative_change", "mean_relative_change",
            "mean_share_of_cap", "rationale", "n_submitted", "rejected_by_harness", "verify_problems", "alarm",
            "train_loss_before", "proposal_cost")
    out = {k: rec.get(k) for k in keys}
    out["editor_stop"] = (rec.get("proposal_info") or {}).get("stop")
    return out


def _compact_round(rec: dict[str, Any]) -> dict[str, Any]:
    keys = ("index", "patch_id", "source", "matrices", "relative_norms", "sel_nll_u0", "sel_nll_uh", "audit_nll_u0",
            "audit_nll_uh", "criterion", "G_audit_u0", "G_audit_uh", "selected", "excluded", "diverged", "rationale",
            "fraction", "improvement", "improvement_se", "improvement_z", "improvement_z_u0")
    return {
        "step": rec["step"],
        "horizon": rec["horizon"],
        "proposer": rec["proposer"],
        "n_candidates": rec["n_candidates"],
        "accepted_edit": rec["accepted_edit"],
        "winner_index": rec["winner_index"],
        "immediate_choice_same_pool": rec["immediate_choice_same_pool"],
        "winner": rec["winner"],
        "candidates": [{k: c[k] for k in keys if k in c} for c in rec["candidates"]],
        "proposal_cost": rec["proposal_cost"],
        "editor_stop": (rec.get("proposal_info") or {}).get("stop"),
    }


def run_study(
    cfg: Config,
    conditions: list[str],
    seeds: list[int],
    *,
    out_root: str | Path | None = None,
    device: torch.device | str | None = None,
    force: bool = False,
    protocol: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every (seed, condition) in seed-major order. A failing run is logged to
    ``failures.jsonl`` and the study moves on; re-running resumes the failed runs."""
    import traceback

    corpus, dev = _setup(cfg, None, device)
    out, failures = [], []
    for seed in seeds:  # seed-major order: every condition of a seed finishes together
        for cond in conditions:
            try:
                out.append(run_policy(cfg, cond, seed, out_root=out_root, corpus=corpus, device=dev, force=force, protocol=protocol))
            except Exception as e:  # noqa: BLE001 - one run's failure must not cost the others
                failures.append({"condition": cond, "seed": seed, "error": f"{type(e).__name__}: {e}"})
                append_jsonl(
                    study_root(cfg, out_root) / "failures.jsonl",
                    {**failures[-1], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "traceback": traceback.format_exc()},
                )
                print(f"[FAILED] {cond} seed {seed}: {type(e).__name__}: {e}", flush=True)
    if failures:
        raise RuntimeError(
            f"{len(failures)} run(s) failed (details in {study_root(cfg, out_root) / 'failures.jsonl'}); "
            "re-run the same command to resume them: " + "; ".join(f"{f['condition']}/seed {f['seed']}" for f in failures)
        )
    return out


# ----------------------------------------------------------------------------- Part 3, step 1 (the rule alone)


def ceiling_combo_name(rho: float, every: int) -> str:
    return f"cap{rho * 100:g}_every{every}"


def run_steer_ceiling(
    cfg: Config,
    seeds: list[int],
    caps: list[float],
    everies: list[int],
    *,
    out_root: str | Path | None = None,
    corpus: Corpus | None = None,
    device: torch.device | str | None = None,
    force: bool = False,
    report_only: bool = False,
) -> dict[str, Any]:
    """Part 3, step 1: how much room is there? Plain AdamW once per seed, then the jump rule (one push every ``every``
    updates at the full cap, always kept) for every (cap, rhythm), on practice seeds only. A run whose training loss
    stops being finite is recorded as diverged (``diverged.json``) and not retried. Resumable: finished runs are
    reused. Writes ``ceiling_report.json`` / ``.md`` in the study folder. ``report_only``: run nothing, only rebuild
    the report from the runs already finished."""
    import traceback

    from .steer_report import ceiling_markdown, ceiling_report

    sealed = sorted(set(seeds) & set(cfg.study.eval_seeds))
    if sealed:
        raise ValueError(f"the ceiling check runs on practice seeds only; {sealed} are evaluation seeds")
    base = study_root(cfg, out_root)
    if not report_only:
        corpus, dev = _setup(cfg, corpus, device)
    failures: list[str] = []

    def one(c: Config, cond: str, seed: int, root: Path) -> None:
        d = run_dir_for(c, cond, seed, root)
        if report_only or ((d / "diverged.json").exists() and not force):
            return
        try:
            run_policy(c, cond, seed, out_root=root, corpus=corpus, device=dev, force=force)
        except FloatingPointError as e:
            write_json(d / "diverged.json", {"condition": cond, "seed": seed, "error": str(e), "config_hash": c.hash()})
            say(f"{cond_name(cond)} · seed {seed}", f"DIVERGED: {e}")
        except Exception as e:  # noqa: BLE001 - one run's failure must not cost the others
            failures.append(f"{c.study.name}/{cond}/seed {seed}: {type(e).__name__}: {e}")
            append_jsonl(base / "failures.jsonl", {"run": failures[-1], "traceback": traceback.format_exc()})
            print(f"[FAILED] {failures[-1]}", flush=True)

    # Plain AdamW does not depend on the edit cap or the push rhythm. Both are pinned for its runs, so that setting
    # the chosen values in the config file after this step does not orphan these runs (the recipe hash covers them).
    c0 = cfg.copy()
    c0.edit.rho, c0.steer.every = 0.1, 0
    for seed in seeds:
        one(c0, "adamw", seed, base.parent)
    combos: dict[str, Path] = {}
    for every in everies:
        for rho in caps:
            c = cfg.copy()
            c.edit.rho, c.steer.every = float(rho), int(every)
            c.steer.alarm_margin = 0.0  # the rule has no watcher
            c.study.name = ceiling_combo_name(rho, every)
            combos[c.study.name] = base / "combos" / c.study.name
            for seed in seeds:
                one(c, "rule_steer", seed, base / "combos")
    rep = ceiling_report(base, combos)
    write_json(base / "ceiling_report.json", rep)
    (base / "ceiling_report.md").write_text(ceiling_markdown(rep))
    if failures:
        raise RuntimeError(f"{len(failures)} run(s) failed; re-run the same command to resume them: " + "; ".join(failures))
    return rep


# ----------------------------------------------------------------------------- Experiment B


def _base_state_at(
    cfg: Config, trainer: Trainer, seed: int, t: int, out_root: str | Path | None, cache_path: Path
) -> str:
    """Load the AdamW state at step t (Experiment A's AdamW snapshot, else train it). Returns its SHA-256."""
    snap = run_dir_for(cfg, "adamw", seed, out_root) / "snapshots" / f"step_{t}.pt"
    for path in (snap, cache_path):
        if path.exists():
            trainer.load(path)
            if trainer.step != t:
                raise RuntimeError(f"{path} holds step {trainer.step}, expected {t}")
            return sha256_file(path)
    trainer.run_steps(t, category="main_step")
    trainer.save(cache_path, extra={"seed": seed, "note": "AdamW state for the shared-checkpoint experiment"})
    return sha256_file(cache_path)


def previous_round_step(cfg: Config, t: int) -> int:
    """The editing round before step t (0 = initialization): the movement anchor for a round at t."""
    return max([r for r in cfg.edit.rounds if r < t], default=0)


def adamw_weights_at(
    cfg: Config, corpus: Corpus, device: torch.device, seed: int, step: int, out_root: str | Path | None
) -> dict[str, np.ndarray]:
    """Editable weights of the plain AdamW run at ``step``: its saved snapshot, else replayed from init
    (training is deterministic, so both give the same weights; the replay is not charged to any ledger)."""
    tr = Trainer(cfg, corpus, seed, device, Ledger())
    snap = run_dir_for(cfg, "adamw", seed, out_root) / "snapshots" / f"step_{step}.pt"
    if step > 0 and snap.exists():
        tr.load(snap)
        if tr.step != step:
            raise RuntimeError(f"{snap} holds step {tr.step}, expected {step}")
    elif step > 0:
        tr.run_steps(step, category="main_step")
    return current_weights(tr.model)


def _base_sha_if_known(cfg: Config, seed: int, t: int, out_root: str | Path | None, cache_path: Path) -> str | None:
    snap = run_dir_for(cfg, "adamw", seed, out_root) / "snapshots" / f"step_{t}.pt"
    for path in (snap, cache_path):
        if path.exists():
            return sha256_file(path)
    return None


def run_shared(
    cfg: Config,
    seed: int,
    pool: str = "llm",
    *,
    out_root: str | Path | None = None,
    corpus: Corpus | None = None,
    device: torch.device | str | None = None,
    force: bool = False,
    verbose: bool = True,
    protocol: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = study_root(cfg, out_root) / "shared" / pool / f"seed_{seed}"
    t = cfg.study.shared_step
    if (out / "summary.json").exists() and not force:
        summ = read_json(out / "summary.json")
        _assert_reusable(summ, cfg, protocol, out)
        now = _base_sha_if_known(cfg, seed, t, out_root, out / "base_state.pt")
        if now is not None and summ.get("base_state_sha256") not in (None, now):
            raise RuntimeError(f"{out} was computed from a different AdamW checkpoint; re-run with --force")
        return summ
    if force and out.exists():
        old = _archive(out)
        meta = (old / "pool" / "pool_meta.json") if old else None
        now = _base_sha_if_known(cfg, seed, t, out_root, (old / "base_state.pt") if old else out / "base_state.pt")
        # keep the frozen pool (no new LLM calls) when it was generated from the same checkpoint
        if meta is not None and meta.exists() and now is not None and read_json(meta).get("base_state_sha256") == now:
            shutil.copytree(old / "pool", out / "pool")
            if (old / "base_state.pt").exists():
                shutil.copy2(old / "base_state.pt", out / "base_state.pt")
    prot = _check_protocol(cfg, protocol)
    out.mkdir(parents=True, exist_ok=True)
    corpus, dev = _setup(cfg, corpus, device)
    evals = {k: corpus.evals[k].to(dev) for k in ("selection", "audit")}
    ledger = Ledger()
    trainer = Trainer(cfg, corpus, seed, dev, ledger)
    T = cfg.train.total_steps
    h = cfg.edit.horizon
    bs = cfg.train.eval_batch_size
    base_sha = _base_state_at(cfg, trainer, seed, t, out_root, out / "base_state.pt")
    s_t = trainer.snapshot()
    W = current_weights(trainer.model)

    # ---- one frozen pool per seed
    pool_path = out / "pool" / "proposals"
    if pool_path.with_suffix(".json").exists():
        pool_patches = load_patches(pool_path)
    else:
        proposer = make_proposer(pool, cfg, seed=seed, condition=f"shared_{pool}")
        if proposer is None:
            raise ValueError("pool kind must be llm | random | gradient | jump | scripted")
        anchor_step = anchor_w = None
        if pool in ("jump", "llm", "llm_fb"):  # the jump rule and the editor's movement tool: AdamW's movement since the previous round
            anchor_step = previous_round_step(cfg, t)
            anchor_w = adamw_weights_at(cfg, corpus, dev, seed, anchor_step, out_root)
        ctx = RoundContext(trainer, cfg, t, 0, 1, h, [], out / "pool", tag=f"shared_{pool}",
                           anchor_step=anchor_step, anchor_weights=anchor_w)
        (out / "pool").mkdir(parents=True, exist_ok=True)
        prop = proposer.propose(ctx)
        if not states_equal(s_t, trainer.snapshot()):
            raise RuntimeError("proposer modified the trainer state")
        pool_patches = [p for p in prop.patches if check_patch(p, W, cfg.edit).ok][: cfg.edit.max_candidates]
        save_patches(pool_path, pool_patches)
        write_json(out / "pool" / "proposal_cost.json", {"cost": prop.cost, "info": prop.info, "attempts": prop.attempts})
        write_json(out / "pool" / "pool_meta.json", {"base_state_sha256": base_sha, "config_hash": cfg.hash(), "pool": pool, "seed": seed})

    twins: list[Patch] = []
    for p in pool_patches:
        for k in range(cfg.study.shared_randomizations):
            twins.append(svd_randomize(p, np_rng(seed, "svd-twin", t, p.patch_id, k), tag=str(k)))
    candidates = [Patch.noop()] + pool_patches + twins
    kinds = ["noop"] + ["pool"] * len(pool_patches) + ["svd_twin"] * len(twins)

    # ---- phase 1: every candidate to u = h
    eval_us = sorted(set([0, h] + list(range(cfg.train.eval_every, T - t + 1, cfg.train.eval_every)) + [T - t]))
    curves: list[dict[int, dict[str, float]]] = []
    blocks: dict[tuple[int, int], dict[str, Any]] = {}  # (candidate, u) -> per-block selection sums
    diverged: dict[int, str] = {}
    states: dict[int, Any] = {}

    def ev(i: int, u: int) -> dict[str, float]:
        sel = evaluate(trainer.model, evals["selection"], bs, dev, ledger, "branch_trajectory_eval", per_block=u in (0, h))
        if u in (0, h):
            blocks[(i, u)] = sel
        out_ = {"sel": sel["nll"], "audit": evaluate(trainer.model, evals["audit"], bs, dev, ledger, "branch_trajectory_eval")["nll"]}
        if not all(np.isfinite(list(out_.values()))):
            raise FloatingPointError("non-finite held-out NLL")
        return out_

    for i, cand in enumerate(candidates):
        trainer.restore(s_t)
        apply_patch(trainer.model, cand)
        after = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
        problems = verify_applied_difference(s_t.model, after, cand, trainer.model, cfg.edit, W)
        if problems:
            raise RuntimeError(f"tensor-difference audit failed for {cand.patch_id}: {problems}")
        curve: dict[int, dict[str, float]] = {}
        try:
            curve[0] = ev(i, 0)
            for u in [x for x in eval_us if 0 < x <= h]:
                trainer.run_steps(u - (trainer.step - t), category="rejected_branch_step")
                curve[u] = ev(i, u)
            states[i] = trainer.snapshot()
        except FloatingPointError as e:
            if i == 0:
                raise
            diverged[i] = str(e)
        curves.append(curve)

    pool_idx = [0] + [i for i, k in enumerate(kinds) if k == "pool" and i not in diverged]

    def choose(u: int) -> int:
        sig, ok = _significance([blocks[(i, u)] for i in pool_idx], cfg.edit.tie_z, cfg.edit.tie_margin)
        return pool_idx[select_index([curves[i][u]["sel"] for i in pool_idx], cfg.edit.tie_margin, ok)]

    imm, look = choose(0), choose(h)
    needed = (set(range(len(candidates))) if cfg.study.shared_train_all else {0, imm, look}) - set(diverged)

    # ---- phase 2: continue to T
    for i in sorted(needed):
        trainer.restore(states[i])
        try:
            for u in [x for x in eval_us if x > h]:
                trainer.run_steps(u - (trainer.step - t), category="rejected_branch_step")
                curves[i][u] = ev(i, u)
        except FloatingPointError as e:
            if i == 0:
                raise
            diverged[i] = str(e)
        if verbose and (T - t) in curves[i]:
            say(f"Exp. B · {pool} pool · seed {seed}", f"candidate {i} ({'no edit' if i == 0 else kinds[i]}): final perplexity "
                f"{math.exp(min(curves[i][T - t]['audit'], 50)):.2f} on the audit text (lower is better)")

    noop_c = curves[0]
    cand_rows = []
    for i, (cand, kind) in enumerate(zip(candidates, kinds)):
        c = curves[i]
        summ = cand.summary(W)
        summ["patch_kind"] = summ.pop("kind", None)
        cand_rows.append(
            {
                "index": i,
                **summ,
                "kind": kind,  # role in this experiment: noop | pool | svd_twin
                "diverged": diverged.get(i),
                "curve": {str(u): v for u, v in sorted(c.items())},
                "G_audit": {str(u): noop_c[u]["audit"] - v["audit"] for u, v in sorted(c.items()) if u in noop_c},
                "G_sel": {str(u): noop_c[u]["sel"] - v["sel"] for u, v in sorted(c.items()) if u in noop_c},
            }
        )
    final_u = T - t
    summary = {
        "seed": seed,
        "pool_kind": pool,
        "config_hash": cfg.hash(),
        "protocol": prot,
        "base_state_sha256": base_sha,
        "t": t,
        "T": T,
        "h": h,
        "candidates": cand_rows,
        "immediate_winner": imm,
        "lookahead_winner": look,
        "final_audit": {
            "noop": noop_c[final_u]["audit"],
            "immediate": curves[imm][final_u]["audit"] if final_u in curves[imm] else None,
            "lookahead": curves[look][final_u]["audit"] if final_u in curves[look] else None,
        },
        "H2_immediate_minus_lookahead": (
            curves[imm][final_u]["audit"] - curves[look][final_u]["audit"]
            if final_u in curves[imm] and final_u in curves[look]
            else None
        ),
        "selectors_agree": imm == look,
        "ledger": ledger.to_dict(),
    }
    write_json(out / "summary.json", summary)
    return summary


# ----------------------------------------------------------------------------- live editor check


def run_editor_check(
    cfg: Config,
    seed: int,
    step: int | None = None,
    *,
    select: bool = False,
    out_root: str | Path | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """One live editor round outside any study run: the pipeline and isolation check before freezing.

    Rebuilds the plain AdamW state at ``step`` for ``seed`` (its snapshot if saved, else trained), with
    the movement anchor at the previous round, runs the configured LLM editor once, and archives the
    transcript, tool log and proposals under ``<study>/editor_check/seed_<s>/step_<t>-<time>/``. With
    ``select`` every candidate and the no-op are also continued for h updates and selected, exactly as
    in a TA-WSP round. Evaluation seeds are refused: they stay sealed until the protocol is frozen.
    """
    if seed in cfg.study.eval_seeds:
        raise ValueError(f"seed {seed} is an evaluation seed; use a pilot or preview seed (e.g. 201)")
    T = cfg.train.total_steps
    t = int(step if step is not None else cfg.study.shared_step)
    if not 0 < t < T:
        raise ValueError(f"step must be in (0, {T})")
    corpus, dev = _setup(cfg, None, device)
    ledger = Ledger()
    trainer = Trainer(cfg, corpus, seed, dev, ledger)
    snap = run_dir_for(cfg, "adamw", seed, out_root) / "snapshots" / f"step_{t}.pt"
    if snap.exists():
        trainer.load(snap)
        say("train", f"loaded the saved model at update {t} for seed {seed}")
    else:
        say("train", f"no saved model at update {t} for seed {seed}: training it now with AdamW ({t} updates)")
        trainer.run_steps(t, on_step=_progress("train", t))
    anchor_step = previous_round_step(cfg, t)
    say("train", f"getting the weights at update {anchor_step} (the previous round), for the movement tools")
    anchor_w = adamw_weights_at(cfg, corpus, dev, seed, anchor_step, out_root)
    out = study_root(cfg, out_root) / "editor_check" / f"seed_{seed}" / f"step_{t}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    rounds = sorted(r for r in cfg.edit.rounds if 0 < r < T)
    r_idx = rounds.index(t) if t in rounds else 0
    proposer = make_proposer("llm", cfg, seed=seed, condition="editor_check")
    assert proposer is not None
    say("check", f"starting the live round: {cfg.editor.backend} {cfg.editor.model} ({cfg.editor.effort}) edits seed {seed} at update {t}"
                 + ("; afterwards each suggestion is judged" if select else ""))
    write_json(out / "config.json", {"seed": seed, "step": t, "select": select, "config_hash": cfg.hash(), "config": cfg.to_dict()})
    t0 = time.time()
    summary: dict[str, Any] = {"seed": seed, "step": t, "anchor_step": anchor_step, "backend": cfg.editor.backend,
                               "model": cfg.editor.model, "effort": cfg.editor.effort, "archive": str(out)}
    if select:
        evals = {k: corpus.evals[k].to(dev) for k in ("selection", "audit")}
        rec = run_round(trainer, proposer, cfg, evals, cfg.edit.horizon, r_idx, len(rounds), [], archive_dir=out,
                        tag="editor_check", anchor_step=anchor_step, anchor_weights=anchor_w)
        rec.pop(KEPT_WEIGHTS_KEY, None)
        comp = _compact_round(rec)
        summary.update({"round": comp, "accepted_edit": comp["accepted_edit"], "proposal_cost": rec["proposal_cost"],
                        "editor_stop": comp["editor_stop"], "workspace_calls": (rec.get("proposal_info") or {}).get("workspace_calls")})
    else:
        s_t = trainer.snapshot()
        ctx = RoundContext(trainer, cfg, t, r_idx, len(rounds), cfg.edit.horizon, [], out, tag="editor_check",
                           anchor_step=anchor_step, anchor_weights=anchor_w)
        prop = proposer.propose(ctx)
        if not states_equal(s_t, trainer.snapshot()):
            raise RuntimeError("the editor modified the trainer state")
        W = current_weights(trainer.model)
        save_patches(out / "proposals", prop.patches)
        summary.update({
            "editor_stop": prop.info.get("stop"),
            "workspace_calls": prop.info.get("workspace_calls"),
            "proposal_cost": prop.cost,
            "candidates": [{**p.summary(W), "admissible": check_patch(p, W, cfg.edit).ok} for p in prop.patches],
            "invalid_attempts": [a.get("error") for a in prop.attempts if not a.get("valid")],
        })
    summary["wall_seconds"] = time.time() - t0
    write_json(out / "summary.json", summary)
    say("check", f"done in {mmss(summary['wall_seconds'])}: editor stopped with '{summary.get('editor_stop')}'"
                 + (f", edit kept: {'yes' if summary.get('accepted_edit') else 'no'}" if select else "")
                 + f" · files: {out}")
    return summary


def _progress(tag: str, total: int, every: int = 100) -> Any:
    """on_step callback printing training progress (update, loss, speed, time left)."""
    t0, start = time.time(), [None]

    def cb(tr: Trainer) -> None:
        if start[0] is None:
            start[0] = tr.step - 1
        done = tr.step - start[0]
        if done % every and done != total:
            return
        el = time.time() - t0
        loss = tr.train_log[-1]["loss"] if getattr(tr, "train_log", None) else float("nan")
        left = el / done * (total - done) if done else 0
        say(tag, f"update {done}/{total} · training loss {loss:.3f} · {done / max(el, 1e-9):.1f} updates/s · about {mmss(left)} left")
    return cb


# ----------------------------------------------------------------------------- compute-matched AdamW


def run_compute_matched(
    cfg: Config,
    seed: int,
    reference: str = "tawsp",
    match: str = "seconds",
    *,
    out_root: str | Path | None = None,
    corpus: Corpus | None = None,
    device: torch.device | str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Continue the AdamW run past T until its method compute equals ``reference``'s.

    A stored result is reused only while both inputs (the reference run and the
    AdamW run) are unchanged; otherwise it is recomputed, since it is derived data.
    """
    out = run_dir_for(cfg, f"adamw_matched_{reference}_{match}", seed, out_root)
    ref = read_json(run_dir_for(cfg, reference, seed, out_root) / "summary.json")
    base_dir = run_dir_for(cfg, "adamw", seed, out_root)
    base = read_json(base_dir / "summary.json")
    for name, s in ((reference, ref), ("adamw", base)):
        _assert_reusable(s, cfg, None, run_dir_for(cfg, name, seed, out_root))
    key = "method_seconds" if match == "seconds" else "method_token_passes"
    target = float(ref["ledger"][key])
    if (out / "summary.json").exists() and not force:
        prev = read_json(out / "summary.json")
        if (
            prev.get("config_hash") == cfg.hash()
            and prev.get("target") == target
            and prev.get("base_ledger_method_seconds") == base["ledger"]["method_seconds"]
        ):
            return prev
    corpus, dev = _setup(cfg, corpus, device)
    evals = {k: corpus.evals[k].to(dev) for k in ("selection", "audit")}
    ledger = Ledger.from_dict(base["ledger"])
    trainer = Trainer(cfg, corpus, seed, dev, ledger)
    trainer.load(base_dir / "final_state.pt")
    cap = 3 * cfg.train.total_steps
    extra = 0
    while (ledger.method_seconds if match == "seconds" else ledger.method_token_passes) < target and extra < cap:
        trainer.train_step()
        extra += 1
    bs = cfg.train.eval_batch_size
    sel = evaluate(trainer.model, evals["selection"], bs, dev, None)
    aud = evaluate(trainer.model, evals["audit"], bs, dev, None)
    out.mkdir(parents=True, exist_ok=True)
    atomic_torch_save({k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}, out / "final_model.pt")
    summary = {
        "condition": f"adamw_matched_{reference}_{match}",
        "seed": seed,
        "config_hash": cfg.hash(),
        "reference": reference,
        "match": match,
        "target": target,
        "base_ledger_method_seconds": base["ledger"]["method_seconds"],
        "extra_updates": extra,
        "final": {"step": trainer.step, "sel_nll": sel["nll"], "audit_nll": aud["nll"], "audit_ppl": float(np.exp(aud["nll"]))},
        "ledger": ledger.to_dict(),
    }
    write_json(out / "summary.json", summary)
    return summary


# ----------------------------------------------------------------------------- protocol / test


def freeze_protocol(cfg: Config, path: str | Path, notes: str = "", force: bool = False) -> dict[str, Any]:
    from .editor.prompts import PROMPT_VERSION, SYSTEM_TEMPLATE, steer_fingerprint
    from .editor.workspace import TOOL_SPECS
    from .expr import LANGUAGE_REFERENCE
    from .utils import sha256_json, sha256_text

    path = Path(path)
    if path.exists():
        if not force:
            raise RuntimeError(f"{path} already exists (the protocol is frozen). Re-freezing changes the recipe that "
                               "evaluation runs are checked against; pass --force to archive it and freeze again.")
        _archive(path)
    editor: dict[str, Any] = {
        "backend": cfg.editor.backend,
        "model": cfg.editor.model,
        "effort": cfg.editor.effort,
        "fallbacks": cfg.editor.fallbacks,
    }
    if cfg.editor.backend == "codex":
        from .editor.codex import image_provenance

        editor.update(image_provenance(cfg))
    corpus = prepare_corpus(cfg.data)
    protocol = {
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_hash": cfg.hash(),
        "config": cfg.to_dict(),
        "code_fingerprint": code_fingerprint(),
        "prompt_version": PROMPT_VERSION,
        "system_template_sha256": sha256_text(SYSTEM_TEMPLATE),
        "language_reference_sha256": sha256_text(LANGUAGE_REFERENCE),
        "tool_specs_sha256": sha256_json(TOOL_SPECS),
        **({"steer_sha256": steer_fingerprint(getattr(cfg.steer, "instructions", "part3"))} if cfg.steer.every > 0 else {}),
        "data_fingerprint": corpus.manifest.get("fingerprint"),
        "editor": editor,
        "conditions": {c: CONDITIONS[c]["desc"] for c in CONDITIONS},
        "budgets": {
            "inspection": cfg.edit.inspection_budget,
            "probe_batches": cfg.edit.probe_budget,
            "candidates": cfg.edit.max_candidates,
            "rho": cfg.edit.rho,
            "rank": cfg.edit.max_rank,
            "matrices": cfg.edit.max_matrices,
        },
        "eval_seeds": cfg.study.eval_seeds,
        "pilot_seeds": cfg.study.pilot_seeds,
        "notes": notes,
    }
    protocol["protocol_hash"] = sha256_json(protocol)
    write_json(path, protocol)
    return protocol


def run_test_eval(
    cfg: Config,
    protocol_path: str | Path,
    *,
    out_root: str | Path | None = None,
    device: torch.device | str | None = None,
    confirm_frozen: bool = False,
) -> dict[str, Any]:
    """Evaluate every finished run on the WikiText-2 test split (after freezing only)."""
    if not confirm_frozen:
        raise RuntimeError("test evaluation happens once, after all decisions are frozen: pass --confirm-frozen")
    protocol = read_json(protocol_path)
    root = study_root(cfg, out_root)
    corpus, dev = _setup(cfg, None, device)
    test = corpus.evals["test"].to(dev)
    from .model import build_model

    model = build_model(cfg.model, 0).to(dev)
    rows = []
    for summ_path in sorted(root.glob("*/seed_*/summary.json")):
        s = read_json(summ_path)
        mpath = summ_path.parent / "final_model.pt"
        if not mpath.exists():
            continue
        if s.get("config_hash") != protocol["config_hash"]:
            rows.append({"run": str(summ_path.parent), "skipped": "config hash differs from protocol"})
            continue
        model.load_state_dict(torch.load(mpath, map_location="cpu"))
        r = evaluate(model, test, cfg.train.eval_batch_size, dev)
        rows.append({"condition": s["condition"], "seed": s["seed"], "test_nll": r["nll"], "test_ppl": r["ppl"]})
    result = {"protocol_hash": protocol["protocol_hash"], "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": rows}
    write_json(root / "test_results.json", result)
    return result


def load_json_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
