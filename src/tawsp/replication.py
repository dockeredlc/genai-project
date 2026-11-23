"""Replication of NiNo's AdamW baseline, Wiki/3-64 (Knyazev et al., ICLR 2025, Table 1).

Reported target: median 13,500 updates to validation perplexity 147 over three runs.
Setup copied from NiNo's ``train_lm.py``: WikiText-103 raw, GPT-2 tokenizer,
HF ``group_texts`` preprocessing with block 1024, batch 32, AdamW lr 2e-4 and
weight decay 1e-2 (NiNo's no-decay rule), constant schedule, fp32, 4 epochs, with
DataLoader(shuffle=True) epoch semantics. As in NiNo, the eval runs *before* the
update whenever ``(completed_steps + 1) % 500 == 0``, using the mean of per-batch
mean losses over the validation split (eval batch 32), and training stops at the
first eval with perplexity <= target.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .accounting import Ledger
from .config import Config
from .data import prepare_corpus
from .evaluate import evaluate_nino_style
from .trainer import Trainer
from .utils import append_jsonl, configure_determinism, env_info, read_json, resolve_device, write_json


def replication_config(base: Config | None = None) -> Config:
    cfg = (base or Config()).copy()
    cfg.data.dataset = "wikitext-103-raw-v1"
    cfg.data.pipeline = "nino"
    cfg.data.context = 1024
    cfg.data.sampler = "epoch"
    cfg.optim.lr = 2e-4
    cfg.optim.weight_decay = 1e-2
    cfg.optim.schedule = "constant"
    cfg.train.batch_size = 32
    cfg.train.micro_batch_size = min(cfg.train.micro_batch_size, 8)
    cfg.train.eval_batch_size = 32  # per_device_eval_batch_size in NiNo
    cfg.study.name = "nino_replication"
    return cfg


def run_replication(
    cfg: Config,
    seed: int,
    *,
    out_root: str | Path | None = None,
    eval_every: int = 500,
    stop_at_target: bool = True,
    max_steps: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    out = Path(out_root or cfg.study.out_dir) / cfg.study.name / f"seed_{seed}"
    if (out / "summary.json").exists() and not force:
        return read_json(out / "summary.json")
    out.mkdir(parents=True, exist_ok=True)
    (out / "curve.jsonl").unlink(missing_ok=True)
    dev = resolve_device(cfg.train.device)
    configure_determinism(cfg.train.deterministic)
    corpus = prepare_corpus(cfg.data)
    val = corpus.evals["validation"]
    ledger = Ledger()
    trainer = Trainer(cfg, corpus, seed, dev, ledger)
    n_blocks = corpus.train_blocks.shape[0]
    steps_per_epoch = math.ceil(n_blocks / cfg.train.batch_size)
    total = cfg.study.max_epochs * steps_per_epoch
    if max_steps is not None:
        total = min(total, max_steps)
    write_json(out / "config.json", {"seed": seed, "config": cfg.to_dict(), "steps_per_epoch": steps_per_epoch, "total_steps": total})
    write_json(out / "env.json", {**env_info(dev), "data_manifest": corpus.manifest})
    t0 = time.time()
    reached: int | None = None
    curve = []
    while trainer.step < total:
        if (trainer.step + 1) % eval_every == 0:
            r = evaluate_nino_style(trainer.model, val, cfg.train.eval_batch_size, dev)
            row = {"completed_steps": trainer.step, "nino_label_step": trainer.step + 1, "val_loss": r["nll"], "val_ppl": r["ppl"], "wall_seconds": time.time() - t0}
            curve.append(row)
            append_jsonl(out / "curve.jsonl", row)
            from .editor.live import mmss, say

            done_n = trainer.step + 1
            left = f", about {mmss(row['wall_seconds'] / max(1, done_n - (curve[0]['nino_label_step'] - eval_every)) * (total - done_n))} left" if done_n < total else ""
            say(f"replication · seed {seed}", f"update {done_n:,} of {total:,} · perplexity {r['ppl']:.2f} (goal: {cfg.study.target_ppl} "
                f"by about 13,500, like the NiNo paper) · {mmss(row['wall_seconds'])} so far{left}")
            if r["ppl"] <= cfg.study.target_ppl and reached is None:
                reached = trainer.step
                if stop_at_target:
                    break
        trainer.train_step()
    summary = {
        "seed": seed,
        "target_ppl": cfg.study.target_ppl,
        "reached_target_at_completed_steps": reached,
        "reached_target_nino_label": None if reached is None else reached + 1,
        "nino_reported_median_steps": cfg.study.nino_reported_steps,
        "final_completed_steps": trainer.step,
        "steps_per_epoch": steps_per_epoch,
        "best_val_ppl": min((c["val_ppl"] for c in curve), default=None),
        "curve": curve,
        "ledger": ledger.to_dict(),
        "wall_seconds": time.time() - t0,
    }
    write_json(out / "summary.json", summary)
    return summary


def summarize_replication(cfg: Config, seeds: list[int], out_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(out_root or cfg.study.out_dir) / cfg.study.name
    rows = []
    for s in seeds:
        p = root / f"seed_{s}" / "summary.json"
        if p.exists():
            d = read_json(p)
            rows.append({"seed": s, "steps": d["reached_target_nino_label"], "best_ppl": d["best_val_ppl"]})
    reached = [r["steps"] for r in rows if r["steps"] is not None]
    return {
        "runs": rows,
        "median_steps_to_target": float(np.median(reached)) if reached else None,
        "nino_reported_median": cfg.study.nino_reported_steps,
        "target_ppl": cfg.study.target_ppl,
    }
