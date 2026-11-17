"""Held-out evaluation: exact token-averaged NLL (and NiNo's batch-mean variant)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .accounting import Ledger
from .data import EvalSet
from .model import GPT
from .utils import DeviceTimer, eval_mode


@torch.inference_mode()
def evaluate(
    model: GPT,
    eval_set: EvalSet,
    batch_size: int,
    device: torch.device | str,
    ledger: Ledger | None = None,
    category: str = "trajectory_eval",
    per_block: bool = False,
) -> dict[str, Any]:
    """Token-averaged NLL over *every* scored token (full blocks + tail block).

    With ``per_block=True`` the per-block NLL sums are returned too (used for the
    paired standard error of a candidate's improvement over the no-op).
    """
    total = 0.0
    n = 0
    sums: list[np.ndarray] = []
    counts: list[int] = []
    with DeviceTimer(device) as timer, eval_mode(model):
        parts = list(eval_set.blocks.split(batch_size))
        if eval_set.tail is not None:
            parts.append(eval_set.tail)
        for chunk in parts:
            chunk = chunk.to(device, non_blocking=True)
            if per_block:
                s_b = model.loss_per_sequence(chunk).cpu().double().numpy()
                sums.append(s_b)
                counts += [chunk.shape[1] - 1] * chunk.shape[0]
                total += float(s_b.sum())
                n += chunk.shape[0] * (chunk.shape[1] - 1)
            else:
                s, k = model.loss_sum(chunk)
                total += float(s.item())
                n += k
        nll = total / max(n, 1)
    if ledger is not None:
        ledger.add(category, count=1, tokens=eval_set.n_tokens, passes=eval_set.n_tokens, seconds=timer.seconds)
    out: dict[str, Any] = {"nll": nll, "ppl": _safe_exp(nll), "tokens": n, "seconds": timer.seconds}
    if per_block:
        out["block_sums"] = np.concatenate(sums)
        out["block_tokens"] = np.asarray(counts, dtype=np.float64)
    return out


def paired_improvement(base: dict[str, Any], cand: dict[str, Any]) -> tuple[float, float]:
    """Improvement (base - cand, nats/token) and its standard error across eval blocks."""
    nb, nc = base["block_sums"], cand["block_sums"]
    w = base["block_tokens"]
    diff = (nb - nc) / w  # per-token improvement within each block
    mean = float((nb - nc).sum() / w.sum())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("inf")
    return mean, se


@torch.inference_mode()
def evaluate_nino_style(
    model: GPT, eval_set: EvalSet, batch_size: int, device: torch.device | str
) -> dict[str, Any]:
    """Replicates NiNo/HF ``get_eval_loss``: mean over eval batches of each batch-mean loss.

    (Each batch loss is ``repeat``-ed ``per_device_eval_batch_size`` times before the
    mean, so a short final batch gets the same weight as a full one.)
    """
    means = []
    with eval_mode(model):
        for chunk in eval_set.blocks.split(batch_size):
            s, k = model.loss_sum(chunk.to(device))
            means.append(float((s / k).item()))
    nll = sum(means) / max(len(means), 1)
    return {"nll": nll, "ppl": _safe_exp(nll), "batches": len(means)}


def _safe_exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return float("inf")
