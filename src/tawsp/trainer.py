"""AdamW trainer with exact full-state branching.

A :class:`TrainState` is everything that determines the future of a run: weights,
AdamW moments and step counters, the learning-rate schedule position (the step),
the sampler position (also the step: minibatches are a pure function of
``(seed, step)``), the RNG states, and the training-side diagnostics. Restoring a
state and running ``h`` updates is therefore exactly the counterfactual
continuation ``U_h(theta, s_t)`` of the proposal. On deterministic backends (CPU,
CUDA with deterministic kernels) it is reproducible bit-for-bit.
"""

from __future__ import annotations

import copy
import math
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .accounting import Ledger
from .config import Config, OptimConfig
from .data import BatchSampler, Corpus
from .model import GPT, POSITION_MATRIX, build_model, editable_matrices
from .utils import DeviceTimer, atomic_torch_save, derive_seed


def build_optimizer(model: GPT, cfg: OptimConfig) -> torch.optim.AdamW:
    """AdamW with NiNo's exact parameter grouping (substring match on names)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if any(nd in name for nd in cfg.no_decay) else decay).append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    # one fixed kernel path (same arithmetic in every branch); Part 4 may ask for the fused CUDA kernel instead
    fused = bool(getattr(cfg, "fused", False)) and all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(
        groups,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        **({"fused": True} if fused else {"foreach": False}),
    )


def _nanmean(rows: list[list[float]]) -> np.ndarray:
    """Column means that leave out skipped updates (their gradient norms are recorded as nan). Without any nan this
    is exactly np.mean."""
    a = np.asarray(rows, dtype=np.float64)
    if not np.isnan(a).any():
        return np.mean(a, axis=0)
    ok = ~np.isnan(a)
    return np.where(ok.any(0), np.where(ok, a, 0.0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)


def _clone_tree(obj: Any, device: torch.device | str | None = "cpu") -> Any:
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        return t.to(device, copy=True) if device is not None else t.clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tree(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v, device) for v in obj)
    return copy.deepcopy(obj)


@dataclass
class TrainState:
    step: int
    model: dict[str, torch.Tensor]
    optim: dict[str, Any]
    rng: dict[str, Any]
    diag: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def tensors_equal(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(tensors_equal(x, y) for x, y in zip(a, b))
    return a == b


def max_abs_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    return max(float((a[k].cpu().double() - b[k].cpu().double()).abs().max()) for k in a)


def states_equal(a: TrainState, b: TrainState) -> bool:
    """Bitwise equality of step, weights and the full AdamW state."""
    return a.step == b.step and tensors_equal(a.model, b.model) and tensors_equal(a.optim["state"], b.optim["state"])


class Trainer:
    def __init__(
        self,
        cfg: Config,
        corpus: Corpus,
        seed: int,
        device: torch.device | str,
        ledger: Ledger | None = None,
        model: GPT | None = None,
    ):
        self.cfg = cfg
        self.corpus = corpus
        self.seed = int(seed)
        self.device = torch.device(device)
        self.ledger = ledger if ledger is not None else Ledger()
        self.model = (model if model is not None else build_model(cfg.model, seed)).to(self.device)
        # Part 4: matrix products in a 16-bit format on CUDA (weights and AdamW stay fp32). "bf16" for GPUs that have
        # it in hardware (A100, L4, H100); "fp16" for the T4, which does not: float16 needs a gradient scaler, so
        # that small gradients do not vanish on the way back (the same recipe as nanoGPT's).
        prec = getattr(cfg.train, "precision", "fp32")
        self.scaler: Any = None
        self.amp_skipped = 0  # updates the scaler skipped because a gradient overflowed in float16
        if prec in ("bf16", "fp16") and self.device.type == "cuda":
            self.model.amp_dtype = torch.bfloat16 if prec == "bf16" else torch.float16
            if prec == "fp16":
                self.scaler = torch.amp.GradScaler("cuda")
        # Part 4: the training loss compiled on CUDA (the model itself, its names and every other use stay as they are)
        self._loss_sum = self.model.loss_sum
        if getattr(cfg.train, "compile", False) and self.device.type == "cuda":
            self._loss_sum = torch.compile(self.model.loss_sum)
        self.model.train()
        self.optimizer = build_optimizer(self.model, cfg.optim)
        self.sampler = BatchSampler(
            corpus.train_blocks.shape[0], cfg.train.batch_size, derive_seed(seed, "data"), cfg.data.sampler
        )
        self.step = 0
        self.editable = editable_matrices(self.model)
        self._names = list(self.editable)
        # training-side diagnostics (part of the state, so branches cannot leak into them)
        self.train_log: list[dict[str, Any]] = []
        self._window: deque[tuple[int, float, list[float]]] = deque(maxlen=max(cfg.train.log_every, 50))
        self._w_at_log = self._editable_copy()
        self._gtrack: dict[str, Any] | None = None  # Part 3: see track_gradients (off unless a Claude steering run asks)

    # ------------------------------------------------------------------ schedule
    def lr_at(self, step: int) -> float:
        o = self.cfg.optim
        lr = o.lr
        if o.warmup_steps > 0:
            lr *= min(1.0, (step + 1) / o.warmup_steps)
        if o.schedule == "constant":
            return lr
        T = max(self.cfg.train.total_steps, 1)
        frac = min(step / T, 1.0)
        if o.schedule == "cosine":
            r = float(getattr(o, "min_lr_ratio", 0.0) or 0.0)
            if r:  # Part 4 (GPT-3 recipe): decay to r * lr instead of 0
                return lr * (r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * frac)))
            return lr * 0.5 * (1.0 + math.cos(math.pi * frac))
        if o.schedule == "linear":
            return lr * (1.0 - frac)
        raise ValueError(f"unknown schedule {o.schedule}")

    # ------------------------------------------------------------------ steps
    def train_step(self, category: str = "main_step") -> float:
        step = self.step
        torch.manual_seed(derive_seed(self.seed, "dropout", step))  # identical masks in every branch
        idx = self.sampler.indices(step)
        with DeviceTimer(self.device) as timer:
            batch = self.corpus.train_batch(idx, self.device)
            n_pred = batch.shape[0] * (batch.shape[1] - 1)
            self.optimizer.zero_grad(set_to_none=True)
            loss_total = torch.zeros((), device=self.device)
            sc = self.scaler
            for mb in batch.split(self.cfg.train.micro_batch_size):
                s, _ = self._loss_sum(mb)
                (s / n_pred if sc is None else sc.scale(s / n_pred)).backward()
                loss_total += s.detach()
            if sc is not None:
                sc.unscale_(self.optimizer)  # gradients back at their true size, before clipping and before anyone reads them
            if self.cfg.optim.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.optim.grad_clip)
            gn = torch.stack([p.grad.detach().norm() for p in self.editable.values()])
            lr = self.lr_at(step)
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            skipped = False
            if sc is None:
                self.optimizer.step()
            else:
                before = sc.get_scale()
                sc.step(self.optimizer)  # leaves the weights alone if a gradient is not finite (float16 overflow)
                sc.update()
                skipped = sc.get_scale() < before
            loss = float((loss_total / n_pred).item())
            gn_list = gn.tolist()
        if skipped:  # count it, and keep its (non-finite) gradients out of the diagnostics and the gradient average
            self.amp_skipped += 1
            gn_list = [float("nan")] * len(gn_list)
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        self.step += 1
        if self._gtrack is not None and not skipped:
            self._track_gradients()
        tokens = int(batch.numel())
        self.ledger.add(category, count=1, tokens=tokens, passes=3 * tokens, seconds=timer.seconds)
        self._record(step, loss, gn_list, lr)
        return loss

    def run_steps(self, n: int, category: str = "main_step", on_step: Callable[["Trainer"], None] | None = None) -> None:
        for _ in range(int(n)):
            self.train_step(category)
            if on_step is not None:
                on_step(self)

    # ------------------------------------------------------------------ diagnostics
    def _editable_copy(self) -> dict[str, torch.Tensor]:
        return {k: p.detach().to("cpu", copy=True) for k, p in self.editable.items()}

    def _record(self, step: int, loss: float, gn: list[float], lr: float) -> None:
        self._window.append((step, loss, gn))
        every = self.cfg.train.log_every
        if self.step % every == 0:
            recent = list(self._window)[-every:]
            gmean = _nanmean([g for _, _, g in recent])
            now = self._editable_copy()
            self.train_log.append(
                {
                    "step": self.step,
                    "loss": float(np.mean([l for _, l, _ in recent])),
                    "lr": lr,
                    "grad_norm": {n: float(v) for n, v in zip(self._names, gmean)},
                    "update_norm": {n: float((now[n] - self._w_at_log[n]).norm()) for n in self._names},
                }
            )
            self._w_at_log = now

    # ------------------------------------------------------------------ Part 3: gradient average for the editor
    def track_gradients(self, positions: int | None, window: int) -> None:
        """Keep the mean training gradient (as AdamW received it) over the last ``window`` updates, in blocks of
        train.log_every updates, for the editable matrices and, with ``positions``, the position-embedding rows the
        student uses. Read only: the training arithmetic is unchanged. Restored with the state (resume)."""
        every = self.cfg.train.log_every
        self._gtrack = {"positions": int(positions) if positions else None, "blocks": deque(maxlen=max(1, window // every)),
                        "sum": None, "count": 0, "pos_norms": deque(maxlen=50)}

    @torch.no_grad()
    def _track_gradients(self) -> None:
        g = self._gtrack
        assert g is not None
        grads = {k: p.grad.detach() for k, p in self.editable.items()}
        if g["positions"]:
            grads[POSITION_MATRIX] = self.model.wpe.weight.grad[: g["positions"]].detach()
            g["pos_norms"].append(float(grads[POSITION_MATRIX].norm()))
        if g["sum"] is None:
            g["sum"] = {k: v.clone() for k, v in grads.items()}
        else:
            for k, v in grads.items():
                g["sum"][k].add_(v)
        g["count"] += 1
        if self.step % self.cfg.train.log_every == 0:
            g["blocks"].append(({k: v.to("cpu", copy=True) for k, v in g["sum"].items()}, g["count"]))
            g["sum"], g["count"] = None, 0

    def grad_average(self) -> tuple[dict[str, np.ndarray], int] | None:
        """(mean training gradient per matrix over the kept blocks, number of updates averaged), or None."""
        g = self._gtrack
        if g is None or not g["blocks"]:
            return None
        n = sum(c for _, c in g["blocks"])
        names = list(g["blocks"][0][0])
        return {k: (sum(b[k].double() for b, _ in g["blocks"]) / n).numpy() for k in names}, n

    def recent_position_grad_norm(self) -> float | None:
        g = self._gtrack
        return float(np.mean(g["pos_norms"])) if g is not None and g["pos_norms"] else None

    def recent_losses(self, k: int = 50) -> list[float]:
        return [l for _, l, _ in list(self._window)[-k:]]

    def recent_grad_norms(self, k: int = 50) -> dict[str, float]:
        recent = list(self._window)[-k:]
        if not recent:
            return {n: float("nan") for n in self._names}
        g = _nanmean([x[2] for x in recent])
        return {n: float(v) for n, v in zip(self._names, g)}

    # ------------------------------------------------------------------ state
    def _rng_state(self) -> dict[str, Any]:
        st: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if self.device.type == "cuda":
            st["torch_cuda"] = torch.cuda.get_rng_state_all()
        if self.device.type == "mps":
            st["torch_mps"] = torch.mps.get_rng_state()
        return st

    def _set_rng_state(self, st: dict[str, Any]) -> None:
        random.setstate(st["python"])
        np.random.set_state(st["numpy"])
        torch.set_rng_state(st["torch_cpu"])
        if "torch_cuda" in st and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(st["torch_cuda"])
        if "torch_mps" in st and self.device.type == "mps":
            torch.mps.set_rng_state(st["torch_mps"])

    def snapshot(self, device: torch.device | str = "cpu") -> TrainState:
        return TrainState(
            step=self.step,
            model=_clone_tree(self.model.state_dict(), device),
            optim=_clone_tree(self.optimizer.state_dict(), device),
            rng=_clone_tree(self._rng_state(), "cpu"),
            diag={
                "train_log": copy.deepcopy(self.train_log),
                "window": list(self._window),
                "w_at_log": _clone_tree(self._w_at_log, "cpu"),
                **({} if self._gtrack is None else {"grad_track": {
                    "positions": self._gtrack["positions"], "window": self._gtrack["blocks"].maxlen,
                    "blocks": _clone_tree(list(self._gtrack["blocks"]), "cpu"),
                    "sum": _clone_tree(self._gtrack["sum"], "cpu"), "count": self._gtrack["count"],
                    "pos_norms": list(self._gtrack["pos_norms"])}}),
                **({} if self.scaler is None else {"amp": {"scaler": copy.deepcopy(self.scaler.state_dict()),
                                                           "skipped": self.amp_skipped}}),
            },
            meta={"seed": self.seed},
        )

    def restore(self, st: TrainState) -> None:
        self.model.load_state_dict(st.model)  # copies into existing Parameters
        # Clone first: load_state_dict may alias same-device tensors, and AdamW updates
        # its moments in place, which would silently corrupt the stored snapshot.
        self.optimizer.load_state_dict(_clone_tree(st.optim, None))
        self._set_rng_state(st.rng)
        self.step = int(st.step)
        self.train_log = copy.deepcopy(st.diag.get("train_log", []))
        self._window = deque(st.diag.get("window", []), maxlen=self._window.maxlen)
        self._w_at_log = _clone_tree(st.diag.get("w_at_log", self._editable_copy()), "cpu")
        amp = st.diag.get("amp")
        if amp is not None and self.scaler is not None:
            self.scaler.load_state_dict(copy.deepcopy(amp["scaler"]))
            self.amp_skipped = int(amp.get("skipped", 0))
        gt = st.diag.get("grad_track")
        if gt is not None and self._gtrack is not None:
            self._gtrack["blocks"] = deque(_clone_tree(gt["blocks"], "cpu"), maxlen=gt["window"])
            self._gtrack["sum"] = _clone_tree(gt["sum"], self.device) if gt["sum"] is not None else None
            self._gtrack["count"] = int(gt["count"])
            self._gtrack["pos_norms"] = deque(gt["pos_norms"], maxlen=50)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        st = self.snapshot("cpu")
        atomic_torch_save({"state": st.__dict__, "extra": extra or {}}, path)

    def load(self, path: str | Path) -> dict[str, Any]:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.restore(TrainState(**blob["state"]))
        return blob.get("extra", {})


def load_state_file(path: str | Path) -> TrainState:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return TrainState(**blob["state"])
