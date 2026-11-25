"""Candidate generators: LLM editor, random control, gradient control, jump baseline, replay.

Every proposer returns at most ``edit.max_candidates`` admissible patches for the
current student state. Proposers read the student but never modify the trainer.
:func:`tawsp.selection.run_round` verifies that with a full-state fingerprint
before and after proposal.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config
from .data import probe_indices
from .model import editable_matrices
from .patches import MatrixEdit, Patch, check_patch, current_weights, load_patches
from .trainer import Trainer
from .utils import DeviceTimer, eval_mode, np_rng


@dataclass
class RoundContext:
    trainer: Trainer
    cfg: Config
    step: int
    round_index: int  # 0-based
    rounds_total: int
    horizon: int
    history: list[dict[str, Any]] = field(default_factory=list)
    archive_dir: Path | None = None
    tag: str = ""
    # The run's editable weights at the previous round, as kept (after that round's winning edit), or at
    # initialization before the first round. The jump baseline and the editor's movement tool use
    # W_now - anchor_weights, "how each matrix moved since the last round". None: not available.
    anchor_step: int | None = None
    anchor_weights: dict[str, np.ndarray] | None = None
    # Part 3 (steering, no judge): one push or a pass, always kept. ``path`` maps earlier steps (multiples of
    # train.log_every) to the run's editable weights there, taken after any push at that step; ``alarm`` is set when the
    # watcher called this round; ``watcher`` says whether the watcher is on in this run.
    steer: bool = False
    path: dict[int, dict[str, np.ndarray]] | None = None
    alarm: dict[str, Any] | None = None
    watcher: bool = False


@dataclass
class ProposalResult:
    patches: list[Patch]
    attempts: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class Proposer:
    name = "base"
    is_llm = False

    def propose(self, ctx: RoundContext) -> ProposalResult:  # pragma: no cover - interface
        raise NotImplementedError


# --------------------------------------------------------------------------- random


class RandomProposer(Proposer):
    """Random rank-<=2 patches in the same admissible space as the editor's.

    Candidate k edits 1-2 uniformly chosen matrices with Gaussian factors, rescaled
    to ``magnitudes[k]`` of each matrix's cap (the same presets as the gradient
    control, so the two controls differ only in direction and location).
    """

    name = "random"

    def propose(self, ctx: RoundContext) -> ProposalResult:
        cfg = ctx.cfg.edit
        W = current_weights(ctx.trainer.model)
        names = list(W)
        patches = []
        for k in range(cfg.max_candidates):
            # keyed by (seed, step, k) only: conditions/experiments at the same step share draws
            rng = np_rng(ctx.trainer.seed, "random-proposer", ctx.step, k)
            n_mat = int(rng.integers(1, cfg.max_matrices + 1))
            chosen = sorted(rng.choice(len(names), size=n_mat, replace=False).tolist())
            frac = float(cfg.magnitudes[k % len(cfg.magnitudes)])
            edits = []
            for j in chosen:
                name = names[j]
                out_dim, in_dim = W[name].shape
                B = rng.standard_normal((out_dim, cfg.max_rank))
                A = rng.standard_normal((cfg.max_rank, in_dim))
                scale = frac * cfg.rho * np.linalg.norm(W[name]) / np.linalg.norm(B @ A) * (1 - 1e-12)
                edits.append(MatrixEdit(name, B * scale, A))
            patches.append(
                Patch(edits, source="random", patch_id=f"random-s{ctx.step}-{k}", meta={"fraction": frac, "kind": "random"})
            )
        return ProposalResult(patches, info={"proposer": self.name})


# --------------------------------------------------------------------------- gradient


def _rank_r_direction(G: np.ndarray, r: int) -> np.ndarray:
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vt[:r]


class GradientProposer(Proposer):
    """Numerical control: training-gradient patches projected to the allowed space.

    One extra forward/backward pass on fresh training blocks (counted as
    ``proposal_backward``) gives G = dL/dW for every editable matrix. The two
    matrices with the largest ||G||_F / ||W||_F are edited along the best rank-2
    approximation of -G (or of the Adam-preconditioned step), at the three preset
    fractions of the cap.
    """

    name = "gradient"

    def propose(self, ctx: RoundContext) -> ProposalResult:
        cfg = ctx.cfg.edit
        tr = ctx.trainer
        model = copy.deepcopy(tr.model)
        n_blocks = tr.corpus.train_blocks.shape[0]
        idx = np.concatenate(
            [
                probe_indices(n_blocks, cfg.probe_batch_size, tr.seed, "gradient-control", ctx.step, j)
                for j in range(cfg.gradient_batches)
            ]
        )
        batch = tr.corpus.train_batch(idx, tr.device)
        with DeviceTimer(tr.device) as timer, eval_mode(model), torch.enable_grad():
            model.zero_grad(set_to_none=True)
            n_pred = batch.shape[0] * (batch.shape[1] - 1)
            for mb in batch.split(ctx.cfg.train.micro_batch_size):
                s, _ = model.loss_sum(mb)
                (s / n_pred).backward()
        tokens = int(batch.numel())
        tr.ledger.add("proposal_backward", count=1, tokens=tokens, passes=3 * tokens, seconds=timer.seconds)

        W = current_weights(tr.model)
        grads = {n: p.grad.detach().cpu().double().numpy() for n, p in editable_matrices(model).items()}
        if cfg.gradient_direction == "adam":
            directions = self._adam_directions(tr, grads)
        else:
            directions = {n: -g for n, g in grads.items()}
        rel = {n: float(np.linalg.norm(grads[n]) / max(np.linalg.norm(W[n]), 1e-30)) for n in W}
        top = sorted(rel, key=lambda n: -rel[n])[: cfg.max_matrices]
        unit = {}
        for n in top:
            D = _rank_r_direction(directions[n], cfg.max_rank)
            unit[n] = D / max(np.linalg.norm(D), 1e-30)
        patches = []
        for k, frac in enumerate(cfg.magnitudes[: cfg.max_candidates]):
            edits = []
            for n in top:
                D = unit[n] * (frac * cfg.rho * np.linalg.norm(W[n]) * (1 - 1e-12))
                U, S, Vt = np.linalg.svd(D, full_matrices=False)
                r = cfg.max_rank
                edits.append(MatrixEdit(n, U[:, :r] * S[:r], Vt[:r]))
            patches.append(
                Patch(
                    edits,
                    source="gradient",
                    patch_id=f"gradient-s{ctx.step}-{k}",
                    meta={"fraction": float(frac), "kind": cfg.gradient_direction, "rel_grad_norm": {n: rel[n] for n in top}},
                )
            )
        return ProposalResult(patches, info={"proposer": self.name, "selected_matrices": top, "rel_grad_norm": rel})

    @staticmethod
    def _adam_directions(tr: Trainer, grads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        opt = tr.optimizer
        group = opt.param_groups[0]
        b1, b2 = group["betas"]
        eps = group["eps"]
        for n, p in tr.editable.items():
            st = opt.state.get(p, {})
            if not st:
                out[n] = -grads[n]
                continue
            t = float(st["step"])
            m = st["exp_avg"].cpu().double().numpy() / (1 - b1**t)
            v = st["exp_avg_sq"].cpu().double().numpy() / (1 - b2**t)
            out[n] = -m / (np.sqrt(v) + eps)
        return out


# --------------------------------------------------------------------------- jump baseline


def trajectory_patches(
    cfg: Config,
    W_now: dict[str, np.ndarray],
    W_prev: dict[str, np.ndarray],
    step: int,
    source: str = "trajectory",
    magnitudes: list[float] | None = None,
) -> list[Patch]:
    """'Jump along the path': extrapolate the recent training trajectory W_now - W_prev.

    Same constraints and presets as the gradient control: the ``max_matrices`` matrices
    that moved most (relative to their norm), the rank-``max_rank`` truncation of each
    matrix's movement, scaled to ``magnitudes`` x the cap. The jump continues in the
    direction training was already going, i.e. along its slow, consistent directions.
    With the main config (max_rank 64, max_matrices 18) this is the full movement of
    every editable matrix.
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
    for k, frac in enumerate(e.magnitudes[: e.max_candidates] if magnitudes is None else magnitudes):
        edits = []
        for n in top:
            D = unit[n] * (frac * e.rho * np.linalg.norm(W_now[n]) * (1 - 1e-12))
            U, S, Vt = np.linalg.svd(D, full_matrices=False)
            r = e.max_rank
            edits.append(MatrixEdit(n, U[:, :r] * S[:r], Vt[:r]))
        patches.append(Patch(edits, source=source, patch_id=f"{source}-s{step}-{k}",
                             meta={"fraction": float(frac), "rel_move": {n: rel[n] for n in top}, "rank_energy_captured": captured}))
    return patches


class JumpProposer(Proposer):
    """Jump baseline: continue the run's own movement since the previous round.

    dW is proportional to W_t - W_prev, where W_prev is the run's weights as kept at
    the previous round (after its winning edit), or at initialization for the first
    round (``RoundContext.anchor_weights``). Candidates use the magnitude presets, like
    the random and gradient controls. No extra student compute. In a steering round
    (Part 3, no judge) it makes one push, at the full cap.
    """

    name = "jump"

    def propose(self, ctx: RoundContext) -> ProposalResult:
        if ctx.anchor_weights is None:
            raise RuntimeError("the jump baseline needs the previous round's weights (RoundContext.anchor_weights)")
        W = current_weights(ctx.trainer.model)
        patches = trajectory_patches(ctx.cfg, W, ctx.anchor_weights, ctx.step, source="jump",
                                     magnitudes=[1.0] if ctx.steer else None)
        lag = None if ctx.anchor_step is None else ctx.step - ctx.anchor_step
        for p in patches:
            p.meta["anchor_step"] = ctx.anchor_step
        return ProposalResult(patches, info={"proposer": self.name, "anchor_step": ctx.anchor_step, "lag": lag,
                                             "rel_move": patches[0].meta["rel_move"] if patches else {}})


# --------------------------------------------------------------------------- randomizations


def _haar_orthonormal(rng: np.random.Generator, n: int, r: int) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((n, r)))
    return Q * np.sign(np.diag(R))[None, :]


def svd_randomize(patch: Patch, rng: np.random.Generator, tag: str = "") -> Patch:
    """Location- and singular-value-preserving randomization.

    Keeps which matrices are edited and the singular values of each dW (hence its
    norm and rank), but replaces the singular vectors with Haar-random orthonormal
    ones. Comparing a patch with its twins asks whether its *directions* matter.
    """
    edits = []
    for e in patch.edits:
        D = e.delta()
        U, S, Vt = np.linalg.svd(D, full_matrices=False)
        r = max(1, int(np.sum(S > S[0] * 1e-10))) if S[0] > 0 else 1
        Uq = _haar_orthonormal(rng, D.shape[0], r)
        Vq = _haar_orthonormal(rng, D.shape[1], r)
        edits.append(MatrixEdit(e.matrix, Uq * S[:r], Vq.T))
    return Patch(
        edits,
        source="svd_random",
        patch_id=f"{patch.patch_id}~svdrand{tag}",
        meta={"parent": patch.patch_id, "kind": "svd_random"},
    )


def sign_flip(patch: Patch) -> Patch:
    return Patch(
        [MatrixEdit(e.matrix, -np.asarray(e.B), np.asarray(e.A)) for e in patch.edits],
        source="sign_flip",
        patch_id=f"{patch.patch_id}~neg",
        meta={"parent": patch.patch_id, "kind": "sign_flip"},
    )


# --------------------------------------------------------------------------- replay


class ReplayProposer(Proposer):
    """Re-uses archived candidate pools (exact reproduction without API calls).

    Looks for ``<replay_dir>/rounds/step_<t>/proposals.(npz|json)`` written by a
    previous run, and re-checks admissibility against the *current* weights.
    """

    name = "replay"
    is_llm = True

    def __init__(self, replay_dir: str | Path):
        self.root = Path(replay_dir)

    def propose(self, ctx: RoundContext) -> ProposalResult:
        path = self.root / "rounds" / f"step_{ctx.step}" / "proposals"
        if not path.with_suffix(".json").exists():
            raise FileNotFoundError(f"no archived proposals at {path}.json")
        patches = load_patches(path)
        W = current_weights(ctx.trainer.model)
        ok = []
        for p in patches:
            chk = check_patch(p, W, ctx.cfg.edit)
            if chk.ok:
                ok.append(p)
        return ProposalResult(ok, info={"proposer": "replay", "source": str(path), "replayed": len(patches)})


# --------------------------------------------------------------------------- editor (LLM / scripted)


LLM_BACKENDS = ("claude", "claude_code", "codex")


class EditorProposer(Proposer):
    """Runs an editor (Claude, GPT through Codex, or the scripted stand-in) through the restricted workspace."""

    def __init__(self, backend: str, cfg: Config, notebook: str = ""):
        from .editor import make_editor

        self.backend = backend
        self.notebook = notebook  # Part 3: the editor's track record, added to its instructions (empty: none)
        self.editor = make_editor(backend, cfg)
        self.is_llm = backend in LLM_BACKENDS
        self.name = "llm" if self.is_llm else backend
        if self.is_llm:
            self.editor.preflight()  # fail before training, not at the first round

    def propose(self, ctx: RoundContext) -> ProposalResult:
        from .editor.workspace import EditorWorkspace

        from .editor.live import FILENAME, LiveLog

        ws = EditorWorkspace(ctx, source="llm" if self.is_llm else self.backend)
        ws.notebook = self.notebook
        ecfg = ctx.cfg.editor
        live = LiveLog(ctx.archive_dir / FILENAME if ctx.archive_dir is not None else None)
        ws.live = live
        live.emit("round_start", backend=self.backend, model=ecfg.model if self.is_llm else None,
                  effort=ecfg.effort if self.is_llm else None, step=ctx.step, round_index=ctx.round_index,
                  rounds_total=ctx.rounds_total, horizon=ctx.horizon, seed=ctx.trainer.seed, tag=ctx.tag,
                  total_steps=ctx.cfg.train.total_steps, rho=ctx.cfg.edit.rho, budgets=ws.budget_status(),
                  **({"steer": True, "alarm": ctx.alarm, "every": ctx.cfg.steer.every} if ctx.steer else {}))
        t0 = time.perf_counter()
        try:
            out = self.editor.run_round(ws, ctx.archive_dir)
        except Exception as e:
            live.emit("round_end", stop="error", error=f"{type(e).__name__}: {e}"[:2000],
                      wall_seconds=round(time.perf_counter() - t0, 2))
            raise
        wall = time.perf_counter() - t0
        live.emit("round_end", stop=out.get("stop"), wall_seconds=round(wall, 2), cost=out.get("cost", {}),
                  candidates=len(ws.candidates), **({"steer": True} if ctx.steer else {}))
        cost = {
            "editor_wall_seconds": wall,
            "inspection_calls_used": ctx.cfg.edit.inspection_budget - ws.inspection_left,
            "probe_batches_used": ctx.cfg.edit.probe_budget - ws.probe_left,
            "attempts_used": (ctx.cfg.steer.attempts if ctx.steer else ctx.cfg.edit.max_candidates) - ws.attempts_left,
            **out.get("cost", {}),
        }
        ctx.trainer.ledger.add_editor(
            wall_seconds=wall,
            api_latency_seconds=cost.get("api_latency_seconds", 0.0),
            input_tokens=cost.get("input_tokens", 0),
            output_tokens=cost.get("output_tokens", 0),
            cache_read_tokens=cost.get("cache_read_tokens", 0),
            cache_write_tokens=cost.get("cache_write_tokens", 0),
            usd=cost.get("usd", 0.0),
            rounds=1,
        )
        info = {"proposer": self.name, "stop": out.get("stop"), "workspace_calls": ws.calls_summary()}
        if ctx.archive_dir is not None:
            ws.write_log(ctx.archive_dir / "workspace_log.json", extra={"editor": out.get("meta", {})})
        return ProposalResult(list(ws.candidates), attempts=ws.attempts, cost=cost, info=info)


def make_proposer(kind: str | None, cfg: Config, seed: int | None = None, condition: str | None = None) -> Proposer | None:
    if kind is None:
        return None
    if kind == "random":
        return RandomProposer()
    if kind == "gradient":
        return GradientProposer()
    if kind == "jump":
        return JumpProposer()
    if kind == "llm":
        if cfg.editor.backend == "replay":
            if not cfg.editor.replay_dir:
                raise ValueError("editor.backend=replay needs editor.replay_dir (may use {seed} / {condition})")
            return ReplayProposer(cfg.editor.replay_dir.format(seed=seed, condition=condition))
        return EditorProposer(cfg.editor.backend, cfg)
    if kind == "llm_steer":  # Part 3 (steering): the same editor; the round context switches it to one push or a pass
        if cfg.editor.backend == "replay":
            raise ValueError("steering rounds cannot be replayed from an archive")
        return EditorProposer(cfg.editor.backend, cfg)
    if kind == "llm_fb":  # the parked notebook variant: the same editor, plus its track record (editor.notebook)
        if not cfg.editor.notebook or not Path(cfg.editor.notebook).exists():
            raise ValueError(f"the llm_fb editor needs editor.notebook, a text file (got {cfg.editor.notebook!r})")
        return EditorProposer(cfg.editor.backend, cfg, notebook=Path(cfg.editor.notebook).read_text())
    if kind == "scripted":
        return EditorProposer("scripted", cfg)
    raise ValueError(f"unknown proposer '{kind}'")
