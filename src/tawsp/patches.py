"""Low-rank weight patches, the admissibility constraints (Eq. 1), and tensor-difference audits.

A patch edits at most ``max_matrices`` editable matrices. For each selected matrix W
it supplies factors with ``dW = B @ A``, ``rank(dW) <= 2`` and
``||dW||_F <= rho * ||W||_F``, where W is the matrix at the time of the round.
Two independent layers enforce this:

1. :func:`check_patch` validates names, shapes, rank, finiteness and the norm cap
   in float64 before anything is applied.
2. :func:`verify_applied_difference` compares the *full* parameter state before
   and after application. Only the declared matrices may change, each change must
   have numerical rank <= max_rank, and each must respect the cap. A bug in any
   proposer or in application code cannot slip an inadmissible edit through.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import EditConfig
from .model import GPT, POSITION_MATRIX, editable_matrices, editable_param_names


@dataclass
class MatrixEdit:
    matrix: str
    B: np.ndarray  # (out, r)
    A: np.ndarray  # (r, in)

    def delta(self) -> np.ndarray:
        return np.asarray(self.B, dtype=np.float64) @ np.asarray(self.A, dtype=np.float64)

    @property
    def rank_bound(self) -> int:
        return int(self.B.shape[1]) if self.B.ndim == 2 else 1


@dataclass
class Patch:
    edits: list[MatrixEdit]
    source: str = "unknown"
    patch_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def noop() -> "Patch":
        return Patch([], source="noop", patch_id="noop")

    @property
    def is_noop(self) -> bool:
        return len(self.edits) == 0

    @property
    def matrices(self) -> list[str]:
        return [e.matrix for e in self.edits]

    def summary(self, weights: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"patch_id": self.patch_id, "source": self.source, "matrices": self.matrices}
        if weights is not None and self.edits:
            out["relative_norms"] = {
                e.matrix: float(np.linalg.norm(e.delta()) / max(np.linalg.norm(weights[e.matrix]), 1e-30))
                for e in self.edits
            }
        for k in ("rationale", "fraction", "kind", "parent"):
            if k in self.meta:
                out[k] = self.meta[k]
        return out

    # ------------------------------------------------------------------ persistence
    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        arrs = {}
        for i, e in enumerate(self.edits):
            arrs[f"{prefix}__{i}__B"] = np.asarray(e.B, dtype=np.float64)
            arrs[f"{prefix}__{i}__A"] = np.asarray(e.A, dtype=np.float64)
        return arrs

    def header(self) -> dict[str, Any]:
        return {"patch_id": self.patch_id, "source": self.source, "matrices": self.matrices, "meta": self.meta}


def save_patches(path: str | Path, patches: list[Patch]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    headers = []
    for k, p in enumerate(patches):
        arrays.update(p.to_arrays(f"p{k}"))
        headers.append(p.header())
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(headers, indent=2, default=str))


def load_patches(path: str | Path) -> list[Patch]:
    path = Path(path)
    headers = json.loads(path.with_suffix(".json").read_text())
    arrs = np.load(path.with_suffix(".npz"))
    out = []
    for k, h in enumerate(headers):
        edits = [
            MatrixEdit(m, arrs[f"p{k}__{i}__B"], arrs[f"p{k}__{i}__A"]) for i, m in enumerate(h["matrices"])
        ]
        out.append(Patch(edits, source=h["source"], patch_id=h["patch_id"], meta=h.get("meta", {})))
    return out


# ---------------------------------------------------------------------- checks


@dataclass
class PatchCheck:
    ok: bool
    errors: list[str]
    norms: dict[str, dict[str, float]]

    def message(self) -> str:
        return "; ".join(self.errors) if self.errors else "ok"


def current_weights(model: GPT, positions: int | None = None) -> dict[str, np.ndarray]:
    """The editable matrices; with ``positions``, also the position-embedding rows the student uses (Part 3)."""
    out = {n: p.detach().cpu().double().numpy() for n, p in editable_matrices(model).items()}
    if positions:
        out[POSITION_MATRIX] = model.wpe.weight[: int(positions)].detach().cpu().double().numpy()
    return out


def check_patch(patch: Patch, weights: dict[str, np.ndarray], cfg: EditConfig, capped: bool = True) -> PatchCheck:
    errors: list[str] = []
    norms: dict[str, dict[str, float]] = {}
    if patch.is_noop:
        return PatchCheck(True, [], {})
    if len(patch.edits) > cfg.max_matrices:
        errors.append(f"patch edits {len(patch.edits)} matrices; at most {cfg.max_matrices} allowed")
    names = patch.matrices
    if len(set(names)) != len(names):
        errors.append("the same matrix appears twice; combine its factors into one edit")
    for e in patch.edits:
        if e.matrix not in weights:
            errors.append(f"'{e.matrix}' is not an editable matrix (embeddings, output head, biases and LayerNorm are frozen)")
            continue
        W = weights[e.matrix]
        out_dim, in_dim = W.shape
        B = np.asarray(e.B, dtype=np.float64)
        A = np.asarray(e.A, dtype=np.float64)
        if B.ndim != 2 or A.ndim != 2:
            errors.append(f"{e.matrix}: B and A must be 2-D (got {B.shape}, {A.shape})")
            continue
        r = B.shape[1]
        if B.shape[0] != out_dim or A.shape[1] != in_dim or A.shape[0] != r:
            errors.append(
                f"{e.matrix}: need B ({out_dim} x r) and A (r x {in_dim}); got B {B.shape}, A {A.shape}"
            )
            continue
        if not 1 <= r <= cfg.max_rank:
            errors.append(f"{e.matrix}: inner dimension r={r}; must be between 1 and {cfg.max_rank}")
            continue
        if not (np.all(np.isfinite(B)) and np.all(np.isfinite(A))):
            errors.append(f"{e.matrix}: non-finite factor values")
            continue
        D = B @ A
        fro = float(np.linalg.norm(D))
        w_fro = float(np.linalg.norm(W))
        cap = cfg.rho * w_fro
        s = np.linalg.svd(D, compute_uv=False)
        num_rank = int(np.sum(s > max(s[0], 1e-300) * 1e-10)) if fro > 0 else 0
        norms[e.matrix] = {
            "frobenius": fro,
            "cap": cap,
            "fraction_of_cap": fro / cap if cap > 0 else float("inf"),
            "relative_to_W": fro / w_fro if w_fro > 0 else float("inf"),
            "numerical_rank": num_rank,
        }
        if fro == 0.0:
            errors.append(f"{e.matrix}: the edit is exactly zero")
        if capped and fro > cap * (1 + 1e-9) + 1e-15:
            errors.append(
                f"{e.matrix}: ||dW||_F = {fro:.6g} exceeds the cap rho*||W||_F = {cap:.6g} "
                f"({fro / cap:.3f}x); scale it down or use scale_to_cap"
            )
        if num_rank > cfg.max_rank:
            errors.append(f"{e.matrix}: numerical rank {num_rank} > {cfg.max_rank}")
        if not np.all(np.isfinite(W + D)):
            errors.append(f"{e.matrix}: the new weights would not be finite")
    return PatchCheck(not errors, errors, norms)


def rescale_edit(edit: MatrixEdit, W: np.ndarray, rho: float, fraction: float) -> MatrixEdit:
    """Scale dW so that ||dW||_F = fraction * rho * ||W||_F exactly (0 < fraction <= 1)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("scale_to_cap must be in (0, 1]")
    fro = float(np.linalg.norm(edit.delta()))
    if fro == 0.0:
        raise ValueError(f"{edit.matrix}: cannot rescale a zero edit")
    target = fraction * rho * float(np.linalg.norm(W))
    # keep the result strictly inside the cap despite float rounding
    factor = target / fro * (1 - 1e-12)
    return MatrixEdit(edit.matrix, np.asarray(edit.B, dtype=np.float64) * factor, np.asarray(edit.A, dtype=np.float64))


@torch.no_grad()
def apply_patch(model: GPT, patch: Patch) -> None:
    mats = editable_matrices(model)
    for e in patch.edits:
        d = e.delta()
        p = model.wpe.weight[: d.shape[0]] if e.matrix == POSITION_MATRIX else mats[e.matrix]
        p.add_(torch.from_numpy(d).to(device=p.device, dtype=p.dtype))


def verify_applied_difference(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    patch: Patch,
    model: GPT,
    cfg: EditConfig,
    weights_before: dict[str, np.ndarray],
    capped: bool = True,
) -> list[str]:
    """Tensor-difference audit of an applied patch against the full state dict."""
    problems: list[str] = []
    key_of = editable_param_names(model)
    key_of[POSITION_MATRIX] = next(k for k, v in model.state_dict(keep_vars=True).items() if v is model.wpe.weight)
    targets = {key_of[m]: m for m in patch.matrices}
    if set(before) != set(after):
        problems.append("state-dict keys changed")
    for key, b in before.items():
        a = after[key]
        if key not in targets:
            if not torch.equal(a.cpu(), b.cpu()):
                problems.append(f"non-target tensor '{key}' changed")
            continue
        name = targets[key]
        D = (a.cpu().double() - b.cpu().double()).numpy()
        if name == POSITION_MATRIX:  # only the rows the student uses may change
            n = weights_before[name].shape[0]
            if np.any(D[n:] != 0):
                problems.append(f"{name}: rows beyond the first {n} changed")
            D = D[:n]
        w_fro = float(np.linalg.norm(weights_before[name]))
        cap = cfg.rho * w_fro
        fro = float(np.linalg.norm(D))
        # float32 storage adds an O(1e-7 * |W|) rounding floor to every entry
        if capped and fro > cap * (1 + 1e-4) + 1e-6 * w_fro:
            problems.append(f"{name}: applied ||dW||_F={fro:.6g} exceeds cap {cap:.6g}")
        s = np.linalg.svd(D, compute_uv=False)
        if len(s) > cfg.max_rank and s[cfg.max_rank] > 1e-5 * max(w_fro, 1e-12):
            problems.append(f"{name}: applied change has rank > {cfg.max_rank} (sigma_{cfg.max_rank + 1}={s[cfg.max_rank]:.3g})")
    return problems
