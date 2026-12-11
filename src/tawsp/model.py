"""GPT-2-style causal Transformer student (adapted from NiNo's Wiki/3-64 model).

NiNo instantiates HF ``GPT2LMHeadModel`` from ``GPT2Config`` with n_embd=64,
n_layer=3, n_head=4 (n_positions=1024, dropout 0.1, gelu_new, pre-LN, tied
embeddings). This module is a dependency-free re-implementation that is
numerically identical (see ``tests/test_model.py::test_matches_hf_gpt2``) with one
interface difference that matters for editing: the fused ``c_attn`` projection is
exposed as separate Q/K/V matrices, so every editable matrix has a single role.

Editable matrices (proposal Sec. 4): the internal attention/MLP weight matrices
``L{i}.attn.{q,k,v,o}`` and ``L{i}.mlp.{fc,proj}``. Embeddings, the (tied) output
head, biases and LayerNorm parameters are never editable.
"""

from __future__ import annotations

import contextlib
import math
from collections import OrderedDict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class _DeterministicEmbedding(torch.autograd.Function):
    """Token-embedding lookup whose backward is deterministic on Apple MPS.

    ``embedding_dense_backward_mps`` scatters with atomics, so two identical
    branches drift apart at the 1e-8 level. Here the sparse gradient is accumulated
    with CPU ``index_add_``, which is deterministic and sums in index order, and
    then moved back. The result is mathematically identical to ``F.embedding``.
    CPU and CUDA keep the native kernel, which is deterministic there (CUDA under
    ``use_deterministic_algorithms``).
    """

    @staticmethod
    def forward(ctx: Any, idx: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.n_rows = weight.shape[0]
        return F.embedding(idx, weight)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[None, torch.Tensor]:
        (idx,) = ctx.saved_tensors
        g = grad_out.reshape(-1, grad_out.shape[-1]).cpu()
        gw = torch.zeros(ctx.n_rows, g.shape[1], dtype=g.dtype)
        gw.index_add_(0, idx.reshape(-1).cpu(), g)
        return None, gw.to(grad_out.device)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_head:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.q = nn.Linear(cfg.d_model, cfg.d_model)
        self.k = nn.Linear(cfg.d_model, cfg.d_model)
        self.v = nn.Linear(cfg.d_model, cfg.d_model)
        self.o = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.n_positions, cfg.n_positions, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        self.sdpa = getattr(cfg, "attention", "manual") == "sdpa"

    def forward(self, x: torch.Tensor, cache: dict[str, Any] | None = None, prefix: str = "") -> torch.Tensor:
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.sdpa and cache is None:  # Part 4: the fused kernel (the written-out path below stays for the probes)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.attn_drop.p if self.training else 0.0)
            return self.resid_drop(self.o(y.transpose(1, 2).contiguous().view(B, T, C)))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        att = torch.softmax(att, dim=-1)
        if cache is not None:
            cache[f"{prefix}attn_probs"] = att.detach()
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.o(y))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.proj = nn.Linear(cfg.d_mlp, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cache: dict[str, Any] | None = None, prefix: str = "") -> torch.Tensor:
        pre = self.fc(x)
        if cache is not None:
            cache[f"{prefix}mlp_pre"] = pre.detach()
        h = F.gelu(pre, approximate="tanh")  # HF "gelu_new"
        return self.drop(self.proj(h))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache: dict[str, Any] | None = None, prefix: str = "") -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache, prefix)
        x = x + self.mlp(self.ln_2(x), cache, prefix)
        if cache is not None:
            cache[f"{prefix}resid_out"] = x.detach()
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        # Part 4: bfloat16 autocast on CUDA (set by the trainer from train.precision); None = plain float32
        self.amp_dtype: torch.dtype | None = None
        self.reset_parameters()

    def _amp(self, idx: torch.Tensor) -> Any:
        if self.amp_dtype is None or idx.device.type != "cuda":
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def reset_parameters(self) -> None:
        """HF GPT2PreTrainedModel._init_weights, including the scaled c_proj init."""
        std = self.cfg.init_std
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.normal_(0.0, std)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(0.0, std)
            elif isinstance(module, nn.LayerNorm):
                module.weight.fill_(1.0)
                module.bias.zero_()
        proj_std = std / math.sqrt(2 * self.cfg.n_layer)
        for block in self.blocks:
            block.attn.o.weight.normal_(0.0, proj_std)  # HF attn.c_proj
            block.mlp.proj.weight.normal_(0.0, proj_std)  # HF mlp.c_proj

    # ------------------------------------------------------------------ forward
    def hidden(self, idx: torch.Tensor, cache: dict[str, Any] | None = None) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.n_positions:
            raise ValueError(f"sequence length {T} > n_positions {self.cfg.n_positions}")
        if idx.device.type == "mps":
            tok = _DeterministicEmbedding.apply(idx, self.wte.weight)
        else:
            tok = self.wte(idx)
        # positions 0..T-1 in order: a slice (its backward is a deterministic batch reduction)
        x = self.drop(tok + self.wpe.weight[:T][None])
        for i, block in enumerate(self.blocks):
            x = block(x, cache, prefix=f"L{i}.")
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Logits for every position (B, T, V); output head tied to ``wte``."""
        with self._amp(idx):
            return self.hidden(idx) @ self.wte.weight.t()

    def loss_sum(self, idx: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Summed next-token NLL over a block batch, HF convention.

        As in HF ``GPT2LMHeadModel`` with ``labels = input_ids``, position j predicts
        token j+1, so a block of length L contributes L-1 predictions.
        """
        with self._amp(idx):
            h = self.hidden(idx)[:, :-1]
            logits = h @ self.wte.weight.t()
            targets = idx[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), reduction="sum")
        return loss, targets.numel()

    def loss_per_sequence(self, idx: torch.Tensor) -> torch.Tensor:
        """Summed next-token NLL of each sequence, shape (B,)."""
        with self._amp(idx):
            h = self.hidden(idx)[:, :-1]
            logits = h @ self.wte.weight.t()
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), idx[:, 1:].reshape(-1), reduction="none")
        return nll.view(idx.shape[0], -1).sum(1)

    @torch.no_grad()
    def forward_with_cache(self, idx: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        cache: dict[str, Any] = {}
        with self._amp(idx):
            h = self.hidden(idx, cache)[:, :-1]
            logits = h @ self.wte.weight.t()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), idx[:, 1:].reshape(-1))
        return loss, cache


# ---------------------------------------------------------------------- registry

_ROLES = {
    "attn.q": "attention query projection W_q (out=d_model rows grouped by head, in=d_model)",
    "attn.k": "attention key projection W_k (out=d_model rows grouped by head, in=d_model)",
    "attn.v": "attention value projection W_v (out=d_model rows grouped by head, in=d_model)",
    "attn.o": "attention output projection W_o (out=d_model, in=d_model columns grouped by head)",
    "mlp.fc": "MLP up-projection W_fc (out=d_mlp neurons, in=d_model); GELU follows",
    "mlp.proj": "MLP down-projection W_proj (out=d_model, in=d_mlp neurons)",
}


def editable_names(cfg: ModelConfig) -> list[str]:
    names = []
    for i in range(cfg.n_layer):
        names += [f"L{i}.{suffix}" for suffix in _ROLES]
    return names


def editable_matrices(model: GPT) -> "OrderedDict[str, nn.Parameter]":
    """Friendly-name -> weight Parameter for every editable matrix, in canonical order."""
    out: "OrderedDict[str, nn.Parameter]" = OrderedDict()
    for i, block in enumerate(model.blocks):
        out[f"L{i}.attn.q"] = block.attn.q.weight
        out[f"L{i}.attn.k"] = block.attn.k.weight
        out[f"L{i}.attn.v"] = block.attn.v.weight
        out[f"L{i}.attn.o"] = block.attn.o.weight
        out[f"L{i}.mlp.fc"] = block.mlp.fc.weight
        out[f"L{i}.mlp.proj"] = block.mlp.proj.weight
    return out


# Part 3 (Claude steering, steer.positions): the learned position embeddings the student uses (rows 0..context-1)
POSITION_MATRIX = "pos_emb"


def matrix_role(name: str) -> str:
    if name == POSITION_MATRIX:
        return "learned position embeddings (row p is added to the token embedding at position p)"
    layer, rest = name.split(".", 1)
    return f"layer {layer[1:]} {_ROLES[rest]}"


def param_name_of(model: GPT) -> dict[int, str]:
    return {id(p): n for n, p in model.named_parameters()}


def editable_param_names(model: GPT) -> dict[str, str]:
    """Friendly editable name -> state_dict key."""
    lookup = param_name_of(model)
    return {name: lookup[id(p)] for name, p in editable_matrices(model).items()}


def count_parameters(model: nn.Module) -> int:
    seen: dict[int, int] = {}
    for p in model.parameters():
        seen[p.data_ptr()] = p.numel()
    return sum(seen.values())


def build_model(cfg: ModelConfig, seed: int) -> GPT:
    """Deterministic init: identical weights for a given seed on every device."""
    from .utils import derive_seed

    devices_state = torch.random.get_rng_state()
    torch.manual_seed(derive_seed(seed, "init"))
    try:
        model = GPT(cfg)
    finally:
        torch.random.set_rng_state(devices_state)
    return model
