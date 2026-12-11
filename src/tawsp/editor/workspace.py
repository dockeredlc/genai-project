"""The editor's restricted, budgeted view of the student (proposal Sec. 4).

The editor sees only (i) training examples, (ii) training diagnostics, (iii)
budgeted reads of the *editable* matrices and (iv) how each editable matrix moved
since the previous round (``get_movement``; the run's kept weights then, or the
initialization before the first round). It acts by submitting patches within the
rank, matrix-count and norm limits of ``edit``.
Budgets are enforced here, so they hold for any editor backend:

* ``inspection_budget`` (20) - every tool call except ``submit_candidate`` /
  ``finish_round`` costs one;
* ``probe_budget`` (8) - training-probe forward batches (``activation_stats``
  uses 1, ``probe_patch`` uses ``num_batches``);
* ``max_candidates`` (3) - submissions; an invalid submission still consumes one.

The workspace keeps only what its tools need: a private eval-mode copy of the
student, the training blocks, a decode function, training-side diagnostics and
the budgets. It holds no reference to the round context, the trainer, the
optimizer, the corpus object or any held-out set. Isolation therefore holds by
construction: no selection/audit/test information can reach the editor, and
nothing it does can touch the trainer.
"""

from __future__ import annotations

import json

import copy
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..data import load_tokenizer, probe_indices
from ..expr import LANGUAGE_REFERENCE, MAX_ELEMS, MAX_EXPR_CHARS, ExprError, evaluate_array
from ..model import POSITION_MATRIX, editable_matrices, matrix_role
from ..patches import MatrixEdit, Patch, PatchCheck, check_patch, rescale_edit
from ..utils import DeviceTimer, write_json

if TYPE_CHECKING:
    from ..proposers import RoundContext


class ToolError(Exception):
    pass


def _sig(x: float, digits: int = 4) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return float(f"{float(x):.{digits}g}")


def _sig_list(a: Any, digits: int = 4) -> Any:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 0:
        return _sig(float(arr), digits)
    return [_sig_list(x, digits) for x in arr]


# ----------------------------------------------------------------------------- schemas

PATCH_EDITS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "description": (
        "One entry per edited matrix (at most {max_matrices}, distinct). Each entry gives factor expressions "
        "B (out x r) and A (r x in), r <= {max_rank}, so that dW = B @ A."
    ),
    "items": {
        "type": "object",
        "properties": {
            "matrix": {"type": "string", "description": "Editable matrix name, e.g. 'L1.mlp.fc'."},
            "B": {"type": "string", "description": "Factor expression for B (out x r). A 1-D result is used as a column."},
            "A": {"type": "string", "description": "Factor expression for A (r x in). A 1-D result is used as a row."},
            "scale_to_cap": {
                "type": "number",
                "description": "Optional, in (0, 1]: rescale so that ||B@A||_F = scale_to_cap * rho * ||W||_F.",
            },
        },
        "required": ["matrix", "B", "A"],
        "additionalProperties": False,
    },
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_matrices",
        "description": (
            "List every editable matrix with its role, shape, Frobenius norm, per-round edit cap "
            "(rho*||W||_F), leading singular values, stable rank, recent gradient norm and recent "
            "training-update norm, plus a summary of frozen parameters. Call this early to orient yourself."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_training_diagnostics",
        "description": (
            "Training-side diagnostics: step and schedule, the training-loss curve so far, per-matrix "
            "gradient norms and update norms over recent windows, and what happened in previous rounds. "
            "Contains no held-out information."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "matrix_stats",
        "description": (
            "Detailed statistics of one editable matrix: the full singular-value spectrum, row and column "
            "norm summaries (with the most extreme indices), entry quantiles, and per-head (attention) or "
            "per-neuron (MLP) norms. Use before designing an edit to a specific matrix."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"matrix": {"type": "string"}},
            "required": ["matrix"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_matrix",
        "description": (
            "Read raw values of a rectangular block W[row_start:row_end, col_start:col_end] of an editable "
            "matrix (end-exclusive, at most {max_el} values per call, 4 significant digits)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "matrix": {"type": "string"},
                "row_start": {"type": "integer", "minimum": 0},
                "row_end": {"type": "integer", "minimum": 1},
                "col_start": {"type": "integer", "minimum": 0},
                "col_end": {"type": "integer", "minimum": 1},
            },
            "required": ["matrix", "row_start", "row_end", "col_start", "col_end"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_singular_vectors",
        "description": (
            "Return singular values and the corresponding left (output-space) and/or right (input-space) "
            "singular vectors of an editable matrix for up to 4 indices (0 = largest)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "matrix": {"type": "string"},
                "indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "maxItems": 4},
                "side": {"type": "string", "enum": ["left", "right", "both"]},
            },
            "required": ["matrix", "indices"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_movement",
        "description": (
            "How the editable matrices moved since the previous round (since initialization before the first "
            "round): M = W_now - W_prev, where W_prev is the run's weights as kept at that round. Without "
            "'matrix': one row per matrix with ||M||_F, ||M||_F / ||W||_F, the cosine between M and W, the "
            "stable rank of M, its top singular values and the energy share of its top 1/4/16 directions. With "
            "'matrix': the full singular-value spectrum of M and how its top directions align with W's. The "
            "same M and its thin SVD (MU, MS, MVt) are available as variables in factor expressions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"matrix": {"type": "string"}},
            "additionalProperties": False,
        },
    },
    {
        "name": "read_training_examples",
        "description": "Decode a few training sequences from the probe batches (text only, truncated).",
        "input_schema": {
            "type": "object",
            "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 3}},
            "additionalProperties": False,
        },
    },
    {
        "name": "activation_stats",
        "description": (
            "Run the student on one training-probe batch (consumes 1 probe batch) and report its loss, "
            "per-head attention statistics (entropy, attention to the first token / previous token / self), "
            "per-layer MLP neuron activity (dead or rarely active GELU neurons, most active neurons) and "
            "residual-stream norms."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"batch_index": {"type": "integer", "minimum": 0}},
            "additionalProperties": False,
        },
    },
    {
        "name": "probe_patch",
        "description": (
            "Measure a hypothetical patch on the first num_batches training-probe batches: returns the "
            "unpatched and patched training loss per batch (forward only, dropout off) and the patch norms. "
            "Consumes num_batches probe batches. The same batches are reused across probes, so differences "
            "between probes are paired. This is a noisy, immediate, training-data signal only."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "edits": PATCH_EDITS_SCHEMA,
                "num_batches": {"type": "integer", "minimum": 1},
            },
            "required": ["edits", "num_batches"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_candidate",
        "description": (
            "Submit one candidate patch for selection. Consumes one of your submissions even if the patch "
            "is invalid. Include a short rationale (the hypothesis behind the edit)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "edits": PATCH_EDITS_SCHEMA,
                "rationale": {"type": "string"},
            },
            "required": ["edits", "rationale"],
            "additionalProperties": False,
        },
    },
    {
        "name": "finish_round",
        "description": "End this round. Call it when you have submitted all candidates you believe in (zero is fine).",
        "input_schema": {
            "type": "object",
            "properties": {"note": {"type": "string"}},
            "additionalProperties": False,
        },
    },
]

# Part 3 (steering) only. Kept out of TOOL_SPECS, whose fingerprint part 1's lock holds; Part 3's lock fingerprints it.
STEER_PATH_SPEC: dict[str, Any] = {
    "name": "get_path",
    "description": (
        "The weight path in finer steps: for each editable matrix, how far it moved in each recent stretch of "
        "steer.path_every updates (||dW||_F / ||W||_F), whether consecutive stretches keep the same direction "
        "(cosine: 1 same, 0 unrelated, -1 reversing), and how the latest stretch compares with the earlier ones. "
        "Stretches that contain one of your pushes are marked, since a push moves the weights too. With 'matrix': "
        "that matrix's stretches in detail, each with its cosine with M (the movement since the previous round). The "
        "latest stretch's movement R and its thin SVD (RU, RS, RVt) are available as variables in factor expressions."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"matrix": {"type": "string"}},
        "additionalProperties": False,
    },
}
STEER_SUBMIT_NOTE = (
    "Your push for this round. The first valid submission is applied to the run when the round ends and kept: it is "
    "not compared with anything and cannot be undone. An invalid submission uses an attempt and changes nothing. "
    "Include a short rationale saying what you expect the push to do, so later rounds can check it on the loss curve."
)
STEER_FINISH_NOTE = "End this round without a push (a pass). Training continues unchanged until the next round."
# Part 3: tools the editor does not get in steering rounds. The quick test (probe_patch) measures a push right after it
# is applied, when the model is briefly knocked off balance, so it makes every push look harmful.
STEER_OFF_TOOLS = ("probe_patch",)
# Part 3: extra formula functions and a longer formula limit (hand-built circuits, e.g. sinusoidal position codes,
# need sin/cos; without them the editor spelled out Taylor series and ran past Part 1's 4,000 characters). pi() exists.
STEER_FUNCS = ("sin", "cos")
# Part 3: the parameters the editor cannot edit are NOT frozen: ordinary training updates them every step. (Part 1's tool
# text says "frozen"; its lock holds that text, so only Part 3 gets the correct wording.)
STEER_UNEDITABLE_DESC = "plus a summary of the parameters you cannot edit (ordinary training still updates them every step)"
STEER_UNEDITABLE_NOTE = ("You cannot edit these parameters, but they are not frozen: ordinary training keeps updating them "
                         "every step, like all the others.")
STEER_MAX_EXPR_CHARS = 16000
# Part 4 (GPT-3 Small): above this many entries a matrix's singular values for the overview are computed without its
# singular vectors (much faster for 768 x 3072); below it (every matrix of the small model) nothing changes.
SV_ONLY_ABOVE = 1 << 18
# activation_stats keeps every layer's attention probabilities for a sub-batch; at 2,048 tokens that is 200 MB per
# sequence for GPT-3 Small, so the sub-batch shrinks to stay under this (the small model keeps eval_batch_size).
ACT_CACHE_BYTES = 4 * 2**30


class _LazyEnv(dict):
    """Expression variables computed on first use (SVDs of large matrices are not free). Every name is listed from
    the start, so the language's messages (available names) are the same as with all values computed."""

    def __init__(self, eager: dict[str, Any], lazy: dict[str, Callable[[], Any]]):
        super().__init__({**eager, **{k: None for k in lazy}})
        self._lazy = dict(lazy)

    def __getitem__(self, k: str) -> Any:
        if k in self._lazy:
            super().__setitem__(k, self._lazy.pop(k)())
        return super().__getitem__(k)

INSPECTION_TOOLS = {
    "get_path",
    "list_matrices",
    "get_training_diagnostics",
    "matrix_stats",
    "read_matrix",
    "get_singular_vectors",
    "get_movement",
    "read_training_examples",
    "activation_stats",
    "probe_patch",
}


def tool_specs(max_read: int, max_matrices: int = 2, max_rank: int = 2) -> list[dict[str, Any]]:
    """The tool specs with this config's limits filled in (``TOOL_SPECS`` holds the templates)."""
    subs = {"{max_el}": str(max_read), "{max_matrices}": str(max_matrices), "{max_rank}": str(max_rank)}

    def fill(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: fill(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [fill(v) for v in obj]
        if isinstance(obj, str):
            for k, v in subs.items():
                obj = obj.replace(k, v)
        return obj

    return fill(copy.deepcopy(TOOL_SPECS))


# ------------------------------------------------------------------- arg validation


def validate_args(schema: dict[str, Any], value: Any, path: str = "input") -> Any:
    """Validate against the JSON-schema subset used by the tool specs; return a normalized copy.

    Integral floats (``2.0``) are converted to ``int`` *before* the minimum/maximum
    checks, so they cannot bypass them.
    """
    t = schema.get("type")
    if t == "object":
        if not isinstance(value, dict):
            raise ToolError(f"{path} must be an object")
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                raise ToolError(f"{path}.{req} is required")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(props)
            if extra:
                raise ToolError(f"{path}: unexpected field(s) {sorted(extra)}")
        return {k: (validate_args(props[k], v, f"{path}.{k}") if k in props else v) for k, v in value.items()}
    if t == "array":
        if not isinstance(value, list):
            raise ToolError(f"{path} must be an array")
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ToolError(f"{path} needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ToolError(f"{path} allows at most {schema['maxItems']} item(s)")
        return [validate_args(schema.get("items", {}), v, f"{path}[{i}]") for i, v in enumerate(value)]
    if t == "string":
        if not isinstance(value, str):
            raise ToolError(f"{path} must be a string")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolError(f"{path} must be one of {schema['enum']}")
        return value
    if t == "integer":
        if isinstance(value, bool):
            raise ToolError(f"{path} must be an integer")
        if isinstance(value, float):
            if not (math.isfinite(value) and value.is_integer()):
                raise ToolError(f"{path} must be an integer")
            value = int(value)
        if not isinstance(value, int):
            raise ToolError(f"{path} must be an integer")
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolError(f"{path} must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolError(f"{path} must be <= {schema['maximum']}")
        return value
    if t == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ToolError(f"{path} must be a finite number")
        return float(value)
    return value


@dataclass
class RoundInfo:
    """The only facts about the round the workspace keeps (no trainer, no data handles)."""

    step: int
    round_index: int
    rounds_total: int
    seed: int
    history: list[dict[str, Any]] = field(default_factory=list)


# ----------------------------------------------------------------------------- workspace


def _tool_line(name: str, args: Any, result: dict[str, Any], is_error: bool, steer: bool = False) -> str:
    """A plain-language console line for one workspace tool call."""
    from .live import _budget_text, _short, plural

    a = args if isinstance(args, dict) else {}
    budget = _budget_text(result.get("budget"), steer)
    if is_error:
        return f"{name} → error: {_short(result.get('error'), 300)} · {budget}"
    if name == "probe_patch":
        mats = [str(e.get("matrix")) for e in a.get("edits") or [] if isinstance(e, dict)]
        shown = ", ".join(mats[:4]) + (f" +{len(mats) - 4} more" if len(mats) > 4 else "")
        d = result.get("mean_delta")
        verdict = "" if not isinstance(d, (int, float)) else (
            " (about the same)" if abs(d) < 5e-5 else " (better)" if d < 0 else " (worse)")
        head = f"tests a change to {plural(len(mats), 'matrix', 'matrices')} [{shown}]"
        return (f"{head} on {plural(a.get('num_batches', 1), 'training batch', 'training batches')} → "
                f"training loss {d:+.4f}{verdict} · {budget}" if isinstance(d, (int, float)) else f"{head} · {budget}")
    if name == "submit_candidate" and steer:
        n = len(a.get("edits") or [])
        return f"PUSH ({plural(n, 'matrix', 'matrices')}), applied and kept: {_short(a.get('rationale'), 400)} · {budget}"
    if name == "finish_round" and steer:
        return f"passes this round: {_short(a.get('note'), 400) or '(no note)'}"
    if name == "submit_candidate":
        k = result.get("accepted_as_candidate")
        n = len(a.get("edits") or [])
        return f"SUGGESTION #{(k or 0) + 1} submitted ({plural(n, 'matrix', 'matrices')}): {_short(a.get('rationale'), 400)} · {budget}"
    if name == "finish_round":
        return f"finishes the round: {_short(a.get('note'), 400) or '(no note)'}"
    target = a.get("matrix") or a.get("name")
    what = {
        "get_training_diagnostics": "looks at the training curve and optimizer settings",
        "list_matrices": "lists the editable matrices",
        "get_movement": f"looks at how {target or 'every matrix'} moved since the last round",
        "get_path": f"looks at the weight path of {target or 'every matrix'}, stretch by stretch",
        "matrix_stats": f"looks at statistics of {target or 'a matrix'}",
        "read_matrix": f"reads the weights of {target or 'a matrix'}",
        "get_singular_vectors": f"looks at the main directions of {target or 'a matrix'}",
        "activation_stats": f"looks at activations on training batch {a.get('batch_index', 0)}",
        "read_training_examples": "reads some training text",
    }.get(name, f"{name}({_short(json.dumps(a, default=str), 120)})")
    return f"{what} · {budget}"


class EditorWorkspace:
    live: Any = None  # optional LiveLog (editor UI side channel); set by the proposer
    notebook: str = ""  # Part 3: the editor's track record (llm_fb only); set by the proposer

    def __init__(self, ctx: "RoundContext", source: str = "llm"):
        tr = ctx.trainer
        self.cfg = ctx.cfg
        self.ecfg = ctx.cfg.edit
        self.source = source
        self.device = tr.device
        self.ledger = tr.ledger  # compute accounting only
        self.step = ctx.step
        self.round = RoundInfo(ctx.step, ctx.round_index, ctx.rounds_total, tr.seed, copy.deepcopy(list(ctx.history)))
        # training data only: the block tensor and a decode function (no corpus object, no eval sets)
        self.train_blocks = tr.corpus.train_blocks
        self.context_len = tr.corpus.context
        self.sequences_per_update = int(tr.sampler.b)  # with train_blocks: when a new pass over the text begins
        tok_path = tr.corpus.tokenizer_path
        self._decode: Callable[[list[int]], str] | None = (
            (lambda ids, _p=tok_path: load_tokenizer(_p).decode([int(i) for i in ids])) if tok_path else None
        )
        # Part 4 (float16 on a T4): the trainer's gradient scale, so the probe gradient survives float16 as well
        sc = getattr(tr, "scaler", None)
        self._amp_scale = float(sc.get_scale()) if sc is not None else 1.0
        if tr.device.type == "cuda":
            torch.cuda.empty_cache()  # training's cached blocks, before the round's own copies are made
        # private copy of the student: probes can never touch the trainer
        self.model = copy.deepcopy(tr.model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Part 3 switches (Claude steering only): edit the position embeddings; see gradients and AdamW's state
        steering, sc = bool(getattr(ctx, "steer", False)), getattr(self.cfg, "steer", None)
        self.positions = steering and bool(getattr(sc, "positions", False))
        self.gradients = steering and bool(getattr(sc, "gradients", False))
        self._mats = editable_matrices(self.model)
        if self.positions:  # the position-embedding rows the student uses, as one more editable matrix
            self._mats[POSITION_MATRIX] = self.model.wpe.weight[: self.context_len]
        self._base = {n: p.detach().clone() for n, p in self._mats.items()}
        self.weights = {n: p.detach().cpu().double().numpy() for n, p in self._mats.items()}
        self.caps = {n: self.ecfg.rho * float(np.linalg.norm(W)) for n, W in self.weights.items()}
        self._svd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sv: dict[str, np.ndarray] = {}
        # expressions may build arrays up to 4 times the largest editable matrix (never less than the language's limit)
        self.max_elems = max(MAX_ELEMS, 4 * max(W.size for W in self.weights.values()))
        n_blocks = self.train_blocks.shape[0]
        self.probe_idx = [
            probe_indices(n_blocks, self.ecfg.probe_batch_size, tr.seed, "editor-probe", ctx.step, j)
            for j in range(self.ecfg.probe_budget)
        ]
        self._baseline: dict[int, float] = {}
        self.inspection_left = int(self.ecfg.inspection_budget)
        self.probe_left = int(self.ecfg.probe_budget)
        self.attempts_left = int(self.ecfg.max_candidates)
        self.candidates: list[Patch] = []
        self.attempts: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.finished = False
        self.finish_note: str | None = None
        self.diag = self._collect_diagnostics(tr)
        # movement since the previous round: plain arrays only (no handle on the run)
        self.anchor_step = ctx.anchor_step
        self.movement: dict[str, np.ndarray] | None = None
        if ctx.anchor_weights is not None:
            self.movement = {n: W - np.asarray(ctx.anchor_weights[n], dtype=np.float64) for n, W in self.weights.items()}
        self._msvd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Part 3 (steering, no judge): one push or a pass; the first valid submission is the push and ends the round.
        # ``path`` maps earlier steps to the run's editable weights there, taken after any push at that step.
        self.steer = bool(getattr(ctx, "steer", False))
        self.max_accept: int | None = None
        self.path: dict[int, dict[str, np.ndarray]] = dict(getattr(ctx, "path", None) or {})
        self.alarm: dict[str, Any] | None = getattr(ctx, "alarm", None)
        self.watcher = bool(getattr(ctx, "watcher", False))
        self.push_steps: list[int] = [int(h["step"]) for h in (ctx.history or []) if h.get("pushed")]
        self.recent: dict[str, np.ndarray] | None = None
        self._rsvd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if self.steer:
            self.attempts_left = int(self.cfg.steer.attempts)
            self.max_accept = 1
            prev = self.path.get(self.step - int(self.cfg.steer.path_every))
            if prev is not None:
                self.recent = {n: W - np.asarray(prev[n], dtype=np.float64) for n, W in self.weights.items()}
        if self.positions:  # the trainer's per-window norms cover the 18 matrices; the position rows' come from here
            last = self.path.get(self.step - int(self.cfg.train.log_every))
            if last is not None and POSITION_MATRIX in last:
                move = float(np.linalg.norm(self.weights[POSITION_MATRIX] - np.asarray(last[POSITION_MATRIX], dtype=np.float64)))
                self.diag["last_update_norm"] = {**self.diag["last_update_norm"], POSITION_MATRIX: move}
            g = tr.recent_position_grad_norm() if hasattr(tr, "recent_position_grad_norm") else None
            if g is not None:
                self.diag["recent_grad_norm"] = {**self.diag["recent_grad_norm"], POSITION_MATRIX: g}
        # Part 3 (steer.gradients): plain arrays only, no handle on the run. G = gradient of the mean training loss at
        # the current weights over the training-probe batches; Gavg = the trainer's mean training gradient over the
        # last steer.path_every updates; m, v = AdamW's stored moments; P = the update they give (see _adam_moments).
        self.grads: dict[str, np.ndarray] | None = None
        self.gavg: dict[str, np.ndarray] | None = None
        self.gavg_updates = 0
        self.adam: dict[str, dict[str, np.ndarray]] | None = None
        self._gsvd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if self.gradients:
            self.grads = self._probe_gradient()
            ga = tr.grad_average() if hasattr(tr, "grad_average") else None
            if ga is not None:
                self.gavg, self.gavg_updates = ga
            self.adam = self._adam_moments(tr)
        self.specs = tool_specs(self.ecfg.read_max_elements, self.ecfg.max_matrices, self.ecfg.max_rank)
        self.require_all = getattr(self.cfg.editor, "submissions", "optional") == "all"
        if self.require_all:
            for sp in self.specs:
                if sp["name"] == "finish_round":
                    sp["description"] = ("End this round. Refused while submissions are left: the round ends by itself "
                                         "with your last submission.")
        self.uncapped = self.steer and bool(getattr(self.cfg.steer, "uncapped", False))
        if self.steer:
            self.require_all = False
            self.specs = [sp for sp in self.specs if sp["name"] not in STEER_OFF_TOOLS]
            if self.uncapped:  # no cap: no scale_to_cap, and no cap in the tool descriptions
                for sp in self.specs:
                    if sp["name"] == "submit_candidate":
                        sp["input_schema"]["properties"]["edits"]["items"]["properties"].pop("scale_to_cap", None)
                    elif sp["name"] == "list_matrices":
                        sp["description"] = sp["description"].replace("per-round edit cap (rho*||W||_F), ", "")
            for sp in self.specs:
                if sp["name"] == "list_matrices":
                    sp["description"] = sp["description"].replace("plus a summary of frozen parameters", STEER_UNEDITABLE_DESC)
            at = next(i for i, sp in enumerate(self.specs) if sp["name"] == "get_movement")
            path_spec = copy.deepcopy(STEER_PATH_SPEC)
            path_spec["description"] = path_spec["description"].replace("steer.path_every updates", f"{self.cfg.steer.path_every} updates")
            self.specs.insert(at + 1, path_spec)
            for sp in self.specs:
                if sp["name"] == "submit_candidate":
                    sp["description"] = STEER_SUBMIT_NOTE
                elif sp["name"] == "finish_round":
                    sp["description"] = STEER_FINISH_NOTE
        self._spec_by_name = {s["name"]: s for s in self.specs}
        self._impl: dict[str, Callable[..., dict[str, Any]]] = {
            "list_matrices": self.list_matrices,
            "get_training_diagnostics": self.get_training_diagnostics,
            "matrix_stats": self.matrix_stats,
            "read_matrix": self.read_matrix,
            "get_singular_vectors": self.get_singular_vectors,
            "get_movement": self.get_movement,
            "get_path": self.get_path,
            "read_training_examples": self.read_training_examples,
            "activation_stats": self.activation_stats,
            "probe_patch": self.probe_patch,
            "submit_candidate": self.submit_candidate,
            "finish_round": self.finish_round,
        }

    # ------------------------------------------------------------------ dispatch
    @property
    def done(self) -> bool:
        return (self.finished or self.attempts_left <= 0
                or (self.max_accept is not None and len(self.candidates) >= self.max_accept))

    def budget_status(self) -> dict[str, int]:
        return {
            "inspection_calls_left": self.inspection_left,
            "probe_batches_left": self.probe_left,
            "submissions_left": self.attempts_left,
            "candidates_accepted": len(self.candidates),
        }

    def call(self, name: str, args: Any) -> tuple[dict[str, Any], bool]:
        t0 = time.perf_counter()
        charged = False
        try:
            if self.done:
                raise ToolError("the round is over; no further tool calls are processed")
            spec = self._spec_by_name.get(name)
            if spec is None:
                raise ToolError(f"unknown tool '{name}'")
            args = validate_args(spec["input_schema"], args if args is not None else {})
            if name in INSPECTION_TOOLS:
                if self.inspection_left <= 0:
                    raise ToolError("inspection budget exhausted: submit candidates or call finish_round")
                self.inspection_left -= 1
                charged = True
            result = self._impl[name](**(args or {}))
            is_error = False
        except ToolError as e:
            result, is_error = {"error": str(e)}, True
        except (ExprError, ValueError) as e:
            result, is_error = {"error": f"{type(e).__name__}: {e}"}, True
        except Exception as e:  # noqa: BLE001 - a bad tool call must never abort the study
            result, is_error = {"error": f"{type(e).__name__}: {e}"}, True
        result["budget"] = self.budget_status()
        self.calls.append(
            {
                "tool": name,
                "args": _truncate(args),
                "is_error": is_error,
                "charged_inspection": charged,
                "result_preview": _truncate(result, 600),
                "seconds": round(time.perf_counter() - t0, 4),
                "budget_after": self.budget_status(),
            }
        )
        if self.live is not None:
            self.live.emit("tool", **self.calls[-1], line=_tool_line(name, args, result, is_error, self.steer))
        return result, is_error

    def calls_summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.calls:
            out[c["tool"]] = out.get(c["tool"], 0) + 1
        return out

    def write_log(self, path: Any, extra: dict[str, Any] | None = None) -> None:
        write_json(
            path,
            {
                "step": self.step,
                "budgets": {
                    "inspection_budget": self.ecfg.inspection_budget,
                    "probe_budget": self.ecfg.probe_budget,
                    "max_candidates": self.ecfg.max_candidates,
                },
                "final_budget": self.budget_status(),
                "calls": self.calls,
                "attempts": self.attempts,
                "candidates": [c.summary(self.weights) for c in self.candidates],
                "finish_note": self.finish_note,
                **(extra or {}),
            },
        )

    # ------------------------------------------------------------------ helpers
    def _check_matrix(self, name: str) -> np.ndarray:
        if name not in self.weights:
            raise ToolError(f"unknown or non-editable matrix '{name}'. Editable: {list(self.weights)}")
        return self.weights[name]

    def svd(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if name not in self._svd:
            self._svd[name] = np.linalg.svd(self.weights[name], full_matrices=False)
        return self._svd[name]

    def singular_values(self, name: str) -> np.ndarray:
        """W's singular values (the overview and list_matrices need no singular vectors)."""
        if name in self._svd:
            return self._svd[name][1]
        if name not in self._sv:
            W = self.weights[name]
            self._sv[name] = np.linalg.svd(W, compute_uv=False) if W.size > SV_ONLY_ABOVE else self.svd(name)[1]
        return self._sv[name]

    def recent_svd(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.recent is not None
        if name not in self._rsvd:
            self._rsvd[name] = np.linalg.svd(self.recent[name], full_matrices=False)
        return self._rsvd[name]

    def grad_svd(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.grads is not None
        if name not in self._gsvd:
            self._gsvd[name] = np.linalg.svd(self.grads[name], full_matrices=False)
        return self._gsvd[name]

    def _probe_gradient(self) -> dict[str, np.ndarray]:
        """G for every editable matrix: the gradient of the mean training loss over all training-probe batches, at the
        current weights, on the private copy (eval mode, so no dropout). Charged like the gradient control's pass."""
        mats = editable_matrices(self.model)
        wpe = self.model.wpe.weight
        leaves = [*mats.values(), wpe]
        batches = [self._probe_batch(j) for j in range(len(self.probe_idx))]
        n_pred = sum(int(b.shape[0]) * (int(b.shape[1]) - 1) for b in batches)
        for p in leaves:
            p.grad = None
            p.requires_grad_(True)
        try:
            # k: with float16 the loss is scaled up before the backward pass and the gradient scaled back after it
            # (a power of two, so nothing else changes); if a gradient still overflows, a smaller k is tried
            k = self._amp_scale
            for _ in range(4):
                for p in leaves:
                    p.grad = None
                with torch.enable_grad(), DeviceTimer(self.device) as t:
                    for b in batches:
                        for mb in b.split(self.cfg.train.eval_batch_size):
                            s, _ = self.model.loss_sum(mb)
                            (s / n_pred if k == 1.0 else s / n_pred * k).backward()
                if k == 1.0 or all(bool(torch.isfinite(p.grad).all()) for p in leaves if p.grad is not None):
                    break
                k = max(1.0, k / 16.0)
            out = {n: (p.grad.detach().cpu().double() / k).numpy() for n, p in mats.items()}
            if self.positions:
                out[POSITION_MATRIX] = (wpe.grad[: self.context_len].detach().cpu().double() / k).numpy()
        finally:
            for p in leaves:
                p.grad = None
                p.requires_grad_(False)
        tokens = sum(int(b.numel()) for b in batches)
        self.ledger.add("proposal_backward", count=len(batches), tokens=tokens, passes=3 * tokens, seconds=t.seconds)
        return out

    def _adam_moments(self, tr: Any) -> dict[str, dict[str, np.ndarray]]:
        """AdamW's stored moments per editable matrix (copies: m = exp_avg, v = exp_avg_sq) and the update they give,
        bias-corrected and without weight decay: P = -lr * m_hat / (sqrt(v_hat) + eps), the step AdamW last applied."""
        o = self.cfg.optim
        params: dict[str, Any] = dict(editable_matrices(tr.model))
        if self.positions:
            params[POSITION_MATRIX] = tr.model.wpe.weight
        lr = float(self.diag["lr"])
        out: dict[str, dict[str, np.ndarray]] = {"m": {}, "v": {}, "P": {}}
        for n, p in params.items():
            st = tr.optimizer.state.get(p) or {}
            if "exp_avg" not in st:
                continue
            rows = slice(0, self.context_len) if n == POSITION_MATRIX else slice(None)
            m = st["exp_avg"][rows].detach().cpu().double().numpy()
            v = st["exp_avg_sq"][rows].detach().cpu().double().numpy()
            t = float(st["step"])
            bc1, bc2 = 1.0 - o.beta1**t, 1.0 - o.beta2**t
            out["m"][n], out["v"][n] = m, v
            out["P"][n] = -lr / bc1 * m / (np.sqrt(v) / math.sqrt(bc2) + o.eps)
        return out

    def movement_svd(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.movement is not None
        if name not in self._msvd:
            self._msvd[name] = np.linalg.svd(self.movement[name], full_matrices=False)
        return self._msvd[name]

    def _collect_diagnostics(self, tr: Any) -> dict[str, Any]:
        log = tr.train_log
        return {
            "train_log": copy.deepcopy(log),
            "recent_grad_norm": tr.recent_grad_norms(50),
            "recent_loss": float(np.mean(tr.recent_losses(50))) if tr.recent_losses(50) else None,
            "last_update_norm": (log[-1]["update_norm"] if log else {}),
            "lr": tr.lr_at(tr.step),
        }

    def _probe_batch(self, j: int) -> torch.Tensor:
        idx = torch.from_numpy(np.asarray(self.probe_idx[j], dtype=np.int64))
        return self.train_blocks.index_select(0, idx).to(device=self.device, dtype=torch.long)

    @torch.no_grad()
    def _batch_loss(self, j: int, category: str = "probe_forward") -> float:
        batch = self._probe_batch(j)
        with DeviceTimer(self.device) as t:
            total = 0.0
            n = 0
            for mb in batch.split(self.cfg.train.eval_batch_size):
                s, k = self.model.loss_sum(mb)
                total += float(s.item())
                n += k
        tokens = int(batch.numel())
        self.ledger.add(category, count=1, tokens=tokens, passes=tokens, seconds=t.seconds)
        return total / max(n, 1)

    def baseline_loss(self, j: int) -> float:
        if j not in self._baseline:
            self._baseline[j] = self._batch_loss(j)
        return self._baseline[j]

    @torch.no_grad()
    def _apply_to_probe_model(self, patch: Patch) -> None:
        for e in patch.edits:
            p = self._mats[e.matrix]
            p.add_(torch.from_numpy(e.delta()).to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def _reset_probe_model(self) -> None:
        for n, p in self._mats.items():
            p.copy_(self._base[n])

    def build_patch(self, edits: list[dict[str, Any]]) -> tuple[Patch, PatchCheck]:
        """Evaluate factor expressions into a Patch and check admissibility."""
        cfgm = self.cfg.model
        built = []
        for i, item in enumerate(edits):
            name = item["matrix"]
            W = self._check_matrix(name)
            eager: dict[str, Any] = {
                "W": W,
                "d_model": cfgm.d_model,
                "d_mlp": cfgm.d_mlp,
                "n_head": cfgm.n_head,
                "head_dim": cfgm.d_model // cfgm.n_head,
            }
            lazy: dict[str, Callable[[], Any]] = {}

            def parts(fn: Callable[[str], tuple[np.ndarray, ...]], keys: tuple[str, str, str], n: str = name) -> None:
                for i, k in enumerate(keys):
                    lazy[k] = (lambda f=fn, j=i, m=n: f(m)[j])

            parts(self.svd, ("U", "S", "Vt"))
            if self.movement is not None:
                eager["M"] = self.movement[name]
                parts(self.movement_svd, ("MU", "MS", "MVt"))
            if self.recent is not None:
                eager["R"] = self.recent[name]
                parts(self.recent_svd, ("RU", "RS", "RVt"))
            if self.grads is not None and name in self.grads:
                eager["G"] = self.grads[name]
                parts(self.grad_svd, ("GU", "GS", "GVt"))
            if self.gavg is not None and name in self.gavg:
                eager["Gavg"] = self.gavg[name]
            if self.adam is not None and name in self.adam["m"]:
                eager.update({k: self.adam[k][name] for k in ("m", "v", "P")})
            env = _LazyEnv(eager, lazy)
            funcs = {"mat": lambda other: self._check_matrix(str(other)).copy()}
            limit = MAX_EXPR_CHARS
            if self.steer:
                funcs.update({"sin": lambda x: np.sin(np.asarray(x, dtype=np.float64)),
                              "cos": lambda x: np.cos(np.asarray(x, dtype=np.float64))})
                limit = STEER_MAX_EXPR_CHARS
            try:
                B = evaluate_array(item["B"], env, funcs, limit, self.max_elems)
                A = evaluate_array(item["A"], env, funcs, limit, self.max_elems)
            except ExprError as e:
                raise ToolError(f"edits[{i}] ({name}): {e}") from e
            if B.ndim == 1:
                B = B.reshape(-1, 1)
            if A.ndim == 1:
                A = A.reshape(1, -1)
            edit = MatrixEdit(name, B, A)
            if "scale_to_cap" in item and self.uncapped:
                raise ToolError(f"edits[{i}]: there is no cap, so scale_to_cap does not exist; give the size in B or A")
            if "scale_to_cap" in item:
                f = float(item["scale_to_cap"])
                if not 0.0 < f <= 1.0:
                    raise ToolError(f"edits[{i}].scale_to_cap must be in (0, 1], got {f}")
                if B.ndim == 2 and A.ndim == 2 and B.shape[1] == A.shape[0] and B.shape[0] == W.shape[0] and A.shape[1] == W.shape[1]:
                    try:
                        edit = rescale_edit(edit, W, self.ecfg.rho, f)
                    except ValueError as e:
                        raise ToolError(f"edits[{i}]: {e}") from e
            built.append(edit)
        patch = Patch(built, source=self.source)
        return patch, check_patch(patch, self.weights, self.ecfg, capped=not self.uncapped)

    # ------------------------------------------------------------------ tools
    def list_matrices(self) -> dict[str, Any]:
        rows = []
        for n, W in self.weights.items():
            S = self.singular_values(n)
            rows.append(
                {
                    "name": n,
                    "role": matrix_role(n),
                    "shape": list(W.shape),
                    "frobenius": _sig(np.linalg.norm(W)),
                    **({} if self.uncapped else {"cap": _sig(self.caps[n])}),
                    "top_singular_values": _sig_list(S[:4]),
                    "stable_rank": _sig(float((S**2).sum() / max(S[0] ** 2, 1e-30))),
                    "mean_abs_entry": _sig(float(np.abs(W).mean())),
                    "recent_grad_norm": _sig(self.diag["recent_grad_norm"].get(n, float("nan"))),
                    "last_window_update_norm": _sig(self.diag["last_update_norm"].get(n, float("nan"))),
                }
            )
        frozen = {}
        for i, blk in enumerate(self.model.blocks):
            frozen[f"L{i}.ln_1.gain_mean"] = _sig(float(blk.ln_1.weight.mean()))
            frozen[f"L{i}.ln_2.gain_mean"] = _sig(float(blk.ln_2.weight.mean()))
        frozen["ln_f.gain_mean"] = _sig(float(self.model.ln_f.weight.mean()))
        frozen["token_embedding_row_norm_mean"] = _sig(float(self.model.wte.weight.norm(dim=1).mean()))
        if not self.positions:  # with steer.positions they are an editable matrix (pos_emb), listed above
            frozen["position_embedding_row_norm_mean"] = _sig(float(self.model.wpe.weight[: self.context_len].norm(dim=1).mean()))
        return {
            **({"size_limit": "none"} if self.uncapped else {"rho": self.ecfg.rho}),
            "max_rank": self.ecfg.max_rank,
            "max_matrices_per_patch": self.ecfg.max_matrices,
            "matrices": rows,
            **({"uneditable_parameter_summary": frozen, "uneditable_note": STEER_UNEDITABLE_NOTE} if self.steer
               else {"frozen_parameter_summary": frozen}),
        }

    def get_training_diagnostics(self) -> dict[str, Any]:
        log = self.diag["train_log"]
        stride = max(1, len(log) // 40)
        curve = [[e["step"], _sig(e["loss"])] for e in log[::stride]]
        if log and (not curve or curve[-1][0] != log[-1]["step"]):
            curve.append([log[-1]["step"], _sig(log[-1]["loss"])])
        o = self.cfg.optim
        T = self.cfg.train.total_steps
        # Part 3 (steering): the editor is not told how long the run lasts or how many rounds it gets
        span = {} if self.steer else {"total_steps_T": T, "updates_remaining_after_this_round": T - self.step}
        # Part 4: with a decaying schedule the current learning rate would give the run's length away, so it is hidden
        hide_lr = self.steer and o.schedule != "constant"
        return {
            "step": self.step,
            **span,
            "round": self.round.round_index + 1,
            **({} if self.steer else {"rounds_total": self.round.rounds_total}),
            "optimizer": {
                "type": "AdamW",
                **({"peak_lr": o.lr, "schedule": schedule_text(self.cfg)} if hide_lr else
                   {"lr_now": self.diag["lr"], "schedule": o.schedule}),
                "betas": [o.beta1, o.beta2],
                "weight_decay": o.weight_decay,
                **({"gradient_clipping_max_norm": o.grad_clip} if o.grad_clip > 0 else {}),
                "moments_reset_after_edit": False,
            },
            "batch": {
                "sequences_per_update": self.cfg.train.batch_size,
                "context_tokens": self.context_len,
            },
            "train_loss_curve_[step,loss]": curve,
            "mean_train_loss_last_50_updates": _sig(self.diag["recent_loss"]) if self.diag["recent_loss"] else None,
            "grad_norm_recent_50_updates": {k: _sig(v) for k, v in self.diag["recent_grad_norm"].items()},
            "update_norm_last_window": {k: _sig(v) for k, v in self.diag["last_update_norm"].items()},
            "previous_rounds": self.round.history,
        }

    def matrix_stats(self, matrix: str) -> dict[str, Any]:
        W = self._check_matrix(matrix)
        _, S, _ = self.svd(matrix)
        rn = np.linalg.norm(W, axis=1)
        cn = np.linalg.norm(W, axis=0)

        def summ(v: np.ndarray, what: str) -> dict[str, Any]:
            order = np.argsort(v)
            return {
                "mean": _sig(v.mean()),
                "std": _sig(v.std()),
                f"smallest_{what}": [[int(i), _sig(v[i])] for i in order[:5]],
                f"largest_{what}": [[int(i), _sig(v[i])] for i in order[::-1][:5]],
            }

        out: dict[str, Any] = {
            "matrix": matrix,
            "role": matrix_role(matrix),
            "shape": list(W.shape),
            "singular_values": _sig_list(S),
            "row_norms": summ(rn, "rows"),
            "col_norms": summ(cn, "cols"),
            "entry_quantiles": {
                str(q): _sig(np.quantile(W, q)) for q in (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
            },
        }
        kind = matrix.split(".", 1)[-1]
        hd = self.cfg.model.d_model // self.cfg.model.n_head
        if kind in ("attn.q", "attn.k", "attn.v"):
            out["per_head_frobenius"] = [_sig(np.linalg.norm(W[h * hd : (h + 1) * hd])) for h in range(self.cfg.model.n_head)]
        elif kind == "attn.o":
            out["per_head_frobenius"] = [_sig(np.linalg.norm(W[:, h * hd : (h + 1) * hd])) for h in range(self.cfg.model.n_head)]
        elif kind == "mlp.fc":
            out["neuron_input_norm_quantiles"] = {str(q): _sig(np.quantile(rn, q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)}
        elif kind == "mlp.proj":
            out["neuron_output_norm_quantiles"] = {str(q): _sig(np.quantile(cn, q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)}
        return out

    def read_matrix(self, matrix: str, row_start: int, row_end: int, col_start: int, col_end: int) -> dict[str, Any]:
        W = self._check_matrix(matrix)
        rs, re_, cs, ce = int(row_start), int(row_end), int(col_start), int(col_end)
        if not (0 <= rs < re_ <= W.shape[0] and 0 <= cs < ce <= W.shape[1]):
            raise ToolError(f"block out of range for shape {list(W.shape)} (end-exclusive)")
        n = (re_ - rs) * (ce - cs)
        if n > self.ecfg.read_max_elements:
            raise ToolError(f"requested {n} values; at most {self.ecfg.read_max_elements} per call")
        return {"matrix": matrix, "rows": [rs, re_], "cols": [cs, ce], "values": _sig_list(W[rs:re_, cs:ce])}

    def get_singular_vectors(self, matrix: str, indices: list[int], side: str = "both") -> dict[str, Any]:
        W = self._check_matrix(matrix)
        U, S, Vt = self.svd(matrix)
        out: dict[str, Any] = {"matrix": matrix, "shape": list(W.shape), "vectors": []}
        for i in indices:
            i = int(i)
            if not 0 <= i < len(S):
                raise ToolError(f"singular index {i} out of range (0..{len(S) - 1})")
            item: dict[str, Any] = {"index": i, "sigma": _sig(S[i])}
            if side in ("left", "both"):
                item["left_u (output space)"] = _sig_list(U[:, i], 3)
            if side in ("right", "both"):
                item["right_v (input space)"] = _sig_list(Vt[i], 3)
            out["vectors"].append(item)
        return out

    def _movement_since(self) -> tuple[str, int]:
        a = self.anchor_step if self.anchor_step is not None else 0
        return ("initialization" if a == 0 else f"the round at step {a}"), self.step - a

    def get_path(self, matrix: str | None = None) -> dict[str, Any]:
        if not self.steer:
            raise ToolError("the weight path is not available in this round")
        pe = int(self.cfg.steer.path_every)
        # stretches of pe updates ending now: points at step, step - pe, ... (at most 6 stretches), oldest first
        pts: list[tuple[int, Any]] = [(self.step, self.weights)]
        while len(pts) < 7 and self.path.get(pts[-1][0] - pe) is not None:
            pts.append((pts[-1][0] - pe, self.path[pts[-1][0] - pe]))
        pts.reverse()
        if len(pts) < 2:
            raise ToolError(f"not enough path yet: the first stretch of {pe} updates ends at update {pe}")
        names = [matrix] if matrix else list(self.weights)
        if matrix:
            self._check_matrix(matrix)

        def cos(a: np.ndarray, b: np.ndarray) -> float:
            return float((a * b).sum()) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30)

        spans = [(a, b) for (a, _), (b, _) in zip(pts[:-1], pts[1:])]
        marks = [[p for p in self.push_steps if a < p <= b] for a, b in spans]  # a point is taken after its push
        rows = []
        for n in names:
            wf = max(float(np.linalg.norm(self.weights[n])), 1e-30)
            moves = [np.asarray(wb[n], dtype=np.float64) - np.asarray(wa[n], dtype=np.float64) for (_, wa), (_, wb) in zip(pts[:-1], pts[1:])]
            rel = [float(np.linalg.norm(d)) / wf for d in moves]
            keep = [cos(moves[i], moves[i + 1]) for i in range(len(moves) - 1)]
            earlier = [r for r, m in zip(rel[:-1], marks[:-1]) if not m]
            row: dict[str, Any] = {
                "name": n,
                "relative_move_per_stretch": _sig_list(np.asarray(rel)),
                "direction_kept_between_stretches": _sig_list(np.asarray(keep), 3) if keep else [],
                "latest_vs_earlier_speed": _sig(rel[-1] / (sum(earlier) / len(earlier))) if earlier else None,
            }
            if matrix:
                M = self.movement[n] if self.movement is not None else None
                row["stretches"] = [
                    {"updates": f"{a}-{b}", "relative_move": _sig(r), "pushes_inside": m,
                     **({"cosine_with_M": _sig(cos(d, M), 3)} if M is not None else {})}
                    for (a, b), r, m, d in zip(spans, rel, marks, moves)
                ]
            rows.append(row)
        return {
            "stretches": [f"{a}-{b}" for a, b in spans],
            "stretches_with_your_pushes": [f"{a}-{b}" for (a, b), m in zip(spans, marks) if m],
            "matrices": rows,
            "note": (f"One value per stretch of {pe} updates, oldest first. A stretch that contains one of your pushes "
                     "includes the push's own movement. R (the latest stretch's movement) and RU, RS, RVt are "
                     "available in factor expressions." if self.recent is not None else
                     f"One value per stretch of {pe} updates, oldest first. A stretch that contains one of your pushes "
                     "includes the push's own movement."),
        }

    def get_movement(self, matrix: str | None = None) -> dict[str, Any]:
        if self.movement is None:
            raise ToolError("movement since the previous round is not available in this round")
        since, elapsed = self._movement_since()
        if matrix is None:
            rows = []
            for n, M in self.movement.items():
                W = self.weights[n]
                _, MS, _ = self.movement_svd(n)
                e = MS**2
                tot = max(float(e.sum()), 1e-300)
                mf, wf = float(np.linalg.norm(M)), float(np.linalg.norm(W))
                rows.append(
                    {
                        "name": n,
                        "movement_frobenius": _sig(mf),
                        "relative_to_W": _sig(mf / max(wf, 1e-30)),
                        "relative_to_cap": _sig(mf / max(self.caps[n], 1e-30)),
                        "cosine_with_W": _sig(float((M * W).sum()) / max(mf * wf, 1e-30), 3),
                        "stable_rank": _sig(float(e.sum() / max(float(e[0]), 1e-300))),
                        "top_singular_values": _sig_list(MS[:4]),
                        "energy_share_top_1_4_16": [_sig(float(e[:k].sum() / tot), 3) for k in (1, 4, 16)],
                    }
                )
            return {
                "since": since,
                "updates_elapsed": elapsed,
                "matrices": rows,
                "note": "M = W_now - W_prev. In factor expressions: M, and its thin SVD MU, MS, MVt (M = MU @ diag(MS) @ MVt).",
            }
        W = self._check_matrix(matrix)
        M = self.movement[matrix]
        MU, MS, MVt = self.movement_svd(matrix)
        U, _, Vt = self.svd(matrix)
        k = min(4, len(MS))
        mf, wf = float(np.linalg.norm(M)), float(np.linalg.norm(W))
        return {
            "matrix": matrix,
            "shape": list(M.shape),
            "since": since,
            "updates_elapsed": elapsed,
            "movement_frobenius": _sig(mf),
            "relative_to_W": _sig(mf / max(wf, 1e-30)),
            "relative_to_cap": _sig(mf / max(self.caps[matrix], 1e-30)),
            "cosine_with_W": _sig(float((M * W).sum()) / max(mf * wf, 1e-30), 3),
            "singular_values": _sig_list(MS),
            "alignment_with_W_top4": {
                "left_abs_cos": _sig_list(np.abs(MU[:, :k].T @ U[:, :k]), 3),
                "right_abs_cos": _sig_list(np.abs(MVt[:k] @ Vt[:k].T), 3),
                "note": "entry [i][j] = |cos| between singular direction i of M and direction j of W (0 = largest)",
            },
        }

    def read_training_examples(self, count: int = 2) -> dict[str, Any]:
        count = int(count)
        limit = min(3, len(self.probe_idx[0]))
        if not 1 <= count <= limit:
            raise ToolError(f"count must be between 1 and {limit}")
        texts = []
        for i in range(count):
            block = self.train_blocks[int(self.probe_idx[0][i])].tolist()
            text = self._decode(block) if self._decode is not None else " ".join(map(str, block[:64]))
            texts.append(text[:700])
        return {"examples": texts, "note": "sequences from training-probe batch 0, truncated"}

    @torch.no_grad()
    def activation_stats(self, batch_index: int = 0) -> dict[str, Any]:
        j = int(batch_index)
        if not 0 <= j < len(self.probe_idx):
            raise ToolError(f"batch_index must be in [0, {len(self.probe_idx) - 1}]")
        if self.probe_left < 1:
            raise ToolError("probe budget exhausted")
        self.probe_left -= 1
        batch = self._probe_batch(j)
        layers = []
        losses = []
        per_seq = len(self.model.blocks) * self.cfg.model.n_head * int(batch.shape[1]) ** 2 * 4  # attention kept
        sub = max(1, min(int(self.cfg.train.eval_batch_size), ACT_CACHE_BYTES // max(per_seq, 1)))
        with DeviceTimer(self.device) as t:
            agg: dict[str, Any] = {}
            for mb in batch.split(sub):
                loss, cache = self.model.forward_with_cache(mb)
                losses.append(float(loss) * mb.shape[0])
                for i in range(len(self.model.blocks)):
                    att = cache[f"L{i}.attn_probs"].float()
                    ent = -(att * torch.log(att.clamp_min(1e-12))).sum(-1)  # B,H,T
                    T = att.shape[-1]
                    idx = torch.arange(T, device=att.device)
                    selfp = att[..., idx, idx]
                    prev = att[..., idx[1:], idx[:-1]]
                    acc = agg.setdefault(i, {"ent": 0.0, "sink": 0.0, "self": 0.0, "prev": 0.0, "maxp": 0.0, "n": 0, "pos": 0.0, "act": 0.0, "rms": 0.0})
                    acc["ent"] = acc["ent"] + ent.sum((0, 2))
                    acc["sink"] = acc["sink"] + att[..., 0].sum((0, 2))
                    acc["self"] = acc["self"] + selfp.sum((0, 2))
                    acc["prev"] = acc["prev"] + prev.sum((0, 2)) * T / max(T - 1, 1)
                    acc["maxp"] = acc["maxp"] + att.max(-1).values.sum((0, 2))
                    acc["n"] += att.shape[0] * T
                    pre = cache[f"L{i}.mlp_pre"].float()
                    acc["pos"] = acc["pos"] + (pre > 0).float().sum((0, 1))
                    acc["act"] = acc["act"] + F.gelu(pre, approximate="tanh").sum((0, 1))
                    acc["rms"] = acc["rms"] + cache[f"L{i}.resid_out"].float().pow(2).mean(-1).sqrt().sum()
            for i, acc in agg.items():
                n = acc["n"]
                rate = (acc["pos"] / n).cpu().numpy()
                mean_act = (acc["act"] / n).cpu().numpy()
                order = np.argsort(-rate)
                layers.append(
                    {
                        "layer": i,
                        "heads": [
                            {
                                "head": h,
                                "entropy_nats": _sig(float(acc["ent"][h] / n), 3),
                                "attn_to_first_token": _sig(float(acc["sink"][h] / n), 3),
                                "attn_to_previous_token": _sig(float(acc["prev"][h] / n), 3),
                                "attn_to_self": _sig(float(acc["self"][h] / n), 3),
                                "mean_max_prob": _sig(float(acc["maxp"][h] / n), 3),
                            }
                            for h in range(len(acc["ent"]))
                        ],
                        "mlp": {
                            "mean_activation_rate": _sig(float(rate.mean()), 3),
                            "dead_neurons_(<1%_active)": [int(k) for k in np.where(rate < 0.01)[0][:32]],
                            "n_dead": int((rate < 0.01).sum()),
                            "n_rarely_active_(<5%)": int((rate < 0.05).sum()),
                            "n_almost_always_active_(>95%)": int((rate > 0.95).sum()),
                            "most_active_[idx,rate]": [[int(k), _sig(rate[k], 3)] for k in order[:6]],
                            "largest_mean_output_[idx,value]": [
                                [int(k), _sig(mean_act[k], 3)] for k in np.argsort(-np.abs(mean_act))[:6]
                            ],
                        },
                        "residual_rms_after_block": _sig(float(acc["rms"] / (n)), 4),
                    }
                )
        tokens = int(batch.numel())
        self.ledger.add("probe_forward", count=1, tokens=tokens, passes=tokens, seconds=t.seconds)
        return {"batch_index": j, "probe_batch_loss": _sig(sum(losses) / batch.shape[0]), "layers": layers}

    def probe_patch(self, edits: list[dict[str, Any]], num_batches: int) -> dict[str, Any]:
        k = int(num_batches)
        if not 1 <= k <= self.probe_left:
            raise ToolError(f"num_batches must be between 1 and the remaining probe budget ({self.probe_left}); got {k}")
        patch, chk = self.build_patch(edits)
        if not chk.ok:
            raise ToolError(f"patch not admissible: {chk.message()}")
        self.probe_left -= k
        base = [self.baseline_loss(j) for j in range(k)]
        self._apply_to_probe_model(patch)
        try:
            patched = [self._batch_loss(j) for j in range(k)]
        finally:
            self._reset_probe_model()
        deltas = [p - b for p, b in zip(patched, base)]
        return {
            "per_batch": [
                {"batch": j, "unpatched": _sig(b, 6), "patched": _sig(p, 6), "delta": _sig(d, 4)}
                for j, (b, p, d) in enumerate(zip(base, patched, deltas))
            ],
            "mean_delta": _sig(float(np.mean(deltas)), 4),
            "norms": {m: {kk: _sig(v) for kk, v in d.items()} for m, d in chk.norms.items()},
        }

    def submit_candidate(self, edits: list[dict[str, Any]], rationale: str) -> dict[str, Any]:
        if self.attempts_left <= 0:
            raise ToolError("no submissions left")
        self.attempts_left -= 1
        record: dict[str, Any] = {"attempt": len(self.attempts), "rationale": rationale[:4000], "edits": edits}
        try:
            patch, chk = self.build_patch(edits)
            if not chk.ok:
                raise ToolError(f"patch not admissible: {chk.message()}")
        except ToolError as e:
            record["valid"] = False
            record["error"] = str(e)
            self.attempts.append(record)
            if self.attempts_left <= 0:
                self.finished = True
            raise ToolError(f"invalid submission (attempt consumed{'; nothing was changed' if self.steer else ''}): {e}") from e
        k = len(self.candidates)
        patch.patch_id = f"{self.source}-s{self.step}-c{k}"
        patch.meta = {"rationale": rationale[:4000], "spec": edits, "norms": chk.norms, "attempt": record["attempt"]}
        self.candidates.append(patch)
        record["valid"] = True
        record["candidate_index"] = k
        record["norms"] = chk.norms
        self.attempts.append(record)
        if self.attempts_left <= 0:
            self.finished = True
        if self.steer:
            self.finished = True
            return {
                "push": "accepted",
                "norms": {m: {kk: _sig(v) for kk, v in d.items()} for m, d in chk.norms.items()},
                "note": "this is your push: it is applied to the run when the round ends, and kept",
            }
        return {
            "accepted_as_candidate": k,
            "norms": {m: {kk: _sig(v) for kk, v in d.items()} for m, d in chk.norms.items()},
            "note": "candidate stored; it will be compared against making no edit on held-out data",
        }

    def finish_round(self, note: str | None = None) -> dict[str, Any]:
        if self.require_all and self.attempts_left > 0:
            raise ToolError(f"{self.attempts_left} submission(s) left: submit them first. Each candidate is compared "
                            "against making no edit and kept only if it is better, so a weaker idea costs nothing.")
        self.finished = True
        self.finish_note = (note or "")[:2000]
        if self.steer:
            return {"ok": True, "passed": not self.candidates}
        return {"ok": True, "candidates": len(self.candidates)}

    # ------------------------------------------------------------------ brief
    def overview_table(self) -> str:
        moved = self.movement is not None
        cap_col = not getattr(self, "uncapped", False)
        lines = ["matrix        shape    ||W||_F   " + ("cap      " if cap_col else "") + "sigma1   stable_rank  grad_norm(recent)"
                 + ("  moved(||M||/||W||)" if moved else "")]
        for n, W in self.weights.items():
            S = self.singular_values(n)
            g = self.diag["recent_grad_norm"].get(n, float("nan"))
            line = (
                f"{n:<13} {W.shape[0]}x{W.shape[1]:<5} {np.linalg.norm(W):<9.4g} " + (f"{self.caps[n]:<8.3g} " if cap_col else "") +
                f"{S[0]:<8.4g} {float((S**2).sum() / S[0] ** 2):<12.4g} {g:<17.3g}"
            )
            if moved:
                assert self.movement is not None
                line += f"  {np.linalg.norm(self.movement[n]) / max(np.linalg.norm(W), 1e-30):.3g}"
            lines.append(line.rstrip())
        if moved:
            since, elapsed = self._movement_since()
            lines.append(f"(moved = change since {since}, {elapsed} updates ago; see get_movement)")
        return "\n".join(lines)


def schedule_text(cfg: Any) -> str:
    """Part 4: the learning-rate schedule in words, without anything that gives the run's length away."""
    o = cfg.optim
    end = f"{o.min_lr_ratio:g} times the peak" if getattr(o, "min_lr_ratio", 0.0) else "zero"
    warm = f"rises linearly over the first {o.warmup_steps} updates, then " if o.warmup_steps else ""
    return (f"{warm}decays along a cosine curve to {end} at the end of the run. The current value is not shown, "
            "because it would give away how long the run lasts.")


def _truncate(obj: Any, limit: int = 4000) -> Any:
    import json

    try:
        text = json.dumps(obj, default=str)
    except TypeError:
        text = str(obj)
    if len(text) <= limit:
        return obj
    return text[:limit] + f"... [{len(text) - limit} chars truncated]"


__all__ = ["EditorWorkspace", "ToolError", "TOOL_SPECS", "INSPECTION_TOOLS", "LANGUAGE_REFERENCE", "validate_args"]
