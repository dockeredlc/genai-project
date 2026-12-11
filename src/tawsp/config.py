"""Typed experiment configuration.

All defaults reproduce the proposal (Sec. 2 & 4). JSON files in ``configs/`` only
override what differs. ``Config.hash()`` is the canonical recipe fingerprint used
when freezing the protocol before evaluation seeds are run.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from .utils import sha256_json


@dataclass
class DataConfig:
    # "wikitext-2-raw-v1" (main study) or "wikitext-103-raw-v1" (NiNo replication)
    dataset: str = "wikitext-2-raw-v1"
    context: int = 256
    # "articles": article-aware pipeline (validation split into selection/audit articles)
    # "nino":     byte-for-byte replica of HF run_clm_no_trainer preprocessing used by NiNo
    pipeline: str = "articles"
    # "continuous": batch k = samples [kB, (k+1)B) of concatenated epoch permutations
    # "epoch":      DataLoader(shuffle=True, drop_last=False) semantics (partial last batch)
    sampler: str = "continuous"
    split_salt: str = "tawsp-valsplit-v1"
    cache_dir: str = "data_cache"
    # Pinned upstream revisions (Hugging Face commit SHAs) for reproducible downloads.
    dataset_revision: str = "b08601e04326c79dfdd32d625aee71d232d685c3"
    tokenizer_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    # Part 4 (pipeline "shards"): pre-tokenized GPT-2 token shards from a Hugging Face dataset repo (FineWeb:
    # kjj0/fineweb10B-gpt2, 100M tokens per shard), pinned by dataset_revision. train_shards = how many training
    # shards to use; eval_tokens = tokens in each held-out set (selection, audit, test), cut from the validation shard
    # by whole documents. Empty/0 for every other pipeline (left out of the recipe fingerprint).
    shard_repo: str = ""
    train_shards: int = 0
    eval_tokens: int = 0


@dataclass
class ModelConfig:
    """GPT-2-style student; defaults = NiNo Wiki/3-64 (HF GPT2Config with n_embd=64...)."""

    vocab_size: int = 50257
    n_positions: int = 1024
    d_model: int = 64
    n_layer: int = 3
    n_head: int = 4
    d_mlp: int = 256
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    init_std: float = 0.02
    # "manual" (default): attention written out (exactly NiNo's numbers). "sdpa": PyTorch's fused attention kernel,
    # the same function with different rounding, much faster and smaller on a GPU at long context (Part 4).
    attention: str = "manual"


@dataclass
class OptimConfig:
    lr: float = 2e-4
    weight_decay: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    schedule: str = "constant"  # NiNo default (--lr_scheduler_type constant)
    warmup_steps: int = 0
    # NiNo's exact substring rule. With GPT-2 parameter names ("ln_1.weight") the
    # second pattern never matches, so LayerNorm gains *are* decayed - kept on purpose.
    no_decay: list[str] = field(default_factory=lambda: ["bias", "layer_norm.weight"])
    grad_clip: float = 0.0  # 0 disables (NiNo does not clip)
    # Part 4 (GPT-3 recipe): the cosine schedule ends at min_lr_ratio * lr instead of 0. fused: PyTorch's fused AdamW
    # kernel on CUDA (same update, different rounding; the default keeps one fixed per-parameter kernel path).
    min_lr_ratio: float = 0.0
    fused: bool = False


@dataclass
class TrainConfig:
    total_steps: int = 2000  # T
    batch_size: int = 32  # effective batch
    micro_batch_size: int = 16  # gradient accumulation chunk (memory only; same math)
    eval_batch_size: int = 16
    eval_every: int = 50  # trajectory resolution (diagnostic; never used for decisions)
    snapshot_steps: list[int] = field(default_factory=lambda: [500, 1000, 1500])
    # Full-state snapshots (weights + AdamW, ~41 MB each) are kept for these conditions:
    # AdamW's feed Experiment B and the rho pilot; the LLM runs' allow offline re-analysis.
    snapshot_conditions: list[str] = field(default_factory=lambda: ["adamw", "tawsp", "immediate_wsp"])
    device: str = "auto"
    deterministic: bool = True
    log_every: int = 50
    # "fp32" (default) or "bf16": matrix products in bfloat16 under autocast on CUDA (Part 4; ignored on CPU/MPS).
    precision: str = "fp32"
    # torch.compile the training loss on CUDA (Part 4: faster on a GPU; same function, different rounding).
    compile: bool = False
    # Also write the run's resume checkpoint every this many updates (0 = only before editing rounds). Part 4 on Colab:
    # a session can end at any time, and a plain AdamW run has no rounds. Operational only (not in the recipe).
    resume_every: int = 0


@dataclass
class EditConfig:
    rho: float = 0.01  # edit-size cap, ||dW||_F <= rho ||W||_F (pilot-calibrated)
    max_rank: int = 2
    max_matrices: int = 2
    max_candidates: int = 3
    rounds: list[int] = field(default_factory=lambda: [500, 1000, 1500])
    horizon: int = 50  # h for lookahead conditions (immediate conditions use 0)
    inspection_budget: int = 20
    probe_budget: int = 8  # training-probe forward batches per round
    probe_batch_size: int = 32
    read_max_elements: int = 1024  # per read_matrix call
    # Magnitude presets (fractions of the cap) shared by the random and gradient controls.
    magnitudes: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0])
    gradient_direction: str = "grad"  # "grad" (proposal) or "adam" (preconditioned ablation)
    gradient_batches: int = 1  # probe batches used for the control's extra backward pass
    tie_margin: float = 0.0  # an edit must beat the no-op by more than this; ties -> no-op
    # Optional significance gate: additionally require improvement > tie_z * paired SE across
    # selection-set blocks. 0 reproduces the proposal's exact argmin (the default).
    tie_z: float = 0.0
    record_candidate_audit: bool = True  # diagnostic audit evals of every branch


@dataclass
class EditorConfig:
    # claude (API) | claude_code (headless Claude Code, subscription) | codex (OpenAI GPT via the Codex CLI in a
    # Docker container, ChatGPT plan) | scripted | replay
    backend: str = "claude"
    model: str = "claude-opus-5-5"
    effort: str = "high"
    max_tokens: int = 64000
    max_turns: int = 40
    max_nudges: int = 1
    thinking_display: str = "summarized"  # archive readable reasoning summaries
    # Server-side refusal fallback. Any turn served by a fallback model is flagged in
    # the archive so analysis can exclude it; set to null for a strictly fixed editor.
    fallbacks: str | None = "default"
    request_timeout_s: float = 900.0
    max_retries: int = 4  # SDK-level retries per request
    api_retries: int = 6  # additional retries with exponential backoff for 429/5xx/529/connection errors
    api_backoff_s: float = 30.0
    # Off by default: tool inputs are small, and the client-side JSON-retry path of eager
    # streaming loses the failed attempt's usage record (API cost is a reported metric).
    eager_input_streaming: bool = False
    # Tell the editor which edit (if any) was kept in earlier rounds (no held-out scores either way).
    reveal_kept_edit: bool = True
    # The prompt's example edit along the run's own movement (decision 3 before the freeze): "continue" shows an
    # edit that continues the movement, "both" shows continuing and reversing it, "none" shows no movement example.
    movement_example: str = "continue"
    # Submissions per round (decision before the freeze): "optional" lets the editor submit 0..max_candidates
    # (the proposal's wording, prompt v2 text); "all" asks for every submission, as the non-LLM proposers always
    # fill the pool, and finish_round is refused while submissions are left.
    submissions: str = "optional"
    # Part 3 (feedback, WeightLoop-style): a text file with the editor's own track record, added to its instructions
    # for the conditions and pools that use it (tawsp_fb, pool llm_fb). Empty: no notebook, and the recipe hash is
    # unchanged; otherwise the file's exact text is part of the recipe (see hash()).
    notebook: str = ""
    # USD per million tokens (Claude Opus 5.5 first-party list prices, Nov 2026).
    price_input: float = 4.0
    price_output: float = 20.0
    price_cache_write: float = 5.0
    price_cache_read: float = 0.20
    replay_dir: str | None = None  # for backend == "replay"
    claude_code_bin: str = "claude"  # for backend == "claude_code"
    claude_code_timeout_s: float = 2700.0  # per round
    # backend == "codex": the image tag pins the Codex CLI version and is checked against the frozen protocol;
    # built by `tawsp codex build` from docker/codex-editor/. The ChatGPT login lives only in the named Docker
    # volume (`tawsp codex login`); its tokens are never read or copied by this code.
    codex_image: str = "tawsp-codex-editor:0.171.0"
    # Extra `codex exec` arguments (e.g. ["-c", "key=value"]) if the live check shows the CLI needs one;
    # recorded in the frozen protocol and checked like the image.
    codex_extra_args: list[str] = field(default_factory=list)
    codex_volume: str = "tawsp-codex-home"
    codex_timeout_s: float = 2700.0  # per round
    docker_bin: str = "docker"
    # Where the training process listens for the container's tool calls, and the name the container uses to
    # reach it. Docker Desktop (macOS/Windows) forwards host.docker.internal to the host's loopback; on Linux
    # set codex_bridge_bind to the docker0 address (e.g. 172.17.0.1).
    codex_bridge_bind: str = "127.0.0.1"
    codex_bridge_host: str = "host.docker.internal"


@dataclass
class StudyConfig:
    name: str = "wt2_main"
    out_dir: str = "runs"
    eval_seeds: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    pilot_seeds: list[int] = field(default_factory=lambda: [101, 102, 103])
    lr_grid: list[float] = field(default_factory=lambda: [1e-4, 2e-4, 4e-4])
    rho_grid: list[float] = field(default_factory=lambda: [0.01, 0.03, 0.1, 0.3])
    rho_horizons: list[int] = field(default_factory=lambda: [0, 50, 250])
    calib_step: int = 1000
    shared_step: int = 1000
    shared_randomizations: int = 1  # SVD-preserving random-direction twins per LLM patch
    shared_train_all: bool = True  # train every candidate to T (superset of "both winners + no-op")
    # Replication target (NiNo Table 1, Wiki/3-64, AdamW): updates to val ppl 147.
    target_ppl: float = 147.0
    nino_reported_steps: int = 13500
    max_epochs: int = 4


@dataclass
class SteerConfig:
    """Part 3 (steering, no judge). Every ``every`` updates the editor makes at most one push, which is always kept:
    no candidates trained side by side, no copies, no going back. ``every = 0`` (the default) switches it off, and then
    the section is left out of the recipe fingerprint, so every earlier recipe is unchanged."""

    every: int = 0  # updates between scheduled rounds (e.g. 250 -> rounds at 250, 500, ..., 1750)
    attempts: int = 3  # submission attempts per round; the first valid one is the push and ends the round
    path_every: int = 100  # the editor's view of the weight path: stretches of this many updates
    # The watcher (Claude only): alarm_after updates after each push it compares the training loss (the mean over the
    # last train.log_every updates) with the same mean right before the push. If it is higher by more than
    # alarm_margin (nats), the editor gets an extra round there. alarm_margin = 0 switches the watcher off.
    # Why a level and not a trend: the training loss drops sharply at every new pass over the data (about every 292
    # updates here) and creeps up in between, so extrapolating a trend raises false alarms. On 8 plain AdamW runs
    # (seeds 1-5, 101-103) the loss 100 updates later was never more than 0.067 above the earlier value.
    alarm_after: int = 100
    alarm_margin: float = 0.0
    # Claude's pushes have no size cap (the rule keeps edit.rho). Every push's ||dW||_F / ||W||_F is still recorded.
    uncapped: bool = False
    gradients: bool = False  # Claude also gets G (probe-batch gradient), GU/GS/GVt, Gavg, and AdamW's m, v and P
    positions: bool = False  # Claude may also edit the position embeddings it uses ("pos_emb", rows 0..context-1)
    # Which instructions Claude reads: "part3" (the team's text for the small model) or "part4" (the same text for
    # GPT-3 Small on FineWeb). Each is checked against the settings it was written for.
    instructions: str = "part3"
    # 0 (Part 3): keep the run's weights for the path view every train.log_every updates. Above 0 (Part 4 has 100),
    # to save memory (a 125M-parameter model's points are 350 MB each): keep only the points a coming round reads, one
    # per steer.path_every stretch back from the round's update and the one train.log_every before it (see
    # experiments._path_point_needed; until Nov 27 it kept a fixed grid of multiples of this value, which missed them).
    path_store_every: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    edit: EditConfig = field(default_factory=EditConfig)
    editor: EditorConfig = field(default_factory=EditorConfig)
    study: StudyConfig = field(default_factory=StudyConfig)
    steer: SteerConfig = field(default_factory=SteerConfig)

    # ------------------------------------------------------------------ helpers
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # Operational knobs that cannot change any result are not part of the recipe fingerprint.
    # editor.codex_image / codex_extra_args are excluded only so that adding the fields kept every existing
    # run's hash; the frozen protocol records both and run_policy refuses other values (experiments._check_protocol).
    NON_RECIPE = (
        "editor.codex_image",
        "editor.codex_extra_args",
        "study.out_dir",
        "train.device",
        "train.resume_every",
        "editor.request_timeout_s",
        "editor.max_retries",
        "editor.api_retries",
        "editor.api_backoff_s",
        "editor.price_input",
        "editor.price_output",
        "editor.price_cache_write",
        "editor.price_cache_read",
        "editor.claude_code_bin",
        "editor.claude_code_timeout_s",
        "editor.codex_volume",
        "editor.codex_timeout_s",
        "editor.docker_bin",
        "editor.codex_bridge_bind",
        "editor.codex_bridge_host",
    )

    def hash(self, exclude: tuple[str, ...] = NON_RECIPE) -> str:
        d = self.to_dict()
        if d.get("editor", {}).get("movement_example") == "continue":  # the default: earlier recipes are unchanged
            d["editor"].pop("movement_example")
        if d.get("editor", {}).get("submissions") == "optional":  # likewise
            d["editor"].pop("submissions")
        if not (d.get("steer") or {}).get("every"):  # likewise: steering off (every recipe before Part 3)
            d.pop("steer", None)
        else:
            for k in ("uncapped", "gradients", "positions", "path_store_every"):  # likewise: earlier recipes
                if not d["steer"].get(k):
                    d["steer"].pop(k, None)
            if d["steer"].get("instructions") == "part3":
                d["steer"].pop("instructions")
        for sec, key, default in _NEW_DEFAULTS:  # Part 4's settings at their defaults: every earlier recipe is unchanged
            if sec in d and d[sec].get(key, default) == default:
                d[sec].pop(key, None)
        if "editor" in d and not d["editor"].get("notebook"):  # likewise: no notebook
            d["editor"].pop("notebook", None)
        elif "editor" in d:  # the notebook's exact text is part of the recipe, so a frozen notebook cannot change
            nb = Path(d["editor"]["notebook"])
            d["editor"]["notebook_sha256"] = hashlib.sha256(nb.read_bytes()).hexdigest() if nb.exists() else "missing"
        for dotted in exclude:
            parts = dotted.split(".")
            cur = d
            for p in parts[:-1]:
                cur = cur.get(p, {})
            cur.pop(parts[-1], None)
        return sha256_json(d)

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def override(self, dotted: str, value: Any) -> "Config":
        """Set ``a.b`` to ``value`` (JSON-parsed if given as a string)."""
        parts = dotted.split(".")
        obj: Any = self
        for p in parts[:-1]:
            if not hasattr(obj, p):
                raise KeyError(f"unknown config section '{p}' in '{dotted}'")
            obj = getattr(obj, p)
        leaf = parts[-1]
        if not is_dataclass(obj) or leaf not in {f.name for f in fields(obj)}:
            raise KeyError(f"unknown config key '{dotted}'")
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass  # plain string
        setattr(obj, leaf, value)
        return self

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Config":
        cfg = Config()
        _merge_into(cfg, d, prefix="")
        return cfg

    @staticmethod
    def load(path: str | Path | None, overrides: list[str] | None = None) -> "Config":
        cfg = Config()
        if path:
            with open(path) as f:
                _merge_into(cfg, json.load(f), prefix="")
        for item in overrides or []:
            if "=" not in item:
                raise ValueError(f"override must look like key=value, got '{item}'")
            k, v = item.split("=", 1)
            cfg.override(k.strip(), v.strip())
        return cfg


# Settings added for Part 4. At these values they change nothing, so they are left out of the recipe fingerprint.
_NEW_DEFAULTS = (("data", "shard_repo", ""), ("data", "train_shards", 0), ("data", "eval_tokens", 0),
                 ("model", "attention", "manual"), ("optim", "min_lr_ratio", 0.0), ("optim", "fused", False),
                 ("train", "precision", "fp32"), ("train", "compile", False))


def _merge_into(obj: Any, d: dict[str, Any], prefix: str) -> None:
    names = {f.name for f in fields(obj)}
    for k, v in d.items():
        if k.startswith("_"):  # comments such as "_note"
            continue
        if k not in names:
            raise KeyError(f"unknown config key '{prefix}{k}'")
        cur = getattr(obj, k)
        if is_dataclass(cur) and isinstance(v, dict):
            _merge_into(cur, v, prefix=f"{prefix}{k}.")
        else:
            setattr(obj, k, v)


# Conditions of the main experiment (proposal Table 1) plus two pipeline extras.
CONDITIONS: dict[str, dict[str, Any]] = {
    "adamw": {"proposer": None, "horizon": None, "desc": "Ordinary AdamW training to the same endpoint."},
    "immediate_wsp": {"proposer": "llm", "horizon": 0, "desc": "Repeated LLM edits selected at h = 0."},
    "tawsp": {"proposer": "llm", "horizon": "lookahead", "desc": "Repeated LLM edits selected at h = 50."},
    "random_lookahead": {
        "proposer": "random",
        "horizon": "lookahead",
        "desc": "Random patches in the same admissible space, same gate and candidate budget.",
    },
    "gradient_lookahead": {
        "proposer": "gradient",
        "horizon": "lookahead",
        "desc": "Training-gradient patches projected to the allowed matrices/rank, same gate.",
    },
    # Jump baseline (midway report): continue the run's own movement since the previous round,
    # dW proportional to W_t - W_prev, at the magnitude presets; no LLM.
    "jump_lookahead": {
        "proposer": "jump",
        "horizon": "lookahead",
        "desc": "Jump along the run's movement since the previous round, selected at h = 50.",
    },
    "jump_immediate": {
        "proposer": "jump",
        "horizon": 0,
        "desc": "Jump along the run's movement since the previous round, selected at h = 0.",
    },
    # Not part of the study: deterministic, non-LLM stand-in that drives the exact same
    # tool interface. Used to validate the full LLM pipeline without API calls.
    "scripted_lookahead": {
        "proposer": "scripted",
        "horizon": "lookahead",
        "desc": "Offline heuristic editor through the LLM tool interface (pipeline check only).",
    },
    # Part 3 (after the core runs; reported as a follow-up): TA-WSP whose editor also reads its own track record,
    # editor.notebook, built from earlier edits that were each trained to the end of training.
    "tawsp_fb": {"proposer": "llm_fb", "horizon": "lookahead", "desc": "TA-WSP with the feedback notebook (Part 3)."},
    # Part 3 (steering; reported as a follow-up): no judge. Every steer.every updates one push, always kept.
    # The rule pushes each editable matrix along its movement since the previous round, at the cap (edit.rho);
    # Claude makes one push of its own design, or passes, seeing the weight path and its training-loss curve.
    "rule_steer": {"proposer": "jump", "horizon": None, "steer": True,
                   "desc": "Jump rule, one push every steer.every updates, always kept (Part 3)."},
    "claude_steer": {"proposer": "llm_steer", "horizon": None, "steer": True, "watcher": True,
                     "desc": "Claude, one push or a pass every steer.every updates, always kept, with the watcher (Part 3)."},
    "random_immediate": {
        "proposer": "random",
        "horizon": 0,
        "desc": "Random patches selected at h = 0 (selector ablation without API cost).",
    },
    # Part 4: plain AdamW at other run lengths, each with its own full learning-rate schedule (warmup, then decay to
    # the end of that length). They say how many updates plain training needs to reach a method's final quality.
    "adamw_x0.5": {"proposer": None, "horizon": None, "length": 0.5,
                   "desc": "Ordinary AdamW for half the run length, with its own full schedule (Part 4)."},
    "adamw_x1.5": {"proposer": None, "horizon": None, "length": 1.5,
                   "desc": "Ordinary AdamW for 1.5 times the run length, with its own full schedule (Part 4)."},
    "adamw_x2": {"proposer": None, "horizon": None, "length": 2.0,
                 "desc": "Ordinary AdamW for twice the run length, with its own full schedule (Part 4)."},
}
LADDER = {"adamw_x0.5": 0.5, "adamw": 1.0, "adamw_x1.5": 1.5, "adamw_x2": 2.0}  # Part 4: plain AdamW by run length


def condition_config(cfg: Config, condition: str) -> Config:
    """The settings a condition's run trains with. Part 4's plain-AdamW lengths change the run length and nothing else
    (their learning-rate schedule stretches with it); every other condition trains with ``cfg`` itself."""
    f = CONDITIONS[condition].get("length")
    if not f:
        return cfg
    c = cfg.copy()
    c.train.total_steps = int(round(cfg.train.total_steps * float(f)))
    c.train.snapshot_steps = []
    return c

CORE_CONDITIONS = [
    "adamw",
    "immediate_wsp",
    "tawsp",
    "random_lookahead",
    "gradient_lookahead",
    "jump_lookahead",
    "jump_immediate",
]
# Experiment A without an LLM (preview seeds, timing, pipeline checks)
NON_LLM_CONDITIONS = [c for c in CORE_CONDITIONS if CONDITIONS[c]["proposer"] != "llm"]


def condition_horizon(cfg: Config, condition: str) -> int | None:
    h = CONDITIONS[condition]["horizon"]
    if h == "lookahead":
        return int(cfg.edit.horizon)
    return h
