"""WikiText data: pinned downloads, GPT-2 tokenization, article split, samplers.

Two preprocessing pipelines share one cache format:

* ``articles`` (main WikiText-2 study). Rows are tokenized one by one (as HF does)
  and concatenated in their original order. Training text is cut into
  non-overlapping ``context`` blocks. Validation *articles* (top-level ``= Title =``
  headings) are deterministically assigned to two disjoint, token-balanced sets:
  **selection** (gates patches, selects pilot settings) and **audit** (reports
  trajectories only). Eval sets keep their final partial block, so every token
  counts in the token-averaged NLL.
* ``nino`` (WikiText-103 replication). Byte-for-byte replica of HF
  ``run_clm_no_trainer``'s preprocessing as used by NiNo's ``train_lm.py``: per-row
  tokenization truncated to 1024 tokens, then ``group_texts`` over map batches of
  1000 rows, dropping each batch's remainder.
* ``shards`` (Part 4, GPT-3 Small on FineWeb). Pre-tokenized GPT-2 token shards
  (100M tokens each), pinned by revision and read straight from disk (memory-mapped):
  the training text is the shards end to end, cut into ``context`` blocks. The
  held-out sets (selection, audit, test) are whole documents from the validation shard.

Every random draw is a pure function of ``(seed, purpose, step, ...)``. The batch
consumed by update k never depends on what other branches did.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import DataConfig
from .utils import np_rng, read_json, sha256_file, sha256_json, sha256_text, write_json

HF_DATASET_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/{config}/{file}"
GPT2_TOKENIZER_URL = "https://huggingface.co/openai-community/gpt2/resolve/{rev}/tokenizer.json"

WIKITEXT_FILES: dict[str, dict[str, list[str]]] = {
    "wikitext-2-raw-v1": {
        "train": ["train-00000-of-00001.parquet"],
        "validation": ["validation-00000-of-00001.parquet"],
        "test": ["test-00000-of-00001.parquet"],
    },
    "wikitext-103-raw-v1": {
        "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
        "validation": ["validation-00000-of-00001.parquet"],
        "test": ["test-00000-of-00001.parquet"],
    },
}

PIPELINE_VERSION = "tawsp-data-v1"
_TITLE_RE = re.compile(r"^ = ([^=].*?) = $")


# --------------------------------------------------------------------------- downloads


def _download(url: str, dest: Path, retries: int = 3) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tawsp-research-client"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - retried, then curl fallback below
            last = e
            time.sleep(2 * (attempt + 1))
    if shutil.which("curl"):  # some Python builds lack a CA bundle; curl uses the system one
        subprocess.run(["curl", "-fsSL", "-o", str(tmp), url], check=True)
        os.replace(tmp, dest)
        return dest
    raise RuntimeError(f"download failed: {url}") from last


def raw_dir(cfg: DataConfig) -> Path:
    return Path(cfg.cache_dir) / "raw" / cfg.dataset


def fetch_wikitext(cfg: DataConfig) -> dict[str, list[Path]]:
    if cfg.dataset not in WIKITEXT_FILES:
        raise ValueError(f"unknown dataset {cfg.dataset}")
    out: dict[str, list[Path]] = {}
    for split, files in WIKITEXT_FILES[cfg.dataset].items():
        out[split] = [
            _download(
                HF_DATASET_URL.format(rev=cfg.dataset_revision, config=cfg.dataset, file=f),
                raw_dir(cfg) / f,
            )
            for f in files
        ]
    return out


def fetch_tokenizer(cfg: DataConfig) -> Path:
    return _download(
        GPT2_TOKENIZER_URL.format(rev=cfg.tokenizer_revision),
        Path(cfg.cache_dir) / "tokenizer" / cfg.tokenizer_revision / "tokenizer.json",
    )


# --------------------------------------------------------------------------- Part 4: pre-tokenized token shards

SHARD_URL = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
SHARD_MAGIC, SHARD_VERSION, SHARD_HEADER_INTS = 20240520, 1, 256  # the llm.c / modded-nanogpt .bin format
EOT = 50256  # GPT-2 <|endoftext|>; every FineWeb document starts with it


def shard_files(cfg: DataConfig) -> dict[str, list[str]]:
    """File names in kjj0/fineweb10B-gpt2 (FineWeb's 10B-token sample, GPT-2 tokens, 103 training shards)."""
    return {"train": [f"fineweb_train_{i:06d}.bin" for i in range(1, int(cfg.train_shards) + 1)],
            "validation": ["fineweb_val_000000.bin"]}


def shard_tokens(path: str | Path) -> np.memmap:
    """A shard's tokens, memory-mapped (uint16), after checking its header and size."""
    path = Path(path)
    header = np.fromfile(path, dtype=np.int32, count=SHARD_HEADER_INTS)
    if header.size < 3 or int(header[0]) != SHARD_MAGIC or int(header[1]) != SHARD_VERSION:
        raise RuntimeError(f"{path} is not a GPT-2 token shard (bad header)")
    n = int(header[2])
    expect = SHARD_HEADER_INTS * 4 + 2 * n
    if path.stat().st_size != expect:
        raise RuntimeError(f"{path} has {path.stat().st_size} bytes, expected {expect}: delete it to download it again")
    return np.memmap(path, dtype=np.uint16, mode="r", offset=SHARD_HEADER_INTS * 4, shape=(n,))


def fetch_shards(cfg: DataConfig) -> dict[str, list[Path]]:
    if not cfg.shard_repo or int(cfg.train_shards) < 1 or int(cfg.eval_tokens) < 1:
        raise ValueError("pipeline 'shards' needs data.shard_repo, data.train_shards >= 1 and data.eval_tokens >= 1")
    d = Path(cfg.cache_dir) / "raw" / cfg.shard_repo.replace("/", "__") / cfg.dataset_revision
    todo = [(split, f) for split, fs in shard_files(cfg).items() for f in fs]

    def get(item: tuple[str, str]) -> Path:
        return _download(SHARD_URL.format(repo=cfg.shard_repo, rev=cfg.dataset_revision, file=item[1]), d / item[1])

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as ex:
        paths = list(ex.map(get, todo))
    out: dict[str, list[Path]] = {}
    for (split, _), path in zip(todo, paths):
        shard_tokens(path)  # header and size
        out.setdefault(split, []).append(path)
    return out


class MappedBlocks:
    """The training text as ``context``-token blocks read straight from the shards on disk: block i is tokens
    [i*context, (i+1)*context) of the shards laid end to end (each shard's partial last block dropped). It stands in
    for the (N, context) block tensor of the other pipelines where the code uses one: ``shape``, ``index_select(0,
    idx)`` and ``[i]``. Nothing is loaded into memory up front."""

    def __init__(self, paths: list[str | Path], context: int):
        self.paths = [Path(p) for p in paths]
        self.context = int(context)
        self._maps = [shard_tokens(p) for p in self.paths]
        self._starts = np.cumsum([0] + [len(m) // self.context for m in self._maps])
        self.shape = (int(self._starts[-1]), self.context)

    def _block(self, i: int) -> np.ndarray:
        if not 0 <= i < self.shape[0]:
            raise IndexError(f"block {i} out of range [0, {self.shape[0]})")
        k = int(np.searchsorted(self._starts, i, side="right")) - 1
        j = i - int(self._starts[k])
        return np.asarray(self._maps[k][j * self.context:(j + 1) * self.context])

    def index_select(self, dim: int, idx: Any) -> torch.Tensor:
        if dim != 0:
            raise ValueError("MappedBlocks selects blocks (dim 0) only")
        ids = idx.tolist() if hasattr(idx, "tolist") else list(idx)
        return torch.from_numpy(np.stack([self._block(int(i)) for i in ids]).astype(np.int32))

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.from_numpy(self._block(int(i)).astype(np.int32))

    def __len__(self) -> int:
        return self.shape[0]

    def __getstate__(self) -> dict[str, Any]:  # copies reopen the files instead of copying the maps
        return {"paths": [str(p) for p in self.paths], "context": self.context}

    def __setstate__(self, st: dict[str, Any]) -> None:
        self.__init__(st["paths"], st["context"])


def shard_eval_streams(val: np.ndarray, eval_tokens: int) -> dict[str, np.ndarray]:
    """Held-out sets from the validation shard, by whole documents in their order: each document goes to whichever of
    selection / audit holds fewer tokens until both hold ``eval_tokens``; the following documents make ``test``."""
    starts = np.flatnonzero(np.asarray(val) == EOT)
    if len(starts) == 0 or starts[0] != 0:
        starts = np.concatenate([[0], starts])
    ends = np.append(starts[1:], len(val))
    parts: dict[str, list[tuple[int, int]]] = {"selection": [], "audit": [], "test": []}
    totals = {k: 0 for k in parts}
    for a, b in zip(starts.tolist(), ends.tolist()):
        if totals["selection"] < eval_tokens or totals["audit"] < eval_tokens:
            k = "selection" if totals["selection"] <= totals["audit"] else "audit"
            if totals[k] >= eval_tokens:
                k = "audit" if k == "selection" else "selection"
        elif totals["test"] < eval_tokens:
            k = "test"
        else:
            break
        parts[k].append((a, b))
        totals[k] += b - a
    if min(totals.values()) < eval_tokens:
        raise RuntimeError(f"the validation shard is too small for three sets of {eval_tokens} tokens")
    return {k: np.concatenate([np.asarray(val[a:b], dtype=np.int64) for a, b in v]) for k, v in parts.items()}


def _prepare_shards(cfg: DataConfig, tok_path: Path, verbose: bool) -> "Corpus":
    cdir = _cache_dir(cfg)
    manifest_path = cdir / "manifest.json"
    files = fetch_shards(cfg)
    if not manifest_path.exists():
        t0 = time.time()
        streams = shard_eval_streams(shard_tokens(files["validation"][0]), int(cfg.eval_tokens))
        cdir.mkdir(parents=True, exist_ok=True)
        for name, arr in streams.items():
            np.save(cdir / f"{name}_stream.npy", arr.astype(np.int32))
        blocks = MappedBlocks(files["train"], cfg.context)
        manifest: dict[str, Any] = {
            "pipeline_version": PIPELINE_VERSION,
            "dataset": cfg.dataset,
            "pipeline": "shards",
            "shard_repo": cfg.shard_repo,
            "dataset_revision": cfg.dataset_revision,
            "tokenizer_revision": cfg.tokenizer_revision,
            "tokenizer_sha256": sha256_file(tok_path),
            "context": cfg.context,
            "train_files": [p.name for p in files["train"]],
            "validation_file": files["validation"][0].name,
            "source_sha256": {p.name: sha256_file(p) for ps in files.values() for p in ps},
            "train_blocks": blocks.shape[0],
            "train_tokens": blocks.shape[0] * cfg.context,
            "eval_tokens": {k: int(len(v)) for k, v in streams.items()},
        }
        manifest["fingerprint"] = sha256_json({k: v for k, v in manifest.items() if k != "fingerprint"})
        manifest["build_seconds"] = round(time.time() - t0, 1)
        write_json(manifest_path, manifest)
        if verbose:
            print(f"[data] built {cdir} in {manifest['build_seconds']}s")
    m = read_json(manifest_path)
    if [p.name for p in files["train"]] != m["train_files"] or m["dataset_revision"] != cfg.dataset_revision:
        raise RuntimeError(f"cached data at {cdir} does not match the config; delete it to rebuild")
    evals = {name: stream_to_evalset(name, np.load(cdir / f"{name}_stream.npy").astype(np.int64), cfg.context)
             for name in ("selection", "audit", "test")}
    evals["validation"] = evals["selection"]
    return Corpus(MappedBlocks(files["train"], cfg.context), evals, m, str(tok_path))


@lru_cache(maxsize=4)
def load_tokenizer(path: str) -> Any:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    # Sanity: GPT-2 byte-level BPE, no special tokens added when encoding.
    ids = tok.encode("Hello world").ids
    if ids != [15496, 995] or tok.get_vocab_size() != 50257:
        raise RuntimeError("tokenizer.json is not the GPT-2 tokenizer")
    return tok


def read_rows(paths: list[Path]) -> list[str]:
    import pyarrow.parquet as pq

    rows: list[str] = []
    for p in paths:
        rows.extend(pq.read_table(p, columns=["text"]).column("text").to_pylist())
    return rows


def encode_rows(tok: Any, rows: list[str], truncate: int | None = None, chunk: int = 20000) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for i in range(0, len(rows), chunk):
        for enc in tok.encode_batch(rows[i : i + chunk]):
            ids = enc.ids if truncate is None else enc.ids[:truncate]
            out.append(np.asarray(ids, dtype=np.uint16))
    return out


# --------------------------------------------------------------------------- articles


@dataclass
class Article:
    title: str
    start: int  # row index (inclusive)
    end: int  # row index (exclusive)


def segment_articles(rows: list[str]) -> list[Article]:
    """Split WikiText rows into articles at top-level ``= Title =`` headings.

    Rows before the first title (WikiText starts with an empty row) are attached
    to the first article so that no text is lost.
    """
    starts = [(i, m.group(1)) for i, r in enumerate(rows) if (m := _TITLE_RE.match(r.rstrip("\n")))]
    if not starts:
        return [Article("<all>", 0, len(rows))]
    arts = []
    for j, (i, title) in enumerate(starts):
        s = 0 if j == 0 else i
        e = starts[j + 1][0] if j + 1 < len(starts) else len(rows)
        arts.append(Article(title.strip(), s, e))
    return arts


def split_validation_articles(
    titles: list[str], token_counts: list[int], salt: str
) -> list[str]:
    """Deterministic, token-balanced, disjoint selection/audit assignment.

    Articles are ordered by SHA-256(salt|title|occurrence) and greedily assigned to
    whichever set currently holds fewer tokens (ties -> selection). The result
    depends only on the article texts' titles, token counts and the salt.
    """
    seen: dict[str, int] = {}
    keys = []
    for t in titles:
        k = seen.get(t, 0)
        seen[t] = k + 1
        keys.append(sha256_text(f"{salt}|{t}|{k}"))
    order = sorted(range(len(titles)), key=lambda i: keys[i])
    assign = [""] * len(titles)
    totals = {"selection": 0, "audit": 0}
    for i in order:
        target = "selection" if totals["selection"] <= totals["audit"] else "audit"
        assign[i] = target
        totals[target] += token_counts[i]
    return assign


# --------------------------------------------------------------------------- containers


@dataclass
class EvalSet:
    name: str
    blocks: torch.Tensor  # (N, context) int64
    tail: torch.Tensor | None  # (1, L) int64 with 2 <= L < context, or None

    @property
    def n_predicted(self) -> int:
        n = self.blocks.shape[0] * max(self.blocks.shape[1] - 1, 0)
        if self.tail is not None:
            n += self.tail.shape[1] - 1
        return int(n)

    @property
    def n_tokens(self) -> int:
        n = self.blocks.numel()
        return int(n + (0 if self.tail is None else self.tail.numel()))

    def to(self, device: torch.device | str) -> "EvalSet":
        return EvalSet(
            self.name,
            self.blocks.to(device),
            None if self.tail is None else self.tail.to(device),
        )


def stream_to_evalset(name: str, stream: np.ndarray, context: int, keep_tail: bool = True) -> EvalSet:
    n_full = len(stream) // context
    blocks = torch.from_numpy(stream[: n_full * context].astype(np.int64)).view(n_full, context)
    tail = None
    rem = stream[n_full * context :]
    if keep_tail and len(rem) >= 2:
        tail = torch.from_numpy(rem.astype(np.int64)).view(1, -1)
    return EvalSet(name, blocks, tail)


@dataclass
class Corpus:
    train_blocks: Any  # (N, context) int32 CPU tensor, or MappedBlocks (Part 4's shards)
    evals: dict[str, EvalSet]
    manifest: dict[str, Any]
    tokenizer_path: str

    @property
    def context(self) -> int:
        return int(self.train_blocks.shape[1])

    def decode(self, ids: Any) -> str:
        tok = load_tokenizer(self.tokenizer_path)
        return tok.decode([int(i) for i in ids])

    def train_batch(self, indices: np.ndarray, device: torch.device | str) -> torch.Tensor:
        idx = torch.from_numpy(np.asarray(indices, dtype=np.int64))
        return self.train_blocks.index_select(0, idx).to(device=device, dtype=torch.long, non_blocking=True)


# --------------------------------------------------------------------------- build / cache


def _cache_dir(cfg: DataConfig) -> Path:
    """Cache key covers every setting that changes the processed data (incl. split salt, revisions)."""
    extra = ({"repo": cfg.shard_repo, "shards": cfg.train_shards, "eval_tokens": cfg.eval_tokens}
             if cfg.pipeline == "shards" else {})  # Part 4 only: every earlier cache keeps its key
    key = sha256_json({"salt": cfg.split_salt, "data_rev": cfg.dataset_revision, "tok_rev": cfg.tokenizer_revision, **extra})[:10]
    return Path(cfg.cache_dir) / "processed" / f"{cfg.dataset}__{cfg.pipeline}__ctx{cfg.context}__{PIPELINE_VERSION}__{key}"


def prepare_corpus(cfg: DataConfig, verbose: bool = True) -> Corpus:
    """Download (pinned), tokenize, split and cache. Idempotent."""
    if cfg.pipeline == "shards":  # Part 4
        return _prepare_shards(cfg, fetch_tokenizer(cfg), verbose)
    cdir = _cache_dir(cfg)
    manifest_path = cdir / "manifest.json"
    tok_path = fetch_tokenizer(cfg)
    if manifest_path.exists():
        m = read_json(manifest_path)
        if (m["dataset_revision"], m["tokenizer_revision"]) != (cfg.dataset_revision, cfg.tokenizer_revision) or (
            m["pipeline"] == "articles" and m["validation_split"]["salt"] != cfg.split_salt
        ):
            raise RuntimeError(f"cached data at {cdir} does not match the config; delete it to rebuild")
        return _load_cached(cdir, str(tok_path))

    t0 = time.time()
    files = fetch_wikitext(cfg)
    tok = load_tokenizer(str(tok_path))
    cdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "dataset": cfg.dataset,
        "dataset_revision": cfg.dataset_revision,
        "tokenizer_revision": cfg.tokenizer_revision,
        "tokenizer_sha256": sha256_file(tok_path),
        "pipeline": cfg.pipeline,
        "context": cfg.context,
        "source_sha256": {s: [sha256_file(p) for p in ps] for s, ps in files.items()},
        "splits": {},
    }
    rows = {s: read_rows(ps) for s, ps in files.items()}

    if cfg.pipeline == "nino":
        arrays = _build_nino(cfg, tok, rows, manifest)
    elif cfg.pipeline == "articles":
        arrays = _build_articles(cfg, tok, rows, manifest)
    else:
        raise ValueError(f"unknown pipeline {cfg.pipeline}")

    for name, arr in arrays.items():
        np.save(cdir / f"{name}.npy", arr)
    manifest["fingerprint"] = sha256_json({k: v for k, v in manifest.items() if k != "fingerprint"})
    manifest["build_seconds"] = round(time.time() - t0, 1)
    write_json(manifest_path, manifest)
    if verbose:
        print(f"[data] built {cdir} in {manifest['build_seconds']}s")
    return _load_cached(cdir, str(tok_path))


def _build_articles(cfg: DataConfig, tok: Any, rows: dict[str, list[str]], manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    enc = {s: encode_rows(tok, r) for s, r in rows.items()}
    concat = {s: (np.concatenate(e) if e else np.zeros(0, np.uint16)) for s, e in enc.items()}

    n_train = len(concat["train"]) // cfg.context
    arrays["train_blocks"] = concat["train"][: n_train * cfg.context].reshape(n_train, cfg.context)
    manifest["splits"]["train"] = {
        "rows": len(rows["train"]),
        "tokens": int(len(concat["train"])),
        "blocks": n_train,
        "dropped_tail_tokens": int(len(concat["train"]) - n_train * cfg.context),
        "articles": len(segment_articles(rows["train"])),
    }

    # validation -> selection / audit by article
    arts = segment_articles(rows["validation"])
    art_tokens = [int(sum(len(enc["validation"][i]) for i in range(a.start, a.end))) for a in arts]
    assign = split_validation_articles([a.title for a in arts], art_tokens, cfg.split_salt)
    for set_name in ("selection", "audit"):
        parts = [
            enc["validation"][i]
            for a, s in zip(arts, assign)
            if s == set_name
            for i in range(a.start, a.end)
        ]
        arrays[f"{set_name}_stream"] = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    arrays["validation_stream"] = concat["validation"]
    arrays["test_stream"] = concat["test"]
    manifest["validation_split"] = {
        "salt": cfg.split_salt,
        "articles": [
            {"title": a.title, "rows": [a.start, a.end], "tokens": t, "set": s}
            for a, t, s in zip(arts, art_tokens, assign)
        ],
        "selection_tokens": int(len(arrays["selection_stream"])),
        "audit_tokens": int(len(arrays["audit_stream"])),
        "selection_articles": assign.count("selection"),
        "audit_articles": assign.count("audit"),
    }
    for s in ("validation", "test"):
        manifest["splits"][s] = {
            "rows": len(rows[s]),
            "tokens": int(len(concat[s])),
            "articles": len(segment_articles(rows[s])),
        }
    return arrays


def _build_nino(cfg: DataConfig, tok: Any, rows: dict[str, list[str]], manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for split, split_rows in rows.items():
        enc = encode_rows(tok, split_rows, truncate=1024)
        blocks = []
        dropped = 0
        for g in range(0, len(enc), 1000):  # HF Dataset.map(batched=True) default batch_size
            group = enc[g : g + 1000]
            cat = np.concatenate(group) if group else np.zeros(0, np.uint16)
            n = len(cat) // cfg.context
            dropped += len(cat) - n * cfg.context
            if n:
                blocks.append(cat[: n * cfg.context].reshape(n, cfg.context))
        arr = np.concatenate(blocks) if blocks else np.zeros((0, cfg.context), np.uint16)
        arrays[f"{split}_blocks"] = arr
        manifest["splits"][split] = {
            "rows": len(split_rows),
            "tokens_after_truncation": int(sum(len(e) for e in enc)),
            "blocks": int(arr.shape[0]),
            "dropped_tokens": int(dropped),
        }
    return arrays


def _load_cached(cdir: Path, tok_path: str) -> Corpus:
    manifest = read_json(cdir / "manifest.json")
    ctx = int(manifest["context"])
    evals: dict[str, EvalSet] = {}
    if manifest["pipeline"] == "articles":
        train = np.load(cdir / "train_blocks.npy")
        for name in ("selection", "audit", "validation", "test"):
            evals[name] = stream_to_evalset(name, np.load(cdir / f"{name}_stream.npy"), ctx)
    else:
        train = np.load(cdir / "train_blocks.npy")
        for name in ("validation", "test"):
            arr = np.load(cdir / f"{name}_blocks.npy").astype(np.int64)
            evals[name] = EvalSet(name, torch.from_numpy(arr), None)
    train_t = torch.from_numpy(train.astype(np.int32))
    return Corpus(train_t, evals, manifest, tok_path)


# --------------------------------------------------------------------------- samplers


class BatchSampler:
    """Pure-function minibatch schedule: ``indices(step)`` depends only on (seed, step)."""

    def __init__(self, n_blocks: int, batch_size: int, seed: int, mode: str = "continuous"):
        if n_blocks < 1:
            raise ValueError("empty training set")
        self.n = int(n_blocks)
        self.b = int(batch_size)
        self.seed = int(seed)
        self.mode = mode
        self._perms: dict[int, np.ndarray] = {}

    def _perm(self, epoch: int) -> np.ndarray:
        p = self._perms.get(epoch)
        if p is None:
            p = np_rng(self.seed, "data-order", epoch).permutation(self.n)
            if len(self._perms) > 8:
                self._perms.pop(next(iter(self._perms)))
            self._perms[epoch] = p
        return p

    @property
    def steps_per_epoch(self) -> int:
        return -(-self.n // self.b) if self.mode == "epoch" else self.n / self.b  # type: ignore[return-value]

    def indices(self, step: int) -> np.ndarray:
        if self.mode == "epoch":
            spe = -(-self.n // self.b)
            epoch, j = divmod(step, spe)
            return self._perm(epoch)[j * self.b : min((j + 1) * self.b, self.n)]
        if self.mode != "continuous":
            raise ValueError(f"unknown sampler mode {self.mode}")
        start = step * self.b
        out = np.empty(self.b, dtype=np.int64)
        filled = 0
        while filled < self.b:
            epoch, offset = divmod(start + filled, self.n)
            take = min(self.b - filled, self.n - offset)
            out[filled : filled + take] = self._perm(epoch)[offset : offset + take]
            filled += take
        return out

    def epoch_of(self, step: int) -> float:
        return step * self.b / self.n


def probe_indices(n_blocks: int, size: int, *keys: Any) -> np.ndarray:
    """Training blocks for editor probes / gradient control (independent stream)."""
    rng = np_rng("probe", *keys)
    return rng.choice(n_blocks, size=min(size, n_blocks), replace=False)


# --------------------------------------------------------------------------- tiny synthetic corpus (tests)


def synthetic_corpus(vocab: int = 97, context: int = 32, n_train_blocks: int = 256, seed: int = 0) -> Corpus:
    """Learnable toy language (noisy affine recurrences) for fast CPU tests."""
    rng = np.random.default_rng(seed)

    def make(n_tokens: int, salt: int) -> np.ndarray:
        r = np.random.default_rng(seed * 7919 + salt)
        out = np.empty(n_tokens, dtype=np.int64)
        out[0] = r.integers(vocab)
        a, c = 5, 3
        for i in range(1, n_tokens):
            out[i] = (a * out[i - 1] + c) % vocab if r.random() < 0.8 else r.integers(vocab)
        return out

    train = make(n_train_blocks * context, 1)
    evals = {
        "selection": stream_to_evalset("selection", make(context * 24 + 7, 2), context),
        "audit": stream_to_evalset("audit", make(context * 24 + 5, 3), context),
        "test": stream_to_evalset("test", make(context * 24, 4), context),
    }
    evals["validation"] = evals["selection"]
    del rng
    return Corpus(
        torch.from_numpy(train.reshape(n_train_blocks, context).astype(np.int32)),
        evals,
        {"pipeline": "synthetic", "context": context, "fingerprint": f"synthetic-{seed}"},
        "",
    )
