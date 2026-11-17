"""Secondary diagnostics (proposal Sec. 2): fixed-prompt generations and repetition rates.

These complement, and never replace, held-out likelihood. Every final model is
decoded from the same WikiText-style prompts, greedily and with seeded sampling.
For each continuation we report rep-n (fraction of repeated n-grams) and
distinct-n. Greedy decoding exposes degenerate loops, which a lower NLL does not
rule out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config
from .data import load_tokenizer, prepare_corpus
from .model import GPT, build_model
from .utils import derive_seed, read_json, resolve_device, write_json

# Prompts come from the TRAINING split or are generic phrases; nothing from validation/test.
PROMPTS = [
    " = Valkyria Chronicles III = \n Senjō no Valkyria 3 : Unrecorded Chronicles",
    " The game began development in",
    " In 1945 , the",
    " The song was written by",
    " He was born in",
]


@torch.no_grad()
def generate(
    model: GPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: torch.device | str,
    temperature: float = 0.0,
    top_k: int | None = 50,
    seed: int = 0,
) -> list[int]:
    model.eval()
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_ctx = model.cfg.n_positions
    for _ in range(max_new_tokens):
        logits = model(idx[:, -n_ctx:])[:, -1, :].float().cpu()
        if temperature <= 0:
            nxt = int(logits.argmax(-1))
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, -1:]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        idx = torch.cat([idx, torch.tensor([[nxt]], device=device)], dim=1)
    return idx[0, len(prompt_ids):].tolist()


def repetition_stats(ids: list[int], ns: tuple[int, ...] = (1, 2, 3, 4)) -> dict[str, float]:
    out: dict[str, float] = {}
    for n in ns:
        grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
        if not grams:
            continue
        distinct = len(set(grams)) / len(grams)
        out[f"distinct_{n}"] = distinct
        out[f"rep_{n}"] = 1.0 - distinct
    return out


def run_generations(
    cfg: Config, study_dir: str | Path, *, device: Any = None, max_new_tokens: int = 64
) -> dict[str, Any]:
    study_dir = Path(study_dir)
    dev = torch.device(device) if device is not None else resolve_device(cfg.train.device)
    corpus = prepare_corpus(cfg.data, verbose=False)
    tok = load_tokenizer(corpus.tokenizer_path)
    model: GPT = build_model(cfg.model, 0).to(dev)
    rows = []
    for summ_path in sorted(study_dir.glob("*/seed_*/summary.json")):
        mpath = summ_path.parent / "final_model.pt"
        if not mpath.exists():
            continue
        s = read_json(summ_path)
        model.load_state_dict(torch.load(mpath, map_location="cpu"))
        for k, prompt in enumerate(PROMPTS):
            pids = tok.encode(prompt).ids
            for mode, temp in (("greedy", 0.0), ("sampled", 1.0)):
                ids = generate(model, pids, max_new_tokens, dev, temperature=temp, seed=derive_seed(s["seed"], "gen", k))
                rows.append(
                    {
                        "condition": s["condition"],
                        "seed": s["seed"],
                        "prompt": k,
                        "mode": mode,
                        "text": tok.decode(ids),
                        **repetition_stats(ids),
                    }
                )
    summary: dict[str, Any] = {}
    for cond in sorted({r["condition"] for r in rows}):
        for mode in ("greedy", "sampled"):
            rs = [r for r in rows if r["condition"] == cond and r["mode"] == mode]
            summary.setdefault(cond, {})[mode] = {
                k: float(np.mean([r[k] for r in rs if k in r])) for k in ("rep_2", "rep_3", "rep_4", "distinct_1")
            }
    out = {"prompts": PROMPTS, "max_new_tokens": max_new_tokens, "summary": summary, "rows": rows}
    write_json(study_dir / "generations.json", out)
    return out
