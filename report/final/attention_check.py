"""Previous-token attention of every head at the end of Part 3 (seeds 6-8), for plain AdamW, the jump rule and Claude.

    .venv/bin/python report/final/attention_check.py      # from the repository root; CPU, a few seconds

Same measure as the editor's activation_stats tool: for each head, the attention probability on the previous token,
averaged over positions and sequences. Every model sees the same 32 audit-set sequences. Writes attention_check.json.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tawsp.config import Config  # noqa: E402
from tawsp.data import prepare_corpus  # noqa: E402
from tawsp.model import build_model  # noqa: E402

out = {}
corpus = None
for cond in ("adamw", "rule_steer", "claude_steer"):
    for seed in (6, 7, 8):
        run = ROOT / "runs" / "wt2_part3" / cond / f"seed_{seed}"
        cfg = Config.load(ROOT / "configs" / "wt2_part3.json")  # same data and model for every condition
        if corpus is None:
            corpus = prepare_corpus(cfg.data, verbose=False)
            audit = corpus.evals["audit"].blocks[:32]
        model = build_model(cfg.model, seed)
        model.load_state_dict(torch.load(run / "final_model.pt", map_location="cpu"))
        model.eval()
        with torch.no_grad():
            _, cache = model.forward_with_cache(audit)
        heads = {}
        for i in range(cfg.model.n_layer):
            att = cache[f"L{i}.attn_probs"].float()  # B, H, T, T
            T = att.shape[-1]
            idx = torch.arange(T)
            prev = att[..., idx[1:], idx[:-1]].mean(dim=(0, 2))  # H
            for h in range(att.shape[1]):
                heads[f"L{i}h{h}"] = round(float(prev[h]), 4)
        best = max(heads, key=heads.get)
        out.setdefault(cond, {})[seed] = {"heads": heads, "best_head": best, "best": heads[best]}
        print(f"{cond:<13} seed {seed}: best previous-token head {best} = {heads[best]:.3f}")

(Path(__file__).with_name("attention_check.json")).write_text(json.dumps(out, indent=1))
