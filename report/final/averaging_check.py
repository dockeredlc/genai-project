"""End-of-training weight averaging for Part 1 (seeds 1-5): move the final AdamW weights 25% of the way back toward
the update-1,500 checkpoint and score the audit set. Reproduces the post-hoc number in the summary.

    .venv/bin/python report/final/averaging_check.py      # from the repository root; CPU, about a minute

Writes averaging_check.json (per-seed audit NLL before and after, and the relative perplexity gain).
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tawsp.config import Config  # noqa: E402
from tawsp.data import prepare_corpus  # noqa: E402
from tawsp.evaluate import evaluate  # noqa: E402
from tawsp.model import build_model  # noqa: E402

ALPHA = 0.25  # picked on practice seeds before this was run on seeds 1-5
cfg = Config.load(ROOT / "configs" / "wt2_main.json")
corpus = prepare_corpus(cfg.data, verbose=False)
audit = corpus.evals["audit"]
out = {"alpha": ALPHA, "seeds": {}}
for seed in (1, 2, 3, 4, 5):
    run = ROOT / "runs" / "wt2_main" / "adamw" / f"seed_{seed}"
    model = build_model(cfg.model, seed)
    w_end = torch.load(run / "final_model.pt", map_location="cpu")
    model.load_state_dict(w_end)
    base = evaluate(model, audit, cfg.train.eval_batch_size, "cpu")["nll"]
    snap = torch.load(run / "snapshots" / "step_1500.pt", map_location="cpu", weights_only=False)
    w_1500 = snap["state"]["model"]
    model.load_state_dict({k: (v - ALPHA * (v - w_1500[k]) if v.is_floating_point() else v) for k, v in w_end.items()})
    avg = evaluate(model, audit, cfg.train.eval_batch_size, "cpu")["nll"]
    gain = 1 - math.exp(avg - base)
    out["seeds"][seed] = {"audit_nll": base, "averaged_audit_nll": avg, "rel_ppl_gain": gain}
    print(f"seed {seed}: {100 * gain:+.2f}%")
g = [v["rel_ppl_gain"] for v in out["seeds"].values()]
out["mean_rel_ppl_gain"] = sum(g) / len(g)
print(f"mean {100 * out['mean_rel_ppl_gain']:+.2f}%")
(Path(__file__).with_name("averaging_check.json")).write_text(json.dumps(out, indent=1))
