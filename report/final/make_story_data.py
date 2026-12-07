"""Data for the report's "story in diagrams" appendix: writes report/final/story_data.tex (TeX macros).

    .venv/bin/python report/final/make_story_data.py      # from anywhere; CPU, under a minute

Sources (all run files, nothing re-trained):
- pilot twin curves: runs/wt2_main/pilot/jump_rank2.json (gradient step, 2 matrices, rank 2, 3% of each matrix),
  jump_fullrank.json (jump on 2 matrices, full rank, 30%) and jump_fullrank_all18.json (jump on all 18, 10%);
  seeds 101-103, edit at update 1,000; gain = twin's audit NLL minus the edited run's, in 1e-3 nats;
- averaging: report/final/averaging_check.json (test seeds 1-5, final weights moved 25% back toward update 1,500);
- Part 3 and Part 4 gaps to plain AdamW (% ahead, as on the poster): report/poster/source/keynote_data.json;
- attention maps: the final models of Part 3 seed 6 (plain AdamW, jump rule, Claude), on one window of audit text.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tawsp.config import Config  # noqa: E402
from tawsp.data import fetch_tokenizer, load_tokenizer, prepare_corpus  # noqa: E402
from tawsp.model import build_model  # noqa: E402

out = []


def macro(name, body):
    out.append(f"\\def\\{name}{{{body}}}")


def coords(pairs, nd=3):
    return " ".join(f"({x:g},{y:.{nd}f})" for x, y in pairs)


# ---------------------------------------------------------------- pilot twin curves
H = ["0", "10", "25", "50", "100", "250"]


def pilot(f, fam, rho, frac):
    d = json.loads((ROOT / "runs/wt2_main/pilot" / f"{f}.json").read_text())
    rs = [r for r in d["records"] if r["family"] == fam and abs(r["rho"] - rho) < 1e-9 and abs(r["fraction"] - frac) < 1e-9]
    assert len(rs) == 3, (f, len(rs))
    rows = []
    for h in H:
        g = [-r["delta"][h] * 1000 for r in rs]
        rows.append((int(h), st.mean(g), min(g), max(g)))
    return rows


for name, args in (("Grad", ("jump_rank2", "gradient", 0.03, 1.0)), ("JumpTwo", ("jump_fullrank", "trajectory", 0.3, 1.0)),
                   ("JumpAll", ("jump_fullrank_all18", "trajectory", 0.1, 1.0))):
    rows = pilot(*args)
    macro(f"st{name}", coords([(u, m) for u, m, _, _ in rows]))
    macro(f"st{name}Lo", coords([(u, lo) for u, _, lo, _ in rows]))
    macro(f"st{name}Hi", coords([(u, hi) for u, _, _, hi in rows]))
    macro(f"st{name}Start", f"{rows[0][1]:.1f}")
    macro(f"st{name}End", f"{rows[-1][1]:.2f}")

# ---------------------------------------------------------------- averaging, per test seed
avg = json.loads((HERE / "averaging_check.json").read_text())
pts = []
for seed, r in sorted(avg["seeds"].items(), key=lambda kv: int(kv[0])):
    import math
    pts.append((int(seed), math.exp(r["audit_nll"]), math.exp(r["averaged_audit_nll"]), 100 * r["rel_ppl_gain"]))
macro("stAvgRows", ", ".join(f"{s}/{a:.2f}/{b:.2f}/{g:.2f}" for s, a, b, g in pts))
macro("stAvgMean", f"{100 * avg['mean_rel_ppl_gain']:.2f}")
macro("stAvgMin", f"{min(p[3] for p in pts):.1f}")
macro("stAvgMax", f"{max(p[3] for p in pts):.1f}")

# ---------------------------------------------------------------- gaps to plain AdamW (% ahead)
kd = json.loads((ROOT / "report/poster/source/keynote_data.json").read_text())
# keynote_data stores plain/run - 1 (in %); the report's convention is 1 - run/plain ("% lower perplexity")
low = lambda pairs, clip=None: [(x, max(100 * (1 - 1 / (1 + y / 100)), clip) if clip is not None else 100 * (1 - 1 / (1 + y / 100)))
                                for x, y in pairs]
macro("stThreeClaude", coords(low(kd["claude"]), 2))
macro("stThreeRule", coords(low(kd["rule"]), 2))
macro("stThreeLo", coords(low(kd["lo"]), 2))
macro("stThreeHi", coords(low(kd["hi"]), 2))
macro("stFourLocked", coords(low(kd["p4"]["claude_locked"]), 2))
macro("stFourRedo", coords(low(kd["p4"]["claude_redo"]), 2))
macro("stFourRule", coords(low(kd["p4"]["rule"], -16.0), 2))  # the rule's spikes are clipped at -16%
for k, key in (("ThreeClaudeEnd", kd["claude"]), ("ThreeRuleEnd", kd["rule"]), ("FourLockedEnd", kd["p4"]["claude_locked"]),
               ("FourRedoEnd", kd["p4"]["claude_redo"]), ("FourRuleEnd", kd["p4"]["rule"])):
    macro("st" + k, f"{low(key)[-1][1]:+.1f}".replace("-", "$-$"))

# ---------------------------------------------------------------- attention maps (Part 3, seed 6, final models)
cfg = Config.load(ROOT / "configs" / "wt2_part3.json")
corpus = prepare_corpus(cfg.data, verbose=False)
tok = load_tokenizer(str(fetch_tokenizer(cfg.data)))
blocks = corpus.evals["audit"].blocks[:32]
N = 14
word = re.compile(r"^[A-Za-z]+$")
window = None
for b in range(blocks.shape[0]):
    ids = blocks[b].tolist()
    texts = [tok.decode([i]) for i in ids]
    for s in range(1, len(ids) - N):
        ws = [t.strip() for t in texts[s:s + N]]
        if all(word.match(w) for w in ws) and all(t.startswith(" ") for t in texts[s:s + N]):
            window = (b, s, ws)
            break
    if window:
        break
assert window, "no clean window of words found"
b, s, words = window
ctx = blocks[b:b + 1, : s + N + 1]  # the real context up to the window, so positions and history are as in training
heads = {"Plain": ("adamw", 2, 3), "Rule": ("rule_steer", 2, 3), "Claude": ("claude_steer", 0, 1)}
for key, (cond, layer, head) in heads.items():
    model = build_model(cfg.model, 6)
    model.load_state_dict(torch.load(ROOT / "runs/wt2_part3" / cond / "seed_6/final_model.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        _, cache = model.forward_with_cache(ctx)
    att = cache[f"L{layer}.attn_probs"][0, head].float()
    sub = att[s:s + N, s:s + N]
    pts = []
    for i in range(N):  # one row per query word, top to bottom; x (the key word) varies fastest
        for j in range(N):
            pts.append(f"({j},{N - 1 - i}) [{float(sub[i, j]) if j <= i else 0.0:.4f}]")
    macro(f"stAttn{key}", " ".join(pts))
    prev = float(torch.stack([att[s + i, s + i - 1] for i in range(1, N)]).mean())
    macro(f"stAttn{key}Prev", f"{prev:.2f}")
    macro(f"stAttn{key}Name", f"layer {layer}, head {head}")
esc = lambda w: w.replace("&", r"\&").replace("%", r"\%").replace("$", r"\$").replace("#", r"\#").replace("_", r"\_")
macro("stAttnN", str(N))
macro("stAttnTicks", ",".join(esc(w) for w in words))
macro("stAttnTicksRev", ",".join(esc(w) for w in reversed(words)))

(HERE / "story_data.tex").write_text("% generated by make_story_data.py; do not edit by hand\n" + "\n".join(out) + "\n")
print("wrote story_data.tex; attention window:", " ".join(words))
