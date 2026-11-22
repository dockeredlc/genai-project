"""Learning-rate decision before freezing: is 1.6e-3 still the best rate once 3.2e-3 is tested?

Merges the pilot lr reports (runs/wt2_main/pilot/lr_report*.json, AdamW on pilot seeds 101-103, final
selection-set NLL; the audit set never chooses settings), prints the table, compares the two largest rates
seed by seed, and writes runs/wt2_main/pilot/lr_decision.json. The rule is the pilot's: lowest mean final
selection NLL. It only reports; changing optim.lr in configs/wt2_main.json is the team's call.

    .venv/bin/python scripts/lr_decision.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "runs" / "wt2_main" / "pilot"
CURRENT = 1.6e-3
CANDIDATE = 3.2e-3


def main() -> int:
    rows: dict[tuple[float, int], dict] = {}
    sources = sorted(PILOT.glob("lr_report*.json"))
    if not sources:
        print(f"no lr reports under {PILOT}", file=sys.stderr)
        return 1
    for p in sources:
        for r in json.loads(p.read_text()).get("rows", []):
            rows[(float(r["lr"]), int(r["seed"]))] = {**r, "source": p.name}
    lrs = sorted({lr for lr, _ in rows})
    seeds = sorted({s for _, s in rows})
    table = []
    print(f"{'lr':>8}  {'mean sel NLL':>12}  {'sel ppl':>8}  {'sd':>7}  n   per seed (sel ppl)")
    for lr in lrs:
        v = [rows[(lr, s)]["sel_nll"] for s in seeds if (lr, s) in rows]
        finite = [x for x in v if x is not None and math.isfinite(x)]
        mean = sum(finite) / len(finite) if finite and len(finite) == len(v) else float("nan")
        sd = (sum((x - mean) ** 2 for x in finite) / (len(finite) - 1)) ** 0.5 if len(finite) > 1 else float("nan")
        per = "  ".join(f"{s}:{math.exp(rows[(lr, s)]['sel_nll']):.1f}" for s in seeds if (lr, s) in rows)
        table.append({"lr": lr, "mean_sel_nll": mean, "sd": sd, "n": len(v), "diverged": len(v) - len(finite)})
        print(f"{lr:>8.1e}  {mean:>12.4f}  {math.exp(mean) if math.isfinite(mean) else float('nan'):>8.1f}  {sd:>7.4f}  {len(v)}   {per}")
    best = min((r for r in table if math.isfinite(r["mean_sel_nll"])), key=lambda r: r["mean_sel_nll"])
    out = {"table": table, "best_lr": best["lr"], "sources": [p.name for p in sources]}
    if CANDIDATE not in lrs:
        print("\n3.2e-3 has not been run yet: .venv/bin/tawsp pilot-lr --config configs/pilot_v1.json "
              "--set train.eval_every=250 --lrs 3.2e-3 --report-name lr_report_3.2e-3")
        return 2
    paired = [rows[(CANDIDATE, s)]["sel_nll"] - rows[(CURRENT, s)]["sel_nll"]
              for s in seeds if (CANDIDATE, s) in rows and (CURRENT, s) in rows]
    better = sum(d < 0 for d in paired if math.isfinite(d))
    out["paired_candidate_minus_current"] = paired
    print(f"\n{CANDIDATE:g} - {CURRENT:g}, final selection NLL per seed: " + ", ".join(f"{d:+.4f}" for d in paired)
          + f"  ({better}/{len(paired)} seeds better at {CANDIDATE:g})")
    # Noise check (reported next to the rule, never replacing it): is the mean paired difference larger than its noise?
    sd_of = lambda lr: next((r["sd"] for r in table if abs(r["lr"] - lr) < 1e-12), float("nan"))  # noqa: E731
    fin = [d for d in paired if math.isfinite(d)]
    if len(fin) > 1:
        mean_d = sum(fin) / len(fin)
        se = (sum((d - mean_d) ** 2 for d in fin) / (len(fin) - 1)) ** 0.5 / math.sqrt(len(fin))
        tie = abs(mean_d) < 2 * se
        out["noise_check"] = {"mean_difference": mean_d, "standard_error": se, "tie_within_noise": tie,
                              "seed_sd_candidate": sd_of(CANDIDATE), "seed_sd_current": sd_of(CURRENT)}
        print(f"noise check: mean difference {mean_d:+.4f} nats, standard error {se:.4f}: "
              + ("a tie within noise" if tie else "larger than the noise")
              + f"; spread across seeds (sd) {sd_of(CANDIDATE):.4f} at {CANDIDATE:g} vs {sd_of(CURRENT):.4f} at {CURRENT:g}")
        if tie:
            out["noise_note"] = (f"The rule's pick differs from {CURRENT:g} by less than the noise; keeping {CURRENT:g} is defensible "
                                 "if the team records why (the protocol notes).")
            print("note: " + out["noise_note"])
    if best["lr"] == CURRENT:
        out["recommendation"] = f"keep lr {CURRENT:g}: it beats {CANDIDATE:g}, so the best rate is now inside the grid."
    elif best["lr"] == CANDIDATE:
        out["recommendation"] = (
            f"{CANDIDATE:g} is better and is the new grid edge. Before freezing: set optim.lr={CANDIDATE:g} in "
            "configs/wt2_main.json, test 6.4e-3 the same way, and repeat the lr control of the jump result at the "
            "chosen rate (scripts/jump_checks.sh stage 3 with --lr set to it).")
    else:
        out["recommendation"] = f"the best mean is at {best['lr']:g}; review before freezing."
    print("\nrecommendation: " + out["recommendation"])
    (PILOT / "lr_decision.json").write_text(json.dumps(out, indent=2))
    print(f"written: {PILOT / 'lr_decision.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
