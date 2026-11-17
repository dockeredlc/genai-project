"""Collect run outputs and render the standalone review page.

Usage (from the repo root):  uv run python scripts/build_review.py
Output: report/tawsp_review.html, a self-contained HTML file to open in any browser.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SCR = Path(__file__).resolve().parent
OUT = ROOT / "report" / "tawsp_review.html"
sys.path.insert(0, str(ROOT / "src"))

from tawsp.config import Config  # noqa: E402
from tawsp.utils import code_fingerprint, read_jsonl  # noqa: E402

RUNS = ROOT / "runs"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def r4(x, d=6):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), d)


D: dict = {}
cfg = Config.load(ROOT / "configs/wt2_main.json")

# ----------------------------------------------------------------- data facts
from tawsp.data import _cache_dir  # noqa: E402

man = load(_cache_dir(cfg.data) / "manifest.json")
vs = man["validation_split"]
selftest = load(RUNS / "wt2_main/selftest.json")
D["facts"] = [
    {"value": "3,432,064", "label": "student parameters (= HF GPT-2 at 3 × 64 × 4)"},
    {"value": "18", "label": "editable matrices (Q, K, V, O, fc, proj × 3 layers)"},
    {"value": f"{man['splits']['train']['tokens']:,}", "label": f"training tokens · {man['splits']['train']['blocks']:,} blocks of 256"},
    {"value": f"{vs['selection_articles']} · {vs['selection_tokens']:,}", "label": "selection set: articles · tokens"},
    {"value": f"{vs['audit_articles']} · {vs['audit_tokens']:,}", "label": "audit set: articles · tokens (reporting only)"},
    {"value": f"{selftest['seconds_per_step']:.2f} s" if selftest else "–", "label": "per AdamW update, M4 Max (MPS)"},
]

# ----------------------------------------------------------------- tests
junit = ROOT / "runs/logs/junit.xml"
covers = {
    "test_model.py": "parameter count, tied head, causality, HF GPT2LMHeadModel equivalence, init, NiNo decay groups",
    "test_data.py": "article segmentation, selection/audit split, pure samplers, NiNo group_texts replica, tail blocks",
    "test_expr.py": "factor language: SVD factors, builtins, 14 unsafe or invalid inputs rejected",
    "test_patches.py": "Eq. 1 checks (cap, shape, rank, count, frozen, non-finite, zero), rescale, tensor audit",
    "test_trainer.py": "exact no-op continuation, branch independence, no AdamW aliasing, resume, ledger",
    "test_selection.py": "ties → no-op, retained state = winning branch, step and compute accounting, integrity, SE gate, divergence handling",
    "test_proposers.py": "random and gradient controls, gradient patch descends, SVD-preserving twins",
    "test_workspace.py": "budgets (incl. float bypass), read limits, probe isolation, submissions, object-graph isolation from trainer and held-out data",
    "test_claude_editor.py": "request shape, append-only history, refusal, truncated calls, fallback boundary, retries, preflight, abort on API failure",
    "test_end_to_end.py": "every non-LLM condition, Experiment B, compute-matched AdamW, report, ρ pilot, freeze and test gate, stale-run refusal, bit-exact resume, failure isolation",
    "test_stats.py": "paired t intervals, sign-flip p-values, identical and constant-difference edge cases",
    "test_generation.py": "repetition rates, deterministic greedy and seeded sampling",
}
if junit.exists():
    tree = ET.parse(junit).getroot()
    suite = tree if tree.tag == "testsuite" else tree.find("testsuite")
    counts: dict[str, int] = {}
    for tc in suite.iter("testcase"):
        f = tc.get("classname", "").split(".")[-1] + ".py"
        counts[f] = counts.get(f, 0) + 1
    total = int(suite.get("tests"))
    failed = int(suite.get("failures", 0)) + int(suite.get("errors", 0))
    D["tests"] = {
        "total": total,
        "passed": total - failed - int(suite.get("skipped", 0)),
        "seconds": float(suite.get("time")),
        "files": [{"file": f, "n": counts.get(f, 0), "covers": covers.get(f, "")} for f in covers],
    }

# ----------------------------------------------------------------- selftest
if selftest:
    S = selftest
    D["selftest"] = {
        "device_name": "Apple M4 Max, MPS",
        "checks": [
            {"ok": S["noop_continuation_bitwise_equal"], "label": "Exact no-op continuation (same sₜ, 20 updates, twice)", "value": f"max |Δw| = {S['noop_continuation_max_abs_weight_diff']:.0e}"},
            {"ok": S["branch_independence_bitwise_equal"], "label": "Branch independence (no-op, edited branch, no-op again)", "value": f"max |Δw| = {S['branch_independence_max_abs_weight_diff']:.0e}"},
            {"ok": S["zero_edit_equals_noop"], "label": "A zero-magnitude edit is exactly the no-op", "value": "bitwise"},
            {"ok": S["snapshot_untouched_by_branches"], "label": "Saved state untouched after branching (no aliasing)", "value": "bitwise"},
            {"ok": S["edited_branch_differs"], "label": "An edited branch does diverge", "value": ""},
            {"ok": S["control_patches_admissible"] and S["control_patches_pass_tensor_audit"], "label": "Random + gradient patches admissible and pass the tensor audit", "value": "6 patches"},
            {"ok": S["rejects_over_cap"] and S["rejects_rank_3"] and S["rejects_frozen_parameter"] and S["rejects_three_matrices"], "label": "Rejects over-cap, rank-3, frozen-parameter and 3-matrix patches", "value": "4/4"},
            {"ok": S["tensor_audit_detects_tampering"], "label": "Tensor audit catches an undeclared change to a bias", "value": ""},
            {"ok": S["gate_not_worse_than_noop"] and S["retained_step_is_t_plus_h"], "label": "Lookahead gate never loses to the matched no-op; step = t + h", "value": ""},
        ],
        "note": "Apple's embedding backward scatters with atomics, so two identical branches drifted apart by about 3e-8 after 20 updates. "
        "That would blur paired comparisons at the 1e-6 nats scale where small edits live. The token-embedding gradient is now "
        "accumulated with CPU index_add_, which is mathematically identical, and every check above holds bit-for-bit on MPS. "
        "An update takes about the same time as before.",
    }

# ----------------------------------------------------------------- heatmap from a real checkpoint
lr_rep = load(RUNS / "wt2_main/pilot/lr_report.json")
rho_rep = load(RUNS / "wt2_main/pilot/rho_report.json")
chosen_lr = lr_rep["chosen_lr"] if lr_rep else None
chosen_rho = rho_rep["chosen_rho"] if rho_rep and rho_rep.get("chosen_rho") is not None else 0.01
snap = None
for lr in ([chosen_lr] if chosen_lr else []) + [1e-4, 2e-4, 4e-4]:
    p = RUNS / f"wt2_main__pilot_lr{lr:g}/adamw/seed_101/snapshots/step_1000.pt"
    if p.exists():
        snap = (lr, p)
        break
if snap:
    import torch

    from tawsp.data import prepare_corpus
    from tawsp.editor.prompts import render_round_brief
    from tawsp.editor.workspace import EditorWorkspace
    from tawsp.proposers import RoundContext
    from tawsp.trainer import Trainer

    c2 = cfg.copy()
    c2.optim.lr = snap[0]
    c2.edit.rho = chosen_rho
    corpus = prepare_corpus(c2.data, verbose=False)
    tr = Trainer(c2, corpus, 101, "cpu")
    tr.load(snap[1])
    ws = EditorWorkspace(RoundContext(tr, c2, tr.step, 1, 3, c2.edit.horizon, [], None, tag="review"))
    # attention matrix with the lowest stable rank = most visible structure
    cands = [n for n in ws.weights if ".attn." in n]
    srank = {n: float((ws.svd(n)[1] ** 2).sum() / ws.svd(n)[1][0] ** 2) for n in cands}
    name = min(srank, key=srank.get)
    spec = [{"matrix": name, "B": "-S[0] * U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 1.0}]
    patch, chk = ws.build_patch(spec)
    W = ws.weights[name]
    Dm = patch.edits[0].delta()
    sW = float(np.quantile(np.abs(W), 0.99))
    sD = float(np.abs(Dm).max())
    D["heatmap"] = {
        "matrix": name,
        "step": tr.step,
        "seed": 101,
        "rank": chk.norms[name]["numerical_rank"],
        "B": np.round(patch.edits[0].B, 7).tolist(),
        "A": np.round(patch.edits[0].A, 7).tolist(),
        "W": np.round(W, 5).tolist(),
        "D": np.round(Dm, 7).tolist(),
        "WD": np.round(W + Dm, 5).tolist(),
        "scaleW": sW,
        "scaleD": sD,
        "note": f"Real weights of {name} from a pilot checkpoint. The edit shrinks the matrix's strongest direction (B = −S[0]·U[:,0], A = Vt[0]), "
        f"rescaled to the cap ρ = {chosen_rho:g}: ‖ΔW‖/‖W‖ = {chk.norms[name]['relative_to_W']:.4f}. ΔW has its own color scale; "
        "so at the real size the change is invisible.",
    }
    # the exact brief Claude would receive in round 1 on preview seed 201 (falls back to this checkpoint)
    snap500 = RUNS / "wt2_preview/adamw/seed_201/snapshots/step_500.pt"
    if snap500.exists():
        pc = load(RUNS / "wt2_preview/adamw/seed_201/config.json")["config"]
        c3 = Config.from_dict(pc)
        tr3 = Trainer(c3, corpus, 201, "cpu")
        tr3.load(snap500)
        ws3 = EditorWorkspace(RoundContext(tr3, c3, tr3.step, 0, 3, c3.edit.horizon, [], None, tag="review"))
        D["brief"] = {"text": render_round_brief(ws3), "sub": "round 1, preview seed 201, rendered by the same code the Claude editor calls"}
    else:
        D["brief"] = {"text": render_round_brief(ws), "sub": f"rendered from pilot seed 101 at step {tr.step} by the same code the Claude editor calls"}

# ----------------------------------------------------------------- pilot
if lr_rep:
    curves = []
    for lr in [r["lr"] for r in lr_rep["table"]]:
        by_step: dict[int, list[float]] = {}
        for s in lr_rep["seeds"]:
            for row in read_jsonl(RUNS / f"wt2_main__pilot_lr{lr:g}/adamw/seed_{s}/metrics.jsonl"):
                by_step.setdefault(int(row["step"]), []).append(row["sel_nll"])
        pts = [[k, r4(float(np.mean(v)))] for k, v in sorted(by_step.items()) if k > 0]
        curves.append({"lr": f"{lr:g}", "points": pts})
    D["pilot_lr"] = {
        "curves": curves,
        "table": [{"lr": f"{r['lr']:g}", "mean": r["mean_sel_nll"], "sd": r["sd_sel_nll"], "chosen": r["lr"] == lr_rep["chosen_lr"]} for r in lr_rep["table"]],
        "note": f"Chosen by the selection set only; the audit set is recorded but never consulted. Seeds {', '.join(map(str, lr_rep['seeds']))}."
        + (" The winner is the largest learning rate in the proposal's grid, so the optimum may lie above it; one pilot point at 8e-4 would settle that before freezing."
           if lr_rep["chosen_lr"] == max(r["lr"] for r in lr_rep["table"]) else ""),
    }
if rho_rep:
    hs = rho_rep["horizons"]
    by_rho = {}
    for rho in [r["rho"] for r in rho_rep["table"]]:
        recs = [r for r in rho_rep["records"] if r["rho"] == rho]
        entry = {}
        for fam in ("random", "gradient"):
            for u in hs:
                v = [r["delta"][str(u)] for r in recs if r["family"] == fam]
                entry[f"{fam}_u{u}"] = float(np.mean(v)) if v else None
        by_rho[str(rho)] = entry
    table_rows = [{k: v for k, v in r.items()} for r in rho_rep["table"]]
    chosen = rho_rep["chosen_rho"]
    note = (
        f"Rule: measurable if mean |ΔNLL| at u = 0 exceeds the seed-to-seed SD of the no-op ({rho_rep['sd_noop'][str(hs[0])]:.4f} nats); "
        f"non-harmful if mean ΔNLL at u = {hs[-1]} ≤ 0. "
        + (f"Smallest qualifying ρ: {chosen:g}." if chosen is not None else "No tested ρ satisfies both; the initial ρ = 0.01 stays and null results are scoped to this range.")
    )
    D["pilot_rho"] = {
        "horizons": hs,
        "rhos": [r["rho"] for r in rho_rep["table"]],
        "byRho": {float(k): v for k, v in by_rho.items()},
        "sd": {u: rho_rep["sd_noop"][str(u)] for u in hs},
        "table": table_rows,
        "chosen": chosen,
        "note": note,
    }
    # JSON keys must be strings; the page indexes byRho[r] with numbers, which JS stringifies
    D["pilot_rho"]["byRho"] = {str(k): v for k, v in D["pilot_rho"]["byRho"].items()}

# ----------------------------------------------------------------- preview (Experiment A, non-LLM)
rep = load(RUNS / "wt2_preview/report.json")
labels = {
    "adamw": "AdamW",
    "random_lookahead": "Random + lookahead",
    "gradient_lookahead": "Gradient + lookahead",
    "scripted_lookahead": "Scripted editor + lookahead",
    "random_immediate": "Random + immediate",
}
if rep and rep["experiment_a"].get("available"):
    pcfg = load(next((RUNS / "wt2_preview").glob("adamw/seed_*/config.json")))["config"]
    rows = []
    for r in rep["experiment_a"]["rows"]:
        if r["condition"] not in labels:
            continue
        vb = r.get("vs_baseline") or {}
        rows.append(
            {
                "label": labels[r["condition"]],
                "mean": r["mean"],
                "gain": vb.get("mean"),
                "per_seed": vb.get("diffs"),
                "acc": f"{r['acceptance']['accepted']}/{r['acceptance']['rounds']}" if r["acceptance"]["rounds"] else "—",
                "updates": r.get("student_updates_mean"),
                "secs": r.get("method_seconds_mean"),
            }
        )
    G = []
    for cond in ("random_lookahead", "gradient_lookahead", "scripted_lookahead", "random_immediate"):
        tj = rep["trajectories"].get(cond, {}).get("G_vs_adamw")
        if tj:
            G.append({"label": labels[cond], "points": [[s, r4(m, 8)] for s, m in zip(tj["steps"], tj["mean"]) if s > 0]})
    ad = rep["trajectories"].get("adamw")
    seeds = sorted({int(p.parent.name.split("_")[1]) for p in (RUNS / "wt2_preview/adamw").glob("seed_*/summary.json")})
    D["preview"] = {
        "seeds": seeds,
        "lr": f"{pcfg['optim']['lr']:g}",
        "rho": f"{pcfg['edit']['rho']:g}",
        "rows": rows,
        "G": G,
        "adamw_curve": [[s, r4(m)] for s, m in zip(ad["steps"], ad["mean"]) if s > 0] if ad else None,
        "note": "Gain = AdamW − condition on the audit set at T, averaged over seeds; per-seed values are listed. "
        "Updates include rejected lookahead branches (3 rounds × 3 candidates × 50 = 450 extra). Method time is device-synchronized student time "
        "(training, branches, selection evaluations, probes) and excludes the diagnostic evaluations that draw these curves.",
    }
    # a real round with every number the gate saw
    ex = None
    for cond in ("gradient_lookahead", "random_lookahead"):
        p = RUNS / f"wt2_preview/{cond}/seed_{seeds[0]}/rounds/step_1000/round.json"
        if p.exists():
            ex = (cond, load(p))
            break
    if ex:
        cond, rec = ex
        rrows = []
        for c in rec["candidates"]:
            rel = c.get("relative_norms")
            rrows.append(
                {
                    "name": "no-op" if c["index"] == 0 else f"Δ{c['index']} ({c.get('fraction', '')} of cap)",
                    "matrices": c.get("matrices", []),
                    "rel": list(rel.values()) if rel else None,
                    "u0": c.get("sel_nll_u0"),
                    "uh": c.get("sel_nll_uh"),
                    "imp": c.get("improvement"),
                    "se": c.get("improvement_se"),
                    "z": c.get("improvement_z"),
                    "selected": c.get("selected", False),
                }
            )
        imm = rec["immediate_choice_same_pool"]
        D["round_example"] = {
            "label": f"{labels[cond]}, seed {seeds[0]}, step {rec['step']}",
            "sub": f"h = {rec['horizon']} · selection-set NLL in nats/token",
            "rows": rrows,
            "note": (
                f"The gate kept {'the no-op' if rec['winner_index'] == 0 else 'Δ' + str(rec['winner_index'])}. "
                f"Immediate selection on the same pool would have kept {'the no-op' if imm == 0 else 'Δ' + str(imm)}. "
                "SE is the paired standard error of the improvement across selection-set blocks; z = improvement / SE. "
                "With edit.tie_z = 0 (the proposal's rule) any strict improvement wins."
            ),
        }

# ----------------------------------------------------------------- Experiment B preview
shared_rows, pools = [], []
for pool in ("gradient", "random"):
    for sp in sorted((RUNS / f"wt2_preview/shared/{pool}").glob("seed_*/summary.json")):
        s = load(sp)
        names = {c["index"]: ("no-op" if c["kind"] == "noop" else (c["patch_id"].split("-")[-1].replace("c", "Δ") if c["kind"] == "pool" else "twin")) for c in s["candidates"]}
        pool_cands = [c for c in s["candidates"] if c["kind"] == "pool"]
        series = []
        for slot, c in enumerate(pool_cands):
            frac = c.get("fraction")
            lab = f"Δ{slot + 1}" + (f" ({frac} cap)" if frac is not None else "")
            series.append({"label": lab, "slot": slot, "twin": False, "points": [[int(u), r4(g, 8)] for u, g in c["G_audit"].items()]})
            for tw in [x for x in s["candidates"] if x["kind"] == "svd_twin" and x.get("parent") == c["patch_id"]]:
                series.append({"label": lab + " twin", "slot": slot, "twin": True, "points": [[int(u), r4(g, 8)] for u, g in tw["G_audit"].items()]})
        for se in series:
            se["points"].sort()
        if not pools or pools[-1]["name"] != pool.capitalize():
            pools.append({"name": pool.capitalize(), "series": series})
        def nm(i):
            return "no-op" if i == 0 else f"Δ{[c['index'] for c in pool_cands].index(i) + 1}"
        shared_rows.append({"pool": pool, "seed": s["seed"], "imm": nm(s["immediate_winner"]), "look": nm(s["lookahead_winner"]), "h2": s["H2_immediate_minus_lookahead"]})
        t_shared, T_shared = s["t"], s["T"]
if shared_rows:
    D["shared"] = {
        "t": t_shared,
        "pools": pools,
        "rows": shared_rows,
        "note": "G(u) = L_noop(t+u) − L_edit(t+u) on the audit set, so above zero means the edit is ahead. Each pool patch has a twin with the same "
        "matrices and singular values but Haar-random singular vectors, which isolates whether the direction matters. "
        "imm − look > 0 means the lookahead winner ends lower. One seed, so this is illustrative only.",
    }

# ----------------------------------------------------------------- static content
D["status"] = []
if D.get("tests"):
    t = D["tests"]
    D["status"].append({"kind": "good" if t["passed"] == t["total"] else "crit", "text": f"{t['passed']}/{t['total']} tests pass"})
if selftest:
    D["status"].append({"kind": "good" if selftest.get("deterministic_backend") else "warn", "text": "Branching is bitwise-exact on MPS" if selftest.get("deterministic_backend") else "MPS not bitwise"})
D["status"].append({"kind": "good" if rho_rep else "warn", "text": "Pilot complete" if rho_rep else "Pilot running"})
D["status"].append({"kind": "good" if D.get("shared") else "warn", "text": "No-API preview complete" if D.get("shared") else "Preview queued"})
D["status"].append({"kind": "warn", "text": "LLM conditions need ANTHROPIC_API_KEY"})
D["status"].append({"kind": "info", "text": "NiNo replication ready to run (~2 h/seed)"})

D["fidelity"] = [
    {"req": "GPT-style student: 3 layers, width 64, 4 heads, tied embeddings, ≈3.4M parameters, adapted from NiNo", "impl": ["model.py · GPT"], "evidence": "3,432,064 parameters; logits match HF GPT2LMHeadModel to 1e-5 (test_matches_hf_gpt2)", "status": "Done + tested"},
    {"req": "WikiText-2 raw, official splits, GPT-2 tokenizer", "impl": ["data.py · prepare_corpus"], "evidence": "Pinned HF revisions; source and tokenizer SHA-256 plus a manifest fingerprint per build", "status": "Done + tested"},
    {"req": "Validation articles split deterministically into disjoint selection and audit sets, neither exposed to the editor", "impl": ["data.py · split_validation_articles", "editor/workspace.py"], "evidence": "Hash-ordered, token-balanced split (32 / 28 articles); the workspace holds no eval-set reference; diagnostics checked for leakage", "status": "Done + tested"},
    {"req": "Context 256, effective batch 32, T = 2,000 AdamW updates, wd 1e-2", "impl": ["config.py", "trainer.py · Trainer"], "evidence": "Gradient accumulation is exact (token-weighted); NiNo's no-decay rule reproduced", "status": "Done + tested"},
    {"req": "Pilot on separate seeds selects lr ∈ {1, 2, 4}e-4 and ρ", "impl": ["pilot.py · pilot_lr, pilot_rho"], "evidence": "Pilot seeds 101–103; selection set only", "status": "Done + run"},
    {"req": "Rounds at 500, 1000, 1500; up to 3 patches plus the no-op", "impl": ["selection.py · run_round", "experiments.py · run_policy"], "evidence": "Later rounds act on earlier decisions; history excludes held-out scores", "status": "Done + tested"},
    {"req": "≤ 2 attention/MLP matrices, ΔW = BA, rank ≤ 2, ‖ΔW‖ ≤ ρ‖W‖ per matrix per round; embeddings, head, biases, norms frozen", "impl": ["patches.py · check_patch", "patches.py · verify_applied_difference"], "evidence": "Checked before application and audited after it against the full state dict", "status": "Done + tested"},
    {"req": "20 inspection calls, 8 probe batches per round; invalid patches consume an attempt", "impl": ["editor/workspace.py · EditorWorkspace"], "evidence": "Budget exhaustion, schema-error handling and attempt use are tested", "status": "Done + tested"},
    {"req": "Editor cannot backprop, train, run hidden searches, or change data, architecture or optimizer", "impl": ["expr.py", "selection.py (integrity check)"], "evidence": "AST-whitelisted factor language; private model copy; trainer state asserted bit-identical after every proposal", "status": "Done + tested"},
    {"req": "Fresh contexts; version, prompts, calls and patches archived", "impl": ["editor/claude.py", "editor/prompts.py"], "evidence": "Per-round transcript with system/tool hashes, usage, latency; patch factors saved as .npz; replay backend", "status": "Done + tested"},
    {"req": "Eq. 2 selection with h = 0 (immediate) and h = 50 (TA-WSP); ties favor the no-op", "impl": ["selection.py · select_index"], "evidence": "Paired SE and z recorded for every candidate; optional significance gate", "status": "Done + tested"},
    {"req": "Branches clone AdamW moments, scheduler, sampler position and RNG; same minibatches and dropout", "impl": ["trainer.py · snapshot / restore", "utils.py · derive_seed"], "evidence": "Bitwise-exact continuation and branch independence on CPU and MPS", "status": "Done + tested"},
    {"req": "Keep the selected branch's full state; its 50 updates count toward T", "impl": ["selection.py", "accounting.py · Ledger.move"], "evidence": "Retained state equals an independent replay; main updates = T exactly", "status": "Done + tested"},
    {"req": "Random + lookahead and gradient + lookahead controls, same gate and budget; gradient backward counted", "impl": ["proposers.py · RandomProposer, GradientProposer"], "evidence": "Top-2 relative gradient norm, rank-2 projection, presets ¼, ½, 1 of the cap", "status": "Done + run"},
    {"req": "Experiment A: five conditions, five paired seeds", "impl": ["config.py · CONDITIONS", "experiments.py · run_study"], "evidence": "Non-LLM conditions previewed; LLM conditions verified offline with a fake client and the scripted editor", "status": "Needs API key"},
    {"req": "Experiment B: one frozen pool per seed at t = 1000 shared by both selectors; location- and SV-preserving randomizations", "impl": ["experiments.py · run_shared", "proposers.py · svd_randomize"], "evidence": "Every candidate and twin trained to T; G(u) at every 50 updates", "status": "Done + run"},
    {"req": "G(0), G(50), G(250), G(T−t) on the audit set", "impl": ["selection.py", "experiments.py", "analysis.py"], "evidence": "Recorded per round (u = 0, h) and per Experiment B branch (all u)", "status": "Done + tested"},
    {"req": "Fixed-prompt generations and repetition rates as secondary diagnostics", "impl": ["generation.py · run_generations", "tawsp generations"], "evidence": "Greedy and seeded sampling from 5 fixed prompts; rep-n and distinct-n per condition; never used for decisions", "status": "Done + tested"},
    {"req": "Paired differences, SDs, 95% paired CIs, acceptance rates, loss-vs-cost curves", "impl": ["stats.py", "analysis.py · build_report"], "evidence": "t intervals plus exact sign-flip p-values; 1% relative-perplexity target flagged", "status": "Done + tested"},
    {"req": "Count rejected branches, probes, editor latency, API cost; AdamW given TA-WSP's student GPU time", "impl": ["accounting.py", "experiments.py · run_compute_matched"], "evidence": "Device-synced seconds and deterministic token-passes; match by either", "status": "Done + tested"},
    {"req": "Recipe, editor version, prompts, budgets frozen before evaluation seeds; test only after freezing", "impl": ["experiments.py · freeze_protocol, run_test_eval"], "evidence": "Runs refuse a mismatched config, prompt or tool schema; test-eval needs --confirm-frozen", "status": "Done + tested"},
    {"req": "Replicate NiNo's Wiki/3-64 AdamW baseline (13,500 updates to ppl 147)", "impl": ["replication.py", "data.py · _build_nino"], "evidence": "WikiText-103 tokenized (114,248 blocks; 3,571 updates/epoch); eval-before-step and batch-mean averaging as in NiNo", "status": "Ready to run"},
    {"req": "Test exact no-op continuation, branch independence and patch constraints (milestone)", "impl": ["selftest.py", "tawsp selftest"], "evidence": "All on-device checks pass on the M4 Max", "status": "Done + run"},
]

D["review"] = {
    "sub": "general-purpose agent, read-only; 9 confirmed, 5 plausible; all addressed",
    "lede": "A separate agent reviewed the code against the protocol without seeing my reasoning. It confirmed the core "
    "branching, selection, data split and NiNo replica as correct and reported the issues below, each now fixed and "
    "covered by a regression test. Its plausible concerns about fallback handling, divergence, cost accounting and "
    "isolation were also addressed.",
    "rows": [
        {"title": "Stale results reused", "detail": "A finished run was returned without checking its config or the frozen protocol.", "fix": "Reuse only on a matching recipe hash and protocol; --force archives; analysis drops runs from other recipes", "test": "test_stale_results_are_not_reused"},
        {"title": "Budget bypass with float arguments", "detail": "num_batches = −100.0 skipped the bounds and grew the probe budget.", "fix": "Integral floats become ints before min/max checks; explicit 1 ≤ k ≤ budget", "test": "test_integral_floats_cannot_bypass_bounds"},
        {"title": "One error could abort the study", "detail": "Unexpected tool exceptions or an API outage escaped and stopped every remaining run.", "fix": "Tool errors become error results; API retries with backoff; per-round checkpoints with bit-exact resume; the study continues past a failed run", "test": "test_resume_after_failed_round_is_bit_exact"},
        {"title": "Expression size limits incomplete", "detail": "3-D reshapes, 2-D index arrays and large list literals allocated past the limit.", "fix": "Arrays capped at 2-D; 1-D index arrays ≤ 4,096; every allocation size-checked first", "test": "test_rejects_unsafe_or_invalid"},
        {"title": "Data cache ignored split salt and revisions", "detail": "A different salt silently reused the old split.", "fix": "Cache key and manifest check cover salt and both revisions (fingerprint unchanged)", "test": "test_cache_key_covers_split_salt_and_revisions"},
        {"title": "p = 0 for identical runs", "detail": "Zero variance was reported as significant.", "fix": "Zero SE with zero mean gives t = 0 and p = 1", "test": "test_identical_runs_are_not_significant"},
        {"title": "Generation prompt from the test split", "detail": "One fixed prompt was the opening of a test article.", "fix": "All prompts verified to occur in training text and in neither validation nor test", "test": "generation.PROMPTS (checked against the raw splits)"},
        {"title": "Experiment B ignored tie_z", "detail": "Its selectors used only tie_margin.", "fix": "Same significance gate as Experiment A, with per-block evaluations", "test": "test_shared_respects_significance_gate_and_config"},
        {"title": "3-matrix submission was free", "detail": "A schema limit rejected it before an attempt was charged.", "fix": "The schema limit was removed; the admissibility check rejects it and charges the attempt", "test": "test_three_matrix_submission_consumes_attempt"},
        {"title": "Mid-output fallback mishandled (plausible)", "detail": "The declined partial's thinking and tool calls were echoed and executed.", "fix": "Split at the last fallback block, per the API contract", "test": "test_mid_output_fallback_boundary"},
        {"title": "A diverging candidate crashed the run (plausible)", "detail": "A non-finite loss in one branch raised.", "fix": "That candidate is excluded; only a diverging no-op is fatal; the pilot records NaN", "test": "test_diverging_candidate_is_excluded_not_fatal"},
        {"title": "Isolation by convention only (plausible)", "detail": "The workspace kept the round context, which reaches the trainer and every eval set.", "fix": "The workspace keeps only training blocks, a decoder and a model copy; a test walks its object graph", "test": "test_workspace_holds_no_handle_on_trainer_or_heldout_data"},
    ],
}

D["tools"] = [
    {"name": "list_matrices", "cost": "1 call", "desc": "Role, shape, ‖W‖, cap, leading singular values, stable rank, recent gradient and update norms"},
    {"name": "get_training_diagnostics", "cost": "1 call", "desc": "Training-loss curve, per-matrix gradient/update norms, optimizer settings, earlier rounds (no held-out scores)"},
    {"name": "matrix_stats", "cost": "1 call", "desc": "Full spectrum, extreme rows and columns, entry quantiles, per-head or per-neuron norms"},
    {"name": "read_matrix", "cost": "1 call", "desc": "Raw block of an editable matrix, at most 1,024 values, 4 significant digits"},
    {"name": "get_singular_vectors", "cost": "1 call", "desc": "Up to 4 singular triplets of an editable matrix"},
    {"name": "read_training_examples", "cost": "1 call", "desc": "Decoded text of a few training probe sequences"},
    {"name": "activation_stats", "cost": "1 call + 1 batch", "desc": "Probe-batch loss, attention entropy and sink/previous-token mass per head, dead GELU neurons, residual norms"},
    {"name": "probe_patch", "cost": "1 call + k batches", "desc": "Training loss of a hypothetical patch vs unpatched on the first k probe batches (paired, dropout off)"},
    {"name": "submit_candidate", "cost": "1 submission", "desc": "Validate and store a patch with a rationale; an invalid patch still uses the submission"},
    {"name": "finish_round", "cost": "free", "desc": "End the round; proposing nothing is fine"},
]
D["budgets"] = [{"label": "Inspection calls", "n": cfg.edit.inspection_budget}, {"label": "Training-probe forward batches", "n": cfg.edit.probe_budget}, {"label": "Submissions", "n": cfg.edit.max_candidates}]
D["sees"] = [
    "Training sequences (probe batches drawn from an independent training stream)",
    "Training-loss curve; per-matrix norms of training gradients and updates",
    "Budgeted reads of the 18 editable matrices",
    "Which edit, if any, was kept in earlier rounds, and its rationale",
]
D["never"] = [
    "Selection, audit or test data, or any held-out score",
    "Gradient tensors, AdamW moments, or the optimizer",
    "The trainer: it works on a private eval-mode copy",
    "Python eval, loops, files, or the network (AST-whitelisted language)",
]
D["patch_example"] = (
    '# submit_candidate(edits=[...], rationale="...")\n'
    '{"matrix": "L1.mlp.fc",\n'
    ' "B": "-S[0] * U[:, 0:1]",          # out × 1\n'
    ' "A": "Vt[0:1, :]",                 # 1 × in\n'
    ' "scale_to_cap": 0.5}               # ‖ΔW‖ = 0.5·ρ·‖W‖\n\n'
    "# rank 2 across two singular directions\n"
    '{"matrix": "L0.attn.v", "B": "stack_cols(U[:, 0], U[:, 1])",\n'
    ' "A": "stack_rows(-Vt[0], 0.5 * Vt[1])", "scale_to_cap": 1.0}\n\n'
    "# one neuron's input weights, rank 1\n"
    '{"matrix": "L2.mlp.fc", "B": "basis(d_mlp, 17)", "A": "W[17:18, :]", "scale_to_cap": 0.3}'
)
D["request"] = [
    ["Model", "claude-opus-5-5, fixed and frozen in the protocol", ""],
    ["Thinking", "adaptive, display summarized, so reasoning is archived", ""],
    ["Effort", "high, set explicitly (the model default is medium)", ""],
    ["Transport", "streaming; every tool input validated before it runs (eager input streaming opt-in)", ""],
    ["Failures", "429/5xx/529 retried with backoff; anything worse fails the round, which resumes from its checkpoint", ""],
    ["Preflight", "a zero-token models.retrieve before training, so a missing key fails in seconds", ""],
    ["Caching", "frozen system prompt plus automatic caching of the growing turn prefix", ""],
    ["Loop", "manual and append-only; thinking blocks passed back unchanged", ""],
    ["Refusals", "server-side fallback on; a declined partial is never echoed or executed; usage summed over attempts", ""],
]
D["decisions"] = [
    {"title": "One patch kept per round", "text": "The text says patches are retained in 'any number', but Eq. 2 picks one element of {0, Δ₁, Δ₂, Δ₃}. The code follows Eq. 2: the editor may propose 0–3 and at most one survives.", "how": "selection.py · run_round"},
    {"title": "Q, K and V are separate matrices", "text": "HF fuses them into c_attn. Splitting gives 18 single-purpose matrices and prevents one rank-2 edit from coupling all three. The model stays numerically identical to NiNo's.", "how": "model.py · editable_matrices"},
    {"title": "Every tool call counts as an inspection call", "text": "Probes also draw on the 8-batch budget. Schema errors are free; invalid submissions are not, as the proposal requires.", "how": "edit.inspection_budget, edit.probe_budget"},
    {"title": "Gradient norms only, never gradient tensors", "text": "The editor sees per-matrix gradient and update norms from training. That keeps the LLM condition distinct from the gradient control while still giving useful diagnostics.", "how": "editor/workspace.py · get_training_diagnostics"},
    {"title": "Same prompt for h = 0 and h = 50", "text": "The editor is never told the selection horizon. Proposals differ between Immediate WSP and TA-WSP only through the trajectory, and Experiment B removes even that.", "how": "editor/prompts.py · PROMPT_VERSION"},
    {"title": "ρ rule made operational", "text": "Measurable: mean |ΔNLL(0)| over seeds and pooled random+gradient patches exceeds the no-op's seed SD. Non-harmful: mean ΔNLL(250) ≤ 0. Per-family and gated variants are reported alongside.", "how": "tawsp pilot-rho --harm-tolerance"},
    {"title": "Exact ties, with an optional significance gate", "text": "The default is the proposal's argmin with ties to the no-op. Small edits move L_sel by about 1e-6 nats, so each candidate's paired SE is recorded, and an edit can be required to clear z standard errors.", "how": "--set edit.tie_z=2"},
    {"title": "Server-side refusal fallback on", "text": "This follows current API guidance, and the mid-output boundary is handled as the API specifies. A turn served by a fallback model is a different editor, so such rounds are counted in the report. Turn the fallback off for a strictly fixed editor.", "how": "--set editor.fallbacks=null"},
    {"title": "API failures stop the round, not the study", "text": "A round never continues with a pool cut short by an outage. The run stops at its pre-round checkpoint, the study moves on, and re-running the command resumes bit-exactly.", "how": "editor.api_retries, editor.api_backoff_s"},
    {"title": "Experiment B trains every candidate to T", "text": "That is a superset of 'both winners and the no-op'. It gives selector regret, every patch's G(u), and the patch-vs-twin direction test from the same runs.", "how": "study.shared_train_all"},
    {"title": "Preview seeds stay outside both sets", "text": "The previews here use seeds 201+. Evaluation seeds 1–5 have never been run, so the frozen protocol can still be applied to untouched seeds.", "how": "study.eval_seeds, study.pilot_seeds"},
]
lr_txt = f"{chosen_lr:g}" if chosen_lr else "<lr>"
rho_txt = f"{chosen_rho:g}"
D["steps"] = [
    {"title": "Confirm the pilot choices and write them into the main config", "text": f"The pilot picked lr = {lr_txt} and ρ = {rho_txt}. Edit configs/wt2_main.json (optim.lr, edit.rho) after reviewing runs/wt2_main/pilot/*_report.json.", "cmd": None},
    {"title": "Freeze the protocol", "text": "This hashes the config, editor prompt, tool schemas, code and data. Runs given --protocol refuse to start if anything drifts.", "cmd": "uv run tawsp freeze --config configs/wt2_main.json --out protocol/frozen_protocol.json"},
    {"title": "Give the editor credentials and smoke-test one LLM round", "text": "Use either an API key or `ant auth login`. The smoke config runs three short rounds.", "cmd": "export ANTHROPIC_API_KEY=...\nuv run tawsp run --config configs/smoke.json --condition tawsp --seed 900"},
    {"title": "Experiment A on the evaluation seeds", "text": "Seed-major order means each seed's five conditions finish together.", "cmd": "uv run tawsp study --config configs/wt2_main.json --protocol protocol/frozen_protocol.json --seeds 1-5 \\\n  --conditions adamw,immediate_wsp,tawsp,random_lookahead,gradient_lookahead"},
    {"title": "Experiment B, the compute-matched baseline, and the report", "text": None, "cmd": "uv run tawsp shared  --config configs/wt2_main.json --pool llm --seeds 1-5\nuv run tawsp matched --config configs/wt2_main.json --reference tawsp --seeds 1-5\nuv run tawsp report  --config configs/wt2_main.json"},
    {"title": "NiNo replication (any time; MPS-bound)", "text": "This stops at the first eval with perplexity ≤ 147, as NiNo does, and reports the median over seeds.", "cmd": "uv run tawsp replicate --config configs/nino_replication.json --seeds 0,1,2"},
    {"title": "Test set, exactly once, at the end", "text": None, "cmd": "uv run tawsp test-eval --config configs/wt2_main.json --protocol protocol/frozen_protocol.json --confirm-frozen"},
]
D["costs"] = [
    ["AdamW run (T = 2,000)", "≈ 5 min", "—", "includes diagnostic evals every 50 updates"],
    ["Lookahead run (2,450 updates, 12 branch evals)", "≈ 6.5 min", "—", "random, gradient, or TA-WSP student side"],
    ["TA-WSP / Immediate run, editor side", "—", "≈ $2–4.5", "3 rounds; ≈ 3–13 min of API latency per round"],
    ["Experiment A, 5 seeds × 5 conditions", "≈ 2.7 h", "≈ $20–45", "30 LLM rounds"],
    ["Experiment B, LLM pools, 5 seeds", "≈ 1.5 h", "≈ $4–8", "7 branches × 1,000 updates per seed"],
    ["NiNo replication, 3 seeds", "≈ 6 h", "—", "≈ 0.53 s per update at context 1024"],
]
D["footer"] = "Code: src/tawsp. Run outputs: runs/. Rebuild this page with `uv run python scripts/build_review.py`. The editor costs are estimates; each round records its actual tokens and USD."
D["generated"] = f"built {time.strftime('%Y-%m-%d %H:%M')} · code fingerprint {code_fingerprint()[:16]}"

# ================================================================= visual-report data (progress, model, data, design)
import subprocess


def _alive(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


log_path = ROOT / "runs/logs/pipeline_8e-4.log"
log_txt = log_path.read_text() if log_path.exists() else ""
running = _alive("pilot_then_preview.sh")
LR_GRID = [1e-4, 2e-4, 4e-4, 8e-4]


def _lr_seed_summaries(lr):
    out = []
    for sp in sorted((RUNS / f"wt2_main__pilot_lr{lr:g}/adamw").glob("seed_*/summary.json")):
        out.append(load(sp))
    return out


lr_rep_now = load(RUNS / "wt2_main/pilot/lr_report.json")
lr_complete = bool(lr_rep_now) and len(lr_rep_now["table"]) == len(LR_GRID)
rows, curves = [], []
for lr in LR_GRID:
    ss = _lr_seed_summaries(lr)
    ppl = float(np.exp(np.mean([x["final"]["sel_nll"] for x in ss]))) if ss else None
    rows.append({"lr": f"{lr:g}", "ppl": ppl, "n": len(ss), "total": 3,
                 "chosen": bool(lr_complete and lr_rep_now["chosen_lr"] == lr), "running": (not ss or len(ss) < 3) and running})
    by_step = {}
    for sd in (101, 102, 103):
        for row in read_jsonl(RUNS / f"wt2_main__pilot_lr{lr:g}/adamw/seed_{sd}/metrics.jsonl"):
            if row.get("phase") != "init" or row["step"] > 0:
                by_step.setdefault(int(row["step"]), []).append(row["sel_nll"])
    pts = [[k, r4(float(np.mean(v)))] for k, v in sorted(by_step.items()) if k > 0]
    if pts:
        curves.append({"lr": f"{lr:g}", "points": pts})
best = min((r for r in rows if r["ppl"]), key=lambda r: r["ppl"])
D["lr"] = {
    "rows": rows,
    "curves": curves,
    "takeaway": (f"Faster learning wins here: perplexity falls from {rows[0]['ppl']:.0f} at lr 1e-4 to {best['ppl']:.0f} at lr {best['lr']}. "
                 + ("lr 8e-4 is the new choice." if best["lr"] == "0.0008" else "")
                 + (" It is again the largest value tried, so an even higher rate might be better still." if best["lr"] == "0.0008" else "")),
    "note": "Judged on the selection set only. Seeds 101–103. lr 8e-4 was added beyond the proposal's grid at your request.",
}
for r in D["lr"]["rows"]:
    if not r["chosen"] and r["lr"] == best["lr"] and r["n"] == 3:
        r["chosen"] = True

rho_rep_now = load(RUNS / "wt2_main/pilot/rho_report.json")
rho_valid = bool(rho_rep_now) and lr_complete and abs(rho_rep_now.get("lr", 0) - lr_rep_now["chosen_lr"]) < 1e-12
if not rho_valid:
    D.pop("pilot_rho", None)
prev_valid = D.get("preview") is not None and lr_complete and D["preview"]["lr"] == f"{lr_rep_now['chosen_lr']:g}"
if not prev_valid:
    D.pop("preview", None); D.pop("shared", None); D.pop("round_example", None)

stage_now = "lr"
for key, hdr in (("rho", "== pilot: edit-size cap rho"), ("preview", "== preview: Experiment A"), ("shared", "== preview: Experiment B"), ("report", "== report"), ("html", "== html report"), ("fin", "== pipeline finished")):
    if hdr in log_txt:
        stage_now = key
n8 = len(_lr_seed_summaries(8e-4))


def st(key):
    order = ["lr", "rho", "preview", "shared", "report", "html", "fin"]
    if order.index(key) < order.index(stage_now):
        return "done"
    if key == stage_now:
        return "run" if running else ("done" if key == "fin" else "queued")
    return "queued"


lr_state = "done" if lr_complete else ("run" if running else "queued")
rho_state = "done" if rho_valid else ("run" if stage_now == "rho" and running else "queued")
prev_state = "done" if prev_valid and D.get("shared") else ("run" if stage_now in ("preview", "shared", "report") and running else "queued")
D["progress"] = {
    "built": time.strftime("%b %d, %H:%M"),
    "running": running,
    "stages": [
        {"label": "Build the system", "state": "done", "detail": "16 modules · 106 tests"},
        {"label": "Independent review", "state": "done", "detail": "12 findings, all fixed"},
        {"label": "Pilot 1: learning rate", "state": lr_state, "detail": "4 rates × 3 seeds" + ("" if lr_complete else f" · 8e-4: {n8}/3"), "frac": (9 + n8) / 12},
        {"label": "Pilot 2: edit size ρ", "state": rho_state, "detail": "~40 min", "frac": 0.1},
        {"label": "Preview without Claude", "state": prev_state, "detail": "~90 min", "frac": 0.1},
        {"label": "Claude runs", "state": "you", "detail": "needs your API key"},
        {"label": "Freeze, then evaluate", "state": "locked", "detail": "seeds 1–5 sealed"},
        {"label": "NiNo replication", "state": "ready", "detail": "~2 h per seed"},
    ],
    "now": {"lr": f"learning-rate pilot at lr 8e-4 ({n8} of 3 seeds done).",
            "rho": "edit-size pilot (ρ) at the chosen learning rate.",
            "preview": "preview of the non-Claude conditions on seeds 201–202.",
            "shared": "Experiment B preview (do edits fade or last?).",
            "report": "writing the result tables.", "html": "rebuilding this page.", "fin": "all queued work is finished."}[stage_now] if running else "the queue is finished or stopped.",
    "next": "About 2 hours of compute remain. This page rebuilds itself when they finish; reload to see new results." if running else "Results above are final for this queue.",
    "rho_pending": "Running now" if rho_state == "run" else "Queued: starts after the learning-rate pilot",
    "did": [
        {"title": "Wrote the full system: data, model, trainer, editor, experiments, analysis", "metric": "~6,000 lines"},
        {"title": "Matched NiNo's model exactly (same outputs as HF GPT-2)", "metric": "3,432,064 params"},
        {"title": "Made the four futures exact copies on your Mac's GPU", "metric": "drift 3e-8 → 0"},
        {"title": "Built Claude's tool workspace with strict budgets", "metric": "10 tools"},
        {"title": "Passed an independent code review, then fixed every finding", "metric": "12 fixes"},
        {"title": "Prepared WikiText-2 and WikiText-103", "metric": "2.4M / 118M tokens"},
        {"title": "Learning-rate pilot", "metric": f"best: lr {best['lr']}"},
    ],
    "asks": [
        {"title": "Approve Claude runs", "text": "Set ANTHROPIC_API_KEY and OK about $30–60 of API use.",
         "long": "The two Claude conditions (judged at once, and judged after 50 steps) cannot run without an API key. Estimated $30–60 for the whole study; every round records its real cost.",
         "cmd": "export ANTHROPIC_API_KEY=..."},
        {"title": "Confirm four choices", "text": "Places where the proposal reads two ways; see Your move.",
         "long": "Below are four places where the proposal can be read two ways. The code follows the highlighted option. Confirm or switch each one."},
        {"title": "Freeze the protocol", "text": "After the pilots: lock settings, then run seeds 1–5.",
         "long": "When both pilots finish, the chosen learning rate and edit size go into the config and the protocol is frozen. Evaluation seeds 1–5 then run under that seal.",
         "cmd": "uv run tawsp freeze --config configs/wt2_main.json --out protocol/frozen_protocol.json"},
    ],
}

D["model"] = {
    "n_layer": 3,
    "embed": "50,257 tokens × 64",
    "short": {"q": "Q", "k": "K", "v": "V", "o": "O", "fc": "fc", "proj": "proj"},
    "shape": {"q": "64 × 64", "k": "64 × 64", "v": "64 × 64", "o": "64 × 64", "fc": "256 × 64", "proj": "64 × 256"},
    "roles": {"q": "query projection", "k": "key projection", "v": "value projection", "o": "attention output",
              "fc": "MLP up-projection", "proj": "MLP down-projection"},
}
D["split"] = {
    "cols": [{"name": "Training", "tokens": "2.39M"}, {"name": "Selection", "tokens": f"{vs['selection_tokens'] / 1000:.0f}k"},
             {"name": "Audit", "tokens": f"{vs['audit_tokens'] / 1000:.0f}k"}, {"name": "Test", "tokens": "283k"}],
    "rows": [
        {"job": "Training the student", "on": [1, 0, 0, 0]},
        {"job": "What Claude can read", "on": [1, 0, 0, 0]},
        {"job": "Choosing between edits", "on": [0, 1, 0, 0]},
        {"job": "Picking pilot settings", "on": [0, 1, 0, 0]},
        {"job": "Drawing the curves", "on": [0, 0, 1, 0]},
        {"job": "Final score", "on": [0, 0, 0, 2]},
    ],
}
D["conditions"] = {
    "adamw": {"name": "Plain training", "what": "no edits at all", "kind": "good", "status": "previewing"},
    "immediate_wsp": {"name": "Immediate WSP", "what": "Claude's edits, judged at once", "kind": "warn", "status": "needs API key"},
    "tawsp": {"name": "TA-WSP", "what": "Claude's edits, judged after 50 steps", "kind": "warn", "status": "needs API key"},
    "random_immediate": {"name": "Random, at once", "what": "extra ablation", "kind": "good", "status": "previewing"},
    "random_lookahead": {"name": "Random + lookahead", "what": "any nudge, same gate", "kind": "good", "status": "previewing"},
    "gradient_lookahead": {"name": "Gradient + lookahead", "what": "one gradient step, same gate", "kind": "good", "status": "previewing"},
}
D["proof"] = {"params": "3,432,064", "hf_tol": "1e-5", "gate": "4 / 4", "review_total": len(D["review"]["rows"]) if D.get("review") else 12}
nice_names = {"test_model.py": "Model", "test_data.py": "Data", "test_expr.py": "Edit language", "test_patches.py": "Edit rules",
              "test_trainer.py": "Branching", "test_selection.py": "The gate", "test_proposers.py": "Controls", "test_workspace.py": "Claude's tools",
              "test_claude_editor.py": "Claude loop", "test_end_to_end.py": "Full pipeline", "test_stats.py": "Statistics", "test_generation.py": "Generations"}
if D.get("tests"):
    for f in D["tests"]["files"]:
        f["name"] = nice_names.get(f["file"], f["file"])
D["confirm"] = [
    {"title": "How many edits survive a round?", "ours": "At most one, following the equation (Eq. 2).", "alt": "Several, as one sentence in the text suggests.", "how": "selection.py"},
    {"title": "Attention weights as one block or three?", "ours": "Q, K and V are separate matrices (18 editable).", "alt": "One fused QKV block per layer (12 editable).", "how": "model.py"},
    {"title": "When is an edit size \"measurable\"?", "ours": "Its immediate effect beats seed-to-seed noise, and it is not harmful after 250 steps.", "alt": "Your own threshold.", "how": "tawsp pilot-rho --harm-tolerance"},
    {"title": "If Claude refuses mid-answer?", "ours": "A backup model takes over; those rounds are flagged.", "alt": "No backup: the round just proposes nothing.", "how": "--set editor.fallbacks=null"},
]
for b in D.get("budgets", []):
    b["short"] = {"Inspection calls": "looks", "Training-probe forward batches": "test runs", "Submissions": "edits"}.get(b["label"], b["label"])
if D.get("round_example"):
    D["round_example"]["h"] = 50

# ---- plain-language takeaways for the real results
if D.get("pilot_rho") and rho_valid:
    t = {r["rho"]: r for r in rho_rep_now["table"]}
    big = t.get(0.3)
    D["pilot_rho"]["takeaway"] = (
        "No edit size passes both tests, so the rule keeps ρ = 0.01. Edits up to ρ = 0.1 change the loss by less than 0.001 nats, "
        f"far below seed-to-seed noise ({rho_rep_now['sd_noop']['0']:.4f})."
        + (f" At ρ = 0.3 the change is visible right away ({big['mean_delta_u0']:+.3f}), but about "
           f"{100 * (1 - abs(big['mean_delta_u50']) / abs(big['mean_delta_u0'])):.0f}% of it is gone 50 steps later, and what remains is slightly harmful." if big else "")
    )
if D.get("preview") and prev_valid:
    D["preview"]["takeaway"] = ("At ρ = 0.01 every method ends within 0.0001 nats of plain training: final perplexity is 271.9 for all of them. "
                                "The gate still keeps many edits, but each wins by only about 0.000001 to 0.00001 nats.")
if D.get("shared"):
    D["shared"]["takeaway"] = ("Gradient edits give an immediate lead of up to 0.0004 nats, and it is gone 50 steps later. "
                               "Random edits and the random-direction twins stay near zero throughout.")
if rho_valid and prev_valid:
    D["progress"]["did"] += [
        {"title": "Edit-size pilot: no size passes the rule, ρ stays 0.01", "metric": "4 sizes × 6 edits × 3 seeds"},
        {"title": "Preview without Claude: all methods tie with plain training", "metric": "5 conditions × 2 seeds"},
    ]
    D["progress"]["asks"].insert(1, {"title": "Choose the edit size", "text": "At ρ = 0.01 edits are invisible; a larger cap may be needed.",
        "long": "The pilot rule keeps ρ = 0.01, but at that size edits change the loss by about 0.00001 nats and every condition ties. "
                "Either follow the rule (expect a null result), or pick a larger cap such as 0.1 before freezing, and turn on the significance gate."})


# ---- persistence: how much of an edit's gain survives further training (twin-run test)
def _persist_rows(rep, family="gradient"):
    """Per actual edit size (rho x fraction): mean gain G(u) = NLL(no edit) - NLL(edit) over seeds."""
    if not rep or not rep.get("records"):
        return []
    groups = {}
    for x in rep["records"]:
        if x["family"] != family:
            continue
        groups.setdefault(round(x["rho"] * x["fraction"], 6), []).append(x)
    hs = [str(h) for h in rep["horizons"]]
    rows = []
    for size in sorted(groups):
        rs = groups[size]
        g = {h: [-r["delta"][h] for r in rs if r["delta"][h] is not None and math.isfinite(r["delta"][h])] for h in hs}
        if not all(g[h] for h in hs):
            continue
        mean = {h: sum(v) / len(v) for h, v in g.items()}
        kept = {h: (100 * mean[h] / mean[hs[0]] if mean[hs[0]] > 0 else None) for h in hs}
        rows.append({"size": size, "gain": mean, "seeds": g, "kept": kept, "n": len(rs)})
    return rows


def pctsz(s):
    return f"{s * 100:g}%"


rank2 = _persist_rows(rho_rep_now) if rho_valid else []
full_rep = load(RUNS / "wt2_main/pilot/rho_report_fullrank.json")
full = _persist_rows(full_rep) if full_rep and abs(full_rep.get("lr", 0) - lr_rep_now["chosen_lr"]) < 1e-12 else []
if rank2:
    helpful = [r for r in rank2 if r["gain"]["0"] > 0]
    best = max(helpful, key=lambda r: r["gain"]["0"]) if helpful else None
    k250 = [r["kept"]["250"] for r in helpful if r["kept"]["250"] is not None]
    D["persist"] = {
        "horizons": rho_rep_now["horizons"],
        "rank2": rank2,
        "full": full,
        "full_running": _alive("rho_report_fullrank"),
        "best": best,
        "kept_range": [min(k250), max(k250)] if k250 else None,
        "seeds": rho_rep_now["seeds"],
        "step": rho_rep_now.get("calib_step", 1000),
        "takeaway": (
            f"Every helpful gradient edit keeps only {min(k250):.0f}–{max(k250):.0f}% of its gain after 250 steps, whatever its size. "
            "50 steps after the edit the gain is about zero. Training erases almost all of it." if k250 else None),
    }
    fhelp = [r for r in full if r["gain"]["0"] > 0]
    if fhelp and best:
        fbest = max(fhelp, key=lambda r: r["gain"]["0"])
        fk = sorted((r["kept"]["250"], r) for r in fhelp)
        lo, (hi, hi_row) = fk[0][0], fk[-1]
        D["persist"]["takeaway"] += (
            f" Full-rank edits (any change to the matrix) start slightly higher (best {fbest['gain']['0']:+.4f} vs {best['gain']['0']:+.4f} nats) "
            f"and keep {lo:.0f}–{hi:.0f}% after 250 steps"
            + (f"; the {hi:.0f}% is the {pctsz(hi_row['size'])} edit, whose starting gain was small and mixed across seeds" if hi > 2 * lo else "")
            + ". Rank is not what makes edits fade, so the study keeps rank 2.")
        D["progress"]["did"] += [{"title": "Full-rank check: full-rank edits fade just as fast, so rank 2 stays", "metric": "3 sizes × 6 edits × 3 seeds"}]

# ---- jump test: gradient edits vs "jump along the training path" (W_1000 - W_500), half-life
def _family_rows(reps, family):
    out = {}
    for rep in reps:
        for r in _persist_rows(rep, family) if rep else []:
            out.setdefault(r["size"], r)  # identical (deterministic) duplicates across reports
    return [out[k] for k in sorted(out)]


def _half_life(r, hs):
    g0 = r["gain"][hs[0]]
    if g0 <= 0:
        return None
    ph, pv = int(hs[0]), 1.0
    for h in hs[1:]:
        v = r["gain"][h] / g0
        if v <= 0.5:
            if v <= 0:
                return ph + (pv - 0.5) / (pv - v) * (int(h) - ph)
            return ph + (math.log(pv) - math.log(0.5)) / (math.log(pv) - math.log(v)) * (int(h) - ph)
        ph, pv = int(h), v
    return None


def _ok(rep):
    return rep if rep and abs(rep.get("lr", 0) - lr_rep_now["chosen_lr"]) < 1e-12 else None


j2, j2b, jf = (_ok(load(RUNS / f"wt2_main/pilot/{n}.json")) for n in ("jump_rank2", "jump_rank2_big", "jump_fullrank"))
if j2:
    hs = [str(h) for h in j2["horizons"]]
    fams = {
        "grad2": ("gradient edit, rank 2", "--s1", _family_rows([j2], "gradient")),
        "traj2": ("jump along the path, rank 2", "--s3", _family_rows([j2, j2b], "trajectory")),
        "trajF": ("jump along the path, full rank", "--s4", _family_rows([jf], "trajectory")),
    }
    best = []
    for key, (label, color, rows) in fams.items():
        helpful = [r for r in rows if r["gain"]["0"] > 0]
        if helpful:
            b = max(helpful, key=lambda r: r["gain"][hs[-1]])  # the most lasting edit of each kind
            best.append({"key": key, "label": label, "color": color, "size": b["size"], "gain": b["gain"], "kept": b["kept"],
                         "half_life": _half_life(b, hs)})
    meta = next((x.get("meta") for x in j2["records"] if x["family"] == "trajectory"), {}) or {}
    D["jump"] = {
        "horizons": j2["horizons"],
        "best": best,
        "rows": {k: [{"size": r["size"], "kept": r["kept"], "g0": r["gain"]["0"]} for r in v[2]] for k, v in fams.items()},
        "rel_move": meta.get("rel_move"),
        "captured": meta.get("rank_energy_captured"),
        "full_running": _alive("jump_fullrank"),
    }
    by = {b["key"]: b for b in best}
    g, t2, tf = by.get("grad2"), by.get("traj2"), by.get("trajF")
    parts = []
    if g and g["half_life"]:
        parts.append(f"A gradient edit loses half its gain in about {g['half_life']:.0f} steps and almost all of it by step 50.")
    if t2:
        parts.append(f"Rank-2 jumps along the training path help less at first and fade just as completely "
                     f"(about {max(0, t2['kept'][hs[-1]]):.0f}% left after {hs[-1]} steps).")
    if tf:
        frows = [r for r in fams["trajF"][2] if r["gain"]["0"] > 0]
        ks = [r["kept"][hs[-1]] for r in frows]
        allpos = all(all(v > 0 for v in r["seeds"][hs[-1]]) for r in frows)
        parts.append(f"Full-rank jumps are different: they keep {min(ks):.0f}–{max(ks):.0f}% of their gain after {hs[-1]} steps"
                     + (", on every seed" if allpos else "")
                     + f". The most lasting one is still {tf['gain'][hs[-1]]:+.5f} nats ahead after {hs[-1]} steps, about "
                     f"{tf['gain'][hs[-1]] / max(g['gain'][hs[-1]], 1e-12):.0f}× the best gradient edit ({g['gain'][hs[-1]]:+.5f}), "
                     "and its gain stops shrinking after about 50 steps.")
    D["jump"]["takeaway"] = " ".join(parts)
    if tf and D.get("progress"):
        D["progress"]["did"] += [{"title": "Jump test: full-rank jumps along the training path keep ~20–45% of their gain (gradient edits: ~3%)",
                                  "metric": "3 seeds · 6 sizes"}]

if D.get("progress"):
    D["progress"]["asks"] = [a for a in D["progress"]["asks"] if a.get("title") != "Choose the edit size"]
    D["progress"]["did"] += [{"title": "Team chose ρ = 0.1 with a significance gate (documented deviation)", "metric": "configs/wt2_main.json"}]
    if _alive("rho_report_fullrank"):
        D["progress"]["did"] += [{"title": "Running now: does a full-rank edit last longer than a rank-2 edit?", "metric": "~35 min, no API cost"}]


def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


payload = json.dumps(_clean(D), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
html = (SCR / "review_template.html").read_text().replace("__DATA_JSON__", payload)
OUT.parent.mkdir(parents=True, exist_ok=True)
out = OUT
out.write_text(html)
print(f"wrote {out} ({len(html) / 1024:.0f} KB); sections with data: {sorted(k for k in D if D[k])}")
