"""Aggregate a study directory into the proposal's tables and curves.

Experiment A: final held-out NLL per condition, paired differences vs AdamW and
between TA-WSP and each control (95% paired t CIs plus exact sign-flip p-values),
relative perplexity improvement (prespecified practical target: 1%), acceptance
rates, compute (student method seconds, token-passes, extra updates), editor cost,
audit trajectories, loss-versus-cost curves, and G(step) = L_AdamW - L_condition.

Experiment B: H2 (final audit NLL of the immediate winner minus the lookahead
winner, paired by seed), selector agreement, G(u) at u = 0, 50, 250, T - t for pool
patches, G(u) - G(0) (growth vs a one-off head start), and pool patch vs its
SVD-preserving random twins.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import CORE_CONDITIONS
from .stats import describe, paired, relative_ppl_improvement
from .utils import read_json, read_jsonl, write_json


def collect(root: str | Path, config_hash: str | None = None) -> dict[str, Any]:
    """Load every finished run. Runs whose ``config_hash`` differs from the study's
    (``config_hash`` if given, else the most common one) are excluded and listed."""
    root = Path(root)
    found = [(p, read_json(p)) for p in sorted(root.glob("*/seed_*/summary.json")) if "_archive" not in p.parts]
    hashes = [s.get("config_hash") for _, s in found]
    ref = config_hash or (max(set(hashes), key=hashes.count) if hashes else None)
    runs: dict[str, dict[int, Any]] = {}
    metrics: dict[str, dict[int, list[dict[str, Any]]]] = {}
    excluded = []
    for p, s in found:
        cond = s.get("condition", p.parent.parent.name)
        if s.get("config_hash") != ref:
            excluded.append({"run": str(p.parent), "config_hash": s.get("config_hash")})
            continue
        runs.setdefault(cond, {})[int(s["seed"])] = s
        metrics.setdefault(cond, {})[int(s["seed"])] = read_jsonl(p.parent / "metrics.jsonl")
    shared: dict[str, dict[int, Any]] = {}
    for p in sorted((root / "shared").glob("*/seed_*/summary.json")):
        s = read_json(p)
        shared.setdefault(s["pool_kind"], {})[int(s["seed"])] = s
    pilot = {}
    for name in ("lr_report", "rho_report"):
        p = root / "pilot" / f"{name}.json"
        if p.exists():
            pilot[name] = read_json(p)
    return {"root": str(root), "config_hash": ref, "excluded_runs": excluded, "runs": runs, "metrics": metrics, "shared": shared, "pilot": pilot}


def _final(runs: dict[int, Any], key: str) -> dict[int, float]:
    return {s: float(r["final"][key]) for s, r in runs.items() if key in r.get("final", {})}


# ----------------------------------------------------------------------------- Experiment A

# Paired comparisons reported in Experiment A (positive = first condition better). The key ones: does lookahead
# help (TA-WSP vs immediate WSP; jump lookahead vs immediate), and does the LLM add anything beyond the jump rule.
PAIRWISE = [
    ("tawsp", "immediate_wsp"),
    ("tawsp", "random_lookahead"),
    ("tawsp", "gradient_lookahead"),
    ("tawsp", "jump_lookahead"),
    ("tawsp", "scripted_lookahead"),
    ("immediate_wsp", "jump_immediate"),
    ("jump_lookahead", "jump_immediate"),
    ("tawsp_fb", "tawsp"),  # Part 3: does the track record help?
    ("tawsp_fb", "jump_lookahead"),
    ("tawsp_fb", "adamw_matched_tawsp_fb_seconds"),  # more than just extra training?
]


def experiment_a(data: dict[str, Any], key: str = "audit_nll", baseline: str = "adamw") -> dict[str, Any]:
    runs = data["runs"]
    if baseline not in runs:
        return {"available": False}
    base = _final(runs[baseline], key)
    order = [c for c in CORE_CONDITIONS if c in runs] + sorted(c for c in runs if c not in CORE_CONDITIONS)
    rows = []
    for cond in order:
        vals = _final(runs[cond], key)
        row: dict[str, Any] = {"condition": cond, **describe(list(vals.values()))}
        if "mean" in row:
            row["ppl_of_mean_nll"] = math.exp(row["mean"])
        rs = list(runs[cond].values())
        n_rounds = sum((r.get("acceptance") or {}).get("rounds") or 0 for r in rs)
        n_acc = sum((r.get("acceptance") or {}).get("accepted") or 0 for r in rs)
        row["acceptance"] = {"rounds": n_rounds, "accepted": n_acc, "rate": n_acc / n_rounds if n_rounds else None}
        led = [r.get("ledger", {}) for r in rs]
        row["method_seconds_mean"] = float(np.mean([l.get("method_seconds", 0.0) for l in led])) if led else None
        row["method_token_passes_mean"] = float(np.mean([l.get("method_token_passes", 0) for l in led])) if led else None
        row["student_updates_mean"] = float(
            np.mean([sum((l.get("student_updates") or {}).values()) for l in led])
        ) if led else None
        row["editor_usd_mean"] = float(np.mean([(l.get("editor") or {}).get("usd", 0.0) for l in led])) if led else None
        row["editor_wall_seconds_mean"] = float(np.mean([(l.get("editor") or {}).get("wall_seconds", 0.0) for l in led])) if led else None
        if cond != baseline:
            st = paired(base, vals)  # positive = condition better than AdamW
            st["rel_ppl_improvement"] = [relative_ppl_improvement(vals[s], base[s]) for s in st["seeds"]]
            st["rel_ppl_improvement_mean"] = float(np.mean(st["rel_ppl_improvement"])) if st["rel_ppl_improvement"] else None
            st["meets_1pct_target"] = bool(st["rel_ppl_improvement_mean"] is not None and st["rel_ppl_improvement_mean"] >= 0.01)
            row["vs_baseline"] = st
        rows.append(row)
    pairwise = {}
    for a, b in PAIRWISE:
        if a in runs and b in runs:
            pairwise[f"{a}_vs_{b}"] = paired(_final(runs[b], key), _final(runs[a], key))  # positive = a better than b
    matched = {c: paired(_final(runs[c], key), _final(runs["tawsp"], key)) for c in runs if c.startswith("adamw_matched") and "tawsp" in runs}
    return {"available": True, "metric": key, "baseline": baseline, "rows": rows, "pairwise": pairwise, "tawsp_vs_compute_matched": matched}


def trajectories(data: dict[str, Any], key: str = "audit_nll") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cond, by_seed in data["metrics"].items():
        per_step: dict[int, list[float]] = {}
        cost: dict[int, list[float]] = {}
        for rows in by_seed.values():
            last: dict[int, dict[str, Any]] = {}
            for r in rows:
                last[int(r["step"])] = r  # post-edit rows replace pre-edit rows at the same step
            for st, r in last.items():
                per_step.setdefault(st, []).append(r[key])
                cost.setdefault(st, []).append(r["method_seconds"])
        steps = sorted(per_step)
        out[cond] = {
            "steps": steps,
            "mean": [float(np.mean(per_step[s])) for s in steps],
            "sd": [float(np.std(per_step[s], ddof=1)) if len(per_step[s]) > 1 else 0.0 for s in steps],
            "n": [len(per_step[s]) for s in steps],
            "method_seconds_mean": [float(np.mean(cost[s])) for s in steps],
        }
    # paired advantage over AdamW along the trajectory
    if "adamw" in data["metrics"]:
        base = data["metrics"]["adamw"]
        for cond, by_seed in data["metrics"].items():
            if cond == "adamw":
                continue
            g: dict[int, list[float]] = {}
            for seed, rows in by_seed.items():
                if seed not in base:
                    continue
                b = {int(r["step"]): r[key] for r in base[seed]}
                c: dict[int, float] = {}
                for r in rows:
                    c[int(r["step"])] = r[key]
                for st in c:
                    if st in b:
                        g.setdefault(st, []).append(b[st] - c[st])
            steps = sorted(g)
            out[cond]["G_vs_adamw"] = {
                "steps": steps,
                "mean": [float(np.mean(g[s])) for s in steps],
                "sd": [float(np.std(g[s], ddof=1)) if len(g[s]) > 1 else 0.0 for s in steps],
            }
    return out


def round_level(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cond, by_seed in data["runs"].items():
        recs = [r for s in by_seed.values() for r in (s.get("rounds") or []) if not r.get("skipped")]
        if not recs:
            continue
        by_step: dict[int, list[dict[str, Any]]] = {}
        for r in recs:
            by_step.setdefault(int(r["step"]), []).append(r)
        disagree = [r for r in recs if r.get("horizon", 0) > 0 and r["immediate_choice_same_pool"] != r["winner_index"]]
        g_win = [
            next(c for c in r["candidates"] if c.get("selected")).get("G_audit_uh")
            for r in recs
            if r.get("accepted_edit") and r.get("horizon", 0) > 0
        ]
        out[cond] = {
            "rounds": len(recs),
            # rounds where any editor turn was served by a fallback model (a different editor)
            "rounds_with_fallback_turns": sum(1 for r in recs if (r.get("proposal_cost") or {}).get("fallback_turns", 0) > 0),
            "editor_stops": {k: sum(1 for r in recs if r.get("editor_stop") == k) for k in {r.get("editor_stop") for r in recs} if k},
            "acceptance_by_step": {str(k): float(np.mean([x["accepted_edit"] for x in v])) for k, v in sorted(by_step.items())},
            "lookahead_vs_immediate_disagreement_rate": (len(disagree) / sum(1 for r in recs if r.get("horizon", 0) > 0))
            if any(r.get("horizon", 0) > 0 for r in recs)
            else None,
            "winner_G_audit_at_h": describe([x for x in g_win if x is not None]),
            "mean_candidates_per_round": float(np.mean([r["n_candidates"] for r in recs])),
        }
    return out


# ----------------------------------------------------------------------------- Experiment B


def experiment_b(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pool, by_seed in data["shared"].items():
        if not by_seed:
            continue
        any_s = next(iter(by_seed.values()))
        T, t, h = any_s["T"], any_s["t"], any_s["h"]
        us = [u for u in (0, h, 250, T - t) if u <= T - t]
        imm = {s: v["final_audit"]["immediate"] for s, v in by_seed.items() if v["final_audit"]["immediate"] is not None}
        look = {s: v["final_audit"]["lookahead"] for s, v in by_seed.items() if v["final_audit"]["lookahead"] is not None}
        noop = {s: v["final_audit"]["noop"] for s, v in by_seed.items()}
        g_pool: dict[int, list[float]] = {u: [] for u in us}
        growth: dict[int, list[float]] = {u: [] for u in us}
        twin_gap = []
        for v in by_seed.values():
            cands = v["candidates"]
            for c in cands:
                if c["kind"] != "pool":
                    continue
                G = {int(k): x for k, x in c["G_audit"].items()}
                for u in us:
                    if u in G:
                        g_pool[u].append(G[u])
                        growth[u].append(G[u] - G[0])
                twins = [x for x in cands if x["kind"] == "svd_twin" and x.get("parent") == c["patch_id"]]
                gt = [float(x["G_audit"].get(str(T - t))) for x in twins if str(T - t) in x["G_audit"]]
                if gt and str(T - t) in c["G_audit"]:
                    twin_gap.append(float(c["G_audit"][str(T - t)]) - float(np.mean(gt)))
        out[pool] = {
            "seeds": sorted(by_seed),
            "u": us,
            "H2_immediate_minus_lookahead": paired(imm, look),  # positive = lookahead winner better
            "lookahead_winner_vs_noop": paired(noop, look),
            "immediate_winner_vs_noop": paired(noop, imm),
            "selector_agreement_rate": float(np.mean([v["selectors_agree"] for v in by_seed.values()])),
            "lookahead_accepts_rate": float(np.mean([v["lookahead_winner"] != 0 for v in by_seed.values()])),
            "immediate_accepts_rate": float(np.mean([v["immediate_winner"] != 0 for v in by_seed.values()])),
            "G_pool_patches": {str(u): describe(g_pool[u]) for u in us},
            "G_growth_minus_G0": {str(u): describe(growth[u]) for u in us},
            "patch_minus_svd_twin_G_final": describe(twin_gap),
        }
    return out


# ----------------------------------------------------------------------------- report


def build_report(root: str | Path, out_dir: str | Path | None = None, config_hash: str | None = None) -> dict[str, Any]:
    data = collect(root, config_hash)
    report = {
        "root": data["root"],
        "config_hash": data["config_hash"],
        "excluded_runs": data["excluded_runs"],
        "notes": [
            "With n paired seeds the exact two-sided sign-flip test cannot go below 2/2^n "
            "(0.0625 for n = 5); the paired t interval is the primary inference.",
        ],
        "experiment_a": experiment_a(data),
        "experiment_a_selection": experiment_a(data, key="sel_nll"),
        "trajectories": trajectories(data),
        "rounds": round_level(data),
        "experiment_b": experiment_b(data),
        "pilot": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in data["pilot"].items()},
    }
    gen = Path(root) / "generations.json"
    if gen.exists():
        report["generations"] = read_json(gen)["summary"]  # secondary diagnostic only
    out_dir = Path(out_dir or root)
    write_json(out_dir / "report.json", report)
    (out_dir / "report.md").write_text(to_markdown(report))
    return report


def _fmt(x: Any, d: int = 4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def to_markdown(rep: dict[str, Any]) -> str:
    lines = ["# TA-WSP results", ""]
    a = rep["experiment_a"]
    if a.get("available"):
        lines += [
            f"## Experiment A - final {a['metric']} (lower is better); improvement = AdamW - condition",
            "",
            "| condition | n | mean NLL | sd | ppl | improvement vs AdamW [95% CI] | rel. ppl gain | p (sign-flip) | accepted | method s | editor $ |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in a["rows"]:
            vs = r.get("vs_baseline") or {}
            ci = vs.get("ci95")
            acc = r["acceptance"]
            lines.append(
                f"| {r['condition']} | {r.get('n')} | {_fmt(r.get('mean'))} | {_fmt(r.get('sd'))} | {_fmt(r.get('ppl_of_mean_nll'), 2)} | "
                + (f"{_fmt(vs.get('mean'))} [{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else _fmt(vs.get("mean")))
                + f" | {_fmt(100 * vs['rel_ppl_improvement_mean'], 2) + '%' if vs.get('rel_ppl_improvement_mean') is not None else '-'}"
                + f" | {_fmt(vs.get('p_signflip'), 3)} | {acc['accepted']}/{acc['rounds']} | {_fmt(r.get('method_seconds_mean'), 0)} | {_fmt(r.get('editor_usd_mean'), 2)} |"
            )
        if a["pairwise"]:
            lines += ["", "TA-WSP vs controls (positive = TA-WSP better):", ""]
            for k, v in a["pairwise"].items():
                ci = v.get("ci95")
                lines.append(f"- {k}: mean {_fmt(v.get('mean'))}" + (f" [{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "") + f", n={v['n']}, p_signflip={_fmt(v.get('p_signflip'), 3)}")
    b = rep["experiment_b"]
    for pool, v in b.items():
        h2 = v["H2_immediate_minus_lookahead"]
        lines += [
            "",
            f"## Experiment B ({pool} pool, seeds {v['seeds']})",
            f"- H2 (immediate winner - lookahead winner, final audit NLL): mean {_fmt(h2.get('mean'))}"
            + (f" [{_fmt(h2['ci95'][0])}, {_fmt(h2['ci95'][1])}]" if h2.get("ci95") else "")
            + f"; selectors agree in {100 * v['selector_agreement_rate']:.0f}% of seeds",
            "- G(u) of pool patches: " + ", ".join(f"G({u})={_fmt(v['G_pool_patches'][str(u)].get('mean'))}" for u in v["u"]),
            f"- pool patch minus SVD-random twin, G(T-t): {_fmt(v['patch_minus_svd_twin_G_final'].get('mean'))} (n={v['patch_minus_svd_twin_G_final'].get('n')})",
        ]
    p = rep.get("pilot", {})
    if "lr_report" in p:
        lines += ["", "## Pilot: learning rate", "", "| lr | mean final sel NLL | sd |", "|---|---|---|"]
        for r in p["lr_report"]["table"]:
            lines.append(f"| {r['lr']:g} | {_fmt(r['mean_sel_nll'])} | {_fmt(r['sd_sel_nll'])} |")
        lines.append(f"\nChosen lr: {p['lr_report']['chosen_lr']:g}")
    if "rho_report" in p:
        rr = p["rho_report"]
        hs = rr["horizons"]
        lines += ["", "## Pilot: edit-size cap rho", "", "| rho | " + " | ".join(f"mean dNLL(u={u})" for u in hs) + " | mean abs dNLL(u=0) | measurable | non-harmful |", "|---" * (len(hs) + 4) + "|"]
        for r in rr["table"]:
            lines.append(
                f"| {r['rho']:g} | " + " | ".join(f"{r[f'mean_delta_u{u}']:+.5f}" for u in hs)
                + f" | {r[f'mean_abs_delta_u{hs[0]}']:.5f} | {r['measurable']} | {r['non_harmful']} |"
            )
        lines.append(f"\nSD of no-op selection NLL across seeds: {rr['sd_noop']}; chosen rho: {rr['chosen_rho']}")
    return "\n".join(lines) + "\n"
