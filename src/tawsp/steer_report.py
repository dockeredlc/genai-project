"""Part 3 (steering): how many updates sooner a run reaches the quality plain training reaches at its end.

See MEASURING_RULE (fixed before any Part 3 result, the same for every method, and printed with every report). Other
numbers per run: the final held-out loss and perplexity against plain AdamW's; the compute in update equivalents
(training updates plus the editor's quick tests on training batches, from the ledger's token passes); pushes, passes,
extra rounds and watcher alarms. Seeds are paired; intervals are 95% paired t intervals.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .stats import paired, relative_ppl_improvement
from .utils import read_json, read_jsonl

MEASURING_RULE = """How "updates sooner" is measured (fixed before any Part 3 result; the same for every method):
- curve: the run's held-out loss every 50 updates on the audit text (the selection text is a second view); at an update
  with a push, the value after the push;
- smoothed: at each point, the mean of the last three values (150 updates);
- quality q: the worse of the two smoothed final values, plain AdamW's and the run's (same seed);
- reach(q): the earliest point after which a smoothed curve stays at or below q until the end of training (linear
  interpolation between the two evaluations around it);
- updates sooner = AdamW's reach(q) minus the run's reach(q). For a run that ends better than plain training, this is
  how much earlier it reached plain training's final quality and stayed there; for one that ends worse, it is
  negative: how far behind plain training it finished."""
SMOOTH = 3  # evaluations in the trailing mean
STEER_CONDITIONS = ("rule_steer", "claude_steer")
PLAIN_SECTIONS = ("data", "model", "optim")  # must match between a run and its AdamW reference
PLAIN_TRAIN_KEYS = ("total_steps", "batch_size", "micro_batch_size", "eval_batch_size", "eval_every", "log_every",
                    "deterministic", "grad_clip")


# ----------------------------------------------------------------------------- the measuring rule

def curve(rows: list[dict[str, Any]], key: str) -> tuple[list[int], list[float]]:
    """One value per evaluated update; a later row at the same update (after a push) replaces the earlier one."""
    last: dict[int, float] = {}
    for r in rows:
        v = r.get(key)
        if v is not None:
            last[int(r["step"])] = float(v)
    steps = sorted(last)
    return steps, [last[s] for s in steps]


def smoothed(vals: list[float], k: int = SMOOTH) -> list[float]:
    return [float(np.mean(vals[max(0, i - k + 1): i + 1])) for i in range(len(vals))]


def reach(steps: list[int], sm: list[float], q: float) -> float | None:
    """The earliest point after which ``sm`` stays <= q through the end (interpolated); None if it ends above q."""
    if not sm or not all(math.isfinite(v) for v in sm[-1:]) or sm[-1] > q:
        return None
    i = len(sm) - 1
    while i > 0 and sm[i - 1] <= q:
        i -= 1
    if i == 0:
        return float(steps[0])
    s0, s1, v0, v1 = steps[i - 1], steps[i], sm[i - 1], sm[i]
    return float(s0 + (v0 - q) / (v0 - v1) * (s1 - s0)) if v0 != v1 else float(s1)


def lead(run_rows: list[dict[str, Any]], adamw_rows: list[dict[str, Any]], key: str = "audit_nll") -> dict[str, Any]:
    rs, rv = curve(run_rows, key)
    as_, av = curve(adamw_rows, key)
    if not rv or not av or rs[-1] != as_[-1]:
        return {"available": False, "why": "the run and plain AdamW do not end at the same update"}
    r_sm, a_sm = smoothed(rv), smoothed(av)
    if not math.isfinite(r_sm[-1]):
        return {"available": False, "why": "the run's held-out loss is not finite at the end"}
    q = max(r_sm[-1], a_sm[-1])
    ra, rr = reach(as_, a_sm, q), reach(rs, r_sm, q)
    if ra is None or rr is None:  # cannot happen (both end at or below q); kept as a guard
        return {"available": False, "why": "no reach point"}
    return {
        "available": True,
        "updates_sooner": ra - rr,
        "ends_better": r_sm[-1] < a_sm[-1],
        "quality": q,
        "run_reach": rr,
        "adamw_reach": ra,
        "run_final_smoothed": r_sm[-1],
        "adamw_final_smoothed": a_sm[-1],
    }


# ----------------------------------------------------------------------------- collecting runs

def _runs(root: Path, condition: str) -> dict[int, Path]:
    out = {}
    for p in sorted((root / condition).glob("seed_*/summary.json")):
        if "_archive" not in p.parts:
            out[int(p.parent.name.split("_", 1)[1])] = p.parent
    return out


def _diverged(root: Path, condition: str) -> list[int]:
    return sorted(int(p.parent.name.split("_", 1)[1]) for p in (root / condition).glob("seed_*/diverged.json")
                  if not (p.parent / "summary.json").exists())


def _plain_settings(run_dir: Path) -> dict[str, Any]:
    c = read_json(run_dir / "config.json")["config"]
    return {**{k: c.get(k) for k in PLAIN_SECTIONS}, "train": {k: (c.get("train") or {}).get(k) for k in PLAIN_TRAIN_KEYS}}


def _update_passes(adamw_summary: dict[str, Any]) -> float:
    b = adamw_summary["ledger"]["buckets"]["main_step"]
    return b["token_passes"] / max(b["count"], 1)


def _summarise(values: dict[int, float]) -> dict[str, Any]:
    st = paired(values, {k: 0.0 for k in values})
    st.pop("diffs", None)
    st["values"] = {int(k): float(v) for k, v in values.items()}
    return st


def method_rows(root: Path, adamw_root: Path, condition: str) -> dict[str, Any]:
    """Every seed of one steering condition against plain AdamW on the same seed."""
    runs, plain = _runs(root, condition), _runs(adamw_root, "adamw")
    seeds = sorted(set(runs) & set(plain))
    per_seed: dict[int, dict[str, Any]] = {}
    problems = []
    for s in seeds:
        if _plain_settings(runs[s]) != _plain_settings(plain[s]):
            problems.append(f"seed {s}: plain-training settings differ from the AdamW reference")
            continue
        summ, asumm = read_json(runs[s] / "summary.json"), read_json(plain[s] / "summary.json")
        rows, arows = read_jsonl(runs[s] / "metrics.jsonl"), read_jsonl(plain[s] / "metrics.jsonl")
        upd = _update_passes(asumm)
        st = summ.get("steer") or {}
        ed = (summ.get("ledger") or {}).get("editor") or {}
        per_seed[s] = {
            "audit": lead(rows, arows, "audit_nll"),
            "selection": lead(rows, arows, "sel_nll"),
            "final_audit_nll": summ["final"]["audit_nll"],
            "adamw_final_audit_nll": asumm["final"]["audit_nll"],
            "final_gain_nll": asumm["final"]["audit_nll"] - summ["final"]["audit_nll"],
            "final_rel_ppl": relative_ppl_improvement(summ["final"]["audit_nll"], asumm["final"]["audit_nll"]),
            "compute_updates": summ["ledger"]["method_token_passes"] / upd,
            "extra_compute_updates": (summ["ledger"]["method_token_passes"] - asumm["ledger"]["method_token_passes"]) / upd,
            "pushes": st.get("pushes"),
            "passes": st.get("passes"),
            "extra_rounds": st.get("extra_rounds"),
            "alarms": st.get("alarms"),
            "push_steps": st.get("push_steps"),
            "editor_wall_seconds": ed.get("wall_seconds", 0.0),
            "editor_usd": ed.get("usd", 0.0),
            "editor_output_tokens": ed.get("output_tokens", 0.0),
        }
    ok = {s: r for s, r in per_seed.items() if r["audit"].get("available")}
    sooner = {s: r["audit"]["updates_sooner"] for s, r in ok.items()}
    net = {s: r["audit"]["updates_sooner"] - r["extra_compute_updates"] for s, r in ok.items()}
    sel = {s: r["selection"]["updates_sooner"] for s, r in per_seed.items() if r["selection"].get("available")}
    return {
        "condition": condition,
        "seeds": sorted(per_seed),
        "diverged_seeds": _diverged(root, condition),
        "problems": problems,
        "updates_sooner": _summarise(sooner),
        "net_updates_sooner": _summarise(net),
        "updates_sooner_selection_text": _summarise(sel),
        "final_gain_nll": _summarise({s: r["final_gain_nll"] for s, r in per_seed.items()}),
        "final_rel_ppl": _summarise({s: r["final_rel_ppl"] for s, r in per_seed.items()}),
        "ends_better": sum(1 for r in ok.values() if r["audit"]["ends_better"]),
        "pushes": sum(r["pushes"] or 0 for r in per_seed.values()),
        "passes": sum(r["passes"] or 0 for r in per_seed.values()),
        "extra_rounds": sum(r["extra_rounds"] or 0 for r in per_seed.values()),
        "alarms": sum(r["alarms"] or 0 for r in per_seed.values()),
        "extra_compute_updates_mean": float(np.mean([r["extra_compute_updates"] for r in per_seed.values()])) if per_seed else None,
        "editor_wall_seconds_mean": float(np.mean([r["editor_wall_seconds"] for r in per_seed.values()])) if per_seed else None,
        "per_seed": per_seed,
    }


def watcher_calibration(adamw_root: Path, after: int | None = None) -> dict[str, Any]:
    """What the watcher would have measured on plain training (no push at all): the rise in training loss from every
    possible push update p to p + after (steer.alarm_after from the runs' config unless given). Its largest value is
    the lowest alarm level that would never have fired there."""
    rises = []
    for _, d in _runs(adamw_root, "adamw").items():
        if after is None:
            after = int(((read_json(d / "config.json")["config"].get("steer")) or {}).get("alarm_after") or 100)
        tl = {int(r["step"]): r["train_loss_recent"] for r in read_jsonl(d / "metrics.jsonl")
              if r.get("train_loss_recent") is not None and r.get("phase") in ("train", "final")}
        T = max(tl) if tl else 0
        rises += [tl[p + after] - tl[p] for p in sorted(tl) if p > 0 and p + after in tl and p + after < T]
    if not rises:
        return {"n": 0}
    r = np.array(rises)
    return {"n": len(r), "after": after, "max": float(r.max()), "q99": float(np.quantile(r, 0.99)),
            "q95": float(np.quantile(r, 0.95)), "mean": float(r.mean())}


# ----------------------------------------------------------------------------- reports

def steer_report(root: str | Path, adamw_root: str | Path | None = None, rule_root: str | Path | None = None) -> dict[str, Any]:
    """``adamw_root`` / ``rule_root``: study folders holding the plain AdamW / jump-rule runs when they are not in
    ``root`` (practice: both come from step 1's folders)."""
    root = Path(root)
    aroot = Path(adamw_root) if adamw_root else root
    where = {"rule_steer": Path(rule_root) if rule_root else root, "claude_steer": root}
    methods = {c: method_rows(where[c], aroot, c) for c in STEER_CONDITIONS if _runs(where[c], c)}
    pair = None
    if "rule_steer" in methods and "claude_steer" in methods:
        a = {s: r["audit"]["updates_sooner"] for s, r in methods["claude_steer"]["per_seed"].items() if r["audit"].get("available")}
        b = {s: r["audit"]["updates_sooner"] for s, r in methods["rule_steer"]["per_seed"].items() if r["audit"].get("available")}
        pair = paired(a, b)  # positive = Claude sooner than the rule
    return {"root": str(root), "adamw_root": str(aroot), "rule_root": str(where["rule_steer"]), "rule": MEASURING_RULE, "methods": methods,
            "claude_vs_rule_updates_sooner": pair, "watcher_calibration": watcher_calibration(aroot)}


def ceiling_report(base_root: str | Path, combo_roots: dict[str, str | Path]) -> dict[str, Any]:
    """Step 1: the rule alone at every (cap, rhythm), each against plain AdamW in ``base_root``."""
    rows = []
    for name, r in combo_roots.items():
        m = method_rows(Path(r), Path(base_root), "rule_steer")
        cfg = None
        for d in [*_runs(Path(r), "rule_steer").values(), *(Path(r) / "rule_steer").glob("seed_*")]:
            if (d / "config.json").exists():
                cfg = read_json(d / "config.json")["config"]
                break
        rows.append({"combo": name, "rho": (cfg or {}).get("edit", {}).get("rho"),
                     "every": (cfg or {}).get("steer", {}).get("every"), **{k: m[k] for k in (
                         "seeds", "diverged_seeds", "problems", "updates_sooner", "net_updates_sooner", "final_gain_nll",
                         "final_rel_ppl", "ends_better", "pushes", "per_seed")}})
    best = max((x for x in rows if x["updates_sooner"].get("mean") is not None),
               key=lambda x: x["updates_sooner"]["mean"], default=None)
    return {"base_root": str(base_root), "rule": MEASURING_RULE, "rows": rows,
            "best": best["combo"] if best else None, "watcher_calibration": watcher_calibration(Path(base_root))}


def _ci(st: dict[str, Any], d: int = 0, pct: bool = False) -> str:
    if st.get("mean") is None:
        return "n/a"
    f = (lambda x: f"{x * 100:+.{d}f}%") if pct else (lambda x: f"{x:+.{d}f}")
    ci = st.get("ci95")
    return f"{f(st['mean'])}" + (f" [{f(ci[0])}, {f(ci[1])}]" if ci else "") + f", {st.get('n_positive', 0)}/{st['n']} seeds above 0"


NAMES = {"rule_steer": "Jump rule, pushes kept", "claude_steer": "Claude, pushes kept"}


def to_markdown(rep: dict[str, Any]) -> str:
    lines = ["# Part 3: can Claude reach plain training's final quality sooner?", "", rep["rule"].strip(), ""]
    for c, m in rep["methods"].items():
        lines += [f"## {NAMES.get(c, c)} ({len(m['seeds'])} seeds)", "",
                  f"- updates sooner (audit text): {_ci(m['updates_sooner'])}",
                  f"- after subtracting its extra compute: {_ci(m['net_updates_sooner'])}",
                  f"- updates sooner (selection text): {_ci(m['updates_sooner_selection_text'])}",
                  f"- final perplexity vs plain AdamW: {_ci(m['final_rel_ppl'], 2, pct=True)}",
                  f"- ended better than plain AdamW on {m['ends_better']} of {len(m['seeds'])} seeds"
                  + (f"; diverged on seeds {m['diverged_seeds']}" if m["diverged_seeds"] else ""),
                  f"- pushes {m['pushes']}, passes {m['passes']}, extra rounds {m['extra_rounds']}, alarms {m['alarms']}",
                  f"- extra compute: {m['extra_compute_updates_mean'] or 0:.1f} update equivalents per run"
                  + (f"; editor time {m['editor_wall_seconds_mean'] / 60:.1f} min per run" if m.get("editor_wall_seconds_mean") else ""),
                  *(f"- problem: {p}" for p in m["problems"]), ""]
    if rep.get("claude_vs_rule_updates_sooner"):
        lines += [f"Claude minus the rule, updates sooner: {_ci(rep['claude_vs_rule_updates_sooner'])}", ""]
    w = rep.get("watcher_calibration") or {}
    if w.get("n"):
        lines += [f"Watcher on plain training (no pushes): the training loss rose by at most {w['max']:+.4f} "
                  f"over {w['after']} updates ({w['n']} checks; 95th percentile {w['q95']:+.4f}).", ""]
    return "\n".join(lines)


def ceiling_markdown(rep: dict[str, Any]) -> str:
    lines = ["# Part 3, step 1: how much room is there? (the rule alone)", "", rep["rule"].strip(), "",
             "| cap | push every | updates sooner (audit) | net of compute | final perplexity vs AdamW | ended better |",
             "|---|---|---|---|---|---|"]
    for r in sorted(rep["rows"], key=lambda x: (x["every"] or 0, x["rho"] or 0)):
        if r["rho"] is None:
            continue
        div = f" ({len(r['diverged_seeds'])} diverged)" if r["diverged_seeds"] else ""
        lines.append(f"| {r['rho'] * 100:.0f}% | {r['every']} | {_ci(r['updates_sooner'])}{div} | {_ci(r['net_updates_sooner'])} | "
                     f"{_ci(r['final_rel_ppl'], 2, pct=True)} | {r['ends_better']}/{len(r['seeds'])} |")
    if rep.get("best"):
        lines += ["", f"Most updates sooner: {rep['best']}."]
    w = rep.get("watcher_calibration") or {}
    if w.get("n"):
        lines += ["", f"Watcher on plain training (no pushes): the training loss rose by at most {w['max']:+.4f} over "
                      f"{w['after']} updates ({w['n']} checks; 95th percentile {w['q95']:+.4f})."]
    return "\n".join(lines) + "\n"
