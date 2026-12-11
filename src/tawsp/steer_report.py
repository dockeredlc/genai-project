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
SECOND_READING = ("Second reading, shown next to the rule's number: the same rule, except that at an update with a push "
                  "it reads the value just before the push instead of right after it. Right after a push the model is "
                  "briefly knocked off balance and recovers within 50 updates, so the rule's number makes frequent "
                  "pushes look worse than they are.")
LADDER_RULE = """How "plain AdamW needs N updates to match" is measured (Part 4; fixed before any Part 4 result):
- plain AdamW also trains for 0.5, 1.5 and 2 times the run length on the same seed, each run with its own full
  learning-rate schedule (warmup, then cosine decay to the end of that length);
- each length's final held-out loss on the audit text; made non-increasing in the length (a longer run is never
  counted as worse), then joined piecewise-linearly against log(length);
- plain AdamW needs N updates = the length at which that line reaches the run's final audit loss. Past 2 times the
  run length (or below 0.5 times) it is only a bound, reported as such;
- the speedup is N divided by the run length: 1.4 means plain AdamW needs 40% more updates to get as good."""
SMOOTH = 3  # evaluations in the trailing mean
STEER_CONDITIONS = ("rule_steer", "claude_steer")
PLAIN_SECTIONS = ("data", "model", "optim")  # must match between a run and its AdamW reference
PLAIN_TRAIN_KEYS = ("total_steps", "batch_size", "micro_batch_size", "eval_batch_size", "eval_every", "log_every",
                    "deterministic", "grad_clip")


# ----------------------------------------------------------------------------- the measuring rule

def curve(rows: list[dict[str, Any]], key: str, before_push: bool = False) -> tuple[list[int], list[float]]:
    """One value per evaluated update. By the rule, a later row at the same update (after a push) replaces the earlier
    one. ``before_push`` is the second reading shown next to it: it keeps the value just before the push instead (right
    after a push the model is briefly knocked off balance, and it recovers within 50 updates)."""
    last: dict[int, float] = {}
    for r in rows:
        v = r.get(key)
        if v is not None and not (before_push and r.get("phase") == "post_round"):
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


def lead(run_rows: list[dict[str, Any]], adamw_rows: list[dict[str, Any]], key: str = "audit_nll",
         before_push: bool = False) -> dict[str, Any]:
    rs, rv = curve(run_rows, key, before_push)
    as_, av = curve(adamw_rows, key, before_push)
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


def ladder_points(adamw_root: Path, seed: int) -> list[tuple[float, float]]:
    """Part 4: (length as a multiple of the run length, final audit loss) of plain AdamW on one seed, shortest first."""
    from .config import LADDER

    pts = []
    for cond, f in LADDER.items():
        d = adamw_root / cond / f"seed_{seed}"
        if (d / "summary.json").exists():
            pts.append((float(f), float(read_json(d / "summary.json")["final"]["audit_nll"])))
    return sorted(pts)


def matching_length(pts: list[tuple[float, float]], loss: float) -> dict[str, Any]:
    """The length (multiple of the run length) at which plain AdamW's final audit loss reaches ``loss`` (LADDER_RULE).
    ``bound``: None (inside the measured lengths), "more than" (better than the longest) or "at most" (worse than the
    shortest)."""
    f = [p[0] for p in pts]
    y = np.minimum.accumulate([p[1] for p in pts]).tolist()
    if loss > y[0]:
        return {"ratio": f[0], "bound": "at most"}
    if loss < y[-1]:
        return {"ratio": f[-1], "bound": "more than"}
    for i in range(len(f)):
        if y[i] == loss:  # the shortest length that gets there
            return {"ratio": f[i], "bound": None}
        if i + 1 < len(f) and y[i] > loss > y[i + 1]:
            t = (y[i] - loss) / (y[i] - y[i + 1])
            return {"ratio": float(math.exp(math.log(f[i]) + t * (math.log(f[i + 1]) - math.log(f[i])))), "bound": None}
    raise AssertionError("unreachable: loss is within the measured range")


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
            "audit_before_push": lead(rows, arows, "audit_nll", before_push=True),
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
        pts = ladder_points(adamw_root, s)
        if len(pts) >= 3 and any(f == 1.0 for f, _ in pts):  # Part 4: plain AdamW at several lengths on this seed
            T = int(summ["final"]["step"])
            m = matching_length(pts, summ["final"]["audit_nll"])
            per_seed[s]["plain_needs"] = {**m, "updates": round(m["ratio"] * T), "run_updates": T, "ladder": pts}
    ok = {s: r for s, r in per_seed.items() if r["audit"].get("available")}
    sooner = {s: r["audit"]["updates_sooner"] for s, r in ok.items()}
    net = {s: r["audit"]["updates_sooner"] - r["extra_compute_updates"] for s, r in ok.items()}
    sel = {s: r["selection"]["updates_sooner"] for s, r in per_seed.items() if r["selection"].get("available")}
    bp = {s: r["audit_before_push"] for s, r in per_seed.items() if r["audit_before_push"].get("available")}
    lad = {s: r["plain_needs"] for s, r in per_seed.items() if r.get("plain_needs")}
    ladder = ({"speedup_minus_1": _summarise({s: v["ratio"] - 1.0 for s, v in lad.items()}),
               "bounds": {s: v["bound"] for s, v in lad.items() if v["bound"]},
               "updates": {s: v["updates"] for s, v in lad.items()}} if lad else None)
    return {
        **({"plain_needs": ladder} if ladder else {}),
        "condition": condition,
        "seeds": sorted(per_seed),
        "diverged_seeds": _diverged(root, condition),
        "problems": problems,
        "updates_sooner": _summarise(sooner),
        "net_updates_sooner": _summarise(net),
        "updates_sooner_selection_text": _summarise(sel),
        "updates_sooner_before_push": _summarise({s: r["updates_sooner"] for s, r in bp.items()}),
        "ends_better_before_push": sum(1 for r in bp.values() if r["ends_better"]),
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
    has_ladder = any(m.get("plain_needs") for m in methods.values())
    return {"root": str(root), "adamw_root": str(aroot), "rule_root": str(where["rule_steer"]), "rule": MEASURING_RULE, "methods": methods,
            **({"ladder_rule": LADDER_RULE} if has_ladder else {}),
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
                         "final_rel_ppl", "ends_better", "pushes", "per_seed", "updates_sooner_before_push",
                         "ends_better_before_push")}})
    def best_by(k: str) -> str | None:
        b = max((x for x in rows if (x.get(k) or {}).get("mean") is not None), key=lambda x: x[k]["mean"], default=None)
        return b["combo"] if b else None

    return {"base_root": str(base_root), "rule": MEASURING_RULE, "second_reading": SECOND_READING, "rows": rows,
            "best": best_by("updates_sooner"), "best_before_push": best_by("updates_sooner_before_push"),
            "watcher_calibration": watcher_calibration(Path(base_root))}


def _ci(st: dict[str, Any], d: int = 0, pct: bool = False) -> str:
    if st.get("mean") is None:
        return "n/a"
    f = (lambda x: f"{x * 100:+.{d}f}%") if pct else (lambda x: f"{x:+.{d}f}")
    ci = st.get("ci95")
    return f"{f(st['mean'])}" + (f" [{f(ci[0])}, {f(ci[1])}]" if ci else "") + f", {st.get('n_positive', 0)}/{st['n']} seeds above 0"


NAMES = {"rule_steer": "Jump rule, pushes kept", "claude_steer": "Claude, pushes kept"}


def _needs(m: dict[str, Any]) -> list[str]:
    """Part 4's line: how many updates plain AdamW needs to match the method's final quality."""
    pn = m.get("plain_needs")
    if not pn:
        return []
    st = pn["speedup_minus_1"]
    ci = st.get("ci95")
    per = ", ".join(f"seed {s}: {'more than ' if b == 'more than' else 'at most ' if b == 'at most' else ''}{u:,}"
                    for s, u in sorted(pn["updates"].items()) for b in [pn["bounds"].get(s)])
    return [f"- plain AdamW needs {1 + st['mean']:.2f} times the run length to match it"
            + (f" [{1 + ci[0]:.2f}, {1 + ci[1]:.2f}]" if ci else "") + f", {st.get('n_positive', 0)}/{st['n']} seeds above 1"
            + f" ({per} updates)"]


def to_markdown(rep: dict[str, Any]) -> str:
    title = ("# Part 4: does Claude's win hold for GPT-3 Small?" if rep.get("ladder_rule")
             else "# Part 3: can Claude reach plain training's final quality sooner?")
    lines = [title, "", *([rep["ladder_rule"].strip(), ""] if rep.get("ladder_rule") else []), rep["rule"].strip(), ""]
    for c, m in rep["methods"].items():
        lines += [f"## {NAMES.get(c, c)} ({len(m['seeds'])} seeds)", "", *_needs(m),
                  f"- updates sooner (audit text): {_ci(m['updates_sooner'])}",
                  f"- after subtracting its extra compute: {_ci(m['net_updates_sooner'])}",
                  f"- updates sooner (selection text): {_ci(m['updates_sooner_selection_text'])}",
                  f"- updates sooner, checked just before each push: {_ci(m['updates_sooner_before_push'])}",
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
             rep.get("second_reading") or SECOND_READING, "",
             "| cap | push every | updates sooner, checked just before each push | updates sooner (the rule) | "
             "final perplexity vs AdamW | ended better (just before / the rule) |",
             "|---|---|---|---|---|---|"]
    for r in sorted(rep["rows"], key=lambda x: (x["every"] or 0, x["rho"] or 0)):
        if r["rho"] is None:
            continue
        div = f" ({len(r['diverged_seeds'])} diverged)" if r["diverged_seeds"] else ""
        lines.append(f"| {r['rho'] * 100:.0f}% | {r['every']} | {_ci(r.get('updates_sooner_before_push') or {})}{div} | "
                     f"{_ci(r['updates_sooner'])} | {_ci(r['final_rel_ppl'], 2, pct=True)} | "
                     f"{r.get('ends_better_before_push', '?')} / {r['ends_better']} of {len(r['seeds'])} |")
    if rep.get("best"):
        lines += ["", f"Most updates sooner, checked just before each push: {rep.get('best_before_push')}; by the rule: {rep['best']}."]
    w = rep.get("watcher_calibration") or {}
    if w.get("n"):
        lines += ["", f"Watcher on plain training (no pushes): the training loss rose by at most {w['max']:+.4f} over "
                      f"{w['after']} updates ({w['n']} checks; 95th percentile {w['q95']:+.4f})."]
    return "\n".join(lines) + "\n"
