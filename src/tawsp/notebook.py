"""Part 3 (feedback, WeightLoop-style): the editor's own track record.

Each entry is one of the editor's suggestions from an Experiment B pool. There, the suggestion was applied to a copy of
the model and trained to the end of training, next to a copy with no edit and a same-size random twin, so we know
whether it lasted. The notebook is added to the editor's instructions (condition tawsp_fb, pool llm_fb).

Only the selection split is used (G_sel): the audit split that the results are reported on never reaches the editor.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

SAME = 0.01  # % of perplexity: smaller differences count as "about the same"
MAX_WHY = 400  # characters of the editor's own rationale per entry


def pct(g: float | None) -> float | None:
    """Loss lower by g nats -> perplexity lower by this many percent (positive = better than no edit)."""
    return None if g is None or not math.isfinite(g) else -math.expm1(-g) * 100


def fmt(p: float | None) -> str:
    if p is None:
        return "n/a"
    if abs(p) < 0.005:
        return "±0.00%"
    return f"{'+' if p > 0 else '−'}{abs(p):.2f}%"


def _g(c: dict[str, Any] | None, u: int) -> float | None:
    v = ((c or {}).get("G_sel") or {}).get(str(u))
    return pct(v) if v is not None else None


def collect(pool_dirs: Iterable[str | Path]) -> list[dict[str, Any]]:
    """The editor's suggestions from finished pools (directories holding seed_*/summary.json), oldest first."""
    entries = []
    for d in pool_dirs:
        files = sorted(Path(d).glob("seed_*/summary.json"), key=lambda p: (p.stat().st_mtime, p.parent.name))
        for f in files:
            s = json.loads(f.read_text())
            t, T, h = s["t"], s["T"], s["h"]
            end = T - t
            cands = s["candidates"]
            twins = {c.get("parent"): c for c in cands if c.get("kind") == "svd_twin"}
            for c in cands:
                if c.get("kind") != "pool":
                    continue
                rn = [v for v in (c.get("relative_norms") or {}).values() if isinstance(v, (int, float))]
                entries.append({
                    "seed": s["seed"], "t": t, "T": T, "h": h, "end": end, "n": c["index"],
                    "why": " ".join((c.get("rationale") or "").split()), "matrices": len(c.get("matrices") or []),
                    "size": max(rn) if rn else None, "diverged": c.get("diverged"),
                    "g": {u: _g(c, u) for u in (0, h, 250, end)}, "twin_end": _g(twins.get(c.get("patch_id")), end),
                    "picked": [name for name, key in (("right-away judge", "immediate_winner"), (f"{h}-update judge", "lookahead_winner"))
                               if s.get(key) == c["index"]],
                })
    return entries


def full_runs(study_dirs: Iterable[str | Path], condition: str = "tawsp") -> list[float]:
    """Final selection-loss gains of the editor's full runs over AdamW on the same seed (nats, + = better)."""
    out = []
    for d in study_dirs:
        for f in sorted(Path(d, condition).glob("seed_*/summary.json")):
            a = Path(d, "adamw", f.parent.name, "summary.json")
            if a.exists():
                out.append(json.loads(a.read_text())["final"]["sel_nll"] - json.loads(f.read_text())["final"]["sel_nll"])
    return out


def build_notebook(pool_dirs: Iterable[str | Path], run_dirs: Iterable[str | Path] = (), rho: float = 0.1, horizon: int = 50) -> str:
    E = collect(pool_dirs)
    if not E:
        raise ValueError("no finished Experiment B pools with the editor's suggestions in the given directories")
    n, T = len(E), E[-1]["T"]
    better = lambda p: p is not None and p > SAME  # noqa: E731
    worse = lambda p: p is not None and p < -SAME  # noqa: E731
    b0 = sum(better(e["g"][0]) for e in E)
    bh = sum(better(e["g"][e["h"]]) for e in E)
    bend = sum(better(e["g"][e["end"]]) for e in E)
    wend = sum(worse(e["g"][e["end"]]) for e in E)
    ends = [e["g"][e["end"]] for e in E if e["g"][e["end"]] is not None]
    twins = [e["twin_end"] for e in E if e["twin_end"] is not None]
    runs = full_runs(run_dirs)
    lines = [
        "# Your track record from earlier experiments",
        "",
        "You have edited this same kind of model before: same model, data, learning rate, rounds and budgets. Each of your "
        "suggestions below was applied to a copy of the model at the update shown, and training then continued to the end "
        f"of training (update {T:,}). Next to it trained a copy with no edit, and a copy with a random edit of the same size "
        "(same matrices and strength, random directions). The numbers compare each copy with the no-edit copy on held-out "
        "text: + means lower loss than not editing, − means higher.",
        "",
        "Only the end of training counts. An edit that helps right after it is made and then fades leaves the model no better "
        "than not editing at all.",
        "",
        "## Summary",
        f"- {n} of your edits were followed to the end of training.",
        f"- Better than no edit (by more than {SAME:.2f}%): right after the edit {b0} of {n}; {E[0]['h']} updates later {bh} of {n}; "
        f"at the end of training {bend} of {n} ({wend} {'was' if wend == 1 else 'were'} worse, the rest about the same).",
        f"- On average your edits ended {fmt(mean(ends)) if ends else 'n/a'} against no edit; their same-size random twins ended "
        f"{fmt(mean(twins)) if twins else 'n/a'}.",
    ]
    if runs:
        lines.append(f"- In {len(runs)} full training runs where the best of your suggestions was kept in every round (judged {horizon} "
                     f"updates later), the model ended {fmt(pct(mean(runs)))} against plain training "
                     f"(better on {sum(r > 0 for r in runs)} of {len(runs)}).")
    lines += ["", ("So far, most of your edits have not lasted to the end of training. Work out from the record below which kinds of "
                   "change faded and which held up, and try changes that would still help at the end.") if bend < n / 2 else
              ("Some of your edits lasted to the end of training. Work out from the record below what the lasting ones have in "
               "common, and build on it."), "", "## Each edit"]
    for e in E:
        pick = f" (kept by the {' and the '.join(e['picked'])})" if e["picked"] else ""
        why = e["why"][:MAX_WHY] + ("…" if len(e["why"]) > MAX_WHY else "")
        size = f", relative size {e['size']:.3f} (cap {rho:g})" if e["size"] is not None else ""
        g = e["g"]
        lines.append(f"- Seed {e['seed']}, update {e['t']:,}, suggestion {e['n']}{pick}: \"{why}\" ({e['matrices']} {'matrix' if e['matrices'] == 1 else 'matrices'}{size})")
        lines.append(("  - training diverged after this edit" if e["diverged"] else
                      f"  - vs no edit: right after {fmt(g[0])} · {e['h']} updates later {fmt(g[e['h']])} · 250 updates later "
                      f"{fmt(g[250])} · at the end {fmt(g[e['end']])}; its random twin at the end {fmt(e['twin_end'])}"))
    return "\n".join(lines) + "\n"
