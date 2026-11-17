"""Paired statistics across seeds (proposal Sec. 5: paired differences, means, SDs,
95% paired t confidence intervals; plus an exact sign-flip permutation test)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np


def t_quantile(p: float, df: int) -> float:
    from scipy import stats

    return float(stats.t.ppf(p, df))


def paired(a: dict[Any, float], b: dict[Any, float], alpha: float = 0.05) -> dict[str, Any]:
    """Statistics of d_s = a_s - b_s over the seeds present in both."""
    keys = sorted(set(a) & set(b), key=lambda k: (str(type(k)), k))
    d = np.array([a[k] - b[k] for k in keys], dtype=np.float64)
    n = len(d)
    out: dict[str, Any] = {"n": n, "seeds": keys, "diffs": d.tolist()}
    if n == 0:
        return out
    out["mean"] = float(d.mean())
    if n >= 2:
        sd = float(d.std(ddof=1))
        se = sd / math.sqrt(n)
        tq = t_quantile(1 - alpha / 2, n - 1)
        if se > 0:
            t, p = out["mean"] / se, _t_pvalue(out["mean"] / se, n - 1)
        elif out["mean"] == 0:  # identical results (e.g. a condition that never accepted an edit)
            t, p = 0.0, 1.0
        else:  # constant non-zero difference
            t, p = math.copysign(math.inf, out["mean"]), 0.0
        out.update(sd=sd, se=se, ci95=[out["mean"] - tq * se, out["mean"] + tq * se], t=t, p_t=p)
    out["p_signflip"] = signflip_pvalue(d)
    out["n_positive"] = int((d > 0).sum())
    return out


def _t_pvalue(t: float, df: int) -> float:
    from scipy import stats

    return float(2 * stats.t.sf(abs(t), df))


def signflip_pvalue(d: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value for H0: symmetric around 0."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n == 0 or n > 20:
        return float("nan")
    obs = abs(d.mean())
    count = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(np.mean(d * np.array(signs))) >= obs - 1e-15:
            count += 1
    return count / 2**n


def describe(values: list[float]) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": len(v),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
        "min": float(v.min()),
        "max": float(v.max()),
    }


def relative_ppl_improvement(nll_method: float, nll_base: float) -> float:
    """(PPL_base - PPL_method) / PPL_base = 1 - exp(nll_method - nll_base)."""
    return 1.0 - math.exp(nll_method - nll_base)
