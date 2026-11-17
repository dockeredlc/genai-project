import math

from tawsp.stats import paired, signflip_pvalue


def test_paired_ci_and_tests():
    a = {1: 1.0, 2: 1.2, 3: 0.9, 4: 1.1, 5: 1.05}
    b = {1: 0.9, 2: 1.0, 3: 0.85, 4: 1.0, 5: 1.0}
    r = paired(a, b)
    assert r["n"] == 5 and abs(r["mean"] - 0.1) < 1e-12
    assert r["ci95"][0] < r["mean"] < r["ci95"][1] and 0 < r["p_t"] < 0.05
    assert abs(r["p_signflip"] - 2 / 32) < 1e-12  # all five positive: the smallest attainable p


def test_identical_runs_are_not_significant():
    a = {s: 6.1 for s in range(5)}
    r = paired(a, dict(a))
    assert r["p_t"] == 1.0 and r["t"] == 0.0 and r["p_signflip"] == 1.0


def test_constant_nonzero_difference():
    r = paired({1: 2.0, 2: 3.0}, {1: 1.0, 2: 2.0})
    assert r["p_t"] == 0.0 and math.isinf(r["t"])
    assert signflip_pvalue([1.0, 1.0]) == 0.5
