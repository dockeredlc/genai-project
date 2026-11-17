from tawsp.generation import generate, repetition_stats
from tawsp.model import build_model


def test_repetition_stats():
    s = repetition_stats([1, 2, 3, 1, 2, 3, 1, 2, 3])
    assert abs(s["distinct_3"] - 3 / 7) < 1e-12 and abs(s["rep_3"] - 4 / 7) < 1e-12
    assert repetition_stats([1, 2, 3, 4])["rep_1"] == 0.0


def test_generate_greedy_deterministic_and_sampling_seeded(cfg):
    m = build_model(cfg.model, 0)
    a = generate(m, [1, 2, 3], 8, "cpu")
    b = generate(m, [1, 2, 3], 8, "cpu")
    assert a == b and len(a) == 8
    s1 = generate(m, [1, 2, 3], 8, "cpu", temperature=1.0, seed=5)
    s2 = generate(m, [1, 2, 3], 8, "cpu", temperature=1.0, seed=5)
    assert s1 == s2 and all(0 <= t < cfg.model.vocab_size for t in s1)
