from pathlib import Path

import numpy as np
import pytest

from tawsp.config import DataConfig
from tawsp.data import (
    BatchSampler,
    _build_nino,
    probe_indices,
    segment_articles,
    split_validation_articles,
    stream_to_evalset,
)

ROWS = [
    "",
    " = First Article = \n",
    "",
    " Some text . \n",
    " = = A section = = \n",
    " More text . \n",
    " = Second = \n",
    " Body . \n",
    " = Third Article With = Equals = \n",
    " x \n",
]


def test_segment_articles():
    arts = segment_articles(ROWS)
    assert [a.title for a in arts] == ["First Article", "Second", "Third Article With = Equals"]
    assert arts[0].start == 0 and arts[0].end == 6  # leading empty row attached, section heading kept inside
    assert arts[1].start == 6 and arts[-1].end == len(ROWS)
    assert sum(a.end - a.start for a in arts) == len(ROWS)


def test_validation_split_deterministic_disjoint_balanced():
    rng = np.random.default_rng(0)
    titles = [f"Article {i}" for i in range(60)]
    toks = rng.integers(500, 10000, size=60).tolist()
    a = split_validation_articles(titles, toks, "salt")
    b = split_validation_articles(titles, toks, "salt")
    c = split_validation_articles(titles, toks, "other-salt")
    assert a == b and a != c
    assert set(a) == {"selection", "audit"}
    sel = sum(t for t, s in zip(toks, a) if s == "selection")
    aud = sum(t for t, s in zip(toks, a) if s == "audit")
    assert abs(sel - aud) <= max(toks)  # greedy balancing bound


def test_sampler_is_pure_and_covers_each_epoch():
    s1 = BatchSampler(50, 8, seed=7)
    s2 = BatchSampler(50, 8, seed=7)
    for step in (0, 3, 6, 7, 100):
        assert np.array_equal(s1.indices(step), s2.indices(step))
    seen = np.concatenate([s1.indices(k) for k in range(25)])  # 200 samples = 4 epochs
    for e in range(4):
        assert sorted(seen[e * 50 : (e + 1) * 50]) == list(range(50))
    assert not np.array_equal(BatchSampler(50, 8, seed=8).indices(0), s1.indices(0))


def test_epoch_sampler_partial_last_batch():
    s = BatchSampler(50, 8, seed=1, mode="epoch")
    sizes = [len(s.indices(k)) for k in range(7)]
    assert sizes == [8, 8, 8, 8, 8, 8, 2]
    assert sorted(np.concatenate([s.indices(k) for k in range(7)])) == list(range(50))


def test_probe_stream_independent_of_training_order():
    a = probe_indices(1000, 16, 1, "editor-probe", 500, 0)
    assert np.array_equal(a, probe_indices(1000, 16, 1, "editor-probe", 500, 0))
    assert len(set(a.tolist())) == 16
    assert not np.array_equal(a, probe_indices(1000, 16, 1, "editor-probe", 500, 1))


def test_evalset_tail_and_counts():
    es = stream_to_evalset("x", np.arange(70, dtype=np.uint16), context=32)
    assert es.blocks.shape == (2, 32) and es.tail.shape == (1, 6)
    assert es.n_predicted == 2 * 31 + 5 and es.n_tokens == 70
    assert stream_to_evalset("y", np.arange(65, dtype=np.uint16), 32).tail is None  # 1-token tail scores nothing


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class _FakeTok:
    def encode_batch(self, rows):
        return [_Enc(list(range(len(r)))) for r in rows]


def test_nino_group_texts_replica():
    """HF run_clm: per-row truncation at 1024, concatenation per 1000-row map batch, remainder dropped."""
    rows = ["a" * (i % 7) for i in range(2500)] + ["b" * 1500]
    cfg = DataConfig(context=16)
    manifest = {"splits": {}}
    arrays = _build_nino(cfg, _FakeTok(), {"train": rows}, manifest)
    lens = [min(len(r), 1024) for r in rows]
    expected = sum(sum(lens[g : g + 1000]) // 16 for g in range(0, len(rows), 1000))
    assert arrays["train_blocks"].shape == (expected, 16)
    assert manifest["splits"]["train"]["tokens_after_truncation"] == sum(lens)


@pytest.mark.network
def test_wikitext2_split_matches_manifest():
    root = Path("data_cache/processed")
    if not root.exists():
        pytest.skip("WikiText-2 not prepared (run `tawsp prepare-data`)")
    from tawsp.data import prepare_corpus

    c = prepare_corpus(DataConfig(), verbose=False)
    vs = c.manifest["validation_split"]
    assert vs["selection_articles"] + vs["audit_articles"] == 60
    assert c.evals["selection"].n_tokens == vs["selection_tokens"]
    assert c.evals["audit"].n_tokens == vs["audit_tokens"]
    assert c.evals["selection"].n_tokens + c.evals["audit"].n_tokens == c.evals["validation"].n_tokens


def test_cache_key_covers_split_salt_and_revisions():
    from tawsp.data import _cache_dir

    base = _cache_dir(DataConfig())
    assert _cache_dir(DataConfig(split_salt="other")) != base
    assert _cache_dir(DataConfig(dataset_revision="abc")) != base
    assert _cache_dir(DataConfig(tokenizer_revision="abc")) != base
