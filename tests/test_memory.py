"""Part 4 on Kaggle ran out of memory (Nov 26): a checkpoint right after a Claude round, with the weight path pickled as
numpy. These check the fix: no second checkpoint at a round's update, the large numpy parts saved as tensors (and read
back as numpy, the run unchanged), memory handed back after rounds, and the memory line the run prints."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import tawsp.experiments as ex
from tawsp.experiments import _as_numpy, _as_tensors, run_policy
from tawsp.ui import kaggle_live as K
from tawsp.utils import memory_text, release_memory
from test_steer import steer_cfg


def test_the_large_numpy_parts_go_in_as_tensors_and_come_back_as_numpy(tmp_path) -> None:
    path = {0: {"h.0.attn.q": np.arange(12, dtype=np.float32).reshape(3, 4)}, 100: {"h.0.attn.q": np.ones((3, 4), np.float32)}}
    anchor = {"h.0.attn.q": np.linspace(0, 1, 12).reshape(3, 4)}  # float64, as current_weights gives it
    ex._save_resume(tmp_path / "resume.pt", weight_path=path, anchor_weights=anchor, step=7)
    blob = torch.load(tmp_path / "resume.pt", map_location="cpu", weights_only=False)
    assert torch.is_tensor(blob["weight_path"][100]["h.0.attn.q"]) and torch.is_tensor(blob["anchor_weights"]["h.0.attn.q"])
    back_path, back_anchor = _as_numpy(blob["weight_path"]), _as_numpy(blob["anchor_weights"])
    assert sorted(back_path) == [0, 100] and back_path[0]["h.0.attn.q"].dtype == np.float32
    assert np.array_equal(back_path[0]["h.0.attn.q"], path[0]["h.0.attn.q"])
    assert back_anchor["h.0.attn.q"].dtype == np.float64 and np.array_equal(back_anchor["h.0.attn.q"], anchor["h.0.attn.q"])
    assert isinstance(path[0]["h.0.attn.q"], np.ndarray)  # the run's own dicts are left as they were
    assert _as_numpy(path) is not path and np.array_equal(_as_numpy(path)[0]["h.0.attn.q"], path[0]["h.0.attn.q"])  # older files
    t = _as_tensors({"a": np.zeros(3)})["a"]
    assert torch.is_tensor(t) and t.dtype == torch.float64


@pytest.mark.parametrize("extras", [False, True])
def test_no_second_checkpoint_right_after_a_round(cfg, corpus, tmp_path, monkeypatch, extras) -> None:
    c = steer_cfg(cfg)  # 60 updates, a round every 20
    c.steer.gradients = c.steer.positions = extras
    c.train.resume_every = 10
    saved: list[int] = []
    real = ex._save_resume

    def spy(path, **blob):
        saved.append(int(blob["state"]["step"]))
        return real(path, **blob)

    monkeypatch.setattr(ex, "_save_resume", spy)
    out = run_policy(c, "claude_steer", 2, out_root=tmp_path, corpus=corpus, device="cpu", verbose=False)
    assert [r["step"] for r in out["rounds"]][:2] == [20, 40]
    # one checkpoint per update: before each round at 20 and 40, and the periodic ones in between
    assert saved == sorted(set(saved)) and {10, 20, 30, 40, 50} <= set(saved)


def test_release_memory_changes_nothing_and_memory_text_reads_linux_only() -> None:
    w = torch.arange(6.0)
    release_memory()
    assert torch.equal(w, torch.arange(6.0))
    m = memory_text()
    assert m is None or ("GB now" in m and "at most so far" in m)


def test_the_live_view_reads_the_memory_line() -> None:
    lines = [
        "22:54:21 [GPU 0] start: tawsp study --config c --seeds 301 --conditions claude_steer",
        "[GPU 0] 23:12:41 [Claude, pushes kept (Part 3) · seed 301] update 250 of 2,000 · perplexity 466.2 on held-out text (lower is better)",
        "[GPU 0] 23:21:20 [memory] 9.8 GB now, 21.3 GB at most so far (the machine has 31 GB)",
    ]
    (r,) = K.parse(lines)["runs"]
    assert r["mem"] == {"now": 9.8, "peak": 21.3, "total": 31.0, "t": r["mem"]["t"], "u": 250}
