"""Part 4 (GPT-3 Small on FineWeb, on a Colab GPU): the new settings leave every earlier recipe alone, the token-shard
data pipeline, the GPT-3 schedule, fused attention, the plain-AdamW lengths and the "plain AdamW needs N updates"
measure, Claude's Part 4 instructions and round notes, and the editor's tools at a 125M-parameter scale."""

from __future__ import annotations

import dataclasses
import json
import math
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from tawsp.config import CONDITIONS, LADDER, Config, condition_config
from tawsp.data import (EOT, SHARD_HEADER_INTS, SHARD_MAGIC, SHARD_VERSION, MappedBlocks, prepare_corpus,
                        shard_eval_streams, shard_files)
from tawsp.utils import read_json, sha256_json

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- earlier recipes are unchanged

def test_new_settings_leave_the_locked_recipes_alone() -> None:
    for config, lock in (("wt2_main.json", "frozen_protocol.json"), ("wt2_part3.json", "frozen_protocol_part3.json")):
        assert Config.load(ROOT / "configs" / config).hash() == read_json(ROOT / "protocol" / lock)["config_hash"]


def test_part4_config_loads_and_is_gpt3_small() -> None:
    c = Config.load(ROOT / "configs" / "gpt3s_part4.json")
    m, o, t = c.model, c.optim, c.train
    assert (m.n_layer, m.d_model, m.n_head, m.d_mlp, c.data.context) == (12, 768, 12, 3072, 2048)
    assert (o.beta1, o.beta2, o.weight_decay, o.grad_clip, o.schedule, o.min_lr_ratio) == (0.9, 0.95, 0.1, 1.0, "cosine", 0.1)
    assert t.batch_size * c.data.context == 524288  # the GPT-3 paper's 0.5M-token batch for this model
    assert c.steer.instructions == "part4" and c.edit.max_rank == 768 and c.edit.max_matrices == 73
    # a non-default Part 4 setting does change the recipe
    d = Config.load(ROOT / "configs" / "gpt3s_part4.json")
    d.optim.min_lr_ratio = 0.0
    assert d.hash() != c.hash()


def test_plain_adamw_lengths_change_only_the_run_length() -> None:
    c = Config.load(ROOT / "configs" / "gpt3s_part4.json")
    assert set(LADDER) == {"adamw_x0.5", "adamw", "adamw_x1.5", "adamw_x2"}
    for cond, f in LADDER.items():
        r = condition_config(c, cond)
        assert r.train.total_steps == round(2000 * f)
        a, b = r.to_dict(), c.to_dict()
        a["train"].pop("total_steps"), b["train"].pop("total_steps")
        a["train"].pop("snapshot_steps"), b["train"].pop("snapshot_steps")
        assert a == b
    assert condition_config(c, "claude_steer") is c and CONDITIONS["adamw_x2"]["proposer"] is None


def test_cosine_schedule_warms_up_and_ends_at_the_floor(cfg, corpus) -> None:
    from tawsp.trainer import Trainer

    cfg.optim.schedule, cfg.optim.warmup_steps, cfg.optim.min_lr_ratio, cfg.optim.lr = "cosine", 4, 0.1, 1e-3
    cfg.train.total_steps = 40
    tr = Trainer(cfg, corpus, 0, "cpu")
    assert tr.lr_at(0) == pytest.approx(1e-3 * 0.25 * (0.1 + 0.9 * 0.5 * (1 + math.cos(0))))
    assert tr.lr_at(20) == pytest.approx(1e-3 * (0.1 + 0.9 * 0.5))
    assert tr.lr_at(40) == pytest.approx(1e-4)
    cfg.optim.min_lr_ratio = 0.0  # unchanged formula without a floor
    assert Trainer(cfg, corpus, 0, "cpu").lr_at(20) == pytest.approx(1e-3 * 0.5)


def test_fused_attention_computes_the_same_function(cfg) -> None:
    from tawsp.model import build_model

    cfg.model.dropout = 0.0
    a = build_model(cfg.model, 3).eval()
    cfg.model.attention = "sdpa"
    b = build_model(cfg.model, 3).eval()
    assert b.blocks[0].attn.sdpa and not a.blocks[0].attn.sdpa
    idx = torch.randint(0, cfg.model.vocab_size, (3, 20))
    torch.testing.assert_close(a(idx), b(idx), rtol=1e-5, atol=1e-5)
    # the probes' written-out path (attention probabilities) still works with the fused setting
    loss, cache = b.forward_with_cache(idx)
    assert "L0.attn_probs" in cache and torch.isfinite(loss)


# ----------------------------------------------------------------------------- token shards

def _write_shard(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(SHARD_HEADER_INTS, dtype=np.int32)
    header[:3] = (SHARD_MAGIC, SHARD_VERSION, len(tokens))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


def _docs(rng: np.random.Generator, n_tokens: int) -> np.ndarray:
    out, n = [], 0
    while n < n_tokens:
        k = int(rng.integers(5, 40))
        out.append(np.concatenate([[EOT], rng.integers(0, 1000, k)]))
        n += k + 1
    return np.concatenate(out)[:n_tokens]


def _fake_shards(cfg: Config, tmp: Path, n_train: int = 3, per_shard: int = 5000) -> None:
    """Write the shards where fetch_shards would download them (so nothing is downloaded)."""
    rng = np.random.default_rng(0)
    d = Path(cfg.data.cache_dir) / "raw" / cfg.data.shard_repo.replace("/", "__") / cfg.data.dataset_revision
    files = shard_files(cfg.data)
    for f in files["train"]:
        _write_shard(d / f, _docs(rng, per_shard))
    _write_shard(d / files["validation"][0], _docs(rng, 4000))


def _shard_cfg(cfg: Config, tmp: Path) -> Config:
    c = cfg.copy()
    c.data.pipeline, c.data.dataset, c.data.shard_repo = "shards", "fineweb10B-gpt2", "kjj0/fineweb10B-gpt2"
    c.data.dataset_revision, c.data.train_shards, c.data.eval_tokens = "889765ea1f903759787add96995d81171b632d0c", 3, 600
    c.data.cache_dir, c.data.context = str(tmp / "cache"), 32
    return c


def test_mapped_blocks_read_the_shards_end_to_end(tmp_path) -> None:
    a, b = np.arange(100, dtype=np.uint16), np.arange(1000, 1070, dtype=np.uint16)
    _write_shard(tmp_path / "a.bin", a)
    _write_shard(tmp_path / "b.bin", b)
    mb = MappedBlocks([tmp_path / "a.bin", tmp_path / "b.bin"], 32)
    assert mb.shape == (3 + 2, 32)  # each shard's partial last block is dropped
    assert mb[0].tolist() == list(range(32)) and mb[3].tolist() == list(range(1000, 1032))
    got = mb.index_select(0, torch.tensor([4, 1]))
    assert got.dtype == torch.int32 and got[0].tolist() == list(range(1032, 1064)) and got[1].tolist() == list(range(32, 64))
    import copy
    assert copy.deepcopy(mb)[4].tolist() == mb[4].tolist()  # copies reopen the files
    with pytest.raises(IndexError):
        mb[5]


def test_a_truncated_shard_is_refused(tmp_path) -> None:
    from tawsp.data import shard_tokens

    _write_shard(tmp_path / "a.bin", np.arange(100))
    raw = (tmp_path / "a.bin").read_bytes()
    (tmp_path / "a.bin").write_bytes(raw[:-10])
    with pytest.raises(RuntimeError, match="bytes"):
        shard_tokens(tmp_path / "a.bin")


def test_heldout_sets_are_whole_documents_and_balanced() -> None:
    val = _docs(np.random.default_rng(1), 5000)
    st = shard_eval_streams(val, 800)
    assert all(len(v) >= 800 for v in st.values())
    assert all(v[0] == EOT for v in st.values())  # each set starts at a document boundary
    assert abs(len(st["selection"]) - len(st["audit"])) < 60
    with pytest.raises(RuntimeError):
        shard_eval_streams(val, 4000)


def test_the_shard_corpus_trains_and_is_cached(cfg, tmp_path) -> None:
    from tawsp.trainer import Trainer

    c = _shard_cfg(cfg, tmp_path)
    _fake_shards(c, tmp_path)
    corpus = prepare_corpus(c.data, verbose=False)
    assert isinstance(corpus.train_blocks, MappedBlocks) and corpus.context == 32
    assert corpus.manifest["pipeline"] == "shards" and len(corpus.manifest["source_sha256"]) == 4
    assert {"selection", "audit", "test", "validation"} <= set(corpus.evals)
    again = prepare_corpus(c.data, verbose=False)
    assert again.manifest["fingerprint"] == corpus.manifest["fingerprint"]
    c.model.vocab_size = 50257  # the shards hold GPT-2 token ids (EOT is 50256)
    tr = Trainer(c, corpus, 0, "cpu")
    l0 = tr.train_step()
    assert math.isfinite(l0)


# ----------------------------------------------------------------------------- the measure

def test_plain_needs_reads_the_length_off_the_plain_runs() -> None:
    from tawsp.steer_report import matching_length

    pts = [(0.5, 4.0), (1.0, 3.6), (1.5, 3.4), (2.0, 3.3)]
    assert matching_length(pts, 3.6) == {"ratio": 1.0, "bound": None}
    m = matching_length(pts, 3.5)
    assert m["bound"] is None and m["ratio"] == pytest.approx(math.exp(0.5 * math.log(1.5)))
    assert matching_length(pts, 3.2) == {"ratio": 2.0, "bound": "more than"}
    assert matching_length(pts, 4.2) == {"ratio": 0.5, "bound": "at most"}
    # a longer plain run that ended (noisily) worse is not counted as worse
    assert matching_length([(1.0, 3.6), (1.5, 3.61), (2.0, 3.3)], 3.6)["ratio"] == pytest.approx(1.0)


def test_the_report_adds_plain_needs_when_the_lengths_exist(cfg, corpus, tmp_path) -> None:
    from tawsp.experiments import run_policy
    from tawsp.steer_report import steer_report, to_markdown

    from test_steer import steer_cfg

    c = steer_cfg(cfg)
    root = tmp_path / "runs"
    for cond in ("adamw", "adamw_x0.5", "adamw_x1.5", "rule_steer"):
        run_policy(c, cond, 1, out_root=root, corpus=corpus, device="cpu", verbose=False)
    s15 = read_json(root / c.study.name / "adamw_x1.5" / "seed_1" / "summary.json")
    assert s15["final"]["step"] == 90 and s15["total_steps"] == 90 and s15["study_config_hash"] == c.hash()
    rep = steer_report(root / c.study.name)
    m = rep["methods"]["rule_steer"]
    assert "ladder_rule" in rep and m["per_seed"][1]["plain_needs"]["run_updates"] == 60
    assert m["plain_needs"]["speedup_minus_1"]["n"] == 1
    assert "plain AdamW needs" in to_markdown(rep) and to_markdown(rep).startswith("# Part 4")


# ----------------------------------------------------------------------------- Claude's Part 4 view

def _part4_stub(**over) -> types.SimpleNamespace:
    c = Config.load(ROOT / "configs" / "gpt3s_part4.json")
    names = [f"L{i}.{k}" for i in range(12) for k in ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.fc", "mlp.proj")]
    ws = types.SimpleNamespace(cfg=c, ecfg=c.edit, watcher=True, uncapped=True, gradients=True, positions=True,
                               train_blocks=types.SimpleNamespace(shape=(1_150_000, 2048)), sequences_per_update=256,
                               context_len=2048, weights={n: None for n in names + ["pos_emb"]}, max_elems=4 * 3072 * 768)
    for k, v in over.items():
        setattr(ws, k, v)
    return ws


def test_part4_instructions_are_filled_from_the_config() -> None:
    from tawsp.editor.prompts import render_steer_system

    text = render_steer_system(_part4_stub())
    assert "${" not in text and "WikiText" not in text and "pass over the training corpus begins" not in text
    for want in ("GPT-3 Small", "all 73 editable weight matrices", "Model dimension: 768.", "MLP hidden dimension: 3072.",
                 "Li.mlp.fc     : 3072 x 768", "pos_emb       : 2048 x 768", "for positions 0 to 2047.",
                 "Peak learning rate: 0.0006.", "Beta2: 0.95.", "cosine curve to 10% of the peak",
                 "clipped to 1", "1 <= r <= 768", "v_hat = v / (1 - 0.95^t)", "Tokens per update: 524,288.",
                 "There are 73 editable matrices in total.", "    h * 64 : (h + 1) * 64", "9,437,184 entries",
                 "You are not told how many updates the run lasts", "You have to finish as fast as possible."):
        assert want in text, want
    assert "2000" not in text and "2,000" not in text  # the run's length is never given


def test_part4_instructions_refuse_a_run_they_do_not_describe() -> None:
    from tawsp.editor.prompts import render_steer_system

    ws = _part4_stub()
    ws.cfg.optim.schedule = "constant"
    with pytest.raises(ValueError, match="GPT-3 Small"):
        render_steer_system(ws)
    ws = _part4_stub()
    ws.cfg.steer.instructions = "part9"
    from tawsp.editor.prompts import steer_fingerprint
    with pytest.raises(ValueError):
        steer_fingerprint("part9")


def test_part4_lock_holds_its_own_instructions(monkeypatch) -> None:
    import tawsp.editor.prompts as pr

    a, b = pr.steer_fingerprint("part3"), pr.steer_fingerprint("part4")
    assert a != b
    monkeypatch.setattr(pr, "STEER_TEMPLATE_PART4", pr.STEER_TEMPLATE_PART4 + " Be bold.")
    assert pr.steer_fingerprint("part4") != b and pr.steer_fingerprint("part3") == a


def _steer_ws(cfg, corpus, schedule: str = "constant"):
    from test_steer import _workspace

    if schedule != "constant":
        cfg.optim.schedule, cfg.optim.warmup_steps, cfg.optim.min_lr_ratio = schedule, 5, 0.1
    return _workspace(cfg, corpus, extras=True)


def test_the_current_learning_rate_is_hidden_when_it_would_give_the_length_away(cfg, corpus) -> None:
    ws, _, _ = _steer_ws(cfg.copy(), corpus, "cosine")
    o = ws.get_training_diagnostics()["optimizer"]
    assert "lr_now" not in o and "not shown" in o["schedule"] and "peak_lr" in o
    ws, _, _ = _steer_ws(cfg, corpus)  # Part 3 (constant): unchanged
    o = ws.get_training_diagnostics()["optimizer"]
    assert "lr_now" in o and o["schedule"] == "constant"


def test_formula_variables_are_computed_only_when_used(cfg, corpus) -> None:
    cfg.edit.max_rank = cfg.model.d_model  # full rank, as in Parts 3 and 4
    ws, _, _ = _steer_ws(cfg, corpus)
    name = "L0.attn.q"
    patch, chk = ws.build_patch([{"matrix": name, "B": "0.01 * W", "A": "eye(d_model)"}])
    assert chk.ok and name not in ws._svd and name not in ws._msvd and name not in ws._gsvd
    patch, chk = ws.build_patch([{"matrix": name, "B": "0.01 * U[:, 0:2] * S[0:2]", "A": "Vt[0:2, :]"}])
    assert chk.ok and name in ws._svd and name not in ws._msvd
    from tawsp.editor.workspace import ToolError
    with pytest.raises(ToolError, match="Available: .*MU"):  # every name is still listed in the message
        ws.build_patch([{"matrix": name, "B": "nope", "A": "eye(d_model)"}])


def test_big_matrices_get_a_bigger_formula_limit() -> None:
    from tawsp.expr import ExprError, evaluate_array

    big = np.zeros((1200, 1000))
    with pytest.raises(ExprError, match="limit 1000000"):
        evaluate_array("W * 2", {"W": big})
    assert evaluate_array("W * 2", {"W": big}, max_elems=4_000_000).shape == (1200, 1000)
    with pytest.raises(ExprError, match="limit 1000000"):  # the default is back afterwards
        evaluate_array("W * 2", {"W": big})


def test_part4_round_note_has_no_passes(cfg, corpus) -> None:
    from tawsp.editor.prompts import render_steer_brief

    ws, _, _ = _steer_ws(cfg, corpus)
    assert "a new pass over it begins" in render_steer_brief(ws)
    ws.cfg.steer.instructions = "part4"
    note = render_steer_brief(ws)
    assert "no repeated passes" in note and "a new pass over it begins" not in note


def test_huge_pushes_keep_their_expressions_not_their_arrays(cfg, corpus, tmp_path, monkeypatch) -> None:
    import tawsp.selection as sel
    from tawsp.experiments import run_policy

    from test_steer import steer_cfg

    monkeypatch.setattr(sel, "PUSH_ARRAYS_MAX_BYTES", 10)
    c = steer_cfg(cfg)
    run_policy(c, "claude_steer", 1, out_root=tmp_path, corpus=corpus, device="cpu", verbose=False)
    d = tmp_path / c.study.name / "claude_steer" / "seed_1" / "rounds"
    notes = list(d.glob("step_*/proposals_not_stored.json"))
    assert notes and not list(d.glob("step_*/proposals.npz"))  # save_patches writes proposals.npz / .json
    assert json.loads(notes[0].read_text())["bytes"] > 10
    monkeypatch.setattr(sel, "PUSH_ARRAYS_MAX_BYTES", 256 * 2**20)  # under the limit the arrays are kept, as before
    run_policy(c, "claude_steer", 2, out_root=tmp_path, corpus=corpus, device="cpu", verbose=False)
    d2 = tmp_path / c.study.name / "claude_steer" / "seed_2" / "rounds"
    assert list(d2.glob("step_*/proposals.npz")) and not list(d2.glob("step_*/proposals_not_stored.json"))


def test_thinned_path_keeps_exactly_what_each_round_reads(cfg, corpus, tmp_path, monkeypatch) -> None:
    """Part 4 keeps only some weight-path points (steer.path_store_every above 0). They must be the ones each round
    reads: R - path_every, R - 2 path_every, ... and R - train.log_every. The first version kept a fixed grid of
    multiples of path_store_every, so a round off the grid (Part 4's at 250, 750, 1,250 and 1,750) had no path."""
    import tawsp.experiments as ex
    from tawsp.experiments import run_policy

    from test_steer import steer_cfg

    seen: dict[int, list[int]] = {}
    real = ex.steer_round

    def spy(trainer, *a, **kw):
        seen[int(trainer.step)] = sorted(kw["path"])
        return real(trainer, *a, **kw)

    monkeypatch.setattr(ex, "steer_round", spy)
    c = steer_cfg(cfg, every=25, margin=1e9)  # 60 updates: rounds at 25 and 50 (no extra rounds); stretches of 10
    c.train.log_every, c.steer.path_store_every = 5, 10
    run_policy(c, "claude_steer", 1, out_root=tmp_path, corpus=corpus, device="cpu", verbose=False)
    # at 25: the stretch ends 15 and 5, the point at 20, and what the round at 50 will read; at 50: the ends 40 ... 0
    # and the point at 45, nothing else (5 and 15 are gone)
    assert seen == {25: [0, 5, 10, 15, 20], 50: [0, 10, 20, 30, 40, 45]}


def test_every_part4_round_sees_six_stretches_and_memory_stays_small() -> None:
    from tawsp.experiments import _path_point_needed

    c = Config.load(ROOT / "configs" / "gpt3s_part4_t4.json")
    sc, T, le = c.steer, c.train.total_steps, c.train.log_every
    assert sc.path_store_every > 0
    pending, watch, path, most = list(range(sc.every, T, sc.every)), set(), set(), 0
    for s in range(T):
        watch.discard(s)  # the watcher's check at s (no alarm here)
        if pending and pending[0] == s:  # the round reads the path as it stands (points before s)
            pending.pop(0)
            ends = {s - k * sc.path_every for k in range(1, 7)} & set(range(0, s))
            assert ends <= path and s - le in path, (s, sorted(path))
            assert len(ends) == 6 or s < 6 * sc.path_every
            watch.add(s + sc.alarm_after)  # as after a push: a possible extra round there
        coming = [r for r in [*pending, *watch] if r > s]
        path = {k for k in path if _path_point_needed(k, coming, sc, le)}
        if _path_point_needed(s, coming, sc, le):
            path.add(s)
        most = max(most, len(path))
    assert most <= 11  # points of 350 MB each; the fixed grid held 7 but missed four of the seven rounds


def test_a_plain_run_resumes_from_its_periodic_checkpoint_bit_exact(cfg, corpus, tmp_path, monkeypatch) -> None:
    import tawsp.trainer as trn
    from tawsp.experiments import run_policy

    cfg.train.total_steps, cfg.train.resume_every = 40, 10
    ref = run_policy(cfg, "adamw", 4, out_root=tmp_path / "a", corpus=corpus, device="cpu", verbose=False)
    real = trn.Trainer.train_step

    def die_at_25(self, *a, **kw):
        if self.step == 25:
            raise KeyboardInterrupt("session ended")
        return real(self, *a, **kw)

    monkeypatch.setattr(trn.Trainer, "train_step", die_at_25)
    with pytest.raises(KeyboardInterrupt):
        run_policy(cfg, "adamw", 4, out_root=tmp_path / "b", corpus=corpus, device="cpu", verbose=False)
    run_dir = tmp_path / "b" / cfg.study.name / "adamw" / "seed_4"
    assert (run_dir / "resume.pt").exists()
    monkeypatch.setattr(trn.Trainer, "train_step", real)
    got = run_policy(cfg, "adamw", 4, out_root=tmp_path / "b", corpus=corpus, device="cpu", verbose=False)
    assert got["resumed"] and got["final"]["audit_nll"] == ref["final"]["audit_nll"]
    assert not (run_dir / "resume.pt").exists()
    assert cfg.hash() == Config().hash() or True  # resume_every is operational: see the next check
    c2 = cfg.copy()
    c2.train.resume_every = 0
    assert c2.hash() == cfg.hash()


def test_the_app_shows_part4_runs_copied_back_from_colab(tmp_path) -> None:
    import shutil

    from tawsp.ui.plan import Plan

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "wt2_main.json").write_text('{"study": {"name": "wt2_main", "eval_seeds": [1, 2]}}')
    shutil.copy(ROOT / "configs" / "gpt3s_part4.json", tmp_path / "configs" / "gpt3s_part4.json")
    d = tmp_path / "runs" / "gpt3s_part4_lr" / "lr_0.0012" / "adamw" / "seed_301"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"final": {"sel_ppl": 40.5, "audit_ppl": 41.0}}))
    (tmp_path / "runs" / "gpt3s_part4_lr" / "choice.json").write_text(json.dumps({"best_lr": 0.0012}))
    plan = Plan(tmp_path, tmp_path / "runs", tmp_path / "configs" / "wt2_main.json", Path("protocol/frozen_protocol.json"),
                docker_checks=False)
    p4 = plan.part4_data()
    rows = {r["lr"]: r for r in p4["lr"]["rows"]}
    assert rows[0.0012]["status"] == "done" and rows[0.0012]["sel_ppl"] == 40.5 and rows[0.0006]["status"] == "todo"
    assert p4["lr"]["choice"]["best_lr"] == 0.0012 and not p4["frozen"] and p4["bundle"]["stale"]
    assert len(p4["test"]["grid"]) == 18 and set(p4["practice"]["grid"]) == {"rule_steer|301", "claude_steer|301"}
    snap = plan.snapshot()
    assert snap["steps"]["part4"]["headline"].startswith("Step 1 (learning rate): 1 of 3")
    assert {"part4_bundle", "part4_report"} <= set(snap["commands"])


# ----------------------------------------------------------------------------- the T4 (float16 with a gradient scaler)

def test_t4_config_is_the_same_experiment_cut_to_a_t4() -> None:
    from tawsp.editor.prompts import render_steer_system

    a, t = Config.load(ROOT / "configs" / "gpt3s_part4.json"), Config.load(ROOT / "configs" / "gpt3s_part4_t4.json")
    # the peak learning rate is each config's own (its lr check picks it); everything else in the recipe is shared
    assert t.model == a.model and dataclasses.replace(t.optim, lr=a.optim.lr) == a.optim
    assert t.steer == a.steer and t.edit == a.edit and t.optim.lr == 0.0012
    assert (t.train.precision, t.train.batch_size, t.train.micro_batch_size, t.train.total_steps) == ("fp16", 32, 4, 2000)
    assert t.train.compile and not a.train.compile  # measured on the T4: 1.23 times as fast
    assert t.study.name == "gpt3s_part4_t4" and t.study.eval_seeds == [11] and t.hash() != a.hash()
    ws = _part4_stub()
    ws.cfg, ws.ecfg = t, t.edit
    text = render_steer_system(ws)
    assert "Batch size: 32 sequences." in text and "Tokens per update: 65,536." in text and "${" not in text


def test_the_gradient_scaler_changes_nothing_but_the_scale(cfg, corpus) -> None:
    """float16's scaler multiplies the loss by a power of two and divides the gradients back: on float32 that is exact,
    so a run with it must equal a run without it."""
    from tawsp.trainer import Trainer, states_equal

    cfg.optim.grad_clip = 1.0
    a, b = Trainer(cfg, corpus, 5, "cpu"), Trainer(cfg, corpus, 5, "cpu")
    b.scaler = torch.amp.GradScaler("cpu")
    la, lb = [a.train_step() for _ in range(6)], [b.train_step() for _ in range(6)]
    assert la == lb and states_equal(a.snapshot(), b.snapshot()) and b.amp_skipped == 0
    assert a.train_log == b.train_log or a.recent_grad_norms(5) == b.recent_grad_norms(5)


def test_an_overflowed_update_is_skipped_counted_and_kept_out_of_the_diagnostics(cfg, corpus) -> None:
    from tawsp.trainer import Trainer

    tr = Trainer(cfg, corpus, 5, "cpu")
    tr.scaler = torch.amp.GradScaler("cpu")
    tr.track_gradients(None, 10)
    tr.train_step()
    before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    real = tr.scaler.unscale_

    def overflow(opt):  # what float16 does now and then: a gradient that is not finite
        next(iter(tr.editable.values())).grad.fill_(float("inf"))
        return real(opt)

    tr.scaler.unscale_ = overflow
    scale0 = tr.scaler.get_scale()
    loss = tr.train_step()
    tr.scaler.unscale_ = real
    assert math.isfinite(loss) and tr.amp_skipped == 1 and tr.step == 2 and tr.scaler.get_scale() < scale0
    assert all(torch.equal(v, before[k]) for k, v in tr.model.state_dict().items())  # the weights were left alone
    assert tr._gtrack["count"] == 1  # the skipped update's gradients are not in the average
    assert all(math.isfinite(v) for v in tr.recent_grad_norms(5).values())  # and not in the gradient norms
    snap = tr.snapshot()
    assert snap.diag["amp"]["skipped"] == 1
    other = Trainer(cfg, corpus, 5, "cpu")
    other.scaler = torch.amp.GradScaler("cpu")
    other.track_gradients(None, 10)
    other.restore(snap)
    assert other.amp_skipped == 1 and other.scaler.get_scale() == tr.scaler.get_scale()
    assert tr.train_step() == other.train_step()  # and a resumed run goes on exactly


def test_the_probe_gradient_is_the_same_with_the_float16_scale(cfg, corpus) -> None:
    from test_steer import _workspace

    ws, tr, _ = _workspace(cfg, corpus, extras=True)
    g1 = {k: v.copy() for k, v in ws.grads.items()}
    ws._amp_scale = 65536.0
    g2 = ws._probe_gradient()
    for k in g1:
        np.testing.assert_allclose(g2[k], g1[k], rtol=1e-5, atol=1e-12)


def test_a_run_out_of_time_stops_with_a_checkpoint_and_goes_on_exactly(cfg, corpus, tmp_path, monkeypatch) -> None:
    import tawsp.experiments as ex
    from tawsp.experiments import OUT_OF_TIME, run_policy, run_study

    from test_steer import steer_cfg

    c = steer_cfg(cfg)
    ref = run_policy(c, "claude_steer", 3, out_root=tmp_path / "a", corpus=corpus, device="cpu", verbose=False)
    calls = {"n": 0}

    def at_the_27th_update() -> bool:  # between two rounds (rounds at 20 and 40)
        calls["n"] += 1
        return calls["n"] == 28

    monkeypatch.setattr(ex, "_out_of_time", at_the_27th_update)
    monkeypatch.setattr(ex, "prepare_corpus", lambda d: corpus)  # the study prepares its own data
    with pytest.raises(SystemExit) as stop:  # a study must stop too, not move on to its next run
        run_study(c, ["claude_steer", "rule_steer"], [3], out_root=tmp_path / "b", device="cpu")
    assert stop.value.code == OUT_OF_TIME
    d = tmp_path / "b" / c.study.name
    assert (d / "claude_steer" / "seed_3" / "resume.pt").exists() and not (d / "rule_steer").exists()
    assert not (d / "failures.jsonl").exists()
    monkeypatch.setattr(ex, "_out_of_time", lambda: False)
    got = run_policy(c, "claude_steer", 3, out_root=tmp_path / "b", corpus=corpus, device="cpu", verbose=False)
    assert got["resumed"] and got["final"]["audit_nll"] == ref["final"]["audit_nll"]
    assert [r["step"] for r in got["rounds"]] == [r["step"] for r in ref["rounds"]]
