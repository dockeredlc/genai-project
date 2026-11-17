"""Full pipeline on the tiny synthetic task (CPU, seconds)."""

import json

import pytest

from tawsp.analysis import build_report
from tawsp.config import CONDITIONS
from tawsp.experiments import freeze_protocol, run_compute_matched, run_policy, run_shared, run_test_eval
from tawsp.pilot import pilot_rho
from tawsp.utils import read_json, read_jsonl


@pytest.fixture
def root(tmp_path):
    return tmp_path / "runs"


def test_conditions_and_report(cfg, corpus, root):
    conds = ["adamw", "random_lookahead", "gradient_lookahead", "scripted_lookahead", "random_immediate"]
    sums = {c: run_policy(cfg, c, 0, out_root=root, corpus=corpus, device="cpu", verbose=False) for c in conds}
    T = cfg.train.total_steps
    for c, s in sums.items():
        assert s["final"]["step"] == T
        led = s["ledger"]["buckets"]
        assert led["main_step"]["count"] == T, c
        if CONDITIONS[c]["proposer"] is None:
            assert s["acceptance"]["rounds"] == 0
        else:
            assert s["acceptance"]["rounds"] == 3
            h = 0 if c.endswith("immediate") else cfg.edit.horizon
            n_branches = sum(r["n_candidates"] for r in s["rounds"])  # rejected = all edited branches + noop when an edit wins
            if h:
                assert led["rejected_branch_step"]["count"] == n_branches * h
    rows = read_jsonl(root / "tiny" / "adamw" / "seed_0" / "metrics.jsonl")
    assert rows[0]["phase"] == "init" and rows[-1]["phase"] == "final"
    assert (root / "tiny" / "adamw" / "seed_0" / "snapshots" / "step_20.pt").exists()
    scripted = root / "tiny" / "scripted_lookahead" / "seed_0" / "rounds" / "step_10"
    log = json.loads((scripted / "workspace_log.json").read_text())
    assert log["calls"] and (scripted / "editor_transcript.json").exists()
    # idempotent: second call is a no-op read
    assert run_policy(cfg, "adamw", 0, out_root=root, corpus=corpus, device="cpu", verbose=False) == read_json(root / "tiny" / "adamw" / "seed_0" / "summary.json")

    run_policy(cfg, "adamw", 1, out_root=root, corpus=corpus, device="cpu", verbose=False)
    run_policy(cfg, "random_lookahead", 1, out_root=root, corpus=corpus, device="cpu", verbose=False)
    m = run_compute_matched(cfg, 0, reference="random_lookahead", match="passes", out_root=root, corpus=corpus, device="cpu")
    assert m["extra_updates"] > 0

    shared = run_shared(cfg, 0, "random", out_root=root, corpus=corpus, device="cpu", verbose=False)
    assert shared["immediate_winner"] in range(4) and shared["lookahead_winner"] in range(4)
    kinds = [c["kind"] for c in shared["candidates"]]
    assert kinds.count("pool") == 3 and kinds.count("svd_twin") == 3
    final_u = str(cfg.train.total_steps - cfg.study.shared_step)
    assert all(final_u in c["G_audit"] for c in shared["candidates"])
    # pool is frozen: re-running reuses the same patches
    again = run_shared(cfg, 0, "random", out_root=root, corpus=corpus, device="cpu", force=True, verbose=False)
    assert [c["patch_id"] for c in again["candidates"]] == [c["patch_id"] for c in shared["candidates"]]

    rep = build_report(root / "tiny")
    a = rep["experiment_a"]
    assert a["available"] and {r["condition"] for r in a["rows"]} >= set(conds)
    assert "tawsp_vs_random_lookahead" not in a["pairwise"]  # no TA-WSP runs here
    assert "random" in rep["experiment_b"]
    assert (root / "tiny" / "report.md").read_text().startswith("# TA-WSP results")


def test_pilot_rho(cfg, corpus, root):
    rep = pilot_rho(cfg, seeds=[0, 1], rhos=[0.01, 0.2], out_root=root, corpus=corpus, device="cpu")
    assert [r["rho"] for r in rep["table"]] == [0.01, 0.2]
    big, small = rep["table"][1], rep["table"][0]
    assert big["mean_abs_delta_u0"] > small["mean_abs_delta_u0"]
    assert rep["chosen_rho"] in (None, 0.01, 0.2)
    assert len(rep["records"]) == 2 * 2 * 6


def test_protocol_freeze_and_test_eval(cfg, corpus, root, tmp_path, monkeypatch):
    import tawsp.experiments as ex

    monkeypatch.setattr(ex, "prepare_corpus", lambda c: corpus)
    prot_path = tmp_path / "protocol.json"
    prot = freeze_protocol(cfg, prot_path)
    run_policy(cfg, "adamw", 0, out_root=root, corpus=corpus, device="cpu", protocol=prot, verbose=False)
    other = cfg.copy()
    other.edit.rho = 0.123
    with pytest.raises(RuntimeError, match="protocol violation"):
        run_policy(other, "adamw", 1, out_root=root, corpus=corpus, device="cpu", protocol=prot, verbose=False)
    with pytest.raises(RuntimeError, match="confirm"):
        run_test_eval(cfg, prot_path, out_root=root, device="cpu")
    res = run_test_eval(cfg, prot_path, out_root=root, device="cpu", confirm_frozen=True)
    assert res["runs"] and res["runs"][0]["test_nll"] > 0


def test_stale_results_are_not_reused(cfg, corpus, root):
    run_policy(cfg, "adamw", 3, out_root=root, corpus=corpus, device="cpu", verbose=False)
    other = cfg.copy()
    other.optim.lr = 1e-3
    with pytest.raises(RuntimeError, match="different config"):
        run_policy(other, "adamw", 3, out_root=root, corpus=corpus, device="cpu", verbose=False)
    s = run_policy(other, "adamw", 3, out_root=root, corpus=corpus, device="cpu", verbose=False, force=True)
    assert s["config_hash"] == other.hash()
    assert any((root / "tiny" / "adamw" / "_archive").iterdir())  # the old run was archived, not deleted


def test_resume_after_failed_round_is_bit_exact(cfg, corpus, root, monkeypatch):
    import torch

    import tawsp.proposers as P

    ref = run_policy(cfg, "random_lookahead", 4, out_root=root / "ref", corpus=corpus, device="cpu", verbose=False)
    real = P.RandomProposer.propose

    def outage_at_20(self, ctx):
        if ctx.step == 20:
            raise RuntimeError("simulated API outage")
        return real(self, ctx)

    monkeypatch.setattr(P.RandomProposer, "propose", outage_at_20)
    with pytest.raises(RuntimeError, match="outage"):
        run_policy(cfg, "random_lookahead", 4, out_root=root / "res", corpus=corpus, device="cpu", verbose=False)
    run_dir = root / "res" / "tiny" / "random_lookahead" / "seed_4"
    assert (run_dir / "resume.pt").exists() and not (run_dir / "summary.json").exists()
    monkeypatch.setattr(P.RandomProposer, "propose", real)
    out = run_policy(cfg, "random_lookahead", 4, out_root=root / "res", corpus=corpus, device="cpu", verbose=False)
    assert out["resumed"] and not (run_dir / "resume.pt").exists()
    a = torch.load(root / "ref" / "tiny" / "random_lookahead" / "seed_4" / "final_model.pt")
    b = torch.load(run_dir / "final_model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    strip = lambda rows: [(r["step"], r["phase"], r["sel_nll"], r["audit_nll"]) for r in rows]  # noqa: E731
    assert strip(read_jsonl(run_dir / "metrics.jsonl")) == strip(read_jsonl(root / "ref" / "tiny" / "random_lookahead" / "seed_4" / "metrics.jsonl"))
    assert out["acceptance"] == ref["acceptance"]
    assert out["ledger"]["student_updates"] == ref["ledger"]["student_updates"]


def test_study_continues_after_a_failed_run(cfg, corpus, root, monkeypatch):
    import torch

    import tawsp.experiments as ex

    real = ex.run_policy

    def flaky(cfg_, cond, seed, **kw):
        if cond == "random_lookahead":
            raise RuntimeError("boom")
        return real(cfg_, cond, seed, **kw)

    monkeypatch.setattr(ex, "run_policy", flaky)
    monkeypatch.setattr(ex, "_setup", lambda c, corp, dev: (corpus, torch.device("cpu")))
    with pytest.raises(RuntimeError, match=r"1 run\(s\) failed"):
        ex.run_study(cfg, ["random_lookahead", "adamw"], [5], out_root=root)
    assert (root / "tiny" / "adamw" / "seed_5" / "summary.json").exists()
    assert (root / "tiny" / "failures.jsonl").exists()


def test_shared_respects_significance_gate_and_config(cfg, corpus, root):
    cfg.edit.tie_z = 1e9  # nothing can clear this bar
    s = run_shared(cfg, 0, "random", out_root=root, corpus=corpus, device="cpu", verbose=False)
    assert s["immediate_winner"] == 0 and s["lookahead_winner"] == 0 and s["base_state_sha256"]
    other = cfg.copy()
    other.edit.tie_z = 0.0
    with pytest.raises(RuntimeError, match="different config"):
        run_shared(other, 0, "random", out_root=root, corpus=corpus, device="cpu", verbose=False)
    again = run_shared(other, 0, "random", out_root=root, corpus=corpus, device="cpu", force=True, verbose=False)
    # the frozen pool survives --force when the base checkpoint is unchanged
    assert [c["patch_id"] for c in again["candidates"]] == [c["patch_id"] for c in s["candidates"]]
