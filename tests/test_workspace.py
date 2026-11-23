import numpy as np
import pytest
import torch

from tawsp.editor.workspace import TOOL_SPECS, EditorWorkspace
from tawsp.proposers import RoundContext
from tawsp.trainer import Trainer, states_equal

SPEC = [{"matrix": "L0.mlp.fc", "B": "-S[0] * U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 0.5}]


@pytest.fixture
def trainer(cfg, corpus):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(10)
    return tr


@pytest.fixture
def ws(cfg, trainer):
    return EditorWorkspace(RoundContext(trainer, cfg, trainer.step, 0, 3, 5, [], None, tag="t"))


def test_tool_specs_are_closed_schemas():
    for s in TOOL_SPECS:
        assert {"name", "description", "input_schema"} <= set(s)
        assert s["input_schema"]["type"] == "object" and s["input_schema"]["additionalProperties"] is False


def test_inspection_budget(ws, cfg):
    for i in range(cfg.edit.inspection_budget):
        res, err = ws.call("list_matrices", {})
        assert not err
    res, err = ws.call("matrix_stats", {"matrix": "L0.attn.q"})
    assert err and "budget exhausted" in res["error"]
    res, err = ws.call("submit_candidate", {"edits": SPEC, "rationale": "x"})
    assert not err  # submissions are not inspection calls


def test_schema_errors_do_not_charge(ws, cfg):
    res, err = ws.call("read_matrix", {"matrix": "L0.attn.q"})  # missing fields
    assert err and res["budget"]["inspection_calls_left"] == cfg.edit.inspection_budget
    res, err = ws.call("list_matrices", {"bogus": 1})
    assert err and res["budget"]["inspection_calls_left"] == cfg.edit.inspection_budget
    res, err = ws.call("nonexistent_tool", {})
    assert err


def test_read_matrix_limits(ws, cfg):
    cfg.edit.read_max_elements = 64
    res, err = ws.call("read_matrix", {"matrix": "L0.attn.q", "row_start": 0, "row_end": 4, "col_start": 0, "col_end": 16})
    assert not err and len(res["values"]) == 4 and len(res["values"][0]) == 16
    res, err = ws.call("read_matrix", {"matrix": "L0.attn.q", "row_start": 0, "row_end": 16, "col_start": 0, "col_end": 16})
    assert err and "at most" in res["error"]
    res, err = ws.call("read_matrix", {"matrix": "wte", "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 1})
    assert err and "non-editable" in res["error"]


def test_probe_budget_and_isolation(ws, cfg, trainer):
    tr = trainer
    before = tr.snapshot()
    w0 = {k: v.copy() for k, v in ws.weights.items()}
    res, err = ws.call("probe_patch", {"edits": SPEC, "num_batches": 3})
    assert not err and len(res["per_batch"]) == 3 and res["budget"]["probe_batches_left"] == cfg.edit.probe_budget - 3
    assert any(abs(b["delta"]) > 0 for b in res["per_batch"])
    res, err = ws.call("activation_stats", {"batch_index": 1})
    assert not err and res["budget"]["probe_batches_left"] == cfg.edit.probe_budget - 4
    assert len(res["layers"]) == cfg.model.n_layer
    res, err = ws.call("probe_patch", {"edits": SPEC, "num_batches": 5})
    assert err and "remaining probe budget" in res["error"]
    # the probe model is restored exactly and the trainer is untouched
    for n, p in ws._mats.items():
        assert np.array_equal(p.detach().double().numpy(), w0[n])
    assert states_equal(before, tr.snapshot())


def test_submissions(ws, cfg):
    res, err = ws.call("submit_candidate", {"edits": [{"matrix": "L0.mlp.fc", "B": "ones(32, 1)", "A": "ones(1, 16)"}], "rationale": "too big"})
    assert err and "attempt consumed" in res["error"] and res["budget"]["submissions_left"] == 2
    res, err = ws.call("submit_candidate", {"edits": [{"matrix": "L0.mlp.fc", "B": "U[:, 0:3]", "A": "Vt[0:3, :]"}], "rationale": "rank 3"})
    assert err and res["budget"]["submissions_left"] == 1
    res, err = ws.call("submit_candidate", {"edits": SPEC, "rationale": "good"})
    assert not err and res["accepted_as_candidate"] == 0
    assert ws.done and len(ws.candidates) == 1 and len(ws.attempts) == 3
    assert ws.candidates[0].meta["rationale"] == "good"
    res, err = ws.call("list_matrices", {})
    assert err and "round is over" in res["error"]


def test_all_inspection_tools_run(ws):
    for name, args in [
        ("list_matrices", {}),
        ("get_training_diagnostics", {}),
        ("matrix_stats", {"matrix": "L1.attn.o"}),
        ("get_singular_vectors", {"matrix": "L1.mlp.proj", "indices": [0, 1], "side": "both"}),
        ("read_training_examples", {"count": 2}),
    ]:
        res, err = ws.call(name, args)
        assert not err, (name, res)
    diag, _ = ws.call("get_training_diagnostics", {})
    assert diag["step"] == 10 and diag["previous_rounds"] == []
    text = str(diag)
    assert "selection" not in text.lower() and "audit" not in text.lower()


def test_finish(ws):
    res, err = ws.call("finish_round", {"note": "nothing convincing"})
    assert not err and ws.done and ws.candidates == []


def test_integral_floats_cannot_bypass_bounds(ws, cfg):
    res, err = ws.call("probe_patch", {"edits": SPEC, "num_batches": -100.0})
    assert err and res["budget"]["probe_batches_left"] == cfg.edit.probe_budget
    res, err = ws.call("read_training_examples", {"count": 4.0})
    assert err
    res, err = ws.call("probe_patch", {"edits": SPEC, "num_batches": 2.0})
    assert not err and res["budget"]["probe_batches_left"] == cfg.edit.probe_budget - 2


def test_three_matrix_submission_consumes_attempt(ws, cfg):
    three = [{"matrix": n, "B": "U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 0.5} for n in ("L0.attn.q", "L0.attn.k", "L0.attn.v")]
    res, err = ws.call("submit_candidate", {"edits": three, "rationale": "too many"})
    assert err and res["budget"]["submissions_left"] == cfg.edit.max_candidates - 1


def test_unexpected_tool_exceptions_become_error_results(ws):
    res, err = ws.call("probe_patch", {"edits": [{"matrix": "L0.attn.q", "B": "-W.shape", "A": "Vt[0:1, :]"}], "num_batches": 1})
    assert err and "error" in res
    res, err = ws.call("list_matrices", {})
    assert not err  # the workspace keeps working


def test_workspace_holds_no_handle_on_trainer_or_heldout_data(ws):
    from tawsp.data import Corpus, EvalSet
    from tawsp.proposers import RoundContext as RC
    from tawsp.trainer import Trainer as Tr

    seen, stack = set(), [ws]
    while stack:  # walk the workspace's object graph (attributes, containers)
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        assert not isinstance(obj, (Tr, RC, Corpus, EvalSet, torch.optim.Optimizer)), type(obj)
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__") and not isinstance(obj, (torch.nn.Module, torch.Tensor, np.ndarray)):
            stack.extend(vars(obj).values())


def test_submissions_all_refuses_an_early_finish(cfg, trainer):
    """editor.submissions = "all": finish_round is refused while submissions are left; the last one ends the round."""
    import copy

    from tawsp.editor.prompts import render_round_brief, render_system_prompt

    c = copy.deepcopy(cfg)
    c.editor.submissions = "all"
    ws = EditorWorkspace(RoundContext(trainer, c, trainer.step, 0, 3, 5, [], None, tag="t"))
    system, brief = render_system_prompt(ws), render_round_brief(ws)
    assert "Proposing nothing is always acceptable" not in system and "Submit all" in system
    assert "submit all" in brief
    assert "Refused while submissions are left" in ws._spec_by_name["finish_round"]["description"]
    res, err = ws.call("finish_round", {"note": "nothing"})
    assert err and "submission(s) left" in res["error"] and not ws.done
    for k in range(c.edit.max_candidates):
        res, err = ws.call("submit_candidate", {"edits": SPEC, "rationale": f"try {k}"})
        assert not err, res
    assert ws.done and len(ws.candidates) == c.edit.max_candidates
    assert c.hash() != cfg.hash()  # a different recipe

    # the default keeps the v2 text word for word and lets the editor finish with nothing
    ws2 = EditorWorkspace(RoundContext(trainer, cfg, trainer.step, 0, 3, 5, [], None, tag="t"))
    assert "Proposing nothing is always acceptable" in render_system_prompt(ws2)
    res, err = ws2.call("finish_round", {})
    assert not err and ws2.done
