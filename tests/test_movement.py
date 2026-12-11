"""The editor's movement tool, the M / MU / MS / MVt expression variables, and config-rendered specs and prompt."""

import numpy as np
import pytest

from tawsp.editor.prompts import render_round_brief, render_system_prompt
from tawsp.editor.workspace import INSPECTION_TOOLS, TOOL_SPECS, EditorWorkspace
from tawsp.patches import current_weights
from tawsp.proposers import RoundContext
from tawsp.trainer import Trainer


@pytest.fixture
def moved(cfg, corpus):
    tr = Trainer(cfg, corpus, 0, "cpu")
    tr.run_steps(4)
    W_prev = current_weights(tr.model)
    tr.run_steps(6)
    return tr, W_prev


def _ws(cfg, tr, W_prev=None, anchor=4):
    return EditorWorkspace(RoundContext(tr, cfg, tr.step, 1, 3, 5, [], None, tag="t",
                                        anchor_step=anchor if W_prev is not None else None, anchor_weights=W_prev))


def test_movement_table_and_detail(cfg, moved):
    tr, W_prev = moved
    ws = _ws(cfg, tr, W_prev)
    W = current_weights(tr.model)
    res, err = ws.call("get_movement", {})
    assert not err and res["updates_elapsed"] == 6 and "step 4" in res["since"]
    rows = {r["name"]: r for r in res["matrices"]}
    assert set(rows) == set(W)
    n = "L0.mlp.fc"
    assert rows[n]["movement_frobenius"] == pytest.approx(np.linalg.norm(W[n] - W_prev[n]), rel=1e-3)
    assert res["budget"]["inspection_calls_left"] == cfg.edit.inspection_budget - 1  # an inspection call
    det, err = ws.call("get_movement", {"matrix": n})
    assert not err and len(det["singular_values"]) == min(W[n].shape)
    assert np.array(det["alignment_with_W_top4"]["left_abs_cos"]).shape == (4, 4)
    res, err = ws.call("get_movement", {"matrix": "wte"})
    assert err and "non-editable" in res["error"]
    assert "get_movement" in INSPECTION_TOOLS and any(s["name"] == "get_movement" for s in TOOL_SPECS)


def test_movement_variables_build_patches_along_the_movement(cfg, moved):
    tr, W_prev = moved
    ws = _ws(cfg, tr, W_prev)
    W = current_weights(tr.model)
    n = "L1.attn.v"
    spec = [{"matrix": n, "B": "MU[:, 0:2] * MS[0:2]", "A": "MVt[0:2, :]", "scale_to_cap": 0.5}]
    res, err = ws.call("submit_candidate", {"edits": spec, "rationale": "continue the recent movement"})
    assert not err, res
    d = ws.candidates[0].edits[0].delta()
    U, S, Vt = np.linalg.svd(W[n] - W_prev[n], full_matrices=False)
    best2 = (U[:, :2] * S[:2]) @ Vt[:2]
    cos = float((d * best2).sum() / (np.linalg.norm(d) * np.linalg.norm(best2)))
    assert cos > 0.999
    assert np.linalg.norm(d) == pytest.approx(0.5 * cfg.edit.rho * np.linalg.norm(W[n]), rel=1e-6)


def test_without_an_anchor_movement_is_unavailable(cfg, moved):
    tr, _ = moved
    ws = _ws(cfg, tr)
    res, err = ws.call("get_movement", {})
    assert err and "not available" in res["error"]
    res, err = ws.call("probe_patch", {"edits": [{"matrix": "L0.attn.q", "B": "M", "A": "eye(16)"}], "num_batches": 1})
    assert err and "unknown name 'M'" in res["error"]
    assert "moved" not in ws.overview_table()


def test_specs_and_prompt_follow_the_configured_limits(cfg, moved):
    tr, W_prev = moved
    ws = _ws(cfg, tr, W_prev)
    text = str(ws.specs)
    assert "{max_" not in text
    assert f"at most {cfg.edit.max_matrices}, distinct" in text and f"r <= {cfg.edit.max_rank}" in text
    system = render_system_prompt(ws)
    assert "{" not in system.replace("{{", "").split("Examples:")[0]  # no unfilled template fields
    assert "get_movement" in system and "MU[:, 0:2] * MS[0:2]" in system and "NOT allowed" in system
    brief = render_round_brief(ws)
    assert "moved(||M||/||W||)" in brief and "since the round at step 4" in brief

    cfg.edit.max_rank, cfg.edit.max_matrices = cfg.model.d_model, 12  # main-study shape: full rank, all matrices
    ws_full = _ws(cfg, tr, W_prev)
    system = render_system_prompt(ws_full)
    assert "full rank" in system and '"B": "MU * MS", "A": "MVt"' in system
    assert f"r <= {cfg.model.d_model}" in str(ws_full.specs)
    spec = [{"matrix": m, "B": "MU * MS", "A": "MVt", "scale_to_cap": 1.0} for m in ws_full.weights]
    res, err = ws_full.call("probe_patch", {"edits": spec, "num_batches": 1})
    assert not err, res  # a full-rank jump on every matrix is one admissible patch


def test_movement_example_options_and_recipe_hash():
    """Decision 3: the prompt shows the continue example, both directions, or none; only non-defaults change the hash."""
    from tawsp.config import Config
    from tawsp.editor.prompts import movement_block

    cont, both, none = (movement_block(o, 64, 64) for o in ("continue", "both", "none"))
    assert cont.startswith("\n- Continue L0.attn.q's movement") and "Undo" not in cont
    assert both.startswith(cont) and "\n- Undo part of L0.attn.q's movement" in both and '"B": "-MU * MS"' in both
    assert none == ""
    assert "MU[:, 0:2] * MS[0:2]" in movement_block("both", 2, 64)
    import pytest
    with pytest.raises(ValueError):
        movement_block("sometimes", 64, 64)
    base = Config()
    assert base.editor.movement_example == "continue"
    other = Config()
    other.editor.movement_example = "none"
    assert other.hash() != base.hash()
    d = base.to_dict()
    d["editor"].pop("movement_example")
    d["editor"].pop("submissions")
    d["editor"].pop("notebook")  # Part 3's field: empty by default, and then left out of the recipe
    d.pop("steer")  # Part 3's steering section: off by default, and then left out of the recipe
    for section, key in (("data", "shard_repo"), ("data", "train_shards"), ("data", "eval_tokens"),
                         ("model", "attention"), ("optim", "min_lr_ratio"), ("optim", "fused"),
                         ("train", "precision"), ("train", "compile")):  # Part 4's settings, left out of the hash at their defaults
        del d[section][key]
    from tawsp.utils import sha256_json
    from tawsp.config import Config as C
    for dotted in C.NON_RECIPE:
        section, _, key = dotted.partition(".")
        d[section].pop(key, None)
    assert sha256_json(d) == base.hash()
