"""Part 3: the editor's track record (feedback notebook) and the llm_fb editor that reads it."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tawsp.config import Config
from tawsp.editor.prompts import SYSTEM_TEMPLATE, render_system_prompt
from tawsp.notebook import build_notebook, pct
from tawsp.proposers import make_proposer


def _pool(root: Path, seed: int, g_end: float, picked: bool) -> Path:
    d = root / "llm" / f"seed_{seed}"
    d.mkdir(parents=True)
    g = lambda end: {"0": 0.002, "50": 0.001, "250": 0.0005, "1000": end}  # noqa: E731
    summ = {"seed": seed, "t": 1000, "T": 2000, "h": 50, "immediate_winner": 1 if picked else 0, "lookahead_winner": 0,
            "candidates": [
                {"index": 0, "kind": "noop", "patch_id": "noop", "G_sel": {k: 0.0 for k in g(0)}},
                {"index": 1, "kind": "pool", "patch_id": "p1", "rationale": "Push  q and k\nup a little.", "matrices": ["L0.attn.q"],
                 "relative_norms": {"L0.attn.q": 0.05}, "G_sel": g(g_end), "G_audit": {"1000": 99.0}},
                {"index": 2, "kind": "svd_twin", "patch_id": "p1~svdrand0", "parent": "p1", "G_sel": {"1000": 0.0001}},
            ]}
    (d / "summary.json").write_text(json.dumps(summ))
    return root / "llm"


def test_notebook_reports_whether_edits_lasted_from_the_selection_split(tmp_path: Path) -> None:
    pools = _pool(tmp_path, 7, -0.0005, picked=True)
    text = build_notebook([pools])
    assert "1 of your edits were followed to the end" in text
    assert "right after the edit 1 of 1" in text and "at the end of training 0 of 1 (1 was worse" in text
    assert "(kept by the right-away judge)" in text and '"Push q and k up a little."' in text and "(1 matrix, relative size 0.050" in text
    assert f"at the end −{abs(pct(-0.0005)):.2f}%" in text and "its random twin at the end +0.01%" in text
    assert "most of your edits have not lasted" in text
    assert "100.00%" not in text  # the audit split (G_audit of 99 nats here) never reaches the editor
    with pytest.raises(ValueError):
        build_notebook([tmp_path / "nothing-here"])


def test_notebook_is_part_of_the_recipe_and_absent_means_unchanged(tmp_path: Path) -> None:
    base = Config().hash()
    c = Config()
    c.editor.notebook = ""
    assert c.hash() == base  # no notebook: recipes frozen before Part 3 are unchanged
    nb = tmp_path / "nb.md"
    nb.write_text("# record A\n")
    c.editor.notebook = str(nb)
    h1 = c.hash()
    nb.write_text("# record B\n")
    assert h1 != base and c.hash() != h1  # the notebook's exact text is fingerprinted


def test_only_the_feedback_editor_sees_the_notebook_and_the_template_is_untouched(tmp_path: Path) -> None:
    cfg = Config()
    plain = render_system_prompt(SimpleNamespace(cfg=cfg, context_len=256, notebook=""))
    fb = render_system_prompt(SimpleNamespace(cfg=cfg, context_len=256, notebook="# Your track record\n- one edit\n"))
    assert "Your track record" not in plain and fb == plain + "\n\n# Your track record\n- one edit\n"
    assert "notebook" not in SYSTEM_TEMPLATE  # the frozen template itself does not change


def test_llm_fb_editor_needs_and_carries_its_notebook(tmp_path: Path) -> None:
    cfg = Config()
    cfg.editor.backend = "scripted"
    with pytest.raises(ValueError):
        make_proposer("llm_fb", cfg)
    nb = tmp_path / "nb.md"
    nb.write_text("# Your track record\n")
    cfg.editor.notebook = str(nb)
    p = make_proposer("llm_fb", cfg)
    assert p.notebook == "# Your track record\n"
    assert make_proposer("llm", cfg).notebook == ""
