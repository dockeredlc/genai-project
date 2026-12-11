"""Frozen editor prompts. ``PROMPT_VERSION`` + the rendered-text hash are archived per round.

The prompt is identical for the immediate (h = 0) and lookahead (h = 50)
conditions. It never reveals which selection horizon is in use, so proposals can
differ between conditions only because the student's trajectory differs.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..expr import LANGUAGE_REFERENCE
from ..utils import sha256_json, sha256_text

if TYPE_CHECKING:
    from .workspace import EditorWorkspace

# v2 (2026-11-22): rank and matrix limits come from the config (full rank, all 18 matrices in the main
# study), and the editor is told about get_movement and the M / MU / MS / MVt expression variables.
# v3 (2026-11-23): editor.submissions. "optional" renders exactly the v2 text; "all" asks for every
# submission, as diverse as possible, and says finish_round is refused while submissions are left.
PROMPT_VERSION = "tawsp-editor-v3"
SUBMISSION_MODES = ("optional", "all")

SYSTEM_TEMPLATE = """\
You are the weight editor in a machine-learning experiment on weight-space programming during training. \
A small GPT-2-style language model (the "student") is being trained from scratch on WikiText-2 with AdamW. \
At a few fixed points during training you inspect the student and {propose_phrase} {max_candidates} \
alternative edits to its weight matrices. You act only through the tools provided.

What happens to your proposals: the harness compares every admissible candidate, and the option of making \
no edit, on held-out text you never see, and keeps at most one. Training then resumes and continues with \
AdamW until the final step T. The objective is a better *final* model at step T (lower held-out next-token \
loss). An edit that looks good immediately but is erased, or turns harmful, after further training is not \
useful. {nothing_rule}

The student: {n_layer}-layer pre-LayerNorm GPT-2 architecture, d_model={d_model}, {n_head} attention heads \
of size {head_dim}, MLP width {d_mlp} with GELU (tanh approximation), learned position embeddings, input and \
output embeddings tied over the 50,257-token GPT-2 vocabulary, dropout {dropout} during training. Each update \
uses {batch} sequences of {context} tokens; AdamW lr {lr}, betas ({beta1}, {beta2}), weight decay \
{weight_decay}, {schedule} learning-rate schedule. AdamW's moment estimates are kept (not reset) after an edit.

Editable matrices (y = W x; W is out x in). For each layer i: Li.attn.q, Li.attn.k, Li.attn.v \
({d_model}x{d_model}; rows h*{head_dim}..h*{head_dim}+{head_dim_m1} belong to head h), Li.attn.o \
({d_model}x{d_model}; columns grouped by head the same way), Li.mlp.fc ({d_mlp}x{d_model}; row j holds \
neuron j's input weights), Li.mlp.proj ({d_model}x{d_mlp}; column j holds neuron j's output weights). \
Embeddings, the output head, biases and LayerNorm parameters are frozen.

An admissible patch edits at most {max_matrices} distinct matrices. For each edited matrix you give factors \
B (out x r) and A (r x in) with 1 <= r <= {max_rank}; the change is dW = B @ A and must satisfy \
||dW||_F <= rho * ||W||_F with rho = {rho}, where W is the matrix as it is now. Setting scale_to_cap to \
f in (0, 1] makes the harness rescale dW to exactly f * rho * ||W||_F, which is the easiest way to respect the \
cap. Each edited matrix may therefore move by at most {rho_pct} of its Frobenius norm. {rank_note}

Budgets for this round: {inspection} inspection calls (every tool except submit_candidate and finish_round \
costs one), {probe} training-probe forward batches (activation_stats uses 1; probe_patch uses num_batches), \
and {attempts} submissions (an invalid submission still uses one). Every tool result reports the remaining \
budget. {round_end}

probe_patch reports the training loss of a hypothetical patch against the unpatched model on a few fixed \
training batches (forward passes only, dropout off). It is a cheap and noisy signal of the patch's immediate \
effect on training data. It is not the held-out criterion and says nothing directly about the long-run effect.

get_movement shows how each editable matrix moved since the previous round (since initialization before the \
first round): M = W_now - W_prev, where W_prev is the student's weights as kept at that round. It describes \
the recent training trajectory only and contains no held-out information.

{language}

Examples:
- Shrink the top singular direction of L1.mlp.fc by half the cap:
  {{"matrix": "L1.mlp.fc", "B": "-S[0] * U[:, 0:1]", "A": "Vt[0:1, :]", "scale_to_cap": 0.5}}
- A rank-2 change built from two singular directions:
  {{"matrix": "L0.attn.v", "B": "stack_cols(U[:, 0], U[:, 1])", "A": "stack_rows(-Vt[0], 0.5 * Vt[1])", "scale_to_cap": 1.0}}
- Scale up neuron 17's input weights (rank 1):
  {{"matrix": "L2.mlp.fc", "B": "basis(d_mlp, 17)", "A": "W[17:18, :]", "scale_to_cap": 0.3}}{movement_block}

Work economically: use what each tool result tells you, and do not spend budget re-reading information you \
already have. Give each submission a concise rationale (one to three sentences stating the hypothesis). \
{diversity_rule}"""


def submission_texts(mode: str, n: int) -> dict[str, str]:
    """The prompt sentences that depend on editor.submissions ("optional" is the v2 wording, word for word)."""
    if mode not in SUBMISSION_MODES:
        raise ValueError(f"editor.submissions must be one of {SUBMISSION_MODES}, got {mode!r}")
    if mode == "optional":
        return {
            "propose_phrase": "may propose up to",
            "nothing_rule": "Proposing nothing is always acceptable: if you have no candidate you believe in, call finish_round.",
            "round_end": "The round ends when you call finish_round or use your last submission.",
            "diversity_rule": "Diverse candidates are more useful than three variants of one idea, but submit only edits "
                              "you think could genuinely improve the final model.",
        }
    return {
        "propose_phrase": "propose",
        "nothing_rule": f"Submit all {n} candidates. Each one is compared against making no edit and kept only if it is "
                        "better, so a weaker idea costs nothing, while an idea left untried cannot help.",
        "round_end": "The round ends when you use your last submission; finish_round is refused while submissions are left.",
        "diversity_rule": f"Make the {n} candidates as different from each other as you can: different hypotheses are more "
                          f"useful than {n} variants of one idea.",
    }


def _rank_texts(max_rank: int, d_model: int) -> tuple[str, str]:
    """The rank sentence and the movement example, both correct for the configured rank limit."""
    full = max_rank >= d_model  # every editable matrix has min(out, in) = d_model
    if full:
        note = (f"With r up to {max_rank} = d_model, any change to a matrix is allowed (full rank); "
                "a patch may combine edits to several matrices.")
        b, a, what = "MU * MS", "MVt", "at full rank"
    else:
        note = (f"A rank-{max_rank} edit changes how the matrix acts on at most {max_rank} input direction(s), so "
                "uniformly rescaling a whole head, neuron block or matrix is NOT allowed.")
        b, a, what = f"MU[:, 0:{max_rank}] * MS[0:{max_rank}]", f"MVt[0:{max_rank}, :]", f"along its top {max_rank} direction(s)"
    example = (f"Continue L0.attn.q's movement since the previous round {what}, at a quarter of the cap:\n"
               f'  {{"matrix": "L0.attn.q", "B": "{b}", "A": "{a}", "scale_to_cap": 0.25}}')
    return note, example


MOVEMENT_EXAMPLES = ("continue", "both", "none")


def movement_block(option: str, max_rank: int, d_model: int) -> str:
    """The prompt's movement example(s), each as a new '- ' list item; empty for \"none\"."""
    if option not in MOVEMENT_EXAMPLES:
        raise ValueError(f"editor.movement_example must be one of {MOVEMENT_EXAMPLES}, got {option!r}")
    if option == "none":
        return ""
    _, example = _rank_texts(max_rank, d_model)
    if option == "continue":
        return "\n- " + example
    full = max_rank >= d_model
    b = "MU * MS" if full else f"MU[:, 0:{max_rank}] * MS[0:{max_rank}]"
    a = "MVt" if full else f"MVt[0:{max_rank}, :]"
    what = "at full rank" if full else f"along its top {max_rank} direction(s)"
    undo = (f"Undo part of L0.attn.q's movement since the previous round {what}, at a quarter of the cap:\n"
            f'  {{"matrix": "L0.attn.q", "B": "-{b}", "A": "{a}", "scale_to_cap": 0.25}}')
    return "\n- " + example + "\n- " + undo


# ---------------------------------------------------------------------------------------------------------------------
# Part 3 (steering, no judge): the editor's own instructions, in steer_instructions.txt (the team's text). The numbers
# that come from the settings are ${...} placeholders, filled from the config, so the text stays true if the push size
# or rhythm changes; with the Part 3 settings the rendered text is the team's text word for word.
STEER_TEMPLATE = Path(__file__).with_name("steer_instructions.txt").read_text(encoding="utf-8")
# Part 4: the same text for GPT-3 Small on FineWeb (model, recipe and data facts changed; ${...} filled from the config)
STEER_TEMPLATE_PART4 = Path(__file__).with_name("steer_instructions_part4.txt").read_text(encoding="utf-8")


def steer_template(variant: str = "part3") -> str:
    """The instructions text for steer.instructions (read at call time, so the lock sees any change to it)."""
    if variant == "part3":
        return STEER_TEMPLATE
    if variant == "part4":
        return STEER_TEMPLATE_PART4
    raise ValueError(f"unknown steer.instructions {variant!r}: part3 or part4")
_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
          11: "eleven", 12: "twelve"}


def _g(x: float) -> str:
    """A number as the instructions write it: 0.2, 20, 0.0016, 12.5 (no trailing zeros)."""
    r = round(float(x), 6)
    return str(int(r)) if r == int(r) else f"{r:g}"


def steer_values(ws: "EditorWorkspace") -> dict[str, Any]:
    c = ws.cfg
    sc = c.steer
    pe, rho, every = int(sc.path_every), float(c.edit.rho), int(sc.every)
    hd = c.model.d_model // c.model.n_head
    n_seq, batch = int(ws.train_blocks.shape[0]), int(ws.sequences_per_update)
    return {
        "every": every, "T": c.train.total_steps, "alarm_after": sc.alarm_after, "log_every": c.train.log_every,
        "margin": _g(sc.alarm_margin), "n_layer_word": _WORDS.get(c.model.n_layer, str(c.model.n_layer)),
        "d_model": c.model.d_model, "n_head": c.model.n_head, "head_dim": hd, "head_dim_last": hd - 1, "d_mlp": c.model.d_mlp,
        "dropout": _g(c.model.dropout), "batch": c.train.batch_size, "context": ws.context_len, "lr": _g(c.optim.lr),
        "beta1": _g(c.optim.beta1), "beta2": _g(c.optim.beta2), "wd": _g(c.optim.weight_decay),
        "schedule": str(c.optim.schedule).capitalize(), "path_every": pe, "h25": _g(0.25 * pe), "h50": _g(0.5 * pe),
        "h75": _g(0.75 * pe), "h100": _g(pe), "h150": _g(1.5 * pe), "max_matrices": c.edit.max_matrices,
        "max_rank": c.edit.max_rank, "rho": _g(rho), "rho_pct": _g(100 * rho), "ex_updates": _g(round(rho / 0.04 * pe)),
        "n_seq": f"{n_seq:,}", "per_pass": round(n_seq / batch), "inspection": c.edit.inspection_budget,
        "probe": c.edit.probe_budget, "probe_word": _WORDS.get(c.edit.probe_budget, str(c.edit.probe_budget)),
        "attempts": sc.attempts, "rho_safe": _g(rho - 0.001), "d_pct": _g(25 * rho), "e_coef": _g(round(0.3 * pe / every, 4)),
        # when the watcher's check falls on a scheduled round, it flags that round instead of adding one
        "alarm_outcome": "your next round, which falls at that moment, is flagged as a corrective round."
        if sc.alarm_after % every == 0 else "you receive an additional corrective round.",
        "alarm_trigger": "flag your next round as a corrective round." if sc.alarm_after % every == 0
        else "trigger an additional intervention opportunity.",
        # Part 4's placeholders
        "n_editable": len(getattr(ws, "weights", {}) or {}), "n_layer": c.model.n_layer, "n_layer_last": c.model.n_layer - 1,
        "context_last": ws.context_len - 1, "warmup": c.optim.warmup_steps,
        "min_lr_pct": _g(100 * float(getattr(c.optim, "min_lr_ratio", 0.0) or 0.0)), "grad_clip": _g(c.optim.grad_clip),
        "tokens_per_update": f"{c.train.batch_size * ws.context_len:,}", "every_minus_pe": _g(every - pe),
        "read_max": c.edit.read_max_elements, "max_elems": f"{int(getattr(ws, 'max_elems', 0)):,}",
    }


# The run's length is not in the instructions (the editor is not told how long the run lasts), so T is not checked.
STEER_WRITTEN_FOR = {"every": 250, "alarm_after": 100, "log_every": 50, "margin": "0.08", "d_model": 64,
                     "n_head": 4, "d_mlp": 256, "batch": 32, "context": 256, "lr": "0.0016", "inspection": 20, "probe": 8,
                     "attempts": 3, "max_matrices": 19, "max_rank": 64, "n_seq": "9,343", "per_pass": 292, "path_every": 100,
                     "beta1": "0.9", "beta2": "0.999"}


def part4_problems(ws: "EditorWorkspace") -> list[str]:
    """What Part 4's instructions say in words (not filled in from the config); a run that differs is refused."""
    c = ws.cfg
    m, o = c.model, c.optim
    want = {"n_layer": (m.n_layer, 12), "d_model": (m.d_model, 768), "n_head": (m.n_head, 12), "d_mlp": (m.d_mlp, 3072),
            "vocab_size": (m.vocab_size, 50257), "eps": (f"{o.eps:g}", "1e-08"), "schedule": (o.schedule, "cosine"),
            "pipeline": (c.data.pipeline, "shards")}
    out = [f"{k} is {have}, not {need}" for k, (have, need) in want.items() if have != need]
    if "fineweb" not in c.data.shard_repo.lower():
        out.append(f"data.shard_repo {c.data.shard_repo!r} is not FineWeb")
    if not (o.warmup_steps > 0 and float(getattr(o, "min_lr_ratio", 0.0) or 0.0) > 0 and o.grad_clip > 0):
        out.append("the schedule must warm up, decay to a floor (optim.min_lr_ratio > 0) and clip gradients")
    if not ({"bias", "ln_"} <= set(o.no_decay)):
        out.append('optim.no_decay must hold "bias" and "ln_" (the text says LayerNorm and biases are not decayed)')
    return out


def render_steer_system(ws: "EditorWorkspace") -> str:
    """Part 3's instructions: the team's text, word for word. Its numbers are written in, so the run must have exactly
    those settings (and no size cap for the editor, and the watcher on); otherwise it refuses rather than mislead.
    Part 4's (steer.instructions = "part4") are the same text for GPT-3 Small, with the numbers filled in."""
    if not getattr(ws, "watcher", False):
        raise ValueError("Part 3's instructions describe the watcher: run the editor with steer.alarm_margin > 0")
    if not getattr(ws, "uncapped", False):
        raise ValueError("Part 3's instructions say there is no size cap: set steer.uncapped = true")
    if not (getattr(ws, "gradients", False) and getattr(ws, "positions", False)):
        raise ValueError("Part 3's instructions describe G, Gavg, m, v, P and the editable position embeddings: "
                         "set steer.gradients = true and steer.positions = true")
    if f"{ws.cfg.optim.eps:g}" != "1e-08":
        raise ValueError(f"Part 3's instructions give AdamW's eps as 1e-8, not {ws.cfg.optim.eps:g}")
    v = steer_values(ws)
    if getattr(ws.cfg.steer, "instructions", "part3") == "part4":
        problems = part4_problems(ws)
        if problems:
            raise ValueError("Part 4's instructions were written for GPT-3 Small on FineWeb: " + "; ".join(problems))
        return string.Template(steer_template("part4")).substitute(v)
    wrong = {k: (v[k], want) for k, want in STEER_WRITTEN_FOR.items() if str(v[k]) != str(want)}
    if wrong:
        raise ValueError(f"Part 3's instructions were written for other settings: {wrong}")
    return STEER_TEMPLATE


def steer_signatures() -> list[str]:
    """For the app's "new in Part 3" marks. Part 3's instructions are now entirely its own, so nothing is marked."""
    return []


def render_system_prompt(ws: "EditorWorkspace") -> str:
    if getattr(ws, "steer", False):  # Part 3: its own instructions
        return render_steer_system(ws)
    c = ws.cfg
    hd = c.model.d_model // c.model.n_head
    rank_note, _ = _rank_texts(c.edit.max_rank, c.model.d_model)
    text = SYSTEM_TEMPLATE.format(
        max_candidates=c.edit.max_candidates,
        n_layer=c.model.n_layer,
        d_model=c.model.d_model,
        n_head=c.model.n_head,
        head_dim=hd,
        head_dim_m1=hd - 1,
        d_mlp=c.model.d_mlp,
        dropout=c.model.dropout,
        batch=c.train.batch_size,
        context=ws.context_len,
        lr=f"{c.optim.lr:g}",
        beta1=c.optim.beta1,
        beta2=c.optim.beta2,
        weight_decay=c.optim.weight_decay,
        schedule=c.optim.schedule,
        max_matrices=c.edit.max_matrices,
        max_rank=c.edit.max_rank,
        rho=f"{c.edit.rho:g}",
        rho_pct=f"{100 * c.edit.rho:g}%",
        inspection=c.edit.inspection_budget,
        probe=c.edit.probe_budget,
        attempts=c.edit.max_candidates,
        language=LANGUAGE_REFERENCE,
        rank_note=rank_note,
        movement_block=movement_block(getattr(c.editor, "movement_example", "continue"), c.edit.max_rank, c.model.d_model),
        **submission_texts(getattr(c.editor, "submissions", "optional"), c.edit.max_candidates),
    )
    # Part 3: the editor's own track record, after the (unchanged) instructions. Only the llm_fb editor has one.
    notebook = (getattr(ws, "notebook", "") or "").strip()
    return text + ("\n\n" + notebook + "\n" if notebook else "")


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def render_steer_brief(ws: "EditorWorkspace") -> str:
    """Part 3's round notes: where training is, the whole training-loss curve with the pushes marked, earlier rounds."""
    ctx = ws.round
    every = int(ws.cfg.steer.every)
    pushes = {int(h["step"]) for h in ctx.history or [] if h.get("pushed")}
    curve = ", ".join(f"{e['step']}{'*' if int(e['step']) in pushes else ''}:{e['loss']:.4f}" for e in ws.diag["train_log"]) or "n/a"
    lines = []
    for h in ctx.history or []:
        tag = " (extra round, called by the watcher)" if h.get("kind") == "alarm" else ""
        if h.get("pushed"):
            k = len(h.get("matrices") or [])
            size = (f"{(h.get('max_relative_change') or 0.0) * 100:.1f}% of that matrix's size (||dW||_F / ||W||_F)"
                    if h.get("capped") is False else f"{_pct(h.get('max_share_of_cap') or 0.0)} of its cap")
            lines.append(f"- update {h['step']}{tag}: pushed {k} {'matrix' if k == 1 else 'matrices'}, the largest change "
                         f"{size}"
                         + (f" - your rationale: {h['rationale']}" if h.get("rationale") else ""))
        else:
            lines.append(f"- update {h['step']}{tag}: passed")
    hist = "\n".join(lines) or "none (this is the first round)"
    n_seq, per_update = int(ws.train_blocks.shape[0]), int(ws.sequences_per_update)
    per_pass = n_seq / per_update
    # only the passes that have begun: the editor is not told how long the run lasts
    begun = [str(round(k * per_pass)) for k in range(1, int(ctx.step // per_pass) + 1)]
    passes = f"so far at updates {', '.join(begun)}" if begun else f"the first at about update {per_pass:.0f}"
    if getattr(ws.cfg.steer, "instructions", "part3") == "part4":  # FineWeb: no repeated passes in a run
        data_note = ("The training text is far larger than this run uses, so every sequence it trains on is new (there "
                     "are no repeated passes over it).\n\n")
    else:
        data_note = (f"The training text has {n_seq:,} sequences, {per_update} per update, so a new pass over it begins "
                     f"about every {per_pass:.0f} updates ({passes}). The training loss usually drops when a new pass "
                     "begins, because that text has been seen before; keep this in mind when you read the curve.\n\n")
    alarm = ""
    a = getattr(ws, "alarm", None)
    if a:
        alarm = ((f"This is an extra round, called by the watcher. " if a.get("kind") != "scheduled" else
                  f"The watcher also raised an alarm at this round. ")
                 + f"Right before your push at update {a['push_step']}, the training loss (mean over the previous "
                 f"{ws.cfg.train.log_every} updates) was {a['before']:.4f}; now, {a['after']} updates later, it is "
                 f"{a['measured']:.4f}, {a['rise']:+.4f}, more than the alarm level of {a['margin']:g}. You may correct "
                 "with a push, or pass.\n\n")
    return (
        f"{alarm}Round {ctx.round_index + 1}, at update {ctx.step}. Scheduled rounds come every {every} updates.\n\n"
        "Training loss so far (training text only; each value is the mean loss over the previous "
        f"{ws.cfg.train.log_every} updates; * marks a value right before one of your pushes was applied):\n{curve}\n"
        + data_note +
        f"Your rounds in this run so far:\n{hist}\n\n"
        + (f"Editable matrices now:\n" if getattr(ws, "uncapped", False) else
           f"Editable matrices now (cap = rho*||W||_F with rho = {ws.ecfg.rho:g}):\n") + f"{ws.overview_table()}\n\n"
        f"Budgets: {ws.inspection_left} inspection calls, {ws.probe_left} training batches for activation_stats, "
        f"{ws.attempts_left} submission attempts.\n"
        "Inspect as needed, then either submit one push with submit_candidate (the first valid one is applied, kept, and "
        "ends the round), or call finish_round to pass."
    )


def steer_fingerprint(variant: str = "part3") -> str:
    """What Part 3's (or Part 4's) lock holds for the steering editor: its instructions, the watcher note, the
    weight-path tool and the push/pass wording, and the code that writes its round notes and the path tool's answers."""
    import inspect

    from ..utils import sha256_json
    from .workspace import (STEER_FINISH_NOTE, STEER_FUNCS, STEER_MAX_EXPR_CHARS, STEER_OFF_TOOLS, STEER_PATH_SPEC,
                            STEER_SUBMIT_NOTE, STEER_UNEDITABLE_DESC, STEER_UNEDITABLE_NOTE, EditorWorkspace, schedule_text)

    extra = ({"part4_check_source": inspect.getsource(part4_problems), "schedule_source": inspect.getsource(schedule_text),
              "diagnostics_source": inspect.getsource(EditorWorkspace.get_training_diagnostics)} if variant != "part3" else {})
    return sha256_json({
        **extra,
        "template": steer_template(variant), "fill_source": inspect.getsource(steer_values) + inspect.getsource(render_steer_system) + inspect.getsource(_g),
        "path_spec": STEER_PATH_SPEC, "off_tools": list(STEER_OFF_TOOLS),
        "submit_note": STEER_SUBMIT_NOTE, "finish_note": STEER_FINISH_NOTE,
        "brief_source": inspect.getsource(render_steer_brief) + inspect.getsource(_pct),
        "path_tool_source": inspect.getsource(EditorWorkspace.get_path),
        "list_tool_source": inspect.getsource(EditorWorkspace.list_matrices),
        "uneditable": [STEER_UNEDITABLE_DESC, STEER_UNEDITABLE_NOTE],
        "formula_extras": {"funcs": list(STEER_FUNCS), "max_chars": STEER_MAX_EXPR_CHARS},
    })


def render_round_brief(ws: "EditorWorkspace") -> str:
    if getattr(ws, "steer", False):
        return render_steer_brief(ws)
    ctx = ws.round
    T = ws.cfg.train.total_steps
    log = ws.diag["train_log"]
    trend = ", ".join(f"{e['step']}:{e['loss']:.3f}" for e in log[-8:]) or "n/a"
    history = ctx.history or []
    if history:
        hist_lines = []
        for h in history:
            if h.get("accepted") == "not disclosed":
                hist_lines.append(f"- step {h['step']}: {h.get('n_candidates', 0)} candidate(s) proposed (outcome not disclosed)")
            elif h.get("accepted") is None:
                hist_lines.append(f"- step {h['step']}: no edit was kept ({h.get('n_candidates', 0)} candidate(s) proposed)")
            else:
                a = h["accepted"]
                hist_lines.append(
                    f"- step {h['step']}: kept candidate editing {', '.join(a.get('matrices', []))}"
                    + (f" - rationale: {a['rationale']}" if a.get("rationale") else "")
                )
        hist = "\n".join(hist_lines)
    else:
        hist = "none (this is the first round)"
    return (
        f"Round {ctx.round_index + 1} of {ctx.rounds_total}. The student has completed {ctx.step} of T = {T} "
        f"updates; after this round AdamW training continues to step T.\n\n"
        f"Recent training loss (step:mean loss over the preceding window): {trend}\n\n"
        f"Previous rounds:\n{hist}\n\n"
        f"Editable matrices now (cap = rho*||W||_F with rho = {ws.ecfg.rho:g}):\n{ws.overview_table()}\n\n"
        f"Budgets: {ws.inspection_left} inspection calls, {ws.probe_left} probe batches, {ws.attempts_left} submissions.\n"
        + (f"Inspect as needed, then submit all {ws.ecfg.max_candidates} candidate patches with submit_candidate "
           "(the round ends with the last one)." if getattr(ws.cfg.editor, "submissions", "optional") == "all" else
           "Inspect as needed, submit up to "
           f"{ws.ecfg.max_candidates} candidate patches with submit_candidate, then call finish_round.")
    )


def prompt_fingerprint(system_text: str, tools: list[dict[str, Any]]) -> dict[str, str]:
    return {
        "prompt_version": PROMPT_VERSION,
        "system_sha256": sha256_text(system_text),
        "tools_sha256": sha256_json(tools),
    }
