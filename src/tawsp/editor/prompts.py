"""Frozen editor prompts. ``PROMPT_VERSION`` + the rendered-text hash are archived per round.

The prompt is identical for the immediate (h = 0) and lookahead (h = 50)
conditions. It never reveals which selection horizon is in use, so proposals can
differ between conditions only because the student's trajectory differs.
"""

from __future__ import annotations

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
# Part 3 (steering, no judge). Built from SYSTEM_TEMPLATE (which part 1's lock fingerprints and which stays unchanged)
# by swapping only what differs: one push or a pass every steer.every updates, always kept; the goal stated as time.
STEER_SWAPS: list[tuple[str, str]] = [
    ("At a few fixed points during training you inspect the student and {propose_phrase} {max_candidates} alternative "
     "edits to its weight matrices.",
     "Every {steer_every} updates, training pauses and you may make one push: an edit to its weight matrices."),
    ("What happens to your proposals: the harness compares every admissible candidate, and the option of making no "
     "edit, on held-out text you never see, and keeps at most one. Training then resumes and continues with AdamW until "
     "the final step T. The objective is a better *final* model at step T (lower held-out next-token loss). An edit that "
     "looks good immediately but is erased, or turns harmful, after further training is not useful. {nothing_rule}",
     "Your goal: this run will be compared with plain training on the same text, which trains for T = {total_steps} "
     "updates without any edits. Success means reaching the quality that plain training reaches at its end (its "
     "held-out next-token loss, which you never see) in as few updates as possible. There is no judge: every push you "
     "make is applied to the run right away and kept. Nothing is tried first, there are no copies and there is no undo, "
     "so a bad push stays until you correct it with a later push. Be careful; but passing every round cannot win either, "
     "since only pushes that keep the run ahead can make it reach that quality sooner.{watcher_note}"),
    ("It is not the held-out criterion and says nothing directly about the long-run effect.",
     "It says nothing directly about the long-run effect."),
    ("and {attempts} submissions (an invalid submission still uses one). Every tool result reports the remaining "
     "budget. {round_end}",
     "and {attempts} submission attempts. The first valid submission is your push: it is applied and ends the round; "
     "an invalid one uses an attempt and changes nothing. Every tool result reports the remaining budget. To pass, call "
     "finish_round without submitting."),
    ("get_movement shows how each editable matrix moved since the previous round (since initialization before the first "
     "round): M = W_now - W_prev, where W_prev is the student's weights as kept at that round. It describes the recent "
     "training trajectory only and contains no held-out information.",
     "get_movement shows how each editable matrix moved since the previous round (since initialization before the first "
     "round): M = W_now - W_prev, where W_prev is the student's weights right after that round. get_path shows the finer "
     "path: how far each matrix moved in each stretch of {path_every} updates and whether it keeps its direction, so you "
     "can tell which parts move steadily and which zigzag or slow down. In factor expressions, R is the movement over the "
     "latest stretch of {path_every} updates, with its thin SVD RU, RS, RVt. These describe the training trajectory only "
     "and contain no held-out information."),
    ("Give each submission a concise rationale (one to three sentences stating the hypothesis). {diversity_rule}",
     "Give your push a concise rationale (one to three sentences saying what you expect it to do), so that later rounds "
     "can check it against the training-loss curve."),
]
WATCHER_NOTE = (" A watcher also checks the training loss {after} updates after each push: if the mean training loss "
                "over the last {log_every} updates is then higher than right before the push by more than {margin:g}, you "
                "get an extra round at that point to correct it.")
STEER_TEMPLATE = SYSTEM_TEMPLATE
for _old, _new in STEER_SWAPS:
    assert STEER_TEMPLATE.count(_old) == 1, _old[:60]
    STEER_TEMPLATE = STEER_TEMPLATE.replace(_old, _new)


def render_system_prompt(ws: "EditorWorkspace") -> str:
    c = ws.cfg
    hd = c.model.d_model // c.model.n_head
    rank_note, _ = _rank_texts(c.edit.max_rank, c.model.d_model)
    steer = bool(getattr(ws, "steer", False))
    text = (STEER_TEMPLATE if steer else SYSTEM_TEMPLATE).format(
        steer_every=getattr(c.steer, "every", 0),
        path_every=getattr(c.steer, "path_every", 0),
        total_steps=c.train.total_steps,
        watcher_note=WATCHER_NOTE.format(after=c.steer.alarm_after, margin=c.steer.alarm_margin, log_every=c.train.log_every)
        if steer and getattr(ws, "watcher", False) else "",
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
    T = ws.cfg.train.total_steps
    every = int(ws.cfg.steer.every)
    pushes = {int(h["step"]) for h in ctx.history or [] if h.get("pushed")}
    curve = ", ".join(f"{e['step']}{'*' if int(e['step']) in pushes else ''}:{e['loss']:.4f}" for e in ws.diag["train_log"]) or "n/a"
    lines = []
    for h in ctx.history or []:
        tag = " (extra round, called by the watcher)" if h.get("kind") == "alarm" else ""
        if h.get("pushed"):
            k = len(h.get("matrices") or [])
            lines.append(f"- update {h['step']}{tag}: pushed {k} {'matrix' if k == 1 else 'matrices'}, the largest change "
                         f"{_pct(h.get('max_share_of_cap') or 0.0)} of its cap"
                         + (f" - your rationale: {h['rationale']}" if h.get("rationale") else ""))
        else:
            lines.append(f"- update {h['step']}{tag}: passed")
    hist = "\n".join(lines) or "none (this is the first round)"
    nxt = next((r for r in range(every, T, every) if r > ctx.step), None) if every else None
    n_seq, per_update = int(ws.train_blocks.shape[0]), int(ws.sequences_per_update)
    per_pass = n_seq / per_update
    passes = ", ".join(str(round(k * per_pass)) for k in range(1, int((T - 1) // per_pass) + 1))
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
        f"{alarm}Round {ctx.round_index + 1} at update {ctx.step} of T = {T}; {T - ctx.step} updates left. Scheduled "
        f"rounds come every {every} updates" + (f" (next at update {nxt})." if nxt else " (this is the last scheduled one).")
        + "\n\n"
        "Training loss so far (training text only; each value is the mean loss over the previous "
        f"{ws.cfg.train.log_every} updates; * marks a value right before one of your pushes was applied):\n{curve}\n"
        f"The training text has {n_seq:,} sequences, {per_update} per update, so a new pass over it begins about every "
        f"{per_pass:.0f} updates (at updates {passes}). The training loss usually drops when a new pass begins, "
        "because that text has been seen before; keep this in mind when you read the curve.\n\n"
        f"Your rounds in this run so far:\n{hist}\n\n"
        f"Editable matrices now (cap = rho*||W||_F with rho = {ws.ecfg.rho:g}):\n{ws.overview_table()}\n\n"
        f"Budgets: {ws.inspection_left} inspection calls, {ws.probe_left} probe batches, {ws.attempts_left} submission attempts.\n"
        "Inspect as needed, then either submit one push with submit_candidate (the first valid one is applied, kept, and "
        "ends the round), or call finish_round to pass."
    )


def steer_fingerprint() -> str:
    """What Part 3's lock holds for the steering editor: its instructions, the watcher note, the weight-path tool and the
    push/pass wording, and the code that writes its round notes and the path tool's answers."""
    import inspect

    from ..utils import sha256_json
    from .workspace import STEER_FINISH_NOTE, STEER_PATH_SPEC, STEER_SUBMIT_NOTE, EditorWorkspace

    return sha256_json({
        "template": STEER_TEMPLATE, "watcher_note": WATCHER_NOTE, "path_spec": STEER_PATH_SPEC,
        "submit_note": STEER_SUBMIT_NOTE, "finish_note": STEER_FINISH_NOTE,
        "brief_source": inspect.getsource(render_steer_brief) + inspect.getsource(_pct),
        "path_tool_source": inspect.getsource(EditorWorkspace.get_path),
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
