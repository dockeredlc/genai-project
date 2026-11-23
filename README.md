# TA-WSP: Training-Aware Weight-Space Programming

Implementation of **"Do Weight Edits Survive Learning? Repeated Weight-Space Programming During Training"**
(Manaf Abdul, Siyuan Tang, Noelani Phillips; CMU 10-423/623/723, Fall 2026).

An external LLM (Claude, `claude-opus-5-5`) periodically inspects a small GPT-2-style student that is being
trained with AdamW on WikiText-2, and proposes constrained low-rank weight edits. Each candidate, and the no-op,
is evaluated after a short, *matched* training continuation from the identical full training state. The best one
is kept, and its continuation counts toward the training budget. Controls (random and gradient patches, immediate
selection), a shared-checkpoint selector experiment, compute accounting, paired statistics and a NiNo baseline
replication are all included.

```
src/tawsp/
  config.py        typed config (proposal defaults); Config.hash() = recipe fingerprint
  data.py          pinned WikiText download, GPT-2 tokenization, article split (selection/audit), pure samplers,
                   and a byte-for-byte replica of NiNo/HF run_clm preprocessing for the replication
  model.py         GPT-2 student, numerically identical to HF GPT2LMHeadModel (tested); editable-matrix registry;
                   deterministic token-embedding backward on Apple MPS
  trainer.py       AdamW (NiNo's param groups), full-state snapshot/restore (weights, moments, step, RNG, logs)
  patches.py       low-rank patches, admissibility (Eq. 1), tensor-difference audit of applied edits
  expr.py          safe numeric expression language the editor uses to *program* factors
  editor/          budgeted tool workspace, frozen prompts, Claude tool-use loop, offline scripted stand-in
  proposers.py     LLM / random / gradient / replay proposers, SVD-preserving randomization
  selection.py     one round: propose -> branch -> continue h steps -> select (ties -> no-op) -> retain
  experiments.py   Experiment A (policies), Experiment B (shared pool), compute-matched AdamW, freeze, test eval
  pilot.py         learning-rate pilot and edit-size (rho) calibration
  replication.py   NiNo Wiki/3-64 AdamW baseline on WikiText-103 (target: ppl 147 in ~13.5k updates)
  selftest.py      on-device checks: exact no-op continuation, branch independence, constraint enforcement
  analysis.py      paired tables, CIs, sign-flip tests, trajectories, G(u), loss-vs-cost; stats.py
  generation.py    secondary diagnostics: fixed-prompt generations, repetition rates
```

## For the team: where things stand (Nov 20)

| What | Where |
|---|---|
| **Runbook: how to reproduce every result** | `report/runbook/runbook.pdf`; one command: `bash scripts/reproduce_all.sh` |
| Midway report (PDF + LaTeX) | `report/midway/midway_report.pdf`, `.tex`; architecture figures in `figs_arch.tex` |
| Figure data (regenerate after new runs) | `uv run python scripts/midway_figures.py` writes `report/midway/figdata.tex`; then `latexmk -pdf` in `report/midway/` |
| Interactive review page | `report/tawsp_review.html` (open in a browser; rebuild with `uv run python scripts/build_review.py`) |
| Persistence ("twin test") experiments | `scripts/jump_test.sh`, `scripts/jump_checks.sh`; results in `runs/wt2_main/pilot/jump_*.json` (local, not in git) |
| Editor backends | `src/tawsp/editor/`: `codex.py` (GPT via the Codex CLI in Docker, the study's editor), `claude.py` (API), `claude_code.py` (headless CLI) |
| **Next steps to the freeze (Nov 22)** | `bash scripts/prepare_freeze.sh` (stages below) |

Key pilot findings: gradient edits are erased within ~50 updates (half-life ~13–20); full-rank "jump along the
training trajectory" edits (`--families trajectory`, `edit.max_rank=64`) keep 16–45% of their gain after 250
updates, more at lr 1.6e-3, and ~8x more when all 18 matrices are edited. The intro above describes the original
proposal (Claude, low-rank patches); the agreed changes are listed in the midway report, section "Protocol changes".

### From the midway report to the freeze

Implemented since the midway report (configs/wt2_main.json uses all of it):

- **Jump baseline in Experiments A and B.** Conditions `jump_lookahead` (h = 50) and `jump_immediate` (h = 0), and
  `tawsp shared --pool jump`. Each round continues the run's own movement since the previous round,
  dW ∝ W_t − W_prev. W_prev is the run's weights as kept at that round, after its winning edit, or the
  initialization before the first round. It is full rank on all 18 matrices at the 0.25/0.5/1 × cap presets.
  The movement anchor is saved in the pre-round checkpoint, so resumed runs stay exact.
- **Movement tool for the editor.** `get_movement` (an inspection call) shows how each matrix moved since the
  previous round. The same movement is available in factor expressions as `M`, `MU`, `MS` and `MVt`. The round
  brief shows each matrix's relative movement. Prompt version `tawsp-editor-v2` states the configured rank and
  matrix limits (full rank, 18 matrices) instead of the old "low-rank, 2 matrices" text.
- **GPT editor in Docker.** `editor.backend = "codex"`. Each round runs `codex exec` in a fresh container
  (`docker/codex-editor/`, Codex CLI pinned to 0.171.0). The container has no repository, data or results, a
  read-only root and no capabilities. Shell, web, apps, plugins, subagents and the other capability features are
  disabled. The only tools are the workspace's, relayed over TCP to the training process. Any other kind of
  activity in the event stream stops the round (fail closed). The ChatGPT login lives only in the Docker volume
  `tawsp-codex-home`. No API key exists, and the code never reads the tokens.
- **Guards.** `run`, `study` and `shared` refuse evaluation seeds 1-5 without `--protocol`. `freeze` refuses to
  overwrite a frozen protocol, and the protocol records the editor image and the expression-language text.
  `shared` takes `--protocol`. The report adds the comparisons TA-WSP vs jump, immediate WSP vs jump-immediate,
  and jump lookahead vs immediate.

`scripts/prepare_freeze.sh` runs these steps in order. Each stage can run on its own with
`STAGES="..." bash scripts/prepare_freeze.sh`:

| Stage | What it does | Owner |
|---|---|---|
| `tests` | unit tests | all |
| `lr` | AdamW at lr 3.2e-3 on pilot seeds, then `scripts/lr_decision.py` (keep 1.6e-3 or move) | Siyuan |
| `image`, `login` | `tawsp codex build`; `tawsp codex login` (ChatGPT device code, once) | Manaf |
| `check` | `tawsp editor-check --seed 201 --step 1000 --select`: one live GPT round with selection, archived | Manaf |
| `preview` | Experiment A without the LLM at the main settings (incl. jump) on seeds 201-202; jump pool for B | Noelani |
| `replicate` | NiNo replication seeds 1 and 2 (skip if imported from Siyuan's machine) | Siyuan |
| `freeze` | `tawsp freeze` (only when named explicitly) | team |
| `core` | Experiments A and B on seeds 1-5 under the frozen protocol (only when named explicitly) | all |

Before freezing, the team decides `editor.model` and `editor.effort` in `configs/wt2_main.json`. The draft is
`gpt-6.2-sol` at `high`. Avoid `ultra`: it delegates to subagents.

### The team UI: plan, runs and editor rounds

On a Mac, open the **TA-WSP** app (Spotlight, Launchpad or the Dock). It starts the UI server and shows the page in
its own window; Quit (Cmd-Q) stops the server. Jobs started from the page keep running after Quit and reappear when
you open the app again. Install it once with `bash scripts/make_app.sh --dock`, and again if the project folder
moves. After "Get latest" brings new server code, the page offers a **Restart** button. Elsewhere, run
`.venv/bin/tawsp ui` from the repository root. Either way the page is `http://127.0.0.1:8765/`, which only this
machine can reach. It has two tabs:

- **Plan.** The 14 remaining steps, from the commit to the final report. For each step it explains what happens,
  why we do it and how to read the result. It shows its status, which comes from the files on disk, and charts its
  results (learning-rate pilot, replication curves, preview and core reports, the three questions). The
  `prepare_freeze.sh` stages run from buttons, and their output streams into the console. A stage keeps running if
  you close the page, and logs go to `runs/logs/ui_jobs/`. The pre-freeze decisions (learning rate, GPT model and
  effort, the prompt's movement example) are saved into `configs/wt2_main.json`. The decisions and check-offs go to
  `plan/progress.json`; commit that file so the team sees them.
- **Editor rounds.** Every editor round, live while it runs: the model map, each tool call and message, the
  candidates, and the selection. The header switches the editor between GPT and Claude until the protocol is
  frozen, and shows the plan's remaining usage when the CLI reports it.

Only a fixed list of commands can be started from the page, one at a time. The core runs and the test-set
evaluation stay locked until the protocol is frozen.

**Seeing each other's results.** `runs/` is not in git, because checkpoints are hundreds of MB. Instead:

- **Share results** (top of the Plan sidebar) copies the small result files into `plan/results/`: reports,
  metrics, summaries and editor-round transcripts, never checkpoints. It then commits only `plan/` under your git
  name and pushes. By hand: `bash scripts/share_results.sh`.
- **Get latest** runs `git pull --ff-only` and loads `plan/results/` into your `runs/`. Results produced on your
  machine are never overwritten. By hand: `bash scripts/update_from_team.sh`. The UI also loads shared results
  when it starts.

First time on a teammate's machine:

```bash
git clone https://github.com/dockeredlc/genai-project.git && cd genai-project   # or: git pull
uv sync                       # creates .venv (Python >= 3.10)
bash scripts/make_app.sh --dock --open   # Mac: installs the TA-WSP app in ~/Applications and the Dock
.venv/bin/tawsp ui            # other systems (Windows: .venv\Scripts\tawsp ui) -> opens http://127.0.0.1:8765/
```

Viewing, deciding and sharing work everywhere. The run buttons need bash (macOS, Linux, or Git Bash/WSL on
Windows) plus the WikiText data, and the GPT steps need Docker. The heavy runs happen on one machine and are
shared from there.

## Install

```bash
uv sync                       # Python >= 3.10; creates .venv with torch, tokenizers, anthropic, scipy, pytest
.venv/bin/python -m pytest    # 106 tests, CPU, about 15 seconds
```

Only the LLM conditions need an editor. The study's GPT editor needs Docker Desktop and a one-time
`tawsp codex build --config configs/wt2_main.json` and `tawsp codex login --config configs/wt2_main.json`.
On Linux, set `editor.codex_bridge_bind` to the docker0 address. The older Claude backends need Anthropic
credentials.

## Protocol workflow

```bash
T=.venv/bin/tawsp; C=configs/wt2_main.json
$T prepare-data --config $C                 # pinned HF revisions; selection/audit split manifest + fingerprint
$T selftest --config $C                     # exact no-op continuation / branch independence on YOUR device
$T pilot-lr  --config $C                    # pilot seeds 101-103: lr in {1,2,4}e-4 by final selection NLL
$T pilot-rho --config $C --lr <chosen>      # random+gradient patches at rho in {.01,.03,.1,.3}, u in {0,50,250}
#   -> set optim.lr / edit.rho in configs/wt2_main.json from runs/wt2_main/pilot/*_report.json, then:
$T freeze --config $C --out protocol/frozen_protocol.json     # config, prompt, tool schemas, code, data hashes
$T study  --config $C --protocol protocol/frozen_protocol.json --seeds 1-5 \
          --conditions adamw,immediate_wsp,tawsp,random_lookahead,gradient_lookahead,jump_lookahead,jump_immediate
$T shared --config $C --protocol protocol/frozen_protocol.json --pool llm --seeds 1-5   # Experiment B (pools: llm, jump, gradient, random)
$T matched --config $C --reference tawsp --seeds 1-5          # AdamW given TA-WSP's measured student compute
$T generations --config $C                                    # secondary: fixed-prompt generations, rep-n / distinct-n
$T report --config $C                                         # runs/wt2_main/report.{json,md}
uv run python scripts/build_review.py                          # report/tawsp_review.html (standalone HTML review page)
$T test-eval --config $C --protocol protocol/frozen_protocol.json --confirm-frozen   # once, at the very end
$T replicate --config configs/nino_replication.json --seeds 0,1,2                    # NiNo baseline (~2 h/seed on M4 Max)
```

`scripts/pilot_then_preview.sh` chains the pilot with a no-API *preview* of the non-LLM conditions on preview
seeds 201+, which are distinct from the pilot and evaluation seeds. Override any setting with `--set section.key=value`.

**Re-running is safe.**
- A finished result is reused only when its recipe hash, and the frozen protocol if one is given, match the current
  config; otherwise the command stops and says so.
- `--force` moves the old result to `_archive/` instead of deleting it.
- A full checkpoint is written before every editing round. A run interrupted by an API outage or a crash resumes
  from it when the same command is run again, and the result is bit-identical to an uninterrupted run (tested).
- `tawsp study` keeps going when one run fails, logs it to `failures.jsonl`, and exits non-zero at the end.

**Conditions** (`tawsp run --condition ...`): `adamw`, `immediate_wsp` (LLM, h=0), `tawsp` (LLM, h=50),
`random_lookahead`, `gradient_lookahead`, `jump_lookahead` and `jump_immediate` (the jump baseline at h=50 and h=0),
plus two non-study helpers: `scripted_lookahead` (deterministic offline
editor through the *same* tool interface, a pipeline check) and `random_immediate` (selector ablation at no API cost).

## What each run records

`runs/<study>/<condition>/seed_<s>/`: `config.json` (+hash, protocol status), `env.json` (versions, device, code and
data fingerprints), `metrics.jsonl` (selection/audit NLL every 50 updates plus post-round, cumulative method compute),
`rounds/step_<t>/` (`proposals.npz/json` = exact patch factors, `round.json` = per-candidate scores at u=0 and u=h,
paired SE/z of each improvement, audit G(0)/G(h), the counterfactual immediate choice on the same pool;
`workspace_log.json` = every tool call with budgets; `editor_transcript.json` = every request/response, usage, latency,
prompt/tool hashes), `summary.json` (final NLL/ppl, acceptance, full ledger), `final_model.pt`, and full-state
snapshots at 500/1000/1500 for AdamW and the LLM conditions. Rounds can be replayed exactly without API calls:
`--set editor.backend=replay --set 'editor.replay_dir=runs/wt2_main/tawsp/seed_{seed}'`.

## Design decisions and interpretations

These are the places where the proposal leaves room for interpretation. Each is a deliberate choice that can be changed.

1. **One winner per round (Eq. 2).** The text says "any number of which (including 0) are retained", but Eq. 2 selects
   exactly one element of D_t = {0, d1, d2, d3}. The code implements Eq. 2: the editor may propose 0-3 candidates and
   at most one is kept.
2. **Editable matrices.** The fused HF `c_attn` is exposed as separate Q/K/V, giving 6 matrices per layer and 18 in
   total. Each matrix then has a single role, and a rank-2 edit cannot silently couple Q, K and V. The model is still
   numerically identical to NiNo's HF student (`tests/test_model.py::test_matches_hf_gpt2`).
3. **Budgets.** Every tool except `submit_candidate`/`finish_round` costs one of the 20 inspection calls. Training-probe
   forwards (`activation_stats`: 1; `probe_patch`: `num_batches`) also draw on the 8-batch probe budget. Malformed
   calls (missing or mistyped fields) are not charged. Every invalid submission, including one that edits 3 matrices,
   consumes an attempt, as the proposal specifies.
4. **What the editor sees.** It sees training examples, the training-loss curve, per-matrix *norms* of training
   gradients and updates (diagnostics, not gradient tensors, so the LLM condition stays distinct from the gradient
   control), and budgeted reads of editable matrices. It never sees held-out scores, including from its own previous
   rounds: it only learns which edit (if any) was kept (`--set editor.reveal_kept_edit=false` hides even that). The
   workspace holds no reference to the trainer, optimizer, corpus object or any held-out set. This holds by
   construction and is checked by a test that walks its object graph. Every round also asserts that the trainer state
   is bit-identical before and after proposal.
5. **Programming edits.** Factors are written in a safe expression language (`B = "-S[0]*U[:,0:1]"`, `A = "Vt[0:1,:]"`,
   `scale_to_cap = 0.5`). It is evaluated by an AST whitelist with size limits, never `eval`, so there are no hidden
   candidate searches and no backprop.
6. **Same prompt for h=0 and h=50.** The editor is never told the selection horizon, so proposals differ between
   Immediate WSP and TA-WSP only through the trajectory. Experiment B removes even that by sharing one frozen pool.
7. **Fresh context per round**, with a summary of earlier rounds (which edit was kept and its rationale), and fresh
   per seed.
8. **Ties.** The default is the exact argmin with ties going to the no-op. At rho = 0.01, early-training edits move
   the selection NLL by only about 1e-7 to 1e-5 nats. Every candidate therefore records the paired standard error and
   z-score of its improvement across selection-set blocks, and `edit.tie_z > 0` turns on a significance gate. It is
   off by default to stay faithful to the proposal.
9. **rho rule.** Let sigma be the seed-to-seed SD of the no-op selection NLL at t. "Measurable" means mean |dNLL(u=0)|
   over seeds and pooled random+gradient patches exceeds sigma. "Non-harmful" means mean dNLL(u=250) <= 0. The
   chosen rho is the smallest that is both measurable and non-harmful; otherwise the initial rho is kept and the
   report says so. Per-family numbers and a gated variant are reported too.
10. **Determinism.** Minibatches and dropout masks are pure functions of (seed, step), so branches are exact
    counterfactuals. On Apple MPS the token-embedding backward was nondeterministic (atomics), causing about 3e-8
    drift per 20 steps. It now accumulates on CPU, which is mathematically identical, and `tawsp selftest` verifies
    bitwise equality on the device. On CUDA, enable deterministic algorithms (done automatically).
11. **NiNo fidelity.** AdamW uses NiNo's exact no-decay rule (`["bias", "layer_norm.weight"]`, matched by substring).
    With GPT-2 names, LayerNorm gains *are* decayed; this quirk is kept on purpose. The replication copies NiNo's
    constant LR, absence of clipping, fp32, eval-before-step timing and batch-mean eval averaging.
12. **Experiment B trains every candidate to T** (no-op, pool, SVD twins). This is a superset of "both winners and the
    no-op" and gives selector regret and G(u) for all patches.
13. **Compute.** Method compute covers main steps, rejected branches, selection evals, editor probes and the gradient
    control's backward pass. It is measured as device-synchronized seconds and as deterministic token-passes
    (forward = 1, forward+backward = 3). The compute-matched AdamW can match either. Editor latency, tokens and USD
    are reported separately.
14. **Refusal fallback and API failures.**
    - The server-side `fallbacks: "default"` is on, following current API guidance.
    - After a mid-output fallback, the declined model's thinking and tool calls are neither echoed back nor executed,
      as the API contract requires.
    - Usage is summed over every attempt in `usage.iterations`.
    - Rounds touched by a fallback model, which is a different editor, are counted in the report so they can be
      excluded. For a strictly fixed editor, use `--set editor.fallbacks=null`.
    - Transient errors (429, 5xx, 529 overloaded) are retried with exponential backoff.
    - Anything that survives the retries fails the round, so the run resumes from its checkpoint. A round never
      continues with a pool cut short by an outage.
    - Eager tool-input streaming is opt-in (`editor.eager_input_streaming`): tool inputs here are small, and its
      client-side JSON-retry path loses the failed attempt's usage record.
15. **Seeds.** Pilot 101-103, preview 201+, evaluation 1-5. The CLI refuses evaluation seeds without `--protocol`
    (`--allow-unfrozen` is the deliberate exception). Runs given `--protocol` refuse to start if the config, prompt,
    tool schemas, expression language or editor image differ from the frozen protocol.
    Test evaluation requires `--confirm-frozen`.

## Expected cost (M4 Max, MPS)

Student: about 0.11 s/update and 0.85 s per selection-set evaluation. A plain AdamW run (T = 2000 with diagnostic
evals) takes about 5 min, and a lookahead run (2,450 updates) about 6.5 min. Experiment B takes about 17 min per
seed and pool. Editor: roughly $0.7-1.5 and 3-13 minutes per round at effort `high` (estimate; the actual tokens and
USD are recorded per round). That is about $30-60 for the full study (30 LLM rounds in Experiment A plus 5 shared
pools).

## Credits

The student architecture, optimizer grouping and replication recipe follow NiNo (Knyazev et al., ICLR 2025;
github.com/SamsungSAILMontreal/nino, MIT) and HF `run_clm_no_trainer` (Apache-2.0); this package re-implements
them without copying code. Weight-space programming: Takehi et al. (2026).
