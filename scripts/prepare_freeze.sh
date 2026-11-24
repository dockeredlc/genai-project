#!/usr/bin/env bash
# From the midway report to the frozen protocol, then the core runs (plan of Nov 21-27).
# Every stage is independent and safe to re-run (finished results are reused, failed runs resume):
#
#   STAGES="tests lr" bash scripts/prepare_freeze.sh
#
# Default stages (nothing here touches evaluation seeds 1-5):
#   tests     unit tests, CPU                                                          (~1 min)
#   lr        AdamW at lr 3.2e-3 on pilot seeds 101-103, then the lr decision table    (~20 min)
#   image     build the GPT editor image: Codex CLI 0.171.0 + MCP proxy (GPT editor only) (~3 min)
#   login     log the selected editor in (interactive, once): ChatGPT device login inside the
#             container for GPT, `claude auth login` for Claude through your Claude account
#   check     one live editor round on preview seed 201 at t=1000, with lookahead selection (~10-20 min)
#   preview   Experiment A without the LLM at the main settings on preview seeds 201-202, including the
#             new jump conditions, and Experiment B with a jump pool on seed 201          (~1.5-2 h)
# Explicit stages (run only when named):
#   preview_llm  the selected LLM editor on the preview seeds, before the freeze: Experiment B with an LLM pool on
#             seed 201 (one editor round at t=1000, each edit trained to the end next to a same-size random twin),
#             then TA-WSP and Immediate WSP on seeds 201-202 (12 editor rounds)            (~1-1.5 h)
#   replicate NiNo replication seeds 1 and 2 (skip if Siyuan's runs are imported)        (~3.6 h per seed)
#   freeze    freeze the protocol (refuses if protocol/frozen_protocol.json exists)
#   core      Experiments A and B on evaluation seeds 1-5 under the frozen protocol      (days; resumable)
#   full      core runs, part 2: the same study at full scale (configs/wt103_full.json: WikiText-103,
#             14,000 updates, lr 2e-4; seeds 1-3; jump and LLM pools), frozen first in
#             protocol/frozen_protocol_wt103.json                                         (~1 week; resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
T=".venv/bin/tawsp"
C="${CFG:-configs/wt2_main.json}"
P="protocol/frozen_protocol.json"
PREVIEW=(--config "$C" --set study.name="${PREVIEW_NAME:-wt2_preview_v2}")
STAGES="${STAGES:-tests lr image login check preview}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p runs/logs
# the editor selected in the config: codex (GPT), claude_code (Claude through your account), claude (API), scripted
BACKEND=$(.venv/bin/python -c 'import sys; from tawsp.config import Config; print(Config.load(sys.argv[1], []).editor.backend)' "$C")
CLAUDE_BIN=$(.venv/bin/python -c 'import sys; from tawsp.config import Config; print(Config.load(sys.argv[1], []).editor.claude_code_bin)' "$C")

if has tests; then
  echo "== tests =="
  uv run pytest -q
fi
if has lr; then
  echo "== lr 3.2e-3 check (pilot seeds) =="
  $T pilot-lr --config configs/pilot_v1.json --set train.eval_every=250 --lrs 3.2e-3 --report-name lr_report_3.2e-3 \
    2>&1 | tee runs/logs/pilot_lr_3.2e-3.log
  .venv/bin/python scripts/lr_decision.py
fi
if has image; then
  if [[ "$BACKEND" == "codex" ]]; then
    echo "== GPT editor image =="
    $T codex build --config "$C"
  else
    echo "== editor image: skipped (the selected editor is $BACKEND, which runs without Docker) =="
  fi
fi
if has login; then
  case "$BACKEND" in
    codex)
      echo "== ChatGPT login inside the editor container (follow the device-code instructions) =="
      $T codex login --config "$C" ;;
    claude_code)
      echo "== Claude login (your Claude account; approve it in the browser window that opens) =="
      env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN "$CLAUDE_BIN" auth login
      env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN "$CLAUDE_BIN" auth status --text ;;
    claude)
      echo "== Claude API: no login; the rounds read ANTHROPIC_API_KEY from the environment ==" ;;
    *)
      echo "== $BACKEND editor: no login needed ==" ;;
  esac
fi
if has check; then
  echo "== live editor round with $BACKEND (preview seed 201, t=1000, with selection) =="
  if [[ "$BACKEND" == "codex" ]]; then $T codex status --config "$C"; fi
  $T editor-check "${PREVIEW[@]}" --seed "${CHECK_SEED:-201}" --step 1000 --select 2>&1 | tee runs/logs/editor_check.log
fi
if has preview; then
  echo "== preview: Experiment A without the LLM, main settings, seeds 201-202 =="
  $T study "${PREVIEW[@]}" --seeds 201,202 \
    --conditions adamw,jump_lookahead,jump_immediate,gradient_lookahead,random_lookahead 2>&1 | tee runs/logs/preview_v2.log
  echo "== preview: Experiment B, jump pool, seed 201 =="
  $T shared "${PREVIEW[@]}" --pool jump --seeds 201 2>&1 | tee -a runs/logs/preview_v2.log
  $T report "${PREVIEW[@]}"
fi
if has preview_llm; then
  if [[ "$BACKEND" == "codex" ]]; then $T codex status --config "$C"; fi
  echo "== preview with the $BACKEND editor: Experiment B, LLM pool, seed 201 (one editor round, each edit followed to the end) =="
  $T shared "${PREVIEW[@]}" --pool llm --seeds 201 2>&1 | tee runs/logs/preview_llm.log
  echo "== preview with the $BACKEND editor: TA-WSP and Immediate WSP, seeds 201-202 (12 editor rounds) =="
  $T study "${PREVIEW[@]}" --seeds 201,202 --conditions tawsp,immediate_wsp 2>&1 | tee -a runs/logs/preview_llm.log
  $T report "${PREVIEW[@]}"
fi
if has replicate; then
  echo "== NiNo replication, seeds 1 and 2 =="
  $T replicate --config configs/nino_replication.json --seeds 1,2 2>&1 | tee runs/logs/replicate_seeds12.log
fi
if has freeze; then
  echo "== freeze =="
  if [[ -e "$P" ]]; then echo "$P already exists: the protocol is frozen" >&2; exit 1; fi
  if [[ "$BACKEND" == "codex" ]]; then
    $T codex status --config "$C"   # fails unless the image matches docker/codex-editor/ and mcp_proxy.py
  fi
  $T freeze --config "$C" --out "$P" --notes "${NOTES:-Frozen after the lr 3.2e-3 check, the live $BACKEND editor check and the no-LLM preview.}"
  echo "frozen: commit $P (and push) before any evaluation run"
fi
if has core; then
  [[ -e "$P" ]] || { echo "freeze first (STAGES=freeze)" >&2; exit 1; }
  echo "== core: Experiment A, non-LLM conditions (no plan usage) =="
  $T study --config "$C" --protocol "$P" --seeds 1-5 \
    --conditions adamw,jump_lookahead,jump_immediate,gradient_lookahead,random_lookahead 2>&1 | tee -a runs/logs/core_a.log
  echo "== core: Experiment A, LLM editor conditions ($BACKEND) =="
  $T study --config "$C" --protocol "$P" --seeds 1-5 --conditions tawsp,immediate_wsp 2>&1 | tee -a runs/logs/core_a.log
  echo "== core: Experiment B (shared checkpoint t=1000), one frozen pool per editor =="
  for pool in jump gradient random llm; do
    $T shared --config "$C" --protocol "$P" --pool "$pool" --seeds 1-5 2>&1 | tee -a runs/logs/core_b.log
  done
  echo "== core: compute-matched AdamW, report =="
  $T matched --config "$C" --reference tawsp --seeds 1-5
  $T report --config "$C"
fi
if has full; then
  # Core runs, part 2: the study again at full scale, with its own lock decided before any of its runs.
  C2="${FULL_CFG:-configs/wt103_full.json}"; P2="protocol/frozen_protocol_wt103.json"
  [[ -e "$P" ]] || { echo "freeze part 1 first (STAGES=freeze)" >&2; exit 1; }
  if [[ ! -e "$P2" ]]; then
    echo "== part 2: freeze its settings before any of its runs =="
    $T freeze --config "$C2" --out "$P2" --notes "${NOTES:-Core runs part 2 (full scale: WikiText-103, 14,000 updates), settings fixed on Nov 24 before any of its runs; the method is the one frozen in $P.}"
    git add "$P2" "$C2" && git commit -q -m "Freeze core runs, part 2 (full scale)" -- "$P2" "$C2" && git push -q || echo "(commit and push $P2 by hand)"
  fi
  echo "== part 2: Experiment A, non-LLM conditions =="
  $T study --config "$C2" --protocol "$P2" --seeds 1-3 \
    --conditions adamw,jump_lookahead,jump_immediate,gradient_lookahead,random_lookahead 2>&1 | tee -a runs/logs/full_a.log
  echo "== part 2: Experiment A, LLM editor conditions ($BACKEND) =="
  $T study --config "$C2" --protocol "$P2" --seeds 1-3 --conditions tawsp,immediate_wsp 2>&1 | tee -a runs/logs/full_a.log
  echo "== part 2: Experiment B (shared checkpoint t=7000), the jump and LLM pools =="
  for pool in jump llm; do
    $T shared --config "$C2" --protocol "$P2" --pool "$pool" --seeds 1-3 2>&1 | tee -a runs/logs/full_b.log
  done
  echo "== part 2: compute-matched AdamW, report =="
  $T matched --config "$C2" --reference tawsp --seeds 1-3
  $T report --config "$C2"
fi
echo "== done: $STAGES =="
