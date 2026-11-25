#!/usr/bin/env bash
# Runs after part 1 (core runs, steps 7-10 in scripts/prepare_freeze.sh). Kept in a separate file on purpose:
# bash reads a running script bit by bit, so a long run must never have its own script edited underneath it.
#
#   STAGES="full" bash scripts/more_runs.sh
#
#   full      core runs, part 2: the same study at full scale (configs/wt103_full.json: WikiText-103,
#             14,000 updates, lr 2e-4; seeds 1-3; jump and LLM pools), frozen first in
#             protocol/frozen_protocol_wt103.json                                         (~1 week; resumable)
#   part3_learn  Part 3, step 1: the learning loop on practice seeds 201-204. Claude edits once per seed with its
#             track record (editor.notebook); each edit is trained to the end next to no edit and a same-size
#             random twin; the record is rebuilt after every seed                  (~2 h, 4 Claude rounds)
#   part3_test   Part 3, step 2: lock the record and the settings (protocol/frozen_protocol_part3.json), then
#             test once on fresh seeds 6-10: AdamW, jump + lookahead, TA-WSP without and with the record,
#             Experiment B pools llm and llm_fb, and equal-compute AdamW           (~8 h, 40 Claude rounds)
set -euo pipefail
cd "$(dirname "$0")/.."
T=".venv/bin/tawsp"
P="protocol/frozen_protocol.json"
STAGES="${STAGES:-}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p runs/logs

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
  echo "== part 2: Experiment A, LLM editor conditions ($(.venv/bin/python -c 'import sys; from tawsp.config import Config; print(Config.load(sys.argv[1], []).editor.backend)' "$C2")) =="
  $T study --config "$C2" --protocol "$P2" --seeds 1-3 --conditions tawsp,immediate_wsp 2>&1 | tee -a runs/logs/full_a.log
  echo "== part 2: Experiment B (shared checkpoint t=7000), the jump and LLM pools =="
  for pool in jump llm; do
    $T shared --config "$C2" --protocol "$P2" --pool "$pool" --seeds 1-3 2>&1 | tee -a runs/logs/full_b.log
  done
  echo "== part 2: compute-matched AdamW, report =="
  $T matched --config "$C2" --reference tawsp --seeds 1-3
  $T report --config "$C2"
fi
if has part3_learn; then
  # Part 3, step 1: practice seeds only (never evaluation seeds). Resumable: finished seeds are skipped.
  C3="${PART3_CFG:-configs/wt2_part3.json}"; L3="runs/wt2_part3_learn"; NB="$L3/notebook.md"
  [[ -e "$P" ]] || { echo "part 1 must be frozen first" >&2; exit 1; }
  ls runs/wt2_main/shared/llm/seed_*/summary.json >/dev/null 2>&1 || { echo "part 1's Experiment B with Claude must be done first" >&2; exit 1; }
  NBARGS=(--config "$C3" --pools runs/wt2_main/shared/llm "$L3/shared/llm_fb" --runs runs/wt2_main --lab runs/wt2_main --out "$NB")
  $T notebook "${NBARGS[@]}" > /dev/null
  for s in ${PART3_SEEDS:-201 202 203 204}; do
    if [[ -e "$L3/shared/llm_fb/seed_$s/summary.json" ]]; then continue; fi
    echo "== part 3 learning loop: practice seed $s; Claude reads its track record ($(grep -c '^- Seed' "$NB") edits so far) =="
    $T shared --config "$C3" --set study.name=wt2_part3_learn --set editor.notebook="$NB" --pool llm_fb --seeds "$s" 2>&1 | tee -a runs/logs/part3_learn.log
    $T notebook "${NBARGS[@]}" > /dev/null
  done
  echo "== part 3: the track record Claude will be tested with: $NB ($(grep -c '^- Seed' "$NB") edits) =="
fi
if has part3_test; then
  # Part 3, step 2: lock the record, then test once on fresh evaluation seeds 6-10.
  C3="${PART3_CFG:-configs/wt2_part3.json}"; P3="protocol/frozen_protocol_part3.json"; NBF="protocol/part3_notebook.md"
  [[ -e "$P" ]] || { echo "part 1 must be frozen first" >&2; exit 1; }
  if [[ ! -e "$P3" ]]; then
    [[ -e runs/wt2_part3_learn/notebook.md ]] || { echo "run the learning loop first (STAGES=part3_learn)" >&2; exit 1; }
    echo "== part 3: lock the track record and the settings before any test run =="
    cp runs/wt2_part3_learn/notebook.md "$NBF"
    $T freeze --config "$C3" --out "$P3" --notes "${NOTES:-Part 3: the track record from the learning loop on practice seeds 201-204, fixed before any run on seeds 6-10.}"
    git add "$P3" "$NBF" && git commit -q -m "Freeze Part 3 (Claude with its track record)" -- "$P3" "$NBF" && git push -q || echo "(commit and push $P3 and $NBF by hand)"
  fi
  echo "== part 3: full runs on seeds 6-10 =="
  $T study --config "$C3" --protocol "$P3" --seeds 6-10 --conditions adamw,jump_lookahead,tawsp,tawsp_fb 2>&1 | tee -a runs/logs/part3_test.log
  echo "== part 3: Experiment B on seeds 6-10, Claude with and without its track record =="
  for pool in llm_fb llm; do
    $T shared --config "$C3" --protocol "$P3" --pool "$pool" --seeds 6-10 2>&1 | tee -a runs/logs/part3_test.log
  done
  echo "== part 3: plain training given the same extra computing as TA-WSP + track record =="
  $T matched --config "$C3" --reference tawsp_fb --seeds 6-10 2>&1 | tee -a runs/logs/part3_test.log
  $T report --config "$C3"
fi
echo "== done: $STAGES =="
