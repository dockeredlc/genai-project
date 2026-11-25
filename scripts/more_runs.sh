#!/usr/bin/env bash
# Runs after part 1 (core runs, steps 7-10 in scripts/prepare_freeze.sh). Kept in a separate file on purpose:
# bash reads a running script bit by bit, so a long run must never have its own script edited underneath it.
#
#   STAGES="full" bash scripts/more_runs.sh
#
#   full      core runs, part 2: the same study at full scale (configs/wt103_full.json: WikiText-103,
#             14,000 updates, lr 2e-4; seeds 1-3; jump and LLM pools), frozen first in
#             protocol/frozen_protocol_wt103.json                                         (~1 week; resumable)
#   part3_ceiling   Part 3, step 1: how much room is there? The jump rule alone (no Claude) on practice seeds 201-204:
#             a push every 500, 250 or 100 updates at caps of 10, 20, 40 and 100%, always kept, against plain
#             AdamW. Writes runs/wt2_part3_ceiling/ceiling_report.md; then we look together  (~5.5 h; resumable)
#   part3_practice  Part 3, step 2: Claude on practice seeds 201-204 with the cap and rhythm in configs/wt2_part3.json
#             (picked from step 1), against plain AdamW and the rule from step 1; used to tune the alarm level and
#             the wording. After a change, run it again under a new name: PRACTICE_NAME=wt2_part3_practice_v2
#                                                                   (~1-1.5 h, about 7 Claude rounds per seed)
#   part3_test      Part 3, step 3: lock every setting (protocol/frozen_protocol_part3.json), then test once on fresh
#             seeds 6-10: plain AdamW, the jump rule and Claude                (~2.5 h, about 35 Claude rounds)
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
if has part3_ceiling; then
  # Part 3, step 1: practice seeds only; the rule has no watcher and needs no Claude. Finished runs are reused.
  C3="${PART3_CFG:-configs/wt2_part3.json}"
  [[ -e "$P" ]] || { echo "part 1 must be frozen first" >&2; exit 1; }
  echo "== part 3, step 1: the jump rule alone at 4 caps x 3 rhythms on practice seeds 201-204 =="
  $T steer-ceiling --config "$C3" --set study.name=wt2_part3_ceiling --seeds 201-204 2>&1 | tee -a runs/logs/part3_ceiling.log
fi
if has part3_practice; then
  # Part 3, step 2: Claude on practice seeds; plain AdamW and the rule at the same cap and rhythm come from step 1.
  C3="${PART3_CFG:-configs/wt2_part3.json}"; PN="${PRACTICE_NAME:-wt2_part3_practice}"
  [[ -e runs/wt2_part3_ceiling/ceiling_report.json ]] || { echo "run step 1 first (STAGES=part3_ceiling)" >&2; exit 1; }
  COMBO=$(.venv/bin/python -c 'import sys; from tawsp.config import Config; from tawsp.experiments import ceiling_combo_name as n; c = Config.load(sys.argv[1], []); print(n(c.edit.rho, c.steer.every))' "$C3")
  [[ -d "runs/wt2_part3_ceiling/combos/$COMBO/rule_steer" ]] || { echo "step 1 has no rule runs for $COMBO (the cap and rhythm in $C3)" >&2; exit 1; }
  echo "== part 3, step 2: Claude on practice seeds 201-204 ($COMBO; study $PN) =="
  $T study --config "$C3" --set study.name="$PN" --seeds 201-204 --conditions claude_steer 2>&1 | tee -a runs/logs/part3_practice.log
  $T steer-report --config "$C3" --runs "runs/$PN" --adamw-root runs/wt2_part3_ceiling --rule-root "runs/wt2_part3_ceiling/combos/$COMBO" 2>&1 | tee -a runs/logs/part3_practice.log
fi
if has part3_test; then
  # Part 3, step 3: lock every setting first, then test once on fresh evaluation seeds 6-10.
  C3="${PART3_CFG:-configs/wt2_part3.json}"; P3="protocol/frozen_protocol_part3.json"
  [[ -e "$P" ]] || { echo "part 1 must be frozen first" >&2; exit 1; }
  if [[ ! -e "$P3" ]]; then
    echo "== part 3: lock the settings, the instructions and the measuring rule before any test run =="
    $T freeze --config "$C3" --out "$P3" --notes "${NOTES:-Part 3 (Claude steering, no judge): settings from step 1 (the rule alone) and step 2 (Claude on practice seeds 201-204), fixed before any run on seeds 6-10.}"
    git add "$P3" "$C3" && git commit -q -m "Freeze Part 3 (steering)" -- "$P3" "$C3" && git push -q || echo "(commit and push $P3 by hand)"
  fi
  echo "== part 3: plain AdamW, the jump rule and Claude on seeds 6-10 =="
  $T study --config "$C3" --protocol "$P3" --seeds 6-10 --conditions adamw,rule_steer,claude_steer 2>&1 | tee -a runs/logs/part3_test.log
  $T steer-report --config "$C3" 2>&1 | tee -a runs/logs/part3_test.log
fi
echo "== done: $STAGES =="
