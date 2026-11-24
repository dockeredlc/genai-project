#!/usr/bin/env bash
# Runs after part 1 (core runs, steps 7-10 in scripts/prepare_freeze.sh). Kept in a separate file on purpose:
# bash reads a running script bit by bit, so a long run must never have its own script edited underneath it.
#
#   STAGES="full" bash scripts/more_runs.sh
#
#   full      core runs, part 2: the same study at full scale (configs/wt103_full.json: WikiText-103,
#             14,000 updates, lr 2e-4; seeds 1-3; jump and LLM pools), frozen first in
#             protocol/frozen_protocol_wt103.json                                         (~1 week; resumable)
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
echo "== done: $STAGES =="
