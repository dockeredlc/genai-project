#!/usr/bin/env bash
# Reproduce every number and figure in the midway report, in order, with the pinned
# pilot settings (configs/pilot_v1.json). Each stage can be run on its own:
#
#   bash scripts/reproduce_all.sh                      # everything (~12 h on an M4 Max)
#   STAGES="setup lr rho" bash scripts/reproduce_all.sh
#
# Stages and what they produce (all under runs/, except the report):
#   setup     install, download data, unit tests, on-device self-test        (~15 min)
#   lr        AdamW at lr 1e-4..8e-4, 3 pilot seeds -> wt2_main/pilot/lr_report.json   (~1 h)
#   rho       edit-size pilot at lr 8e-4 -> rho_report.json                    (~45 min)
#   preview   Experiment A and B without an LLM, preview seeds 201-202 -> wt2_preview/  (~2 h)
#   fullrank  full-rank gradient edits -> rho_report_fullrank.json             (~40 min)
#   jump      gradient vs jump edits, rank 2 and full rank -> jump_*.json      (~75 min)
#   checks    all-18-matrix jumps; lr 1.6e-3 control -> jump_*all18*, jump_lr1.6e-3_*  (~2 h)
#   replicate NiNo WikiText-103 baseline, seed 0 -> runs/logs/replicate_seed0.log      (~3.6 h)
#   report    figures + midway PDF + HTML review page                         (~2 min)
set -euo pipefail
cd "$(dirname "$0")/.."
export CFG="${CFG:-configs/pilot_v1.json}"
T=".venv/bin/tawsp"
STAGES="${STAGES:-setup lr rho preview fullrank jump checks replicate report}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p runs/logs

if has setup; then
  echo "== setup =="
  uv sync
  $T prepare-data --config "$CFG"
  $T prepare-data --config configs/nino_replication.json
  uv run pytest -q
  $T selftest --config "$CFG"
fi
if has lr || has rho || has preview; then
  st=""; for s in lr rho preview; do has $s && st="$st $s"; done
  has preview && st="$st shared report"
  STAGES="$st" bash scripts/pilot_then_preview.sh
fi
if has fullrank; then
  echo "== full-rank gradient edits =="
  $T pilot-rho --config "$CFG" --set train.eval_every=250 --set edit.max_rank=64 --lr 8e-4 \
    --rhos 0.03,0.1,0.3 --report-name rho_report_fullrank
fi
has jump && bash scripts/jump_test.sh
has checks && bash scripts/jump_checks.sh
if has replicate; then
  echo "== NiNo replication (seed 0) =="
  $T replicate --config configs/nino_replication.json --seeds 0 2>&1 | tee runs/logs/replicate_seed0.log
fi
if has report; then
  echo "== figures and reports =="
  .venv/bin/python scripts/midway_figures.py
  (cd report/midway && latexmk -pdf -interaction=nonstopmode midway_report.tex >/dev/null)
  .venv/bin/python scripts/build_review.py
fi
echo "== done =="
