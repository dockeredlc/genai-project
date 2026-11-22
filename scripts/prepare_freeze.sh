#!/usr/bin/env bash
# From the midway report to the frozen protocol, then the core runs (plan of Nov 21-27).
# Every stage is independent and safe to re-run (finished results are reused, failed runs resume):
#
#   STAGES="tests lr" bash scripts/prepare_freeze.sh
#
# Default stages (nothing here touches evaluation seeds 1-5):
#   tests     unit tests, CPU                                                          (~1 min)
#   lr        AdamW at lr 3.2e-3 on pilot seeds 101-103, then the lr decision table    (~20 min)
#   image     build the GPT editor image: Codex CLI 0.171.0 + MCP proxy                (~3 min)
#   login     ChatGPT device login inside the editor container (interactive, once)
#   check     one live GPT round on preview seed 201 at t=1000, with lookahead selection (~10-20 min)
#   preview   Experiment A without the LLM at the main settings on preview seeds 201-202, including the
#             new jump conditions, and Experiment B with a jump pool on seed 201          (~1.5-2 h)
# Explicit stages (run only when named):
#   replicate NiNo replication seeds 1 and 2 (skip if Siyuan's runs are imported)        (~3.6 h per seed)
#   freeze    freeze the protocol (refuses if protocol/frozen_protocol.json exists)
#   core      Experiments A and B on evaluation seeds 1-5 under the frozen protocol      (days; resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
T=".venv/bin/tawsp"
C="${CFG:-configs/wt2_main.json}"
P="protocol/frozen_protocol.json"
PREVIEW=(--config "$C" --set study.name="${PREVIEW_NAME:-wt2_preview_v2}")
STAGES="${STAGES:-tests lr image login check preview}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p runs/logs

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
  echo "== GPT editor image =="
  $T codex build --config "$C"
fi
if has login; then
  echo "== ChatGPT login inside the editor container (follow the device-code instructions) =="
  $T codex login --config "$C"
fi
if has check; then
  echo "== live editor round (preview seed 201, t=1000, with selection) =="
  $T codex status --config "$C"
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
if has replicate; then
  echo "== NiNo replication, seeds 1 and 2 =="
  $T replicate --config configs/nino_replication.json --seeds 1,2 2>&1 | tee runs/logs/replicate_seeds12.log
fi
if has freeze; then
  echo "== freeze =="
  if [[ -e "$P" ]]; then echo "$P already exists: the protocol is frozen" >&2; exit 1; fi
  $T codex status --config "$C"   # fails unless the image matches docker/codex-editor/ and mcp_proxy.py
  $T freeze --config "$C" --out "$P" --notes "${NOTES:-Frozen after the lr 3.2e-3 check, the live GPT editor check and the no-LLM preview.}"
  echo "frozen: commit $P (and push) before any evaluation run"
fi
if has core; then
  [[ -e "$P" ]] || { echo "freeze first (STAGES=freeze)" >&2; exit 1; }
  echo "== core: Experiment A, non-LLM conditions (no plan usage) =="
  $T study --config "$C" --protocol "$P" --seeds 1-5 \
    --conditions adamw,jump_lookahead,jump_immediate,gradient_lookahead,random_lookahead 2>&1 | tee -a runs/logs/core_a.log
  echo "== core: Experiment A, GPT editor conditions =="
  $T study --config "$C" --protocol "$P" --seeds 1-5 --conditions tawsp,immediate_wsp 2>&1 | tee -a runs/logs/core_a.log
  echo "== core: Experiment B (shared checkpoint t=1000), one frozen pool per editor =="
  for pool in jump gradient random llm; do
    $T shared --config "$C" --protocol "$P" --pool "$pool" --seeds 1-5 2>&1 | tee -a runs/logs/core_b.log
  done
  echo "== core: compute-matched AdamW, report =="
  $T matched --config "$C" --reference tawsp --seeds 1-5
  $T report --config "$C"
fi
echo "== done: $STAGES =="
