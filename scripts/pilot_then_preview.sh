#!/usr/bin/env bash
# Pilot (separate seeds) -> choose lr and rho -> preview the non-LLM conditions on
# *preview* seeds (201+), distinct from both the pilot and the evaluation seeds, so
# the evaluation seeds stay untouched until the protocol is frozen. Ends by
# rebuilding the standalone HTML report.
#
#   bash scripts/pilot_then_preview.sh                       # everything
#   STAGES="lr rho" bash scripts/pilot_then_preview.sh       # pilot only
#   LRS=1e-4,2e-4,4e-4,8e-4 bash scripts/pilot_then_preview.sh   # extended lr grid
set -euo pipefail
cd "$(dirname "$0")/.."
TAWSP=".venv/bin/tawsp"
CFG="${CFG:-configs/pilot_v1.json}"   # pinned midway settings; the main study uses configs/wt2_main.json
STAGES="${STAGES:-lr rho preview shared report html}"
PREVIEW_SEEDS="${PREVIEW_SEEDS:-201,202}"
SHARED_SEEDS="${SHARED_SEEDS:-201}"
LRS="${LRS:-}"
PILOT=(--config "$CFG" --set train.eval_every=250)

pick() {  # pick <report.json> <key> <default>
  .venv/bin/python - "$1" "$2" "$3" <<'EOF'
import json, sys
path, key, default = sys.argv[1:]
try:
    v = json.load(open(path)).get(key)
except FileNotFoundError:
    v = None
print(default if v is None else v)
EOF
}

if [[ " $STAGES " == *" lr "* ]]; then
  echo "== pilot: learning rate ${LRS:+(grid $LRS)} =="
  $TAWSP pilot-lr "${PILOT[@]}" ${LRS:+--lrs "$LRS"}
fi
LR=$(pick runs/wt2_main/pilot/lr_report.json chosen_lr 2e-4)
if [[ " $STAGES " == *" rho "* ]]; then
  echo "== pilot: edit-size cap rho (lr=$LR) =="
  $TAWSP pilot-rho "${PILOT[@]}" --lr "$LR"
fi

# The preview uses the config's lr/rho (the team's choice, which may deviate from the
# pilot rule); override with PREVIEW_LR / PREVIEW_RHO / PREVIEW_SET="--set k=v ...".
PREVIEW=(--config "$CFG" --set study.name="${PREVIEW_NAME:-wt2_preview}"
         ${PREVIEW_LR:+--set optim.lr="$PREVIEW_LR"} ${PREVIEW_RHO:+--set edit.rho="$PREVIEW_RHO"} ${PREVIEW_SET:-})
echo "preview overrides: ${PREVIEW[*]}"

if [[ " $STAGES " == *" preview "* ]]; then
  echo "== preview: Experiment A non-LLM conditions =="
  $TAWSP study "${PREVIEW[@]}" --seeds "$PREVIEW_SEEDS" \
    --conditions adamw,random_lookahead,gradient_lookahead,scripted_lookahead,random_immediate
fi
if [[ " $STAGES " == *" shared "* ]]; then
  echo "== preview: Experiment B with gradient and random pools =="
  $TAWSP shared "${PREVIEW[@]}" --pool gradient --seeds "$SHARED_SEEDS"
  $TAWSP shared "${PREVIEW[@]}" --pool random --seeds "$SHARED_SEEDS"
fi
if [[ " $STAGES " == *" report "* ]]; then
  echo "== report =="
  $TAWSP generations "${PREVIEW[@]}"
  $TAWSP report "${PREVIEW[@]}"
fi
if [[ " $STAGES " == *" html "* ]]; then
  echo "== html report =="
  .venv/bin/python scripts/build_review.py
fi
echo "== pipeline finished =="
