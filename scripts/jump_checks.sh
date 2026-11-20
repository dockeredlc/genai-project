#!/usr/bin/env bash
# Follow-ups to the jump test:
#  1) scale: full-rank jumps in all 18 matrices (not 2), lr 8e-4
#  2) learning-rate control: AdamW pilot at lr 1.6e-3, then gradient vs full-rank jumps there.
#     If jumps still keep their gain at the higher lr, they are not just compensating for a small lr.
set -euo pipefail
cd "$(dirname "$0")/.."
T=".venv/bin/tawsp"; P=runs/wt2_main/pilot
H=(--set train.eval_every=250 --horizons 0,10,25,50,100,250)
if [[ "${SKIP_SCALE:-0}" != 1 ]]; then
echo "== 1/3 scale: full-rank jumps, all 18 matrices, lr 8e-4 =="
$T pilot-rho --config "${CFG:-configs/pilot_v1.json}" "${H[@]}" --lr 8e-4 --set edit.max_rank=64 --set edit.max_matrices=18 \
  --rhos 0.1,0.3 --families trajectory --report-name jump_fullrank_all18
fi
echo "== 2/3 lr control: AdamW pilot runs at lr 1.6e-3 =="
cp $P/lr_report.json $P/lr_report.bak.json   # keep the frozen-pipeline lr report unchanged
$T pilot-lr --config "${CFG:-configs/pilot_v1.json}" --set train.eval_every=250 --lrs 1.6e-3
mv $P/lr_report.json $P/lr_report_1.6e-3.json; mv $P/lr_report.bak.json $P/lr_report.json
echo "== 3/3 lr control: gradient vs full-rank jumps at lr 1.6e-3 =="
$T pilot-rho --config "${CFG:-configs/pilot_v1.json}" "${H[@]}" --lr 1.6e-3 --rhos 0.1,0.3 --families gradient --report-name jump_lr1.6e-3_grad
$T pilot-rho --config "${CFG:-configs/pilot_v1.json}" "${H[@]}" --lr 1.6e-3 --set edit.max_rank=64 --rhos 0.1,0.3 --families trajectory --report-name jump_lr1.6e-3_fullrank
echo "== jump checks finished =="
