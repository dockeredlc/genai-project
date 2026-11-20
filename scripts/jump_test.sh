#!/usr/bin/env bash
# "Jump along the path" test: do edits that extrapolate the recent training trajectory
# (W_1000 - W_500) keep more of their gain than gradient edits? Twin test on pilot seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
T=".venv/bin/tawsp"
COMMON=(--config "${CFG:-configs/pilot_v1.json}" --set train.eval_every=250 --lr 8e-4 --horizons 0,10,25,50,100,250)
echo "== 1/3 rank 2: gradient vs trajectory, rho 0.03,0.1,0.3 =="
$T pilot-rho "${COMMON[@]}" --rhos 0.03,0.1,0.3 --families gradient,trajectory --report-name jump_rank2
echo "== 2/3 rank 2: bigger trajectory jumps, rho 0.6 =="
$T pilot-rho "${COMMON[@]}" --rhos 0.6 --families trajectory --report-name jump_rank2_big
echo "== 3/3 full rank: trajectory, rho 0.1,0.3 =="
$T pilot-rho "${COMMON[@]}" --set edit.max_rank=64 --rhos 0.1,0.3 --families trajectory --report-name jump_fullrank
echo "== jump test finished =="
