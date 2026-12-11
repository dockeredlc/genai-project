#!/usr/bin/env bash
# Part 4: does Claude's Part 3 win hold on GPT-3 Small? Two settings files, the same steps:
#   configs/gpt3s_part4.json     an A100-class GPU: the GPT-3 batch of 0.5M tokens, 2,000 updates (1B tokens), seeds 11-13
#                                (notebooks/part4_colab_A100.ipynb)
#   configs/gpt3s_part4_t4.json  a T4 (Colab or Kaggle): float16, smaller chunks, a smaller batch, one seed
#                                (notebooks/part4_colab_T4.ipynb)
# Pick one with PART4_CFG. Study folders and the lock are named after the config's study.name, so the two never mix.
# Kept apart from the other scripts on purpose: bash reads a running script bit by bit, so a long run must never have
# its own script edited underneath it.
#
#   STAGES="data speed" PART4_CFG=configs/gpt3s_part4_t4.json bash scripts/part4.sh
#
#   data      download the FineWeb token shards and cut the held-out sets
#   speed     time a few full updates on this GPU and print what every step will take        (a few minutes)
#   smoke     a 30-update run with one real Claude round (Haiku): checks Claude Code, the tools and this machine's
#             memory at full model size, and prints the peak memory                          (about 10 minutes)
#   lr        step 1: plain AdamW on the practice seed at each peak learning rate in study.lr_grid (or LRS="0.0006"
#             for one of them, e.g. one per session) (runs/<study>_lr/lr_<value>/); prints the best on the selection
#             text; then we look together and set optim.lr in the config
#   practice  step 2: the jump rule and Claude on the practice seed at optim.lr, against plain AdamW from step 1
#             (runs/<study>_practice; CONDS=claude_steer runs one of them); then we look together
#   lock      step 3a: lock every setting, Claude's instructions and the measuring rules, once, after we have looked
#             at step 2 together (protocol/frozen_protocol_part4[_t4].json)                     (a minute)
#   test      step 3b: the test seeds under the lock (SEEDS=12 runs one seed, e.g. one per session; each session gets
#             the lock from Drive in cell 1): plain AdamW, the jump rule, Claude, then plain AdamW at the other
#             lengths (TEST_CONDS picks, e.g. without adamw_x0.5)
#   report    rebuild the Part 4 report from finished runs (safe any time)
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${TAWSP:-}" ]]; then T="$TAWSP"; elif [[ -x .venv/bin/tawsp ]]; then T=".venv/bin/tawsp"; else T="tawsp"; fi
if [[ -x .venv/bin/python ]]; then PY=".venv/bin/python"; else PY="python"; fi
C="${PART4_CFG:-configs/gpt3s_part4.json}"
STAGES="${STAGES:-}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p runs/logs
cfg() { $PY -c "import sys; from tawsp.config import Config; c = Config.load(sys.argv[1]); print($1)" "$C"; }
NAME=$(cfg "c.study.name")                       # gpt3s_part4 or gpt3s_part4_t4
P4="protocol/frozen_protocol_${NAME#gpt3s_}.json"  # protocol/frozen_protocol_part4.json or ..._part4_t4.json
PSEED=$(cfg "c.study.pilot_seeds[0]")
LRROOT="runs/${NAME}_lr"
PRACTICE="${NAME}_practice"

if has data; then
  echo "== part 4 ($NAME): the FineWeb shards and the held-out sets =="
  $T prepare-data --config "$C" 2>&1 | tee -a runs/logs/part4_data.log
fi

if has speed; then
  echo "== part 4 ($NAME): speed on this machine =="
  $PY - "$C" <<'EOF' 2>&1 | tee -a runs/logs/part4_speed.log
import os, sys, time
import torch
from tawsp.config import Config
from tawsp.data import prepare_corpus
from tawsp.trainer import Trainer
from tawsp.utils import configure_determinism, resolve_device, sync

c = Config.load(sys.argv[1])
dev = resolve_device(c.train.device)
configure_determinism(c.train.deterministic, fast_matmul=c.train.precision != "fp32")
corpus = prepare_corpus(c.data)
name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev)
tok = c.train.batch_size * c.data.context
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
print(f"this machine: {name}, {ram:.0f} GB of memory; settings: {c.study.name}, {c.train.precision}, "
      f"{c.train.batch_size} sequences of {c.data.context} tokens per update", flush=True)


def timed(cc: Config) -> tuple[float, float, int]:
    tr = Trainer(cc, corpus, 999, dev)
    for _ in range(2):
        tr.train_step()  # warm-up (and, compiled, the compilation)
    sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0, n = time.time(), 5
    for _ in range(n):
        tr.train_step()
    sync(dev)
    mem = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else float("nan")
    skipped = tr.amp_skipped
    del tr
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return (time.time() - t0) / n, mem, skipped


dt, mem, skipped = timed(c)
print(f"{name}{' (compiled)' if c.train.compile else ''}: {dt:.2f} s per update, {tok / dt:,.0f} tokens per second, "
      f"peak GPU memory {mem:.1f} GB" + (f", {skipped} of 7 updates skipped by the float16 scaler (normal at the very start)"
                                           if skipped else ""), flush=True)
if dev.type == "cuda" and not c.train.compile:  # would train.compile help here?
    cc = c.copy()
    cc.train.compile = True
    try:
        dtc, memc, _ = timed(cc)
        print(f"{name} with train.compile = true: {dtc:.2f} s per update, {tok / dtc:,.0f} tokens per second, "
              f"peak GPU memory {memc:.1f} GB ({dt / dtc:.2f} times as fast)")
    except Exception as e:  # noqa: BLE001 - report and keep the uncompiled numbers
        print(f"train.compile = true failed here: {type(e).__name__}: {str(e)[:300]}")
run_h = c.train.total_steps * dt / 3600 * 1.05  # plus about 5% for the held-out evaluations
print(f"one run of {c.train.total_steps:,} updates ({c.train.total_steps * tok / 1e6:,.0f}M tokens): about {run_h:.1f} h")
print(f"step 1, learning rate ({len(c.study.lr_grid)} runs): about {len(c.study.lr_grid) * run_h:.1f} h")
print(f"step 2, practice (the rule and Claude): about {2 * run_h + 0.5:.1f} h")
print(f"step 3, the test, per seed: about {6.5 * run_h + 0.5:.1f} h for plain AdamW at 1, 1.5 and 2 times the length, the "
      f"rule and Claude; {0.5 * run_h:.1f} h more with the half-length plain run")
EOF
fi

if has smoke; then
  echo "== part 4 ($NAME): a 30-update run with one real Claude round (plumbing and memory at full model size) =="
  set +e
  $PY - "$C" <<'EOF' 2>&1 | tee -a runs/logs/part4_smoke.log
import os, resource, sys, time
from tawsp.config import Config
from tawsp.experiments import run_policy

c = Config.load(sys.argv[1])
for k, v in {"train.total_steps": 30, "train.batch_size": 8, "train.eval_every": 10, "train.log_every": 10,
             "train.resume_every": 0, "steer.every": 20, "steer.path_every": 10, "steer.path_store_every": 10,
             "steer.alarm_after": 10, "data.eval_tokens": 100000, "study.name": c.study.name + "_smoke"}.items():
    c.override(k, v)
c.editor.model = os.environ.get("SMOKE_MODEL", "claude-haiku-5-5")  # plumbing only: the real runs use the config's model
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
print(f"this machine has {ram:.0f} GB of memory", flush=True)
t0 = time.time()
s = run_policy(c, "claude_steer", 999, force=True)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # Linux reports kilobytes
st = s["steer"]
need = peak + 1.5  # a real round keeps four more points of the weight path (0.35 GB each)
print(f"smoke run finished in {time.time() - t0:.0f} s: {st['pushes']} push, {st['passes']} pass; peak memory {peak:.1f} GB")
print(f"a real Claude round needs about {need:.0f} GB; this machine has {ram:.0f} GB: "
      + ("fine" if need < 0.9 * ram else "TOO LITTLE for Claude's runs here (plain AdamW runs are fine)"))
EOF
  code=${PIPESTATUS[0]}
  set -e
  if [[ $code -eq 137 || $code -eq 9 ]]; then
    echo "The smoke run was killed: this machine ran out of memory in Claude's round. Plain AdamW runs still work here;" \
         "Claude's runs need a machine with more memory (Colab High-RAM, or Kaggle)." | tee -a runs/logs/part4_smoke.log
  fi
  [[ $code -eq 0 ]] || exit "$code"
fi

if has lr; then
  echo "== part 4 ($NAME), step 1: plain AdamW at each peak learning rate (practice seed $PSEED) =="
  for LR in ${LRS:-$(cfg "' '.join(repr(x) for x in c.study.lr_grid)")}; do
    $T run --config "$C" --set study.name="${NAME}_lr/lr_$LR" --set optim.lr="$LR" --condition adamw --seed "$PSEED" \
      2>&1 | tee -a runs/logs/part4_lr.log
  done
  $PY - "$C" "$LRROOT" "$PSEED" <<'EOF' 2>&1 | tee -a runs/logs/part4_lr.log
import json, math, sys
from pathlib import Path
from tawsp.config import Config

c, root, seed = Config.load(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rows = []
for lr in c.study.lr_grid:
    p = root / f"lr_{lr!r}" / "adamw" / f"seed_{seed}" / "summary.json"
    if p.exists():
        f = json.loads(p.read_text())["final"]
        rows.append((lr, f["sel_nll"], f["audit_nll"]))
for lr, sel, aud in rows:
    print(f"peak lr {lr:g}: perplexity {math.exp(sel):.2f} on the selection text, {math.exp(aud):.2f} on the audit text")
if rows:
    best = min(rows, key=lambda r: r[1])
    edge = best[0] in (min(c.study.lr_grid), max(c.study.lr_grid))
    (root / "choice.json").write_text(json.dumps({"best_lr": best[0], "at_grid_edge": edge, "rows": rows}, indent=1))
    print(f"best on the selection text: {best[0]:g}" + (" (at the edge of the grid: try one more value)" if edge else ""))
EOF
fi

if has practice; then
  LR=$(cfg "repr(c.optim.lr)")
  LRDIR="$LRROOT/lr_$LR"
  [[ -e "$LRDIR/adamw/seed_$PSEED/summary.json" ]] || { echo "no plain AdamW run at optim.lr = $LR on seed $PSEED: run step 1 (lr) first" >&2; exit 1; }
  echo "== part 4 ($NAME), step 2: the jump rule and Claude on practice seed $PSEED (peak lr $LR) =="
  $T study --config "$C" --set study.name="$PRACTICE" --seeds "$PSEED" --conditions "${CONDS:-rule_steer,claude_steer}" \
    2>&1 | tee -a runs/logs/part4_practice.log
  $T steer-report --config "$C" --runs "runs/$PRACTICE" --adamw-root "$LRDIR" --rule-root "runs/$PRACTICE" \
    2>&1 | tee -a runs/logs/part4_practice.log
fi

if has lock; then
  if [[ -e "$P4" ]]; then
    echo "$P4 already exists: Part 4 ($NAME) is locked (it is never re-locked here)"
  else
    echo "== part 4 ($NAME): lock the settings, Claude's instructions and the measuring rules before any test run =="
    $T freeze --config "$C" --out "$P4" --notes "${NOTES:-Part 4 (GPT-3 Small on FineWeb, Claude steering, no judge; study $NAME): the peak learning rate from step 1, the rest from Part 3 and step 2 on the practice seed, fixed before any run on the test seeds.}"
  fi
fi

if has test; then
  [[ -e "$P4" ]] || { echo "Part 4 ($NAME) is not locked: run the lock step once first (in every other session, cell 1 brings the lock from Drive)" >&2; exit 1; }
  SEEDS="${SEEDS:-$(cfg "','.join(str(s) for s in c.study.eval_seeds)")}"
  CONDS_T="${TEST_CONDS:-adamw,rule_steer,claude_steer,adamw_x0.5,adamw_x1.5,adamw_x2}"
  echo "== part 4 ($NAME), step 3: seeds $SEEDS: $CONDS_T =="
  $T study --config "$C" --protocol "$P4" --seeds "$SEEDS" --conditions "$CONDS_T" 2>&1 | tee -a runs/logs/part4_test.log
  $T steer-report --config "$C" 2>&1 | tee -a runs/logs/part4_test.log
fi

if has report; then
  $T steer-report --config "$C" 2>&1 | tee -a runs/logs/part4_test.log
fi
echo "== done: $STAGES =="
