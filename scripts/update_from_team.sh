#!/usr/bin/env bash
# Get the team's latest code and shared results: fast-forward pull, then load plan/results/ into runs/
# (never overwriting results produced on this machine). Run from the UI ("Get the team's latest") or by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[[ -x "$PY" ]] || PY=".venv/Scripts/python.exe"

echo "== pull the team's latest =="
if ! git pull -q --ff-only; then
  echo "Your copy has local commits or changes that conflict with the team's. Commit or stash them, then try again." >&2
  exit 1
fi
git log -1 --format="now at %h: %s (%an, %cr)"
echo "== load shared results =="
"$PY" -m tawsp.ui.share import
echo "Done. If the code changed, restart the UI (Ctrl-C, then .venv/bin/tawsp ui) to use it."
