#!/usr/bin/env bash
# Share this machine's results with the team: copy the small result files into plan/results/ (tracked), commit
# only plan/ as you, and push. Run from the UI ("Share with the team") or by hand. Checkpoints are never shared.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[[ -x "$PY" ]] || PY=".venv/Scripts/python.exe"

echo "== copy results into plan/results/ =="
"$PY" -m tawsp.ui.share export

git add -- plan
if git diff --cached --quiet -- plan; then
  echo "Nothing new to share: the team already has everything."
  exit 0
fi
n=$(git diff --cached --name-only -- plan | wc -l | tr -d ' ')
echo "== commit $n file(s) under plan/ as $(git config user.name) =="
git commit -q -m "Share results ($n files) from $(git config user.name)" -- plan
echo "== push =="
if ! git push -q; then
  echo "The remote has new commits: rebasing on them, then pushing again."
  if ! git pull -q --rebase --autostash; then
    git rebase --abort 2>/dev/null || true
    echo "Could not combine with the team's latest changes automatically. Ask in the chat before forcing anything." >&2
    exit 1
  fi
  git push -q
fi
echo "Shared: teammates see it after “Get the team’s latest” (or git pull)."
