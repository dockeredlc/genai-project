#!/usr/bin/env bash
# Pack the code for Colab: dist/part4_code.zip holds the working tree's code (committed or not), without runs, data,
# the virtual environment or git history. Put it in Google Drive as MyDrive/tawsp_part4/part4_code.zip; the notebook
# (notebooks/part4_colab_A100.ipynb) unpacks it. Make a new one whenever the code changes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
rm -f dist/part4_code.zip
git ls-files -co --exclude-standard -- src configs scripts tests protocol notebooks pyproject.toml README.md \
  | grep -v '/__pycache__/' | zip -q dist/part4_code.zip -@
echo "dist/part4_code.zip: $(du -h dist/part4_code.zip | cut -f1), $(unzip -l dist/part4_code.zip | tail -1 | awk '{print $2}') files"
