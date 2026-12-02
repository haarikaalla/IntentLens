#!/usr/bin/env bash
# One-command reproduction (Linux/macOS). Run from paper/springer:  bash reproduce.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
"$PY" -m pip install -q -e "$here/../../software/askwhen[test]" matplotlib
mkdir -p "$here/analysis/logs"
"$PY" -m pytest -q "$here/../../software/askwhen/tests" | tee "$here/analysis/logs/pytest.log"
(cd "$here/analysis" && "$PY" run_analysis.py > logs/run_analysis.log 2>&1)
if command -v tectonic >/dev/null; then (cd "$here" && tectonic intentlens_springer.tex > analysis/logs/latex.log 2>&1); fi
echo "Done: figures/, tables/, results/numbers.tex, results/analysis_results.json, intentlens_springer.pdf"
