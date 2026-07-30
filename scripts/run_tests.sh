#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

export PYTHONPATH="$REPO_ROOT/implementation/main_pipeline:$REPO_ROOT/implementation/ablations:$REPO_ROOT/implementation/blind_evaluator:$REPO_ROOT/implementation/residual_evaluation${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" -m unittest discover \
  -s "$REPO_ROOT/implementation/blind_evaluator/blind_evaluator/tests" \
  -p "test_*.py"
"$PYTHON_BIN" -m unittest discover \
  -s "$REPO_ROOT/implementation/residual_evaluation/tests" \
  -p "test_*.py"
"$PYTHON_BIN" "$REPO_ROOT/benchmarks/validate_benchmark.py"

LOCAL_PATH_PATTERN="/""Users/|/private/""tmp/|/var/""folders/"
if grep -RInE \
  --exclude-dir=.git \
  --exclude='*.npy' \
  --exclude='*.pyc' \
  "$LOCAL_PATH_PATTERN" \
  "$REPO_ROOT"; then
  echo "Local absolute path leakage detected." >&2
  exit 1
fi

echo "All offline tests and portability checks passed."
