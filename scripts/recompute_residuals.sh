#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
export PYTHONPATH="$REPO_ROOT/implementation/main_pipeline:$REPO_ROOT/implementation/residual_evaluation${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_ROOT"
exec "$PYTHON_BIN" \
  "$REPO_ROOT/implementation/residual_evaluation/recompute_term_balanced_residuals.py" \
  --results-root "$REPO_ROOT/results" \
  "$@"
