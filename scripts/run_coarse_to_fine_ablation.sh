#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
export PYTHONPATH="$REPO_ROOT/implementation/main_pipeline:$REPO_ROOT/implementation/ablations${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" "$REPO_ROOT/implementation/ablations/run_coarse_mechanism_ablation.py" "$@"

