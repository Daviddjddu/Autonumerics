#!/usr/bin/env bash
set -uo pipefail

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://us.api.openai.com/v1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$REPO_ROOT/implementation/main_pipeline:$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

if command -v caffeinate >/dev/null 2>&1; then
  PYTHON_RUNNER=(caffeinate -dimsu "$PYTHON_BIN")
else
  PYTHON_RUNNER=("$PYTHON_BIN")
fi

OUTPUT_BASE="${AUTONUMERICS_OUTPUT_ROOT:-$REPO_ROOT/outputs}"
COARSE_ROOT="$OUTPUT_BASE/original24/coarse_to_fine"
STABILITY_ROOT="$OUTPUT_BASE/original24/stability"

mkdir -p "$COARSE_ROOT"
mkdir -p "$STABILITY_ROOT"

echo "=== Starting original24 coarse-to-fine ablation: Design B ==="
echo "Output root: $COARSE_ROOT"
echo "Started at: $(date)"

COARSE_EXIT=0
STABILITY_EXIT=0

"${PYTHON_RUNNER[@]}" "$SCRIPT_DIR/run_coarse_mechanism_ablation.py" \
  --which original24 \
  --design B \
  --num-plans 10 \
  --top-k 5 \
  --max-restart-rounds 2 \
  --solver-timeout-s 120 \
  --branch-timeout-s 480 \
  --problem-timeout-s 1200 \
  --output-root "$COARSE_ROOT" || COARSE_EXIT=$?

echo "=== Finished original24 coarse-to-fine ablation with exit code $COARSE_EXIT ==="
echo "Finished at: $(date)"

echo "=== Starting original24 stability ablation ==="
echo "Output root: $STABILITY_ROOT"
echo "Started at: $(date)"

"${PYTHON_RUNNER[@]}" "$SCRIPT_DIR/runner_ablation_study.py" \
  --which original24 \
  --conditions baseline no_pipeline_stability \
  --evaluation-mode full \
  --num-plans 10 \
  --top-k 5 \
  --max-restart-rounds 2 \
  --coarse-retries 4 \
  --dense-retries 2 \
  --coarse-only-retries 4 \
  --solver-timeout-s 120 \
  --condition-timeout-s 480 \
  --problem-timeout-s 1200 \
  --output-root "$STABILITY_ROOT" || STABILITY_EXIT=$?

echo "=== Finished original24 stability ablation with exit code $STABILITY_EXIT ==="
echo "Finished at: $(date)"

echo "=== original24 ablation script summary ==="
echo "coarse_to_fine_exit_code=$COARSE_EXIT"
echo "stability_exit_code=$STABILITY_EXIT"

if [ "$COARSE_EXIT" -ne 0 ] || [ "$STABILITY_EXIT" -ne 0 ]; then
  exit 1
fi
