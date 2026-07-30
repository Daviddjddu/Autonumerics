#!/usr/bin/env bash
set -euo pipefail

# Runs only frozen final solve_pde functions in subprocesses. It does not invoke
# the original pipeline, planner, coder, critic, evaluator, or an external API.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="$ROOT_DIR/implementation/blind_evaluator${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT_DIR"

TIMEOUT_S="${1:-120}"
RUN_ID="${2:-solver_replay_$(date +%Y-%m-%d_%H-%M-%S)}"

printf '[SolverReplay] Run ID: %s\n' "$RUN_ID"

for experiment in \
  original24_main \
  codepde5_main \
  original24_stability \
  hard25_stability \
  original24_coarse_to_fine \
  hard25_coarse_to_fine
do
  printf '\n[SolverReplay] Starting %s\n' "$experiment"
  PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN:-python3}" -m blind_evaluator.solver_replay_timing \
    --experiment "$experiment" \
    --results-root "$ROOT_DIR/results" \
    --output-root blind_evaluator_outputs \
    --timeout-s "$TIMEOUT_S" \
    --run-id "$RUN_ID" \
    --resume
  printf '[SolverReplay] Completed %s\n' "$experiment"
done
