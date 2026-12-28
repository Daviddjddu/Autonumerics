#!/usr/bin/env bash
set -euo pipefail

work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$work")"
python_bin="${REV_PYTHON:-python3}"
release="$root/AutoNumerics_V1/release"
manifest="${REV_MANIFEST:-$work/config/jobs.csv}"
results="${REV_RESULTS:-$work/runs/realtime}"
model="${OPENAI_MODEL:-gpt-4.1-2025-04-14}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

command="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command" in
  smoke)
    "$python_bin" "$work/smoke_test.py" "$@"
    ;;
  offline)
    "$python_bin" "$work/grid_study.py"
    "$python_bin" "$work/archive_checks.py" --residual-pairs
    ;;
  pilot|main|ablation|expansion)
    if [[ "$command" == pilot ]]; then
      token_cap="${REV_TOKEN_CAP:-250000}"
      results="${REV_RESULTS:-$work/runs/realtime_pilot}"
    else
      token_cap="${REV_TOKEN_CAP:?Set REV_TOKEN_CAP to the shared cap locked after the pilot}"
      if [[ "$command" == expansion ]]; then results="${REV_RESULTS:-$work/runs/realtime_expansion}"; fi
    fi
    "$python_bin" "$work/revision_runner.py" --phase "$command" --manifest "$manifest" --output "$results" \
      --model "$model" --tokens "$token_cap" --workers "${REV_WORKERS:-2}" "$@"
    ;;
  summary)
    "$python_bin" "$work/summarize_runs.py" --manifest "$manifest" --runs "$results" \
      --out "${REV_TABLES:-$work/tables/realtime}" "$@"
    ;;
  batch-prepare|batch-submit|batch-status|batch-download|batch-collect)
    label="${REV_BATCH_LABEL:-revision_blind_pilot}"
    common=(--experiment-label "$label" --job-root "$work/batch/jobs"
            --frozen-manifest "$release/frozen_artifacts_manifest.json")
    cd "$release"
    export PYTHONPATH="$release/implementation/blind_evaluator"
    export OPENAI_BASE_URL="${REV_BATCH_BASE_URL:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
    if [[ "$command" == batch-prepare ]]; then
      "$python_bin" -m blind_evaluator.run_blind_evaluator_batch prepare "${common[@]}" \
        --existing-results-root "$release/results/paper_result_0711/original24_main_pipeline" \
        --model "${REV_BATCH_MODEL:-$model}" --problem-id poisson_2d_dirichlet_sin_sin \
        --problem-id heat_1d_neumann_cosine --problem-id wave_1d_dirichlet_sine \
        --problem-id advection_2d_periodic_sin "$@"
    elif [[ "$command" == batch-collect ]]; then
      "$python_bin" -m blind_evaluator.run_blind_evaluator_batch collect "${common[@]}" \
        --output-root "$work/batch/selections" --private-root "$work/batch/private" "$@"
    else
      "$python_bin" -m blind_evaluator.run_blind_evaluator_batch "${command#batch-}" "${common[@]}" "$@"
    fi
    ;;
  *)
    echo 'Commands: smoke offline pilot main ablation expansion summary batch-prepare batch-submit batch-status batch-download batch-collect'
    ;;
esac
