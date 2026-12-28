# Results Audit Guide

This file is the entry point for auditing a manuscript against the released
AutoNumerics results. It does not introduce another copy of any result table.

## Revised manuscript

This guide describes the results of the original submission. In the revised
manuscript, all 24 main-benchmark problems are scored by the relative L2 error
with one program, and the oracle-free selection uses numerical evidence. For
the main benchmark, the comparison with direct GPT generation, and all
controlled experiments, use the files listed in `revision/README.md`; they
supersede `original24_main`, `direct_gpt` and the Blind Evaluator selections
described below. The paired ablations and the CodePDE cases are unchanged.

## Source Of Truth

Read these files in order:

1. `results/paper_result_0711/RESULTS_MANIFEST.json`
2. `results/paper_result_0711/residual_evaluation/tables/summary_tables.json`
3. `results/paper_result_0711/residual_evaluation/aggregates/original24_quality/original24_quality_summary.json`
4. `results/paper_result_0711/residual_evaluation/aggregates/hard25_execution_only/hard25_execution_only_summary.json`
5. `results/paper_result_0711/blind_evaluator/README.md`

The Markdown and LaTeX files in
`results/paper_result_0711/residual_evaluation/tables/` are rendered views of
the JSON table data. The Hard25 aggregate directory contains a generator
intermediate that is already incorporated into `all_summary_tables.tex`; it is
not a separate result version. No table outside this final bundle should be
cited.

## JSON Map

In `summary_tables.json`:

- `original24_main`: selected diagnostic, metric type, runtime, and fixed
  24-problem quality accounting.
- `original24_stability`: primary intention-to-treat and
  both-condition-completed stability analyses.
- `original24_coarse_to_fine`: Design B branch runtime, completion, coarse
  rejection, and Original24 quality safeguard.
- `direct_gpt`: per-problem AutoNumerics versus direct GPT-4.1/GPT-5.5
  diagnostics and successful-run counts.
- `codepde5`: evaluator-owned records for all five CodePDE-derived problems,
  including four reportable diagnostics and the explicitly excluded Darcy
  record.
- `hard25`: execution-only Hard25 stability and coarse-to-fine aggregates.

## Metric Policy

Explicit analytic solutions use relative L2 error. Implicit analytic
relations use an implicit-relation residual. Ordinary residual-only problems
use the evaluator-owned term-balanced relative residual

`||sum_j T_j(u_h) - f||_L2 / (sum_j ||T_j(u_h)||_L2 + ||f||_L2 + 1e-12)`.

The term-balanced residual was computed from archived solver artifacts in a
read-only evaluator-side pass for the included experiments. It did not
regenerate plans or code, call an external model, change execution outcomes,
or alter recorded runtimes. The current released pipeline computes this metric
directly for new runs.

Do not report a candidate-returned residual, an
`old_solver_reported_relative_residual`, or a residual from a raw candidate
file as the authoritative diagnostic.

## Runtime Policy

- Original24 main-pipeline runtime covers the successful fresh-code restart
  round of the selected candidate. It excludes earlier failed restart rounds.
- Stability-ablation condition wall time excludes shared formulation and
  planner generation. It includes condition-specific scoring, selection, code
  generation, execution, repair, and final selection.
- Coarse-to-fine Design B branch time begins from shared initial code. It
  includes branch solver attempts and Critic repair, and excludes shared
  formulation, planning, selection, and initial code generation.
- Evaluator-side residual computation time is not included in solver or branch
  runtime.

Do not describe the coarse-to-fine percentage as an end-to-end pipeline
speedup.

## Reporting Constraints

- Original24 uses a fixed denominator of 24 unless a sensitivity subset is
  explicitly identified.
- Hard25 is an execution-robustness and runtime stress test. Do not report a
  Hard25 residual-quality safeguard.
- Direct-model values are medians over successful runs among three replicates.
  Always retain each success count.
- CodePDE-derived term-balanced residuals are not nRMSE and must not be
  numerically compared with published CodePDE nRMSE columns.
- Do not report the Darcy diagnostic. Its raw evaluation is retained, but
  `reportable` is false because the reconstructed Darcy coefficient is not
  positivity-preserving.
- Blind Evaluator agreement and error-rank results are a separate selector
  analysis; they do not replace the frozen primary evaluator selections.
- The CodePDE compressible Navier--Stokes run under
  `codepde_data_derived_5_main_pipeline/` is the run of 2026-07-27 with
  `Gamma=5/3`, as stated in the problem. It is the run evaluated in
  `residual_evaluation/evaluations/codepde5/` and reported in the paper. It
  replaces an earlier run (2026-07-11) in which the problem statement was
  parsed with `Gamma=5.0`; that run remains in the git history. The Blind
  Evaluator records for this one problem (`blind_evaluator/codepde5/`) were
  made on the earlier candidate pool and are not used in the paper.
- Files under `results/provenance/` are raw execution-accounting inputs used
  to reconstruct incomplete top-level condition records. Historical path
  labels and superseded diagnostic fields inside those files are preserved
  verbatim for traceability and must not be cited as final metrics.

## Integrity

`frozen_artifacts_manifest.json` hashes the release contents, excluding only
the manifest itself and explicitly ignored generated-output/cache locations.
Run:

```bash
PYTHONPATH=implementation/blind_evaluator python - <<'PY'
from pathlib import Path
from blind_evaluator.integrity import load_manifest, verify_manifest

root = Path(".").resolve()
print(verify_manifest(root, load_manifest(root / "frozen_artifacts_manifest.json")))
PY
```

The expected result is `"ok": true`.
