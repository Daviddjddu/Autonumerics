# Residual Evaluation Results

This directory contains the evaluator-owned term-balanced residual records and
the final aggregate tables derived from the archived experiment artifacts.
These sidecars are needed only to reproduce the included paper-result tables.
The current pipeline computes the same metric directly for every new run, so
users do not need to run a separate residual evaluation.

## Metric

For an ordinary PDE written as

`sum_j T_j(u_h) - f = 0`,

the reported residual is

`||sum_j T_j(u_h) - f||_L2 / (sum_j ||T_j(u_h)||_L2 + ||f||_L2 + 1e-12)`.

The evaluator reconstructs the PDE terms independently. Candidate-returned
residual arrays and scalar residual values are not used as the authoritative
metric. Explicit analytic solutions use relative L2 error, and implicit
analytic relations use the implicit-relation residual.

## Authoritative Layout

- `evaluations/original24_main/`: residual-only Original24 main-pipeline
  candidates.
- `evaluations/original24_stability/`: residual-only candidates from both
  stability conditions.
- `evaluations/original24_coarse_to_fine/`: residual-only candidates from both
  Design B branches.
- `evaluations/direct_gpt_original24/`: residual-only Direct GPT candidates
  under the same metric.
- `evaluations/codepde5/`: one five-problem pool. The compressible
  Navier--Stokes case uses `Gamma=5/3` and contains four
  parameter-consistent candidates.
- `aggregates/original24_quality/`: read-only Original24 quality aggregation
  using the term-balanced residual.
- `aggregates/hard25_execution_only/`: Hard25 execution-only ablation
  aggregation; no Hard25 residual-quality claim is made.
- `tables/`: the only release table bundle. It contains machine-readable JSON,
  reviewer-readable Markdown, and LaTeX.

The root `RESULTS_MANIFEST.json` identifies these paths as the sole
authoritative aggregate and table outputs. The repository-level
`RELEASE_MANIFEST.sha256` verifies the complete release.

## Runtime Scope

- Original24 main-pipeline `runtime_s` covers the successful fresh-code
  restart round of the selected candidate and excludes earlier failed restart
  rounds.
- Stability condition wall time excludes shared formulation and planner
  generation, but includes condition-specific scoring, selection, code
  generation, execution, repair, and final selection.
- Coarse-to-fine branch time starts from the shared initial code and includes
  branch solver attempts and Critic repairs. It excludes shared formulation,
  planning, selection, and initial code generation.
- Residual evaluation time is evaluator overhead and is excluded from the
  reported solver or branch runtime.

## Reproduction Scripts

The corresponding read-only tools are under
`implementation/residual_evaluation/`:

- `residual_metrics.py`
- `recompute_term_balanced_residuals.py`
- `recompute_direct_gpt_residuals.py`
- `aggregate_original24_residual_quality.py`
- `reaggregate_hard25_execution_only.py`
- `generate_summary_tables.py`

No external model call is required to regenerate the aggregate tables from the
included evaluation records.
