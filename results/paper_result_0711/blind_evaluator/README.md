# Original-24 Blind Evaluator Archive

This directory is the final sidecar archive for the GPT-4.1 agent-based Blind
Evaluator on frozen Original-24 and CodePDE-five main-pipeline candidate pools.

## Definition

`oracle-best` is the candidate with the lowest authoritative evaluator-side
diagnostic under the final metric policy.
The Blind Evaluator independently ranks the same saved candidate solvers using
sanitized PDE information, plans, safe code summaries, execution metadata, and
sidecar solver-only timing. It does not receive analytical/reference solutions,
exact errors, old evaluator scores, old rankings, or old selections.

## Coverage and Result

- Candidate pools evaluated: 24/24
- Blind abstentions: 0
- Blind-selected candidate passes the final quality threshold: 12/24 (50.0%)
- Exact Blind top-1 / oracle-best agreement: 6/24 (25.0%)
- Blind-selected candidate has the lowest authoritative diagnostic: 7/24 (29.2%)
- Blind-selected candidate is within the lowest three authoritative diagnostics: 14/24 (58.3%)

These are downstream comparison statistics. Updating evaluator-side residuals
does not rerun or alter any Blind Evaluator request, response, ranking, or
selection.

The Biharmonic code tree in this archive has plan IDs matching the frozen
evaluated candidate table and is covered by the repository release hash
manifest.

## Blind-Selected Error Rank

Ranks are ascending within each problem under the final evaluator metric: 1 is
the smallest diagnostic. Tied values share rank 1; this occurs for
`vorticity_2d`, whose Blind-selected and oracle-selected plans have effectively
identical L2 error.

| Problem | Rank |
|---|---:|
| advection_2d_periodic_sin | 1 / 5 |
| allen_cahn_1d_stationary_tanh | 3 / 5 |
| biharmonic_2d_dirichlet_sin_sin | 5 / 5 |
| burgers_1d_viscous_periodic | 4 / 5 |
| burgers_inviscid_1d_periodic_implicit | 5 / 5 |
| cahn_hilliard_1d_periodic | 4 / 5 |
| convection_diffusion_2d_periodic_mode | 2 / 4 |
| euler_1d_linear_acoustics | 5 / 5 |
| fokker_planck_2d_ou_gaussian | 3 / 4 |
| gray_scott_2d_periodic | 4 / 4 |
| heat_1d_neumann_cosine | 1 / 4 |
| heat_2d_dirichlet_sin_sin | 2 / 5 |
| helmholtz_2d_dirichlet_sin_sin | 4 / 5 |
| helmholtz_5d_dirichlet_prod_sin | 4 / 5 |
| kdv_1d_soliton | 2 / 5 |
| laplace_2d_dirichlet_harmonic | 5 / 5 |
| maxwell_3d_plane_wave_periodic | 1 / 3 |
| navier_stokes_2d_taylor_green | 1 / 5 |
| poisson_2d_dirichlet_sin_sin | 1 / 5 |
| reaction_diffusion_2d_linear_dirichlet | 5 / 5 |
| schrodinger_1d_free_periodic_mode | 2 / 5 |
| shallow_water_1d_linearized | 2 / 5 |
| vorticity_2d_diffusion_mode | 1 / 5 |
| wave_1d_dirichlet_sine | 1 / 4 |

## Contents

- `outputs/`: 24 authoritative `blind_selection.json` records.
- `private_alias_maps/`: private alias-to-plan maps required for downstream
  comparison; never exposed to the Blind Evaluator.
- `batch_provenance/`: sanitized Batch API requests, responses, submission,
  status, and collection record.
- `comparisons/oracle_selection/`: top-1 selection comparison against frozen
  oracle-best selections.
- `comparisons/error_rank/`: Blind-selected frozen error and within-pool rank.
- `../../../implementation/blind_evaluator/`: the sidecar evaluator,
  sanitizer, integrity, Batch, comparison, and test code used to create this
  archive.
- `codepde5/`: final GPT-4.1 v3 selections, private alias maps, and read-only
  comparisons for the five CodePDE-derived candidate pools. The v3 prompt is
  the v2 rubric plus an explicit no-gap rank serialization contract; it is not
  pooled with the Original-24 v2 results.
