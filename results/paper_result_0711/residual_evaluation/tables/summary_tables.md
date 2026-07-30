# Final Experiment Summary Tables

All residual-only rows use the evaluator-owned term-balanced relative residual with epsilon `1e-12`. The metric is computed by read-only evaluation of the archived solver artifacts. Lower diagnostics are better.

## Original24 Main Pipeline

| PDE | Selected diagnostic | Metric | Successful-round runtime (s) |
|---|---:|---|---:|
| Advection 2D | 7.66e-08 | Relative L_2 | 91.1 |
| Allen-Cahn 1D | 8.08e-04 | Relative L_2 | 20.6 |
| Biharmonic 2D | 8.13e-01 | Relative L_2 | 47.4 |
| Viscous Burgers 1D | 5.03e-15 | Term-balanced residual | 17.8 |
| Inviscid Burgers 1D | 5.95e-11 | Implicit residual | 21.3 |
| Cahn-Hilliard 1D | 1.85e-12 | Term-balanced residual | 12.2 |
| Convection-diffusion 2D | 5.75e-03 | Relative L_2 | 101.4 |
| Linear acoustics 1D | 1.95e-04 | Relative L_2 | 73.1 |
| Fokker-Planck 2D | 5.76e-03 | Relative L_2 | 15.9 |
| Gray-Scott 2D | 4.05e-04 | Term-balanced residual | 64.7 |
| Heat 1D | 1.14e-05 | Relative L_2 | 21.0 |
| Heat 2D | 1.62e-05 | Relative L_2 | 34.8 |
| Helmholtz 2D | 3.70e-05 | Relative L_2 | 25.9 |
| Helmholtz 5D | 3.06e-03 | Relative L_2 | 27.9 |
| KdV 1D | 2.77e-05 | Relative L_2 | 14.1 |
| Laplace 2D | 2.43e-05 | Relative L_2 | 27.8 |
| Maxwell 3D | 8.33e-11 | Relative L_2 | 65.3 |
| Navier-Stokes 2D | 1.00e-06 | Relative L_2 | 79.3 |
| Poisson 2D | 2.33e-15 | Relative L_2 | 17.5 |
| Reaction-diffusion 2D | 6.53e-02 | Relative L_2 | 43.6 |
| Schrodinger 1D | 2.01e-14 | Relative L_2 | 20.8 |
| Shallow water 1D | 2.28e-11 | Relative L_2 | 17.7 |
| Vorticity 2D | 2.56e-04 | Relative L_2 | 15.9 |
| Wave 1D | 3.77e-14 | Relative L_2 | 22.5 |

Quality pass at `1e-2`: **22/24**.
 Runtime is measured only for the successful fresh-code restart round of the selected candidate; it excludes any earlier failed restart round.

## Original24 Stability Ablation

### Primary Intention-to-Treat (24/24)

| Metric | Baseline | No stability | Delta | W/T/L |
|---|---:|---:|---:|---:|
| Mean candidate completion | 0.9417 | 0.9167 | +0.0250 | 2/21/1 |
| Mean restart-penalized execution score | 0.9083 | 0.8800 | +0.0283 | 7/11/6 |
| Mean successful plans (of 5) | 4.7083 | 4.5833 | +0.1250 | 2/21/1 |

Candidate completion is the mean successful fraction among the top five selected plans. Problem-level ITT completion is **23/24** for baseline and **23/24** without stability.
 Mean condition wall time among the 23 completed conditions is **168.0 s** and **165.6 s**, respectively. This condition timer excludes shared formulation and planner generation, but includes condition-specific scoring, selection, code generation, execution, repair, and final selection.

### Both-Condition-Completed Sensitivity (23/24)

| Metric | Baseline | No stability | Delta | W/T/L |
|---|---:|---:|---:|---:|
| Mean candidate completion | 0.9826 | 0.9565 | +0.0261 | 2/20/1 |
| Mean restart-penalized execution score | 0.9478 | 0.9183 | +0.0296 | 7/10/6 |
| Mean successful plans (of 5) | 4.9130 | 4.7826 | +0.1304 | 2/20/1 |

## Original24 Coarse-to-Fine Design B

| Metric | Result |
|---|---:|
| Completed runtime pairs | 23/24 |
| Mean runtime delta (direct - coarse) | +29.94 s |
| Median runtime delta (direct - coarse) | +14.68 s |
| Runtime reduction vs direct dense | +38.98% |
| Faster/tie/slower | 15/0/8 |
| Coarse rejections | 8/114 |
| ITT branch completion (coarse/direct) | 24/24 / 23/24 |
| Quality pass (coarse/direct) | 19/24 / 19/24 |

Runtime is total branch wall time per problem across all selected plans. It includes coarse/dense solver attempts and Critic repair after branch entry, but excludes shared formulation, planning, selection, and initial code generation.

## AutoNumerics vs Direct GPT

| PDE | Metric | AutoNumerics | GPT-4.1 median (success/3) | GPT-5.5 median (success/3) |
|---|---|---:|---:|---:|
| Advection 2D | Relative L_2 | 7.66e-08 | 5.42e-02 (3/3) | 6.37e-16 (3/3) |
| Allen-Cahn 1D | Relative L_2 | 8.08e-04 | 1.74e-04 (3/3) | 1.05e-05 (3/3) |
| Biharmonic 2D | Relative L_2 | 8.13e-01 | 3.41e-01 (2/3) | failed (0/3) |
| Viscous Burgers 1D | Term-balanced residual | 5.03e-15 | 4.70e-04 (3/3) | 2.27e-03 (3/3) |
| Inviscid Burgers 1D | Implicit residual | 5.95e-11 | failed (0/3) | failed (0/3) |
| Cahn-Hilliard 1D | Term-balanced residual | 1.85e-12 | 9.98e-01 (3/3) | 9.67e-04 (1/3) |
| Convection-diffusion 2D | Relative L_2 | 5.75e-03 | 6.87e-01 (3/3) | failed (0/3) |
| Linear acoustics 1D | Relative L_2 | 1.95e-04 | 7.64e-04 (3/3) | 3.07e-16 (1/3) |
| Fokker-Planck 2D | Relative L_2 | 5.76e-03 | failed (0/3) | failed (0/3) |
| Gray-Scott 2D | Term-balanced residual | 4.05e-04 | 2.68e-01 (3/3) | failed (0/3) |
| Heat 1D | Relative L_2 | 1.14e-05 | 3.25e-05 (3/3) | 4.05e-06 (3/3) |
| Heat 2D | Relative L_2 | 1.62e-05 | 4.07e-06 (3/3) | 4.30e-05 (3/3) |
| Helmholtz 2D | Relative L_2 | 3.70e-05 | 8.86e-05 (3/3) | 2.21e-05 (1/3) |
| Helmholtz 5D | Relative L_2 | 3.06e-03 | failed (0/3) | 8.77e-16 (3/3) |
| KdV 1D | Relative L_2 | 2.77e-05 | failed (0/3) | 8.72e-09 (1/3) |
| Laplace 2D | Relative L_2 | 2.43e-05 | 1.52e-04 (3/3) | 2.99e-05 (3/3) |
| Maxwell 3D | Relative L_2 | 8.33e-11 | failed (0/3) | failed (0/3) |
| Navier-Stokes 2D | Relative L_2 | 1.00e-06 | failed (0/3) | 4.02e-14 (3/3) |
| Poisson 2D | Relative L_2 | 2.33e-15 | 2.07e-04 (3/3) | 1.25e-05 (1/3) |
| Reaction-diffusion 2D | Relative L_2 | 6.53e-02 | 4.22e-01 (3/3) | 6.54e-02 (3/3) |
| Schrodinger 1D | Relative L_2 | 2.01e-14 | 8.83e-01 (3/3) | 2.98e-16 (3/3) |
| Shallow water 1D | Relative L_2 | 2.28e-11 | 7.58e-04 (3/3) | 2.36e-11 (1/3) |
| Vorticity 2D | Relative L_2 | 2.56e-04 | 3.17e-03 (3/3) | failed (0/3) |
| Wave 1D | Relative L_2 | 3.77e-14 | 7.64e-09 (3/3) | 2.96e-11 (3/3) |

Direct-model values are medians over successful runs only. A per-problem advantage based on one successful run out of three should be interpreted cautiously.
GPT-4.1 produced usable diagnostics in **53/72** attempts and on **18/24** problems; GPT-5.5 produced **39/72** and **17/24**, respectively.

## CodePDE-Derived Five-Problem Evaluation

| PDE | Diagnostic | Selected plan | Candidates evaluated |
|---|---:|---|---:|
| Advection 1D | 1.06e-03 | `plan_10_fv_high_order_weno_ssprk3` | 5 |
| Viscous Burgers 1D | 2.28e-02 | `plan_06_fem_linear_lagrange_backward_euler` | 4 |
| Reaction-diffusion 1D | 1.15e-03 | `plan_spectral_imex_1024` | 4 |
| Compressible NS 1D | 3.15e-02 | `plan_04_fd_imex_2nd_order` | 4 |

Four diagnostics are reportable and use the evaluator-owned term-balanced residual. Darcy 2D is excluded because the reconstructed coefficient is not positivity-preserving; its raw evaluation record is retained for traceability. The reportable values are not nRMSE and must not be numerically compared with the published CodePDE nRMSE columns.

## Hard25 Ablations

The authoritative Hard25 tables are generated in `../aggregates/hard25_execution_only/hard25_execution_only_tables.tex`. Hard25 residual-quality counts are intentionally omitted.
