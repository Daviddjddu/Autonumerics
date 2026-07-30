# Original24 Term-Balanced Residual Quality

This is a read-only sidecar aggregation. No solver generation or experiment execution was repeated, no external model was called, and no frozen experiment artifact was modified.

Ordinary residual-only candidates are ranked by the evaluator-owned term-balanced relative residual. The quality threshold is `1e-2`. Quality-pass counts use the fixed 24-problem denominator; missing or metric-invalid selections count as not passing.

## Aggregate Quality

| Experiment | Condition | Metric eligible | Quality pass / 24 | Fail or invalid / 24 |
|---|---|---:|---:|---:|
| Main pipeline | `-` | 24/24 | 22/24 | 2/24 |
| Stability | `baseline` | 23/24 | 20/24 | 4/24 |
| Stability | `no_pipeline_stability` | 23/24 | 19/24 | 5/24 |
| Coarse-to-fine | `coarse_to_dense` | 24/24 | 19/24 | 5/24 |
| Coarse-to-fine | `direct_dense` | 23/24 | 19/24 | 5/24 |

The term-balanced coarse-to-fine quality safeguard is therefore `19/24` for coarse-to-dense and `19/24` for direct dense. Execution-stage runtime, completion, repair, timeout, dense-evaluation, and coarse-rejection records are unchanged.

## Residual-Metric Selections

| Experiment | Condition | Problem | Frozen selection | Corrected selection | Changed | Corrected metric | Pass |
|---|---|---|---|---|:---:|---:|:---:|
| coarse | `coarse_to_dense` | `burgers_1d_viscous_periodic` | `plan_09_spectral_fourier_imex_rk` | `plan_08_fd_backward_euler` | yes | 3.525994e-10 | yes |
| coarse | `coarse_to_dense` | `cahn_hilliard_1d_periodic` | `FD_IMEX_RK4_128` | `FD_IMEX_RK4_128` | no | 0.00010227329 | yes |
| coarse | `coarse_to_dense` | `gray_scott_2d_periodic` | `plan_fd_semi_implicit_100x100` | `plan_fd_semi_implicit_100x100` | no | 0.00024256825 | yes |
| coarse | `direct_dense` | `burgers_1d_viscous_periodic` | `plan_09_spectral_fourier_imex_rk` | `plan_08_fd_backward_euler` | yes | 3.525994e-10 | yes |
| coarse | `direct_dense` | `cahn_hilliard_1d_periodic` | `FD_IMEX_RK4_128` | `FD_IMEX_RK4_128` | no | 0.00024784996 | yes |
| coarse | `direct_dense` | `gray_scott_2d_periodic` | `plan_fd_semi_implicit_100x100` | `plan_fd_semi_implicit_100x100` | no | 0.00024256825 | yes |
| main | `-` | `burgers_1d_viscous_periodic` | `plan_07_fd_implicit_euler_200` | `plan_07_fd_implicit_euler_200` | no | 5.0279827e-15 | yes |
| main | `-` | `cahn_hilliard_1d_periodic` | `plan_fd_implicit_euler_200` | `plan_fd_implicit_euler_200` | no | 1.8538885e-12 | yes |
| main | `-` | `gray_scott_2d_periodic` | `plan_spectral_fourier_64x64` | `plan_fem_crank_nicolson_50x50` | yes | 0.00040480215 | yes |
| stability | `baseline` | `burgers_1d_viscous_periodic` | `plan_04_spectral_fourier_imex_128` | `plan_01_fd_cn_100` | yes | 0.0094930502 | yes |
| stability | `baseline` | `cahn_hilliard_1d_periodic` | `plan_fd_imex_rk_256` | `plan_fd_adaptive_imex_512` | yes | 2.0920669e-05 | yes |
| stability | `baseline` | `gray_scott_2d_periodic` | `plan_fem_backward_euler_50x50` | `plan_fem_backward_euler_50x50` | no | 0.00024728547 | yes |
| stability | `no_pipeline_stability` | `burgers_1d_viscous_periodic` | `plan_03_spectral_dealiased_rk3` | `plan_07_finite_difference_weno_rk3` | yes | 0.0030216807 | yes |
| stability | `no_pipeline_stability` | `cahn_hilliard_1d_periodic` | `plan_03_finite_difference_implicit_euler` | `plan_04_finite_difference_Crank_Nicolson` | yes | 0.0049781334 | yes |
| stability | `no_pipeline_stability` | `gray_scott_2d_periodic` | `plan_03_fd_crank_nicolson` | `plan_03_fd_crank_nicolson` | no | 0.068471703 | no |

## Heat1D Fallback

`plan_09_fdm_adaptive_bdf` under `no_pipeline_stability` is excluded from quality accounting because an explicit analytic solution exists but that candidate recorded only an ordinary solver-reported residual. The frozen selected plan remains `plan_02_fdm_crank_nicolson`, which uses relative L2; selection was not affected.
