# Pre-registration of secondary quality metrics

- Written 2026-12-20 13:05 EST, before the main server runs (300 main tasks, 54 ablation tasks) started.
- At that time only the single-problem pilot (`laplace_2d_dirichlet_harmonic`, one trial per system) had been
  inspected; no result of any main task had been seen.
- This note adds documentation only; it does not change the frozen code or configuration. File hashes at the
  time of writing:
  - `case_protocol.py`  sha256 `bd71b3c408a7142bac62740abcc6bc80a1a97f1df0f9193d7ca95a99c3bd56ff`
  - `revision_runner.py` sha256 `7d73525e8e5a0d22c853d665c9d69131cc97ea4d2fff537dc46f332b8cd2fd6f`
  - `config/jobs.csv`    sha256 `2b642e66e1493c7fcfdff3b5cc9a676dfa35d956fb85269e4d087b7024b554d0`

## Primary metric (unchanged)

`score()` in `case_protocol.py`: weighted relative L2 error on the grid returned by the solver, threshold 1e-2;
the Stefan problem additionally requires a relative interface error of at most 1e-2. Pass rates in the main
table use only this metric, consistent with the 12/24 and 22/24 criteria of the original manuscript.

## Secondary metrics (computed offline after the runs, reported as supplementary only)

All secondary metrics are computed from the `solver_output.npz` of the solver selected in each trial, as recorded
in `selection_lock.json`, against the same private reference `reference()` in `case_protocol.py`.

1. **Threshold sweep.** Pass rate of each system at tau in {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}.
2. **Paired comparison of continuous error.** log10(relative L2) per problem and trial; per-problem median
   differences between systems (error ratios) with problem-stratified bootstrap 95% intervals. Trials without
   valid output are counted separately, not imputed.
3. **Relative L-infinity error** max|u - u_ref| / max|u_ref| on the returned grid, to expose local failures such
   as shocks and boundary layers.
4. **Common fine-grid error.** The returned solution is linearly interpolated to a fixed fine grid per problem
   (201x201 in 2D, 2001 points in 1D, 65^3 in 3D) and the relative L2 error is computed there, to remove the bias
   of evaluating only at the solver's own grid points.
5. **Problem-specific metrics.** `burgers_1d_riemann_step_shock`: relative L1 error;
   `stefan_1d_one_phase_similarity`: interface error reported separately; `advection_2d_vortex_reversal`: the
   intermediate time t=4 as before.
6. **Grid size of the selected solver.** Distribution of degrees of freedom of the selected solvers and its
   relation to error, to test whether the multi-agent system tends to select coarse grids (observed in the pilot:
   16x16, relative L2 2.2e-3).

## Reporting rules

- Secondary metrics do not change how the main-table conclusions are decided.
- Where secondary and primary metrics disagree, both are reported.
- Any metric not listed here is labelled as post hoc exploratory analysis.

(English translation of the original note, which was written in Chinese.)
