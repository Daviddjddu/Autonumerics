# Experiments added in the revised manuscript (December 2026)

This directory contains the code, configuration, per-trial results and analysis outputs of the experiments added in the
revised manuscript: the controlled study on 12 problems (AutoNumerics, a single agent and repeated one-shot sampling at
equal token budget), the oracle-free selector with generated Layer C checks, the component ablations, the screening
sensitivity analysis, the grid-refinement studies, and the uniform scoring of the 24-problem main benchmark. The results of
the original submission remain in `../results/paper_result_0711/`.

The complete runs (plans, generated solvers, solver outputs, selection records, API usage) are deposited at **Zenodo**,
all versions: [doi:10.5281/zenodo.25703364](https://doi.org/10.5281/zenodo.25703364). Extract both archives inside this directory:

| Archive | Contents |
|---|---|
| `autonumerics_revision_runs.tar.gz` | frozen server runs (main, ablation trials 1-3, one-shot trials 1-5), pilot, refinement study |
| `autonumerics_revision_runs_part2.tar.gz` | equal-token baselines, runs without evidence, one-shot trials 6-10, ablation trials 4-10, generated Layer C tables, evidence and selections, rescored main benchmark, cached reruns |

Each archive has a manifest with the sha256 of every file.

## Layout

The scripts expect the workspace layout they were run in; `setup_layout.sh` recreates it.

| Path | Contents |
|---|---|
| `paper_revision_work/` | code, job lists (`config/`), analysis outputs (`tables/`, `figures/`) |
| `server_results_20261220/` | tables and logs of the frozen server runs |
| `server_results_matched_20261229/`, `server_results_no_diagnostics_20261229/`, `server_results_one_shot_extra_20261229/`, `server_results_ablation_extra_20261230/` | job lists, tables and logs of the later server runs |
| `AutoNumerics_V2/src/autonumerics_v2/compat_v1_runtime/` | sandboxed solver execution used at run time |
| `AutoNumerics_V1/release` | created by `setup_layout.sh`: a link to the repository root |
| `notes/` | pre-registration of the secondary metrics; infrastructure events and reruns |
| `RELEASE_PROVENANCE.json` | sha256 of every released code and configuration file |

## The oracle-free selector

| Component | File |
|---|---|
| Layers A (agreement) and B (self-convergence) | `selection_evidence.py` |
| Layer C, generated checks: full prompts (`PROMPT`, `REVIEW`), validation and evaluation | `auto_checks.py` |
| Evidence, selection and pools of the final selector | `auto_selector.py` |
| Selection prompt | `../implementation/blind_evaluator/` |
| Layer C, manually written checks of the frozen runs | `public_checks.py` |
| Offline check that no reference solution or score reaches the oracle-free selector | `leak_audit.py` |

## Where each result comes from

Numbers refer to the revised manuscript. All paths are relative to `paper_revision_work/`.

| Manuscript item | Script | Output |
|---|---|---|
| Table 1, Figure 2 (equal token budget) | `generation_quality.py`, `no_diagnostics_analysis.py`, `plot_equal_budget.py` | `tables/generation_quality.json`, `figures/` |
| Table 2 (evidence layers) | `pool_solvable.py`, `auto_c_analysis.py` | `tables/pool_solvable.json` |
| Table 4 (AUC of each evidence type) | `evidence_auc_table.py` | `tables/evidence_auc_table.json` |
| Tables 5, 13 and 14, Supplementary S7 (main benchmark, direct generation) | `rescore_run_all.py`, `rescore_run_rest.py`, `rescore_references.py`, `rescore_score.py`, `uniform_table.py`, `uniform_stats.py` | `runs/rescore_20261230/` (Zenodo) |
| Table 6, Supplementary S3 (grid refinement) | `grid_study.py`, `wave_generic_time.py` | `tables/v1_grid_refinement.csv`, `tables/wave_generic_time.json` |
| Section 4.2 (solver quality after coarse screening) | `rescore_c2f.py` | `runs/rescore_20261230/c2f/` (Zenodo) |
| Table 10, Supplementary S2 (screening sensitivity, calibration) | `gate_sensitivity.py`, `post_run_analysis.py` | `tables/gate_sensitivity_*`, `tables/post_run/` |
| Table 11 (component ablations, 10 trials) | `ablation_extra_auto_c.py`, `ablation_ten.py` | `tables/ablation_ten_pools.json` |
| Table 20 (other error thresholds) | `supplement_equal_budget.py` | printed |
| Appendix F, Supplementary S1 (generated checks on 19 further problems) | `auto_checks_holdout.py check` | `runs/auto_layer_c_holdout/` (Zenodo) |
| Supplementary S1 (secondary metrics) | `secondary_metrics.py`, `secondary_metrics_ten.py` | `tables/secondary/`, `tables/secondary_ten/` |
| Supplementary S1 (Helmholtz pilot) | `helmholtz_pilot_check.py` | `tables/helmholtz_pilot_check*` |
| Supplementary S4 (refinement of selected solvers) | `refine_posthoc.py` | `tables/post_run/refine_posthoc*` |
| Supplementary S5 (pool size) | `pool_subsample.py` | printed |
| Not in the manuscript: selection by fixed rules without an LLM (post hoc) | `rule_selectors.py` | `tables/rule_selectors.json` |

`rule_selectors.py` ranks distinct candidates (one-shot programs with numerically identical outputs are merged), so its random
baseline differs from the random draw over all runnable candidates in Table 2.

`tables/post_run/ablation_fisher.json`, `table2_wtl_blind.json`, `evidence_auc_by_system.json` and `generic_rule_selection.json`
belong to the frozen protocol (manually written Layer C checks, three ablation trials) and are superseded by the files above.

## Reproducing

```bash
cd revision
./setup_layout.sh
pip install -r ../requirements.txt
tar -xzf autonumerics_revision_runs.tar.gz && tar -xzf autonumerics_revision_runs_part2.tar.gz   # from Zenodo
cd paper_revision_work

# Offline tests, no API key and no archive needed
python3 smoke_test.py
python3 matched_smoke_test.py

# Main results, no API key needed
python3 generation_quality.py && python3 pool_subsample.py
python3 pool_solvable.py && python3 auto_c_analysis.py
python3 evidence_auc_table.py
python3 ablation_ten.py
python3 uniform_table.py && python3 uniform_stats.py   # the second prints the counts in the paper
python3 test_auto_checks.py --main ../server_results_20261220/paper_revision_work/runs/realtime
python3 supplement_equal_budget.py && python3 plot_equal_budget.py
```

New runs need an OpenAI API key. All agents of the controlled study use `gpt-4.1-2025-04-14`, which OpenAI has scheduled for
shutdown on 14 January 2027; after that date the archived runs are the only record of these trials. LLM outputs are not
deterministic, so a rerun reproduces the protocol, not the identical trials.

`uniform_table.py` scores the archived 1D Schroedinger programs on the interval of the structured specification, [0, 2];
`uniform_stats.py` uses the corrected interval [0, 2 pi] and gives the counts reported in the paper.

## Protocol

- Temperature 0.2 for all generation stages and 0 for the oracle-free selector; 120 s per solver execution.
- Frozen runs (20 December 2026): 10 trials per problem for the pipeline and the single agent, 5 for one-shot sampling, 3 for
  each ablation on six problems; at most 250k tokens and 80 solver executions per trial. `case_protocol.py`, `revision_runner.py`
  and `config/jobs.csv` were frozen before these runs; their hashes are in `notes/secondary_metrics_prereg.md` and
  `RELEASE_PROVENANCE.json`.
- Added afterwards with unchanged settings: baselines whose token target is the median use of the pipeline
  (`config/matched_tokens.json`), one-shot trials 6-10, and ablation trials 4-10.
- The frozen runs used manually written Layer C checks. The final oracle-free selector uses generated checks and was applied to
  the archived candidates; no solver was regenerated for this step. Exception: the single agent that receives the evidence as
  feedback used the manually written checks.
- `solver_worker.py` was changed twice during the frozen runs; see `notes/infrastructure_events.md`.
- Most attempts marked `infrastructure_error` in ablation trials 4-10 are rate-limit replies (HTTP 429) of the API; these trials
  were repeated from the start and the interrupted attempts are kept.
- Execution environment: AMD Ryzen 9 9950X3D, Ubuntu 24.04, Python 3.12, numpy 2.4.2, scipy 1.17.0.

## The `compat_v1_runtime` package

The code imports one module of the unreleased AutoNumerics V2 workspace, `compat_v1_runtime.execution`, which runs generated
solvers in a sandboxed subprocess. The agents, the plan scoring and the selection prompt are those in `../implementation/`. The
package is included as shipped to the server; `autonumerics_v2/__init__.py` is a minimal stub.

## Changes made for release

- Absolute paths were made relative and the server host name was replaced by `server-9950X3D`. No numerical value was changed.
- `original24_table.py`, `uniform_table.py` and `plot_equal_budget.py` differ from the versions used for the paper only in file
  locations and labels.
