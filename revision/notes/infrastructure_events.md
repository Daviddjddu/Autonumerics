# Infrastructure events during the server runs (2026-12-20)

## 1. Worker crash on generated code with a syntax error (4 tasks rerun)

- Found 2026-12-20 14:45 EST during the main runs. First case:
  `main__advection_2d_vortex_reversal__one_shot_bok__03`, whose generated code contained `dud y = ...`.
- Cause: `_validate_with_scipy_special()` in `solver_worker.py` called `ast.parse(source)` before handing the
  source to the original validator. The original validator converts a `SyntaxError` into
  `GeneratedCodePolicyError` (a `ValueError`), which `main()` records as an ordinary execution failure; the
  wrapper's own `SyntaxError` was not caught, so the worker exited without writing `execution.json`, and
  `revision_runner.py` raised `InfrastructureError`, aborting the task.
- Intended behaviour: record only that candidate or sample as a failed execution and continue (critic repair in
  the multi-agent system, error feedback for the single agent, next sample for one-shot).
- Fix (2026-12-20 17:15 EST, on the server): wrap `ast.parse` in `try/except SyntaxError` and fall back to the
  original validator. sha256 before `43d035ad...`, after `3aea3ea2...`. Verified: code with a syntax error now
  raises `GeneratedCodePolicyError`; valid code and `from scipy import special` still pass; smoke test passes.
- A sporadic HTTP 400 (2026-12-20 15:13) in `main__porous_medium_1d_barenblatt_m2__one_shot_bok__04` at its 46th
  API call (the previous 45 requests of the same shape succeeded) was treated the same way. The runner records
  only the status code, so the cause could not be determined; it is not a quota error (that returns 429).
- Only the 4 `infrastructure_error` tasks (2 syntax errors, 2 HTTP 400) were rerun with `--retry-infrastructure`;
  the earlier attempt directories are kept. The other 350 tasks never reached this code path, so their results
  are unaffected.

## 2. Stefan moving boundary: null bound removed by sanitization (15 tasks rerun)

- `strip_evaluator_only_solution_data` dropped `None` from lists, so `"bounds": {"x": [0, null]}` became `[0]`,
  and `execute_generated_solver` refused to execute the "non-sanitized" specification. Affected:
  `stefan_1d_one_phase_similarity`, single agent x10 and one-shot x5. The multi-agent runs were not affected and
  were kept.
- Fix: only `solver_worker.py` changed (new sha256 `33456821d0246dd0ffa266cd64048e8dd61d23edf007d74fbddc3990658964fa`):
  literal nulls in lists are protected by a placeholder before sanitization and restored afterwards; the
  leakage rules are unchanged. Smoke test passes.
- The superseded results are archived (15 directories, not deleted) in the run archive under
  `runs/realtime_superseded_stefan_null_bound_20261220/`.
- Rerun: `REV_TOKEN_CAP=250000 REV_WORKERS=14 server_run.sh main --problem stefan_1d_one_phase_similarity`
  (log `logs/rerun_stefan_20261220.log`). New results: single agent 2 pass / 8 quality fail; one-shot 5 pass / 0 fail.
- Check: `summary --require-complete` passes; all 354 planned trials complete (pass 191, quality_fail 156,
  abstain 1, pipeline_failure 4, selection_failure 2). The tables before the rerun are kept in
  `tables/realtime_before_stefan_rerun/`.

(English summary of the original notes, which were written in Chinese.)
