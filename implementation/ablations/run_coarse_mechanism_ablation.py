import argparse
import datetime
import multiprocessing as mp
import os
import random
import subprocess
import time
import traceback
from typing import Any

import numpy as np

from analytic_utils import analytic_solution, implicit_solution_residual
from coder_agent_v3_robust import generate_solver_code
from plan_evaluator import evaluate_plans, stability_view
from plan_selector_ablation import choose_best_plan_with_llm_ablation, score_plans_with_llm_ablation
from problem_lists_0125 import ORIGINAL_24_IDS, get_problem_by_id, list_problem_ids
from runner_ablation_study import _build_model_config, _build_shared_planning_context, _build_shared_problem_context
from runner_single_prob import (
    _domain_evaluation_mask,
    _align_exact_to_result,
    _expected_num_fields_for_result,
    _infer_cell_volume,
    _infer_component_axis,
    _grid_shape_from_coords,
    _make_coarse_plan,
    _sanitize,
    _save_json,
    _save_text,
    compute_residual_l2,
    deduplicate_plans,
    _enforce_plan_time_span,
    run_with_critic,
)


def _mp_context() -> mp.context.BaseContext:
    # Spawn avoids macOS Objective-C crashes caused by fork-after-initialization.
    return mp.get_context("spawn")


def _git_commit_hash() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except Exception:
        return None


def _environment_summary() -> dict[str, Any]:
    return {
        "python": os.sys.version.split()[0],
        "platform": os.sys.platform,
        "cwd": os.getcwd(),
    }


def _problem_set_label(problem_id: str, which: str) -> str:
    normalized = (which or "").lower()
    if normalized in {"original24", "original_24"}:
        return "original24"
    if normalized in {"hard", "harder", "hard25", "hard_25"}:
        return "hard25"
    if normalized == "both":
        return "original24" if problem_id in set(ORIGINAL_24_IDS) else "hard25"
    return normalized or "unknown"


def _contains_timeout(value: Any) -> bool:
    return "timeout" in str(value or "").lower() or "timed out" in str(value or "").lower()


def _requires_explicit_l2(pde_spec: dict[str, Any]) -> bool:
    analytic_spec = pde_spec.get("analytic_solution")
    if not isinstance(analytic_spec, dict):
        return False
    if analytic_spec.get("type") == "implicit":
        return False
    return bool(analytic_spec.get("expression") or analytic_spec.get("fields"))


def _get_problem_for_catalog(problem_id: str, problem_catalog: str | None) -> dict[str, Any]:
    try:
        return get_problem_by_id(problem_id, which=problem_catalog)
    except KeyError:
        if problem_catalog is not None:
            return get_problem_by_id(problem_id, which=None)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a paired coarse-to-fine mechanism ablation with shared pde_spec, plans, selected top-k, and initial code."
    )
    parser.add_argument(
        "--which",
        default="hard",
        choices=["analytic", "original24", "original_24", "benchmark200", "benchmark_200", "all200", "codepde_data_derived_5", "codepde_data_derived", "data_derived_5", "codepde_pdebench_5", "codepde5", "codepde", "both", "common", "1d3d", "high", "4d8d", "harder", "hard", "hard25", "hard_25"],
    )
    parser.add_argument("--design", choices=["A", "B"], default=None, help="A: original-pipeline coarse retries. B: fair screening with no coarse repairs.")
    parser.add_argument("--max-problems", type=int, default=None)
    parser.add_argument("--problem-ids", nargs="+", default=None)
    parser.add_argument("--num-plans", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--solver-timeout-s", type=int, default=120)
    parser.add_argument("--branch-timeout-s", type=int, default=480, help="Wall-clock timeout for one branch run, including execution and critic repair.")
    parser.add_argument("--problem-timeout-s", type=int, default=1200, help="Wall-clock timeout for one full paired problem run.")
    parser.add_argument("--max-restart-rounds", type=int, default=2)
    parser.add_argument("--dense-retries", type=int, default=2)
    parser.add_argument("--coarse-retries", type=int, default=4)
    parser.add_argument("--output-root", default="outputs_ablation/ablation_coarse_mechanism")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model-all", default=None)
    parser.add_argument("--model-formulator", default=None)
    parser.add_argument("--model-planner", default=None)
    parser.add_argument("--model-selector", default=None)
    parser.add_argument("--model-coder", default=None)
    parser.add_argument("--model-critic", default=None)
    parser.add_argument("--model-reasoner", default=None)
    return parser.parse_args()


def _resolve_problem_ids(args: argparse.Namespace) -> list[str]:
    if args.problem_ids:
        ids = args.problem_ids
    else:
        ids = list_problem_ids(args.which)
    if args.max_problems is not None:
        ids = ids[: args.max_problems]
    return ids


def _mean(values: list[float | int | None]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _extract_metrics(
    pde_spec: dict[str, Any],
    result: dict[str, Any],
    *,
    plan: dict[str, Any],
    solver_source: str,
    residual_timeout_s: int,
    runtime_s: float,
    total_attempts: int,
    restart_idx: int,
    eval_level: str,
    branch_name: str,
    max_restart_rounds: int,
    dense_retries: int,
) -> dict[str, Any]:
    coords = result.get("coords", {}) or {}
    u_all = np.asarray(result["u"])
    t_arr = result.get("t")
    if t_arr is None:
        t_arr = coords.get("t")

    u_final = u_all
    t_final = None
    if t_arr is not None:
        t_arr = np.asarray(t_arr)
        t_final = float(t_arr[-1])
        nt = len(t_arr)
        if u_all.ndim > 0 and nt > 1:
            if u_all.shape[0] == nt:
                u_final = u_all[-1]
            elif u_all.shape[-1] == nt:
                u_final = u_all[..., -1]

    analytic_skipped = True
    residual_done = False
    l2_error = None
    max_error = None
    residual_metrics = {"residual": None, "relative_residual": None}
    residual_note = ""
    analytic_error_note = None
    explicit_l2_required = _requires_explicit_l2(pde_spec)

    try:
        analytic_spec = pde_spec.get("analytic_solution", None)
        if isinstance(analytic_spec, dict) and analytic_spec.get("type") == "implicit":
            r_impl = implicit_solution_residual(coords, t_final, pde_spec, u_final)
            if r_impl is not None:
                dv = _infer_cell_volume(coords)
                abs_res = float(np.sqrt(np.sum(np.abs(r_impl.ravel()) ** 2) * dv))
                den = float(np.sqrt(np.sum(np.abs(np.asarray(u_final).ravel()) ** 2) * dv)) + 1e-12
                residual_done = True
                residual_metrics = {
                    "residual": abs_res,
                    "relative_residual": abs_res / den,
                    "term_balanced_relative_residual": None,
                    "residual_metric_name": "implicit_analytic_relation_residual",
                    "residual_metric_status": "success",
                    "legacy_solution_normalized_residual": None,
                    "residual_metric_diagnostic": None,
                }
                residual_note = "implicit analytic residual"
        else:
            u_final_arr = np.asarray(u_final)
            expected_fields = _expected_num_fields_for_result(u_final_arr, coords, pde_spec)
            u_exact = analytic_solution(coords, t_final, pde_spec, expected_num_fields=expected_fields)
            if u_exact is not None:
                u_exact = np.asarray(u_exact)
                u_exact = _align_exact_to_result(u_exact, u_final_arr, coords, pde_spec)
                dv = _infer_cell_volume(coords)
                diff_arr = u_final_arr - u_exact
                eval_mask = _domain_evaluation_mask(coords, pde_spec, tuple(diff_arr.shape))
                if eval_mask is not None:
                    diff_vals = diff_arr[eval_mask]
                    exact_vals = u_exact[eval_mask]
                else:
                    diff_vals = diff_arr.ravel()
                    exact_vals = u_exact.ravel()
                num = float(np.sqrt(np.sum(np.abs(diff_vals) ** 2) * dv))
                den = float(np.sqrt(np.sum(np.abs(exact_vals) ** 2) * dv)) + 1e-12
                l2_error = num / den
                err = diff_arr
                grid_shape = _grid_shape_from_coords(coords, pde_spec)
                component_axis = _infer_component_axis(tuple(err.shape), grid_shape, expected_fields)
                if eval_mask is not None:
                    max_error = float(np.max(np.abs(diff_vals))) if diff_vals.size else None
                elif component_axis is not None:
                    max_error = float(np.max(np.sqrt(np.sum(np.abs(err) ** 2, axis=component_axis))))
                else:
                    max_error = float(np.max(np.abs(err)))
                analytic_skipped = False
    except Exception as exc:
        analytic_error_note = str(exc)
        print(f"[Analytic error] id={pde_spec.get('id')} family={pde_spec.get('family')}: {exc}")

    if analytic_skipped and not residual_done and not explicit_l2_required:
        residual_metrics, residual_note = compute_residual_l2(
            pde_spec,
            result,
            plan=plan,
            solver_source=solver_source,
            timeout_s=residual_timeout_s,
        )
    elif analytic_skipped and explicit_l2_required:
        residual_note = (
            "explicit analytic solution is provided, but L2 evaluation failed; "
            "residual fallback disabled for paper-ready ablation metrics"
        )

    quality_metric_valid = (
        l2_error is not None
        or residual_metrics.get("relative_residual") is not None
    )
    if explicit_l2_required:
        quality_metric_valid = l2_error is not None

    return {
        "branch_name": branch_name,
        "runtime_s": runtime_s,
        "l2_error": l2_error,
        "max_error": max_error,
        "residual_l2": residual_metrics.get("residual"),
        "relative_residual": residual_metrics.get("relative_residual"),
        "term_balanced_relative_residual": residual_metrics.get(
            "term_balanced_relative_residual"
        ),
        "residual_metric_name": residual_metrics.get("residual_metric_name"),
        "residual_metric_status": residual_metrics.get("residual_metric_status"),
        "legacy_solution_normalized_residual": residual_metrics.get(
            "legacy_solution_normalized_residual"
        ),
        "residual_metric_diagnostic": residual_metrics.get(
            "residual_metric_diagnostic"
        ),
        "num_attempts": total_attempts,
        "dense_attempt_budget": max_restart_rounds * (dense_retries + 1),
        "dense_attempts_per_round": dense_retries + 1,
        "max_restart_rounds": max_restart_rounds,
        "dense_retries": dense_retries,
        "restarts_used": restart_idx,
        "restart_round": restart_idx + 1,
        "evaluation_mode": "full",
        "evaluation_level": eval_level,
        "analytic_skipped": analytic_skipped,
        "analytic_error_note": analytic_error_note,
        "explicit_l2_required": explicit_l2_required,
        "quality_metric_valid": quality_metric_valid,
        "residual_note": residual_note,
    }


def _run_branch(
    *,
    branch_name: str,
    initial_codes: list[str],
    pde_spec: dict[str, Any],
    plan: dict[str, Any],
    branch_code_dir: str,
    solver_timeout_s: int,
    max_restart_rounds: int,
    coarse_retries: int,
    dense_retries: int,
    model_config: dict[str, str],
) -> dict[str, Any]:
    os.makedirs(branch_code_dir, exist_ok=True)
    plan_id = plan.get("plan_id")
    last_error = None
    last_failed_phase = None
    coarse_precheck_attempted = branch_name == "coarse_to_dense"
    coarse_precheck_passed = False
    dense_evaluation_attempted = False
    total_coarse_attempts = 0
    total_dense_attempts = 0
    coarse_failure_rounds = 0
    dense_failure_rounds = 0
    branch_t0 = time.time()

    for restart_idx, initial_code in enumerate(initial_codes):
        restart_round = restart_idx + 1
        _save_text(initial_code, os.path.join(branch_code_dir, f"code_shared_R{restart_round}_start.py"))
        try:
            if branch_name == "coarse_to_dense":
                last_failed_phase = "coarse"
                coarse_plan = _make_coarse_plan(plan, scale_factor=4)
                _, fixed_code, coarse_attempts = run_with_critic(
                    initial_code,
                    pde_spec,
                    coarse_plan,
                    max_retries=coarse_retries,
                    code_log_dir=branch_code_dir,
                    phase_name=f"Coarse_R{restart_round}",
                    critic_model=model_config["critic"],
                    abort_on_instability=True,
                    timeout_s=solver_timeout_s,
                )
                coarse_precheck_passed = True
                total_coarse_attempts += coarse_attempts
            elif branch_name == "direct_dense":
                fixed_code = initial_code
            else:
                raise ValueError(f"Unknown branch: {branch_name}")

            last_failed_phase = "dense"
            dense_evaluation_attempted = True
            result, final_code, dense_attempts = run_with_critic(
                fixed_code,
                pde_spec,
                plan,
                max_retries=dense_retries,
                code_log_dir=branch_code_dir,
                phase_name=f"Dense_R{restart_round}",
                critic_model=model_config["critic"],
                timeout_s=solver_timeout_s,
            )
            total_dense_attempts += dense_attempts
            runtime_s = time.time() - branch_t0
            _save_text(final_code, os.path.join(branch_code_dir, f"code_{branch_name}_R{restart_round}_final.py"))
            return {
                "plan_id": plan_id,
                "plan": plan,
                "branch_name": branch_name,
                "metrics": _extract_metrics(
                    pde_spec,
                    result,
                    plan=plan,
                    solver_source=final_code,
                    residual_timeout_s=solver_timeout_s,
                    runtime_s=runtime_s,
                    total_attempts=total_dense_attempts,
                    restart_idx=restart_idx,
                    eval_level="dense",
                    branch_name=branch_name,
                    max_restart_rounds=max_restart_rounds,
                    dense_retries=dense_retries,
                ),
                "coarse_precheck_attempted": coarse_precheck_attempted,
                "coarse_precheck_passed": coarse_precheck_passed,
                "dense_evaluation_attempted": dense_evaluation_attempted,
                "dense_evaluation_passed": True,
                "last_failed_phase": None,
                "coarse_failure_rounds": coarse_failure_rounds,
                "dense_failure_rounds": dense_failure_rounds,
                "total_coarse_attempts": total_coarse_attempts,
                "total_dense_attempts": total_dense_attempts,
                "execution_stage_runtime_s": runtime_s,
            }
        except Exception as exc:
            last_error = str(exc)
            if last_failed_phase == "coarse":
                coarse_failure_rounds += 1
                coarse_precheck_passed = False
            elif last_failed_phase == "dense":
                dense_failure_rounds += 1
            print(f"[{branch_name}] failed {plan_id}, restart {restart_round}: {exc}", flush=True)

    return {
        "plan_id": plan_id,
        "plan": plan,
        "branch_name": branch_name,
        "error": last_error,
        "coarse_precheck_attempted": coarse_precheck_attempted,
        "coarse_precheck_passed": coarse_precheck_passed,
        "dense_evaluation_attempted": dense_evaluation_attempted,
        "dense_evaluation_passed": False,
        "last_failed_phase": last_failed_phase,
        "coarse_failure_rounds": coarse_failure_rounds,
        "dense_failure_rounds": dense_failure_rounds,
        "total_coarse_attempts": total_coarse_attempts,
        "total_dense_attempts": total_dense_attempts,
        "execution_stage_runtime_s": time.time() - branch_t0,
    }


def _run_branch_worker(result_queue: mp.Queue, kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put({"status": "success", "result": _run_branch(**kwargs)})
    except Exception as exc:
        result_queue.put(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _run_branch_with_timeout(*, timeout_s: int, **kwargs: Any) -> dict[str, Any]:
    ctx = _mp_context()
    result_queue: mp.Queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_run_branch_worker, args=(result_queue, kwargs))
    proc.start()
    proc.join(timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        branch_name = kwargs.get("branch_name", "unknown_branch")
        plan = kwargs.get("plan") or {}
        return {
            "plan_id": plan.get("plan_id"),
            "plan": plan,
            "branch_name": branch_name,
            "error": f"branch run exceeded {timeout_s} seconds",
            "timeout_failure": True,
            "coarse_precheck_attempted": branch_name == "coarse_to_dense",
            "coarse_precheck_passed": False,
            "dense_evaluation_attempted": branch_name == "direct_dense",
            "dense_evaluation_passed": False,
            "last_failed_phase": "timeout",
            "coarse_failure_rounds": 0,
            "dense_failure_rounds": 0,
            "total_coarse_attempts": 0,
            "total_dense_attempts": 0,
            "execution_stage_runtime_s": float(timeout_s),
            "branch_timeout_s": timeout_s,
        }

    if result_queue.empty():
        raise RuntimeError(f"branch worker exited with code {proc.exitcode} without returning a result")

    payload = result_queue.get()
    if payload.get("status") == "success":
        return payload["result"]
    raise RuntimeError(payload.get("error") or payload.get("traceback") or "branch worker failed")


def _timeout_branch_rows(
    *,
    branch_name: str,
    selected_plans: list[dict[str, Any]],
    timeout_s: int,
) -> list[dict[str, Any]]:
    allocated_runtime = float(timeout_s) / max(1, len(selected_plans))
    return [
        {
            "plan_id": plan.get("plan_id"),
            "plan": plan,
            "branch_name": branch_name,
            "error": f"branch run exceeded {timeout_s} seconds",
            "timeout_failure": True,
            "branch_level_timeout": True,
            "coarse_precheck_attempted": branch_name == "coarse_to_dense",
            "coarse_precheck_passed": False,
            "dense_evaluation_attempted": None,
            "dense_evaluation_passed": False,
            "last_failed_phase": "timeout",
            "coarse_failure_rounds": 0,
            "dense_failure_rounds": 0,
            "total_coarse_attempts": 0,
            "total_dense_attempts": 0,
            "execution_stage_runtime_s": allocated_runtime,
            "branch_timeout_s": timeout_s,
        }
        for plan in selected_plans
    ]


def _run_branch_collection(
    *,
    branch_name: str,
    selected_plans: list[dict[str, Any]],
    initial_codes_by_plan: dict[str, list[str]],
    pde_spec: dict[str, Any],
    code_root: str,
    solver_timeout_s: int,
    max_restart_rounds: int,
    coarse_retries: int,
    dense_retries: int,
    model_config: dict[str, str],
) -> list[dict[str, Any]]:
    branch_results = []
    for plan in selected_plans:
        plan_id = plan.get("plan_id")
        branch_results.append(
            _run_branch(
                branch_name=branch_name,
                initial_codes=initial_codes_by_plan[plan_id],
                pde_spec=pde_spec,
                plan=plan,
                branch_code_dir=os.path.join(code_root, f"plan_{_sanitize(plan_id)}", branch_name),
                solver_timeout_s=solver_timeout_s,
                max_restart_rounds=max_restart_rounds,
                coarse_retries=coarse_retries,
                dense_retries=dense_retries,
                model_config=model_config,
            )
        )
    return branch_results


def _run_branch_collection_worker(result_queue: mp.Queue, kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put({"status": "success", "results": _run_branch_collection(**kwargs)})
    except Exception as exc:
        result_queue.put(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _run_branch_collection_with_timeout(*, timeout_s: int, **kwargs: Any) -> list[dict[str, Any]]:
    ctx = _mp_context()
    result_queue: mp.Queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_run_branch_collection_worker, args=(result_queue, kwargs))
    proc.start()
    proc.join(timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return _timeout_branch_rows(
            branch_name=kwargs["branch_name"],
            selected_plans=kwargs["selected_plans"],
            timeout_s=timeout_s,
        )

    if result_queue.empty():
        raise RuntimeError(f"branch worker exited with code {proc.exitcode} without returning results")

    payload = result_queue.get()
    if payload.get("status") == "success":
        return payload["results"]
    raise RuntimeError(payload.get("error") or payload.get("traceback") or "branch worker failed")


def _classify_success(item: dict[str, Any]) -> bool:
    metrics = item.get("metrics") or {}
    return item.get("error") is None and bool(metrics) and metrics.get("quality_metric_valid") is not False


def _quality_metric_value(item: dict[str, Any]) -> float | None:
    if not _classify_success(item):
        return None
    metrics = item.get("metrics") or {}
    for name in ("l2_error", "relative_residual", "residual_l2"):
        value = metrics.get(name)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _enforce_valid_best_decision(decision: dict[str, Any], evaluated: list[dict[str, Any]]) -> dict[str, Any]:
    best_id = (decision or {}).get("best_plan_id")
    best_item = next((item for item in evaluated if item.get("plan_id") == best_id), None)
    if best_item is not None and _quality_metric_value(best_item) is not None:
        return decision

    valid_items = [item for item in evaluated if _quality_metric_value(item) is not None]
    if not valid_items:
        return decision

    replacement = min(valid_items, key=lambda item: _quality_metric_value(item))
    patched = dict(decision or {})
    patched["llm_best_plan_id"] = best_id
    patched["best_plan_id"] = replacement.get("plan_id")
    patched["quality_metric_override"] = (
        "LLM-selected best plan had no valid paper-ready quality metric; "
        "using the valid plan with the lowest primary quality metric."
    )
    return patched


def _branch_summary(branch_name: str, evaluated: list[dict[str, Any]], decision: dict[str, Any] | None) -> dict[str, Any]:
    successes = [item for item in evaluated if _classify_success(item)]
    metrics = [item.get("metrics") or {} for item in successes]
    best_id = (decision or {}).get("best_plan_id")
    best_item = next((item for item in evaluated if item.get("plan_id") == best_id), None)
    runtimes = [float(item["execution_stage_runtime_s"]) for item in evaluated if item.get("execution_stage_runtime_s") is not None]
    return {
        "branch_name": branch_name,
        "num_evaluated_plans": len(evaluated),
        "num_successful_candidate_plans": len(successes),
        "candidate_success_rate": len(successes) / len(evaluated) if evaluated else None,
        "num_dense_evaluations": sum(1 for item in evaluated if item.get("dense_evaluation_attempted")),
        "num_dense_successes": sum(1 for item in evaluated if item.get("dense_evaluation_passed")),
        "num_timeouts": sum(1 for item in evaluated if _contains_timeout(item.get("error"))),
        "num_branch_level_timeouts": sum(1 for item in evaluated if item.get("branch_level_timeout")),
        "num_coarse_rejected": sum(
            1
            for item in evaluated
            if item.get("coarse_precheck_attempted")
            and item.get("dense_evaluation_attempted") is False
            and not item.get("branch_level_timeout")
        ),
        "dense_eval_avoidance_rate": (
            sum(
                1
                for item in evaluated
                if item.get("coarse_precheck_attempted")
                and item.get("dense_evaluation_attempted") is False
                and not item.get("branch_level_timeout")
            )
            / len(evaluated)
            if evaluated else None
        ),
        "mean_execution_stage_runtime_s": _mean([item.get("execution_stage_runtime_s") for item in evaluated]),
        "total_execution_stage_runtime_s": float(sum(runtimes)) if runtimes else None,
        "mean_success_runtime_s": _mean([metric.get("runtime_s") for metric in metrics]),
        "mean_total_coarse_attempts": _mean([item.get("total_coarse_attempts") for item in evaluated]),
        "mean_total_dense_attempts": _mean([item.get("total_dense_attempts") for item in evaluated]),
        "mean_l2_error": _mean([metric.get("l2_error") for metric in metrics]),
        "mean_residual_l2": _mean([metric.get("residual_l2") for metric in metrics]),
        "mean_relative_residual": _mean([metric.get("relative_residual") for metric in metrics]),
        "best_plan_id": best_id,
        "best_metrics": (best_item or {}).get("metrics"),
    }


def _metrics_snapshot(item: dict[str, Any]) -> dict[str, Any]:
    metrics = item.get("metrics") or {}
    return {
        "l2_error": metrics.get("l2_error"),
        "max_error": metrics.get("max_error"),
        "residual_l2": metrics.get("residual_l2"),
        "relative_residual": metrics.get("relative_residual"),
        "runtime_s": metrics.get("runtime_s"),
        "analytic_skipped": metrics.get("analytic_skipped"),
        "analytic_error_note": metrics.get("analytic_error_note"),
        "explicit_l2_required": metrics.get("explicit_l2_required"),
        "quality_metric_valid": metrics.get("quality_metric_valid"),
        "residual_note": metrics.get("residual_note"),
    }


def _primary_quality_metric(metrics: dict[str, Any]) -> dict[str, Any]:
    for name in ("l2_error", "relative_residual", "residual_l2"):
        value = metrics.get(name)
        if value is not None:
            try:
                return {"metric_name": name, "metric_value": float(value)}
            except (TypeError, ValueError):
                pass
    return {"metric_name": None, "metric_value": None}


def _run_problem(args: argparse.Namespace, problem_id: str, batch_dir: str, model_config: dict[str, str]) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    problem_dir = os.path.join(batch_dir, f"run_{_sanitize(problem_id)}")
    code_root = os.path.join(problem_dir, "code")
    os.makedirs(code_root, exist_ok=True)
    problem = _get_problem_for_catalog(problem_id, args.which)

    shared_context = _build_shared_problem_context(
        problem_id,
        problem_catalog=args.which,
        global_seed=args.seed,
        model_config=model_config,
    )
    pde_spec = shared_context["pde_spec"]
    feature_info = shared_context["feature_info"]
    _save_json(problem, os.path.join(problem_dir, "problem_catalog_entry.json"))
    _save_json(pde_spec, os.path.join(problem_dir, "pde_spec.json"))
    _save_json(feature_info, os.path.join(problem_dir, "feature_info.json"))

    planning_context = _build_shared_planning_context(
        pde_spec,
        include_planner_stability=True,
        num_plans=args.num_plans,
        model_config=model_config,
    )
    raw_plans = planning_context["raw_plans"]
    rag_context = planning_context["rag_context"]
    method_candidates = planning_context["method_candidates"]
    plan_time_adjustments = list(planning_context.get("plan_time_adjustments", []))
    _save_json(raw_plans, os.path.join(problem_dir, "plans_raw.json"))
    _save_json(plan_time_adjustments, os.path.join(problem_dir, "plan_time_adjustments.json"))
    _save_text(
        "Method candidates:\n" + "\n".join(f"- {m}" for m in method_candidates) + "\n\nRetrieved context:\n" + rag_context,
        os.path.join(problem_dir, "literature_context.txt"),
    )

    plans, dedup_dropped = deduplicate_plans(raw_plans)
    plans, dedup_time_adjustments = _enforce_plan_time_span(pde_spec, plans)
    if dedup_time_adjustments:
        plan_time_adjustments.extend(dedup_time_adjustments)
        _save_json(plan_time_adjustments, os.path.join(problem_dir, "plan_time_adjustments.json"))
    _save_json(dedup_dropped, os.path.join(problem_dir, "plans_dedup_dropped.json"))
    plan_evaluations = evaluate_plans(pde_spec, plans)
    evaluation_lookup = {item.get("plan_id"): item for item in plan_evaluations}
    for plan in plans:
        plan["_plan_evaluation"] = evaluation_lookup.get(plan.get("plan_id"))
    stability_assessments = [stability_view(item) for item in plan_evaluations]
    _save_json(plan_evaluations, os.path.join(problem_dir, "plan_evaluations.json"))
    _save_json(stability_assessments, os.path.join(problem_dir, "plan_stability_assessment.json"))

    scored = score_plans_with_llm_ablation(
        pde_spec,
        plans,
        feature_info=feature_info,
        retrieved_context=rag_context,
        plan_evaluations=plan_evaluations,
        include_stability_awareness=True,
        model=model_config["selector"],
        debug_dir=problem_dir,
    )
    _save_json(scored, os.path.join(problem_dir, "plans_scored.json"))
    score_map = {item["plan_id"]: item for item in scored if isinstance(item, dict) and "plan_id" in item}
    for plan in plans:
        score_entry = score_map.get(plan.get("plan_id"), {})
        plan["_llm_score"] = score_entry.get("score")
        plan["_llm_score_rationale"] = score_entry.get("rationale", "")
    plans_sorted = sorted(
        plans,
        key=lambda item: (item.get("_llm_score") is not None, item.get("_llm_score", -1)),
        reverse=True,
    )
    surviving_plans = [
        plan for plan in plans_sorted if (plan.get("_plan_evaluation") or {}).get("verdict") != "reject"
    ]
    rejected_by_evaluator = [
        plan for plan in plans_sorted if (plan.get("_plan_evaluation") or {}).get("verdict") == "reject"
    ]
    _save_json(rejected_by_evaluator, os.path.join(problem_dir, "plans_rejected_by_evaluator.json"))
    if not surviving_plans:
        surviving_plans = plans_sorted
    selected_plans = surviving_plans[: min(args.top_k, len(surviving_plans))]
    _save_json(selected_plans, os.path.join(problem_dir, "selected_plans.json"))

    initial_codes_by_plan: dict[str, list[str]] = {}
    for plan in selected_plans:
        plan_id = plan.get("plan_id")
        plan_code_dir = os.path.join(code_root, f"plan_{_sanitize(plan_id)}")
        os.makedirs(plan_code_dir, exist_ok=True)
        initial_codes = []
        for restart_idx in range(args.max_restart_rounds):
            restart_round = restart_idx + 1
            code = generate_solver_code(pde_spec, plan, model=model_config["coder"])
            initial_codes.append(code)
            _save_text(code, os.path.join(plan_code_dir, f"shared_initial_R{restart_round}.py"))
        initial_codes_by_plan[plan_id] = initial_codes

    evaluated_by_branch = {"coarse_to_dense": [], "direct_dense": []}
    for branch_name in ("coarse_to_dense", "direct_dense"):
        evaluated_by_branch[branch_name] = _run_branch_collection_with_timeout(
                timeout_s=args.branch_timeout_s,
                branch_name=branch_name,
                selected_plans=selected_plans,
                initial_codes_by_plan=initial_codes_by_plan,
                pde_spec=pde_spec,
                code_root=code_root,
                solver_timeout_s=args.solver_timeout_s,
                max_restart_rounds=args.max_restart_rounds,
                coarse_retries=args.coarse_retries,
                dense_retries=args.dense_retries,
                model_config=model_config,
            )

    _save_json(evaluated_by_branch["coarse_to_dense"], os.path.join(problem_dir, "evaluated_plans_coarse_to_dense.json"))
    _save_json(evaluated_by_branch["direct_dense"], os.path.join(problem_dir, "evaluated_plans_direct_dense.json"))

    decisions = {}
    summaries = {}
    for branch_name, evaluated in evaluated_by_branch.items():
        decision = choose_best_plan_with_llm_ablation(
            pde_spec,
            evaluated,
            retrieved_context=rag_context,
            include_stability_awareness=True,
            model=model_config["selector"],
            debug_dir=problem_dir,
        )
        decision = _enforce_valid_best_decision(decision, evaluated)
        decisions[branch_name] = decision
        _save_json(decision, os.path.join(problem_dir, f"final_decision_{branch_name}.json"))
        summaries[branch_name] = _branch_summary(branch_name, evaluated, decision)

    paired_plan_rows = []
    direct_by_id = {item.get("plan_id"): item for item in evaluated_by_branch["direct_dense"]}
    for coarse_item in evaluated_by_branch["coarse_to_dense"]:
        plan_id = coarse_item.get("plan_id")
        direct_item = direct_by_id.get(plan_id, {})
        coarse_runtime = coarse_item.get("execution_stage_runtime_s")
        direct_runtime = direct_item.get("execution_stage_runtime_s")
        coarse_metrics = _metrics_snapshot(coarse_item)
        direct_metrics = _metrics_snapshot(direct_item)
        paired_plan_rows.append(
            {
                "problem_id": problem_id,
                "plan_id": plan_id,
                "coarse_success": _classify_success(coarse_item),
                "direct_success": _classify_success(direct_item),
                "coarse_rejected_before_dense": (
                    coarse_item.get("coarse_precheck_attempted") is True
                    and coarse_item.get("dense_evaluation_attempted") is False
                    and not coarse_item.get("branch_level_timeout")
                ),
                "coarse_execution_stage_runtime_s": coarse_runtime,
                "direct_execution_stage_runtime_s": direct_runtime,
                "runtime_delta_s_direct_minus_coarse": (
                    direct_runtime - coarse_runtime
                    if direct_runtime is not None and coarse_runtime is not None
                    else None
                ),
                "runtime_reduction_percent_vs_direct": (
                    100.0 * (direct_runtime - coarse_runtime) / direct_runtime
                    if direct_runtime is not None and direct_runtime > 0 and coarse_runtime is not None
                    else None
                ),
                "coarse_dense_attempted": coarse_item.get("dense_evaluation_attempted"),
                "direct_dense_attempted": direct_item.get("dense_evaluation_attempted"),
                "coarse_total_coarse_attempts": coarse_item.get("total_coarse_attempts"),
                "coarse_total_dense_attempts": coarse_item.get("total_dense_attempts"),
                "direct_total_dense_attempts": direct_item.get("total_dense_attempts"),
                "coarse_metrics": coarse_metrics,
                "direct_metrics": direct_metrics,
                "coarse_primary_quality": _primary_quality_metric(coarse_metrics),
                "direct_primary_quality": _primary_quality_metric(direct_metrics),
            }
        )
    _save_json(paired_plan_rows, os.path.join(problem_dir, "paired_plan_comparison.json"))

    coarse_total_runtime = summaries["coarse_to_dense"].get("total_execution_stage_runtime_s")
    direct_total_runtime = summaries["direct_dense"].get("total_execution_stage_runtime_s")
    summary = {
        "problem_id": problem_id,
        "problem_catalog": args.which,
        "problem_set": _problem_set_label(problem_id, args.which),
        "seed": args.seed,
        "model_config": model_config,
        "num_plans": args.num_plans,
        "top_k": args.top_k,
        "solver_timeout_s": args.solver_timeout_s,
        "branch_timeout_s": args.branch_timeout_s,
        "problem_timeout_s": args.problem_timeout_s,
        "max_restart_rounds": args.max_restart_rounds,
        "coarse_retries": args.coarse_retries,
        "dense_retries": args.dense_retries,
        "coarse_grid_scale": "1/4",
        "ablation_type": "coarse_to_fine",
        "design": args.design or ("A" if args.coarse_retries == 4 else "B" if args.coarse_retries == 0 else "custom"),
        "shared_pde_spec": True,
        "shared_plans": True,
        "shared_selected_plans": True,
        "shared_initial_code": True,
        "execution_stage_runtime_excludes_llm_planning_and_codegen": True,
        "num_selected_plans": len(selected_plans),
        "coarse_to_dense": summaries["coarse_to_dense"],
        "direct_dense": summaries["direct_dense"],
        "mean_paired_runtime_delta_s_direct_minus_coarse": _mean(
            [row.get("runtime_delta_s_direct_minus_coarse") for row in paired_plan_rows]
        ),
        "mean_paired_runtime_reduction_percent_vs_direct": _mean(
            [row.get("runtime_reduction_percent_vs_direct") for row in paired_plan_rows]
        ),
        "total_runtime_delta_s_direct_minus_coarse": (
            direct_total_runtime - coarse_total_runtime
            if direct_total_runtime is not None and coarse_total_runtime is not None
            else None
        ),
        "total_runtime_reduction_percent_vs_direct": (
            100.0 * (direct_total_runtime - coarse_total_runtime) / direct_total_runtime
            if direct_total_runtime is not None and direct_total_runtime > 0 and coarse_total_runtime is not None
            else None
        ),
        "out_dir": problem_dir,
    }
    _save_json(summary, os.path.join(problem_dir, "run_summary.json"))
    return summary


def _run_problem_worker(result_queue: mp.Queue, kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put({"status": "success", "summary": _run_problem(**kwargs)})
    except Exception as exc:
        result_queue.put(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _run_problem_with_timeout(*, timeout_s: int, **kwargs: Any) -> dict[str, Any]:
    ctx = _mp_context()
    result_queue: mp.Queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_run_problem_worker, args=(result_queue, kwargs))
    proc.start()
    proc.join(timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise TimeoutError(f"full paired coarse-to-fine problem run exceeded {timeout_s} seconds")

    if result_queue.empty():
        raise RuntimeError(f"problem worker exited with code {proc.exitcode} without returning a summary")

    payload = result_queue.get()
    if payload.get("status") == "success":
        return payload["summary"]
    raise RuntimeError(payload.get("error") or payload.get("traceback") or "problem worker failed")


def main() -> None:
    args = parse_args()
    if args.design == "A":
        args.coarse_retries = 4
    elif args.design == "B":
        args.coarse_retries = 0
    problem_ids = _resolve_problem_ids(args)
    if not problem_ids:
        raise ValueError("No problems selected for coarse mechanism ablation.")

    batch_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    batch_dir = os.path.join(args.output_root, f"coarse_paired_{batch_timestamp}")
    os.makedirs(batch_dir, exist_ok=True)
    model_config = _build_model_config(args)
    _save_json(
        {
            "created_at": batch_timestamp,
            "which": args.which,
            "problem_ids": problem_ids,
            "num_plans": args.num_plans,
            "top_k": args.top_k,
            "solver_timeout_s": args.solver_timeout_s,
            "branch_timeout_s": args.branch_timeout_s,
            "problem_timeout_s": args.problem_timeout_s,
            "max_restart_rounds": args.max_restart_rounds,
            "coarse_retries": args.coarse_retries,
            "dense_retries": args.dense_retries,
            "design": args.design or ("A" if args.coarse_retries == 4 else "B" if args.coarse_retries == 0 else "custom"),
            "seed": args.seed,
            "model_config": model_config,
            "git_commit": _git_commit_hash(),
            "environment": _environment_summary(),
            "ablation_type": "coarse_to_fine",
            "problem_set_labels": {
                problem_id: _problem_set_label(problem_id, args.which)
                for problem_id in problem_ids
            },
            "shared_pde_spec": True,
            "shared_plans": True,
            "shared_selected_plans": True,
            "shared_initial_code": True,
            "execution_stage_runtime_excludes": [
                "formulation",
                "planning",
                "scoring_ranking",
                "code_generation",
                "final_llm_reasoning",
            ],
            "coarse_grid_scale": "1/4",
            "code_generation_backend": "coder_agent_v3_robust",
            "critic_backend": "run_with_critic",
            "original_paper_settings": {
                "num_plans": 10,
                "top_k": 5,
                "max_restart_rounds": 2,
                "coarse_retries": 4,
                "dense_retries": 2,
                "solver_timeout_s": 120,
                "coder": "coder_agent_v3_robust",
            },
        },
        os.path.join(batch_dir, "ablation_metadata.json"),
    )

    rows = []
    for idx, problem_id in enumerate(problem_ids, start=1):
        print("\n" + "#" * 80)
        print(f"[Coarse paired ablation] problem {idx}/{len(problem_ids)}: {problem_id}")
        print("#" * 80)
        try:
            summary = _run_problem_with_timeout(
                timeout_s=args.problem_timeout_s,
                args=args,
                problem_id=problem_id,
                batch_dir=batch_dir,
                model_config=model_config,
            )
            rows.append({"status": "success", **summary})
        except Exception as exc:
            print(f"[Coarse paired ablation] failed {problem_id}: {exc}", flush=True)
            rows.append(
                {
                    "problem_id": problem_id,
                    "problem_set": _problem_set_label(problem_id, args.which),
                    "status": "failed",
                    "error": str(exc),
                    "problem_timeout_s": args.problem_timeout_s,
                    "timeout_failure": _contains_timeout(exc),
                }
            )
        _save_json(rows, os.path.join(batch_dir, "ablation_results.json"))

    successful = [row for row in rows if row.get("status") == "success"]
    aggregate = {
        "num_runs": len(rows),
        "num_successes": len(successful),
        "mean_paired_runtime_delta_s_direct_minus_coarse": _mean(
            [row.get("mean_paired_runtime_delta_s_direct_minus_coarse") for row in successful]
        ),
        "mean_paired_runtime_reduction_percent_vs_direct": _mean(
            [row.get("mean_paired_runtime_reduction_percent_vs_direct") for row in successful]
        ),
        "mean_total_runtime_delta_s_direct_minus_coarse": _mean(
            [row.get("total_runtime_delta_s_direct_minus_coarse") for row in successful]
        ),
        "mean_total_runtime_reduction_percent_vs_direct": _mean(
            [row.get("total_runtime_reduction_percent_vs_direct") for row in successful]
        ),
        "mean_coarse_success_rate": _mean(
            [(row.get("coarse_to_dense") or {}).get("candidate_success_rate") for row in successful]
        ),
        "mean_direct_success_rate": _mean(
            [(row.get("direct_dense") or {}).get("candidate_success_rate") for row in successful]
        ),
        "mean_coarse_execution_stage_runtime_s": _mean(
            [(row.get("coarse_to_dense") or {}).get("mean_execution_stage_runtime_s") for row in successful]
        ),
        "mean_direct_execution_stage_runtime_s": _mean(
            [(row.get("direct_dense") or {}).get("mean_execution_stage_runtime_s") for row in successful]
        ),
        "mean_coarse_total_execution_stage_runtime_s": _mean(
            [(row.get("coarse_to_dense") or {}).get("total_execution_stage_runtime_s") for row in successful]
        ),
        "mean_direct_total_execution_stage_runtime_s": _mean(
            [(row.get("direct_dense") or {}).get("total_execution_stage_runtime_s") for row in successful]
        ),
        "mean_dense_eval_avoidance_rate": _mean(
            [(row.get("coarse_to_dense") or {}).get("dense_eval_avoidance_rate") for row in successful]
        ),
    }
    _save_json(aggregate, os.path.join(batch_dir, "ablation_aggregate.json"))
    print("\n" + "=" * 80)
    print(f"[Coarse paired ablation] Completed. Results saved in {batch_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
