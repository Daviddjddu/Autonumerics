import argparse
import copy
import csv
import datetime
import json
import multiprocessing as mp
import os
import random
import time
import traceback
from typing import Any

import numpy as np

from analytic_utils import analytic_solution, implicit_solution_residual
from coder_agent_v3_robust import generate_solver_code
from formulator_v3 import _post_process_pde_spec, _extract_time_span_from_text, extract_problem_features, formulate_problem
from plan_selector_ablation import choose_best_plan_with_llm_ablation, score_plans_with_llm_ablation
from planner_agent_ablation import generate_plans_ablation
from planner_agent_v2 import infer_solver_method_candidates, retrieve_textbook_context
from plan_evaluator import evaluate_plans, stability_view
from problem_lists_0125 import filter_problems, get_problem_by_id, list_problem_ids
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
    run_with_critic,
    _enforce_plan_time_span,
    _patch_known_problem_metadata,
)


ABLATION_CONDITIONS = {
    "baseline": {"planner_stability": True, "selector_stability": True, "use_coarse_grid": True},
    "no_planner_stability": {"planner_stability": False, "selector_stability": True, "use_coarse_grid": True},
    "no_selector_stability": {"planner_stability": True, "selector_stability": False, "use_coarse_grid": True},
    "no_pipeline_stability": {"planner_stability": False, "selector_stability": False, "use_coarse_grid": True},
    "no_coarse": {"planner_stability": True, "selector_stability": True, "use_coarse_grid": False},
    "no_pipeline_stability_no_coarse": {"planner_stability": False, "selector_stability": False, "use_coarse_grid": False},
}


def _requires_explicit_l2(pde_spec: dict[str, Any]) -> bool:
    analytic_spec = pde_spec.get("analytic_solution")
    if not isinstance(analytic_spec, dict):
        return False
    if analytic_spec.get("type") == "implicit":
        return False
    return bool(analytic_spec.get("expression") or analytic_spec.get("fields"))


def _mp_context() -> mp.context.BaseContext:
    # On macOS, forking after Objective-C-backed libraries have initialized can
    # crash child processes. Spawn is slower but safe for LLM/network workflows.
    return mp.get_context("spawn")


def _build_model_config(args: argparse.Namespace) -> dict[str, str]:
    model_all = args.model_all or os.getenv("LLM_MODEL", "gpt-4.1")
    return {
        "formulator": args.model_formulator or os.getenv("LLM_MODEL_FORMULATOR", os.getenv("LLM_MODEL", "gpt-4.1")),
        "planner": args.model_planner or os.getenv("LLM_MODEL_PLANNER", os.getenv("LLM_MODEL", "gpt-4.1-mini")),
        "selector": args.model_selector or os.getenv("LLM_MODEL_SELECTOR", model_all),
        "coder": args.model_coder or os.getenv("LLM_MODEL_CODER", model_all),
        "critic": args.model_critic or os.getenv("LLM_MODEL_CRITIC", model_all),
        "reasoner": args.model_reasoner or os.getenv("LLM_MODEL_REASONER", model_all),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run planner/selector/coarse-grid ablation studies over multiple PDE problems.")
    parser.add_argument("--problem-ids", nargs="+", default=None, help="Explicit problem IDs to run.")
    parser.add_argument(
        "--which",
        default="analytic",
        choices=["analytic", "original24", "original_24", "benchmark200", "benchmark_200", "all200", "codepde_data_derived_5", "codepde_data_derived", "data_derived_5", "codepde_pdebench_5", "codepde5", "codepde", "common", "1d3d", "high", "4d8d", "harder", "hard", "hard25", "hard_25"],
        help="Problem library to use when --problem-ids is omitted.",
    )
    parser.add_argument("--family", default=None, help="Optional family filter.")
    parser.add_argument("--dimension", type=int, default=None, help="Optional dimension filter.")
    parser.add_argument("--time-dependent", type=int, choices=[0, 1], default=None, help="Optional time dependence filter.")
    parser.add_argument("--order", type=int, default=None, help="Optional PDE order filter.")
    parser.add_argument("--max-problems", type=int, default=None, help="Run only the first N selected problems.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(ABLATION_CONDITIONS.keys()),
        choices=list(ABLATION_CONDITIONS.keys()),
        help="Ablation conditions to execute.",
    )
    parser.add_argument("--num-plans", type=int, default=10, help="Number of plans to generate per problem.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k scored plans to evaluate.")
    parser.add_argument("--solver-timeout-s", type=int, default=120, help="Wall-clock timeout for each generated solver execution attempt.")
    parser.add_argument("--plan-timeout-s", type=int, default=120, help="Wall-clock timeout for one selected plan, including code generation, solver attempts, and critic repair.")
    parser.add_argument("--condition-timeout-s", type=int, default=600, help="Wall-clock timeout for one problem/condition run, including LLM calls and repair.")
    parser.add_argument("--problem-timeout-s", type=int, default=1200, help="Wall-clock timeout for one full problem across formulation, planning, conditions, codegen, and critic repair.")
    parser.add_argument("--max-restart-rounds", type=int, default=2, help="Fresh code-generation rounds allowed per selected plan.")
    parser.add_argument("--coarse-retries", type=int, default=4, help="Critic repair retries for each coarse execution round.")
    parser.add_argument("--dense-retries", type=int, default=2, help="Critic repair retries for each dense execution round.")
    parser.add_argument("--coarse-only-retries", type=int, default=4, help="Critic repair retries for coarse_only coarse execution.")
    parser.add_argument(
        "--evaluation-mode",
        default="full",
        choices=["planning_only", "coarse_only", "full"],
        help="How far to run the pipeline: planning_only is fastest, coarse_only runs only reduced execution, full runs coarse-to-dense evaluation.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Base random seed.")
    parser.add_argument("--output-root", default="outputs_ablation", help="Root directory for ablation outputs.")
    parser.add_argument(
        "--formulator-cache-root",
        default=None,
        help=(
            "Optional root of validated formulator outputs. The runner first calls "
            "the LLM formulator normally; only after it fails does it try "
            "<root>/<catalog>/<problem_id>/pde_spec.json (or "
            "<root>/<problem_id>/pde_spec.json), after validating catalog and "
            "time-span consistency against the current description."
        ),
    )
    parser.add_argument("--model-all", default=None, help="Use one model for all LLM stages.")
    parser.add_argument("--model-formulator", default=None, help="Model for formulator stage.")
    parser.add_argument("--model-planner", default=None, help="Model for planner stage.")
    parser.add_argument("--model-selector", default=None, help="Model for selector stage.")
    parser.add_argument("--model-coder", default=None, help="Model for coder stage.")
    parser.add_argument("--model-critic", default=None, help="Model for critic stage.")
    parser.add_argument("--model-reasoner", default=None, help="Reserved for symmetry with the single runner.")
    return parser.parse_args()


def _resolve_problem_ids(args: argparse.Namespace) -> list[str]:
    if args.problem_ids:
        ids = args.problem_ids
    elif any(v is not None for v in (args.family, args.dimension, args.time_dependent, args.order)):
        problems = filter_problems(
            which=args.which,
            family=args.family,
            dimension=args.dimension,
            time_dependent=(bool(args.time_dependent) if args.time_dependent is not None else None),
            order=args.order,
        )
        ids = [p["id"] for p in problems]
    else:
        ids = list_problem_ids(args.which)

    if args.max_problems is not None:
        ids = ids[: args.max_problems]
    return ids


def _get_problem_for_catalog(problem_id: str, problem_catalog: str | None) -> dict[str, Any]:
    try:
        return get_problem_by_id(problem_id, which=problem_catalog)
    except KeyError:
        if problem_catalog is not None:
            return get_problem_by_id(problem_id, which=None)
        raise


def _validate_cached_formulation(
    cached_spec: dict[str, Any],
    *,
    problem: dict[str, Any],
    problem_description: str,
) -> dict[str, Any]:
    """Validate a saved formulation before it can replace a failed LLM call."""
    spec = copy.deepcopy(cached_spec)
    expected_time_dependent = bool(problem.get("time_dependent", False))
    cached_time_dependent = bool(spec.get("time_dependent", False))
    if cached_time_dependent != expected_time_dependent:
        raise ValueError(
            "cached time_dependent does not match the current catalog entry "
            f"({cached_time_dependent} != {expected_time_dependent})"
        )

    if expected_time_dependent:
        expected_t_span = _extract_time_span_from_text(problem_description)
        cached_t_span = spec.get("t_span")
        if expected_t_span is None:
            raise ValueError("cannot verify cached time range because the current description has no parsable t_span")
        if not isinstance(cached_t_span, list) or len(cached_t_span) < 2:
            raise ValueError("cached time-dependent PDE is missing t_span")
        try:
            cached_start, cached_end = float(cached_t_span[0]), float(cached_t_span[1])
            cached_final_time = float(spec.get("final_time"))
        except (TypeError, ValueError):
            raise ValueError("cached t_span or final_time is not numeric") from None
        if not (
            np.isclose(cached_start, expected_t_span[0])
            and np.isclose(cached_end, expected_t_span[1])
            and np.isclose(cached_final_time, expected_t_span[1])
        ):
            raise ValueError(
                "cached t_span/final_time does not match the current description "
                f"(cached={[cached_start, cached_end]}, final={cached_final_time}; "
                f"expected={expected_t_span})"
            )
    elif spec.get("t_span") is not None or spec.get("final_time") is not None:
        raise ValueError("cached steady-state PDE incorrectly contains t_span or final_time")

    # Applies the same schema validation used for fresh formulator output.
    return _post_process_pde_spec(spec, problem_description=problem_description)


def _build_shared_problem_context(
    problem_id: str,
    *,
    problem_catalog: str,
    global_seed: int,
    model_config: dict[str, str],
    formulator_cache_root: str | None = None,
) -> dict[str, Any]:
    problem = _get_problem_for_catalog(problem_id, problem_catalog)
    problem_description = problem.get("description")
    cache_paths: list[str] = []
    if formulator_cache_root:
        cache_paths = [
            os.path.join(formulator_cache_root, problem_catalog, _sanitize(problem_id), "pde_spec.json"),
            os.path.join(formulator_cache_root, _sanitize(problem_id), "pde_spec.json"),
        ]

    t0 = time.time()
    formulation_error: str | None = None
    try:
        pde_spec = formulate_problem(problem_description, seed=global_seed, model=model_config["formulator"])
        formulation_source = "llm"
        formulation_cache_path = None
    except Exception as formulator_error:
        formulation_error = str(formulator_error)
        cache_errors: list[str] = []
        pde_spec = None
        formulation_cache_path = None
        for candidate_path in cache_paths:
            if not os.path.isfile(candidate_path):
                continue
            try:
                with open(candidate_path, "r", encoding="utf-8") as handle:
                    cached_spec = json.load(handle)
                pde_spec = _validate_cached_formulation(
                    cached_spec,
                    problem=problem,
                    problem_description=problem_description,
                )
                formulation_cache_path = os.path.abspath(candidate_path)
                print(f"[Formulator] Failed; using validated fallback cache: {formulation_cache_path}")
                break
            except Exception as cache_error:
                cache_errors.append(f"{candidate_path}: {cache_error}")

        if pde_spec is None:
            if cache_errors:
                raise ValueError(
                    f"LLM formulator failed: {formulator_error}. No saved formulation passed validation: "
                    + " | ".join(cache_errors)
                ) from formulator_error
            raise
        formulation_source = "cache_after_llm_failure"

    formulation_runtime_s = time.time() - t0
    pde_spec["id"] = problem.get("id", problem_id)
    pde_spec["family"] = problem.get("family", None)
    pde_spec["dimension"] = problem.get("dimension", pde_spec.get("spatial_dimension"))
    pde_spec["time_dependent"] = problem.get("time_dependent", pde_spec.get("time_dependent"))
    pde_spec = _patch_known_problem_metadata(pde_spec, problem)
    problem_features = pde_spec.get("problem_features") or extract_problem_features(pde_spec)
    feature_info = {"problem_features": problem_features, "plan_features": []}
    pde_spec["problem_features"] = problem_features

    if "analytic_solution" in pde_spec and pde_spec["analytic_solution"]:
        sv = pde_spec["analytic_solution"].get("space_variables", [])
        if "t" in sv:
            pde_spec["analytic_solution"]["space_variables"] = [v for v in sv if v != "t"]

    return {
        "problem": problem,
        "problem_description": problem_description,
        "pde_spec": pde_spec,
        "feature_info": feature_info,
        "formulation_runtime_s": formulation_runtime_s,
        "formulation_source": formulation_source,
        "formulation_cache_path": formulation_cache_path,
        "formulator_failure_before_cache": formulation_error,
    }


def _build_shared_planning_context(
    pde_spec: dict[str, Any],
    *,
    include_planner_stability: bool,
    num_plans: int,
    model_config: dict[str, str],
) -> dict[str, Any]:
    method_candidates = infer_solver_method_candidates(pde_spec)
    rag_context = retrieve_textbook_context(pde_spec)
    raw_plans = generate_plans_ablation(
        pde_spec,
        num_plans=num_plans,
        retrieved_context=rag_context,
        include_stability_spec=include_planner_stability,
        model=model_config["planner"],
    )
    raw_plans, plan_time_adjustments = _enforce_plan_time_span(pde_spec, raw_plans)
    return {
        "include_planner_stability": include_planner_stability,
        "method_candidates": method_candidates,
        "rag_context": rag_context,
        "raw_plans": raw_plans,
        "plan_time_adjustments": plan_time_adjustments,
    }


def _write_rows_csv(rows: list[dict[str, Any]], path: str) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["status"])
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {}
            for key, value in row.items():
                if isinstance(value, (dict, list)):
                    flat[key] = json.dumps(value, ensure_ascii=False)
                else:
                    flat[key] = value
            writer.writerow(flat)


def _try_write_dataframe_csv(rows: list[dict[str, Any]], path: str) -> None:
    try:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
    except Exception:
        _write_rows_csv(rows, path)


def _generate_ablation_charts(aggregates: list[dict[str, Any]], out_dir: str) -> None:
    if not aggregates:
        return

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    chart_specs = [
        ("stability_rate", "Stability Rate", "stability_rate.png"),
        ("run_completion_rate", "Run Completion Rate", "run_completion_rate.png"),
        ("mean_low_risk_generated_plan_rate", "Mean Low-Risk Generated Plan Rate", "mean_low_risk_generated_plan_rate.png"),
        ("mean_num_low_risk_generated_plans", "Mean Number of Low-Risk Generated Plans", "mean_num_low_risk_generated_plans.png"),
        ("mean_plan_evaluator_score", "Mean Plan Evaluator Score", "mean_plan_evaluator_score.png"),
        ("mean_num_evaluator_reject", "Mean Number of Evaluator Rejections", "mean_num_evaluator_reject.png"),
        ("mean_generated_plan_stability", "Mean Generated Plan Stability", "mean_generated_plan_stability.png"),
        ("mean_execution_stability_rate", "Mean Execution Stability Rate", "mean_execution_stability_rate.png"),
        ("mean_first_try_stability_rate", "Mean First-Try Stability Rate", "mean_first_try_stability_rate.png"),
        ("mean_restart_penalized_stability_rate", "Mean Restart-Penalized Stability Rate", "mean_restart_penalized_stability_rate.png"),
        ("mean_dense_eval_avoidance_rate", "Mean Dense Evaluation Avoidance Rate", "mean_dense_eval_avoidance_rate.png"),
        ("mean_coarse_to_dense_success_rate", "Mean Coarse-to-Dense Success Rate", "mean_coarse_to_dense_success_rate.png"),
        ("mean_total_problem_runtime_s", "Mean Total Problem Runtime (s)", "mean_total_problem_runtime_s.png"),
        ("mean_num_dense_evaluations", "Mean Number of Dense Evaluations", "mean_num_dense_evaluations.png"),
        ("mean_num_coarse_rejected", "Mean Number of Coarse Rejections", "mean_num_coarse_rejected.png"),
        ("mean_runtime_s", "Mean Runtime (s)", "mean_runtime_s.png"),
        ("mean_num_attempts", "Mean Attempts", "mean_num_attempts.png"),
        ("mean_restarts_used", "Mean Restarts Used", "mean_restarts_used.png"),
    ]

    labels = [item.get("condition_name", "") for item in aggregates]
    for metric_key, title, filename in chart_specs:
        values = [item.get(metric_key) for item in aggregates]
        filtered = [(label, value) for label, value in zip(labels, values) if value is not None]
        if not filtered:
            continue

        x_labels = [item[0] for item in filtered]
        y_values = [float(item[1]) for item in filtered]

        plt.figure(figsize=(10, 5))
        plt.bar(x_labels, y_values)
        plt.title(title)
        plt.ylabel(metric_key)
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, filename), dpi=180)
        plt.close()


def _execution_attempt_budget(metrics: dict[str, Any]) -> int:
    configured_budget = metrics.get("dense_attempt_budget")
    if configured_budget is not None:
        return max(1, int(configured_budget))
    # Backward-compatible fallback for older saved runs.
    return 9


def _classify_execution_stability(evaluated_plan: dict[str, Any]) -> dict[str, Any]:
    if evaluated_plan.get("error") is not None or not evaluated_plan.get("metrics"):
        return {
            "execution_stability_label": "unstable",
            "execution_stability_score": 0.0,
            "first_try_stable": False,
            "needed_restart": False,
            "attempt_budget": None,
            "estimated_attempts_used": None,
        }

    metrics = evaluated_plan.get("metrics", {}) or {}
    num_attempts = int(metrics.get("num_attempts") or 0)
    restarts_used = int(metrics.get("restarts_used") or 0)
    attempt_budget = _execution_attempt_budget(metrics)
    attempts_per_restart = int(metrics.get("dense_attempts_per_round") or 0)
    if attempts_per_restart <= 0:
        attempts_per_restart = max(1, int(metrics.get("dense_retries", 2)) + 1)

    # Estimate total attempts consumed across restart rounds using only the
    # recorded attempts on the successful round and how many restarts were used.
    estimated_attempts_used = (restarts_used * attempts_per_restart) + max(1, num_attempts)
    if attempt_budget <= 1:
        score = 1.0
    else:
        score = 1.0 - ((estimated_attempts_used - 1) / (attempt_budget - 1))
    score = max(0.0, min(1.0, score))

    if restarts_used > 0:
        return {
            "execution_stability_label": "restart_recovered",
            "execution_stability_score": score,
            "first_try_stable": False,
            "needed_restart": True,
            "attempt_budget": attempt_budget,
            "estimated_attempts_used": estimated_attempts_used,
        }

    if num_attempts > 1:
        return {
            "execution_stability_label": "fragile",
            "execution_stability_score": score,
            "first_try_stable": False,
            "needed_restart": False,
            "attempt_budget": attempt_budget,
            "estimated_attempts_used": estimated_attempts_used,
        }
    return {
        "execution_stability_label": "stable",
        "execution_stability_score": 1.0,
        "first_try_stable": True,
        "needed_restart": False,
        "attempt_budget": attempt_budget,
        "estimated_attempts_used": 1,
    }


def _has_valid_quality_metric(evaluated_plan: dict[str, Any]) -> bool:
    metrics = evaluated_plan.get("metrics") or {}
    if evaluated_plan.get("error") is not None or not metrics:
        return False
    return metrics.get("quality_metric_valid") is not False


def _quality_metric_value(evaluated_plan: dict[str, Any]) -> float | None:
    if not _has_valid_quality_metric(evaluated_plan):
        return None
    metrics = evaluated_plan.get("metrics") or {}
    for name in ("l2_error", "relative_residual", "residual_l2"):
        value = metrics.get(name)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _enforce_valid_best_decision(decision: dict[str, Any], evaluated_plans: list[dict[str, Any]]) -> dict[str, Any]:
    best_id = (decision or {}).get("best_plan_id")
    best_item = next((item for item in evaluated_plans if item.get("plan_id") == best_id), None)
    if best_item is not None and _quality_metric_value(best_item) is not None:
        return decision

    valid_items = [item for item in evaluated_plans if _quality_metric_value(item) is not None]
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


def _evaluate_selected_plan(
    pde_spec: dict[str, Any],
    plan: dict[str, Any],
    code_root: str,
    *,
    use_coarse_grid: bool,
    evaluation_mode: str,
    model_config: dict[str, str],
    solver_timeout_s: int,
    max_restart_rounds: int,
    coarse_retries: int,
    dense_retries: int,
    coarse_only_retries: int,
) -> dict[str, Any]:
    plan_id = plan.get("plan_id")
    plan_code_dir = os.path.join(code_root, f"plan_{_sanitize(plan_id)}")
    max_rounds = max_restart_rounds
    run_data = None
    last_error = None
    last_failed_phase = None
    coarse_precheck_attempted = False
    coarse_precheck_passed = False
    dense_evaluation_attempted = False
    coarse_failure_rounds = 0
    dense_failure_rounds = 0
    total_coarse_attempts = 0
    total_dense_attempts = 0

    def _extract_metrics(
        result: dict,
        runtime_s: float,
        total_attempts: int,
        restart_idx: int,
        eval_level: str,
        *,
        metric_plan: dict[str, Any],
        solver_source: str,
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
                    rel_res = abs_res / den
                    residual_done = True
                    residual_metrics = {
                        "residual": abs_res,
                        "relative_residual": rel_res,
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
        except Exception as e:
            analytic_error_note = str(e)
            print(f"[Analytic error] id={pde_spec.get('id')} family={pde_spec.get('family')}: {e}")

        if analytic_skipped and not residual_done and not explicit_l2_required:
            residual_metrics, residual_note = compute_residual_l2(
                pde_spec,
                result,
                plan=metric_plan,
                solver_source=solver_source,
                timeout_s=solver_timeout_s,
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
            "used_coarse_grid": use_coarse_grid,
            "evaluation_mode": evaluation_mode,
            "evaluation_level": eval_level,
            "analytic_skipped": analytic_skipped,
            "analytic_error_note": analytic_error_note,
            "explicit_l2_required": explicit_l2_required,
            "quality_metric_valid": quality_metric_valid,
            "residual_note": residual_note,
        }

    for restart_idx in range(max_rounds):
        restart_round = restart_idx + 1
        if restart_idx > 0:
            print(f"\n[Restart Triggered] Fresh code generation for {plan_id} (Restart {restart_round}/{max_rounds})...")

        t0 = time.time()
        try:
            code = generate_solver_code(pde_spec, plan, model=model_config["coder"])

            if evaluation_mode == "planning_only":
                raise ValueError("planning_only mode should not call _evaluate_selected_plan.")

            if evaluation_mode == "coarse_only":
                eval_plan = _make_coarse_plan(plan, scale_factor=4) if use_coarse_grid else plan
                eval_level = "coarse" if use_coarse_grid else "target_without_coarse_mechanic"
                print(f"  >> Single-phase {eval_level} evaluation...")
                last_failed_phase = eval_level
                result, final_code, attempts = run_with_critic(
                    code,
                    pde_spec,
                    eval_plan,
                    max_retries=coarse_only_retries if eval_level == "coarse" else dense_retries,
                    code_log_dir=plan_code_dir,
                    phase_name=f"{eval_level}_R{restart_round}",
                    critic_model=model_config["critic"],
                    abort_on_instability=(eval_level == "coarse"),
                    timeout_s=solver_timeout_s,
                )
                if eval_level == "coarse":
                    coarse_precheck_attempted = True
                    coarse_precheck_passed = True
                    total_coarse_attempts += attempts
                else:
                    dense_evaluation_attempted = True
                    total_dense_attempts += attempts
                runtime_s = time.time() - t0
                run_data = {
                    "plan_id": plan_id,
                    "plan": plan,
                    "metrics": _extract_metrics(
                        result,
                        runtime_s,
                        attempts,
                        restart_idx,
                        eval_level,
                        metric_plan=eval_plan,
                        solver_source=final_code,
                    ),
                    "final_code_path": os.path.join(plan_code_dir, f"code_{eval_level}_R{restart_round}_final.py"),
                    "coarse_precheck_attempted": coarse_precheck_attempted,
                    "coarse_precheck_passed": coarse_precheck_passed,
                    "dense_evaluation_attempted": dense_evaluation_attempted,
                    "dense_evaluation_passed": dense_evaluation_attempted,
                    "last_failed_phase": None,
                    "coarse_failure_rounds": coarse_failure_rounds,
                    "dense_failure_rounds": dense_failure_rounds,
                    "total_coarse_attempts": total_coarse_attempts,
                    "total_dense_attempts": total_dense_attempts,
                }
                _save_text(final_code, os.path.join(plan_code_dir, f"code_{eval_level}_R{restart_round}_final.py"))
                break

            if use_coarse_grid:
                coarse_plan = _make_coarse_plan(plan, scale_factor=4)
                print("  >> Phase 1: Running Coarse Grid...")
                last_failed_phase = "coarse"
                coarse_precheck_attempted = True
                _, fixed_code, coarse_attempts = run_with_critic(
                    code,
                    pde_spec,
                    coarse_plan,
                    max_retries=coarse_retries,
                    code_log_dir=plan_code_dir,
                    phase_name=f"Coarse_R{restart_round}",
                    critic_model=model_config["critic"],
                    abort_on_instability=True,
                    timeout_s=solver_timeout_s,
                )
                coarse_precheck_passed = True
                total_coarse_attempts += coarse_attempts
            else:
                fixed_code = code
                coarse_attempts = 0
                _save_text(code, os.path.join(plan_code_dir, f"code_Dense_R{restart_round}_start.py")) if os.path.isdir(plan_code_dir) else None

            print("  >> Phase 2: Running Dense Grid...")
            last_failed_phase = "dense"
            dense_evaluation_attempted = True
            result, final_code, dense_attempts = run_with_critic(
                fixed_code,
                pde_spec,
                plan,
                max_retries=dense_retries,
                code_log_dir=plan_code_dir,
                phase_name=f"Dense_R{restart_round}",
                critic_model=model_config["critic"],
                timeout_s=solver_timeout_s,
            )
            total_dense_attempts += dense_attempts
            runtime_s = time.time() - t0

            run_data = {
                "plan_id": plan_id,
                "plan": plan,
                "metrics": _extract_metrics(
                    result,
                    runtime_s,
                    dense_attempts,
                    restart_idx,
                    "dense",
                    metric_plan=plan,
                    solver_source=final_code,
                ),
                "final_code_path": os.path.join(plan_code_dir, f"code_Dense_R{restart_round}_final.py"),
                "coarse_precheck_attempted": coarse_precheck_attempted,
                "coarse_precheck_passed": coarse_precheck_passed,
                "dense_evaluation_attempted": dense_evaluation_attempted,
                "dense_evaluation_passed": True,
                "last_failed_phase": None,
                "coarse_failure_rounds": coarse_failure_rounds,
                "dense_failure_rounds": dense_failure_rounds,
                "total_coarse_attempts": total_coarse_attempts,
                "total_dense_attempts": total_dense_attempts,
            }
            _save_text(final_code, os.path.join(plan_code_dir, f"code_Dense_R{restart_round}_final.py"))
            break

        except Exception as e:
            last_error = str(e)
            if evaluation_mode == "full":
                if last_failed_phase == "coarse":
                    coarse_failure_rounds += 1
                    coarse_precheck_passed = False
                elif last_failed_phase == "dense":
                    dense_failure_rounds += 1
            print(f"[Run Failed] {plan_id}, restart {restart_round}: {e}")

    if run_data is None:
        return {
            "plan_id": plan_id,
            "plan": plan,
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
        }
    return run_data


def _evaluate_selected_plan_worker(result_queue: mp.Queue, kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put({"status": "success", "result": _evaluate_selected_plan(**kwargs)})
    except Exception as exc:
        result_queue.put(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _evaluate_selected_plan_with_timeout(
    *,
    timeout_s: int,
    pde_spec: dict[str, Any],
    plan: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Bound one selected plan across code generation, repair, and execution."""
    started_at = time.time()
    ctx = _mp_context()
    result_queue: mp.Queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(
        target=_evaluate_selected_plan_worker,
        args=(result_queue, {"pde_spec": pde_spec, "plan": plan, **kwargs}),
    )
    proc.start()
    proc.join(timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return {
            "plan_id": plan.get("plan_id"),
            "plan": plan,
            "error": f"plan run exceeded {timeout_s} seconds",
            "plan_timed_out": True,
            "plan_timeout_s": timeout_s,
            "plan_wall_clock_runtime_s": float(timeout_s),
            "coarse_precheck_attempted": False,
            "coarse_precheck_passed": False,
            "dense_evaluation_attempted": False,
            "dense_evaluation_passed": False,
            "last_failed_phase": "plan_timeout",
            "coarse_failure_rounds": 0,
            "dense_failure_rounds": 0,
            "total_coarse_attempts": 0,
            "total_dense_attempts": 0,
        }

    elapsed = time.time() - started_at
    if result_queue.empty():
        return {
            "plan_id": plan.get("plan_id"),
            "plan": plan,
            "error": f"plan worker exited with code {proc.exitcode} without returning a result",
            "plan_timed_out": False,
            "plan_timeout_s": timeout_s,
            "plan_wall_clock_runtime_s": elapsed,
            "coarse_precheck_attempted": False,
            "coarse_precheck_passed": False,
            "dense_evaluation_attempted": False,
            "dense_evaluation_passed": False,
            "last_failed_phase": "plan_worker_failure",
            "coarse_failure_rounds": 0,
            "dense_failure_rounds": 0,
            "total_coarse_attempts": 0,
            "total_dense_attempts": 0,
        }

    payload = result_queue.get()
    if payload.get("status") == "success":
        result = payload["result"]
        result["plan_timed_out"] = False
        result["plan_timeout_s"] = timeout_s
        result["plan_wall_clock_runtime_s"] = elapsed
        return result
    return {
        "plan_id": plan.get("plan_id"),
        "plan": plan,
        "error": payload.get("error") or payload.get("traceback") or "plan worker failed",
        "plan_timed_out": False,
        "plan_timeout_s": timeout_s,
        "plan_wall_clock_runtime_s": elapsed,
        "coarse_precheck_attempted": False,
        "coarse_precheck_passed": False,
        "dense_evaluation_attempted": False,
        "dense_evaluation_passed": False,
        "last_failed_phase": "plan_worker_failure",
        "coarse_failure_rounds": 0,
        "dense_failure_rounds": 0,
        "total_coarse_attempts": 0,
        "total_dense_attempts": 0,
    }


def run_problem_ablation(
    problem_id: str,
    *,
    problem_catalog: str,
    condition_name: str,
    include_planner_stability: bool,
    include_selector_stability: bool,
    use_coarse_grid: bool,
    num_plans: int,
    top_k: int,
    evaluation_mode: str,
    global_seed: int,
    output_root: str,
    model_config: dict[str, str],
    solver_timeout_s: int,
    plan_timeout_s: int,
    max_restart_rounds: int,
    coarse_retries: int,
    dense_retries: int,
    coarse_only_retries: int,
    shared_pde_spec: dict[str, Any],
    shared_feature_info: dict[str, Any],
    shared_planning_context: dict[str, Any],
    shared_formulation_runtime_s: float | None = None,
) -> dict[str, Any]:
    problem_t0 = time.time()
    random.seed(global_seed)
    np.random.seed(global_seed)

    problem = _get_problem_for_catalog(problem_id, problem_catalog)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    condition_dir = os.path.join(output_root, condition_name)
    os.makedirs(condition_dir, exist_ok=True)
    out_dir = os.path.join(condition_dir, f"run_{_sanitize(problem_id)}_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    code_root = os.path.join(out_dir, "code")
    os.makedirs(code_root, exist_ok=True)

    _save_json(
        {
            "problem_id": problem_id,
            "problem_catalog": problem_catalog,
            "seed": global_seed,
            "condition_name": condition_name,
            "include_planner_stability": include_planner_stability,
            "include_selector_stability": include_selector_stability,
            "shared_pde_spec": True,
            "shared_formulation_runtime_s": shared_formulation_runtime_s,
            "use_coarse_grid": use_coarse_grid,
            "evaluation_mode": evaluation_mode,
            "solver_timeout_s": solver_timeout_s,
            "plan_timeout_s": plan_timeout_s,
            "max_restart_rounds": max_restart_rounds,
            "coarse_retries": coarse_retries,
            "dense_retries": dense_retries,
            "coarse_only_retries": coarse_only_retries,
            "model_config": model_config,
            "shared_planner_output": True,
        },
        os.path.join(out_dir, "run_metadata.json"),
    )

    print(f"=== [{condition_name}] Step 1: Reuse shared formulation ({problem_id}) ===")
    pde_spec = copy.deepcopy(shared_pde_spec)
    feature_info = copy.deepcopy(shared_feature_info)

    _save_json(pde_spec, os.path.join(out_dir, "pde_spec.json"))
    _save_json(feature_info, os.path.join(out_dir, "feature_info.json"))

    print(f"\n=== [{condition_name}] Step 2: Planner ===")
    method_candidates = copy.deepcopy(shared_planning_context["method_candidates"])
    rag_context = shared_planning_context["rag_context"]
    raw_plans = copy.deepcopy(shared_planning_context["raw_plans"])
    plan_time_adjustments = copy.deepcopy(shared_planning_context.get("plan_time_adjustments", []))
    _save_text(
        "Method candidates:\n" + "\n".join(f"- {m}" for m in method_candidates) + "\n\nRetrieved context:\n" + rag_context,
        os.path.join(out_dir, "literature_context.txt"),
    )
    _save_json(raw_plans, os.path.join(out_dir, "plans_raw.json"))
    _save_json(plan_time_adjustments, os.path.join(out_dir, "plan_time_adjustments.json"))
    plans, dedup_dropped = deduplicate_plans(raw_plans)
    plans, dedup_time_adjustments = _enforce_plan_time_span(pde_spec, plans)
    if dedup_time_adjustments:
        plan_time_adjustments.extend(dedup_time_adjustments)
        _save_json(plan_time_adjustments, os.path.join(out_dir, "plan_time_adjustments.json"))
    _save_json(dedup_dropped, os.path.join(out_dir, "plans_dedup_dropped.json"))
    # Always compute the rule-based evaluator for post-hoc diagnostics, but do
    # not let it influence stability-disabled selector conditions. Otherwise
    # `no_pipeline_stability` would still contain a hard-coded stability screen.
    plan_evaluations = evaluate_plans(pde_spec, plans)
    evaluation_lookup = {item.get("plan_id"): item for item in plan_evaluations}
    if include_selector_stability:
        for plan in plans:
            plan["_plan_evaluation"] = evaluation_lookup.get(plan.get("plan_id"))
    stability_assessments = [stability_view(item) for item in plan_evaluations]
    _save_json(plan_evaluations, os.path.join(out_dir, "plan_evaluations.json"))
    _save_json(stability_assessments, os.path.join(out_dir, "plan_stability_assessment.json"))

    print(f"\n=== [{condition_name}] Step 3: Plan Evaluator + Scoring ===")
    scored = score_plans_with_llm_ablation(
        pde_spec,
        plans,
        feature_info=feature_info,
        retrieved_context=rag_context,
        plan_evaluations=plan_evaluations if include_selector_stability else None,
        include_stability_awareness=include_selector_stability,
        model=model_config["selector"],
        debug_dir=out_dir,
    )
    _save_json(scored, os.path.join(out_dir, "plans_scored.json"))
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
    rejected_by_evaluator = [
        plan
        for plan in plans_sorted
        if evaluation_lookup.get(plan.get("plan_id"), {}).get("verdict") == "reject"
    ]
    _save_json(rejected_by_evaluator, os.path.join(out_dir, "plans_rejected_by_evaluator.json"))
    if include_selector_stability:
        surviving_plans = [
            plan
            for plan in plans_sorted
            if (plan.get("_plan_evaluation") or {}).get("verdict") != "reject"
        ]
        if not surviving_plans:
            print(f"[{condition_name}] Plan evaluator rejected all plans; falling back to scored plans.")
            surviving_plans = plans_sorted
    else:
        surviving_plans = plans_sorted

    selected_plans = surviving_plans[: min(top_k, len(surviving_plans))]
    selected_five_plans = selected_plans[: min(5, len(selected_plans))]
    selected_plan_ids = [plan.get("plan_id") for plan in selected_plans]
    selected_five_plan_ids = [plan.get("plan_id") for plan in selected_five_plans]

    def _mean(values: list[float | int | None]) -> float | None:
        vals = [float(v) for v in values if v is not None]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    generated_stability_scores = [item.get("stability_score") for item in stability_assessments]
    num_low_risk_generated_plans = sum(1 for item in stability_assessments if item.get("stability_label") == "low_risk")
    evaluator_scores = [item.get("total_score") for item in plan_evaluations]
    num_evaluator_accept = sum(1 for item in plan_evaluations if item.get("verdict") == "accept")
    num_evaluator_accept_with_modification = sum(1 for item in plan_evaluations if item.get("verdict") == "accept_with_modification")
    num_evaluator_reject = sum(1 for item in plan_evaluations if item.get("verdict") == "reject")
    selected_stability_scores = [
        item.get("stability_score") for item in stability_assessments if item.get("plan_id") in selected_plan_ids
    ]
    selected_five_stability_scores = [
        item.get("stability_score") for item in stability_assessments if item.get("plan_id") in selected_five_plan_ids
    ]
    top_plan_stability = next((item for item in stability_assessments if item.get("plan_id") == (selected_plan_ids[0] if selected_plan_ids else None)), None)

    if evaluation_mode == "planning_only":
        proxy_decision = {
            "best_plan_id": selected_plan_ids[0] if selected_plan_ids else None,
            "reasoning": "Planning-only proxy selection based on plan-scoring stage.",
            "ranking": [{"plan_id": plan.get("plan_id"), "rank": idx + 1} for idx, plan in enumerate(selected_plans)],
        }
        _save_json(proxy_decision, os.path.join(out_dir, "final_decision.json"))
        run_summary = {
            "problem_id": problem_id,
            "condition_name": condition_name,
            "include_planner_stability": include_planner_stability,
            "include_selector_stability": include_selector_stability,
            "shared_pde_spec": True,
            "shared_planner_output": True,
            "shared_formulation_runtime_s": shared_formulation_runtime_s,
            "use_coarse_grid": use_coarse_grid,
            "evaluation_mode": evaluation_mode,
            "method_candidates": method_candidates,
            "num_raw_generated_plans": len(raw_plans),
            "num_generated_plans": len(plans),
            "num_low_risk_generated_plans": num_low_risk_generated_plans,
            "num_evaluator_accept": num_evaluator_accept,
            "num_evaluator_accept_with_modification": num_evaluator_accept_with_modification,
            "num_evaluator_reject": num_evaluator_reject,
            "mean_plan_evaluator_score": _mean(evaluator_scores),
            "num_selected_plans": len(selected_plans),
            "num_selected_plans_for_stability": len(selected_five_plans),
            "mean_generated_plan_stability": _mean(generated_stability_scores),
            "mean_selected_plan_stability": _mean(selected_stability_scores),
            "mean_selected_5_plan_stability": _mean(selected_five_stability_scores),
            "stability_rate": _mean(selected_five_stability_scores),
            "low_risk_generated_plan_rate": (
                num_low_risk_generated_plans / len(stability_assessments)
                if stability_assessments else None
            ),
            "top_ranked_plan_stability": top_plan_stability,
            "best_plan_id": proxy_decision.get("best_plan_id"),
            "best_metrics": None,
            "total_problem_runtime_s": time.time() - problem_t0,
            "num_dense_evaluations": 0,
            "num_coarse_rejected": 0,
            "dense_eval_avoidance_rate": None,
            "coarse_to_dense_success_rate": None,
            "mean_total_coarse_attempts": None,
            "mean_total_dense_attempts": None,
            "out_dir": out_dir,
        }
        _save_json(run_summary, os.path.join(out_dir, "run_summary.json"))
        return {
            "pde_spec": pde_spec,
            "plans": plans,
            "scored": scored,
            "evaluated_plans": [],
            "decision": proxy_decision,
            "summary": run_summary,
            "out_dir": out_dir,
        }

    print(f"\n=== [{condition_name}] Step 4: Solver Evaluation ===")
    evaluated_plans = []
    for plan in selected_plans:
        print("\n" + "=" * 60)
        print(f"[{condition_name}] Evaluating {plan.get('plan_id')}")
        print("=" * 60)
        evaluated_plans.append(
            _evaluate_selected_plan_with_timeout(
                timeout_s=plan_timeout_s,
                pde_spec=pde_spec,
                plan=plan,
                code_root=code_root,
                use_coarse_grid=use_coarse_grid,
                evaluation_mode=evaluation_mode,
                model_config=model_config,
                solver_timeout_s=solver_timeout_s,
                max_restart_rounds=max_restart_rounds,
                coarse_retries=coarse_retries,
                dense_retries=dense_retries,
                coarse_only_retries=coarse_only_retries,
            )
        )

    _save_json(evaluated_plans, os.path.join(out_dir, "evaluated_plans.json"))

    print(f"\n=== [{condition_name}] Step 5: Final Selection ===")
    decision = choose_best_plan_with_llm_ablation(
        pde_spec,
        evaluated_plans,
        retrieved_context=rag_context,
        include_stability_awareness=include_selector_stability,
        model=model_config["selector"],
        debug_dir=out_dir,
    )
    decision = _enforce_valid_best_decision(decision, evaluated_plans)
    _save_json(decision, os.path.join(out_dir, "final_decision.json"))

    best_id = decision.get("best_plan_id")
    best_plan_data = next((item for item in evaluated_plans if item.get("plan_id") == best_id), None)
    successful_candidates = sum(1 for item in evaluated_plans if _has_valid_quality_metric(item))
    execution_stability = [_classify_execution_stability(item) for item in evaluated_plans]
    execution_stability_selected_five = execution_stability[: min(5, len(execution_stability))]
    first_try_stable_candidates = sum(1 for item in execution_stability if item.get("first_try_stable"))
    restart_recovered_candidates = sum(1 for item in execution_stability if item.get("needed_restart"))
    stable_execution_candidates = sum(1 for item in execution_stability if item.get("execution_stability_label") != "unstable")
    execution_stability_rate = (
        stable_execution_candidates / len(evaluated_plans) if evaluated_plans else None
    )
    first_try_stability_rate = (
        first_try_stable_candidates / len(evaluated_plans) if evaluated_plans else None
    )
    restart_penalized_stability_rate = (
        _mean([item.get("execution_stability_score") for item in execution_stability]) if execution_stability else None
    )
    selected_five_stability_rate = (
        _mean([item.get("execution_stability_score") for item in execution_stability_selected_five])
        if execution_stability_selected_five else None
    )
    num_dense_evaluations = sum(1 for item in evaluated_plans if item.get("dense_evaluation_attempted"))
    num_dense_successes = sum(1 for item in evaluated_plans if item.get("dense_evaluation_passed"))
    if evaluation_mode == "full" and use_coarse_grid:
        num_coarse_rejected = sum(
            1
            for item in evaluated_plans
            if item.get("coarse_precheck_attempted") and not item.get("dense_evaluation_attempted")
        )
        dense_eval_avoidance_rate = num_coarse_rejected / len(evaluated_plans) if evaluated_plans else None
        coarse_to_dense_success_rate = (
            num_dense_successes / num_dense_evaluations if num_dense_evaluations else None
        )
    elif evaluation_mode == "full":
        num_coarse_rejected = 0
        dense_eval_avoidance_rate = 0.0 if evaluated_plans else None
        coarse_to_dense_success_rate = (
            num_dense_successes / num_dense_evaluations if num_dense_evaluations else None
        )
    else:
        num_coarse_rejected = 0
        dense_eval_avoidance_rate = None
        coarse_to_dense_success_rate = None

    run_summary = {
        "problem_id": problem_id,
        "condition_name": condition_name,
        "include_planner_stability": include_planner_stability,
        "include_selector_stability": include_selector_stability,
        "shared_pde_spec": True,
        "shared_planner_output": True,
        "shared_formulation_runtime_s": shared_formulation_runtime_s,
        "use_coarse_grid": use_coarse_grid,
        "evaluation_mode": evaluation_mode,
        "method_candidates": method_candidates,
        "num_raw_generated_plans": len(raw_plans),
        "num_generated_plans": len(plans),
        "num_low_risk_generated_plans": num_low_risk_generated_plans,
        "num_evaluator_accept": num_evaluator_accept,
        "num_evaluator_accept_with_modification": num_evaluator_accept_with_modification,
        "num_evaluator_reject": num_evaluator_reject,
        "mean_plan_evaluator_score": _mean(evaluator_scores),
        "num_selected_plans": len(selected_plans),
        "num_selected_plans_for_stability": len(execution_stability_selected_five),
        "num_successful_candidate_plans": successful_candidates,
        "num_first_try_stable_candidates": first_try_stable_candidates,
        "num_restart_recovered_candidates": restart_recovered_candidates,
        "stability_rate": selected_five_stability_rate,
        "execution_stability_rate": execution_stability_rate,
        "first_try_stability_rate": first_try_stability_rate,
        "restart_penalized_stability_rate": restart_penalized_stability_rate,
        "selected_5_stability_rate": selected_five_stability_rate,
        "execution_stability_breakdown": execution_stability,
        "num_dense_evaluations": num_dense_evaluations,
        "num_coarse_rejected": num_coarse_rejected,
        "dense_eval_avoidance_rate": dense_eval_avoidance_rate,
        "coarse_to_dense_success_rate": coarse_to_dense_success_rate,
        "mean_total_coarse_attempts": _mean([item.get("total_coarse_attempts") for item in evaluated_plans]),
        "mean_total_dense_attempts": _mean([item.get("total_dense_attempts") for item in evaluated_plans]),
        "num_plan_timeouts": sum(1 for item in evaluated_plans if item.get("plan_timed_out")),
        "plan_timeout_s": plan_timeout_s,
        "mean_plan_wall_clock_runtime_s": _mean([item.get("plan_wall_clock_runtime_s") for item in evaluated_plans]),
        "mean_generated_plan_stability": _mean(generated_stability_scores),
        "mean_selected_plan_stability": _mean(selected_stability_scores),
        "low_risk_generated_plan_rate": (
            num_low_risk_generated_plans / len(stability_assessments)
            if stability_assessments else None
        ),
        "top_ranked_plan_stability": top_plan_stability,
        "best_plan_id": best_id,
        "best_metrics": (best_plan_data or {}).get("metrics"),
        "total_problem_runtime_s": time.time() - problem_t0,
        "out_dir": out_dir,
    }
    _save_json(run_summary, os.path.join(out_dir, "run_summary.json"))

    return {
        "pde_spec": pde_spec,
        "plans": plans,
        "scored": scored,
        "evaluated_plans": evaluated_plans,
        "decision": decision,
        "summary": run_summary,
        "out_dir": out_dir,
    }


def _run_problem_ablation_worker(result_queue: mp.Queue, kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put({"status": "success", "result": run_problem_ablation(**kwargs)})
    except Exception as exc:
        result_queue.put(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _run_problem_ablation_with_timeout(
    *,
    timeout_s: int,
    **kwargs: Any,
) -> dict[str, Any]:
    ctx = _mp_context()
    result_queue: mp.Queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_run_problem_ablation_worker, args=(result_queue, kwargs))
    proc.start()
    proc.join(timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise TimeoutError(f"problem/condition run exceeded {timeout_s} seconds")

    if result_queue.empty():
        raise RuntimeError(f"problem/condition worker exited with code {proc.exitcode} without returning a result")

    payload = result_queue.get()
    if payload.get("status") == "success":
        return payload["result"]
    raise RuntimeError(payload.get("error") or payload.get("traceback") or "problem/condition worker failed")


def _run_one_problem_rows(
    *,
    problem_index: int,
    num_problems: int,
    problem_id: str,
    args: argparse.Namespace,
    batch_dir: str,
    model_config: dict[str, str],
    shared_spec_dir: str,
    shared_planner_dir: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    print("\n" + "#" * 80)
    print(f"[Ablation] Shared formulation | problem {problem_index}/{num_problems}: {problem_id}")
    print("#" * 80)

    try:
        shared_context = _build_shared_problem_context(
            problem_id,
            problem_catalog=args.which,
            global_seed=args.seed,
            model_config=model_config,
            formulator_cache_root=args.formulator_cache_root,
        )
        shared_problem_dir = os.path.join(shared_spec_dir, _sanitize(problem_id))
        os.makedirs(shared_problem_dir, exist_ok=True)
        _save_json(shared_context["pde_spec"], os.path.join(shared_problem_dir, "pde_spec.json"))
        _save_json(shared_context["feature_info"], os.path.join(shared_problem_dir, "feature_info.json"))
        _save_json(
            {
                "problem_id": problem_id,
                "problem_catalog": args.which,
                "seed": args.seed,
                "model_config": model_config,
                "formulation_runtime_s": shared_context["formulation_runtime_s"],
                "formulation_source": shared_context["formulation_source"],
                "formulation_cache_path": shared_context["formulation_cache_path"],
                "formulator_failure_before_cache": shared_context["formulator_failure_before_cache"],
            },
            os.path.join(shared_problem_dir, "metadata.json"),
        )
    except Exception as e:
        print(f"[Ablation] Failed shared formulation: {problem_id} | {e}")
        return [
            {
                "problem_id": problem_id,
                "condition_name": condition_name,
                "status": "failed",
                "error": f"shared formulation failed: {e}",
            }
            for condition_name in args.conditions
        ]

    planner_contexts: dict[bool, dict[str, Any]] = {}
    required_planner_settings = sorted(
        {ABLATION_CONDITIONS[name]["planner_stability"] for name in args.conditions},
        reverse=True,
    )
    planner_failed = False
    for include_planner_stability in required_planner_settings:
        planner_label = "planner_stability_on" if include_planner_stability else "planner_stability_off"
        print(f"[Ablation] Shared planner output: {problem_id} | {planner_label}")
        try:
            planner_context = _build_shared_planning_context(
                shared_context["pde_spec"],
                include_planner_stability=include_planner_stability,
                num_plans=args.num_plans,
                model_config=model_config,
            )
            planner_contexts[include_planner_stability] = planner_context
            shared_planner_problem_dir = os.path.join(
                shared_planner_dir,
                _sanitize(problem_id),
                planner_label,
            )
            os.makedirs(shared_planner_problem_dir, exist_ok=True)
            _save_json(planner_context["raw_plans"], os.path.join(shared_planner_problem_dir, "plans_raw.json"))
            _save_json(
                planner_context.get("plan_time_adjustments", []),
                os.path.join(shared_planner_problem_dir, "plan_time_adjustments.json"),
            )
            _save_text(
                "Method candidates:\n"
                + "\n".join(f"- {m}" for m in planner_context["method_candidates"])
                + "\n\nRetrieved context:\n"
                + planner_context["rag_context"],
                os.path.join(shared_planner_problem_dir, "literature_context.txt"),
            )
            _save_json(
                {
                    "problem_id": problem_id,
                    "include_planner_stability": include_planner_stability,
                    "num_plans": args.num_plans,
                    "model": model_config["planner"],
                },
                os.path.join(shared_planner_problem_dir, "metadata.json"),
            )
        except Exception as e:
            planner_failed = True
            print(f"[Ablation] Failed shared planner output: {problem_id} | {planner_label} | {e}")
            for condition_name in args.conditions:
                if ABLATION_CONDITIONS[condition_name]["planner_stability"] == include_planner_stability:
                    rows.append(
                        {
                            "problem_id": problem_id,
                            "condition_name": condition_name,
                            "status": "failed",
                            "error": f"shared planner output failed: {e}",
                        }
                    )

    if planner_failed:
        return rows

    for condition_name in args.conditions:
        cfg = ABLATION_CONDITIONS[condition_name]
        if cfg["planner_stability"] not in planner_contexts:
            continue
        print("\n" + "-" * 80)
        print(f"[Ablation] {condition_name} | problem {problem_index}/{num_problems}: {problem_id}")
        print("-" * 80)
        try:
            result = _run_problem_ablation_with_timeout(
                timeout_s=args.condition_timeout_s,
                problem_id=problem_id,
                problem_catalog=args.which,
                condition_name=condition_name,
                include_planner_stability=cfg["planner_stability"],
                include_selector_stability=cfg["selector_stability"],
                use_coarse_grid=cfg["use_coarse_grid"],
                num_plans=args.num_plans,
                top_k=args.top_k,
                evaluation_mode=args.evaluation_mode,
                global_seed=args.seed,
                output_root=batch_dir,
                model_config=model_config,
                solver_timeout_s=args.solver_timeout_s,
                plan_timeout_s=args.plan_timeout_s,
                max_restart_rounds=args.max_restart_rounds,
                coarse_retries=args.coarse_retries,
                dense_retries=args.dense_retries,
                coarse_only_retries=args.coarse_only_retries,
                shared_pde_spec=shared_context["pde_spec"],
                shared_feature_info=shared_context["feature_info"],
                shared_planning_context=planner_contexts[cfg["planner_stability"]],
                shared_formulation_runtime_s=shared_context["formulation_runtime_s"],
            )
            row = {
                "problem_id": problem_id,
                "condition_name": condition_name,
                "status": "success",
                **result["summary"],
            }
        except Exception as e:
            row = {
                "problem_id": problem_id,
                "condition_name": condition_name,
                "status": "failed",
                "error": str(e),
                "condition_timeout_s": args.condition_timeout_s,
                "problem_timeout_s": args.problem_timeout_s,
            }
            print(f"[Ablation] Failed: {condition_name} | {problem_id} | {e}")
        rows.append(row)

    return rows


def _run_one_problem_worker(result_queue: mp.Queue, kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put({"status": "success", "rows": _run_one_problem_rows(**kwargs)})
    except Exception as exc:
        result_queue.put(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _run_one_problem_with_timeout(
    *,
    timeout_s: int,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    ctx = _mp_context()
    result_queue: mp.Queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_run_one_problem_worker, args=(result_queue, kwargs))
    proc.start()
    proc.join(timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise TimeoutError(f"full problem workflow exceeded {timeout_s} seconds")

    if result_queue.empty():
        raise RuntimeError(f"problem worker exited with code {proc.exitcode} without returning rows")

    payload = result_queue.get()
    if payload.get("status") == "success":
        return payload["rows"]
    raise RuntimeError(payload.get("error") or payload.get("traceback") or "problem worker failed")


def _aggregate_condition_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["condition_name"], []).append(row)

    aggregates = []
    for condition_name, items in grouped.items():
        successes = [item for item in items if item.get("status") == "success"]
        best_metrics = [item.get("best_metrics") or {} for item in successes]

        def _mean(values: list[float | int | None]) -> float | None:
            vals = [float(v) for v in values if v is not None]
            if not vals:
                return None
            return float(sum(vals) / len(vals))

        evaluation_modes = sorted(
            {
                item.get("evaluation_mode")
                for item in items
                if isinstance(item.get("evaluation_mode"), str) and item.get("evaluation_mode")
            }
        )
        evaluation_mode = evaluation_modes[0] if len(evaluation_modes) == 1 else None
        run_completion_rate = len(successes) / len(items) if items else 0.0
        mean_low_risk_generated_plan_rate = _mean([item.get("low_risk_generated_plan_rate") for item in successes])

        if evaluation_mode == "planning_only":
            stability_rate = _mean([item.get("stability_rate") for item in successes])
            if stability_rate is None:
                stability_rate = 0.0
            stability_definition = "Mean of each problem's average stability score across the selected 5 plans."
        else:
            stability_rate = _mean([item.get("stability_rate") for item in successes])
            if stability_rate is None:
                stability_rate = 0.0
            stability_definition = "Mean of each problem's average attempt/restart-based score across the selected 5 plans."

        aggregates.append(
            {
                "condition_name": condition_name,
                "evaluation_mode": evaluation_mode,
                "num_runs": len(items),
                "num_successes": len(successes),
                "stability_rate": stability_rate,
                "stability_definition": stability_definition,
                "run_completion_rate": run_completion_rate,
                "mean_low_risk_generated_plan_rate": mean_low_risk_generated_plan_rate,
                "mean_num_low_risk_generated_plans": _mean([item.get("num_low_risk_generated_plans") for item in successes]),
                "mean_plan_evaluator_score": _mean([item.get("mean_plan_evaluator_score") for item in successes]),
                "mean_num_evaluator_accept": _mean([item.get("num_evaluator_accept") for item in successes]),
                "mean_num_evaluator_accept_with_modification": _mean([item.get("num_evaluator_accept_with_modification") for item in successes]),
                "mean_num_evaluator_reject": _mean([item.get("num_evaluator_reject") for item in successes]),
                "mean_execution_stability_rate": _mean([item.get("execution_stability_rate") for item in successes]),
                "mean_first_try_stability_rate": _mean([item.get("first_try_stability_rate") for item in successes]),
                "mean_restart_penalized_stability_rate": _mean([item.get("restart_penalized_stability_rate") for item in successes]),
                "mean_num_first_try_stable_candidates": _mean([item.get("num_first_try_stable_candidates") for item in successes]),
                "mean_num_restart_recovered_candidates": _mean([item.get("num_restart_recovered_candidates") for item in successes]),
                "mean_num_successful_candidate_plans": _mean([item.get("num_successful_candidate_plans") for item in successes]),
                "mean_num_dense_evaluations": _mean([item.get("num_dense_evaluations") for item in successes]),
                "mean_num_coarse_rejected": _mean([item.get("num_coarse_rejected") for item in successes]),
                "mean_dense_eval_avoidance_rate": _mean([item.get("dense_eval_avoidance_rate") for item in successes]),
                "mean_coarse_to_dense_success_rate": _mean([item.get("coarse_to_dense_success_rate") for item in successes]),
                "mean_total_coarse_attempts": _mean([item.get("mean_total_coarse_attempts") for item in successes]),
                "mean_total_dense_attempts": _mean([item.get("mean_total_dense_attempts") for item in successes]),
                "mean_total_problem_runtime_s": _mean([item.get("total_problem_runtime_s") for item in successes]),
                "mean_runtime_s": _mean([m.get("runtime_s") for m in best_metrics]),
                "mean_l2_error": _mean([m.get("l2_error") for m in best_metrics]),
                "mean_residual_l2": _mean([m.get("residual_l2") for m in best_metrics]),
                "mean_relative_residual": _mean([m.get("relative_residual") for m in best_metrics]),
                "mean_num_attempts": _mean([m.get("num_attempts") for m in best_metrics]),
                "mean_restarts_used": _mean([m.get("restarts_used") for m in best_metrics]),
            }
        )
    return aggregates


def main() -> None:
    args = _parse_args()
    problem_ids = _resolve_problem_ids(args)
    if not problem_ids:
        raise ValueError("No problems selected for ablation study.")

    batch_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    batch_dir = os.path.join(args.output_root, f"ablation_{batch_timestamp}")
    os.makedirs(batch_dir, exist_ok=True)
    model_config = _build_model_config(args)

    _save_json(
        {
            "created_at": batch_timestamp,
            "problem_ids": problem_ids,
            "which": args.which,
            "conditions": args.conditions,
            "num_plans": args.num_plans,
            "top_k": args.top_k,
            "evaluation_mode": args.evaluation_mode,
            "solver_timeout_s": args.solver_timeout_s,
            "plan_timeout_s": args.plan_timeout_s,
            "condition_timeout_s": args.condition_timeout_s,
            "problem_timeout_s": args.problem_timeout_s,
            "max_restart_rounds": args.max_restart_rounds,
            "coarse_retries": args.coarse_retries,
            "dense_retries": args.dense_retries,
            "coarse_only_retries": args.coarse_only_retries,
            "seed": args.seed,
            "model_config": model_config,
            "shared_pde_spec_across_conditions": True,
            "shared_planner_output_by_planner_condition": True,
        },
        os.path.join(batch_dir, "ablation_metadata.json"),
    )

    rows: list[dict[str, Any]] = []
    shared_spec_dir = os.path.join(batch_dir, "shared_pde_specs")
    shared_planner_dir = os.path.join(batch_dir, "shared_planner_outputs")
    os.makedirs(shared_spec_dir, exist_ok=True)
    os.makedirs(shared_planner_dir, exist_ok=True)

    for idx, problem_id in enumerate(problem_ids, start=1):
        try:
            problem_rows = _run_one_problem_with_timeout(
                timeout_s=args.problem_timeout_s,
                problem_index=idx,
                num_problems=len(problem_ids),
                problem_id=problem_id,
                args=args,
                batch_dir=batch_dir,
                model_config=model_config,
                shared_spec_dir=shared_spec_dir,
                shared_planner_dir=shared_planner_dir,
            )
        except Exception as e:
            print(f"[Ablation] Failed full problem workflow: {problem_id} | {e}")
            problem_rows = [
                {
                    "problem_id": problem_id,
                    "condition_name": condition_name,
                    "status": "failed",
                    "error": str(e),
                    "problem_timeout_s": args.problem_timeout_s,
                }
                for condition_name in args.conditions
            ]

        rows.extend(problem_rows)
        aggregates = _aggregate_condition_results(rows)
        _save_json(rows, os.path.join(batch_dir, "ablation_results.json"))
        _save_json(aggregates, os.path.join(batch_dir, "ablation_aggregates.json"))
        _try_write_dataframe_csv(rows, os.path.join(batch_dir, "ablation_results.csv"))
        _try_write_dataframe_csv(aggregates, os.path.join(batch_dir, "ablation_aggregates.csv"))
        _generate_ablation_charts(aggregates, batch_dir)

    print("\n" + "=" * 80)
    print(f"[Ablation] Completed. Results saved in {batch_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
