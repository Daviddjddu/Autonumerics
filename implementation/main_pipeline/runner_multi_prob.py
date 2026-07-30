import argparse
import datetime
import json
import os
from typing import Any

from problem_lists_0125 import filter_problems, get_problem_by_id, list_problem_ids
from runner_single_prob import run_problem
from llm_utils import format_api_cost_report, get_api_cost_report


def _save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _build_model_config(args: argparse.Namespace) -> dict[str, str]:
    model_all = args.model_all or os.getenv("LLM_MODEL", "")
    return {
        "formulator": args.model_formulator or os.getenv("LLM_MODEL_FORMULATOR", model_all),
        "planner": args.model_planner or os.getenv("LLM_MODEL_PLANNER", model_all),
        "selector": args.model_selector or os.getenv("LLM_MODEL_SELECTOR", model_all),
        "coder": args.model_coder or os.getenv("LLM_MODEL_CODER", model_all),
        "critic": args.model_critic or os.getenv("LLM_MODEL_CRITIC", model_all),
        "reasoner": args.model_reasoner or os.getenv("LLM_MODEL_REASONER", model_all),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the PDE pipeline over multiple benchmark problems."
    )
    parser.add_argument(
        "--problem-ids",
        nargs="+",
        default=None,
        help="Explicit list of problem IDs to run.",
    )
    parser.add_argument(
        "--which",
        default="analytic",
        choices=["analytic", "original24", "original_24", "benchmark200", "benchmark_200", "all200", "codepde_data_derived_5", "codepde_data_derived", "data_derived_5", "codepde_pdebench_5", "codepde5", "codepde", "common", "1d3d", "high", "4d8d", "harder", "hard"],
        help="Problem library to draw from when --problem-ids is not provided. Defaults to ANALYTIC_PDES_20.",
    )
    parser.add_argument("--family", default=None, help="Optional family filter.")
    parser.add_argument("--dimension", type=int, default=None, help="Optional dimension filter.")
    parser.add_argument(
        "--time-dependent",
        type=int,
        choices=[0, 1],
        default=None,
        help="Optional time dependence filter: 1=true, 0=false.",
    )
    parser.add_argument("--order", type=int, default=None, help="Optional PDE order filter.")
    parser.add_argument(
        "--max-problems",
        type=int,
        default=None,
        help="Run only the first N selected problems.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Base random seed passed to each single-problem run.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs_batch",
        help="Root directory for batch outputs.",
    )
    parser.add_argument("--model-all", default=None, help="Use one model for all LLM stages.")
    parser.add_argument("--model-formulator", default=None, help="Model for formulator stage.")
    parser.add_argument("--model-planner", default=None, help="Model for planner stage.")
    parser.add_argument("--model-selector", default=None, help="Model for selector stage.")
    parser.add_argument("--model-coder", default=None, help="Model for coder stage.")
    parser.add_argument("--model-critic", default=None, help="Model for critic stage.")
    parser.add_argument("--model-reasoner", default=None, help="Model for final reasoning stage.")
    return parser.parse_args()


def _resolve_problem_ids(args: argparse.Namespace) -> list[str]:
    if args.problem_ids:
        return args.problem_ids

    if any(v is not None for v in (args.family, args.dimension, args.time_dependent, args.order)):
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


def _merge_api_cost_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    for report in reports:
        calls.extend(report.get("calls", []) or [])

    totals = {
        "requests": len(calls),
        "input_tokens": sum(int(call.get("input_tokens", 0) or 0) for call in calls),
        "cached_input_tokens": sum(int(call.get("cached_input_tokens", 0) or 0) for call in calls),
        "cache_write_tokens": sum(int(call.get("cache_write_tokens", 0) or 0) for call in calls),
        "output_tokens": sum(int(call.get("output_tokens", 0) or 0) for call in calls),
        "total_tokens": sum(int(call.get("total_tokens", 0) or 0) for call in calls),
        "estimated_cost_usd": sum(float(call.get("estimated_cost_usd") or 0.0) for call in calls),
        "unestimated_requests": sum(1 for call in calls if call.get("estimated_cost_usd") is None),
    }

    by_model: dict[str, dict[str, Any]] = {}
    for call in calls:
        key = f"{call.get('provider')}:{call.get('model')}"
        item = by_model.setdefault(
            key,
            {
                "provider": call.get("provider"),
                "model": call.get("model"),
                "requests": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "unestimated_requests": 0,
                "pricing_key": call.get("pricing_key"),
            },
        )
        item["requests"] += 1
        item["input_tokens"] += int(call.get("input_tokens", 0) or 0)
        item["cached_input_tokens"] += int(call.get("cached_input_tokens", 0) or 0)
        item["cache_write_tokens"] += int(call.get("cache_write_tokens", 0) or 0)
        item["output_tokens"] += int(call.get("output_tokens", 0) or 0)
        item["total_tokens"] += int(call.get("total_tokens", 0) or 0)
        if call.get("estimated_cost_usd") is None:
            item["unestimated_requests"] += 1
        else:
            item["estimated_cost_usd"] += float(call.get("estimated_cost_usd") or 0.0)

    return {
        "pricing_snapshot_date": reports[-1].get("pricing_snapshot_date") if reports else None,
        "pricing_note": reports[-1].get("pricing_note") if reports else None,
        "totals": totals,
        "by_model": sorted(by_model.values(), key=lambda item: item["estimated_cost_usd"], reverse=True),
        "calls": calls,
    }


def main() -> None:
    args = _parse_args()
    problem_ids = _resolve_problem_ids(args)
    if not problem_ids:
        raise ValueError("No problems selected for batch run.")

    batch_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    batch_dir = os.path.join(args.output_root, f"batch_{batch_timestamp}")
    os.makedirs(batch_dir, exist_ok=True)
    model_config = _build_model_config(args)

    _save_json(
        {
            "created_at": batch_timestamp,
            "problem_ids": problem_ids,
            "seed": args.seed,
            "which": args.which,
            "family": args.family,
            "dimension": args.dimension,
            "time_dependent": args.time_dependent,
            "order": args.order,
            "max_problems": args.max_problems,
            "model_config": model_config,
        },
        os.path.join(batch_dir, "batch_metadata.json"),
    )

    summaries: list[dict[str, Any]] = []
    api_cost_reports: list[dict[str, Any]] = []
    total = len(problem_ids)

    for idx, problem_id in enumerate(problem_ids, start=1):
        print("\n" + "#" * 80)
        print(f"[Batch] Problem {idx}/{total}: {problem_id}")
        print("#" * 80)

        try:
            result = run_problem(
                problem_id,
                problem_catalog=args.which,
                global_seed=args.seed,
                output_root=batch_dir,
                model_config=model_config,
            )
            api_cost_report = result.get("api_cost_report", {}) or {}
            api_cost_reports.append(api_cost_report)
            api_totals = api_cost_report.get("totals", {}) or {}
            problem = get_problem_by_id(problem_id, which=args.which)
            decision = result.get("decision", {}) or {}
            best_plan_id = decision.get("best_plan_id")
            best_plan_data = next(
                (item for item in (result.get("evaluated_plans", []) or []) if item.get("plan_id") == best_plan_id),
                None,
            )
            metrics = (best_plan_data or {}).get("metrics", {}) or {}

            summaries.append(
                {
                    "problem_id": problem_id,
                    "status": "success",
                    "family": problem.get("family"),
                    "dimension": problem.get("dimension"),
                    "best_plan_id": best_plan_id,
                    "runtime_s": metrics.get("runtime_s"),
                    "l2_error": metrics.get("l2_error"),
                    "residual_l2": metrics.get("residual_l2"),
                    "relative_residual": metrics.get("relative_residual"),
                    "out_dir": result.get("out_dir"),
                    "final_report_path": os.path.join(result.get("out_dir"), "final_report.txt"),
                    "literature_context_path": os.path.join(result.get("out_dir"), "literature_context.txt"),
                    "plan_evaluations_path": os.path.join(result.get("out_dir"), "plan_evaluations.json"),
                    "stability_assessment_path": os.path.join(result.get("out_dir"), "plan_stability_assessment.json"),
                    "run_manifest_path": os.path.join(result.get("out_dir"), "run_manifest.json"),
                    "stage_times_path": os.path.join(result.get("out_dir"), "stage_times.json"),
                    "api_cost_report_path": os.path.join(result.get("out_dir"), "api_cost_report.json"),
                    "api_requests": api_totals.get("requests"),
                    "api_total_tokens": api_totals.get("total_tokens"),
                    "api_estimated_cost_usd": api_totals.get("estimated_cost_usd"),
                    "api_unestimated_requests": api_totals.get("unestimated_requests"),
                }
            )
        except Exception as e:
            api_cost_report = get_api_cost_report()
            api_cost_reports.append(api_cost_report)
            api_totals = api_cost_report.get("totals", {}) or {}
            summaries.append(
                {
                    "problem_id": problem_id,
                    "status": "failed",
                    "error": str(e),
                    "api_requests": api_totals.get("requests"),
                    "api_total_tokens": api_totals.get("total_tokens"),
                    "api_estimated_cost_usd": api_totals.get("estimated_cost_usd"),
                    "api_unestimated_requests": api_totals.get("unestimated_requests"),
                }
            )
            print(f"[Batch] Failed on {problem_id}: {e}")

        _save_json(summaries, os.path.join(batch_dir, "batch_summary.json"))
        _save_json(_merge_api_cost_reports(api_cost_reports), os.path.join(batch_dir, "batch_api_cost_report.json"))

    success_count = sum(1 for item in summaries if item.get("status") == "success")
    batch_api_cost_report = _merge_api_cost_reports(api_cost_reports)
    print("\n" + "=" * 80)
    print(f"[Batch] Completed {success_count}/{total} problems successfully.")
    print(f"[Batch] Summary saved to {os.path.join(batch_dir, 'batch_summary.json')}")
    print(format_api_cost_report(batch_api_cost_report, prefix="[Batch API Cost]"))
    print("=" * 80)


if __name__ == "__main__":
    main()
