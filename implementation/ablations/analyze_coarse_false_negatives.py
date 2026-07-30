import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


QUALITY_KEYS = ("l2_error", "relative_residual", "residual_l2")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _classify_success(item: dict[str, Any]) -> bool:
    if not item:
        return False
    if item.get("status") in {"timeout", "failed"}:
        return False
    if item.get("branch_level_timeout"):
        return False
    if item.get("dense_evaluation_attempted") is False:
        return False
    if item.get("dense_evaluation_passed") is False:
        return False
    return item.get("metrics") is not None


def _primary_quality(item: dict[str, Any]) -> tuple[str | None, float | None]:
    metrics = item.get("metrics") or {}
    for key in QUALITY_KEYS:
        value = metrics.get(key)
        if value is not None:
            try:
                return key, float(value)
            except (TypeError, ValueError):
                pass
    return None, None


def _best_success(evaluated: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = []
    for item in evaluated:
        if not _classify_success(item):
            continue
        metric_name, metric_value = _primary_quality(item)
        if metric_value is None:
            continue
        candidates.append((metric_value, metric_name, item))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][2]


def _is_coarse_rejected(item: dict[str, Any]) -> bool:
    return (
        item.get("coarse_precheck_attempted") is True
        and item.get("dense_evaluation_attempted") is False
        and not item.get("branch_level_timeout")
    )


def _analyze_problem(problem_dir: Path, quality_threshold: float) -> dict[str, Any] | None:
    coarse_path = problem_dir / "evaluated_plans_coarse_to_dense.json"
    direct_path = problem_dir / "evaluated_plans_direct_dense.json"
    if not coarse_path.exists() or not direct_path.exists():
        return None

    coarse = _load_json(coarse_path)
    direct = _load_json(direct_path)
    direct_by_id = {item.get("plan_id"): item for item in direct}
    coarse_by_id = {item.get("plan_id"): item for item in coarse}

    problem_id = problem_dir.name.removeprefix("run_")
    coarse_rejected_ids = []
    false_negative_ids = []
    quality_false_negative_ids = []
    quality_false_negative_metrics = []

    for plan_id, coarse_item in coarse_by_id.items():
        if not _is_coarse_rejected(coarse_item):
            continue
        coarse_rejected_ids.append(plan_id)
        direct_item = direct_by_id.get(plan_id, {})
        if _classify_success(direct_item):
            false_negative_ids.append(plan_id)
            metric_name, metric_value = _primary_quality(direct_item)
            if metric_value is not None and metric_value <= quality_threshold:
                quality_false_negative_ids.append(plan_id)
                quality_false_negative_metrics.append(f"{plan_id}:{metric_name}={metric_value:.6g}")

    coarse_best = _best_success(coarse)
    direct_best = _best_success(direct)
    coarse_best_name, coarse_best_value = _primary_quality(coarse_best or {})
    direct_best_name, direct_best_value = _primary_quality(direct_best or {})
    direct_best_id = (direct_best or {}).get("plan_id")

    return {
        "problem_id": problem_id,
        "num_plans": len(direct),
        "num_coarse_rejected_before_dense": len(coarse_rejected_ids),
        "num_coarse_rejected_but_direct_success": len(false_negative_ids),
        "num_quality_false_negative": len(quality_false_negative_ids),
        "quality_threshold": quality_threshold,
        "direct_best_plan_id": direct_best_id,
        "direct_best_metric_name": direct_best_name,
        "direct_best_metric_value": direct_best_value,
        "direct_best_was_coarse_rejected": direct_best_id in coarse_rejected_ids if direct_best_id else False,
        "coarse_best_plan_id": (coarse_best or {}).get("plan_id"),
        "coarse_best_metric_name": coarse_best_name,
        "coarse_best_metric_value": coarse_best_value,
        "coarse_minus_direct_best_metric": (
            coarse_best_value - direct_best_value
            if coarse_best_value is not None and direct_best_value is not None and coarse_best_name == direct_best_name
            else None
        ),
        "coarse_rejected_plan_ids": ";".join(str(x) for x in coarse_rejected_ids),
        "false_negative_plan_ids": ";".join(str(x) for x in false_negative_ids),
        "quality_false_negative_plan_ids": ";".join(str(x) for x in quality_false_negative_ids),
        "quality_false_negative_metrics": ";".join(quality_false_negative_metrics),
        "problem_dir": str(problem_dir),
    }


def _find_problem_dirs(roots: list[str]) -> list[Path]:
    problem_dirs: list[Path] = []
    for root in roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for coarse_path in root_path.rglob("evaluated_plans_coarse_to_dense.json"):
            problem_dirs.append(coarse_path.parent)
    return sorted(set(problem_dirs))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose whether coarse-to-fine screening rejects plans that direct dense execution can solve."
    )
    parser.add_argument("roots", nargs="+", help="Coarse-to-fine result root directories to analyze.")
    parser.add_argument("--quality-threshold", type=float, default=1e-2)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    rows = []
    for problem_dir in _find_problem_dirs(args.roots):
        row = _analyze_problem(problem_dir, args.quality_threshold)
        if row is not None:
            rows.append(row)

    rows.sort(key=lambda r: r["problem_id"])
    total_plans = sum(row["num_plans"] for row in rows)
    total_rejected = sum(row["num_coarse_rejected_before_dense"] for row in rows)
    total_false_negative = sum(row["num_coarse_rejected_but_direct_success"] for row in rows)
    total_quality_false_negative = sum(row["num_quality_false_negative"] for row in rows)
    direct_best_rejected = sum(1 for row in rows if row["direct_best_was_coarse_rejected"])

    summary = {
        "num_problems": len(rows),
        "num_plans": total_plans,
        "num_coarse_rejected_before_dense": total_rejected,
        "num_coarse_rejected_but_direct_success": total_false_negative,
        "num_quality_false_negative": total_quality_false_negative,
        "num_problems_where_direct_best_was_coarse_rejected": direct_best_rejected,
        "quality_threshold": args.quality_threshold,
    }

    print(json.dumps(summary, indent=2))
    for row in rows:
        if row["num_coarse_rejected_but_direct_success"] or row["direct_best_was_coarse_rejected"]:
            print(
                f"{row['problem_id']}: rejected={row['num_coarse_rejected_before_dense']}, "
                f"rejected_but_direct_success={row['num_coarse_rejected_but_direct_success']}, "
                f"quality_false_negative={row['num_quality_false_negative']}, "
                f"direct_best={row['direct_best_plan_id']} "
                f"{row['direct_best_metric_name']}={row['direct_best_metric_value']}, "
                f"direct_best_rejected={row['direct_best_was_coarse_rejected']}"
            )

    if args.output_csv:
        output_csv = Path(args.output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)

    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "problems": rows}, f, indent=2)


if __name__ == "__main__":
    main()
