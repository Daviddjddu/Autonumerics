"""Read-only comparison of frozen oracle-best and blind evaluator selections."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(item: dict[str, Any]) -> tuple[str | None, float | None]:
    """Read the frozen evaluator's reported primary metric without redefining it."""

    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
    for name in ("l2_error", "implicit_residual", "residual_l2", "relative_residual"):
        value = metrics.get(name)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return name, float(value)
    return None, None


def _decision_path(problem_root: Path, scope: str) -> Path:
    if scope in {"direct_dense", "coarse_to_dense"}:
        path = problem_root / f"final_decision_{scope}.json"
        if path.is_file():
            return path
    return problem_root / "final_decision.json"


def _selection_paths(blind_results_root: Path, mode: str | None, experiment_label: str | None) -> list[Path]:
    paths = sorted(blind_results_root.glob("**/blind_selection.json"))
    result: list[Path] = []
    for path in paths:
        data = _read_json(path)
        if mode is not None and data.get("mode") != mode:
            continue
        if experiment_label is not None and data.get("experiment_label") != experiment_label:
            continue
        result.append(path)
    if not result:
        raise ValueError("No matching blind selections found")
    return result


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def compare(
    *,
    existing_results_root: Path,
    blind_results_root: Path,
    private_root: Path,
    output_root: Path,
    mode: str | None = None,
    experiment_label: str | None = None,
    comparison_label: str = "comparison",
) -> Path:
    """Compare selections without modifying either evaluator's output.

    ``oracle_best`` means the candidate chosen by the frozen original evaluator
    under that evaluator's own stored metric. It is intentionally not redefined
    as an L2-only minimum by this downstream utility.
    """

    source_roots = {existing_results_root.resolve(), blind_results_root.resolve(), private_root.resolve()}
    if output_root.resolve() in source_roots:
        raise ValueError("Comparison output root must be separate from both evaluator roots and the private root")
    destination = output_root / comparison_label
    if destination.exists():
        raise FileExistsError(f"Comparison label already exists: {destination}")
    destination.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    try:
        for selection_path in _selection_paths(blind_results_root, mode, experiment_label):
            blind = _read_json(selection_path)
            problem_id = blind["problem_id"]
            scope = blind.get("candidate_pool_scope", "main")
            mode_name = blind["mode"]
            label = blind.get("experiment_label")
            problem_root = existing_results_root / problem_id
            decision = _read_json(_decision_path(problem_root, scope))
            evaluated_name = f"evaluated_plans_{scope}.json" if scope in {"direct_dense", "coarse_to_dense"} else "evaluated_plans.json"
            evaluated = _read_json(problem_root / evaluated_name)
            if not isinstance(evaluated, list):
                raise ValueError(f"Expected candidate list for {problem_id} ({scope})")
            by_plan = {item.get("plan_id"): item for item in evaluated if isinstance(item.get("plan_id"), str)}

            alias_path = private_root / mode_name / str(label) / str(scope) / "alias_maps" / f"{problem_id}.json"
            alias_map = _read_json(alias_path)["alias_to_original_candidate_id"]
            selected_alias = blind["selected_candidate_id"]
            blind_plan_id = None if selected_alias is None else alias_map.get(selected_alias)
            oracle_best_plan_id = decision.get("best_plan_id")
            blind_metric_name, blind_metric_value = _metric(by_plan.get(blind_plan_id, {})) if blind_plan_id else (None, None)
            oracle_metric_name, oracle_metric_value = _metric(by_plan.get(oracle_best_plan_id, {})) if oracle_best_plan_id else (None, None)
            metric_ratio = None
            if (
                blind_metric_name == oracle_metric_name
                and blind_metric_value is not None
                and oracle_metric_value is not None
                and oracle_metric_value > 0
            ):
                metric_ratio = blind_metric_value / oracle_metric_value
            rows.append(
                {
                    "problem_id": problem_id,
                    "candidate_pool_scope": scope,
                    "blind_evaluator_mode": mode_name,
                    "experiment_label": label,
                    "blind_status": "abstained" if blind["abstain"] else "selected",
                    "blind_selected_plan_id": blind_plan_id,
                    "oracle_best_plan_id": oracle_best_plan_id,
                    "blind_matches_oracle_best": blind_plan_id == oracle_best_plan_id if blind_plan_id else False,
                    "blind_selected_metric_name": blind_metric_name,
                    "blind_selected_metric_value": blind_metric_value,
                    "oracle_best_metric_name": oracle_metric_name,
                    "oracle_best_metric_value": oracle_metric_value,
                    "blind_to_oracle_metric_ratio": metric_ratio,
                }
            )
        fields = list(rows[0])
        table_path = destination / "per_problem_comparison.csv"
        with table_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        counts = Counter(row["blind_status"] for row in rows)
        selected = [row for row in rows if row["blind_status"] == "selected"]
        summary = {
            "comparison_definition": "oracle_best is the frozen original evaluator selection under its stored metric; top-1 agreement treats blind abstentions as non-matches and reports them separately",
            "candidate_pool_count": len(rows),
            "blind_selected_count": len(selected),
            "blind_abstained_count": counts["abstained"],
            "oracle_best_top1_agreement_count": sum(bool(row["blind_matches_oracle_best"]) for row in rows),
            "oracle_best_top1_agreement_rate_all_pools": sum(bool(row["blind_matches_oracle_best"]) for row in rows) / len(rows),
            "oracle_best_top1_agreement_rate_among_blind_selected": (
                sum(bool(row["blind_matches_oracle_best"]) for row in selected) / len(selected) if selected else None
            ),
            "metric_available_for_both_count": sum(row["blind_to_oracle_metric_ratio"] is not None for row in selected),
        }
        _write_json_exclusive(destination / "comparison_summary.json", summary)
    except Exception:
        # The comparison output is new sidecar data. Remove only the empty or
        # partially-created destination; frozen sources are never touched.
        for child in destination.iterdir():
            child.unlink()
        destination.rmdir()
        raise
    return table_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only comparison of frozen oracle-best and blind selections.")
    parser.add_argument("--existing-results-root", type=Path, required=True)
    parser.add_argument("--blind-results-root", type=Path, default=Path("blind_evaluator_outputs"))
    parser.add_argument("--private-root", type=Path, default=Path("blind_evaluator_private"))
    parser.add_argument("--output-root", type=Path, default=Path("blind_evaluator_comparison"))
    parser.add_argument("--mode")
    parser.add_argument("--experiment-label")
    parser.add_argument("--comparison-label", required=True)
    args = parser.parse_args()
    print(compare(**vars(args)))


if __name__ == "__main__":
    main()
