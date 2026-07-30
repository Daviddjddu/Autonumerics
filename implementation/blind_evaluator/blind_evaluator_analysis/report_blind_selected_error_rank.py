"""Read-only post-hoc error-rank reporting for Blind Evaluator selections.

This utility is deliberately downstream of the Blind Evaluator. It maps a
blind alias back to its frozen candidate only after the selection is complete,
then reports that candidate's frozen evaluator metric and rank among candidates
with the same metric in the same frozen pool. It never writes to either source.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


METRIC_PRIORITY = ("l2_error", "implicit_residual", "residual_l2", "relative_residual")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(item: dict[str, Any]) -> tuple[str | None, float | None]:
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
    for name in METRIC_PRIORITY:
        value = metrics.get(name)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return name, float(value)
    return None, None


def _selection_paths(blind_results_root: Path, mode: str | None, experiment_label: str | None) -> list[Path]:
    paths: list[Path] = []
    for path in sorted(blind_results_root.glob("**/blind_selection.json")):
        selection = _read_json(path)
        if mode is not None and selection.get("mode") != mode:
            continue
        if experiment_label is not None and selection.get("experiment_label") != experiment_label:
            continue
        paths.append(path)
    if not paths:
        raise ValueError("No matching blind selections found")
    return paths


def _evaluated_path(problem_root: Path, scope: str) -> Path:
    if scope in {"direct_dense", "coarse_to_dense"}:
        return problem_root / f"evaluated_plans_{scope}.json"
    return problem_root / "evaluated_plans.json"


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def report(
    *,
    existing_results_root: Path,
    blind_results_root: Path,
    private_root: Path,
    output_root: Path,
    mode: str | None = None,
    experiment_label: str | None = None,
    report_label: str = "blind_selected_error_rank",
) -> Path:
    """Write a separate report of selected-candidate frozen metric ranks."""

    source_roots = {existing_results_root.resolve(), blind_results_root.resolve(), private_root.resolve()}
    if output_root.resolve() in source_roots:
        raise ValueError("Report output root must be separate from frozen and Blind Evaluator inputs")
    destination = output_root / report_label
    if destination.exists():
        raise FileExistsError(f"Report label already exists: {destination}")
    destination.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    try:
        for selection_path in _selection_paths(blind_results_root, mode, experiment_label):
            selection = _read_json(selection_path)
            problem_id = str(selection["problem_id"])
            scope = str(selection.get("candidate_pool_scope", "main"))
            mode_name = str(selection["mode"])
            label = str(selection["experiment_label"])
            row: dict[str, object] = {
                "problem_id": problem_id,
                "candidate_pool_scope": scope,
                "blind_evaluator_mode": mode_name,
                "experiment_label": label,
                "blind_status": "abstained" if selection.get("abstain") else "selected",
                "blind_selected_plan_id": None,
                "frozen_error_metric": None,
                "blind_selected_error": None,
                "error_rank_ascending": None,
                "comparable_numeric_candidate_count": 0,
                "tied_candidate_count": 0,
                "missing_or_other_metric_candidate_count": 0,
                "rank_status": None,
            }
            if selection.get("abstain"):
                row["rank_status"] = "blind_abstained"
                rows.append(row)
                continue

            alias_path = private_root / mode_name / label / scope / "alias_maps" / f"{problem_id}.json"
            aliases = _read_json(alias_path)["alias_to_original_candidate_id"]
            selected_alias = selection.get("selected_candidate_id")
            selected_plan_id = aliases.get(selected_alias)
            if not isinstance(selected_plan_id, str):
                raise ValueError(f"Blind selected alias is missing from private alias map: {problem_id}")
            row["blind_selected_plan_id"] = selected_plan_id

            evaluated = _read_json(_evaluated_path(existing_results_root / problem_id, scope))
            if not isinstance(evaluated, list):
                raise ValueError(f"Expected evaluated candidate list for {problem_id} ({scope})")
            selected = next((item for item in evaluated if item.get("plan_id") == selected_plan_id), None)
            if not isinstance(selected, dict):
                raise ValueError(f"Selected plan is absent from frozen candidate pool: {problem_id}")
            metric_name, selected_error = _metric(selected)
            row["frozen_error_metric"] = metric_name
            row["blind_selected_error"] = selected_error
            if metric_name is None or selected_error is None:
                row["rank_status"] = "selected_metric_unavailable"
                rows.append(row)
                continue

            comparable: list[float] = []
            other_or_missing = 0
            for candidate in evaluated:
                candidate_metric, candidate_error = _metric(candidate)
                if candidate_metric == metric_name and candidate_error is not None:
                    comparable.append(candidate_error)
                else:
                    other_or_missing += 1
            if not comparable:
                raise ValueError(f"No comparable frozen metrics for selected plan: {problem_id}")
            row["error_rank_ascending"] = 1 + sum(value < selected_error for value in comparable)
            row["comparable_numeric_candidate_count"] = len(comparable)
            row["tied_candidate_count"] = sum(value == selected_error for value in comparable)
            row["missing_or_other_metric_candidate_count"] = other_or_missing
            row["rank_status"] = "ranked"
            rows.append(row)

        fields = list(rows[0])
        table_path = destination / "blind_selected_error_rank.csv"
        with table_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        status_counts = Counter(str(row["rank_status"]) for row in rows)
        _write_json_exclusive(
            destination / "blind_selected_error_rank_summary.json",
            {
                "definition": (
                    "After a Blind Evaluator selection is frozen, map its alias through the private alias map and rank "
                    "the selected candidate's frozen evaluator metric among only candidates in the same frozen pool with "
                    "the same numeric metric. Rank 1 is the smallest value; tied values share the smallest applicable rank."
                ),
                "metric_priority": list(METRIC_PRIORITY),
                "row_count": len(rows),
                "status_counts": dict(status_counts),
            },
        )
    except Exception:
        for child in destination.iterdir():
            child.unlink()
        destination.rmdir()
        raise
    return table_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Report frozen error and within-pool rank for Blind Evaluator selections.")
    parser.add_argument("--existing-results-root", type=Path, required=True)
    parser.add_argument("--blind-results-root", type=Path, default=Path("blind_evaluator_outputs"))
    parser.add_argument("--private-root", type=Path, default=Path("blind_evaluator_private"))
    parser.add_argument("--output-root", type=Path, default=Path("blind_evaluator_comparison"))
    parser.add_argument("--mode")
    parser.add_argument("--experiment-label")
    parser.add_argument("--report-label", required=True)
    args = parser.parse_args()
    print(report(**vars(args)))


if __name__ == "__main__":
    main()
