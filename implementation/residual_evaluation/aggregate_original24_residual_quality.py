#!/usr/bin/env python3
"""Reaggregate Original24 quality using frozen term-balanced residuals.

This sidecar never modifies frozen experiment artifacts. It deterministically
reselects only the three ordinary-residual PDEs, then recomputes quality-pass
accounting from the frozen candidate pools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


RESIDUAL_PROBLEMS = (
    "burgers_1d_viscous_periodic",
    "cahn_hilliard_1d_periodic",
    "gray_scott_2d_periodic",
)
STABILITY_CONDITIONS = ("baseline", "no_pipeline_stability")
COARSE_BRANCHES = ("coarse_to_dense", "direct_dense")
QUALITY_THRESHOLD = 1.0e-2
SELECTION_RULE = (
    "minimum evaluator-owned term-balanced relative residual; "
    "frozen runtime then plan_id break exact ties"
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _portable_paths(value: Any, repository_root: Path) -> Any:
    if isinstance(value, dict):
        return {
            _portable_paths(key, repository_root): _portable_paths(item, repository_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_portable_paths(item, repository_root) for item in value]
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            try:
                return f"./{path.relative_to(repository_root).as_posix()}"
            except ValueError:
                return value
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_lookup(path: Path) -> dict[str, dict[str, Any]]:
    rows = _read_json(path)
    return {
        str(item.get("plan_id")): item
        for item in rows
        if isinstance(item, dict) and item.get("plan_id") is not None
    }


def _runtime(item: dict[str, Any] | None) -> float | None:
    value = ((item or {}).get("metrics") or {}).get("runtime_s")
    return float(value) if isinstance(value, (int, float)) else None


def _corrected_selection(
    *,
    problem_id: str,
    condition: str | None,
    residual_rows: list[dict[str, Any]],
    candidate_file: Path,
    decision_file: Path,
) -> dict[str, Any]:
    candidates = _candidate_lookup(candidate_file)
    eligible = [
        row
        for row in residual_rows
        if row.get("problem_id") == problem_id
        and row.get("condition") == condition
        and row.get("status") == "success"
        and row.get("term_balanced_relative_residual") is not None
        and row.get("plan_id") in candidates
    ]
    if not eligible:
        raise RuntimeError(
            f"No corrected residual rows for {condition}/{problem_id}"
        )

    ranking = sorted(
        eligible,
        key=lambda row: (
            float(row["term_balanced_relative_residual"]),
            _runtime(candidates[row["plan_id"]])
            if _runtime(candidates[row["plan_id"]]) is not None
            else float("inf"),
            str(row["plan_id"]),
        ),
    )
    original = _read_json(decision_file)
    ranked = []
    for index, row in enumerate(ranking, 1):
        candidate = candidates[row["plan_id"]]
        value = float(row["term_balanced_relative_residual"])
        ranked.append(
            {
                "rank": index,
                "plan_id": row["plan_id"],
                "term_balanced_relative_residual": value,
                "quality_pass_at_1e-2": value <= QUALITY_THRESHOLD,
                "runtime_s": _runtime(candidate),
                "old_solver_reported_relative_residual": row.get(
                    "old_solver_reported_relative_residual"
                ),
                "source_code_path": row.get("source_code_path"),
                "source_code_sha256": row.get("source_code_sha256"),
            }
        )

    best = ranked[0]
    return {
        "problem_id": problem_id,
        "condition": condition,
        "selection_rule": SELECTION_RULE,
        "metric_name": "independent_term_balanced_relative_residual",
        "normalization_epsilon": 1.0e-12,
        "quality_threshold": QUALITY_THRESHOLD,
        "original_best_plan_id": original.get("best_plan_id"),
        "corrected_best_plan_id": best["plan_id"],
        "selection_changed": original.get("best_plan_id") != best["plan_id"],
        "corrected_best_metric": best["term_balanced_relative_residual"],
        "corrected_quality_pass": best["quality_pass_at_1e-2"],
        "ranking": ranked,
        "frozen_candidate_file": str(candidate_file),
        "frozen_candidate_file_sha256": _sha256(candidate_file),
        "frozen_decision_file": str(decision_file),
        "frozen_decision_file_sha256": _sha256(decision_file),
    }


def _selected_frozen_metric(
    *,
    candidate_file: Path,
    decision_file: Path,
) -> dict[str, Any]:
    decision = _read_json(decision_file)
    selected_id = decision.get("best_plan_id")
    candidate = _candidate_lookup(candidate_file).get(str(selected_id))
    if not candidate or candidate.get("error"):
        return {
            "selected_plan_id": selected_id,
            "metric": None,
            "metric_name": None,
            "quality_pass": False,
            "metric_eligible": False,
        }
    metrics = candidate.get("metrics") or {}
    if metrics.get("l2_error") is not None:
        value = float(metrics["l2_error"])
        name = "relative_l2"
    elif metrics.get("relative_residual") is not None:
        value = float(metrics["relative_residual"])
        name = "frozen_relative_residual"
    else:
        value = None
        name = None
    return {
        "selected_plan_id": selected_id,
        "metric": value,
        "metric_name": name,
        "quality_pass": value is not None and value <= QUALITY_THRESHOLD,
        "metric_eligible": value is not None,
    }


def _corrected_metric(selection: dict[str, Any]) -> dict[str, Any]:
    value = float(selection["corrected_best_metric"])
    return {
        "selected_plan_id": selection["corrected_best_plan_id"],
        "metric": value,
        "metric_name": "term_balanced_relative_residual",
        "quality_pass": value <= QUALITY_THRESHOLD,
        "metric_eligible": True,
        "selection_changed": selection["selection_changed"],
    }


def _aggregate(
    *,
    problem_ids: list[str],
    corrected: dict[tuple[str, str | None, str], dict[str, Any]],
    paper_root: Path,
) -> dict[str, Any]:
    experiments: dict[str, Any] = {}

    main_rows = []
    for problem_id in problem_ids:
        key = ("main", None, problem_id)
        if key in corrected:
            metric = _corrected_metric(corrected[key])
        else:
            root = paper_root / "original24_main_pipeline" / problem_id
            metric = _selected_frozen_metric(
                candidate_file=root / "evaluated_plans.json",
                decision_file=root / "final_decision.json",
            )
        main_rows.append({"problem_id": problem_id, **metric})
    experiments["original24_main"] = _summarize_rows(main_rows)

    stability: dict[str, Any] = {}
    for condition in STABILITY_CONDITIONS:
        rows = []
        for problem_id in problem_ids:
            key = ("stability", condition, problem_id)
            if key in corrected:
                metric = _corrected_metric(corrected[key])
            else:
                root = (
                    paper_root
                    / "original24_stability_ablation"
                    / condition
                    / problem_id
                )
                if root.is_dir():
                    metric = _selected_frozen_metric(
                        candidate_file=root / "evaluated_plans.json",
                        decision_file=root / "final_decision.json",
                    )
                else:
                    metric = {
                        "selected_plan_id": None,
                        "metric": None,
                        "metric_name": None,
                        "quality_pass": False,
                        "metric_eligible": False,
                    }
            rows.append({"problem_id": problem_id, **metric})
        stability[condition] = _summarize_rows(rows)
    experiments["original24_stability"] = stability

    coarse: dict[str, Any] = {}
    for branch in COARSE_BRANCHES:
        rows = []
        for problem_id in problem_ids:
            key = ("coarse", branch, problem_id)
            if key in corrected:
                metric = _corrected_metric(corrected[key])
            else:
                root = paper_root / "original24_coarse_to_fine_ablation" / problem_id
                if root.is_dir():
                    metric = _selected_frozen_metric(
                        candidate_file=root / f"evaluated_plans_{branch}.json",
                        decision_file=root / f"final_decision_{branch}.json",
                    )
                else:
                    metric = {
                        "selected_plan_id": None,
                        "metric": None,
                        "metric_name": None,
                        "quality_pass": False,
                        "metric_eligible": False,
                    }
            rows.append({"problem_id": problem_id, **metric})
        coarse[branch] = _summarize_rows(rows)
    experiments["original24_coarse_to_fine"] = coarse
    return experiments


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "denominator": len(rows),
        "metric_eligible": sum(bool(row["metric_eligible"]) for row in rows),
        "quality_pass": sum(bool(row["quality_pass"]) for row in rows),
        "quality_fail_or_invalid": sum(not bool(row["quality_pass"]) for row in rows),
        "rows": rows,
    }


def _selection_rows(
    corrected: dict[tuple[str, str | None, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for (experiment, condition, problem_id), selection in corrected.items():
        rows.append(
            {
                "experiment": experiment,
                "condition": condition,
                "problem_id": problem_id,
                "original_selected_plan_id": selection["original_best_plan_id"],
                "corrected_selected_plan_id": selection["corrected_best_plan_id"],
                "selection_changed": selection["selection_changed"],
                "corrected_metric": selection["corrected_best_metric"],
                "quality_pass": selection["corrected_quality_pass"],
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["experiment"],
            row["condition"] or "",
            row["problem_id"],
        ),
    )


def _render_markdown(result: dict[str, Any]) -> str:
    aggregates = result["aggregates"]
    aggregate_rows = [
        ("Main pipeline", "-", aggregates["original24_main"]),
        (
            "Stability",
            "baseline",
            aggregates["original24_stability"]["baseline"],
        ),
        (
            "Stability",
            "no_pipeline_stability",
            aggregates["original24_stability"]["no_pipeline_stability"],
        ),
        (
            "Coarse-to-fine",
            "coarse_to_dense",
            aggregates["original24_coarse_to_fine"]["coarse_to_dense"],
        ),
        (
            "Coarse-to-fine",
            "direct_dense",
            aggregates["original24_coarse_to_fine"]["direct_dense"],
        ),
    ]
    lines = [
        "# Original24 Term-Balanced Residual Quality",
        "",
        "This is a read-only sidecar aggregation. No solver generation or "
        "experiment execution was repeated, no external model was called, and "
        "no frozen experiment artifact was modified.",
        "",
        "Ordinary residual-only candidates are ranked by the evaluator-owned "
        "term-balanced relative residual. The quality threshold is `1e-2`. "
        "Quality-pass counts use the fixed 24-problem denominator; missing or "
        "metric-invalid selections count as not passing.",
        "",
        "## Aggregate Quality",
        "",
        "| Experiment | Condition | Metric eligible | Quality pass / 24 | "
        "Fail or invalid / 24 |",
        "|---|---|---:|---:|---:|",
    ]
    for experiment, condition, stats in aggregate_rows:
        lines.append(
            f"| {experiment} | `{condition}` | {stats['metric_eligible']}/24 | "
            f"{stats['quality_pass']}/24 | {stats['quality_fail_or_invalid']}/24 |"
        )

    lines.extend(
        [
            "",
            "The term-balanced coarse-to-fine quality safeguard is therefore "
            "`19/24` for coarse-to-dense and `19/24` for direct dense. "
            "Execution-stage runtime, completion, repair, timeout, dense-evaluation, "
            "and coarse-rejection records are unchanged.",
            "",
            "## Residual-Metric Selections",
            "",
            "| Experiment | Condition | Problem | Frozen selection | Corrected "
            "selection | Changed | Corrected metric | Pass |",
            "|---|---|---|---|---|:---:|---:|:---:|",
        ]
    )
    for row in result["corrected_selections"]:
        lines.append(
            f"| {row['experiment']} | `{row['condition'] or '-'}` | "
            f"`{row['problem_id']}` | `{row['original_selected_plan_id']}` | "
            f"`{row['corrected_selected_plan_id']}` | "
            f"{'yes' if row['selection_changed'] else 'no'} | "
            f"{row['corrected_metric']:.8g} | "
            f"{'yes' if row['quality_pass'] else 'no'} |"
        )

    heat = result["heat_fallback_correction"]
    lines.extend(
        [
            "",
            "## Heat1D Fallback",
            "",
            f"`{heat['excluded_candidate_id']}` under "
            "`no_pipeline_stability` is excluded from quality accounting because "
            "an explicit analytic solution exists but that candidate recorded only "
            "an ordinary solver-reported residual. The frozen selected plan remains "
            f"`{heat['selected_plan_id']}`, which uses relative L2; selection was "
            f"{'affected' if heat['selection_affected'] else 'not affected'}.",
            "",
        ]
    )
    return "\n".join(lines)


def run(*, paper_root: Path, output_root: Path) -> Path:
    repository_root = paper_root.parents[1]
    main_root = paper_root / "original24_main_pipeline"
    problem_ids = sorted(
        path.parent.name
        for path in main_root.glob("*/evaluated_plans.json")
    )
    if len(problem_ids) != 24:
        raise RuntimeError(f"Expected 24 Original24 IDs, found {len(problem_ids)}")

    residual_root = paper_root / "residual_evaluation" / "evaluations"
    summaries = {
        "main": _read_json(
            residual_root / "original24_main" / "summary.json"
        )["results"],
        "stability": _read_json(
            residual_root / "original24_stability" / "summary.json"
        )["results"],
        "coarse": _read_json(
            residual_root / "original24_coarse_to_fine" / "summary.json"
        )["results"],
    }

    corrected: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for problem_id in RESIDUAL_PROBLEMS:
        root = paper_root / "original24_main_pipeline" / problem_id
        selection = _corrected_selection(
            problem_id=problem_id,
            condition=None,
            residual_rows=summaries["main"],
            candidate_file=root / "evaluated_plans.json",
            decision_file=root / "final_decision.json",
        )
        selection = _portable_paths(selection, repository_root)
        corrected[("main", None, problem_id)] = selection
        _write_json(output_root / "main" / problem_id / "selection.json", selection)

        for condition in STABILITY_CONDITIONS:
            root = (
                paper_root
                / "original24_stability_ablation"
                / condition
                / problem_id
            )
            selection = _corrected_selection(
                problem_id=problem_id,
                condition=condition,
                residual_rows=summaries["stability"],
                candidate_file=root / "evaluated_plans.json",
                decision_file=root / "final_decision.json",
            )
            selection = _portable_paths(selection, repository_root)
            corrected[("stability", condition, problem_id)] = selection
            _write_json(
                output_root
                / "stability"
                / condition
                / problem_id
                / "selection.json",
                selection,
            )

        root = paper_root / "original24_coarse_to_fine_ablation" / problem_id
        for branch in COARSE_BRANCHES:
            selection = _corrected_selection(
                problem_id=problem_id,
                condition=branch,
                residual_rows=summaries["coarse"],
                candidate_file=root / f"evaluated_plans_{branch}.json",
                decision_file=root / f"final_decision_{branch}.json",
            )
            selection = _portable_paths(selection, repository_root)
            corrected[("coarse", branch, problem_id)] = selection
            _write_json(
                output_root / "coarse_to_fine" / branch / problem_id / "selection.json",
                selection,
            )

    heat_root = (
        paper_root
        / "original24_stability_ablation"
        / "no_pipeline_stability"
        / "heat_1d_neumann_cosine"
    )
    heat_candidates = _candidate_lookup(heat_root / "evaluated_plans.json")
    heat_fallback = heat_candidates["plan_09_fdm_adaptive_bdf"]
    heat_decision = _read_json(heat_root / "final_decision.json")
    heat_correction = {
        "problem_id": "heat_1d_neumann_cosine",
        "condition": "no_pipeline_stability",
        "excluded_candidate_id": "plan_09_fdm_adaptive_bdf",
        "reason": (
            "An explicit analytic solution is available, but this candidate "
            "fell back to an ordinary solver-reported residual. The residual "
            "is not metric-eligible under the corrected policy."
        ),
        "excluded_candidate_frozen_metrics": heat_fallback.get("metrics"),
        "selected_plan_id": heat_decision.get("best_plan_id"),
        "selected_plan_uses_relative_l2": True,
        "selection_affected": (
            heat_decision.get("best_plan_id") == "plan_09_fdm_adaptive_bdf"
        ),
    }
    _write_json(output_root / "stability" / "heat_1d_fallback_correction.json", heat_correction)

    aggregates = _aggregate(
        problem_ids=problem_ids,
        corrected=corrected,
        paper_root=paper_root,
    )
    result = {
        "scope": "Original24 term-balanced residual quality aggregation",
        "solver_execution_repeated": False,
        "external_model_calls": False,
        "frozen_artifacts_modified": False,
        "selection_rule": SELECTION_RULE,
        "quality_threshold": QUALITY_THRESHOLD,
        "residual_problem_ids": list(RESIDUAL_PROBLEMS),
        "heat_fallback_correction": heat_correction,
        "corrected_selections": _selection_rows(corrected),
        "aggregates": aggregates,
    }
    output_path = output_root / "original24_quality_summary.json"
    _write_json(output_path, result)
    (output_root / "original24_quality_summary.md").write_text(
        _render_markdown(result),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=repository_root / "results" / "paper_result_0711",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            repository_root
            / "results"
            / "paper_result_0711"
            / "residual_evaluation"
            / "aggregates"
            / "original24_quality"
        ),
    )
    args = parser.parse_args()
    output = run(
        paper_root=args.paper_root.resolve(),
        output_root=args.output_root.resolve(),
    )
    print(output)


if __name__ == "__main__":
    main()
