#!/usr/bin/env python3
"""Reaggregate frozen Hard25 ablations using execution-only eligibility."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any


CONDITIONS = ("baseline", "no_pipeline_stability")
BRANCHES = ("coarse_to_dense", "direct_dense")
EXPECTED_PROBLEM_COUNT = 25

STABILITY_OVERLAYS = {
    "helmholtz_2d_annulus_high_frequency": (
        "results/provenance/hard25/stability/helmholtz_stefan.json"
    ),
    "stefan_1d_one_phase_similarity": (
        "results/provenance/hard25/stability/helmholtz_stefan.json"
    ),
    "buckley_leverett_1d_sharp_front": (
        "results/provenance/hard25/stability/buckley_euler_sod.json"
    ),
    "euler_1d_sod_shock_tube": (
        "results/provenance/hard25/stability/buckley_euler_sod.json"
    ),
    "porous_medium_1d_barenblatt_m2": (
        "results/provenance/hard25/stability/porous_medium.json"
    ),
    "fisher_kpp_1d_stiff_front": (
        "results/provenance/hard25/stability/fisher_kpp.json"
    ),
}

COARSE_EXTERNAL_RUNS = {
    "helmholtz_2d_annulus_high_frequency": (
        "results/provenance/hard25/coarse_to_fine/helmholtz_run_summary.json"
    ),
    "stefan_1d_one_phase_similarity": (
        "results/provenance/hard25/coarse_to_fine/stefan_run_summary.json"
    ),
}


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


def _timeout_runtime(error: str | None) -> float | None:
    if not error:
        return None
    match = re.search(r"exceeded\s+([0-9]+(?:\.[0-9]+)?)\s+seconds", error)
    return float(match.group(1)) if match else None


def _stability_entry(
    row: dict[str, Any],
    *,
    source_path: Path,
) -> dict[str, Any]:
    status = str(row.get("status") or "success")
    successful = int(row.get("num_successful_candidate_plans") or 0)
    completed = status == "success" and successful > 0
    if status == "success":
        execution = float(row.get("execution_stability_rate") or 0.0)
        restart_penalized = float(
            row.get("restart_penalized_stability_rate") or 0.0
        )
        runtime = row.get("total_problem_runtime_s")
        runtime = float(runtime) if runtime is not None else None
    else:
        execution = 0.0
        restart_penalized = 0.0
        runtime = _timeout_runtime(row.get("error"))
    return {
        "status": status,
        "condition_completed": completed,
        "execution_stability_rate": execution,
        "restart_penalized_stability_rate": restart_penalized,
        "num_successful_candidate_plans": successful,
        "condition_runtime_s": runtime,
        "error": row.get("error"),
        "source_path": str(source_path),
        "source_sha256": _sha256(source_path),
    }


def _load_stability(
    repository_root: Path,
    paper_root: Path,
) -> tuple[dict[str, dict[str, dict[str, Any]]], set[Path]]:
    root = paper_root / "hard25_stability_ablation"
    table: dict[str, dict[str, dict[str, Any]]] = {}
    sources: set[Path] = set()

    for condition in CONDITIONS:
        for path in sorted((root / condition).glob("*/run_summary.json")):
            row = _read_json(path)
            problem_id = str(row["problem_id"])
            table.setdefault(problem_id, {})[condition] = _stability_entry(
                row,
                source_path=path,
            )
            sources.add(path)

    cache: dict[Path, list[dict[str, Any]]] = {}
    for problem_id, relative in STABILITY_OVERLAYS.items():
        path = repository_root / relative
        rows = cache.setdefault(path, _read_json(path))
        if not isinstance(rows, list):
            raise ValueError(f"Expected list in {path}")
        for condition in CONDITIONS:
            matching = [
                row
                for row in rows
                if row.get("problem_id") == problem_id
                and row.get("condition_name") == condition
            ]
            if len(matching) != 1:
                raise RuntimeError(
                    f"Expected one {problem_id}/{condition} row in {path}, "
                    f"found {len(matching)}"
                )
            table.setdefault(problem_id, {})[condition] = _stability_entry(
                matching[0],
                source_path=path,
            )
        sources.add(path)

    if len(table) != EXPECTED_PROBLEM_COUNT:
        raise RuntimeError(f"Expected 25 stability problems, found {len(table)}")
    incomplete = {
        problem_id: sorted(set(CONDITIONS) - set(conditions))
        for problem_id, conditions in table.items()
        if set(conditions) != set(CONDITIONS)
    }
    if incomplete:
        raise RuntimeError(f"Missing stability conditions: {incomplete}")
    return table, sources


def _wins_ties_losses(
    rows: dict[str, dict[str, dict[str, Any]]],
    field: str,
) -> dict[str, int]:
    wins = ties = losses = 0
    for conditions in rows.values():
        baseline = float(conditions["baseline"][field])
        ablated = float(conditions["no_pipeline_stability"][field])
        if baseline > ablated + 1.0e-12:
            wins += 1
        elif baseline < ablated - 1.0e-12:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def _mean_condition(
    rows: dict[str, dict[str, dict[str, Any]]],
    condition: str,
    field: str,
) -> float:
    return statistics.mean(
        float(conditions[condition][field]) for conditions in rows.values()
    )


def _stability_metrics(
    rows: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    metrics = {}
    for field in (
        "execution_stability_rate",
        "restart_penalized_stability_rate",
        "num_successful_candidate_plans",
    ):
        baseline = _mean_condition(rows, "baseline", field)
        no_stability = _mean_condition(rows, "no_pipeline_stability", field)
        metrics[field] = {
            "baseline": baseline,
            "no_pipeline_stability": no_stability,
            "delta_baseline_minus_no_stability": baseline - no_stability,
            **_wins_ties_losses(rows, field),
        }
    return metrics


def _aggregate_stability(
    rows: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    metrics = _stability_metrics(rows)

    runtime = {}
    for condition in CONDITIONS:
        values = [
            conditions[condition]["condition_runtime_s"]
            for conditions in rows.values()
        ]
        known = [float(value) for value in values if value is not None]
        runtime[condition] = {
            "known_count": len(known),
            "mean_s": statistics.mean(known),
            "median_s": statistics.median(known),
        }

    completed_rows = {
        problem_id: conditions
        for problem_id, conditions in rows.items()
        if all(
            bool(conditions[condition]["condition_completed"])
            for condition in CONDITIONS
        )
    }
    if len(completed_rows) != 18:
        raise RuntimeError(
            "Expected 18 Hard25 problems with both stability conditions "
            f"completed, found {len(completed_rows)}"
        )
    completed_runtime = {}
    for condition in CONDITIONS:
        values = [
            float(conditions[condition]["condition_runtime_s"])
            for conditions in completed_rows.values()
            if conditions[condition]["condition_runtime_s"] is not None
        ]
        completed_runtime[condition] = {
            "known_count": len(values),
            "mean_s": statistics.mean(values),
            "median_s": statistics.median(values),
        }

    return {
        "eligibility": (
            "All problems with known outcomes for both conditions; a failed, "
            "zero-success, or timed-out condition contributes zero execution "
            "stability and zero successful candidates."
        ),
        "paired_problems": len(rows),
        "total_problems": EXPECTED_PROBLEM_COUNT,
        "metrics": metrics,
        "condition_runtime": runtime,
        "intention_to_treat_completion": {
            condition: {
                "completed": sum(
                    conditions[condition]["condition_completed"]
                    for conditions in rows.values()
                ),
                "total": EXPECTED_PROBLEM_COUNT,
            }
            for condition in CONDITIONS
        },
        "both_condition_completed_sensitivity": {
            "eligibility": (
                "Both baseline and no-stability conditions completed with at "
                "least one successful candidate. This is a sensitivity analysis, "
                "not the primary intention-to-treat estimate."
            ),
            "paired_problems": len(completed_rows),
            "total_problems": EXPECTED_PROBLEM_COUNT,
            "metrics": _stability_metrics(completed_rows),
            "condition_runtime": completed_runtime,
            "included_problem_ids": sorted(completed_rows),
            "excluded_problem_ids": sorted(set(rows) - set(completed_rows)),
        },
        "per_problem": [
            {"problem_id": problem_id, **conditions}
            for problem_id, conditions in sorted(rows.items())
        ],
    }


def _coarse_entry(
    row: dict[str, Any],
    *,
    source_path: Path,
) -> dict[str, Any]:
    result = {
        "source_path": str(source_path),
        "source_sha256": _sha256(source_path),
        "branches": {},
    }
    for branch in BRANCHES:
        data = row[branch]
        successful = int(data.get("num_successful_candidate_plans") or 0)
        result["branches"][branch] = {
            "completed": successful > 0,
            "num_successful_candidate_plans": successful,
            "total_execution_stage_runtime_s": float(
                data["total_execution_stage_runtime_s"]
            ),
            "num_coarse_rejected": int(data.get("num_coarse_rejected") or 0),
            "num_evaluated_plans": int(data.get("num_evaluated_plans") or 0),
            "num_branch_level_timeouts": int(
                data.get("num_branch_level_timeouts") or 0
            ),
        }
    return result


def _load_coarse(
    repository_root: Path,
    paper_root: Path,
) -> tuple[dict[str, dict[str, Any]], set[Path]]:
    root = paper_root / "hard25_coarse_to_fine_ablation"
    table: dict[str, dict[str, Any]] = {}
    sources: set[Path] = set()
    for path in sorted(root.glob("*/run_summary.json")):
        row = _read_json(path)
        table[str(row["problem_id"])] = _coarse_entry(row, source_path=path)
        sources.add(path)

    for problem_id, relative in COARSE_EXTERNAL_RUNS.items():
        path = repository_root / relative
        table[problem_id] = _coarse_entry(_read_json(path), source_path=path)
        sources.add(path)

    # The July Laplace run ended before branch execution and has no run summary.
    laplace_dir = (
        repository_root
        / "results"
        / "provenance"
        / "hard25"
        / "coarse_to_fine"
    )
    evidence = laplace_dir / "laplace_selected_plans.json"
    if not evidence.is_file():
        raise FileNotFoundError(evidence)
    table["laplace_2d_lshape_reentrant_singularity"] = {
        "source_path": str(evidence),
        "source_sha256": _sha256(evidence),
        "classification_note": (
            "July run ended before either branch produced a run summary."
        ),
        "branches": {
            branch: {
                "completed": False,
                "num_successful_candidate_plans": 0,
                "total_execution_stage_runtime_s": None,
                "num_coarse_rejected": 0,
                "num_evaluated_plans": 0,
                "num_branch_level_timeouts": 0,
            }
            for branch in BRANCHES
        },
    }
    sources.add(evidence)

    if len(table) != EXPECTED_PROBLEM_COUNT:
        raise RuntimeError(f"Expected 25 coarse problems, found {len(table)}")
    return table, sources


def _aggregate_coarse(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    paired = {
        problem_id: row
        for problem_id, row in rows.items()
        if all(row["branches"][branch]["completed"] for branch in BRANCHES)
    }
    deltas = []
    per_problem = []
    for problem_id, row in sorted(paired.items()):
        coarse = row["branches"]["coarse_to_dense"][
            "total_execution_stage_runtime_s"
        ]
        direct = row["branches"]["direct_dense"]["total_execution_stage_runtime_s"]
        delta = float(direct) - float(coarse)
        deltas.append(delta)
        per_problem.append(
            {
                "problem_id": problem_id,
                "coarse_to_dense_runtime_s": coarse,
                "direct_dense_runtime_s": direct,
                "direct_minus_coarse_runtime_s": delta,
                "outcome": (
                    "faster"
                    if delta > 1.0e-12
                    else "slower"
                    if delta < -1.0e-12
                    else "tie"
                ),
            }
        )

    coarse_total = sum(
        row["branches"]["coarse_to_dense"]["total_execution_stage_runtime_s"]
        for row in paired.values()
    )
    direct_total = sum(
        row["branches"]["direct_dense"]["total_execution_stage_runtime_s"]
        for row in paired.values()
    )
    selected_total = sum(
        row["branches"]["coarse_to_dense"]["num_evaluated_plans"]
        for row in paired.values()
    )
    rejected_total = sum(
        row["branches"]["coarse_to_dense"]["num_coarse_rejected"]
        for row in paired.values()
    )
    excluded = []
    for problem_id, row in sorted(rows.items()):
        if problem_id in paired:
            continue
        completed = [
            branch for branch in BRANCHES if row["branches"][branch]["completed"]
        ]
        excluded.append(
            {
                "problem_id": problem_id,
                "classification": (
                    "single_branch_completion"
                    if len(completed) == 1
                    else "neither_branch_completed"
                ),
                "completed_branches": completed,
                "source_path": row["source_path"],
            }
        )

    return {
        "eligibility": (
            "A runtime pair requires at least one successful candidate in both "
            "branches. Residual availability and residual validity are ignored."
        ),
        "completed_pairs": len(paired),
        "total_problems": EXPECTED_PROBLEM_COUNT,
        "coarse_to_dense_runtime_total_s": coarse_total,
        "direct_dense_runtime_total_s": direct_total,
        "direct_minus_coarse_runtime_total_s": direct_total - coarse_total,
        "mean_per_problem_runtime_delta_s": statistics.mean(deltas),
        "median_per_problem_runtime_delta_s": statistics.median(deltas),
        "runtime_reduction_percent_vs_direct": (
            100.0 * (direct_total - coarse_total) / direct_total
        ),
        "faster_tie_slower": {
            "faster": sum(row["outcome"] == "faster" for row in per_problem),
            "tie": sum(row["outcome"] == "tie" for row in per_problem),
            "slower": sum(row["outcome"] == "slower" for row in per_problem),
        },
        "coarse_rejections": {
            "rejected": rejected_total,
            "selected_candidates": selected_total,
            "rate": rejected_total / selected_total,
        },
        "intention_to_treat_completion": {
            branch: {
                "completed": sum(
                    row["branches"][branch]["completed"] for row in rows.values()
                ),
                "total": EXPECTED_PROBLEM_COUNT,
            }
            for branch in BRANCHES
        },
        "paired_per_problem": per_problem,
        "excluded_from_runtime_pairs": excluded,
        "quality_safeguard": {
            "reported": False,
            "reason": (
                "Hard25 is treated as an execution robustness/runtime stress "
                "test; ordinary residual quality was not recomputed."
            ),
        },
    }


def _render_markdown(result: dict[str, Any]) -> str:
    stability = result["stability"]
    sensitivity = stability["both_condition_completed_sensitivity"]
    coarse = result["coarse_to_fine"]
    lines = [
        "# Hard25 Execution-Only Ablation Aggregation",
        "",
        "This sidecar uses frozen execution records only. No solver generation "
        "or experiment execution was repeated, no residual was recomputed, and "
        "residual validity is not an eligibility criterion.",
        "",
        "## Stability Awareness",
        "",
        f"Execution-only paired problems: **{stability['paired_problems']}/25**.",
        "",
        "| Metric | Baseline | No stability | Delta | W/T/L |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "execution_stability_rate": "Mean candidate completion",
        "restart_penalized_stability_rate":
            "Mean restart-penalized execution score",
        "num_successful_candidate_plans": "Mean successful plans (of 5)",
    }
    for field, label in labels.items():
        metric = stability["metrics"][field]
        lines.append(
            f"| {label} | {metric['baseline']:.4f} | "
            f"{metric['no_pipeline_stability']:.4f} | "
            f"{metric['delta_baseline_minus_no_stability']:+.4f} | "
            f"{metric['wins']}/{metric['ties']}/{metric['losses']} |"
        )
    baseline_itt = stability["intention_to_treat_completion"]["baseline"]
    no_itt = stability["intention_to_treat_completion"][
        "no_pipeline_stability"
    ]
    lines.extend(
        [
            "",
            f"Intention-to-treat completion is "
            f"**{baseline_itt['completed']}/25** for baseline and "
            f"**{no_itt['completed']}/25** without stability.",
            f"Mean ITT condition wall time is "
            f"**{stability['condition_runtime']['baseline']['mean_s']:.1f} s** "
            f"for baseline and "
            f"**{stability['condition_runtime']['no_pipeline_stability']['mean_s']:.1f} s** "
            f"without stability. The condition timer excludes shared "
            f"formulation and planner generation but includes condition-specific "
            f"scoring, selection, code generation, execution, repair, and final "
            f"selection.",
            "",
            "### Both-Condition-Completed Sensitivity",
            "",
            f"Completed-condition pairs: "
            f"**{sensitivity['paired_problems']}/25**.",
            "",
            "| Metric | Baseline | No stability | Delta | W/T/L |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for field, label in labels.items():
        metric = sensitivity["metrics"][field]
        lines.append(
            f"| {label} | {metric['baseline']:.4f} | "
            f"{metric['no_pipeline_stability']:.4f} | "
            f"{metric['delta_baseline_minus_no_stability']:+.4f} | "
            f"{metric['wins']}/{metric['ties']}/{metric['losses']} |"
        )
    sensitivity_runtime = sensitivity["condition_runtime"]
    lines.extend(
        [
            "",
            f"Mean condition wall time on this completed subset is "
            f"**{sensitivity_runtime['baseline']['mean_s']:.1f} s** for "
            f"baseline and "
            f"**{sensitivity_runtime['no_pipeline_stability']['mean_s']:.1f} s** "
            f"without stability.",
        ]
    )
    lines.extend(
        [
            "",
            "## Coarse-to-Fine Design B",
            "",
            "| Metric | Hard25 |",
            "|---|---:|",
            f"| Completed runtime pairs | {coarse['completed_pairs']}/25 |",
            f"| Mean runtime delta (direct - coarse) | "
            f"{coarse['mean_per_problem_runtime_delta_s']:+.2f} s |",
            f"| Median runtime delta (direct - coarse) | "
            f"{coarse['median_per_problem_runtime_delta_s']:+.2f} s |",
            f"| Runtime reduction vs direct dense | "
            f"{coarse['runtime_reduction_percent_vs_direct']:+.2f}% |",
            f"| Faster/tie/slower | "
            f"{coarse['faster_tie_slower']['faster']}/"
            f"{coarse['faster_tie_slower']['tie']}/"
            f"{coarse['faster_tie_slower']['slower']} |",
            f"| Coarse rejections | "
            f"{coarse['coarse_rejections']['rejected']}/"
            f"{coarse['coarse_rejections']['selected_candidates']} |",
            "",
        ]
    )
    coarse_itt = coarse["intention_to_treat_completion"]["coarse_to_dense"]
    direct_itt = coarse["intention_to_treat_completion"]["direct_dense"]
    lines.extend(
        [
            f"Intention-to-treat branch completion is "
            f"**{coarse_itt['completed']}/25** for coarse-to-dense and "
            f"**{direct_itt['completed']}/25** for direct dense.",
            "",
            "Hard25 residual-quality pass counts are intentionally not reported. "
            "The `7/22` versus `8/22` quality safeguard must not be used.",
            "",
        ]
    )
    return "\n".join(lines)


def _latex_metric_rows(metrics: dict[str, Any]) -> list[str]:
    labels = {
        "execution_stability_rate": "Mean candidate completion",
        "restart_penalized_stability_rate":
            "Mean restart-penalized execution score",
        "num_successful_candidate_plans": "Mean successful plans (of 5)",
    }
    rows = []
    for field, label in labels.items():
        metric = metrics[field]
        rows.append(
            f"{label} & {metric['baseline']:.4f} & "
            f"{metric['no_pipeline_stability']:.4f} & "
            f"{metric['delta_baseline_minus_no_stability']:+.4f} & "
            f"{metric['wins']}/{metric['ties']}/{metric['losses']} \\\\"
        )
    return rows


def _render_latex(result: dict[str, Any]) -> str:
    stability = result["stability"]
    sensitivity = stability["both_condition_completed_sensitivity"]
    coarse = result["coarse_to_fine"]
    primary_rows = "\n".join(_latex_metric_rows(stability["metrics"]))
    sensitivity_rows = "\n".join(_latex_metric_rows(sensitivity["metrics"]))
    faster = coarse["faster_tie_slower"]
    rejected = coarse["coarse_rejections"]
    coarse_itt = coarse["intention_to_treat_completion"]["coarse_to_dense"]
    direct_itt = coarse["intention_to_treat_completion"]["direct_dense"]
    baseline_runtime = stability["condition_runtime"]["baseline"]["mean_s"]
    no_stability_runtime = stability["condition_runtime"][
        "no_pipeline_stability"
    ]["mean_s"]
    sensitivity_baseline_runtime = sensitivity["condition_runtime"]["baseline"][
        "mean_s"
    ]
    sensitivity_no_stability_runtime = sensitivity["condition_runtime"][
        "no_pipeline_stability"
    ]["mean_s"]
    return f"""% Generated from hard25_execution_only_summary.json.
% Hard25 residual quality is intentionally not reported.
\\begin{{table}}[t]
\\centering
\\caption{{Hard25 stability-awareness ablation under the primary
intention-to-treat analysis. All 25 problems are retained; failed, timed-out,
or zero-success conditions contribute zero candidate completion. W/T/L is
computed problemwise.}}
\\label{{tab:hard25-stability-itt}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrr}}
\\toprule
Metric & Baseline & No stability & $\\Delta$ & W/T/L \\\\
\\midrule
{primary_rows}
\\bottomrule
\\end{{tabular}}
}}
\\par\\smallskip
\\footnotesize Problem-level ITT completion is 22/25 for the baseline and
21/25 without stability; mean condition wall time is
{baseline_runtime:.1f}\\,s and {no_stability_runtime:.1f}\\,s, respectively.
The timer excludes shared formulation and planner generation but includes
condition-specific scoring, selection, code generation, execution, repair, and
final selection.
\\end{{table}}

\\begin{{table}}[t]
\\centering
\\caption{{Sensitivity analysis for the {sensitivity['paired_problems']}/25
Hard25 problems on which both stability-ablation conditions completed. This
completed-condition subset is secondary to the intention-to-treat analysis.}}
\\label{{tab:hard25-stability-completed-sensitivity}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrr}}
\\toprule
Metric & Baseline & No stability & $\\Delta$ & W/T/L \\\\
\\midrule
{sensitivity_rows}
\\bottomrule
\\end{{tabular}}
}}
\\par\\smallskip
\\footnotesize Mean condition wall time on this subset is
{sensitivity_baseline_runtime:.1f}\\,s for the baseline and
{sensitivity_no_stability_runtime:.1f}\\,s without stability. The timer uses
the same condition-specific scope as Table~\\ref{{tab:hard25-stability-itt}}.
\\end{{table}}

\\begin{{table}}[t]
\\centering
\\caption{{Hard25 coarse-to-fine Design~B execution-stage results. Runtime
statistics use the {coarse['completed_pairs']}/25 problems completed by both
branches. Each branch timer includes coarse/dense solver attempts and Critic
repairs from the shared initial code, but excludes shared formulation,
planning, selection, and initial code generation. No Hard25 residual-quality
comparison is reported.}}
\\label{{tab:hard25-coarse-to-fine-execution}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lr}}
\\toprule
Metric & Hard25 \\\\
\\midrule
Completed runtime pairs & {coarse['completed_pairs']}/25 \\\\
Mean runtime delta (direct $-$ coarse) &
{coarse['mean_per_problem_runtime_delta_s']:+.2f}\\,s \\\\
Median runtime delta (direct $-$ coarse) &
{coarse['median_per_problem_runtime_delta_s']:+.2f}\\,s \\\\
Runtime reduction vs. direct dense &
{coarse['runtime_reduction_percent_vs_direct']:+.2f}\\% \\\\
Faster/tie/slower & {faster['faster']}/{faster['tie']}/{faster['slower']} \\\\
Coarse rejections & {rejected['rejected']}/{rejected['selected_candidates']} \\\\
ITT branch completion (coarse/direct) &
{coarse_itt['completed']}/25 / {direct_itt['completed']}/25 \\\\
\\bottomrule
\\end{{tabular}}
}}
\\end{{table}}
"""


def run(
    *,
    repository_root: Path,
    paper_root: Path,
    output_root: Path,
    overwrite: bool = False,
) -> Path:
    repository_root = repository_root.resolve()
    paper_root = paper_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_root}")

    stability_rows, stability_sources = _load_stability(
        repository_root,
        paper_root,
    )
    coarse_rows, coarse_sources = _load_coarse(repository_root, paper_root)
    source_paths = sorted(stability_sources | coarse_sources)
    hashes_before = {str(path): _sha256(path) for path in source_paths}

    result = {
        "scope": "Hard25 execution-only ablation aggregation",
        "solver_execution_repeated": False,
        "external_model_calls": False,
        "residual_recomputed": False,
        "residual_used_for_eligibility": False,
        "stability": _aggregate_stability(stability_rows),
        "coarse_to_fine": _aggregate_coarse(coarse_rows),
        "frozen_source_manifest_before": hashes_before,
    }
    hashes_after = {str(path): _sha256(path) for path in source_paths}
    result["frozen_source_manifest_after"] = hashes_after
    result["frozen_sources_unchanged"] = hashes_before == hashes_after
    if not result["frozen_sources_unchanged"]:
        raise RuntimeError("Frozen Hard25 source artifacts changed")
    result = _portable_paths(result, repository_root)

    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "hard25_execution_only_summary.json"
    _write_json(output_path, result)
    (output_root / "hard25_execution_only_summary.md").write_text(
        _render_markdown(result),
        encoding="utf-8",
    )
    (output_root / "hard25_execution_only_tables.tex").write_text(
        _render_latex(result),
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=repository_root,
    )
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
            / "hard25_execution_only"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = run(**vars(args))
    print(output)


if __name__ == "__main__":
    main()
