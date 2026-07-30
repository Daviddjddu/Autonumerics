#!/usr/bin/env python3
"""Generate paper tables from the corrected, frozen result sidecars."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


CONDITIONS = ("baseline", "no_pipeline_stability")
RESIDUAL_PROBLEMS = {
    "burgers_1d_viscous_periodic",
    "cahn_hilliard_1d_periodic",
    "gray_scott_2d_periodic",
}
PROBLEM_LABELS = {
    "advection_2d_periodic_sin": "Advection 2D",
    "allen_cahn_1d_stationary_tanh": "Allen--Cahn 1D",
    "biharmonic_2d_dirichlet_sin_sin": "Biharmonic 2D",
    "burgers_1d_viscous_periodic": "Viscous Burgers 1D",
    "burgers_inviscid_1d_periodic_implicit": "Inviscid Burgers 1D",
    "cahn_hilliard_1d_periodic": "Cahn--Hilliard 1D",
    "convection_diffusion_2d_periodic_mode": "Convection--diffusion 2D",
    "euler_1d_linear_acoustics": "Linear acoustics 1D",
    "fokker_planck_2d_ou_gaussian": "Fokker--Planck 2D",
    "gray_scott_2d_periodic": "Gray--Scott 2D",
    "heat_1d_neumann_cosine": "Heat 1D",
    "heat_2d_dirichlet_sin_sin": "Heat 2D",
    "helmholtz_2d_dirichlet_sin_sin": "Helmholtz 2D",
    "helmholtz_5d_dirichlet_prod_sin": "Helmholtz 5D",
    "kdv_1d_soliton": "KdV 1D",
    "laplace_2d_dirichlet_harmonic": "Laplace 2D",
    "maxwell_3d_plane_wave_periodic": "Maxwell 3D",
    "navier_stokes_2d_taylor_green": "Navier--Stokes 2D",
    "poisson_2d_dirichlet_sin_sin": "Poisson 2D",
    "reaction_diffusion_2d_linear_dirichlet": "Reaction--diffusion 2D",
    "schrodinger_1d_free_periodic_mode": "Schr\\\"odinger 1D",
    "shallow_water_1d_linearized": "Shallow water 1D",
    "vorticity_2d_diffusion_mode": "Vorticity 2D",
    "wave_1d_dirichlet_sine": "Wave 1D",
}
CODEPDE_LABELS = {
    "codepde_advection_1d_periodic_beta01_data": "Advection 1D",
    "codepde_burgers_1d_viscous_periodic_data": "Viscous Burgers 1D",
    "codepde_reaction_diffusion_1d_periodic_nu05_rho10_data":
        "Reaction--diffusion 1D",
    "codepde_compressible_navier_stokes_1d_periodic_eta01_zeta01_gamma53_data":
        "Compressible NS 1D",
    "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff": "Darcy 2D",
}
CODEPDE_REPORTING_EXCLUSIONS = {
    "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff": (
        "Excluded because the reconstructed Darcy coefficient is not "
        "positivity-preserving."
    ),
}
METRIC_LABELS = {
    "relative_l2": "Relative $L_2$",
    "term_balanced_relative_residual": "Term-balanced residual",
    "frozen_relative_residual": "Implicit residual",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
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


def _scientific(value: float | None) -> str:
    return "--" if value is None else f"{value:.2e}"


def _latex_scientific(value: float | None) -> str:
    if value is None:
        return "--"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa}\\times 10^{{{int(exponent)}}}$"


def _markdown_name(value: str) -> str:
    return value.replace("--", "-").replace('Schr\\"odinger', "Schrodinger")


def _latex_escape_plan(value: str) -> str:
    return value.replace("\\", "\\textbackslash{}").replace("_", "\\_")


def _metric_label(metric_name: str) -> str:
    try:
        return METRIC_LABELS[metric_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported metric name: {metric_name}") from exc


def _selected_runtime(
    paper_root: Path,
    problem_id: str,
    plan_id: str,
) -> float:
    path = (
        paper_root
        / "original24_main_pipeline"
        / problem_id
        / "evaluated_plans.json"
    )
    matches = [
        row
        for row in _read_json(path)
        if row.get("plan_id") == plan_id and isinstance(row.get("metrics"), dict)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one runtime for {problem_id}/{plan_id}, found "
            f"{len(matches)}"
        )
    return float(matches[0]["metrics"]["runtime_s"])


def _load_original24_main(
    paper_root: Path,
    corrected_quality: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = corrected_quality["aggregates"]["original24_main"]["rows"]
    result = []
    for row in rows:
        result.append(
            {
                **row,
                "display_name": PROBLEM_LABELS[row["problem_id"]],
                "runtime_s": _selected_runtime(
                    paper_root,
                    row["problem_id"],
                    row["selected_plan_id"],
                ),
            }
        )
    if len(result) != 24:
        raise RuntimeError(f"Expected 24 main-pipeline rows, found {len(result)}")
    return result


def _condition_metrics(
    rows: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    fields = (
        "execution_stability_rate",
        "restart_penalized_stability_rate",
        "num_successful_candidate_plans",
    )
    metrics: dict[str, Any] = {}
    for field in fields:
        baseline = statistics.mean(
            float(row["baseline"][field]) for row in rows.values()
        )
        no_stability = statistics.mean(
            float(row["no_pipeline_stability"][field])
            for row in rows.values()
        )
        wins = ties = losses = 0
        for row in rows.values():
            delta = float(row["baseline"][field]) - float(
                row["no_pipeline_stability"][field]
            )
            if delta > 1.0e-12:
                wins += 1
            elif delta < -1.0e-12:
                losses += 1
            else:
                ties += 1
        metrics[field] = {
            "baseline": baseline,
            "no_pipeline_stability": no_stability,
            "delta": baseline - no_stability,
            "wins": wins,
            "ties": ties,
            "losses": losses,
        }
    return metrics


def _load_original24_stability(paper_root: Path) -> dict[str, Any]:
    root = paper_root / "original24_stability_ablation"
    rows: dict[str, dict[str, dict[str, Any]]] = {}
    runtimes: dict[str, list[float]] = {condition: [] for condition in CONDITIONS}
    for condition in CONDITIONS:
        for path in sorted(root.joinpath(condition).glob("*/run_summary.json")):
            data = _read_json(path)
            problem_id = str(data["problem_id"])
            rows.setdefault(problem_id, {})[condition] = {
                "execution_stability_rate": float(
                    data["execution_stability_rate"]
                ),
                "restart_penalized_stability_rate": float(
                    data["restart_penalized_stability_rate"]
                ),
                "num_successful_candidate_plans": int(
                    data["num_successful_candidate_plans"]
                ),
                "completed": True,
            }
            runtimes[condition].append(float(data["total_problem_runtime_s"]))

    failure_path = root / "failure_accounting" / "helmholtz_5d_dirichlet_prod_sin.json"
    failure = _read_json(failure_path)
    failure_id = str(failure["problem_id"])
    rows[failure_id] = {
        condition: {
            "execution_stability_rate": 0.0,
            "restart_penalized_stability_rate": 0.0,
            "num_successful_candidate_plans": 0,
            "completed": False,
        }
        for condition in CONDITIONS
    }
    if len(rows) != 24 or any(set(row) != set(CONDITIONS) for row in rows.values()):
        raise RuntimeError("Original24 stability records are incomplete")

    completed = {
        problem_id: row
        for problem_id, row in rows.items()
        if all(row[condition]["completed"] for condition in CONDITIONS)
    }
    return {
        "primary_intention_to_treat": {
            "problems": 24,
            "metrics": _condition_metrics(rows),
            "problem_level_completion": {
                condition: sum(
                    row[condition]["completed"] for row in rows.values()
                )
                for condition in CONDITIONS
            },
        },
        "both_condition_completed_sensitivity": {
            "problems": len(completed),
            "total": 24,
            "metrics": _condition_metrics(completed),
        },
        "completed_condition_runtime": {
            condition: {
                "count": len(values),
                "mean_s": statistics.mean(values),
                "median_s": statistics.median(values),
            }
            for condition, values in runtimes.items()
        },
    }


def _load_original24_coarse(
    paper_root: Path,
    corrected_quality: dict[str, Any],
) -> dict[str, Any]:
    root = paper_root / "original24_coarse_to_fine_ablation"
    rows = [_read_json(path) for path in sorted(root.glob("*/run_summary.json"))]
    if len(rows) != 24:
        raise RuntimeError(f"Expected 24 coarse rows, found {len(rows)}")
    paired = [
        row
        for row in rows
        if row["coarse_to_dense"]["num_successful_candidate_plans"] > 0
        and row["direct_dense"]["num_successful_candidate_plans"] > 0
    ]
    deltas = [
        float(row["direct_dense"]["total_execution_stage_runtime_s"])
        - float(row["coarse_to_dense"]["total_execution_stage_runtime_s"])
        for row in paired
    ]
    coarse_total = sum(
        float(row["coarse_to_dense"]["total_execution_stage_runtime_s"])
        for row in paired
    )
    direct_total = sum(
        float(row["direct_dense"]["total_execution_stage_runtime_s"])
        for row in paired
    )
    quality = corrected_quality["aggregates"]["original24_coarse_to_fine"]
    return {
        "completed_pairs": len(paired),
        "total_problems": 24,
        "coarse_runtime_total_s": coarse_total,
        "direct_runtime_total_s": direct_total,
        "mean_runtime_delta_s": statistics.mean(deltas),
        "median_runtime_delta_s": statistics.median(deltas),
        "runtime_reduction_percent": 100.0 * (direct_total - coarse_total) / direct_total,
        "faster_tie_slower": {
            "faster": sum(delta > 1.0e-12 for delta in deltas),
            "tie": sum(abs(delta) <= 1.0e-12 for delta in deltas),
            "slower": sum(delta < -1.0e-12 for delta in deltas),
        },
        "coarse_rejections": {
            "rejected": sum(
                int(row["coarse_to_dense"]["num_coarse_rejected"])
                for row in paired
            ),
            "evaluated": sum(
                int(row["coarse_to_dense"]["num_evaluated_plans"])
                for row in paired
            ),
        },
        "intention_to_treat_completion": {
            branch: sum(
                row[branch]["num_successful_candidate_plans"] > 0 for row in rows
            )
            for branch in ("coarse_to_dense", "direct_dense")
        },
        "quality_pass": {
            branch: int(quality[branch]["quality_pass"])
            for branch in ("coarse_to_dense", "direct_dense")
        },
    }


def _load_direct_gpt(
    paper_root: Path,
    main_rows: list[dict[str, Any]],
    direct_residual_summary: dict[str, Any],
) -> dict[str, Any]:
    models = {
        "gpt-4.1": "gpt4.1_rep*_2026-07-11",
        "gpt-5.5": "gpt5.5_rep*_2026-07-11",
    }
    old_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    source_paths = []
    for model, pattern in models.items():
        runs = sorted(paper_root.joinpath("direct_gpt_baselines").glob(pattern))
        if len(runs) != 3:
            raise RuntimeError(f"Expected three {model} runs, found {len(runs)}")
        model_rows: dict[str, list[dict[str, Any]]] = {}
        for run in runs:
            path = run / "summary.json"
            source_paths.append(path)
            for row in _read_json(path):
                model_rows.setdefault(str(row["problem_id"]), []).append(row)
        old_rows[model] = model_rows

    residual_lookup = {
        (row["model"], row["problem_id"]): row
        for row in direct_residual_summary["model_problem_aggregates"]
    }
    output_rows = []
    comparison_counts = {
        model: {"autonumerics_lower": 0, "direct_lower": 0, "ties": 0, "valid": 0}
        for model in models
    }
    for main in main_rows:
        problem_id = main["problem_id"]
        row = {
            "problem_id": problem_id,
            "display_name": main["display_name"],
            "metric_name": main["metric_name"],
            "autonumerics": {
                "diagnostic": main["metric"],
                "runtime_s": main["runtime_s"],
            },
            "direct": {},
        }
        for model in models:
            if problem_id in RESIDUAL_PROBLEMS:
                aggregate = residual_lookup[(model, problem_id)]
                value = aggregate["median_term_balanced_relative_residual"]
                successes = int(aggregate["metric_valid_count"])
            else:
                candidates = old_rows[model].get(problem_id, [])
                values = [
                    float(candidate["l2_error"])
                    for candidate in candidates
                    if candidate.get("status") == "success"
                    and candidate.get("l2_error") is not None
                ]
                value = statistics.median(values) if values else None
                successes = len(values)
            row["direct"][model] = {
                "median_diagnostic": value,
                "successful_runs": successes,
                "total_runs": 3,
            }
            if value is not None:
                counts = comparison_counts[model]
                counts["valid"] += 1
                delta = float(main["metric"]) - float(value)
                if delta < -1.0e-12:
                    counts["autonumerics_lower"] += 1
                elif delta > 1.0e-12:
                    counts["direct_lower"] += 1
                else:
                    counts["ties"] += 1
        output_rows.append(row)
    return {
        "rows": output_rows,
        "comparison_counts_on_valid_direct_results": comparison_counts,
        "source_paths": [str(path) for path in source_paths],
    }


def _load_codepde5(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows_by_problem: dict[str, list[dict[str, Any]]] = {}
    for row in summary["results"]:
        if (
            row.get("status") == "success"
            and row.get("term_balanced_relative_residual") is not None
            and row.get("spec_parameter_consistency_valid") is not False
        ):
            rows_by_problem.setdefault(str(row["problem_id"]), []).append(row)
    if set(rows_by_problem) != set(CODEPDE_LABELS):
        raise RuntimeError(
            f"Unexpected CodePDE problem set: {sorted(rows_by_problem)}"
        )

    output = []
    for problem_id in CODEPDE_LABELS:
        candidates = rows_by_problem[problem_id]
        selected = min(
            candidates,
            key=lambda row: float(row["term_balanced_relative_residual"]),
        )
        exclusion_reason = CODEPDE_REPORTING_EXCLUSIONS.get(problem_id)
        output.append(
            {
                "problem_id": problem_id,
                "display_name": CODEPDE_LABELS[problem_id],
                "selected_plan_id": selected["plan_id"],
                "term_balanced_relative_residual": (
                    None
                    if exclusion_reason is not None
                    else float(selected["term_balanced_relative_residual"])
                ),
                "reevaluated_candidate_count": len(candidates),
                "reportable": exclusion_reason is None,
                "exclusion_reason": exclusion_reason,
                "retained_evaluation_record": (
                    "residual_evaluation/evaluations/codepde5/summary.json"
                    if exclusion_reason is not None
                    else None
                ),
            }
        )
    return output


def _stability_markdown_rows(metrics: dict[str, Any]) -> list[str]:
    labels = {
        "execution_stability_rate": "Mean candidate completion",
        "restart_penalized_stability_rate":
            "Mean restart-penalized execution score",
        "num_successful_candidate_plans": "Mean successful plans (of 5)",
    }
    rows = []
    for field, label in labels.items():
        value = metrics[field]
        rows.append(
            f"| {label} | {value['baseline']:.4f} | "
            f"{value['no_pipeline_stability']:.4f} | "
            f"{value['delta']:+.4f} | "
            f"{value['wins']}/{value['ties']}/{value['losses']} |"
        )
    return rows


def _render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Final Experiment Summary Tables",
        "",
        "All residual-only rows use the evaluator-owned term-balanced relative "
        "residual with epsilon `1e-12`. The metric is computed by read-only "
        "evaluation of the archived solver artifacts. Lower diagnostics are "
        "better.",
        "",
        "## Original24 Main Pipeline",
        "",
        "| PDE | Selected diagnostic | Metric | Successful-round runtime (s) |",
        "|---|---:|---|---:|",
    ]
    for row in result["original24_main"]["rows"]:
        lines.append(
            f"| {_markdown_name(row['display_name'])} | "
            f"{_scientific(row['metric'])} | "
            f"{_metric_label(row['metric_name']).replace('$', '')} | "
            f"{row['runtime_s']:.1f} |"
        )
    main = result["original24_main"]
    lines.extend(
        [
            "",
            f"Quality pass at `1e-2`: **{main['quality_pass']}/24**.",
            " Runtime is measured only for the successful fresh-code restart "
            "round of the selected candidate; it excludes any earlier failed "
            "restart round.",
            "",
            "## Original24 Stability Ablation",
            "",
            "### Primary Intention-to-Treat (24/24)",
            "",
            "| Metric | Baseline | No stability | Delta | W/T/L |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    lines.extend(
        _stability_markdown_rows(
            result["original24_stability"]["primary_intention_to_treat"][
                "metrics"
            ]
        )
    )
    original_stability = result["original24_stability"]
    original_primary = original_stability["primary_intention_to_treat"]
    original_runtime = original_stability["completed_condition_runtime"]
    lines.extend(
        [
            "",
            "Candidate completion is the mean successful fraction among the "
            "top five selected plans. Problem-level ITT completion is "
            f"**{original_primary['problem_level_completion']['baseline']}/24** "
            f"for baseline and "
            f"**{original_primary['problem_level_completion']['no_pipeline_stability']}/24** "
            "without stability.",
            f" Mean condition wall time among the 23 completed conditions is "
            f"**{original_runtime['baseline']['mean_s']:.1f} s** and "
            f"**{original_runtime['no_pipeline_stability']['mean_s']:.1f} s**, "
            "respectively. This condition timer excludes shared formulation and "
            "planner generation, but includes condition-specific scoring, "
            "selection, code generation, execution, repair, and final selection.",
        ]
    )
    sensitivity = result["original24_stability"][
        "both_condition_completed_sensitivity"
    ]
    lines.extend(
        [
            "",
            f"### Both-Condition-Completed Sensitivity "
            f"({sensitivity['problems']}/24)",
            "",
            "| Metric | Baseline | No stability | Delta | W/T/L |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    lines.extend(_stability_markdown_rows(sensitivity["metrics"]))

    coarse = result["original24_coarse_to_fine"]
    faster = coarse["faster_tie_slower"]
    rejected = coarse["coarse_rejections"]
    lines.extend(
        [
            "",
            "## Original24 Coarse-to-Fine Design B",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| Completed runtime pairs | {coarse['completed_pairs']}/24 |",
            f"| Mean runtime delta (direct - coarse) | "
            f"{coarse['mean_runtime_delta_s']:+.2f} s |",
            f"| Median runtime delta (direct - coarse) | "
            f"{coarse['median_runtime_delta_s']:+.2f} s |",
            f"| Runtime reduction vs direct dense | "
            f"{coarse['runtime_reduction_percent']:+.2f}% |",
            f"| Faster/tie/slower | "
            f"{faster['faster']}/{faster['tie']}/{faster['slower']} |",
            f"| Coarse rejections | "
            f"{rejected['rejected']}/{rejected['evaluated']} |",
            f"| ITT branch completion (coarse/direct) | "
            f"{coarse['intention_to_treat_completion']['coarse_to_dense']}/24 / "
            f"{coarse['intention_to_treat_completion']['direct_dense']}/24 |",
            f"| Quality pass (coarse/direct) | "
            f"{coarse['quality_pass']['coarse_to_dense']}/24 / "
            f"{coarse['quality_pass']['direct_dense']}/24 |",
            "",
            "Runtime is total branch wall time per problem across all selected "
            "plans. It includes coarse/dense solver attempts and Critic repair "
            "after branch entry, but excludes shared formulation, planning, "
            "selection, and initial code generation.",
            "",
            "## AutoNumerics vs Direct GPT",
            "",
            "| PDE | Metric | AutoNumerics | GPT-4.1 median (success/3) | "
            "GPT-5.5 median (success/3) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in result["direct_gpt"]["rows"]:
        direct_cells = []
        for model in ("gpt-4.1", "gpt-5.5"):
            value = row["direct"][model]
            diagnostic = value["median_diagnostic"]
            direct_cells.append(
                (
                    f"{_scientific(diagnostic)} "
                    f"({value['successful_runs']}/3)"
                )
                if diagnostic is not None
                else "failed (0/3)"
            )
        lines.append(
            f"| {_markdown_name(row['display_name'])} | "
            f"{_metric_label(row['metric_name']).replace('$', '')} | "
            f"{_scientific(row['autonumerics']['diagnostic'])} | "
            f"{direct_cells[0]} | {direct_cells[1]} |"
        )
    lines.extend(
        [
            "",
            "Direct-model values are medians over successful runs only. A "
            "per-problem advantage based on one successful run out of three "
            "should be interpreted cautiously.",
            f"GPT-4.1 produced usable diagnostics in "
            f"**{sum(row['direct']['gpt-4.1']['successful_runs'] for row in result['direct_gpt']['rows'])}/72** "
            f"attempts and on "
            f"**{result['direct_gpt']['comparison_counts_on_valid_direct_results']['gpt-4.1']['valid']}/24** "
            f"problems; GPT-5.5 produced "
            f"**{sum(row['direct']['gpt-5.5']['successful_runs'] for row in result['direct_gpt']['rows'])}/72** "
            f"and **{result['direct_gpt']['comparison_counts_on_valid_direct_results']['gpt-5.5']['valid']}/24**, "
            f"respectively.",
            "",
            "## CodePDE-Derived Five-Problem Evaluation",
            "",
            "| PDE | Diagnostic | Selected plan | Candidates evaluated |",
            "|---|---:|---|---:|",
        ]
    )
    for row in result["codepde5"]["rows"]:
        if not row["reportable"]:
            continue
        lines.append(
            f"| {_markdown_name(row['display_name'])} | "
            f"{_scientific(row['term_balanced_relative_residual'])} | "
            f"`{row['selected_plan_id']}` | "
            f"{row['reevaluated_candidate_count']} |"
        )
    lines.extend(
        [
            "",
            "Four diagnostics are reportable and use the evaluator-owned "
            "term-balanced residual. Darcy 2D is excluded because the "
            "reconstructed coefficient is not positivity-preserving; its raw "
            "evaluation record is retained for traceability. The reportable "
            "values are not nRMSE and must not be numerically compared with "
            "the published CodePDE nRMSE columns.",
            "",
            "## Hard25 Ablations",
            "",
            "The authoritative Hard25 tables are generated in "
            "`../aggregates/hard25_execution_only/"
            "hard25_execution_only_tables.tex`. Hard25 residual-quality counts "
            "are intentionally omitted.",
            "",
        ]
    )
    return "\n".join(lines)


def _latex_stability_rows(metrics: dict[str, Any]) -> str:
    labels = {
        "execution_stability_rate": "Mean candidate completion",
        "restart_penalized_stability_rate":
            "Mean restart-penalized execution score",
        "num_successful_candidate_plans": "Mean successful plans (of 5)",
    }
    rows = []
    for field, label in labels.items():
        value = metrics[field]
        rows.append(
            f"{label} & {value['baseline']:.4f} & "
            f"{value['no_pipeline_stability']:.4f} & "
            f"{value['delta']:+.4f} & "
            f"{value['wins']}/{value['ties']}/{value['losses']} \\\\"
        )
    return "\n".join(rows)


def _render_latex(result: dict[str, Any]) -> str:
    main_rows = []
    for row in result["original24_main"]["rows"]:
        main_rows.append(
            f"{row['display_name']} & {_latex_scientific(row['metric'])} & "
            f"{_metric_label(row['metric_name'])} & {row['runtime_s']:.1f} \\\\"
        )

    primary = result["original24_stability"]["primary_intention_to_treat"]
    sensitivity = result["original24_stability"][
        "both_condition_completed_sensitivity"
    ]
    coarse = result["original24_coarse_to_fine"]
    faster = coarse["faster_tie_slower"]
    rejected = coarse["coarse_rejections"]
    direct_counts = result["direct_gpt"][
        "comparison_counts_on_valid_direct_results"
    ]
    gpt41_successes = sum(
        row["direct"]["gpt-4.1"]["successful_runs"]
        for row in result["direct_gpt"]["rows"]
    )
    gpt55_successes = sum(
        row["direct"]["gpt-5.5"]["successful_runs"]
        for row in result["direct_gpt"]["rows"]
    )

    direct_rows = []
    for row in result["direct_gpt"]["rows"]:
        values = []
        for model in ("gpt-4.1", "gpt-5.5"):
            direct = row["direct"][model]
            if direct["median_diagnostic"] is None:
                values.append("failed (0/3)")
            else:
                values.append(
                    f"{_latex_scientific(direct['median_diagnostic'])} "
                    f"({direct['successful_runs']}/3)"
                )
        direct_rows.append(
            f"{row['display_name']} & {_metric_label(row['metric_name'])} & "
            f"{_latex_scientific(row['autonumerics']['diagnostic'])} & "
            f"{values[0]} & {values[1]} \\\\"
        )

    codepde_rows = []
    for row in result["codepde5"]["rows"]:
        if not row["reportable"]:
            continue
        codepde_rows.append(
            f"{row['display_name']} & "
            f"{_latex_scientific(row['term_balanced_relative_residual'])} & "
            f"\\texttt{{{_latex_escape_plan(row['selected_plan_id'])}}} & "
            f"{row['reevaluated_candidate_count']} \\\\"
        )

    return f"""% Generated from evaluator-side result summaries.
% Requires booktabs and graphicx.
\\begin{{table*}}[t]
\\centering
\\scriptsize
\\caption{{Original24 main-pipeline results under the final metric policy.
Runtime covers only the
successful fresh-code restart round of the selected candidate, from that
round's initial code generation through coarse/dense execution and Critic
repair; earlier failed restart rounds and shared pipeline stages are excluded.
Residual-only problems use the evaluator-owned term-balanced relative
residual.}}
\\label{{tab:original24-main-final}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lrlr}}
\\toprule
PDE & Selected diagnostic & Metric & Successful-round runtime (s) \\\\
\\midrule
{chr(10).join(main_rows)}
\\bottomrule
\\end{{tabular}}
}}
\\end{{table*}}

\\begin{{table}}[t]
\\centering
\\caption{{Original24 stability-awareness ablation. The primary panel retains
all 24 problems and assigns zero completion to failed, timed-out, or
zero-success conditions;
the sensitivity panel retains the {sensitivity['problems']} problems completed
by both conditions. Candidate completion is the mean successful fraction among
the top five selected plans.}}
\\label{{tab:original24-stability-final}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lrrrr}}
\\toprule
Metric & Baseline & No stability & $\\Delta$ & W/T/L \\\\
\\midrule
\\multicolumn{{5}}{{l}}{{\\emph{{Primary intention-to-treat (24/24)}}}} \\\\
{_latex_stability_rows(primary['metrics'])}
\\midrule
\\multicolumn{{5}}{{l}}{{\\emph{{Both-condition-completed sensitivity
({sensitivity['problems']}/24)}}}} \\\\
{_latex_stability_rows(sensitivity['metrics'])}
\\bottomrule
\\end{{tabular}}
}}
\\par\\smallskip
\\footnotesize Problem-level ITT completion is
{primary['problem_level_completion']['baseline']}/24 for the baseline and
{primary['problem_level_completion']['no_pipeline_stability']}/24 without
stability. Mean wall time among completed conditions is
{result['original24_stability']['completed_condition_runtime']['baseline']['mean_s']:.1f}\\,s
and
{result['original24_stability']['completed_condition_runtime']['no_pipeline_stability']['mean_s']:.1f}\\,s,
respectively; this timer excludes shared formulation and planner generation but
includes condition-specific scoring, selection, code generation, execution,
repair, and final selection.
\\end{{table}}

\\begin{{table}}[t]
\\centering
\\caption{{Original24 coarse-to-fine Design~B results. Runtime statistics use
the {coarse['completed_pairs']}/24 problems completed by both branches. Each
branch timer includes coarse/dense solver attempts and Critic repairs from the
shared initial code, but excludes shared formulation, planning, selection, and
initial code generation.}}
\\label{{tab:original24-coarse-final}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lr}}
\\toprule
Metric & Result \\\\
\\midrule
Completed runtime pairs & {coarse['completed_pairs']}/24 \\\\
Mean runtime delta (direct $-$ coarse) & {coarse['mean_runtime_delta_s']:+.2f}\\,s \\\\
Median runtime delta (direct $-$ coarse) & {coarse['median_runtime_delta_s']:+.2f}\\,s \\\\
Runtime reduction vs. direct dense & {coarse['runtime_reduction_percent']:+.2f}\\% \\\\
Faster/tie/slower & {faster['faster']}/{faster['tie']}/{faster['slower']} \\\\
Coarse rejections & {rejected['rejected']}/{rejected['evaluated']} \\\\
ITT completion (coarse/direct) &
{coarse['intention_to_treat_completion']['coarse_to_dense']}/24 /
{coarse['intention_to_treat_completion']['direct_dense']}/24 \\\\
Quality pass (coarse/direct) &
{coarse['quality_pass']['coarse_to_dense']}/24 /
{coarse['quality_pass']['direct_dense']}/24 \\\\
\\bottomrule
\\end{{tabular}}
}}
\\end{{table}}

\\begin{{table*}}[t]
\\centering
\\scriptsize
\\caption{{AutoNumerics and direct-model diagnostics on Original24. AutoNumerics
reports one frozen selected result. Direct-model entries are medians over
successful runs among three independent replicates; entries based on only one
successful run should be interpreted cautiously. Lower is better within each
row.}}
\\label{{tab:direct-baseline-results}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{llrrr}}
\\toprule
PDE & Metric & AutoNumerics & GPT-4.1 median (success/3) &
GPT-5.5 median (success/3) \\\\
\\midrule
{chr(10).join(direct_rows)}
\\bottomrule
\\end{{tabular}}
}}
\\par\\smallskip
\\footnotesize GPT-4.1 produced {gpt41_successes}/72 usable runs across
{direct_counts['gpt-4.1']['valid']}/24 problems; AutoNumerics had the lower
diagnostic on {direct_counts['gpt-4.1']['autonumerics_lower']}/{direct_counts['gpt-4.1']['valid']}
comparable problems. GPT-5.5 produced
{gpt55_successes}/72 usable runs across
{direct_counts['gpt-5.5']['valid']}/24 problems; AutoNumerics was lower on
{direct_counts['gpt-5.5']['autonumerics_lower']}/{direct_counts['gpt-5.5']['valid']},
GPT-5.5 on
{direct_counts['gpt-5.5']['direct_lower']}/{direct_counts['gpt-5.5']['valid']},
with
{direct_counts['gpt-5.5']['ties']} ties.
\\end{{table*}}

\\begin{{table*}}[t]
\\centering
\\scriptsize
\\caption{{Evaluator-owned diagnostics for four reportable CodePDE-derived
problems. Values are term-balanced relative residuals and are not directly
comparable to the published CodePDE nRMSE values. Darcy is excluded because
the reconstructed coefficient is not positivity-preserving; its raw
evaluation record is retained. The compressible Navier--Stokes row uses the
specified $\\gamma=5/3$ and includes four parameter-consistent candidates.}}
\\label{{tab:codepde5-residual}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lrlr}}
\\toprule
PDE & Diagnostic & Selected plan & Candidates \\\\
\\midrule
{chr(10).join(codepde_rows)}
\\bottomrule
\\end{{tabular}}
}}
\\end{{table*}}
"""


def run(paper_root: Path, output_root: Path, overwrite: bool = False) -> Path:
    paper_root = paper_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_root}")

    residual_root = paper_root / "residual_evaluation"
    quality_path = (
        residual_root
        / "aggregates"
        / "original24_quality"
        / "original24_quality_summary.json"
    )
    direct_path = (
        residual_root
        / "evaluations"
        / "direct_gpt_original24"
        / "summary.json"
    )
    codepde_path = (
        residual_root
        / "evaluations"
        / "codepde5"
        / "summary.json"
    )
    hard_path = (
        residual_root
        / "aggregates"
        / "hard25_execution_only"
        / "hard25_execution_only_summary.json"
    )
    source_paths = [quality_path, direct_path, codepde_path, hard_path]
    source_paths.extend(
        sorted(paper_root.joinpath("direct_gpt_baselines").glob("*/summary.json"))
    )
    source_paths.extend(
        sorted(
            paper_root.joinpath("original24_main_pipeline").glob(
                "*/evaluated_plans.json"
            )
        )
    )
    source_paths.extend(
        sorted(
            paper_root.joinpath("original24_stability_ablation").glob(
                "*/*/run_summary.json"
            )
        )
    )
    source_paths.extend(
        sorted(
            paper_root.joinpath("original24_coarse_to_fine_ablation").glob(
                "*/run_summary.json"
            )
        )
    )
    source_paths.append(
        paper_root
        / "original24_stability_ablation"
        / "failure_accounting"
        / "helmholtz_5d_dirichlet_prod_sin.json"
    )
    source_paths = sorted(set(source_paths))
    before = {str(path): _sha256(path) for path in source_paths}

    quality = _read_json(quality_path)
    main_rows = _load_original24_main(paper_root, quality)
    codepde_rows = _load_codepde5(_read_json(codepde_path))
    result = {
        "scope": "Final experiment summary tables",
        "metric_policy": {
            "residual_formula": (
                "||sum_j T_j(u_h) - f||_L2 / "
                "(sum_j ||T_j(u_h)||_L2 + ||f||_L2 + 1e-12)"
            ),
            "quality_threshold": 1.0e-2,
            "lower_is_better": True,
        },
        "original24_main": {
            "rows": main_rows,
            "quality_pass": int(
                quality["aggregates"]["original24_main"]["quality_pass"]
            ),
            "total": 24,
        },
        "original24_stability": _load_original24_stability(paper_root),
        "original24_coarse_to_fine": _load_original24_coarse(
            paper_root,
            quality,
        ),
        "direct_gpt": _load_direct_gpt(
            paper_root,
            main_rows,
            _read_json(direct_path),
        ),
        "codepde5": {
            "rows": codepde_rows,
            "reportable_count": sum(row["reportable"] for row in codepde_rows),
            "excluded_count": sum(
                not row["reportable"] for row in codepde_rows
            ),
            "metric_name": "term_balanced_relative_residual",
            "published_codepde_nrmse_comparable": False,
        },
        "hard25": _read_json(hard_path),
        "frozen_source_manifest_before": before,
    }
    after = {str(path): _sha256(path) for path in source_paths}
    result["frozen_source_manifest_after"] = after
    result["frozen_sources_unchanged"] = before == after
    if not result["frozen_sources_unchanged"]:
        raise RuntimeError("A frozen source changed while generating tables")
    result = _portable_paths(result, paper_root.parents[1])

    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "summary_tables.json"
    _write_json(output_path, result)
    (output_root / "summary_tables.md").write_text(
        _render_markdown(result),
        encoding="utf-8",
    )
    latex = _render_latex(result)
    hard_latex = (
        residual_root
        / "aggregates"
        / "hard25_execution_only"
        / "hard25_execution_only_tables.tex"
    ).read_text(encoding="utf-8")
    (output_root / "summary_tables.tex").write_text(
        latex,
        encoding="utf-8",
    )
    (output_root / "all_summary_tables.tex").write_text(
        latex + "\n" + hard_latex,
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
            / "tables"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(run(**vars(args)))


if __name__ == "__main__":
    main()
