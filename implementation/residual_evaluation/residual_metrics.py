"""Shared evaluator-side residual metrics for AutoNumerics runners."""

from __future__ import annotations

from typing import Any

import numpy as np

from recompute_term_balanced_residuals import (
    NORMALIZATION_EPSILON,
    evaluate_solver_source,
)


TERM_BALANCED_METRIC_NAME = "evaluator_term_balanced_relative_residual"
LEGACY_METRIC_NAME = "legacy_solution_normalized_residual"


def _cell_measure(coords: dict[str, Any]) -> float:
    measure = 1.0
    found = False
    for name, values in coords.items():
        if name == "t" or values is None:
            continue
        array = np.asarray(values)
        if array.ndim != 1 or array.size < 2:
            continue
        measure *= float(np.mean(np.diff(array)))
        found = True
    return abs(measure) if found else 1.0


def _legacy_diagnostic(result: dict[str, Any]) -> dict[str, float | None]:
    residual = result.get("residual")
    if residual is None:
        return {"absolute_residual_l2": None, LEGACY_METRIC_NAME: None}

    residual_array = np.asarray(residual)
    if residual_array.ndim == 0:
        return {
            "absolute_residual_l2": None,
            LEGACY_METRIC_NAME: float(residual_array),
        }

    measure = _cell_measure(result.get("coords") or {})
    absolute = float(
        np.sqrt(np.sum(np.abs(residual_array.ravel()) ** 2) * measure)
    )
    solution = np.asarray(result.get("u", 0.0))
    solution_norm = float(
        np.sqrt(np.sum(np.abs(solution.ravel()) ** 2) * measure)
    )
    return {
        "absolute_residual_l2": absolute,
        LEGACY_METRIC_NAME: absolute / (solution_norm + NORMALIZATION_EPSILON),
    }


def compute_evaluator_residual_metrics(
    *,
    pde_spec: dict[str, Any],
    result: dict[str, Any],
    plan: dict[str, Any] | None,
    solver_source: str | None,
    timeout_s: int,
) -> tuple[dict[str, Any], str]:
    """Return an authoritative ordinary-PDE residual or an explicit status.

    Candidate-reported residuals are retained only as legacy diagnostics. They
    are never promoted to the authoritative relative residual.
    """
    legacy = _legacy_diagnostic(result)
    base = {
        "residual": None,
        "relative_residual": None,
        "term_balanced_relative_residual": None,
        "residual_metric_name": TERM_BALANCED_METRIC_NAME,
        "residual_metric_status": "unsupported",
        "normalization_epsilon": NORMALIZATION_EPSILON,
        LEGACY_METRIC_NAME: legacy[LEGACY_METRIC_NAME],
        "legacy_absolute_residual_l2": legacy["absolute_residual_l2"],
        "candidate_returned_residual_used": False,
    }

    problem_id = str(pde_spec.get("id") or "")
    if not problem_id:
        return base, "term-balanced residual unsupported: PDE specification has no id"
    if not solver_source or not plan:
        return base, "term-balanced residual unsupported: final solver source or plan is unavailable"

    evaluation = evaluate_solver_source(
        problem_id=problem_id,
        pde_spec=pde_spec,
        plan=plan,
        solver_source=solver_source,
        timeout_s=timeout_s,
    )
    status = str(evaluation.get("status") or "failed")
    if status != "success":
        base["residual_metric_status"] = status
        base["residual_metric_diagnostic"] = evaluation
        return base, f"term-balanced residual unavailable: {status}"

    value = evaluation.get("term_balanced_relative_residual")
    absolute = evaluation.get("absolute_residual_l2")
    if value is None:
        base["residual_metric_status"] = "missing_metric"
        base["residual_metric_diagnostic"] = evaluation
        return base, "term-balanced residual evaluator returned no metric"

    base.update(
        {
            "residual": absolute,
            "relative_residual": float(value),
            "term_balanced_relative_residual": float(value),
            "residual_metric_status": "success",
            "residual_metric_diagnostic": evaluation,
        }
    )
    return base, (
        "independently recomputed evaluator-side term-balanced residual; "
        "candidate-returned residual excluded"
    )
