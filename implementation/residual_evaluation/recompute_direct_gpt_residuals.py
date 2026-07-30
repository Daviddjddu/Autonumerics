#!/usr/bin/env python3
"""Recompute Direct GPT ordinary residuals without modifying frozen artifacts."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from pde_spec_sanitizer import strip_evaluator_only_solution_data
from recompute_term_balanced_residuals import (
    NORMALIZATION_EPSILON,
    evaluate_solver_source,
)


RESIDUAL_PROBLEMS = (
    "burgers_1d_viscous_periodic",
    "cahn_hilliard_1d_periodic",
    "gray_scott_2d_periodic",
)
FORMULA = (
    "||sum_j T_j(u_h) - f||_L2 / "
    "(sum_j ||T_j(u_h)||_L2 + ||f||_L2 + eps)"
)
TIME_START_NAMES = {"t0", "t_start", "start_time", "initial_time"}
TIME_FINAL_NAMES = {"t1", "tf", "t_final", "final_time", "end_time"}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        str(path): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".DS_Store"
    }


def _flatten_result(record: dict[str, Any]) -> dict[str, Any]:
    metrics = record.get("metrics")
    if isinstance(metrics, dict):
        return {
            **{key: value for key, value in record.items() if key != "metrics"},
            **metrics,
        }
    return record


def _numeric_literal(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        value = float(node.operand.value)
        return -value if isinstance(node.op, ast.USub) else value
    return None


def _time_span_expression() -> ast.expr:
    return ast.parse(
        'pde_spec.get("t_span", pde_spec.get("time_span"))',
        mode="eval",
    ).body


class _DeclaredTimeSpanAdapter(ast.NodeTransformer):
    """Parameterize only literal time assignments matching the frozen spec."""

    def __init__(self, t0: float, tf: float) -> None:
        self.t0 = t0
        self.tf = tf
        self.replacements: list[dict[str, Any]] = []

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        if len(node.targets) != 1:
            return node
        target = node.targets[0]

        if (
            isinstance(target, (ast.Tuple, ast.List))
            and len(target.elts) == 2
            and all(isinstance(item, ast.Name) for item in target.elts)
            and isinstance(node.value, (ast.Tuple, ast.List))
            and len(node.value.elts) == 2
        ):
            start_name = target.elts[0].id
            final_name = target.elts[1].id
            start_value = _numeric_literal(node.value.elts[0])
            final_value = _numeric_literal(node.value.elts[1])
            if (
                start_name in TIME_START_NAMES
                and final_name in TIME_FINAL_NAMES
                and start_value is not None
                and final_value is not None
                and math.isclose(start_value, self.t0, abs_tol=1.0e-12)
                and math.isclose(final_value, self.tf, abs_tol=1.0e-12)
            ):
                node.value = _time_span_expression()
                self.replacements.append(
                    {
                        "line": getattr(node, "lineno", None),
                        "targets": [start_name, final_name],
                        "frozen_literal": [start_value, final_value],
                        "replacement": "pde_spec t_span",
                    }
                )
                return node

        if isinstance(target, ast.Name) and target.id in TIME_FINAL_NAMES:
            final_value = _numeric_literal(node.value)
            if final_value is not None and math.isclose(
                final_value, self.tf, abs_tol=1.0e-12
            ):
                node.value = ast.Subscript(
                    value=_time_span_expression(),
                    slice=ast.Constant(value=-1),
                    ctx=ast.Load(),
                )
                self.replacements.append(
                    {
                        "line": getattr(node, "lineno", None),
                        "targets": [target.id],
                        "frozen_literal": [final_value],
                        "replacement": "pde_spec final time",
                    }
                )
        return node


def _parameterize_declared_time_span(
    solver_source: str,
    pde_spec: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    span = pde_spec.get("t_span", pde_spec.get("time_span"))
    if not isinstance(span, (list, tuple)) or len(span) < 2:
        raise ValueError("Cannot adapt solver without a two-value PDE time span")
    tree = ast.parse(solver_source)
    adapter = _DeclaredTimeSpanAdapter(float(span[0]), float(span[-1]))
    adapted_tree = adapter.visit(tree)
    ast.fix_missing_locations(adapted_tree)
    if not adapter.replacements:
        return solver_source, {
            "applied": False,
            "reason": "no matching literal time-span assignment",
            "replacements": [],
        }
    adapted_source = ast.unparse(adapted_tree) + "\n"
    return adapted_source, {
        "applied": True,
        "rule": (
            "Replace only literal time-span assignments whose variable names "
            "denote time bounds and whose values exactly match the frozen PDE spec."
        ),
        "replacements": adapter.replacements,
        "adapted_source_sha256": _sha256_text(adapted_source),
        "frozen_source_modified": False,
    }


def _model_name(replicate: str) -> str:
    if replicate.startswith("gpt4.1_"):
        return "gpt-4.1"
    if replicate.startswith("gpt5.5_"):
        return "gpt-5.5"
    raise ValueError(f"Unrecognized Direct GPT replicate: {replicate}")


def _eligible(row: dict[str, Any]) -> bool:
    return (
        row.get("status") == "success"
        and row.get("l2_error") is None
        and row.get("relative_residual") is not None
    )


def _discover_candidates(source_root: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for replicate_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
        summary_path = replicate_dir / "summary.json"
        if not summary_path.is_file():
            continue
        summary = _read_json(summary_path)
        if not isinstance(summary, list):
            raise ValueError(f"Expected list summary: {summary_path}")
        rows = {
            str(row.get("problem_id")): _flatten_result(row)
            for row in summary
            if isinstance(row, dict) and row.get("problem_id")
        }
        for problem_id in RESIDUAL_PROBLEMS:
            row = rows.get(problem_id)
            if row is None or not _eligible(row):
                continue
            run_dir = replicate_dir / "runs" / problem_id
            required = {
                "solver_spec": run_dir / "solver_visible_pde_spec.json",
                "evaluator_spec": run_dir / "evaluator_only_pde_spec.json",
                "plan": run_dir / "direct_plan.json",
                "code": run_dir / "generated_solver.py",
                "result": run_dir / "result.json",
            }
            missing = [str(path) for path in required.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing Direct GPT artifacts for {replicate_dir.name}/{problem_id}: "
                    + ", ".join(missing)
                )
            candidates.append(
                {
                    "replicate": replicate_dir.name,
                    "model": _model_name(replicate_dir.name),
                    "problem_id": problem_id,
                    "summary_path": summary_path,
                    "run_dir": run_dir,
                    "paths": required,
                    "frozen_row": row,
                }
            )
    return candidates


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aggregates = []
    for model in ("gpt-4.1", "gpt-5.5"):
        for problem_id in RESIDUAL_PROBLEMS:
            matching = [
                row
                for row in rows
                if row["model"] == model and row["problem_id"] == problem_id
            ]
            values = [
                float(row["term_balanced_relative_residual"])
                for row in matching
                if row["residual_metric_status"] == "success"
            ]
            aggregates.append(
                {
                    "model": model,
                    "problem_id": problem_id,
                    "execution_success_count": len(matching),
                    "metric_valid_count": len(values),
                    "metric_invalid_count": len(matching) - len(values),
                    "term_balanced_relative_residual_values": values,
                    "median_term_balanced_relative_residual": (
                        statistics.median(values) if values else None
                    ),
                }
            )
    return aggregates


def run(
    *,
    source_root: Path,
    output_root: Path,
    timeout_s: int,
) -> Path:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output_root.exists():
        raise FileExistsError(f"Output run already exists: {output_root}")

    candidates = _discover_candidates(source_root)
    if len(candidates) != 13:
        raise RuntimeError(
            f"Expected 13 frozen Direct GPT residual-only successes, found "
            f"{len(candidates)}"
        )

    frozen_before = _hash_tree(source_root)
    output_root.mkdir(parents=True)
    _write_json(output_root / "frozen_manifest_before.json", frozen_before)

    rows: list[dict[str, Any]] = []
    total = len(candidates)
    for index, candidate in enumerate(candidates, 1):
        replicate = candidate["replicate"]
        problem_id = candidate["problem_id"]
        paths = candidate["paths"]
        print(
            f"[DirectGPTResidual] {index}/{total} | {replicate}/{problem_id}",
            flush=True,
        )

        solver_spec = _read_json(paths["solver_spec"])
        sanitized_spec = strip_evaluator_only_solution_data(solver_spec)
        if sanitized_spec != solver_spec:
            raise ValueError(
                f"Solver-visible PDE spec still contains evaluator-only solution "
                f"data: {paths['solver_spec']}"
            )
        plan = _read_json(paths["plan"])
        solver_source = paths["code"].read_text(encoding="utf-8")
        evaluation = evaluate_solver_source(
            problem_id=problem_id,
            pde_spec=solver_spec,
            plan=plan,
            solver_source=solver_source,
            timeout_s=timeout_s,
        )
        initial_evaluation = evaluation
        time_adapter = {
            "applied": False,
            "reason": "initial replay honored the requested time horizon",
            "replacements": [],
        }
        if evaluation.get("status") == "previous_time_not_honored":
            adapted_source, time_adapter = _parameterize_declared_time_span(
                solver_source,
                solver_spec,
            )
            if time_adapter["applied"]:
                evaluation = evaluate_solver_source(
                    problem_id=problem_id,
                    pde_spec=solver_spec,
                    plan=plan,
                    solver_source=adapted_source,
                    timeout_s=timeout_s,
                )

        row = {
            "model": candidate["model"],
            "replicate": replicate,
            "problem_id": problem_id,
            "frozen_execution_status": candidate["frozen_row"]["status"],
            "frozen_runtime_s": candidate["frozen_row"].get("runtime_s"),
            "old_solver_reported_relative_residual": candidate["frozen_row"].get(
                "relative_residual"
            ),
            "new_metric_name": "independent_term_balanced_relative_residual",
            "formula": FORMULA,
            "normalization_epsilon": NORMALIZATION_EPSILON,
            "candidate_returned_residual_used": False,
            "solver_input": "solver_visible_pde_spec.json",
            "solution_leakage_check": "passed",
            "time_horizon_adapter": time_adapter,
            "initial_residual_replay_diagnostic": initial_evaluation,
            "source_artifacts": {
                name: {
                    "path": str(path),
                    "sha256": _sha256(path),
                }
                for name, path in paths.items()
            },
            "residual_metric_status": evaluation.get("status"),
            "term_balanced_relative_residual": evaluation.get(
                "term_balanced_relative_residual"
            ),
            "residual_replay_diagnostic": evaluation,
        }
        output_path = output_root / replicate / f"{problem_id}.json"
        _write_json(output_path, row)
        rows.append(row)
        print(
            f"[DirectGPTResidual] status={row['residual_metric_status']} "
            f"new={row['term_balanced_relative_residual']}",
            flush=True,
        )

    frozen_after = _hash_tree(source_root)
    unchanged = frozen_before == frozen_after
    _write_json(output_root / "frozen_manifest_after.json", frozen_after)
    summary = {
        "scope": "Direct GPT Original24 term-balanced residual evaluation",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "solver_generation_repeated": False,
        "external_model_calls": False,
        "frozen_artifacts_modified": False,
        "formula": FORMULA,
        "normalization_epsilon": NORMALIZATION_EPSILON,
        "candidate_returned_residual_used": False,
        "residual_problem_ids": list(RESIDUAL_PROBLEMS),
        "num_execution_success_candidates": len(rows),
        "num_metric_success": sum(
            row["residual_metric_status"] == "success" for row in rows
        ),
        "status_counts": {
            status: sum(row["residual_metric_status"] == status for row in rows)
            for status in sorted({row["residual_metric_status"] for row in rows})
        },
        "frozen_inputs_unchanged": unchanged,
        "model_problem_aggregates": _aggregate(rows),
        "results": rows,
    }
    _write_json(output_root / "summary.json", summary)
    if not unchanged:
        raise RuntimeError("Frozen Direct GPT artifacts changed during evaluation")
    return output_root


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Read-only evaluator-side residual replay for frozen Direct GPT "
            "Original24 outputs."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=repository_root / "results" / "paper_result_0711" / "direct_gpt_baselines",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            repository_root
            / "results"
            / "paper_result_0711"
            / "residual_evaluation"
            / "evaluations"
            / "direct_gpt_original24"
        ),
    )
    parser.add_argument("--timeout-s", type=int, default=120)
    args = parser.parse_args()
    output = run(**vars(args))
    print(f"[DirectGPTResidual] completed: {output}", flush=True)


if __name__ == "__main__":
    main()
