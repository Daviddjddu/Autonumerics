#!/usr/bin/env python3
"""Read-only sidecar for independently recomputed term-balanced residuals.

This script handles the three ordinary residual-only PDEs in Original-24 and
their frozen stability/coarse-to-fine ablation candidates. It never reads the
candidate-provided residual field when computing the new metric.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from pde_spec_sanitizer import strip_evaluator_only_solution_data


ORIGINAL24_PROBLEMS = {
    "burgers_1d_viscous_periodic",
    "cahn_hilliard_1d_periodic",
    "gray_scott_2d_periodic",
}

CODEPDE5_PROBLEMS = {
    "codepde_advection_1d_periodic_beta01_data",
    "codepde_burgers_1d_viscous_periodic_data",
    "codepde_compressible_navier_stokes_1d_periodic_eta01_zeta01_gamma53_data",
    "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff",
    "codepde_reaction_diffusion_1d_periodic_nu05_rho10_data",
}

SUPPORTED_PROBLEMS = ORIGINAL24_PROBLEMS | CODEPDE5_PROBLEMS

NORMALIZATION_EPSILON = 1.0e-12

EXPERIMENT_ROOTS = {
    "original24_main": "paper_result_0711/original24_main_pipeline",
    "original24_stability": "paper_result_0711/original24_stability_ablation",
    "original24_coarse_to_fine": "paper_result_0711/original24_coarse_to_fine_ablation",
    "codepde5_main": "paper_result_0711/codepde_data_derived_5_main_pipeline",
}


@dataclass(frozen=True)
class Candidate:
    experiment: str
    problem_id: str
    condition: str | None
    problem_dir: Path
    pde_spec: dict[str, Any]
    item: dict[str, Any]
    code_path: Path


class _ExposeReturnedFields(ast.NodeTransformer):
    """Expose requested local fields without changing the frozen source file."""

    def __init__(self, fields: tuple[str, ...]) -> None:
        self.fields = fields
        self.in_solver = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        previous = self.in_solver
        self.in_solver = node.name == "solve_pde"
        node = self.generic_visit(node)
        self.in_solver = previous
        return node

    def visit_Return(self, node: ast.Return) -> ast.AST:
        node = self.generic_visit(node)
        if not self.in_solver or not isinstance(node.value, ast.Dict):
            return node
        existing = {
            key.value
            for key in node.value.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        for field in self.fields:
            if field in existing:
                continue
            node.value.keys.append(ast.Constant(value=field))
            node.value.values.append(
                ast.Call(
                    func=ast.Attribute(
                        value=ast.Call(
                            func=ast.Name(id="locals", ctx=ast.Load()),
                            args=[],
                            keywords=[],
                        ),
                        attr="get",
                        ctx=ast.Load(),
                    ),
                    args=[ast.Constant(value=field)],
                    keywords=[],
                )
            )
        return node


def _instrument_source(source: str, fields: tuple[str, ...]) -> str:
    tree = _ExposeReturnedFields(fields).visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _run_worker(task_path: Path) -> None:
    task = _read_json(task_path)
    output_path = Path(task["array_output"])
    namespace: dict[str, Any] = {"__name__": "__term_balanced_residual_sidecar__"}
    try:
        source = task["source"]
        capture_fields = tuple(task.get("capture_fields") or ())
        if capture_fields:
            source = _instrument_source(source, capture_fields)
        exec(compile(source, "<frozen_solver_sidecar>", "exec"), namespace)
        solve_pde = namespace.get("solve_pde")
        if not callable(solve_pde):
            raise RuntimeError("Frozen code does not define solve_pde")
        started = time.perf_counter()
        solver_pde_spec = strip_evaluator_only_solution_data(task["pde_spec"])
        result = solve_pde(solver_pde_spec, task["plan"])
        elapsed = time.perf_counter() - started
        if not isinstance(result, dict):
            raise TypeError("solve_pde did not return a dictionary")
        arrays: dict[str, np.ndarray] = {}
        requested_fields = set(task.get("capture_fields") or ())
        for key in sorted({"u", "v", "t"} | requested_fields):
            value = result.get(key)
            if value is not None:
                arrays[key] = np.asarray(value)
        for key, value in (result.get("coords") or {}).items():
            if value is not None:
                arrays[f"coord__{key}"] = np.asarray(value)
        np.savez_compressed(output_path, **arrays)
        print(
            json.dumps(
                {
                    "status": "success",
                    "solver_execution_seconds": elapsed,
                    "result_keys": sorted(result),
                    "saved_array_keys": sorted(arrays),
                }
            )
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                }
            )
        )


def _replay(
    code_path: Path,
    pde_spec: dict[str, Any],
    plan: dict[str, Any],
    *,
    timeout_s: int,
    capture_fields: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with tempfile.TemporaryDirectory(prefix="term_residual_replay_") as temporary:
        temporary_dir = Path(temporary)
        array_path = temporary_dir / "arrays.npz"
        task_path = temporary_dir / "task.json"
        task_path.write_text(
            json.dumps(
                {
                    "source": code_path.read_text(encoding="utf-8"),
                    "pde_spec": pde_spec,
                    "plan": plan,
                    "capture_fields": list(capture_fields),
                    "array_output": str(array_path),
                }
            ),
            encoding="utf-8",
        )
        try:
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "_worker", str(task_path)],
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "solver_execution_seconds": None}, {}
        try:
            status = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            status = {
                "status": "worker_failed",
                "worker_returncode": completed.returncode,
                "stderr": completed.stderr[-1000:],
            }
        arrays: dict[str, np.ndarray] = {}
        if status.get("status") == "success" and array_path.is_file():
            with np.load(array_path, allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in saved.files}
        status["worker_returncode"] = completed.returncode
        return status, arrays


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _uses_ordinary_solver_residual(problem_id: str, item: dict[str, Any]) -> bool:
    metrics = item.get("metrics") or {}
    return (
        problem_id in SUPPORTED_PROBLEMS
        and item.get("error") is None
        and metrics.get("l2_error") is None
        and metrics.get("relative_residual") is not None
    )


def _final_code(problem_dir: Path, plan_id: str, condition: str | None) -> Path | None:
    plan_dir = problem_dir / "code" / f"plan_{_safe_name(plan_id)}"
    if not plan_dir.is_dir():
        return None
    if condition == "direct_dense":
        patterns = (
            "direct_dense/code_direct_dense_R*_final.py",
            "direct_dense/code_Dense_R*_final.py",
        )
    elif condition == "coarse_to_dense":
        patterns = (
            "coarse_to_dense/code_coarse_to_dense_R*_final.py",
            "coarse_to_dense/code_Dense_R*_final.py",
        )
    else:
        patterns = ("saved_solver_Dense_R*_run.py", "code_Dense_R*_final.py")
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(plan_dir.glob(pattern))
    return sorted(set(matches))[-1] if matches else None


def _candidate(
    experiment: str,
    problem_id: str,
    condition: str | None,
    problem_dir: Path,
    pde_spec: dict[str, Any],
    item: dict[str, Any],
) -> Candidate | None:
    if not _uses_ordinary_solver_residual(problem_id, item):
        return None
    plan_id = item.get("plan_id")
    if not isinstance(plan_id, str):
        return None
    code_path = _final_code(problem_dir, plan_id, condition)
    if code_path is None:
        return None
    return Candidate(
        experiment=experiment,
        problem_id=problem_id,
        condition=condition,
        problem_dir=problem_dir,
        pde_spec=pde_spec,
        item=item,
        code_path=code_path,
    )


def _main_candidates(
    experiment: str,
    root: Path,
    problem_ids: set[str],
) -> Iterator[Candidate]:
    for problem_id in sorted(problem_ids):
        problem_dir = root / problem_id
        pde_path = problem_dir / "pde_spec.json"
        evaluated_path = problem_dir / "evaluated_plans.json"
        if not pde_path.is_file() or not evaluated_path.is_file():
            continue
        pde_spec = _read_json(pde_path)
        for item in _read_json(evaluated_path):
            value = _candidate(experiment, problem_id, None, problem_dir, pde_spec, item)
            if value is not None:
                yield value


def _stability_candidates(experiment: str, root: Path) -> Iterator[Candidate]:
    for condition_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if condition_dir.name == "failure_accounting":
            continue
        for problem_id in sorted(SUPPORTED_PROBLEMS):
            problem_dir = condition_dir / problem_id
            pde_path = problem_dir / "pde_spec.json"
            evaluated_path = problem_dir / "evaluated_plans.json"
            if not pde_path.is_file() or not evaluated_path.is_file():
                continue
            pde_spec = _read_json(pde_path)
            for item in _read_json(evaluated_path):
                value = _candidate(
                    experiment,
                    problem_id,
                    condition_dir.name,
                    problem_dir,
                    pde_spec,
                    item,
                )
                if value is not None:
                    yield value


def _coarse_candidates(experiment: str, root: Path) -> Iterator[Candidate]:
    for problem_id in sorted(SUPPORTED_PROBLEMS):
        problem_dir = root / problem_id
        pde_path = problem_dir / "pde_spec.json"
        if not pde_path.is_file():
            continue
        pde_spec = _read_json(pde_path)
        for branch in ("coarse_to_dense", "direct_dense"):
            evaluated_path = problem_dir / f"evaluated_plans_{branch}.json"
            if not evaluated_path.is_file():
                continue
            for item in _read_json(evaluated_path):
                value = _candidate(
                    experiment,
                    problem_id,
                    branch,
                    problem_dir,
                    pde_spec,
                    item,
                )
                if value is not None:
                    yield value


def _candidates(experiment: str, root: Path) -> list[Candidate]:
    if experiment == "original24_main":
        return list(_main_candidates(experiment, root, ORIGINAL24_PROBLEMS))
    if experiment == "codepde5_main":
        return list(_main_candidates(experiment, root, CODEPDE5_PROBLEMS))
    if experiment == "original24_stability":
        return list(_stability_candidates(experiment, root))
    return list(_coarse_candidates(experiment, root))


def _observed_final_time(arrays: dict[str, np.ndarray]) -> float | None:
    time_values = arrays.get("t")
    if time_values is None:
        time_values = arrays.get("coord__t")
    if time_values is None:
        return None
    flattened = np.asarray(time_values).reshape(-1)
    if flattened.size == 0:
        return None
    return float(flattened[-1])


def _candidate_dt(arrays: dict[str, np.ndarray], plan: dict[str, Any], final_time: float) -> float:
    time_values = arrays.get("t")
    if time_values is None:
        time_values = arrays.get("coord__t")
    if time_values is not None:
        flattened = np.asarray(time_values, dtype=float).reshape(-1)
        if flattened.size > 2:
            value = float(flattened[-1] - flattened[-2])
            if np.isfinite(value) and value > 0:
                return value

    def search(value: Any) -> float | None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() in {"dt", "delta_t", "time_step", "timestep"}:
                    try:
                        candidate = float(child)
                    except (TypeError, ValueError):
                        candidate = -1.0
                    if np.isfinite(candidate) and candidate > 0:
                        return candidate
            for child in value.values():
                found = search(child)
                if found is not None:
                    return found
        elif isinstance(value, list):
            for child in value:
                found = search(child)
                if found is not None:
                    return found
        return None

    return search(plan) or max(final_time * 1.0e-3, 1.0e-6)


def _set_final_time(value: Any, final_time: float) -> Any:
    copied = copy.deepcopy(value)

    def update(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in list(node.items()):
                lowered = key.lower()
                if lowered in {"final_time", "t_final", "end_time"}:
                    node[key] = final_time
                elif lowered in {"t_span", "time_span"} and isinstance(child, list) and len(child) == 2:
                    node[key] = [child[0], final_time]
                else:
                    update(child)
        elif isinstance(node, list):
            for child in node:
                update(child)

    update(copied)
    return copied


def _final_field(
    array: np.ndarray,
    time_values: np.ndarray | None,
    *,
    spatial_dimension: int,
) -> np.ndarray:
    value = np.asarray(array)
    if time_values is None or value.ndim <= spatial_dimension:
        return value
    times = np.asarray(time_values).reshape(-1)
    if times.size <= 1:
        return value
    if value.shape[0] == times.size:
        return value[-1]
    if value.shape[-1] == times.size:
        return value[..., -1]
    return value


def _time_values(arrays: dict[str, np.ndarray]) -> np.ndarray | None:
    value = arrays.get("t")
    if value is None:
        value = arrays.get("coord__t")
    return None if value is None else np.asarray(value)


def _extract_fields(problem_id: str, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "u" not in arrays:
        raise ValueError("Frozen solver replay did not return u")
    time_values = _time_values(arrays)
    raw_u = np.asarray(arrays["u"])
    if problem_id == "codepde_compressible_navier_stokes_1d_periodic_eta01_zeta01_gamma53_data":
        if raw_u.ndim >= 2 and raw_u.shape[0] == 3:
            return {
                "rho": _final_field(raw_u[0], time_values, spatial_dimension=1),
                "v": _final_field(raw_u[1], time_values, spatial_dimension=1),
                "p": _final_field(raw_u[2], time_values, spatial_dimension=1),
            }
        if raw_u.ndim >= 2 and raw_u.shape[-1] == 3:
            return {
                "rho": _final_field(raw_u[..., 0], time_values, spatial_dimension=1),
                "v": _final_field(raw_u[..., 1], time_values, spatial_dimension=1),
                "p": _final_field(raw_u[..., 2], time_values, spatial_dimension=1),
            }
        if all(name in arrays for name in ("rho", "v", "p")):
            return {
                name: _final_field(
                    np.asarray(arrays[name]),
                    time_values,
                    spatial_dimension=1,
                )
                for name in ("rho", "v", "p")
            }
        raise ValueError("Compressible Navier-Stokes replay did not expose rho, v, and p")

    if problem_id != "gray_scott_2d_periodic":
        return {"u": _final_field(raw_u, time_values, spatial_dimension=1)}

    if raw_u.ndim >= 3 and raw_u.shape[0] == 2:
        return {
            "u": _final_field(raw_u[0], time_values, spatial_dimension=2),
            "v": _final_field(raw_u[1], time_values, spatial_dimension=2),
        }
    if raw_u.ndim >= 3 and raw_u.shape[-1] == 2:
        return {
            "u": _final_field(raw_u[..., 0], time_values, spatial_dimension=2),
            "v": _final_field(raw_u[..., 1], time_values, spatial_dimension=2),
        }
    fields = {"u": _final_field(raw_u, time_values, spatial_dimension=2)}
    if "v" in arrays:
        fields["v"] = _final_field(
            np.asarray(arrays["v"]),
            time_values,
            spatial_dimension=2,
        )
    if "v" not in fields:
        raise ValueError("Gray-Scott replay did not expose both u and v")
    return fields


def _coordinate(arrays: dict[str, np.ndarray], name: str) -> np.ndarray:
    value = arrays.get(f"coord__{name}")
    if value is None:
        raise ValueError(f"Frozen solver replay did not return {name} coordinates")
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size < 5 or not np.all(np.diff(result) > 0):
        raise ValueError(f"Invalid {name} coordinate array")
    return result


def _trim_periodic_endpoint_1d(
    values: list[np.ndarray], coordinate: np.ndarray, bounds: tuple[float, float]
) -> tuple[list[np.ndarray], np.ndarray]:
    lower, upper = bounds
    tolerance = max(1.0e-10, abs(upper - lower) * 1.0e-8)
    if abs(coordinate[0] - lower) <= tolerance and abs(coordinate[-1] - upper) <= tolerance:
        return [np.asarray(value)[..., :-1] for value in values], coordinate[:-1]
    return [np.asarray(value) for value in values], coordinate


def _trim_periodic_endpoint_2d(
    values: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = bounds
    trim_x = abs(x[0] - x0) <= 1.0e-10 and abs(x[-1] - x1) <= max(1.0e-10, abs(x1 - x0) * 1.0e-8)
    trim_y = abs(y[0] - y0) <= 1.0e-10 and abs(y[-1] - y1) <= max(1.0e-10, abs(y1 - y0) * 1.0e-8)
    processed = []
    for value in values:
        array = np.asarray(value)
        if array.shape == (len(y), len(x)):
            processed.append(array[: -1 if trim_y else None, : -1 if trim_x else None])
        elif array.shape == (len(x), len(y)):
            processed.append(array[: -1 if trim_x else None, : -1 if trim_y else None])
        else:
            raise ValueError(f"2D field shape {array.shape} does not match x/y coordinates")
    return processed, x[:-1] if trim_x else x, y[:-1] if trim_y else y


def _d1_periodic(values: np.ndarray, spacing: float, axis: int = -1) -> np.ndarray:
    return (np.roll(values, -1, axis=axis) - np.roll(values, 1, axis=axis)) / (2.0 * spacing)


def _d2_periodic(values: np.ndarray, spacing: float, axis: int = -1) -> np.ndarray:
    return (
        np.roll(values, -1, axis=axis)
        - 2.0 * values
        + np.roll(values, 1, axis=axis)
    ) / spacing**2


def _l2(values: np.ndarray, cell_measure: float) -> float:
    return float(np.sqrt(np.sum(np.abs(np.asarray(values)) ** 2) * cell_measure))


def _balanced_metric(
    residual: np.ndarray,
    terms: dict[str, np.ndarray],
    cell_measure: float,
) -> dict[str, Any]:
    residual_norm = _l2(residual, cell_measure)
    term_norms = {name: _l2(value, cell_measure) for name, value in terms.items()}
    denominator = sum(term_norms.values()) + NORMALIZATION_EPSILON
    return {
        "term_balanced_relative_residual": residual_norm / denominator,
        "absolute_residual_l2": residual_norm,
        "normalization_denominator": denominator,
        "normalization_epsilon": NORMALIZATION_EPSILON,
        "term_l2_norms": term_norms,
    }


def _evaluate_burgers(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    x = _coordinate(arrays, "x")
    bounds = tuple((pde_spec.get("domain") or {}).get("bounds", {}).get("x", [x[0], x[-1]]))
    (u, u_previous), x = _trim_periodic_endpoint_1d(
        [current["u"], previous["u"]], x, (float(bounds[0]), float(bounds[1]))
    )
    if u.shape != u_previous.shape or u.ndim != 1 or u.size != x.size:
        raise ValueError("Burgers current/previous fields are not aligned 1D arrays")
    dx = float(np.mean(np.diff(x)))
    viscosity = float((pde_spec.get("parameters") or {})["nu"])
    terms = {
        "u_t": (u - u_previous) / delta_t,
        "u_times_u_x": u * _d1_periodic(u, dx),
        "minus_nu_u_xx": -viscosity * _d2_periodic(u, dx),
    }
    return _balanced_metric(sum(terms.values()), terms, dx)


def _evaluate_cahn_hilliard(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    x = _coordinate(arrays, "x")
    bounds = tuple((pde_spec.get("domain") or {}).get("bounds", {}).get("x", [x[0], x[-1]]))
    (u, u_previous), x = _trim_periodic_endpoint_1d(
        [current["u"], previous["u"]], x, (float(bounds[0]), float(bounds[1]))
    )
    if u.shape != u_previous.shape or u.ndim != 1 or u.size != x.size:
        raise ValueError("Cahn-Hilliard current/previous fields are not aligned 1D arrays")
    dx = float(np.mean(np.diff(x)))
    epsilon = float((pde_spec.get("parameters") or {})["eps"])
    u_xx = _d2_periodic(u, dx)
    terms = {
        "u_t": (u - u_previous) / delta_t,
        "eps2_u_xxxx": epsilon**2 * _d2_periodic(u_xx, dx),
        "u3_minus_u_xx": _d2_periodic(u**3 - u, dx),
    }
    return _balanced_metric(sum(terms.values()), terms, dx)


def _evaluate_gray_scott(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    x = _coordinate(arrays, "x")
    y = _coordinate(arrays, "y")
    bounds_data = (pde_spec.get("domain") or {}).get("bounds", {})
    x_bounds = bounds_data.get("x", [x[0], x[-1]])
    y_bounds = bounds_data.get("y", [y[0], y[-1]])
    values, x, y = _trim_periodic_endpoint_2d(
        [current["u"], current["v"], previous["u"], previous["v"]],
        x,
        y,
        (float(x_bounds[0]), float(x_bounds[1]), float(y_bounds[0]), float(y_bounds[1])),
    )
    u, v, u_previous, v_previous = values
    if any(value.shape != u.shape for value in values):
        raise ValueError("Gray-Scott current/previous fields are not aligned")
    if u.shape == (len(y), len(x)):
        x_axis, y_axis = 1, 0
    elif u.shape == (len(x), len(y)):
        x_axis, y_axis = 0, 1
    else:
        raise ValueError("Gray-Scott field shape does not match x/y coordinates")
    dx = float(np.mean(np.diff(x)))
    dy = float(np.mean(np.diff(y)))
    parameters = pde_spec.get("parameters") or {}
    d_u = float(parameters["D_u"])
    d_v = float(parameters["D_v"])
    feed = float(parameters["F"])
    kill = float(parameters["k"])
    lap_u = _d2_periodic(u, dx, axis=x_axis) + _d2_periodic(u, dy, axis=y_axis)
    lap_v = _d2_periodic(v, dx, axis=x_axis) + _d2_periodic(v, dy, axis=y_axis)
    uv2 = u * v**2
    u_terms = {
        "u_t": (u - u_previous) / delta_t,
        "minus_Du_laplacian_u": -d_u * lap_u,
        "u_v2": uv2,
        "minus_feed_one_minus_u": -feed * (1.0 - u),
    }
    v_terms = {
        "v_t": (v - v_previous) / delta_t,
        "minus_Dv_laplacian_v": -d_v * lap_v,
        "minus_u_v2": -uv2,
        "feed_plus_kill_times_v": (feed + kill) * v,
    }
    cell_measure = dx * dy
    u_metric = _balanced_metric(sum(u_terms.values()), u_terms, cell_measure)
    v_metric = _balanced_metric(sum(v_terms.values()), v_terms, cell_measure)
    combined = math.sqrt(
        (
            u_metric["term_balanced_relative_residual"] ** 2
            + v_metric["term_balanced_relative_residual"] ** 2
        )
        / 2.0
    )
    return {
        "term_balanced_relative_residual": combined,
        "equation_metrics": {"u_equation": u_metric, "v_equation": v_metric},
        "complete_system_field_coverage": True,
    }


def _prepare_periodic_scalar_1d(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    x = _coordinate(arrays, "x")
    bounds = tuple((pde_spec.get("domain") or {}).get("bounds", {}).get("x", [x[0], x[-1]]))
    (u, u_previous), x = _trim_periodic_endpoint_1d(
        [current["u"], previous["u"]],
        x,
        (float(bounds[0]), float(bounds[1])),
    )
    if u.shape != u_previous.shape or u.ndim != 1 or u.size != x.size:
        raise ValueError("Current/previous scalar fields are not aligned 1D arrays")
    return u, u_previous, x, float(np.mean(np.diff(x)))


def _evaluate_codepde_advection(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    u, u_previous, _, dx = _prepare_periodic_scalar_1d(
        current, previous, arrays, pde_spec
    )
    beta = float((pde_spec.get("parameters") or {})["beta"])
    terms = {
        "u_t": (u - u_previous) / delta_t,
        "beta_u_x": beta * _d1_periodic(u, dx),
    }
    return _balanced_metric(sum(terms.values()), terms, dx)


def _evaluate_codepde_burgers(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    u, u_previous, _, dx = _prepare_periodic_scalar_1d(
        current, previous, arrays, pde_spec
    )
    epsilon = float((pde_spec.get("parameters") or {})["epsilon"])
    terms = {
        "u_t": (u - u_previous) / delta_t,
        "flux_u2_over_2_x": _d1_periodic(0.5 * u**2, dx),
        "minus_epsilon_over_pi_u_xx": -(epsilon / np.pi) * _d2_periodic(u, dx),
    }
    return _balanced_metric(sum(terms.values()), terms, dx)


def _evaluate_codepde_reaction_diffusion(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    u, u_previous, _, dx = _prepare_periodic_scalar_1d(
        current, previous, arrays, pde_spec
    )
    parameters = pde_spec.get("parameters") or {}
    nu = float(parameters["nu"])
    rho = float(parameters["rho"])
    terms = {
        "u_t": (u - u_previous) / delta_t,
        "minus_nu_u_xx": -nu * _d2_periodic(u, dx),
        "minus_rho_u_one_minus_u": -rho * u * (1.0 - u),
    }
    return _balanced_metric(sum(terms.values()), terms, dx)


def _evaluate_codepde_compressible_ns(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    x = _coordinate(arrays, "x")
    bounds = tuple((pde_spec.get("domain") or {}).get("bounds", {}).get("x", [x[0], x[-1]]))
    values, x = _trim_periodic_endpoint_1d(
        [
            current["rho"],
            current["v"],
            current["p"],
            previous["rho"],
            previous["v"],
            previous["p"],
        ],
        x,
        (float(bounds[0]), float(bounds[1])),
    )
    rho, velocity, pressure, rho_previous, velocity_previous, pressure_previous = values
    if any(value.shape != rho.shape for value in values) or rho.ndim != 1:
        raise ValueError("Compressible Navier-Stokes fields are not aligned 1D arrays")
    dx = float(np.mean(np.diff(x)))
    parameters = pde_spec.get("parameters") or {}
    gamma = float(parameters["Gamma"])
    eta = float(parameters["eta"])
    zeta = float(parameters["zeta"])
    viscous_coefficient = zeta + 4.0 * eta / 3.0

    mass_terms = {
        "rho_t": (rho - rho_previous) / delta_t,
        "rho_v_x": _d1_periodic(rho * velocity, dx),
    }
    momentum_terms = {
        "rho_v_t": rho * (velocity - velocity_previous) / delta_t,
        "rho_v_v_x": rho * velocity * _d1_periodic(velocity, dx),
        "p_x": _d1_periodic(pressure, dx),
        "minus_viscous_v_xx": -viscous_coefficient * _d2_periodic(velocity, dx),
    }
    internal_energy = pressure / (gamma - 1.0)
    internal_energy_previous = pressure_previous / (gamma - 1.0)
    total_energy = internal_energy + 0.5 * rho * velocity**2
    total_energy_previous = (
        internal_energy_previous + 0.5 * rho_previous * velocity_previous**2
    )
    sigma_prime = viscous_coefficient * _d1_periodic(velocity, dx)
    energy_flux = (
        internal_energy + pressure + 0.5 * rho * velocity**2
    ) * velocity - velocity * sigma_prime
    energy_terms = {
        "total_energy_t": (total_energy - total_energy_previous) / delta_t,
        "energy_flux_x": _d1_periodic(energy_flux, dx),
    }
    equation_metrics = {
        "mass": _balanced_metric(sum(mass_terms.values()), mass_terms, dx),
        "momentum": _balanced_metric(sum(momentum_terms.values()), momentum_terms, dx),
        "energy": _balanced_metric(sum(energy_terms.values()), energy_terms, dx),
    }
    combined = math.sqrt(
        sum(value["term_balanced_relative_residual"] ** 2 for value in equation_metrics.values())
        / len(equation_metrics)
    )
    description = str(pde_spec.get("description") or "")
    intended_gamma = 5.0 / 3.0 if "Gamma=5/3" in description else None
    parameter_consistent = intended_gamma is None or math.isclose(
        gamma, intended_gamma, rel_tol=0.0, abs_tol=1.0e-12
    )
    return {
        "term_balanced_relative_residual": combined,
        "equation_metrics": equation_metrics,
        "complete_system_field_coverage": True,
        "frozen_gamma": gamma,
        "description_gamma": intended_gamma,
        "spec_parameter_consistency_valid": parameter_consistent,
        "spec_parameter_consistency_note": (
            None
            if parameter_consistent
            else "Frozen parameters use Gamma=5.0 while the frozen description specifies Gamma=5/3."
        ),
    }


def _evaluate_codepde_darcy(
    current: dict[str, np.ndarray],
    previous: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    pde_spec: dict[str, Any],
    delta_t: float,
) -> dict[str, Any]:
    del previous, delta_t
    x = _coordinate(arrays, "x")
    y = _coordinate(arrays, "y")
    u = np.asarray(current["u"])
    if u.shape == (len(y), len(x)):
        xx, yy = np.meshgrid(x, y, indexing="xy")
        y_axis, x_axis = 0, 1
    elif u.shape == (len(x), len(y)):
        xx, yy = np.meshgrid(x, y, indexing="ij")
        x_axis, y_axis = 0, 1
    else:
        raise ValueError("Darcy field shape does not match x/y coordinates")
    dx = float(np.mean(np.diff(x)))
    dy = float(np.mean(np.diff(y)))
    expression = (pde_spec.get("parameters") or {}).get("a(x,y)")
    if not isinstance(expression, str):
        raise ValueError("Darcy coefficient expression is missing")
    coefficient = np.asarray(
        eval(expression, {"np": np, "__builtins__": {}}, {"x": xx, "y": yy}),
        dtype=float,
    )
    if coefficient.shape != u.shape:
        coefficient = np.broadcast_to(coefficient, u.shape)
    edge_order = 2
    if (y_axis, x_axis) == (0, 1):
        u_y, u_x = np.gradient(u, dy, dx, edge_order=edge_order)
        flux_y = coefficient * u_y
        flux_x = coefficient * u_x
        div_y = np.gradient(flux_y, dy, axis=0, edge_order=edge_order)
        div_x = np.gradient(flux_x, dx, axis=1, edge_order=edge_order)
    else:
        u_x, u_y = np.gradient(u, dx, dy, edge_order=edge_order)
        flux_x = coefficient * u_x
        flux_y = coefficient * u_y
        div_x = np.gradient(flux_x, dx, axis=0, edge_order=edge_order)
        div_y = np.gradient(flux_y, dy, axis=1, edge_order=edge_order)
    operator = -(div_x + div_y)
    interior = (slice(1, -1), slice(1, -1))
    terms = {
        "minus_div_a_grad_u": operator[interior],
        "minus_source_f": -np.ones_like(operator[interior]),
    }
    metric = _balanced_metric(sum(terms.values()), terms, dx * dy)
    metric["boundary_points_excluded_from_pde_residual"] = True
    return metric


EVALUATORS = {
    "burgers_1d_viscous_periodic": _evaluate_burgers,
    "cahn_hilliard_1d_periodic": _evaluate_cahn_hilliard,
    "gray_scott_2d_periodic": _evaluate_gray_scott,
    "codepde_advection_1d_periodic_beta01_data": _evaluate_codepde_advection,
    "codepde_burgers_1d_viscous_periodic_data": _evaluate_codepde_burgers,
    "codepde_compressible_navier_stokes_1d_periodic_eta01_zeta01_gamma53_data": _evaluate_codepde_compressible_ns,
    "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff": _evaluate_codepde_darcy,
    "codepde_reaction_diffusion_1d_periodic_nu05_rho10_data": _evaluate_codepde_reaction_diffusion,
}


def _evaluate_candidate(candidate: Candidate, timeout_s: int) -> dict[str, Any]:
    plan = candidate.item.get("plan") or {}
    if candidate.problem_id == "gray_scott_2d_periodic":
        capture_fields = ("v",)
    elif candidate.problem_id == "codepde_compressible_navier_stokes_1d_periodic_eta01_zeta01_gamma53_data":
        capture_fields = ("rho", "v", "p")
    else:
        capture_fields = ()
    current_status, current_arrays = _replay(
        candidate.code_path,
        candidate.pde_spec,
        plan,
        timeout_s=timeout_s,
        capture_fields=capture_fields,
    )
    if current_status.get("status") != "success":
        return {
            "status": "current_replay_failed",
            "replay_diagnostic": current_status,
        }

    if not bool(candidate.pde_spec.get("time_dependent")):
        try:
            current_fields = _extract_fields(candidate.problem_id, current_arrays)
            new_metrics = EVALUATORS[candidate.problem_id](
                current_fields,
                {},
                current_arrays,
                candidate.pde_spec,
                0.0,
            )
        except Exception as exc:
            return {
                "status": "independent_evaluation_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        return {
            "status": "success",
            "temporal_derivative_method": "not applicable (steady PDE)",
            "spatial_derivative_method": "evaluator-owned second-order differences",
            "current_solver_execution_seconds": current_status.get("solver_execution_seconds"),
            **new_metrics,
        }

    final_time = float(
        candidate.pde_spec.get("final_time")
        or (candidate.pde_spec.get("t_span") or [None, None])[-1]
    )
    observed_current = _observed_final_time(current_arrays)
    if observed_current is not None and not math.isclose(
        observed_current, final_time, rel_tol=1.0e-7, abs_tol=1.0e-9
    ):
        return {
            "status": "time_mismatch",
            "expected_final_time": final_time,
            "observed_final_time": observed_current,
        }

    proposed_dt = _candidate_dt(current_arrays, plan, final_time)
    delta_t = min(proposed_dt, final_time / 20.0)
    if delta_t <= 0 or final_time - delta_t <= 0:
        return {"status": "invalid_time_step", "candidate_delta_t": proposed_dt}
    previous_time = final_time - delta_t
    previous_spec = _set_final_time(candidate.pde_spec, previous_time)
    previous_plan = _set_final_time(plan, previous_time)
    previous_status, previous_arrays = _replay(
        candidate.code_path,
        previous_spec,
        previous_plan,
        timeout_s=timeout_s,
        capture_fields=capture_fields,
    )
    if previous_status.get("status") != "success":
        return {
            "status": "previous_replay_failed",
            "delta_t": delta_t,
            "replay_diagnostic": previous_status,
        }
    observed_previous = _observed_final_time(previous_arrays)
    if observed_previous is None or not math.isclose(
        observed_previous, previous_time, rel_tol=1.0e-6, abs_tol=max(1.0e-8, delta_t * 1.0e-3)
    ):
        return {
            "status": "previous_time_not_honored",
            "requested_previous_time": previous_time,
            "observed_previous_time": observed_previous,
            "delta_t": delta_t,
        }

    try:
        current_fields = _extract_fields(candidate.problem_id, current_arrays)
        previous_fields = _extract_fields(candidate.problem_id, previous_arrays)
        new_metrics = EVALUATORS[candidate.problem_id](
            current_fields,
            previous_fields,
            current_arrays,
            candidate.pde_spec,
            delta_t,
        )
    except Exception as exc:
        return {
            "status": "independent_evaluation_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "delta_t": delta_t,
        }
    return {
        "status": "success",
        "temporal_derivative_method": "independent two-replay backward difference",
        "spatial_derivative_method": "evaluator-owned centered second-order periodic differences",
        "expected_final_time": final_time,
        "observed_final_time": observed_current,
        "previous_time": previous_time,
        "observed_previous_time": observed_previous,
        "delta_t": delta_t,
        "current_solver_execution_seconds": current_status.get("solver_execution_seconds"),
        "previous_solver_execution_seconds": previous_status.get("solver_execution_seconds"),
        **new_metrics,
    }


def evaluate_solver_source(
    *,
    problem_id: str,
    pde_spec: dict[str, Any],
    plan: dict[str, Any],
    solver_source: str,
    timeout_s: int,
) -> dict[str, Any]:
    """Evaluate one solver with the independent term-balanced residual.

    This adapter is intentionally side-effect free: it uses a temporary source
    file, writes no experiment artifact, and never exposes evaluator-only
    solution data to the replayed solver.
    """
    if problem_id not in EVALUATORS:
        return {
            "status": "unsupported_problem",
            "problem_id": problem_id,
            "supported_problem_ids": sorted(EVALUATORS),
        }

    with tempfile.TemporaryDirectory(prefix="term_residual_source_") as temporary:
        code_path = Path(temporary) / "solver.py"
        code_path.write_text(solver_source, encoding="utf-8")
        candidate = Candidate(
            experiment="runtime_evaluator",
            problem_id=problem_id,
            condition=None,
            problem_dir=Path(temporary),
            pde_spec=copy.deepcopy(pde_spec),
            item={"plan_id": str(plan.get("plan_id") or "unknown"), "plan": copy.deepcopy(plan)},
            code_path=code_path,
        )
        return _evaluate_candidate(candidate, timeout_s)


def run(
    *,
    experiment: str,
    results_root: Path,
    output_root: Path,
    run_id: str,
    timeout_s: int,
    problem_ids: list[str] | None,
    plan_ids: list[str] | None,
    max_candidates: int | None,
) -> Path:
    if experiment not in EXPERIMENT_ROOTS:
        raise ValueError(f"Unknown experiment {experiment}")
    source_root = (results_root / EXPERIMENT_ROOTS[experiment]).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    candidates = _candidates(experiment, source_root)
    if problem_ids:
        requested = set(problem_ids)
        unknown = requested - SUPPORTED_PROBLEMS
        if unknown:
            raise ValueError(f"Unsupported problem IDs: {sorted(unknown)}")
        candidates = [item for item in candidates if item.problem_id in requested]
    if plan_ids:
        requested_plans = set(plan_ids)
        candidates = [
            item for item in candidates if item.item.get("plan_id") in requested_plans
        ]
    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    if not candidates:
        raise RuntimeError("No eligible frozen ordinary-relative-residual candidates found")

    run_root = output_root.resolve() / _safe_name(run_id) / experiment
    if run_root.exists():
        raise FileExistsError(f"Output run already exists: {run_root}")

    frozen_paths = sorted(
        {
            path
            for candidate in candidates
            for path in (
                candidate.problem_dir / "pde_spec.json",
                candidate.code_path,
            )
            if path.is_file()
        }
    )
    hashes_before = {str(path): _sha256(path) for path in frozen_paths}
    run_root.mkdir(parents=True)
    (run_root / "frozen_manifest_before.json").write_text(
        json.dumps(hashes_before, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    total = len(candidates)
    for index, candidate in enumerate(candidates, 1):
        plan_id = str(candidate.item["plan_id"])
        label = "/".join(
            part for part in (candidate.condition, candidate.problem_id, plan_id) if part
        )
        print(f"[TermBalancedResidual] {index}/{total} | {label}", flush=True)
        metrics = candidate.item.get("metrics") or {}
        row = {
            "experiment": experiment,
            "problem_id": candidate.problem_id,
            "condition": candidate.condition,
            "plan_id": plan_id,
            "old_solver_reported_relative_residual": metrics.get("relative_residual"),
            "new_metric_name": "independent_term_balanced_relative_residual",
            "formula": "||sum_j T_j(u_h) - f||_L2 / (sum_j ||T_j(u_h)||_L2 + ||f||_L2 + eps)",
            "normalization_epsilon": NORMALIZATION_EPSILON,
            "candidate_returned_residual_used": False,
            "source_code_path": str(candidate.code_path),
            "source_code_sha256": _sha256(candidate.code_path),
        }
        row.update(_evaluate_candidate(candidate, timeout_s))
        parts = [run_root]
        if candidate.condition:
            parts.append(Path(_safe_name(candidate.condition)))
        parts.extend(
            [
                Path(_safe_name(candidate.problem_id)),
                Path(f"{_safe_name(plan_id)}.json"),
            ]
        )
        output_path = Path(*parts)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(row, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rows.append(row)
        print(
            f"[TermBalancedResidual] status={row['status']} "
            f"new={row.get('term_balanced_relative_residual')}",
            flush=True,
        )

    hashes_after = {str(path): _sha256(path) for path in frozen_paths}
    unchanged = hashes_before == hashes_after
    summary = {
        "experiment": experiment,
        "source_root": str(source_root),
        "output_root": str(run_root),
        "supported_problem_ids": sorted(SUPPORTED_PROBLEMS),
        "num_candidates": len(rows),
        "num_success": sum(row["status"] == "success" for row in rows),
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})
        },
        "frozen_inputs_unchanged": unchanged,
        "results": rows,
    }
    (run_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (run_root / "frozen_manifest_after.json").write_text(
        json.dumps(hashes_after, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not unchanged:
        raise RuntimeError("Frozen artifacts changed during sidecar evaluation")
    return run_root


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "_worker":
        _run_worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(
        description=(
            "Independently recompute term-balanced residuals for archived "
            "Original-24 or CodePDE-derived residual-only candidates."
        )
    )
    parser.add_argument("--experiment", choices=sorted(EXPERIMENT_ROOTS), required=True)
    parser.add_argument("--results-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("residual_evaluation_outputs"),
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--problem-id", action="append", dest="problem_ids")
    parser.add_argument("--plan-id", action="append", dest="plan_ids")
    parser.add_argument("--max-candidates", type=int)
    args = parser.parse_args()
    output = run(**vars(args))
    print(f"[TermBalancedResidual] completed: {output}", flush=True)


if __name__ == "__main__":
    main()
