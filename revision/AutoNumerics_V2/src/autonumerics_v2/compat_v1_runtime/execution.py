"""Restricted execution support for the isolated V1 generation compatibility layer.

This is process isolation for locally generated NumPy solvers, not a hardened
security sandbox. The static policy intentionally rejects filesystem, network,
process, dynamic-code, and oracle-bearing constructs before execution.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
import queue
import re
import time
import traceback
from typing import Any, Callable

from .pde_spec_sanitizer import strip_evaluator_only_solution_data


_ALLOWED_IMPORT_ROOTS = {"numpy", "scipy"}
_ALLOWED_SCIPY_MODULES = {"scipy.sparse", "scipy.sparse.linalg"}
_BLOCKED_NAMES = {
    "__import__",
    "compile",
    "eval",
    "exec",
    "globals",
    "locals",
    "open",
    "input",
    "breakpoint",
    "analytic_solution",
    "exact_solution",
    "true_solution",
    "manufactured_solution",
    "closed_form_solution",
    "u_exact",
    "u_analytic",
}
_BLOCKED_ATTRIBUTE_ROOTS = {
    "os",
    "pathlib",
    "socket",
    "subprocess",
    "sys",
    "requests",
    "urllib",
    "shutil",
    "pickle",
}
_BLOCKED_ATTRIBUTE_NAMES = {
    "fromfile",
    "genfromtxt",
    "load",
    "loads",
    "loadtxt",
    "memmap",
    "save",
    "savetxt",
    "savez",
    "savez_compressed",
    "tofile",
}
_ORACLE_TEXT = re.compile(
    r"\b(?:analytic|exact|true|manufactured|closed[-_ ]form)[-_ ]solution\b|"
    r"\bu_(?:exact|analytic|true)\b",
    re.IGNORECASE,
)

_MAX_EXPOSED_OPERATOR_DIMENSION = 4096
_MAX_EXPOSED_OPERATOR_ENTRIES = 4_000_000


class GeneratedCodePolicyError(ValueError):
    """Raised before execution when generated source violates the public policy."""


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    status: str
    runtime_seconds: float
    peak_memory_bytes: int
    output_npz: str | None
    output_metadata: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "runtime_seconds": self.runtime_seconds,
            "peak_memory_bytes": self.peak_memory_bytes,
            "output_npz": self.output_npz,
            "output_metadata": self.output_metadata,
            "error": self.error,
        }


def extract_python_source(text: str) -> str:
    """Remove an accidental Markdown fence without rewriting generated code."""

    stripped = text.strip()
    match = re.fullmatch(r"```(?:python)?\s*\n(.*)\n```", stripped, re.DOTALL)
    return match.group(1).strip() if match else stripped


def validate_generated_source(source: str) -> None:
    """Reject non-NumPy imports, oracle terms, and dangerous dynamic operations."""

    if _ORACLE_TEXT.search(source):
        raise GeneratedCodePolicyError("Generated code contains oracle-bearing solution text")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise GeneratedCodePolicyError(f"Generated code is not valid Python: {exc}") from exc

    has_entry_point = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                root = name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORT_ROOTS:
                    raise GeneratedCodePolicyError(f"Disallowed import in generated code: {name}")
                scipy_sparse_from_import = (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "scipy"
                    and all(alias.name == "sparse" for alias in node.names)
                )
                if root == "scipy" and not scipy_sparse_from_import and not any(
                    name == allowed or name.startswith(allowed + ".")
                    for allowed in _ALLOWED_SCIPY_MODULES
                ):
                    raise GeneratedCodePolicyError(
                        f"Only scipy.sparse and scipy.sparse.linalg are allowed: {name}"
                    )
        if isinstance(node, ast.Name) and node.id.lower() in _BLOCKED_NAMES:
            raise GeneratedCodePolicyError(f"Disallowed identifier in generated code: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.lower() in _BLOCKED_ATTRIBUTE_NAMES:
                raise GeneratedCodePolicyError(
                    f"Disallowed file/data loading operation in generated code: {node.attr}"
                )
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id.lower() in _BLOCKED_ATTRIBUTE_ROOTS:
                raise GeneratedCodePolicyError(
                    f"Disallowed module access in generated code: {node.value.id}.{node.attr}"
                )
        if isinstance(node, ast.FunctionDef) and node.name == "solve_pde":
            has_entry_point = True
        if isinstance(node, ast.Call):
            function_name = ""
            if isinstance(node.func, ast.Name):
                function_name = node.func.id.lower()
            elif isinstance(node.func, ast.Attribute):
                function_name = node.func.attr.lower()
            if function_name in {"cg", "gmres"} and any(
                keyword.arg == "tol" for keyword in node.keywords
            ):
                raise GeneratedCodePolicyError(
                    "SciPy cg/gmres must use the current rtol/atol API, not tol"
                )
    if not has_entry_point:
        raise GeneratedCodePolicyError("Generated code must define solve_pde")


def _peak_memory_bytes() -> int:
    try:
        import resource

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux reports KiB.
        return value if value > 10_000_000 else value * 1024
    except Exception:
        return 0


def _validate_and_save_output(result: Any, output_npz: str, required_final_time: float | None) -> dict[str, Any]:
    import numpy as np

    if not isinstance(result, dict):
        raise TypeError("solve_pde must return a dictionary")
    if "u" not in result or "coords" not in result:
        raise ValueError("solve_pde output must contain u and coords")
    u = np.asarray(result["u"])
    if u.ndim < 1 or u.size == 0 or not np.all(np.isfinite(u)):
        raise ValueError("solver output u must be a nonempty finite array")
    coords = result["coords"]
    if not isinstance(coords, dict):
        raise TypeError("solver output coords must be a dictionary")
    arrays: dict[str, Any] = {"u": u}
    coordinate_shapes: dict[str, list[int]] = {}
    for name, values in coords.items():
        array = np.asarray(values)
        if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
            raise ValueError(f"coordinate {name!r} must be a nonempty finite 1D array")
        arrays[f"coord_{name}"] = array
        coordinate_shapes[str(name)] = list(array.shape)
    if result.get("residual") is not None:
        residual = np.asarray(result["residual"])
        if residual.shape != u.shape or not np.all(np.isfinite(residual)):
            raise ValueError("solver residual must be finite and have the same shape as u")
        arrays["residual"] = residual
    time_values = result.get("t")
    if time_values is None and "t" in coords:
        time_values = coords["t"]
    final_time = None
    if time_values is not None:
        t = np.asarray(time_values, dtype=float).reshape(-1)
        if t.size == 0 or not np.all(np.isfinite(t)):
            raise ValueError("solver time array must be nonempty and finite")
        arrays["t"] = t
        final_time = float(t[-1])
    if required_final_time is not None:
        if final_time is None:
            raise ValueError("time-dependent solver did not return a time coordinate")
        tolerance = max(1.0e-10, abs(required_final_time) * 1.0e-9)
        if abs(final_time - required_final_time) > tolerance:
            raise ValueError(
                f"solver final time {final_time} does not match required {required_final_time}"
            )
    snapshots = result.get("time_snapshots")
    if snapshots is not None:
        if not isinstance(snapshots, dict) or set(snapshots) != {"t", "u"}:
            raise ValueError("time_snapshots must contain only t and u")
        snapshot_times = np.asarray(snapshots["t"], dtype=float)
        snapshot_values = np.asarray(snapshots["u"], dtype=float)
        if snapshot_times.ndim != 1 or not 3 <= snapshot_times.size <= 8:
            raise ValueError("time_snapshots must contain 3 to 8 time points")
        if snapshot_values.shape != (snapshot_times.size, *u.shape):
            raise ValueError("time_snapshots u shape must match the returned final field")
        if not np.all(np.isfinite(snapshot_times)) or not np.all(np.isfinite(snapshot_values)):
            raise ValueError("time_snapshots must be finite")
        if not np.all(np.diff(snapshot_times) > 0):
            raise ValueError("time_snapshots times must be strictly increasing")
        if final_time is None or not np.isclose(snapshot_times[-1], final_time, rtol=1e-9, atol=1e-10):
            raise ValueError("time_snapshots must end at the returned final time")
        if not np.allclose(snapshot_values[-1], u, rtol=1e-9, atol=1e-10):
            raise ValueError("time_snapshots final field must match u")
        arrays["history_t"] = snapshot_times
        arrays["history_u"] = snapshot_values
    algebraic_metadata = _validate_algebraic_system_output(
        result.get("algebraic_system"), arrays
    )
    realized_discretization = _validate_realized_discretization(
        result.get("realized_discretization"),
        u=u,
        final_time=final_time,
    )
    np.savez_compressed(output_npz, **arrays)
    metadata = {
        "u_shape": list(u.shape),
        "u_dtype": str(u.dtype),
        "coordinate_shapes": coordinate_shapes,
        "final_time": final_time,
        "has_residual": "residual" in arrays,
        "has_time_snapshots": "history_u" in arrays,
    }
    if algebraic_metadata is not None:
        metadata["algebraic_system"] = algebraic_metadata
    if realized_discretization is not None:
        metadata["realized_discretization"] = realized_discretization
    return metadata


def _validate_realized_discretization(
    payload: Any,
    *,
    u: Any,
    final_time: float | None,
) -> dict[str, Any] | None:
    """Validate optional actual grid/time-step metadata for controlled probes."""

    if payload is None:
        return None
    import numpy as np

    if not isinstance(payload, dict):
        raise TypeError("realized_discretization must be a dictionary when provided")
    allowed = {"spatial_shape", "dt", "Nt", "t_final"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"realized_discretization contains unknown fields: {sorted(unknown)}")
    shape = payload.get("spatial_shape")
    if not isinstance(shape, (list, tuple)) or not shape:
        raise ValueError("realized_discretization spatial_shape must be a nonempty sequence")
    parsed_shape = [int(value) for value in shape]
    if any(value < 1 for value in parsed_shape):
        raise ValueError("realized_discretization spatial_shape must be positive")
    if parsed_shape != list(np.asarray(u).shape[-len(parsed_shape):]):
        raise ValueError("realized_discretization spatial_shape disagrees with output u")
    dt = payload.get("dt")
    steps = payload.get("Nt")
    reported_final = payload.get("t_final")
    if dt is None and steps is None:
        return {
            "spatial_shape": parsed_shape,
            "dt": None,
            "Nt": None,
            "t_final": final_time,
        }
    if dt is None or steps is None or reported_final is None:
        raise ValueError("realized temporal discretization requires dt, Nt, and t_final together")
    parsed_dt = float(dt)
    parsed_steps = int(steps)
    parsed_final = float(reported_final)
    if not np.isfinite(parsed_dt) or parsed_dt <= 0.0 or parsed_steps < 1:
        raise ValueError("realized dt and Nt must be positive")
    if not np.isfinite(parsed_final):
        raise ValueError("realized t_final must be finite")
    if final_time is None or not np.isclose(parsed_final, final_time, rtol=1.0e-9, atol=1.0e-10):
        raise ValueError("realized t_final disagrees with returned time coordinate")
    return {
        "spatial_shape": parsed_shape,
        "dt": parsed_dt,
        "Nt": parsed_steps,
        "t_final": parsed_final,
    }


def _validate_algebraic_system_output(
    payload: Any,
    arrays: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate and persist an optional oracle-free realized linear system."""

    if payload is None:
        return None
    import numpy as np

    if not isinstance(payload, dict):
        raise TypeError("algebraic_system must be a dictionary when provided")
    allowed = {
        "matrix_format",
        "matrix",
        "data",
        "indices",
        "indptr",
        "shape",
        "rhs",
        "solve_stage",
        "linearity",
        "anticipated_solve_count",
        "applied_solver_stack",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"algebraic_system contains unknown fields: {sorted(unknown)}")
    matrix_format = str(payload.get("matrix_format") or "").strip().lower()
    if matrix_format not in {"dense", "csr"}:
        raise ValueError("algebraic_system matrix_format must be 'dense' or 'csr'")

    if matrix_format == "dense":
        matrix = np.asarray(payload.get("matrix"), dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("dense algebraic_system matrix must be square")
        rows, columns = (int(matrix.shape[0]), int(matrix.shape[1]))
        if matrix.size > _MAX_EXPOSED_OPERATOR_ENTRIES:
            raise ValueError("exposed dense algebraic_system exceeds the bounded entry limit")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("algebraic_system matrix must be finite")
        arrays["algebra_matrix"] = matrix
        nonzeros = int(np.count_nonzero(matrix))
    else:
        shape = np.asarray(payload.get("shape"), dtype=int).reshape(-1)
        if shape.size != 2 or int(shape[0]) != int(shape[1]):
            raise ValueError("CSR algebraic_system shape must describe a square matrix")
        rows, columns = int(shape[0]), int(shape[1])
        data = np.asarray(payload.get("data"), dtype=float).reshape(-1)
        indices = np.asarray(payload.get("indices"), dtype=np.int64).reshape(-1)
        indptr = np.asarray(payload.get("indptr"), dtype=np.int64).reshape(-1)
        if data.size != indices.size or indptr.size != rows + 1:
            raise ValueError("CSR algebraic_system arrays have inconsistent lengths")
        if data.size > _MAX_EXPOSED_OPERATOR_ENTRIES:
            raise ValueError("exposed CSR algebraic_system exceeds the bounded entry limit")
        if indptr.size == 0 or indptr[0] != 0 or indptr[-1] != data.size:
            raise ValueError("CSR algebraic_system row pointer has invalid endpoints")
        if np.any(np.diff(indptr) < 0) or np.any(indices < 0) or np.any(indices >= columns):
            raise ValueError("CSR algebraic_system contains invalid indices")
        if not np.all(np.isfinite(data)):
            raise ValueError("CSR algebraic_system data must be finite")
        for row in range(rows):
            start, end = int(indptr[row]), int(indptr[row + 1])
            if np.any(np.diff(indices[start:end]) <= 0):
                raise ValueError("CSR column indices must be strictly increasing per row")
        arrays["algebra_csr_data"] = data
        arrays["algebra_csr_indices"] = indices
        arrays["algebra_csr_indptr"] = indptr
        arrays["algebra_csr_shape"] = shape
        nonzeros = int(data.size)

    if rows < 1 or rows > _MAX_EXPOSED_OPERATOR_DIMENSION:
        raise ValueError("exposed algebraic_system exceeds the bounded dimension limit")
    rhs = np.asarray(payload.get("rhs"), dtype=float).reshape(-1)
    if rhs.size != rows or not np.all(np.isfinite(rhs)):
        raise ValueError("algebraic_system rhs must be finite and match the matrix rows")
    arrays["algebra_rhs"] = rhs

    solve_stage = str(payload.get("solve_stage") or "linear_solve").strip()
    linearity = str(payload.get("linearity") or "linear").strip().lower()
    if linearity not in {"linear", "linearized"}:
        raise ValueError("exposed algebraic_system must be linear or linearized")
    solve_count = payload.get("anticipated_solve_count", 1)
    if not isinstance(solve_count, int) or isinstance(solve_count, bool) or solve_count < 1:
        raise ValueError("anticipated_solve_count must be a positive integer")
    applied = payload.get("applied_solver_stack")
    if applied is not None:
        if not isinstance(applied, dict):
            raise TypeError("applied_solver_stack must be a dictionary or null")
        applied = {
            "solver_module_id": str(applied.get("solver_module_id") or "").strip(),
            "preconditioner_module_id": (
                str(applied["preconditioner_module_id"]).strip()
                if applied.get("preconditioner_module_id") is not None
                else None
            ),
        }
        if not applied["solver_module_id"].startswith("linear_solver."):
            raise ValueError("applied_solver_stack must identify a linear_solver module")

    return {
        "contract_version": "1.0",
        "matrix_format": matrix_format,
        "shape": [rows, columns],
        "nonzeros": nonzeros,
        "solve_stage": solve_stage,
        "linearity": linearity,
        "anticipated_solve_count": solve_count,
        "applied_solver_stack": applied,
    }


def _execution_worker(
    source: str,
    public_spec: dict[str, Any],
    plan: dict[str, Any],
    output_npz: str,
    required_final_time: float | None,
    result_queue: Any,
) -> None:
    worker_started = time.perf_counter()
    try:
        namespace: dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(source, "<generated_solver>", "exec"), namespace, namespace)
        setup_seconds = time.perf_counter() - worker_started
        solve_started = time.perf_counter()
        result = namespace["solve_pde"](public_spec, plan)
        solve_seconds = time.perf_counter() - solve_started
        output_started = time.perf_counter()
        metadata = _validate_and_save_output(result, output_npz, required_final_time)
        metadata["setup_seconds"] = setup_seconds
        metadata["output_processing_seconds"] = time.perf_counter() - output_started
        result_queue.put(
            {
                "status": "succeeded",
                "runtime_seconds": solve_seconds,
                "peak_memory_bytes": _peak_memory_bytes(),
                "output_npz": output_npz,
                "output_metadata": metadata,
                "error": None,
            }
        )
    except BaseException:
        result_queue.put(
            {
                "status": "failed",
                "runtime_seconds": time.perf_counter() - worker_started,
                "peak_memory_bytes": _peak_memory_bytes(),
                "output_npz": None,
                "output_metadata": {},
                "error": traceback.format_exc(),
            }
        )


def execute_generated_solver(
    source: str,
    public_spec: dict[str, Any],
    plan: dict[str, Any],
    output_npz: Path,
    *,
    timeout_seconds: float,
    required_final_time: float | None,
) -> ExecutionResult:
    """Execute one source/spec/plan combination in a spawned child process."""

    source = extract_python_source(source)
    validate_generated_source(source)
    sanitized = strip_evaluator_only_solution_data(deepcopy(public_spec))
    if sanitized != public_spec:
        raise ValueError("execute_generated_solver received a non-sanitized public PDE spec")
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(
        target=_execution_worker,
        args=(source, sanitized, deepcopy(plan), str(output_npz), required_final_time, result_queue),
    )
    started = time.perf_counter()
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join(5.0)
        return ExecutionResult(
            status="timeout",
            runtime_seconds=time.perf_counter() - started,
            peak_memory_bytes=0,
            output_npz=None,
            output_metadata={},
            error=f"solver exceeded {timeout_seconds:g}s",
        )
    try:
        payload = result_queue.get_nowait()
    except queue.Empty:
        return ExecutionResult(
            status="failed",
            runtime_seconds=time.perf_counter() - started,
            peak_memory_bytes=0,
            output_npz=None,
            output_metadata={},
            error=f"solver worker exited with code {process.exitcode} without a result",
        )
    return ExecutionResult(**payload)


def run_with_critic(
    initial_source: str,
    public_spec: dict[str, Any],
    plan: dict[str, Any],
    output_dir: Path,
    *,
    timeout_seconds: float,
    max_repairs: int,
    critic: Callable[[str, str, dict[str, Any], dict[str, Any]], str],
    required_final_time: float | None,
) -> tuple[str, ExecutionResult, list[dict[str, Any]], float]:
    """Repair only failed execution attempts and return the final source used."""

    source = extract_python_source(initial_source)
    attempts: list[dict[str, Any]] = []
    critic_seconds = 0.0
    for index in range(max_repairs + 1):
        source_path = output_dir / f"code_attempt_{index + 1}.py"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(source + "\n", encoding="utf-8")
        result = execute_generated_solver(
            source,
            public_spec,
            plan,
            output_dir / f"target_attempt_{index + 1}.npz",
            timeout_seconds=timeout_seconds,
            required_final_time=required_final_time,
        )
        attempt = result.to_dict()
        attempt["attempt"] = index + 1
        attempt["source_file"] = source_path.name
        attempts.append(attempt)
        if result.status == "succeeded" or index == max_repairs:
            return source, result, attempts, critic_seconds
        critic_started = time.perf_counter()
        source = extract_python_source(critic(source, result.error or result.status, public_spec, plan))
        critic_seconds += time.perf_counter() - critic_started
    raise AssertionError("unreachable")


def write_execution_record(path: Path, result: ExecutionResult) -> None:
    path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "ExecutionResult",
    "GeneratedCodePolicyError",
    "execute_generated_solver",
    "extract_python_source",
    "run_with_critic",
    "validate_generated_source",
    "write_execution_record",
]
