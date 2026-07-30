"""Read-only loader that creates an agent-safe bundle from frozen main results."""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

from .sanitize_inputs import (
    assert_no_oracle_code_access,
    assert_no_oracle_leakage,
    sanitize_error_category,
    sanitize_pde_spec,
    sanitize_plan,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_plan_dir_name(plan_id: str) -> str:
    return "plan_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", plan_id)


def _code_summary(path: Path) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    assert_no_oracle_code_access(source, label=f"candidate code {path.name}")
    tree = ast.parse(source)
    imports: list[str] = []
    functions: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
    return {
        "line_count": len(source.splitlines()),
        "imports": sorted(set(imports)),
        "functions": sorted(set(functions)),
        "defines_solve_pde": "solve_pde" in functions,
        "code_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }


def _find_final_code(problem_dir: Path, plan_id: str, branch: str | None = None) -> Path | None:
    plan_dir = problem_dir / "code" / _safe_plan_dir_name(plan_id)
    if not plan_dir.is_dir():
        return None
    if branch == "direct_dense":
        patterns = ("direct_dense/code_direct_dense_R*_final.py", "direct_dense/code_Dense_R*_final.py")
    elif branch == "coarse_to_dense":
        patterns = ("coarse_to_dense/code_coarse_to_dense_R*_final.py", "coarse_to_dense/code_Dense_R*_final.py")
    else:
        patterns = ("saved_solver_Dense_R*_run.py", "code_Dense_R*_final.py")
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(plan_dir.glob(pattern))
    return candidates[-1] if candidates else None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _has_matching_final_code(problem_dir: Path, plan_ids: Sequence[str], scope: str) -> bool:
    branch = scope if scope in {"direct_dense", "coarse_to_dense"} else None
    return all(_find_final_code(problem_dir, plan_id, branch) is not None for plan_id in plan_ids)


def _resolve_matching_code_artifact_dir(
    problem_dir: Path,
    evaluated_path: Path,
    plan_ids: Sequence[str],
    scope: str,
    code_artifacts_root: Path | None,
) -> Path:
    """Find a read-only code source only when frozen PDE and candidates match byte-for-byte.

    This adapter never combines code from a merely similar problem. It is useful
    for a frozen result copy that retained its evaluated candidate table but not
    the matching code-directory names.
    """

    if _has_matching_final_code(problem_dir, plan_ids, scope):
        return problem_dir
    if code_artifacts_root is None:
        return problem_dir
    if not code_artifacts_root.is_dir():
        raise ValueError(f"Code artifact root does not exist: {code_artifacts_root}")
    target_pde_hash = _sha256_file(problem_dir / "pde_spec.json")
    target_evaluated_hash = _sha256_file(evaluated_path)
    matches: list[Path] = []
    for candidate_pde in code_artifacts_root.rglob("pde_spec.json"):
        candidate_dir = candidate_pde.parent
        candidate_evaluated = candidate_dir / evaluated_path.name
        if not candidate_evaluated.is_file():
            continue
        if _sha256_file(candidate_pde) != target_pde_hash or _sha256_file(candidate_evaluated) != target_evaluated_hash:
            continue
        if _has_matching_final_code(candidate_dir, plan_ids, scope):
            matches.append(candidate_dir)
    if len(matches) > 1:
        raise ValueError(f"Ambiguous matching code artifacts for {problem_dir.name}: {matches}")
    return matches[0] if matches else problem_dir


def _candidate_aliases(problem_id: str, count: int, seed: int) -> list[str]:
    aliases = [f"candidate_{chr(ord('A') + index)}" for index in range(count)]
    derived_seed = int(hashlib.sha256(f"{seed}:{problem_id}".encode("utf-8")).hexdigest()[:16], 16)
    random.Random(derived_seed).shuffle(aliases)
    return aliases


def _replay_timing(
    timing_root: Path | None,
    experiment: str | None,
    run_id: str | Sequence[str] | None,
    problem_id: str,
    plan_id: str,
    scope: str | None,
) -> float | None:
    if timing_root is None or experiment is None or run_id is None:
        return None
    run_ids = [run_id] if isinstance(run_id, str) else list(run_id)
    for current_run_id in run_ids:
        parts = [timing_root, "solver_replay_timing", current_run_id, experiment]
        if scope and scope != "main":
            parts.append(scope)
        parts.extend([problem_id, f"{_safe_plan_dir_name(plan_id)[5:]}.json"])
        path = Path(*parts)
        if not path.is_file():
            continue
        record = _read_json(path)
        value = record.get("solver_execution_seconds")
        if record.get("status") == "success" and isinstance(value, (int, float)):
            return float(value)
    return None


def load_problem_bundle(
    problem_dir: Path,
    *,
    seed: int,
    timing_root: Path | None = None,
    timing_experiment: str | None = None,
    timing_run_id: str | Sequence[str] | None = None,
    evaluated_path: Path | None = None,
    scope: str = "main",
    code_artifacts_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Load one frozen candidate pool without returning oracle fields."""

    problem_dir = problem_dir.resolve()
    pde_spec = sanitize_pde_spec(_read_json(problem_dir / "pde_spec.json"))
    problem_id = pde_spec.get("id") or problem_dir.name
    evaluated = _read_json(evaluated_path or (problem_dir / "evaluated_plans.json"))
    if not isinstance(evaluated, list):
        raise ValueError(f"Expected evaluated plan list: {problem_dir}")
    plan_ids = [item.get("plan_id") for item in evaluated]
    if not all(isinstance(plan_id, str) for plan_id in plan_ids):
        raise ValueError(f"Missing plan_id in {evaluated_path or (problem_dir / 'evaluated_plans.json')}")
    code_problem_dir = _resolve_matching_code_artifact_dir(
        problem_dir,
        evaluated_path or (problem_dir / "evaluated_plans.json"),
        plan_ids,
        scope,
        code_artifacts_root,
    )

    aliases = _candidate_aliases(problem_id, len(evaluated), seed)
    candidates: list[dict[str, Any]] = []
    alias_map: dict[str, str] = {}
    for alias, item in zip(aliases, evaluated, strict=True):
        original_id = item.get("plan_id")
        if not isinstance(original_id, str):
            raise ValueError(f"Missing plan_id in {problem_dir / 'evaluated_plans.json'}")
        alias_map[alias] = original_id
        metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
        solver_time = _replay_timing(timing_root, timing_experiment, timing_run_id, problem_id, original_id, scope)
        code_path = _find_final_code(code_problem_dir, original_id, scope if scope in {"direct_dense", "coarse_to_dense"} else None)
        status = "success" if not item.get("error") else "failed"
        code_summary: dict[str, Any] | None = None
        code_status = "available"
        if code_path is None:
            code_status = "missing"
        else:
            try:
                code_summary = _code_summary(code_path)
            except (SyntaxError, ValueError):
                code_status = "rejected_by_leakage_scan"
        candidates.append(
            {
                "blind_candidate_id": alias,
                "plan": sanitize_plan(item.get("plan") or {}),
                "execution_status": status,
                "code_status": code_status,
                "execution_facts": {
                    # Frozen main-pipeline runtime_s starts before code generation and
                    # includes critic/coarse/dense workflow time. It is intentionally
                    # not exposed as a solver-efficiency measurement.
                    "solver_execution_runtime_seconds": solver_time,
                    "solver_execution_runtime_available": solver_time is not None,
                    "workflow_runtime_available_but_not_comparable": isinstance(metrics.get("runtime_s"), (int, float)),
                    "num_attempts": metrics.get("num_attempts"),
                    "restarts_used": metrics.get("restarts_used"),
                    "restart_round": metrics.get("restart_round"),
                    "failure_category": sanitize_error_category(item.get("error")),
                },
                "execution_log_summary": {
                    "available": bool(item.get("error")),
                    "category": sanitize_error_category(item.get("error")),
                    "raw_logs_exposed": False,
                },
                "resource_information": {"memory_mb": None, "resource_data_available": False},
                "code_summary": code_summary,
                "numerical_diagnostics": {"available": {}, "missing": [
                    "solution_array",
                    "boundary_condition_error",
                    "initial_condition_error",
                    "refinement_evidence",
                    "memory_measurement",
                ]},
            }
        )
    bundle = {
        "problem_id": problem_id,
        "candidate_pool_scope": scope,
        "problem_specification": pde_spec,
        "candidate_order_seed": seed,
        "candidates": candidates,
    }
    assert_no_oracle_leakage(bundle, label=f"blind bundle for {problem_id}")
    return bundle, alias_map


def iter_problem_directories(existing_results_root: Path) -> list[Path]:
    directories = [path for path in sorted(existing_results_root.iterdir()) if path.is_dir()]
    result = [path for path in directories if (path / "pde_spec.json").is_file() and (path / "evaluated_plans.json").is_file()]
    if not result:
        raise ValueError(f"No main-pipeline problem directories found under {existing_results_root}")
    return result


def iter_problem_artifacts(existing_results_root: Path) -> list[tuple[Path, Path, str]]:
    """Return independent pools without mixing ablation conditions or branches."""

    root = existing_results_root.resolve()
    immediate = [path for path in root.iterdir() if path.is_dir()]
    main = [path for path in sorted(immediate) if (path / "pde_spec.json").is_file() and (path / "evaluated_plans.json").is_file()]
    if main:
        return [(path, path / "evaluated_plans.json", "main") for path in main]

    stability: list[tuple[Path, Path, str]] = []
    for condition_dir in sorted(path for path in immediate if path.name != "failure_accounting"):
        for problem_dir in sorted(path for path in condition_dir.iterdir() if path.is_dir()):
            evaluated = problem_dir / "evaluated_plans.json"
            if (problem_dir / "pde_spec.json").is_file() and evaluated.is_file():
                stability.append((problem_dir, evaluated, condition_dir.name))
    if stability:
        return stability

    coarse: list[tuple[Path, Path, str]] = []
    for problem_dir in sorted(path for path in immediate if path.name != "failure_accounting"):
        if not (problem_dir / "pde_spec.json").is_file():
            continue
        for branch in ("coarse_to_dense", "direct_dense"):
            evaluated = problem_dir / f"evaluated_plans_{branch}.json"
            if evaluated.is_file():
                coarse.append((problem_dir, evaluated, branch))
    if coarse:
        return coarse
    raise ValueError(f"No supported frozen candidate pools found under {existing_results_root}")
