"""Offline sidecar replay harness for frozen final solver code.

This module never imports or calls the original pipeline runners. It runs only
the saved `solve_pde(pde_spec, plan)` function in a fresh Python subprocess and
measures that function call alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

from .sanitize_inputs import assert_no_oracle_code_access, sanitize_plan, sanitize_pde_spec

EXPERIMENTS = {
    "original24_main": "paper_result_0711/original24_main_pipeline",
    "codepde5_main": "paper_result_0711/codepde_data_derived_5_main_pipeline",
    "original24_stability": "paper_result_0711/original24_stability_ablation",
    "hard25_stability": "paper_result_0711/hard25_stability_ablation",
    "original24_coarse_to_fine": "paper_result_0711/original24_coarse_to_fine_ablation",
    "hard25_coarse_to_fine": "paper_result_0711/hard25_coarse_to_fine_ablation",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _final_code(problem_dir: Path, plan_id: str, branch: str | None) -> Path | None:
    plan_dir = problem_dir / "code" / f"plan_{_safe_name(plan_id)}"
    if not plan_dir.is_dir():
        return None
    if branch == "direct_dense":
        patterns = ("direct_dense/code_direct_dense_R*_final.py", "direct_dense/code_Dense_R*_final.py")
    elif branch == "coarse_to_dense":
        patterns = ("coarse_to_dense/code_coarse_to_dense_R*_final.py", "coarse_to_dense/code_Dense_R*_final.py")
    elif branch is None:
        patterns = ("saved_solver_Dense_R*_run.py", "code_Dense_R*_final.py")
    else:
        patterns = ("code_Dense_R*_final.py",)
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(plan_dir.glob(pattern))
    return sorted(set(matches))[-1] if matches else None


def _main_records(experiment: str, root: Path) -> Iterator[tuple[str, str | None, Path, dict[str, Any], dict[str, Any], Path | None]]:
    for problem_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        evaluated = problem_dir / "evaluated_plans.json"
        pde_path = problem_dir / "pde_spec.json"
        if not evaluated.is_file() or not pde_path.is_file():
            continue
        for item in _read_json(evaluated):
            plan_id = item.get("plan_id")
            if isinstance(plan_id, str):
                yield problem_dir.name, None, problem_dir, _read_json(pde_path), item.get("plan") or {}, _final_code(problem_dir, plan_id, None)


def _stability_records(experiment: str, root: Path) -> Iterator[tuple[str, str | None, Path, dict[str, Any], dict[str, Any], Path | None]]:
    for condition_dir in sorted(path for path in root.iterdir() if path.is_dir() and path.name != "failure_accounting"):
        for problem_dir in sorted(path for path in condition_dir.iterdir() if path.is_dir()):
            evaluated = problem_dir / "evaluated_plans.json"
            pde_path = problem_dir / "pde_spec.json"
            if not evaluated.is_file() or not pde_path.is_file():
                continue
            for item in _read_json(evaluated):
                plan_id = item.get("plan_id")
                if isinstance(plan_id, str):
                    yield problem_dir.name, condition_dir.name, problem_dir, _read_json(pde_path), item.get("plan") or {}, _final_code(problem_dir, plan_id, "stability")


def _coarse_records(experiment: str, root: Path) -> Iterator[tuple[str, str | None, Path, dict[str, Any], dict[str, Any], Path | None]]:
    for problem_dir in sorted(path for path in root.iterdir() if path.is_dir() and path.name != "failure_accounting"):
        pde_path = problem_dir / "pde_spec.json"
        if not pde_path.is_file():
            continue
        pde_spec = _read_json(pde_path)
        for branch in ("coarse_to_dense", "direct_dense"):
            evaluated = problem_dir / f"evaluated_plans_{branch}.json"
            if not evaluated.is_file():
                continue
            for item in _read_json(evaluated):
                plan_id = item.get("plan_id")
                if isinstance(plan_id, str):
                    yield problem_dir.name, branch, problem_dir, pde_spec, item.get("plan") or {}, _final_code(problem_dir, plan_id, branch)


def _records(experiment: str, root: Path):
    if experiment.endswith("_main"):
        return _main_records(experiment, root)
    if experiment.endswith("_stability"):
        return _stability_records(experiment, root)
    return _coarse_records(experiment, root)


def _replay(code_path: Path, pde_spec: dict[str, Any], plan: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    source = code_path.read_text(encoding="utf-8")
    assert_no_oracle_code_access(source, label=f"frozen solver code {code_path.name}")
    task = {"source": source, "pde_spec": sanitize_pde_spec(pde_spec), "plan": sanitize_plan(plan)}
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as handle:
        json.dump(task, handle)
        task_path = Path(handle.name)
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "blind_evaluator.solver_replay_worker", str(task_path)],
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "solver_execution_seconds": None}
    finally:
        task_path.unlink(missing_ok=True)
    try:
        result = json.loads(completed.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        result = {"status": "worker_failed", "error": completed.stderr[-500:]}
    result["worker_returncode"] = completed.returncode
    return result


def run(
    *,
    experiment: str,
    results_root: Path,
    output_root: Path,
    timeout_s: int,
    max_candidates: int | None = None,
    problem_id: str | None = None,
    resume: bool = False,
    run_id: str = "default",
) -> list[Path]:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    source_root = (results_root / EXPERIMENTS[experiment]).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    records = list(_records(experiment, source_root))
    if problem_id is not None:
        records = [record for record in records if record[0] == problem_id]
        if not records:
            raise ValueError(f"No frozen candidates found for problem_id={problem_id!r} in {experiment}")
    if max_candidates is not None:
        records = records[:max_candidates]
    total = len(records)
    print(f"[SolverReplay] {experiment}: {total} frozen final-code candidates, timeout={timeout_s}s", flush=True)
    written: list[Path] = []
    for index, (problem_id, condition, problem_dir, pde_spec, plan, code_path) in enumerate(records, start=1):
        plan_id = plan.get("plan_id") or "unknown_plan"
        location = "/".join(part for part in (condition, problem_id) if part)
        print(f"[SolverReplay] {experiment} | {index}/{total} | {location} | {plan_id}", flush=True)
        parts = [output_root, "solver_replay_timing", run_id, experiment]
        if condition:
            parts.append(condition)
        parts.extend([problem_id, _safe_name(str(plan_id)) + ".json"])
        output_path = Path(*parts)
        if output_path.exists():
            if resume:
                print(f"[SolverReplay] {experiment} | {index}/{total} | status=skipped_existing", flush=True)
                continue
            raise FileExistsError(f"Replay timing already exists: {output_path}")
        record: dict[str, Any] = {
            "experiment": experiment,
            "problem_id": problem_id,
            "condition": condition,
            "plan_id": plan_id,
            "timing_definition": "wall-clock time around saved solve_pde(pde_spec, plan) only; excludes code generation, LLM calls, critics, planning, and evaluator error computation",
            "solver_execution_runtime_available": False,
            "code_available": code_path is not None,
        }
        if code_path is None:
            record["status"] = "final_code_missing"
        else:
            try:
                record.update(_replay(code_path, pde_spec, plan, timeout_s))
                record["solver_execution_runtime_available"] = record.get("status") == "success"
                record["code_sha256"] = hashlib.sha256(code_path.read_bytes()).hexdigest()
            except ValueError as exc:
                record.update({"status": "code_rejected_for_leakage", "error": str(exc)})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(output_path)
        print(
            f"[SolverReplay] {experiment} | {index}/{total} | status={record['status']} "
            f"solver_s={record.get('solver_execution_seconds')}",
            flush=True,
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay frozen final solver code offline and record solver-only timing.")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--results-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("blind_evaluator_outputs"))
    parser.add_argument("--timeout-s", type=int, default=120)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--problem-id", help="Replay only one frozen PDE problem ID.")
    parser.add_argument("--resume", action="store_true", help="Skip existing immutable timing records and continue.")
    parser.add_argument("--run-id", default="default", help="Immutable namespace for one replay invocation.")
    args = parser.parse_args()
    written = run(**vars(args))
    print(f"Wrote {len(written)} solver-only replay timing records.")


if __name__ == "__main__":
    main()
