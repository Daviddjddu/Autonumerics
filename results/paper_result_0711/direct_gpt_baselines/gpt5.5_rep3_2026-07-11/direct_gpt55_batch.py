#!/usr/bin/env python3
"""Direct GPT-4.1 code-generation baseline using the OpenAI Batch API.

The Batch payload intentionally contains only solver-visible PDE data. The
evaluator-only specification, including any analytic solution, is kept local.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
FROZEN_SCRIPTS = WORKSPACE / "paper_basis_0710" / "scripts"
sys.path.insert(0, str(FROZEN_SCRIPTS))

from analytic_utils import analytic_solution  # noqa: E402
from runner_single_prob import (  # noqa: E402
    SolverTimeoutError,
    _align_exact_to_result,
    _expected_num_fields_for_result,
    _infer_cell_volume,
    _solver_visible_pde_spec,
    _strip_code_fences,
    _timeout_handler,
    _validate_solver_time_horizon,
    compute_residual_l2,
    run_generated_solver,
)


MODEL = "gpt-5.5-2026-04-23"
SOLVER_TIMEOUT_S = 120
ORIGINAL24_MANIFEST = WORKSPACE / "paper_basis_0710" / "main_pipeline" / "original24" / "manifest.json"
BLOCKED_KEYS = {
    "analytic_solution",
    "exact_solution",
    "closed_form_solution",
    "true_solution",
    "manufactured_solution",
    "analytic_solution_present",
    "exact_solution_present",
    "manufactured_solution_present",
    "analytic_solution_status",
    "analytic_solution_source_text",
}
ANSWER_TEXT = re.compile(
    r"\b(?:exact|analytic|manufactured|closed[- ]form|true)\s+solution\b",
    re.IGNORECASE,
)

DIRECT_SYSTEM = """You are a numerical PDE programmer. Write one complete,
self-contained NumPy-only Python implementation of solve_pde(pde_spec, plan).
The function must solve the provided PDE using only the supplied governing
data, source/forcing terms, initial conditions, and boundary conditions.
Return a dictionary with array-valued `u`, `coords`, and an array-valued
pointwise `residual` of the same shape as `u`. For time-dependent problems,
return `t` or `coords['t']` ending exactly at the stated final time. Choose a
stable method, grid, and timestep yourself. Do not use external packages, do
not use unavailable reference data, and do not infer or reconstruct any hidden
answer. Return only Python code, without Markdown fences or explanation."""


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text())


def _base_url() -> str:
    return os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def _api_request(path: str, method: str = "GET", payload: dict | None = None) -> dict:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for Batch API operations.")
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"{_base_url()}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"OpenAI API {method} {path} failed ({exc.code}): {detail}") from exc


def _upload_batch_file(path: Path) -> dict:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for Batch API operations.")
    boundary = f"----AutoNumericsBatch{uuid.uuid4().hex}"
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        "batch\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/jsonl\r\n\r\n"
    ).encode()
    body = prefix + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{_base_url()}/files",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"Batch file upload failed ({exc.code}): {detail}") from exc


def _download_file(file_id: str, destination: Path) -> None:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required for Batch API operations.")
    request = urllib.request.Request(
        f"{_base_url()}/files/{file_id}/content",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())


def _assert_solver_input_is_safe(value: Any, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in BLOCKED_KEYS:
                raise ValueError(f"Blocked evaluator-only key in Batch input: {path}.{key}")
            _assert_solver_input_is_safe(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_solver_input_is_safe(item, f"{path}[{index}]")
    elif isinstance(value, str) and ANSWER_TEXT.search(value):
        raise ValueError(f"Answer-bearing text remained in Batch input at {path}: {value[:160]!r}")


def _direct_plan(problem_id: str) -> dict:
    return {
        "plan_id": "direct_gpt_4_1_single_call",
        "description": "Direct GPT-5.5 chooses its numerical method without planner or selector assistance.",
        "time_stepping": {},
        "baseline_problem_id": problem_id,
    }


def _original24_problem_ids() -> list[str]:
    rows = _json_load(ORIGINAL24_MANIFEST)
    ids = [row["problem_id"] for row in rows]
    if len(ids) != 24 or len(set(ids)) != 24:
        raise RuntimeError(f"Expected exactly 24 canonical Original24 IDs, found {len(ids)}.")
    return ids


def _solver_input(problem_id: str) -> tuple[dict, dict]:
    source = WORKSPACE / "paper_basis_0710" / "main_pipeline" / "original24" / problem_id / "pde_spec.json"
    if not source.exists():
        raise RuntimeError(f"Missing frozen evaluator specification for {problem_id}: {source}")
    evaluator_spec = copy.deepcopy(_json_load(source))
    evaluator_spec["id"] = problem_id
    visible = _solver_visible_pde_spec(evaluator_spec)
    _assert_solver_input_is_safe(visible)
    return evaluator_spec, visible


def _prompt(problem_id: str, visible: dict, plan: dict) -> str:
    return (
        "Implement a numerical solver for this PDE. The JSON below is the complete "
        "solver-visible problem input.\n\n"
        f"problem_id: {problem_id}\n"
        f"pde_spec: {json.dumps(visible, indent=2)}\n\n"
        f"plan interface: {json.dumps(plan, indent=2)}\n"
    )


def prepare(_: argparse.Namespace) -> None:
    lines = []
    manifest = []
    for problem_id in _original24_problem_ids():
        evaluator_spec, visible = _solver_input(problem_id)
        plan = _direct_plan(problem_id)
        run_dir = ROOT / "runs" / problem_id
        _json_dump(run_dir / "solver_visible_pde_spec.json", visible)
        _json_dump(run_dir / "evaluator_only_pde_spec.json", evaluator_spec)
        _json_dump(run_dir / "direct_plan.json", plan)
        lines.append(
            json.dumps(
                {
                    "custom_id": problem_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": MODEL,
                        "reasoning_effort": "medium",
                        "max_completion_tokens": 12000,
                        "messages": [
                            {"role": "system", "content": DIRECT_SYSTEM},
                            {"role": "user", "content": _prompt(problem_id, visible, plan)},
                        ],
                    },
                }
            )
        )
        manifest.append({"problem_id": problem_id, "model": MODEL, "reasoning_effort": "medium", "request_count": 1})
    (ROOT / "requests.jsonl").write_text("\n".join(lines) + "\n")
    _json_dump(ROOT / "request_manifest.json", manifest)
    print(f"Prepared {len(lines)} sanitized direct GPT-5.5 Batch requests at {ROOT / 'requests.jsonl'}")


def submit(_: argparse.Namespace) -> None:
    request_file = ROOT / "requests.jsonl"
    if not request_file.exists():
        raise RuntimeError("Run `prepare` before `submit`.")
    uploaded = _upload_batch_file(request_file)
    batch = _api_request(
        "/batches",
        method="POST",
        payload={
            "input_file_id": uploaded["id"],
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "metadata": {"experiment": "direct_gpt_5_5_original24_single_call"},
        },
    )
    _json_dump(ROOT / "submission.json", {"uploaded_file": uploaded, "batch": batch})
    print(f"Submitted Batch API job: {batch['id']}")


def _batch_id() -> str:
    submission = _json_load(ROOT / "submission.json")
    return submission["batch"]["id"]


def status(_: argparse.Namespace) -> None:
    batch = _api_request(f"/batches/{_batch_id()}")
    _json_dump(ROOT / "batch_status.json", batch)
    counts = batch.get("request_counts", {})
    print(f"{batch.get('status')}: completed={counts.get('completed', 0)} failed={counts.get('failed', 0)} total={counts.get('total', 0)}")


def download(_: argparse.Namespace) -> None:
    batch = _api_request(f"/batches/{_batch_id()}")
    _json_dump(ROOT / "batch_status.json", batch)
    if batch.get("status") != "completed":
        raise RuntimeError(f"Batch is {batch.get('status')}, not completed.")
    if not batch.get("output_file_id"):
        raise RuntimeError("Completed batch has no output_file_id.")
    _download_file(batch["output_file_id"], ROOT / "batch_output.jsonl")
    if batch.get("error_file_id"):
        _download_file(batch["error_file_id"], ROOT / "batch_errors.jsonl")
    print("Downloaded Batch output.")


def _final_time(result: dict, pde_spec: dict) -> float:
    coords = result.get("coords", {}) or {}
    time_values = result.get("t", coords.get("t"))
    if time_values is not None and np.asarray(time_values).size:
        return float(np.asarray(time_values).reshape(-1)[-1])
    span = pde_spec.get("t_span", pde_spec.get("time_span"))
    if isinstance(span, (list, tuple)) and len(span) >= 2:
        return float(span[-1])
    return 0.0


def _evaluate_one(problem_id: str, code: str) -> dict:
    run_dir = ROOT / "runs" / problem_id
    evaluator_spec = _json_load(run_dir / "evaluator_only_pde_spec.json")
    visible = _json_load(run_dir / "solver_visible_pde_spec.json")
    plan = _json_load(run_dir / "direct_plan.json")
    code = _strip_code_fences(code)
    (run_dir / "generated_solver.py").write_text(code.rstrip() + "\n")
    started = time.monotonic()
    try:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(SOLVER_TIMEOUT_S)
        result = run_generated_solver(code, visible, plan)
        signal.alarm(0)
        _validate_solver_time_horizon(result, visible)
        runtime_s = time.monotonic() - started
        coords = result.get("coords", {}) or {}
        u = np.asarray(result["u"])
        time_values = result.get("t", coords.get("t"))
        if time_values is not None:
            time_values = np.asarray(time_values)
            if time_values.size > 1:
                nt = int(time_values.size)
                if u.ndim > 0 and u.shape[0] == nt:
                    u = u[-1]
                elif u.ndim > 0 and u.shape[-1] == nt:
                    u = u[..., -1]
        analytic = evaluator_spec.get("analytic_solution")
        if analytic:
            exact = analytic_solution(
                coords,
                _final_time(result, evaluator_spec),
                evaluator_spec,
                expected_num_fields=_expected_num_fields_for_result(u, coords, evaluator_spec),
            )
            if exact is None:
                raise RuntimeError("Evaluator could not evaluate the declared analytic solution.")
            exact = _align_exact_to_result(np.asarray(exact), u, coords, evaluator_spec)
            dv = _infer_cell_volume({k: v for k, v in coords.items() if k != "t"})
            l2 = float(np.sqrt(np.sum(np.abs(u - exact) ** 2) * dv) / (np.sqrt(np.sum(np.abs(exact) ** 2) * dv) + 1e-12))
            metrics = {"runtime_s": runtime_s, "l2_error": l2, "residual_l2": None, "relative_residual": None}
        else:
            residual_result = dict(result)
            residual_result["u"] = u
            residual_values = result.get("residual")
            if residual_values is not None:
                residual_values = np.asarray(residual_values)
                if time_values is not None and time_values.size > 1:
                    nt = int(time_values.size)
                    if residual_values.ndim > 0 and residual_values.shape[0] == nt:
                        residual_values = residual_values[-1]
                    elif residual_values.ndim > 0 and residual_values.shape[-1] == nt:
                        residual_values = residual_values[..., -1]
                residual_result["residual"] = residual_values
            residual, note = compute_residual_l2(evaluator_spec, residual_result)
            metrics = {
                "runtime_s": runtime_s,
                "l2_error": None,
                "residual_l2": residual.get("residual"),
                "relative_residual": residual.get("relative_residual"),
                "residual_note": note,
            }
        record = {"problem_id": problem_id, "status": "success", **metrics}
        _json_dump(run_dir / "result.json", record)
        return record
    except Exception as exc:
        signal.alarm(0)
        record = {"problem_id": problem_id, "status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
        _json_dump(run_dir / "result.json", record)
        return record


def _summary_row(record: dict) -> dict:
    """Support result files written before metrics were flattened."""
    if isinstance(record.get("metrics"), dict):
        return {key: value for key, value in record.items() if key != "metrics"} | record["metrics"]
    return record


def evaluate(_: argparse.Namespace) -> None:
    output = ROOT / "batch_output.jsonl"
    if not output.exists():
        raise RuntimeError("Run `download` before `evaluate`.")
    responses = {}
    for line in output.read_text().splitlines():
        item = json.loads(line)
        responses[item["custom_id"]] = item
    rows = []
    for problem_id in _original24_problem_ids():
        existing = ROOT / "runs" / problem_id / "result.json"
        if existing.exists():
            reused = _summary_row(_json_load(existing))
            reused.setdefault("problem_id", problem_id)
            rows.append(reused)
            print(f"[{len(rows)}/24] {problem_id}: reused {rows[-1]['status']}", flush=True)
            continue
        item = responses.get(problem_id)
        if not item or item.get("error") or item.get("response", {}).get("status_code") != 200:
            rows.append({"problem_id": problem_id, "status": "api_failed", "error": (item or {}).get("error")})
            continue
        try:
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "evaluate-one", "--problem-id", problem_id],
                cwd=WORKSPACE,
                capture_output=True,
                text=True,
                timeout=SOLVER_TIMEOUT_S + 30,
            )
        except subprocess.TimeoutExpired as exc:
            completed = subprocess.CompletedProcess(exc.cmd, returncode=-9, stdout="", stderr="worker timeout")
        if existing.exists():
            rows.append(_json_load(existing))
        else:
            rows.append(
                {
                    "problem_id": problem_id,
                    "status": "worker_crash",
                    "error": f"isolated evaluator exited {completed.returncode}: {completed.stderr[-800:]}",
                }
            )
        print(f"[{len(rows)}/24] {problem_id}: {rows[-1]['status']}", flush=True)
    _json_dump(ROOT / "summary.json", rows)
    fields = sorted({key for row in rows for key in row})
    with (ROOT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluation complete: {sum(row['status'] == 'success' for row in rows)}/{len(rows)} successful.")


def evaluate_one(args: argparse.Namespace) -> None:
    if not args.problem_id:
        raise RuntimeError("evaluate-one requires --problem-id")
    responses = {}
    for line in (ROOT / "batch_output.jsonl").read_text().splitlines():
        item = json.loads(line)
        responses[item["custom_id"]] = item
    item = responses.get(args.problem_id)
    if not item or item.get("error") or item.get("response", {}).get("status_code") != 200:
        raise RuntimeError(f"No successful Batch response for {args.problem_id}")
    code = item["response"]["body"]["choices"][0]["message"]["content"]
    _evaluate_one(args.problem_id, code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "submit", "status", "download", "evaluate", "evaluate-one"])
    parser.add_argument("--problem-id", default=None)
    args = parser.parse_args()
    {
        "prepare": prepare,
        "submit": submit,
        "status": status,
        "download": download,
        "evaluate": evaluate,
        "evaluate-one": evaluate_one,
    }[args.command](args)


if __name__ == "__main__":
    main()
