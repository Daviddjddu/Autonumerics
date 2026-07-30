"""Batch API runner for the isolated agent Blind Evaluator.

The module is sidecar-only. It builds sanitized requests from frozen artifacts,
stores Batch bookkeeping privately, and writes authoritative selections only
through the standard Blind Evaluator output layout during ``collect``.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import agent_blind_evaluator
from .integrity import load_manifest, manifest_digest, verify_manifest
from .read_existing_artifacts import iter_problem_artifacts, load_problem_bundle
from .run_blind_evaluator import _write_json_exclusive, _write_private_alias_map
from .schemas import BLIND_EVALUATOR_VERSION, validate_blind_selection


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _base_url() -> str:
    return os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def _api_request(path: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for Batch API submit, status, and download operations.")
    request = urllib.request.Request(
        f"{_base_url()}{path}",
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        method=method,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenAI API {method} {path} failed ({exc.code}): {exc.read().decode(errors='replace')}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI API request could not reach {_base_url()}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected OpenAI API response for {path}")
    return data


def _upload_batch_file(path: Path) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for Batch API submission.")
    boundary = f"----BlindEvaluatorBatch{uuid.uuid4().hex}"
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        "batch\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/jsonl\r\n\r\n"
    ).encode("utf-8")
    body = prefix + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")
    request = urllib.request.Request(
        f"{_base_url()}/files",
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Batch file upload failed ({exc.code}): {exc.read().decode(errors='replace')}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected Batch file upload response")
    return data


def _download_file(file_id: str, destination: Path) -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for Batch API download.")
    request = urllib.request.Request(f"{_base_url()}/files/{file_id}/content", headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())


def _task_id(problem_id: str, scope: str) -> str:
    return f"{scope}__{problem_id}"


def _job_dir(job_root: Path, experiment_label: str) -> Path:
    return job_root / experiment_label


def prepare(
    *,
    existing_results_root: Path,
    frozen_manifest: Path,
    job_root: Path,
    experiment_label: str,
    model: str,
    seed: int,
    timing_root: Path | None,
    timing_experiment: str | None,
    timing_run_id: Sequence[str] | None,
    temperature: float | None,
    problem_ids: Sequence[str] | None,
    code_artifacts_root: Path | None = None,
) -> Path:
    """Create private, sanitized Batch requests without calling the API."""

    job_dir = _job_dir(job_root, experiment_label)
    if job_dir.exists():
        raise FileExistsError(f"Batch job namespace already exists: {job_dir}")
    expected_manifest = load_manifest(frozen_manifest)
    before = verify_manifest(Path.cwd(), expected_manifest)
    if not before["ok"]:
        raise RuntimeError(f"Frozen artifact verification failed before prepare: {before}")

    requested = set(problem_ids or [])
    artifacts = iter_problem_artifacts(existing_results_root)
    if requested:
        artifacts = [item for item in artifacts if item[0].name in requested]
        found = {item[0].name for item in artifacts}
        missing = requested.difference(found)
        if missing:
            raise ValueError(f"Requested problem IDs are absent from {existing_results_root}: {sorted(missing)}")
    if not artifacts:
        raise ValueError("No candidate pools selected for Batch preparation")

    lines: list[str] = []
    tasks: list[dict[str, Any]] = []
    try:
        for problem_dir, evaluated_path, scope in artifacts:
            bundle, alias_map = load_problem_bundle(
                problem_dir,
                seed=seed,
                timing_root=timing_root,
                timing_experiment=timing_experiment,
                timing_run_id=timing_run_id,
                evaluated_path=evaluated_path,
                scope=scope,
                code_artifacts_root=code_artifacts_root,
            )
            task_id = _task_id(bundle["problem_id"], scope)
            public_payload = agent_blind_evaluator._public_bundle(bundle)
            body: dict[str, Any] = {
                "model": model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": agent_blind_evaluator.load_system_prompt()},
                    {"role": "user", "content": json.dumps(public_payload, sort_keys=True)},
                ],
            }
            if temperature is not None:
                body["temperature"] = temperature
            lines.append(json.dumps({"custom_id": task_id, "method": "POST", "url": "/v1/chat/completions", "body": body}))
            tasks.append(
                {
                    "custom_id": task_id,
                    "problem_id": bundle["problem_id"],
                    "candidate_pool_scope": scope,
                    "input_manifest_hash": manifest_digest(bundle),
                    "alias_to_original_candidate_id": alias_map,
                }
            )
        job_dir.mkdir(parents=True)
        (job_dir / "requests.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        _write_json(
            job_dir / "prepared_job.json",
            {
                "experiment_label": experiment_label,
                "mode": "agent_blind_evaluator",
                "evaluator_mode_version": agent_blind_evaluator.AGENT_EVALUATOR_VERSION,
                "prompt_sha256": agent_blind_evaluator.prompt_sha256(),
                "model": model,
                "temperature": temperature,
                "seed": seed,
                "task_count": len(tasks),
                "tasks": tasks,
            },
        )
    except Exception:
        if job_dir.exists():
            for child in job_dir.iterdir():
                child.unlink()
            job_dir.rmdir()
        raise

    after = verify_manifest(Path.cwd(), expected_manifest)
    if not after["ok"]:
        raise RuntimeError(f"Frozen artifact verification failed after prepare: {after}")
    return job_dir


def submit(*, job_root: Path, experiment_label: str) -> str:
    job_dir = _job_dir(job_root, experiment_label)
    if (job_dir / "submission.json").exists():
        raise FileExistsError("This Batch job has already been submitted")
    requests = job_dir / "requests.jsonl"
    if not requests.is_file():
        raise RuntimeError("Run prepare before submit")
    uploaded = _upload_batch_file(requests)
    batch = _api_request(
        "/batches",
        method="POST",
        payload={
            "input_file_id": uploaded["id"],
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "metadata": {"experiment": f"blind_evaluator_{experiment_label}"},
        },
    )
    _write_json(job_dir / "submission.json", {"uploaded_file": uploaded, "batch": batch})
    return str(batch["id"])


def _batch_id(job_dir: Path) -> str:
    submission = _read_json(job_dir / "submission.json")
    return str(submission["batch"]["id"])


def status(*, job_root: Path, experiment_label: str) -> dict[str, Any]:
    job_dir = _job_dir(job_root, experiment_label)
    batch = _api_request(f"/batches/{_batch_id(job_dir)}")
    _write_json(job_dir / "batch_status.json", batch)
    return batch


def download(*, job_root: Path, experiment_label: str) -> None:
    job_dir = _job_dir(job_root, experiment_label)
    batch = status(job_root=job_root, experiment_label=experiment_label)
    if batch.get("status") != "completed":
        raise RuntimeError(f"Batch is {batch.get('status')}, not completed")
    if not batch.get("output_file_id"):
        raise RuntimeError("Completed Batch has no output_file_id")
    output = job_dir / "batch_output.jsonl"
    if output.exists():
        raise FileExistsError(f"Downloaded output already exists: {output}")
    _download_file(str(batch["output_file_id"]), output)
    error_file_id = batch.get("error_file_id")
    if error_file_id:
        _download_file(str(error_file_id), job_dir / "batch_errors.jsonl")


def collect(
    *,
    frozen_manifest: Path,
    job_root: Path,
    output_root: Path,
    private_root: Path,
    experiment_label: str,
    selection_experiment_label: str | None = None,
) -> list[Path]:
    """Validate completed Batch responses and create authoritative selections."""

    job_dir = _job_dir(job_root, experiment_label)
    output_file = job_dir / "batch_output.jsonl"
    if not output_file.is_file():
        raise RuntimeError("Run download before collect")
    expected_manifest = load_manifest(frozen_manifest)
    before = verify_manifest(Path.cwd(), expected_manifest)
    if not before["ok"]:
        raise RuntimeError(f"Frozen artifact verification failed before collect: {before}")
    prepared = _read_json(job_dir / "prepared_job.json")
    responses = {json.loads(line)["custom_id"]: json.loads(line) for line in output_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    selection_label = selection_experiment_label or experiment_label
    validated: list[tuple[dict[str, Any], dict[str, Any]]] = []
    failures: list[dict[str, str]] = []
    for task in prepared["tasks"]:
        response = responses.get(task["custom_id"])
        if not response or response.get("error") or response.get("response", {}).get("status_code") != 200:
            failures.append({"custom_id": task["custom_id"], "reason": "Batch response missing or non-200"})
            continue
        try:
            content = response["response"]["body"]["choices"][0]["message"]["content"]
            result = agent_blind_evaluator._validate_agent_result(
                agent_blind_evaluator._parse_json_response(content),
                set(task["alias_to_original_candidate_id"]),
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            failures.append({"custom_id": task["custom_id"], "reason": f"Invalid agent response: {exc}"})
            continue
        validated.append((task, result))

    written: list[Path] = []
    private_written: list[Path] = []
    try:
        for task, result in validated:
            problem_id = task["problem_id"]
            scope = task["candidate_pool_scope"]
            selection_path = output_root / "agent_blind_evaluator" / selection_label / scope / problem_id / "blind_selection.json"
            alias_path = private_root / "agent_blind_evaluator" / selection_label / scope / "alias_maps" / f"{problem_id}.json"
            if selection_path.exists() or alias_path.exists():
                raise FileExistsError(f"Blind output already exists for {scope}/{problem_id}")
            selection = {
                "problem_id": problem_id,
                "candidate_pool_scope": scope,
                "experiment_label": selection_label,
                "batch_job_label": experiment_label,
                "blind_evaluator_version": BLIND_EVALUATOR_VERSION,
                **result,
                "input_manifest_hash": task["input_manifest_hash"],
                "mode": "agent_blind_evaluator",
                "evaluator_mode_version": agent_blind_evaluator.AGENT_EVALUATOR_VERSION,
                "prompt_sha256": prepared["prompt_sha256"],
                "model": prepared["model"],
                "temperature": prepared["temperature"],
                "seed": prepared["seed"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "locked": True,
            }
            validate_blind_selection(selection)
            _write_json_exclusive(selection_path, selection)
            try:
                _write_private_alias_map(
                    alias_path,
                    {
                        "problem_id": problem_id,
                        "input_manifest_hash": task["input_manifest_hash"],
                        "alias_to_original_candidate_id": task["alias_to_original_candidate_id"],
                    },
                )
                private_written.append(alias_path)
            except Exception:
                selection_path.unlink(missing_ok=True)
                raise
            written.append(selection_path)
        _write_json(
            job_dir / "collection_report.json",
            {
                "written_count": len(written),
                "selection_experiment_label": selection_label,
                "failures": failures,
            },
        )
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        for path in private_written:
            path.unlink(missing_ok=True)
        raise
    after = verify_manifest(Path.cwd(), expected_manifest)
    if not after["ok"]:
        raise RuntimeError(f"Frozen artifact verification failed after collect: {after}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "submit", "status", "download", "collect"))
    parser.add_argument("--existing-results-root", type=Path)
    parser.add_argument("--experiment-label", required=True)
    parser.add_argument("--selection-experiment-label", help="Destination selection namespace for a repair Batch; defaults to --experiment-label.")
    parser.add_argument("--job-root", type=Path, default=Path("blind_evaluator_private/batch_jobs"))
    parser.add_argument("--output-root", type=Path, default=Path("blind_evaluator_outputs"))
    parser.add_argument("--private-root", type=Path, default=Path("blind_evaluator_private"))
    parser.add_argument("--frozen-manifest", type=Path, default=Path("blind_evaluator_outputs/frozen_artifacts_manifest.json"))
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--timing-root", type=Path)
    parser.add_argument("--timing-experiment")
    parser.add_argument("--timing-run-id", action="append")
    parser.add_argument("--code-artifacts-root", type=Path, help="Read-only root searched only for byte-identical PDE/candidate code artifacts.")
    parser.add_argument("--problem-id", action="append")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.existing_results_root is None:
            parser.error("prepare requires --existing-results-root")
        print(
            prepare(
                existing_results_root=args.existing_results_root,
                frozen_manifest=args.frozen_manifest,
                job_root=args.job_root,
                experiment_label=args.experiment_label,
                model=args.model,
                seed=args.seed,
                timing_root=args.timing_root,
                timing_experiment=args.timing_experiment,
                timing_run_id=args.timing_run_id,
                code_artifacts_root=args.code_artifacts_root,
                temperature=args.temperature,
                problem_ids=args.problem_id,
            )
        )
    elif args.command == "submit":
        print(f"Submitted Batch API job: {submit(job_root=args.job_root, experiment_label=args.experiment_label)}")
    elif args.command == "status":
        batch = status(job_root=args.job_root, experiment_label=args.experiment_label)
        counts = batch.get("request_counts", {})
        print(f"{batch.get('status')}: completed={counts.get('completed', 0)} failed={counts.get('failed', 0)} total={counts.get('total', 0)}")
    elif args.command == "download":
        download(job_root=args.job_root, experiment_label=args.experiment_label)
        print("Downloaded Batch output.")
    else:
        paths = collect(
            frozen_manifest=args.frozen_manifest,
            job_root=args.job_root,
            output_root=args.output_root,
            private_root=args.private_root,
            experiment_label=args.experiment_label,
            selection_experiment_label=args.selection_experiment_label,
        )
        print(f"Wrote {len(paths)} authoritative blind selections.")


if __name__ == "__main__":
    main()
