"""CLI for the isolated Blind Evaluator sidecar."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from . import agent_blind_evaluator
from .blind_evaluator_agent import evaluate_bundle as evaluate_execution_metadata_baseline
from .integrity import load_manifest, manifest_digest, verify_manifest
from .read_existing_artifacts import iter_problem_artifacts, load_problem_bundle
from .schemas import BLIND_EVALUATOR_VERSION, validate_blind_selection


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _write_private_alias_map(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Private alias map already exists: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(
    *,
    existing_results_root: Path,
    output_root: Path,
    private_root: Path,
    frozen_manifest: Path,
    seed: int,
    mode: str,
    model: str | None = None,
    temperature: float = 0.0,
    requester: Callable[..., str] | None = None,
    timing_root: Path | None = None,
    timing_experiment: str | None = None,
    timing_run_id: str | Sequence[str] | None = None,
    code_artifacts_root: Path | None = None,
    experiment_label: str | None = None,
    problem_ids: Sequence[str] | None = None,
) -> list[Path]:
    if mode not in {"execution_metadata_baseline", "agent_blind_evaluator"}:
        raise ValueError(f"Unsupported evaluator mode: {mode}")
    if mode == "agent_blind_evaluator" and not model:
        raise ValueError("agent_blind_evaluator mode requires --model")
    expected_manifest = load_manifest(frozen_manifest)
    before = verify_manifest(Path.cwd(), expected_manifest)
    if not before["ok"]:
        raise RuntimeError(f"Frozen artifact verification failed before run: {before}")

    requested_problem_ids = set(problem_ids or [])
    artifacts = iter_problem_artifacts(existing_results_root)
    if requested_problem_ids:
        artifacts = [artifact for artifact in artifacts if artifact[0].name in requested_problem_ids]
        found_problem_ids = {artifact[0].name for artifact in artifacts}
        missing_problem_ids = requested_problem_ids.difference(found_problem_ids)
        if missing_problem_ids:
            raise ValueError(f"Requested problem IDs are absent from {existing_results_root}: {sorted(missing_problem_ids)}")

    written: list[Path] = []
    experiment_label = experiment_label or existing_results_root.resolve().name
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
        if mode == "execution_metadata_baseline":
            result = evaluate_execution_metadata_baseline(bundle)
            evaluator_mode_version = "execution_metadata_baseline_v1"
            prompt_hash = None
        else:
            result = agent_blind_evaluator.evaluate_bundle(
                bundle,
                model=model or "",
                temperature=temperature,
                requester=requester,
            )
            evaluator_mode_version = agent_blind_evaluator.AGENT_EVALUATOR_VERSION
            prompt_hash = agent_blind_evaluator.prompt_sha256()
        selection = {
            "problem_id": bundle["problem_id"],
            "candidate_pool_scope": scope,
            "experiment_label": experiment_label,
            "blind_evaluator_version": BLIND_EVALUATOR_VERSION,
            **result,
            "input_manifest_hash": manifest_digest(bundle),
            "mode": mode,
            "evaluator_mode_version": evaluator_mode_version,
            "prompt_sha256": prompt_hash,
            "model": model if mode == "agent_blind_evaluator" else None,
            "temperature": temperature if mode == "agent_blind_evaluator" else None,
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "locked": True,
        }
        validate_blind_selection(selection)
        selection_path = output_root / mode / experiment_label / scope / bundle["problem_id"] / "blind_selection.json"
        private_path = private_root / mode / experiment_label / scope / "alias_maps" / f"{bundle['problem_id']}.json"
        _write_json_exclusive(selection_path, selection)
        try:
            _write_private_alias_map(
                private_path,
                {
                    "problem_id": bundle["problem_id"],
                    "input_manifest_hash": selection["input_manifest_hash"],
                    "alias_to_original_candidate_id": alias_map,
                },
            )
        except Exception:
            selection_path.unlink(missing_ok=True)
            raise
        written.append(selection_path)

    after = verify_manifest(Path.cwd(), expected_manifest)
    if not after["ok"]:
        raise RuntimeError(f"Frozen artifact verification failed after run: {after}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one isolated Blind Evaluator mode.")
    parser.add_argument("--existing-results-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("blind_evaluator_outputs"))
    parser.add_argument("--private-root", type=Path, default=Path("blind_evaluator_private"))
    parser.add_argument(
        "--frozen-manifest",
        type=Path,
        default=Path("frozen_artifacts_manifest.json"),
    )
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument(
        "--mode",
        choices=("execution_metadata_baseline", "agent_blind_evaluator"),
        default="execution_metadata_baseline",
    )
    parser.add_argument("--model", help="Required only for agent_blind_evaluator mode.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timing-root", type=Path, help="Sidecar root containing solver_replay_timing records.")
    parser.add_argument("--code-artifacts-root", type=Path, help="Read-only root searched only for byte-identical PDE/candidate code artifacts.")
    parser.add_argument("--timing-experiment", help="Replay experiment key, e.g. original24_main.")
    parser.add_argument(
        "--timing-run-id",
        action="append",
        help="Replay run namespace to load timing records from; repeat in priority order.",
    )
    parser.add_argument("--experiment-label", help="Output namespace; defaults to the frozen results-root directory name.")
    parser.add_argument("--problem-id", action="append", help="Evaluate only this frozen PDE ID; repeat as needed.")
    args = parser.parse_args()
    written = run(
        existing_results_root=args.existing_results_root,
        output_root=args.output_root,
        private_root=args.private_root,
        frozen_manifest=args.frozen_manifest,
        seed=args.seed,
        mode=args.mode,
        model=args.model,
        temperature=args.temperature,
        timing_root=args.timing_root,
        timing_experiment=args.timing_experiment,
        timing_run_id=args.timing_run_id,
        code_artifacts_root=args.code_artifacts_root,
        experiment_label=args.experiment_label,
        problem_ids=args.problem_id,
    )
    print(f"Wrote {len(written)} authoritative blind selections.")


if __name__ == "__main__":
    main()
