#!/usr/bin/env python3
"""Validate the frozen Benchmark-200 release and evaluated subsets."""

from __future__ import annotations

import hashlib
import json
import runpy
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks"
PIPELINE_DIR = ROOT / "implementation" / "main_pipeline"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _descriptions_by_id(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {str(row["id"]): str(row["description"]).strip() for row in rows}


def main() -> None:
    release_path = BENCHMARK_DIR / "benchmark_200_v1.json"
    manifest_path = BENCHMARK_DIR / "benchmark_200_v1_manifest.json"
    python_path = BENCHMARK_DIR / "Benchmark-200.py"

    release = json.loads(release_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    python_release = runpy.run_path(str(python_path))["PDE_BENCHMARKS"]

    if len(release) != 200 or len({row["id"] for row in release}) != 200:
        raise ValueError("Benchmark release must contain exactly 200 unique IDs")
    if python_release != release:
        raise ValueError("Benchmark-200.py and benchmark_200_v1.json differ")
    if manifest["output_sha256"] != _sha256(release_path):
        raise ValueError("Benchmark JSON does not match its release manifest")
    if manifest["python_entrypoint_sha256"] != _sha256(python_path):
        raise ValueError("Benchmark Python entrypoint does not match its release manifest")

    sys.path.insert(0, str(PIPELINE_DIR))
    try:
        from problem_lists_0125 import _get_library

        original24 = _get_library("original24")
        hard25 = _get_library("hard")
        runner_release = _get_library("benchmark200")
    finally:
        sys.path.pop(0)

    if runner_release != release:
        raise ValueError("Runner Benchmark-200 catalog differs from the release JSON")

    release_by_id = _descriptions_by_id(release)
    for subset_name, expected in (("original24", original24), ("hard25", hard25)):
        for problem_id, description in _descriptions_by_id(expected).items():
            if release_by_id.get(problem_id) != description:
                raise ValueError(
                    f"{subset_name} problem {problem_id} is missing or has a different description"
                )

    counts: dict[str, int] = {}
    for row in release:
        key = row.get("evaluation_subset") or "unevaluated_general"
        counts[key] = counts.get(key, 0) + 1
    expected_counts = {"original24": 24, "hard25": 25, "unevaluated_general": 151}
    if counts != expected_counts:
        raise ValueError(f"Unexpected release subset counts: {counts}")

    print(
        "Benchmark-200 validation passed: "
        "200 unique problems; Original-24=24; Hard-25=25; general=151."
    )


if __name__ == "__main__":
    main()
