"""Portable Python entrypoint for AutoNumerics Benchmark-200 v1.0.0."""
from __future__ import annotations

import json
from pathlib import Path

_PATH = Path(__file__).with_name("benchmark_200_v1.json")
PDE_BENCHMARKS = json.loads(_PATH.read_text(encoding="utf-8"))
