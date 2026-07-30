"""Subprocess worker for a single offline frozen-solver timing replay."""

from __future__ import annotations

import contextlib
import io
import json
import resource
import sys
import time
from pathlib import Path


def main() -> None:
    task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    source = task["source"]
    namespace: dict[str, object] = {"__name__": "__replayed_solver__"}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(source, "<frozen_solver>", "exec"), namespace)
            solve_pde = namespace.get("solve_pde")
            if not callable(solve_pde):
                raise RuntimeError("Frozen code does not define callable solve_pde")
            start = time.perf_counter()
            result = solve_pde(task["pde_spec"], task["plan"])
            elapsed = time.perf_counter() - start
        print(json.dumps({
            "status": "success",
            "solver_execution_seconds": elapsed,
            "result_keys": sorted(result.keys()) if isinstance(result, dict) else None,
            "max_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }))
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)[:500]}))


if __name__ == "__main__":
    main()
