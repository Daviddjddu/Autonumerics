"""Solver-speed benchmark: rerun fixed pilot solvers here and compare with the M3 baseline.

Runs each case in bench_cases/ alone (single-core speed), then runs K copies at once for each
concurrency level K (slowdown from shared memory bandwidth and lower clocks under load).
Same sandbox, thread limits and solver worker as the experiment runner. No API calls.

  python3 paper_revision_work/bench_server.py --levels 1 16 32 48 64
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path(__file__).resolve().parent
V2 = WORK.parent / "AutoNumerics_V2/src"
CASES = sorted((WORK / "bench_cases").glob("case_*"))
HEAVY_GB = 4.0  # cases above this peak memory run only alone, never in the concurrent phase


def run_case(case, scratch):
    directory = Path(tempfile.mkdtemp(dir=scratch))
    shutil.copy(case / "solver.py", directory)
    shutil.copy(case / "request.json", directory)
    env = {name: os.environ[name] for name in ("PATH", "TMPDIR", "LD_LIBRARY_PATH") if name in os.environ}
    env.update(PYTHONPATH=str(V2), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    start = time.perf_counter()
    subprocess.run([sys.executable, str(WORK / "solver_worker.py")], cwd=directory, env=env,
                   capture_output=True, text=True, timeout=300)
    wall = time.perf_counter() - start
    result = json.loads((directory / "execution.json").read_text())
    shutil.rmtree(directory, ignore_errors=True)
    return {"case": case.name, "status": result["status"], "solver_seconds": result.get("runtime_seconds"),
            "wall_seconds": wall, "peak_gb": (result.get("peak_memory_bytes") or 0) / 2**30}


def machine():
    info = {"host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
            "cpus": os.cpu_count(), "processor": platform.processor()}
    try:
        info["cpu_model"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                                 if line.startswith("model name"))
        info["mem_total_gb"] = int(next(line.split()[1] for line in open("/proc/meminfo")
                                        if line.startswith("MemTotal"))) / 2**20
    except (OSError, StopIteration):
        pass
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 16, 32, 48, 64])
    parser.add_argument("--out", default=str(WORK / "tables" / f"bench_{platform.node()}.json"))
    args = parser.parse_args()
    scratch = Path(tempfile.mkdtemp(prefix="bench_"))
    report = {"machine": machine(), "alone": [], "concurrent": {}}
    print(json.dumps(report["machine"]))

    # M3 baseline: the same cases run alone on the paper's Apple M3 (tables/bench_m3.json, 2026-12-20).
    baseline_file = WORK / "tables" / "bench_m3.json"
    m3 = ({row["case"]: row["solver_seconds"] for row in json.loads(baseline_file.read_text())["alone"]}
          if baseline_file.is_file() else {})
    for case in CASES:
        origin = json.loads((case / "origin.json").read_text())
        row = run_case(case, scratch)
        row["m3_alone_seconds"] = m3.get(case.name, origin["pilot_runtime_s"])
        report["alone"].append(row)
        print(f"alone {case.name}: {row['solver_seconds']:.1f}s here vs {row['m3_alone_seconds']:.1f}s on M3 "
              f"(x{row['solver_seconds']/row['m3_alone_seconds']:.2f}), {row['peak_gb']:.1f} GB, {row['status']}")
    alone = {row["case"]: row["solver_seconds"] for row in report["alone"]}
    ratios = [row["solver_seconds"] / row["m3_alone_seconds"] for row in report["alone"]]
    report["single_core_ratio_vs_m3_median"] = statistics.median(ratios)

    light = [case for case, row in zip(CASES, report["alone"]) if row["peak_gb"] < HEAVY_GB]
    for level in args.levels:
        if level == 1:
            continue
        jobs = [light[i % len(light)] for i in range(level)]
        with ThreadPoolExecutor(level) as pool:
            rows = list(pool.map(lambda case: run_case(case, scratch), jobs))
        slow = [row["solver_seconds"] / alone[row["case"]] for row in rows if row["status"] == "succeeded"]
        report["concurrent"][level] = {"median_slowdown": statistics.median(slow), "max_slowdown": max(slow),
                                       "failed": sum(row["status"] != "succeeded" for row in rows)}
        print(f"{level:3d} at once: median x{statistics.median(slow):.2f}, max x{max(slow):.2f} vs alone, "
              f"failed {report['concurrent'][level]['failed']}")

    shutil.rmtree(scratch, ignore_errors=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"single-core speed vs M3 alone: x{report['single_core_ratio_vs_m3_median']:.2f} "
          f"(>1 means slower here). Saved {args.out}")


if __name__ == "__main__":
    main()
