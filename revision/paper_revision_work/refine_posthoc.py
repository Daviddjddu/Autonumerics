"""Exploratory post-hoc check (not pre-registered): would evidence-driven grid refinement rescue failures?

For every main/multi_full trial with a selected solver, rerun the *selected* code unchanged with its plan
refined x2 and x4 (selection_evidence._scaled: spatial counts x f, time step / f^2, the same scaling the
blind self-convergence layer uses), under the same 120 s solver limit, in the same sandbox (solver_worker.py).
Score each output with the private scorer. No API calls, no code edits, no reference data used to decide
anything. Policy "finest successful level" = use the finest level that ran within the limit and whose output
grid actually changed; it needs no reference and is reported next to the original result.
Writes tables/post_run/refine_posthoc.csv and refine_posthoc_summary.json.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from case_protocol import score
from selection_evidence import _scaled, _v1_counts

WORK = Path(__file__).resolve().parent
V2 = WORK.parent / "AutoNumerics_V2/src"
LEVELS = (2, 4)


def run(directory, source, request, plan):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "solver.py").write_text(source)
    (directory / "request.json").write_text(json.dumps({**request, "plan": plan}, indent=1))
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR") if k in os.environ}
    env.update(PYTHONPATH=str(V2), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    try:
        subprocess.run([sys.executable, str(WORK / "solver_worker.py")], cwd=directory, env=env,
                       capture_output=True, timeout=request["timeout"] + 30)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    path = directory / "execution.json"
    if not path.exists():
        return {"status": "worker_crash"}
    status = json.loads(path.read_text())
    return {"status": status["status"], "error": (status.get("error") or "")[-160:],
            "seconds": status.get("runtime_seconds")}


def scored(problem, npz):
    try:
        ev = score(problem, npz)
    except Exception as error:
        return None, False, str(error)[:120]
    err = float(ev["relative_l2"])
    if ev.get("relative_interface_error") is not None:
        err = max(err, float(ev["relative_interface_error"]))
    return err, bool(ev["passed"]), ""


def trial(args):
    t, root, out = args
    attempt = sorted((root / t["job_id"]).glob("attempt_*"))[-1]
    lock = attempt / "selection_lock.json"
    if not lock.exists():
        return None
    selected = attempt / json.loads(lock.read_text())["solver"].split("/")[0]
    request = json.loads((selected / "request.json").read_text())
    source = (selected / "solver.py").read_text()
    base_err, base_pass, _ = scored(t["problem_id"], selected / "solver_output.npz")
    base_shape = np.load(selected / "solver_output.npz")["u"].shape
    row = {"job_id": t["job_id"], "problem": t["problem_id"], "recorded_status": t["status"],
           "base_err": base_err, "base_pass": base_pass, "base_shape": str(base_shape),
           "v1_plan": _v1_counts(request["plan"]) is not None}
    policy = (base_err, base_pass, 1)
    for f in LEVELS:
        d = out / t["job_id"] / f"x{f}"
        if (d / "execution.json").exists():
            status = json.loads((d / "execution.json").read_text())
            res = {"status": status["status"], "error": (status.get("error") or "")[-160:],
                   "seconds": status.get("runtime_seconds")}
        else:
            res = run(d, source, request, _scaled(request["plan"], f, _v1_counts(request["plan"]) is not None))
        err = ok = None
        changed = False
        if res["status"] == "succeeded":
            shape = np.load(d / "solver_output.npz")["u"].shape
            changed = shape != base_shape
            err, ok, invalid = scored(t["problem_id"], d / "solver_output.npz")
            if invalid:
                res["error"] = "scorer: " + invalid
        row.update({f"x{f}_status": res["status"], f"x{f}_seconds": res.get("seconds"),
                    f"x{f}_grid_changed": changed, f"x{f}_err": err, f"x{f}_pass": ok,
                    f"x{f}_error": res.get("error", "")})
        if res["status"] == "succeeded" and changed and err is not None:
            policy = (err, ok, f)
    row.update(policy_err=policy[0], policy_pass=policy[1], policy_level=policy[2])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=WORK.parent / "server_results_20261220/paper_revision_work")
    ap.add_argument("--out", type=Path, default=WORK / "runs/refine_posthoc_20261221")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    trials = [t for t in csv.DictReader(open(args.root / "tables/realtime/per_trial.csv"))
              if t["phase"] == "main" and t["condition"] == "multi_full"]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [r for r in pool.map(trial, [(t, args.root / "runs/realtime", args.out) for t in trials]) if r]
    rows.sort(key=lambda r: r["job_id"])
    path = WORK / "tables/post_run/refine_posthoc.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    summary = {"trials_with_selected_solver": len(rows), "multi_full_trials": len(trials),
               "original_pass": sum(r["recorded_status"] == "pass" for r in rows),
               "policy_pass": sum(bool(r["policy_pass"]) for r in rows),
               "rescued": [r["job_id"] for r in rows if r["policy_pass"] and r["recorded_status"] != "pass"],
               "broken": [r["job_id"] for r in rows if not r["policy_pass"] and r["recorded_status"] == "pass"],
               "by_problem": {}}
    for f in LEVELS:
        summary[f"x{f}"] = {"succeeded": sum(r[f"x{f}_status"] == "succeeded" for r in rows),
                            "timeout": sum(r[f"x{f}_status"] in ("timeout", "failed") and "exceeded" in
                                           (r[f"x{f}_error"] or "") or r[f"x{f}_status"] == "timeout" for r in rows),
                            "grid_unchanged": sum(r[f"x{f}_status"] == "succeeded" and not r[f"x{f}_grid_changed"]
                                                  for r in rows),
                            "pass": sum(bool(r[f"x{f}_pass"]) for r in rows)}
    for p in sorted({r["problem"] for r in rows}):
        rs = [r for r in rows if r["problem"] == p]
        summary["by_problem"][p] = {"n": len(rs), "original": sum(r["recorded_status"] == "pass" for r in rs),
                                    "policy": sum(bool(r["policy_pass"]) for r in rs),
                                    "x2_pass": sum(bool(r["x2_pass"]) for r in rs),
                                    "x4_pass": sum(bool(r["x4_pass"]) for r in rs),
                                    "median_err_base": float(np.median([r["base_err"] for r in rs if r["base_err"] is not None] or [np.nan])),
                                    "median_err_policy": float(np.median([r["policy_err"] for r in rs if r["policy_err"] is not None] or [np.nan]))}
    (WORK / "tables/post_run/refine_posthoc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
