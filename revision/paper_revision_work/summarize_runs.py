"""Write per-trial CSV and paired problem-level tables from frozen jobs and results."""

import argparse
from collections import Counter, defaultdict
import csv
import os
import json
from pathlib import Path

import numpy as np


WORK = Path(__file__).resolve().parent
FIELDS = ("execution_success", "raw_plans", "accuracy_pass", "diagnostic_coverage", "token_total", "input_tokens", "output_tokens",
          "api_calls", "wall_seconds", "api_seconds", "solver_seconds", "estimated_cost_usd", "relative_l2",
          "planned_candidates", "dispatched_candidates", "rule_rejected_candidates", "all_rejected_fallback",
          "solver_attempts", "solver_attempt_successes")


def describe(values):
    observed = [value for value in values if value is not None]
    if not observed:
        return {"n": 0}
    a = np.asarray(observed, dtype=float)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "p25": float(np.quantile(a, .25)), "p75": float(np.quantile(a, .75))}


def interval(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    draws = np.random.default_rng(20261219).choice(a, size=(5000, len(a)), replace=True)
    low, high = np.quantile(draws.mean(axis=1), [.025, .975])
    return {"problems": len(a), "mean_difference": float(a.mean()), "ci95": [float(low), float(high)]}


def paired(group, baseline, outcome):
    base = {(row["problem_id"], row["trial"]): row for row in baseline}
    differences = defaultdict(list)
    for result in group:
        key = result["problem_id"], result["trial"]
        if key in base and result.get(outcome) is not None and base[key].get(outcome) is not None:
            differences[key[0]].append(float(result[outcome]) - float(base[key][outcome]))
    return {"paired_trials": sum(map(len, differences.values())),
            "problem_bootstrap": interval([float(np.mean(values)) for values in differences.values()])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=WORK / "config/jobs.csv")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phases", nargs="+", default=["main", "ablation"])
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    with args.manifest.open() as stream:
        planned = [row for row in csv.DictReader(stream) if row["phase"] in args.phases]
    if not planned:
        parser.error("No matching jobs in the manifest")
    trials = []
    for job in planned:
        paths = sorted((args.runs/job["job_id"]).glob("attempt_*/result.json"))
        observed = json.loads(paths[-1].read_text()) if paths else {}
        status = observed.get("status", "missing")
        evaluation = observed.get("private_evaluation") or {}
        trials.append({**job, "status": status, "attempts": len(paths), "result": os.path.relpath(paths[-1].resolve(), WORK.parent) if paths else None,
                       "model": observed.get("model"), "token_cap": observed.get("token_cap"),
                       "accuracy_pass": None if job["phase"] == "expansion" else status == "pass",
                       "diagnostic_coverage": (bool((observed.get("public_diagnostics") or {}).get("covered"))
                                               if job["phase"] == "expansion" else None),
                       "execution_success": observed.get("execution_success", False),
                       "relative_l2": evaluation.get("relative_l2"),
                       **{key: observed.get(key) for key in FIELDS if key not in
                          {"accuracy_pass", "execution_success", "diagnostic_coverage", "relative_l2"}}})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"per_trial.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    manifest_summary = {"trial_status": Counter(row["status"] for row in trials), "groups": {}, "paired": {}}
    by_problem = []
    groups = sorted({(row["phase"], row["condition"]) for row in trials})
    for phase, condition in groups:
        for subset in ("all", "original24", "hard25", "unevaluated"):
            rows = [r for r in trials if (r["phase"], r["condition"]) == (phase, condition)
                    and (subset == "all" or r["catalog_subset"] == subset)]
            if not rows:
                continue
            label = f"{phase}/{condition}/{subset}"
            manifest_summary["groups"][label] = {"planned": len(rows), "status": Counter(row["status"] for row in rows),
                                                   **{field: describe(row[field] for row in rows) for field in FIELDS}}
            if phase == "main" and condition == "multi_full":
                others = sorted({r["condition"] for r in trials if r["phase"] == "main"} - {"multi_full"})
            elif phase == "ablation":
                others = ["multi_full"]
            else:
                others = []
            for other in others:
                base = [r for r in trials if r["phase"] == "main" and r["condition"] == other
                        and (subset == "all" or r["catalog_subset"] == subset)]
                manifest_summary["paired"][f"{label}-minus-{other}"] = {field: paired(rows, base, field) for field in FIELDS}
            if subset == "all":
                for problem in sorted({row["problem_id"] for row in rows}):
                    sample = [row for row in rows if row["problem_id"] == problem]
                    by_problem.append({"phase": phase, "condition": condition, "problem_id": problem,
                                       "planned": len(sample), "completed": sum(r["status"] != "missing" for r in sample),
                                       "quality_passes": sum(row["accuracy_pass"] is True for row in sample),
                                       "execution_successes": sum(row["execution_success"] for row in sample),
                                       "status_counts": json.dumps(Counter(row["status"] for row in sample), sort_keys=True)})
    with (args.out/"per_problem.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_problem[0]))
        writer.writeheader()
        writer.writerows(by_problem)
    (args.out/"aggregate.json").write_text(json.dumps(manifest_summary, indent=2) + "\n")
    print(f"{len(planned)} planned trials: {dict(manifest_summary['trial_status'])}")
    if args.require_complete and (manifest_summary["trial_status"]["missing"] or manifest_summary["trial_status"]["infrastructure_error"]):
        raise SystemExit("Incomplete: missing jobs or unresolved infrastructure errors")


if __name__ == "__main__":
    main()
