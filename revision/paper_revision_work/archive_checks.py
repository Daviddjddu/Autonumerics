"""Scan frozen stability evidence and pair independently computed residuals with error."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from case_protocol import reference
from grid_study import ARCHIVE, CASES, RELEASE, WORK, _replay, balanced_residual, fourth_derivative, relative_l2


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(output):
    score_names = ("stability_score", "geometry_score", "resolution_score", "cost_score",
                   "operator_compatibility_score")
    weights = np.array([.35, .20, .20, .15, .10])
    default_thresholds = (45, 50, 82)
    frozen = RELEASE / "results/paper_result_0711"
    pools = []
    for case in ("original24_stability_ablation", "hard25_stability_ablation"):
        for path in sorted((frozen/case/"baseline").rglob("plan_evaluations.json")):
            data = json.loads(path.read_text())
            if isinstance(data, list) and data and all(all(name in row for name in score_names) for row in data):
                pools.append(data)
    if not pools:
        raise RuntimeError("No frozen pools with all five score components")

    def decision(pool, current, thresholds):
        severe, reject, accept = thresholds
        scored = []
        for row in pool:
            values = np.array([row[name] for name in score_names])
            number = round(float(np.dot(values, current)), 2)
            if min(values[0], values[1], values[4]) < severe or number < reject:
                verdict = "reject"
            elif row.get("red_flags") or row.get("recommended_changes") or number < accept:
                verdict = "accept_with_modification"
            else:
                verdict = "accept"
            scored.append((row["plan_id"], number, verdict))
        accepted = [entry for entry in scored if entry[2] != "reject"]
        ranked = sorted(accepted or scored, key=lambda item: (-item[1], item[0]))
        return Counter(entry[2] for entry in scored), not accepted, {item[0] for item in ranked[:3]}

    original = [decision(pool, weights, default_thresholds) for pool in pools]
    configs = [("baseline", "baseline", 1, weights, default_thresholds)]
    for i, name in enumerate(score_names):
        for factor in (.75, 1.25):
            modified = weights * (1-weights[i]*factor)/(1-weights[i])
            modified[i] = weights[i]*factor
            configs.append(("weight", name, factor, modified, default_thresholds))
    for i, name in enumerate(("severe", "reject", "accept")):
        for shift in (-5, 5):
            thresholds = list(default_thresholds)
            thresholds[i] += shift
            configs.append(("threshold", name, thresholds[i], weights, thresholds))
    rows = []
    for kind, name, value, current, thresholds in configs:
        outcomes = [decision(pool, current, thresholds) for pool in pools]
        counts = sum((entry[0] for entry in outcomes), Counter())
        overlaps = [len(a[2] & b[2])/len(a[2] | b[2]) for a, b in zip(original, outcomes)]
        denominator = sum(counts.values())
        rows.append(dict(kind=kind, parameter=name, setting=value, weight_vector=json.dumps(current.tolist()),
                         severe=thresholds[0], reject_cutoff=thresholds[1], accept_cutoff=thresholds[2],
                         pools=len(pools), candidates=denominator, accept=counts["accept"],
                         reject=counts["reject"], accept_with_modification=counts["accept_with_modification"],
                         reject_rate=counts["reject"]/denominator,
                         fallback_rate=float(np.mean([entry[1] for entry in outcomes])),
                         rule_rank_top3_jaccard=float(np.mean(overlaps)),
                         private_quality_of_counterfactual="unmeasured"))
    write_csv(output, rows)


def residual_pairs(output):
    rows = []
    for problem in CASES:
        for source in sorted((ARCHIVE/problem/"code").glob("*/saved_solver_Dense_*_run.py")):
            prefix = source.name.removesuffix("_run.py")
            spec = json.loads(source.with_name(prefix+"_pde_spec.json").read_text())
            plan = json.loads(source.with_name(prefix+"_plan.json").read_text())
            row = {"problem_id": problem, "candidate_id": source.parent.name}
            time = .1 if problem.startswith("heat") else 1.25 if problem.startswith("wave") else None
            delta = .002 if problem.startswith("heat") else .01

            def solve(target):
                current = dict(spec)
                options = dict(plan)
                if target is not None:
                    current.update(t_span=[0, target], final_time=target)
                    options["time_stepping"] = {**plan["time_stepping"], "dt": delta/4, "t_final": target}
                details, output = _replay(source, current, options, timeout_s=35, capture_fields=())
                if details["status"] != "success":
                    raise ValueError(details["status"])
                axes = tuple(output[f"coord__{key}"] for key in "xy" if f"coord__{key}" in output)
                if len(axes) != (2 if time is None else 1) or any(
                    axis.ndim != 1 or len(axis) < 9 or np.any(np.diff(axis) <= 0) or
                    not np.allclose(np.diff(axis), axis[1]-axis[0]) for axis in axes
                ):
                    raise ValueError("unsupported_realized_grid")
                values = output["u"]
                shape = tuple(len(axis) for axis in axes)
                if values.shape == (len(output.get("t", [])), *shape):
                    values = values[-1]
                if values.shape != shape or not np.all(np.isfinite(values)):
                    raise ValueError("unsupported_output_shape")
                if target is not None and ("t" not in output or not np.isclose(output["t"][-1], target)):
                    raise ValueError("incorrect_output_time")
                return axes, values

            try:
                axes, solution = solve(time)
                expected, _ = reference(problem, np.meshgrid(*axes, indexing="ij"), time or 0)
                h = axes[0][1]-axes[0][0]
                if time is None:
                    laplace = (fourth_derivative(solution, h, 0)[:, 2:-2] +
                               fourth_derivative(solution, axes[1][1]-axes[1][0], 1)[2:-2])
                    residual = balanced_residual(-laplace, (2*np.pi**2*expected)[2:-2, 2:-2])
                else:
                    pre_axes, pre = solve(time-delta)
                    post_axes, post = solve(time+delta)
                    if not np.array_equal(pre_axes[0], axes[0]) or not np.array_equal(post_axes[0], axes[0]):
                        raise ValueError("time_replays_changed_grid")
                    laplace = fourth_derivative(solution, h, 0)
                    if problem.startswith("heat"):
                        residual = balanced_residual(((post-pre)/(2*delta))[2:-2], .1*laplace)
                    else:
                        residual = balanced_residual(((post-2*solution+pre)/delta**2)[2:-2], laplace)
                row.update(status="paired", time=time, h=h, independent_residual=residual,
                           relative_l2=relative_l2(solution, expected, axes))
            except (ValueError, KeyError, IndexError, ZeroDivisionError) as error:
                row.update(status="unavailable", reason=str(error)[:200])
            rows.append(row)
    write_csv(output/"residual_error_pairs.csv", rows)
    stats = []
    for problem in CASES:
        queried = [row for row in rows if row["problem_id"] == problem]
        valid = [row for row in queried if row["status"] == "paired"]
        rho = None
        if len(valid) >= 3 and all(len({row[k] for row in valid}) > 1 for k in ("independent_residual", "relative_l2")):
            rho = float(spearmanr([row["independent_residual"] for row in valid],
                                  [row["relative_l2"] for row in valid]).statistic)
        stats.append({"problem_id": problem, "archived_candidates": len(queried), "paired_candidates": len(valid),
                      "unavailable": len(queried)-len(valid), "spearman_rho": rho})
    write_csv(output/"residual_error_by_problem.csv", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "tables")
    parser.add_argument("--residual-pairs", action="store_true")
    args = parser.parse_args()
    sensitivity(args.output/"stability_sensitivity.csv")
    if args.residual_pairs:
        residual_pairs(args.output)


if __name__ == "__main__":
    main()
