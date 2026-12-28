"""Pre-registered secondary metrics (notes/secondary_metrics_prereg.md, frozen 2026-12-20 13:05 EST) for the
controlled experiments. No API calls. Computed from each trial's selected solver output.

1. pass rate at tau in {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} (primary error; Stefan: max(L2, interface));
2. paired comparison of log10 error: per problem, median over trials per system, then the difference between
   systems, averaged over problems with a problem-stratified bootstrap CI; trials without a valid output are
   counted separately;
3. relative L-infinity error on the returned grid;
4. relative L2 error after linear interpolation to a fixed fine grid (1D 2001, 2D 201x201) over the returned extent;
5. Burgers relative L1 error; Stefan interface error reported separately; vortex reversal at t = 4 (protocol);
6. degrees of freedom of the selected solution and their relation to error.
Writes tables/secondary/*.csv and summary.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from case_protocol import checked_output, public_task, reference, score

WORK = Path(__file__).resolve().parent
TAUS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
RNG = np.random.default_rng(20261224)


def trapz_weights(axis):
    d = np.diff(axis)
    return np.r_[d[0] / 2, (d[:-1] + d[1:]) / 2, d[-1] / 2]


def metrics(args):
    problem, npz = args
    out = {"valid": False}
    try:
        ev = score(problem, npz)
        task = public_task(problem)
        values, axes, shape, weights, end = checked_output(task, npz)
    except Exception as error:
        out["invalid"] = str(error)[:100]
        return npz, out
    t = task["target_time"] or 0
    err = float(ev["relative_l2"])
    if ev.get("relative_interface_error") is not None:
        out["interface_error"] = float(ev["relative_interface_error"])
        err = max(err, out["interface_error"])
    exact, mask = reference(problem, np.meshgrid(*axes, indexing="ij"), t)
    m = np.ones(shape, bool) if mask is None else mask
    diff = np.abs(values - exact)
    if diff.ndim > len(shape):  # multi-field
        diff, ex = diff.max(axis=0), np.abs(exact).max(axis=0)
    else:
        ex = np.abs(exact)
    out.update(valid=True, primary_error=err, dof=int(np.prod(shape)),
               linf=float(diff[m].max() / max(ex[m].max(), 1e-300)))
    if problem == "burgers_1d_riemann_step_shock":
        w = trapz_weights(axes[0])
        out["l1"] = float(np.sum(w * diff) / np.sum(w * ex))
    # fine-grid error over the returned extent
    if len(axes) <= 2 and values.ndim == len(axes):
        n = 2001 if len(axes) == 1 else 201
        fine = [np.linspace(a[0], a[-1], n) for a in axes]
        grid = np.meshgrid(*fine, indexing="ij")
        interp = RegularGridInterpolator(tuple(axes), values, bounds_error=False, fill_value=None)
        uf = interp(np.stack([g.ravel() for g in grid], -1)).reshape(grid[0].shape)
        ef, mf = reference(problem, grid, t)
        mf = np.ones(uf.shape, bool) if mf is None else mf
        wf = np.ones(uf.shape)
        for i, a in enumerate(fine):
            wf *= trapz_weights(a).reshape(tuple(len(a) if j == i else 1 for j in range(len(fine))))
        wf = wf * mf
        out["fine_l2"] = float(np.sqrt(np.sum(wf * (uf - ef) ** 2) / np.sum(wf * ef ** 2)))
    return npz, out


def boot(by_a, by_b, n=10000):
    probs = sorted(set(by_a) & set(by_b))
    point = np.mean([np.median(by_a[p]) - np.median(by_b[p]) for p in probs])
    draws = [np.mean([np.median(RNG.choice(by_a[p], len(by_a[p]))) - np.median(RNG.choice(by_b[p], len(by_b[p])))
                      for p in probs]) for _ in range(n)]
    return float(point), [float(x) for x in np.percentile(draws, [2.5, 97.5])], len(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=WORK.parent / "server_results_20261220/paper_revision_work")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    out_dir = WORK / "tables/secondary"
    out_dir.mkdir(parents=True, exist_ok=True)
    trials = [t for t in csv.DictReader(open(args.root / "tables/realtime/per_trial.csv"))]
    todo, rows = [], []
    for t in trials:
        attempt = sorted((args.root / "runs/realtime" / t["job_id"]).glob("attempt_*"))[-1]
        lock = attempt / "selection_lock.json"
        npz = None
        if lock.exists():
            npz = str(attempt / json.loads(lock.read_text())["solver"].split("/")[0] / "solver_output.npz")
            todo.append((t["problem_id"], npz))
        rows.append({"job_id": t["job_id"], "phase": t["phase"], "condition": t["condition"],
                     "problem": t["problem_id"], "trial": t["trial"], "status": t["status"], "npz": npz})
    with ProcessPoolExecutor(args.jobs) as pool:
        res = dict(pool.map(metrics, todo, chunksize=4))
    for r in rows:
        r.update(res.get(r.pop("npz"), {"valid": False, "invalid": "no selected solver"}))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out_dir / "per_trial_secondary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    summary = {"threshold_sweep": {}, "paired_log10_error": {}, "invalid_counts": {}, "linf_median": {},
               "fine_grid": {}, "burgers_l1": {}, "stefan_interface": {}, "dof": {}}
    main_rows = [r for r in rows if r["phase"] == "main"]
    for cond in ("multi_full", "single_agent", "one_shot_bok"):
        rs = [r for r in main_rows if r["condition"] == cond]
        n = len(rs)
        summary["threshold_sweep"][cond] = {f"{tau:g}": sum(r["valid"] and r["primary_error"] <= tau for r in rs) / n
                                            for tau in TAUS}
        summary["invalid_counts"][cond] = {"trials": n, "no_valid_output": sum(not r["valid"] for r in rs)}
        v = [r for r in rs if r["valid"]]
        summary["linf_median"][cond] = float(np.median([r["linf"] for r in v]))
        fl = [r for r in v if "fine_l2" in r]
        summary["fine_grid"][cond] = {
            "n": len(fl),
            "pass_rate_fine_l2_le_1e-2_among_valid": sum(r["fine_l2"] <= 1e-2 for r in fl) / max(len(fl), 1),
            "pass_rate_native_le_1e-2_same_trials": sum(r["primary_error"] <= 1e-2 for r in fl) / max(len(fl), 1),
            "flips_pass_to_fail": sum(r["primary_error"] <= 1e-2 < r["fine_l2"] for r in fl),
            "flips_fail_to_pass": sum(r["fine_l2"] <= 1e-2 < r["primary_error"] for r in fl)}
        b = [r["l1"] for r in v if "l1" in r]
        if b:
            summary["burgers_l1"][cond] = {"n": len(b), "median": float(np.median(b)), "min": float(min(b))}
        st = [r["interface_error"] for r in v if "interface_error" in r]
        if st:
            summary["stefan_interface"][cond] = {"n": len(st), "median": float(np.median(st)),
                                                 "le_1e-2": sum(x <= 1e-2 for x in st)}
        dof = np.array([r["dof"] for r in v], float)
        err = np.array([max(r["primary_error"], 1e-16) for r in v])
        rank = lambda a: np.argsort(np.argsort(a))
        summary["dof"][cond] = {"median": float(np.median(dof)), "p25": float(np.percentile(dof, 25)),
                                "p75": float(np.percentile(dof, 75)),
                                "spearman_dof_vs_log_error": float(np.corrcoef(rank(dof), rank(np.log10(err)))[0, 1])}
    # paired log10 error; invalid trials excluded from medians and counted above
    by = defaultdict(lambda: defaultdict(list))
    for r in main_rows:
        if r["valid"]:
            by[r["condition"]][r["problem"]].append(np.log10(max(r["primary_error"], 1e-16)))
    by = {c: {p: np.array(v) for p, v in d.items()} for c, d in by.items()}
    for a, b in (("multi_full", "single_agent"), ("one_shot_bok", "multi_full"), ("one_shot_bok", "single_agent")):
        d, ci, n = boot(by[a], by[b])
        summary["paired_log10_error"][f"{a}-{b}"] = {"median_log10_ratio": round(d, 3), "ci95": [round(x, 3) for x in ci],
                                                     "problems": n}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
