"""Quality of the generated solvers before any selection. Local, private scoring of every candidate."""
import json, warnings, collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import auto_selector as a, no_diagnostics_analysis as n
S = {"main": str(n.MAIN / "realtime"), "matched": str(n.SHOT / "matched_budget")}
def err(problem, path):
    try:
        r = a.runner.score(problem, path); e = r.get("relative_l2")
        return (float(e) if e is not None and np.isfinite(e) else 1e9), bool(r["passed"])
    except (ValueError, KeyError, OSError): return 1e9, False
def one(job):
    warnings.simplefilter("ignore")
    system, p, t = job
    if system == "single":
        d = sorted((n.NEW / "matched_no_diagnostics" / f"matched__{p}__single_agent_matched_no_diagnostics__{t:02}").glob("attempt_*/result.json"))[-1].parent
        turns = json.loads((d / "matched_turns.json").read_text()); good = turns["successful_versions"]
        tried = sum(x.get("action") in ("test", "submit", "invalid") for x in turns["turns"])
        E = [err(p, d / f"candidate_{v}/solver_output.npz") for v in good]
        return system, p, t, E, tried
    d = a.archive_of(S, system, p, t); c, _ = a.load_pool(d); E = [err(p, x[1] / "solver_output.npz") for x in c]
    tried = 5 if system == "multi" else json.loads((d / "matched_prefix.json").read_text())["samples"]
    if system == "multi" and (d / "plans.json").exists(): tried = len(json.loads((d / "plans.json").read_text()).get("dispatched", [])) or 5
    return system, p, t, E, max(tried, len(E))
if __name__ == "__main__":
    P = sorted(a.panel()); jobs = [(s, p, t) for s in ("one_shot", "single", "multi") for p in P for t in range(1, 11)]
    with ProcessPoolExecutor(6) as pool: rows = list(pool.map(one, jobs, chunksize=4))
    json.dump(rows, open("tables/generation_quality.json", "w"))
    D = collections.defaultdict(dict)
    for s, p, t, E, k in rows: D[s][p, t] = (E, k)
    M = {"per solver written (failures count)": lambda E, k, i: sum(x[1] and x[0] <= i for x in E) / k if k else 0.,
         "per solver that runs": lambda E, k, i: np.mean([x[1] and x[0] <= i for x in E]) if E else 0.,
         "some solver in the trial": lambda E, k, i: float(any(x[1] and x[0] <= i for x in E))}
    print({s: (sum(k for _, k in D[s].values()), sum(len(E) for E, _ in D[s].values()), sum(sum(x[1] for x in E) for E, _ in D[s].values())) for s in D}, "written / run / pass")
    rng = np.random.default_rng(1)
    for lim in (1e9, 1e-3):
        for name, f in M.items():
            V = {s: np.array([[f(*D[s][p, t], lim) for t in range(1, 11)] for p in P]) for s in D}
            B = {s: np.mean([rng.choice(v[i], (10000, 10)).mean(1) for i in range(12)], 0) for s, v in V.items()}
            print(f"{'1e-2' if lim > 1 else '1e-3'} {name:38s}", {s: f"{100*v.mean():.1f}%" for s, v in V.items()}, *(f"multi-{o} {100*(V['multi'].mean()-V[o].mean()):+.1f} [{np.percentile(100*(B['multi']-B[o]),2.5):.1f},{np.percentile(100*(B['multi']-B[o]),97.5):.1f}]" for o in ("single", "one_shot")))
    print("\nper problem: % of written solvers that pass | median error of solvers that run | trials with a passing solver")
    for p in P:
        out = []
        for s in ("one_shot", "single", "multi"):
            e = [x[0] for t in range(1, 11) for x in D[s][p, t][0]]
            out.append(f"{s}: {100*np.mean([M['per solver written (failures count)'](*D[s][p,t],1e9) for t in range(1,11)]):3.0f}% {np.median(e) if e else 9e9:.0e} {sum(any(x[1] for x in D[s][p,t][0]) for t in range(1,11)):2d}")
        print(f"{p:46s}", " | ".join(out))
