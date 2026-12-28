"""Which archived pools contain a passing candidate (private scoring, local). Writes tables/pool_solvable.json."""
import json, warnings
from concurrent.futures import ProcessPoolExecutor
import auto_selector as a
S = {"main": "../server_results_20261220/paper_revision_work/runs/realtime", "matched": "../server_results_one_shot_extra_20261229/paper_revision_work/runs/matched_budget"}
def one(job):
    warnings.simplefilter("ignore")
    pool, problem, trial = job
    cands, _ = a.load_pool(a.archive_of(S, *job))
    flags = []
    for name, run, *_ in cands:
        try: flags.append(bool(a.runner.score(problem, run / "solver_output.npz")["passed"]))
        except (ValueError, KeyError, OSError): flags.append(False)
    return pool, problem, trial, flags
if __name__ == "__main__":
    with ProcessPoolExecutor(5) as p: rows = list(p.map(one, a.panel_jobs(S), chunksize=4))
    json.dump(rows, open("tables/pool_solvable.json", "w"))
    import numpy as np, no_diagnostics_analysis as n
    for pool, (A, B) in {"multi": (n.load(n.MAIN/"realtime","multi_full"), n.load(n.NEW/"selector_no_diagnostics","multi_no_diagnostics")),
                         "one_shot": (n.load(n.SHOT/"matched_budget","one_shot_matched"), n.load(n.NEW/"selector_no_diagnostics","one_shot_no_diagnostics"))}.items():
        good = [r for r in rows if r[0] == pool and any(r[3])]
        rand = sum(np.mean(r[3]) for r in good)
        mixed = [r for r in good if not all(r[3])]
        f = lambda D, R: sum(D[r[1], r[2]]["status"] == "pass" for r in R)
        print(pool, "pools with a passing candidate", len(good), "| with diag", f(A, good), "without", f(B, good), "random pick %.1f" % rand,
              "| pools with both kinds:", len(mixed), "with", f(A, mixed), "without", f(B, mixed), "random %.1f" % sum(np.mean(r[3]) for r in mixed))
