"""Component ablations with 10 trials per problem. Local, private scoring, no API.

Prints (1) submitted solver, archived selection with the hand-written layer C; (2) pools that contain a correct solver;
(3) submitted solver with the final selector (A+B+generated C), once ablation_extra_auto_c.py select has finished.
"""
import json, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
import auto_selector as a, no_diagnostics_analysis as n
WORK = Path(__file__).resolve().parent
EXTRA = n.ROOT / "server_results_ablation_extra_20261230/paper_revision_work/runs/realtime_ablation_extra"
MAIN = n.MAIN / "realtime"
C = ("no_planner_guidance", "no_deterministic_gate", "no_selector_guidance")
CACHE = WORK / "tables/ablation_ten_pools.json"


def one(job):
    warnings.simplefilter("ignore")
    root = str(EXTRA if job[0] != "multi" and job[2] > 3 else MAIN)
    flags = []
    for name, run, *_ in a.load_pool(a.archive_of({"main": root, "ablation": root, "matched": root}, *job))[0]:
        try:
            flags.append(bool(a.runner.score(job[1], run / "solver_output.npz")["passed"]))
        except (ValueError, KeyError, OSError):
            flags.append(False)
    return [*job, flags]


def auto(root, cond):
    out = {}
    for d in (root / "selection/panel").glob(f"auto__*__{cond}_abc__*"):
        done = sorted(d.glob("attempt_*/result.json"))
        if done:
            r = json.loads(done[-1].read_text())
            out[r["problem_id"], int(r["trial"])] = r
    return out


if __name__ == "__main__":
    hand = {c: {**n.load(MAIN, c), **n.load(EXTRA, c)} for c in C}
    P = sorted({k[0] for k in hand[C[0]]})
    hand["multi"] = {k: v for k, v in n.load(MAIN, "multi_full").items() if k[0] in P}
    keys = [(p, t) for p in P for t in range(1, 11)]
    if not CACHE.is_file():
        with ProcessPoolExecutor(5) as ex:
            CACHE.write_text(json.dumps(list(ex.map(one, [(c, *k) for c in ("multi", *C) for k in keys], chunksize=4))))
    pool = {}
    for c, p, t, flags in json.loads(CACHE.read_text()):
        pool.setdefault(c, {})[p, t] = any(flags)
    old, new = WORK / "runs/auto_layer_c_v2", WORK / "runs/auto_layer_c_v2_ablation_extra"
    final = {c: {**auto(old, c), **auto(new, c)} for c in ("multi", *C)}
    ok = lambda D: {k: v["status"] == "pass" for k, v in D.items()}
    print("problems:", P)
    for label, D in (("submitted, hand-written C", {c: ok(v) for c, v in hand.items()}), ("pool contains a correct solver", pool),
                     ("submitted, FINAL selector", {c: ok(v) for c, v in final.items()})):
        rng = np.random.default_rng(1)
        print("==", label)
        for c in C:
            if any(k not in D[c] for k in keys):
                print("  ", c, "incomplete:", sum(k in D[c] for k in keys), "of 60")
                continue
            A, B = (np.array([[X[p, t] for t in range(1, 11)] for p in P], float) for X in (D[c], D["multi"] | {k: False for k in keys if k not in D["multi"]}))
            d = 100 * np.mean([rng.choice(A[i], (10000, 10)).mean(1) - rng.choice(B[i], (10000, 10)).mean(1) for i in range(len(P))], 0)
            s, u = int(A.sum()), int(B.sum())
            print(f"  {c:24s} {s}/60 {100*s/60:.1f}%  full {u}/60 {100*u/60:.1f}%  diff {100*(A.mean()-B.mean()):+.1f} "
                  f"[{np.percentile(d, 2.5):.1f}, {np.percentile(d, 97.5):.1f}]  p={fisher_exact([[s, 60-s], [u, 60-u]])[1]:.2f}  "
                  f"{A.sum(1).astype(int).tolist()} vs {B.sum(1).astype(int).tolist()}")
