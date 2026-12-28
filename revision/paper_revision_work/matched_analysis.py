"""Score every version in the matched-budget trials with the private references (no API calls).

Writes tables/matched/{versions.csv,analysis.json}. The references are used for analysis only.
"""
import collections, csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from case_protocol import score

WORK = Path(__file__).resolve().parent
RUNS = Path(sys.argv[1]).resolve()
OLD = Path(sys.argv[2]).resolve()  # finished main runs


def one(job):
    problem, path = job
    try:
        e = score(problem, Path(path))
        return bool(e["passed"]), e.get("relative_l2"), e
    except (ValueError, KeyError) as error:
        return False, None, {"invalid": str(error)[:200]}


def ci(a, b, rng, n=10000):
    draws, point = np.zeros(n), 0.0
    for p in a:
        for v, s in ((a[p], 1), (b[p], -1)):
            v = np.array(v, float); point += s*v.mean()/len(a); draws += s*rng.choice(v, (n, len(v))).mean(1)/len(a)
    return [round(100*float(x), 1) for x in (point, *np.percentile(draws, [2.5, 97.5]))]


def main():
    trials, jobs = [], []
    for f in sorted(RUNS.glob("matched__*/attempt_*/result.json")):
        r, a = json.loads(f.read_text()), f.parent
        if r["condition"] == "single_agent_matched":
            t = json.loads((a/"matched_turns.json").read_text())
            names = [f"candidate_{v}" for v in t["successful_versions"]]
            extra = dict(turns=len(t["turns"]), fallback=t["answer_is_fallback"], final_warned=t["turns"][-1]["final"],
                         executed=sum((a/f"candidate_{x['version']}").is_dir() for x in t["turns"]),
                         first_submit=next((f"candidate_{x['version']}" for x in t["turns"] if x["action"] == "submit" and x["status"] == "succeeded"), None))
        else:
            names, extra = json.loads((a/"matched_prefix.json").read_text())["succeeded"], {}
        trials.append((r, names, extra))
        jobs += [(r["problem_id"], str(a/n/"solver_output.npz")) for n in names]
    with ProcessPoolExecutor(8) as pool:
        results = iter(list(pool.map(one, jobs, chunksize=8)))
    rows, per = [], []
    for r, names, extra in trials:
        s = {n: next(results) for n in names}
        rows += [dict(job_id=r["job_id"], problem=r["problem_id"], condition=r["condition"], trial=r["trial"], version=n,
                      passed=p, relative_l2=l2) for n, (p, l2, _) in s.items()]
        sel = Path(r["selected_solver"]).parent.name if r.get("selected_solver") else None
        ok = r["status"] == "pass"
        if sel: assert s[sel][0] == ok, r["job_id"]
        per.append(dict(problem=r["problem_id"], condition=r["condition"], trial=r["trial"], ok=ok, any=any(v[0] for v in s.values()),
                        rand=float(np.mean([v[0] for v in s.values()])) if s else 0.0, n=len(s), selected=sel,
                        first=s[names[0]][0] if names else False, last=s[names[-1]][0] if names else False,
                        first_submit_ok=s[extra["first_submit"]][0] if extra.get("first_submit") else None,
                        l2=(r.get("private_evaluation") or {}).get("relative_l2"), tokens=r["token_total"],
                        out=r["output_tokens"], cost=r["estimated_cost_usd"], execs=r["solver_attempts"], **extra))
    main_runs = collections.defaultdict(lambda: collections.defaultdict(list))
    l2 = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(OLD.open()):
        if r["phase"] == "main":
            main_runs[r["condition"]][r["problem_id"]].append(r["status"] == "pass")
    rng, out = np.random.default_rng(1), {}
    grp = {c: [p for p in per if p["condition"] == c] for c in ("single_agent_matched", "one_shot_matched")}
    def by(rows, k):
        d = collections.defaultdict(list); [d[x["problem"]].append(x[k]) for x in rows]; return d
    for c, g in grp.items():
        poss = [p for p in g if p["any"]]
        out[c] = dict(trials=len(g), passed=sum(p["ok"] for p in g), any=sum(p["any"] for p in g), random_pick=round(float(np.mean([p["rand"] for p in g])), 3),
                      recovery=f'{sum(p["ok"] for p in poss)}/{len(poss)}', versions=float(np.median([p["n"] for p in g])),
                      median_tokens=float(np.median([p["tokens"] for p in g])), median_execs=float(np.median([p["execs"] for p in g])), total_cost=round(sum(p["cost"] for p in g), 2),
                      any_by_problem={k: f"{sum(v)}/{len(v)}" for k, v in by(g, "any").items()},
                      minus={o: ci(by(g, "ok"), main_runs[o], rng) for o in ("multi_full", "single_agent", "one_shot_bok")})
    g = grp["single_agent_matched"]
    out["single_detail"] = dict(first=sum(p["first"] for p in g), last=sum(p["last"] for p in g), fallback=sum(p["fallback"] for p in g), warned=sum(p["final_warned"] for p in g),
        first_submit_ok=sum(bool(p["first_submit_ok"]) for p in g), turns=[int(x) for x in np.percentile([p["turns"] for p in g], [0, 50, 100])],
        lost=sum((p["first_submit_ok"] or False) and not p["ok"] for p in g), gained=sum(p["ok"] and not p["first_submit_ok"] for p in g))
    out["one_shot_minus_single"] = ci(by(grp["one_shot_matched"], "ok"), by(g, "ok"), rng)
    T = WORK/"tables/matched"; T.mkdir(parents=True, exist_ok=True)
    with (T/"versions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    (T/"trials.json").write_text(json.dumps(per, indent=1))
    (T/"analysis.json").write_text(json.dumps(out, indent=2)+"\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
