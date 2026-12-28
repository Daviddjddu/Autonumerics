"""24 problems, one scorer for all systems: paper value -> uniform value. An output with only part of the unknowns is scored on the fields it returns, for every system. No API, no solver is run."""
import json, csv, numpy as np
from collections import defaultdict
from original24_table import order, rows, num, W
from reselect_original24 import aliases, frozen_errors
old, _ = frozen_errors(); R = defaultdict(dict)
for r in csv.DictReader(open(W/"runs/rescore_20261230/scores.csv")): R[r["system"], r["problem"]][r["plan"]] = r
PARTIAL = {("shallow_water_1d_linearized", "plan_fd_rk4_128"): 1.755114e-03, ("shallow_water_1d_linearized", "plan_spectral_rk4_64"): 2.280306e-11}
# these two return only the surface elevation, under the name u; compared with eta (scores.csv compared them with the velocity)
val = lambda r: None if r is None or not r["rel_l2"] else PARTIAL.get((r["problem"], r["plan"]), float(r["rel_l2"]))
ok = lambda v: v is not None and np.isfinite(v) and v <= 1e-2
f = lambda v: "none" if v is None else "diverged" if not np.isfinite(v) else f"{v:.1e}"
N = defaultdict(int); wtl = {m: [0, 0, 0] for m in ("gpt41", "gpt55")}; valid = defaultdict(int); solved = defaultdict(int); L = []; out = []
for p, t in zip(order, rows):
    A = aliases(p); P = {q: val(R["pipeline", p].get(q)) for q in A.values()}; best = min((v for v in P.values() if v is not None), default=None); d = {"problem": p}
    for k in ("none", "ab", "abc"):
        c = A.get(json.loads((W/f"runs/auto_layer_c_v2/selection/original24/{p}__{k}.json").read_text())["selection"]["selected_candidate_id"]); d[k] = P.get(c); d[k+"_old"] = old[p].get(c); d[k+"_plan"] = c
        N[k] += ok(d[k]); N[k+"_old"] += ok(d[k+"_old"])
    d["pool"] = best; d["pool_old"] = min((v for v in old[p].values() if isinstance(v, float)), default=None); N["pool"] += ok(best); N["pool_old"] += ok(d["pool_old"])
    for m, c in (("gpt41", 4), ("gpt55", 5)):
        v = [val(R[f"{m}_rep{i}", p].get("")) for i in (1, 2, 3)]; g = [x for x in v if x is not None and np.isfinite(x)]; valid[m] += len(g); solved[m] += sum(map(ok, v))
        d[m] = float(np.median([x if x is not None else np.inf for x in v])); d[m+"_valid"] = len(g); d[m+"_runs"] = v; d[m+"_old"] = num(t[c]); d[m+"_oldtext"] = t[c]; N[m] += ok(d[m]); N[m+"_old"] += ok(d[m+"_old"])
        a, b = (x if x is not None else np.inf for x in (d["abc"], d[m])); 
        if a != b: wtl[m][0 if a < b else 2] += 1
        else: wtl[m][1] += 1
    out.append(d); s = lambda k: f"{f(d[k+'_old'])} → {f(d[k])} {'✓' if ok(d[k]) else '✗'}"
    L.append(f"| {p} | {s('abc')} | {s('pool')} | {s('gpt41')} ({d['gpt41_valid']}/3) | {s('gpt55')} ({d['gpt55_valid']}/3) |")
head = "| Problem | Oracle-free selector | Best in pool | GPT-4.1 | GPT-5.5 |\n|---|---|---|---|---|\n"
json.dump(out, open(W/"runs/rescore_20261230/uniform.json", "w"), indent=1); (W/"tables/uniform_24.md").write_text(head+"\n".join(L)+"\n")
print(head+"\n".join(L)); print(dict(N)); print("W/T/L", wtl, "valid", dict(valid), "correct runs", dict(solved))
print([(d["problem"], d["abc_plan"], d["gpt41_oldtext"], d["gpt55_oldtext"]) for d in out])
