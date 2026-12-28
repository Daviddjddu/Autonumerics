"""Does every returned grid cover the stated domain, and does every run end at the stated time? All systems, local, no solver is run.
A grid covers [lo, hi] if its first and last nodes lie inside it and within one spacing of the ends (periodic grids omit the end, cell centres start half a cell in)."""
import csv, json, sys, numpy as np
from collections import defaultdict, Counter
from auto_selector import original24
from original24_table import W
from reselect_original24 import aliases
P = original24(); R = W/"runs/rescore_20261230"; out = []; S = {(r["system"], r["problem"], r["plan"]): r for r in csv.DictReader(open(R/"scores.csv"))}
P["schrodinger_1d_free_periodic_mode"]["bounds"]["x"] = [0., 2*np.pi]  # as in the text of the problem; the structured file says 2.0
sel = {(q, k): aliases(q).get(json.loads((W/f"runs/auto_layer_c_v2/selection/original24/{q}__{k}.json").read_text())["selection"]["selected_candidate_id"]) for q in P for k in ("none", "ab", "abc")}
for (s, q, plan), r in S.items():
    f = R/"outputs"/("__".join(x for x in (s, q, plan) if x)+".npz"); info = P[q]; issues = []
    if not f.exists():
        hits = [g for g in (R/"outputs").glob(f"{s}__{q}*.npz") if g.stem.split("__")[2:] == ([plan] if plan else [])]; f = hits[0] if hits else None
    if f is None: out.append((s, q, plan, "no output", r["note"][:80])); continue
    z = np.load(f)
    for a in info["axes"]:
        g = z["coords."+a] if "coords."+a in z.files else z[a] if a in z.files else None
        if g is None: issues.append(f"{a} missing"); continue
        g = np.unique(np.round(np.ravel(g).astype(float), 10)); lo, hi = map(float, info["bounds"][a]); h = np.max(np.diff(g)); tol = 1.001*h+1e-6
        if g[0] < lo-1e-6 or g[-1] > hi+1e-6: issues.append(f"{a} outside: [{g[0]:.4g},{g[-1]:.4g}] for [{lo:.4g},{hi:.4g}]")
        elif g[0]-lo > tol or hi-g[-1] > tol: issues.append(f"{a} covers [{g[0]:.4g},{g[-1]:.4g}] of [{lo:.4g},{hi:.4g}]")
    if info["times"]:
        T = float(info["times"][1]); t = z["t"] if "t" in z.files else z["coords.t"] if "coords.t" in z.files else None
        if t is None: issues.append("no time returned")
        elif abs(float(np.ravel(t)[-1])-T) > 1e-6*max(1, T): issues.append(f"ends at t={float(np.ravel(t)[-1]):.6g}, not {T:g}")
    out.append((s, q, plan, "issue" if issues else "ok", "; ".join(issues)))
C = defaultdict(Counter)
for o in out: C[o[0].split("_")[0]][o[3]] += 1
print({k: dict(v) for k, v in C.items()})
for o in out:
    if o[3] == "issue": e = S[o[:3]]["rel_l2"]; print(o[0], o[1], o[2][:45], "|", o[4], "| error", e[:9], "PASS" if e and float(e) <= 1e-2 else "fail", "| chosen by", [k for k in ("none", "ab", "abc") if o[0] == "pipeline" and sel[o[1], k] == o[2]])
csv.writer(open(W/"tables/coverage_24.csv", "w", newline="")).writerows([("system", "problem", "plan", "status", "note"), *out])
