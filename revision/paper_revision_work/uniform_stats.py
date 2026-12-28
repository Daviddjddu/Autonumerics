"""Statistics of sections 3.5/3.6 and appendices C/D under the uniform score (Schroedinger on the stated interval [0,2pi])."""
import csv, json, numpy as np
from collections import defaultdict
from math import comb
from original24_table import order, W
from reselect_original24 import aliases, frozen_errors
from uniform_table import PARTIAL
_, table = frozen_errors(); SCH = {"plan_01": .959, "plan_02": 8.69e-15, "plan_03": .959, "plan_05": 1.63e-4, "plan_07": 2.02e-14}
S = defaultdict(dict); G = defaultdict(dict)
for r in csv.DictReader(open(W/"runs/rescore_20261230/scores.csv")):
    v = PARTIAL.get((r["problem"], r["plan"]), float(r["rel_l2"]) if r["rel_l2"] else np.inf)
    if r["problem"].startswith("schro"): v = SCH[r["plan"][:7]] if r["system"] == "pipeline" else 2.6e-7 if r["system"].startswith("gpt41") else v
    if r["system"] == "pipeline": S[r["problem"]][r["plan"]] = v
    else: G[r["problem"]][r["system"]] = v
st = {k: [0]*4 for k in ("archived", "none", "ab", "abc")}; ok = defaultdict(dict); base = W.parent/"AutoNumerics_V1/release/results/paper_result_0711/original24_main_pipeline"; rows = []
for p in order:
    A = aliases(p); pool = {q: S[p].get(q, np.inf) for q in A.values()}; best = min(pool, key=pool.get); low = pool[best]; ok["pool"][p] = low <= 1e-2; row = {"problem": p, "best": best, "best_error": low}
    for k in st:
        if k == "archived": c = next(table[p][n] for n in table[p] if "blind" in n and n.endswith("plan_id"))
        else: c = A.get(json.loads((W/f"runs/auto_layer_c_v2/selection/original24/{p}__{k}.json").read_text())["selection"]["selected_candidate_id"])
        v = pool.get(c, np.inf); ok[k][p] = v <= 1e-2; row[k], row[k+"_error"] = c, v
        for i, t in enumerate((v <= 1e-2, c == best, v <= low*1.0005, sum(x < v for x in pool.values()) < 3)): st[k][i] += bool(t)
    ev = {e["plan_id"]: e for e in json.load(open(base/p/"evaluated_plans.json"))}; m = ev[best].get("metrics") or {}
    row["runtime"] = m.get("runtime") or m.get("runtime_s") or m.get("total_runtime"); row["old_best"] = table[p]["oracle_best_plan_id"]; row["metric_keys"] = [k for k in m if "time" in k]
    for s in ("gpt41", "gpt55"): row[s] = sum(v <= 1e-2 for k, v in G[p].items() if k.startswith(s))
    rows.append(row)
json.dump(rows, open(W/"runs/rescore_20261230/stats.json", "w"), indent=1)
if __name__ == "__main__":
    for r in rows: print(f"{r['problem'][:36]:36s} best {r['best'][:44]:44s} {r['best_error']:.2e} t={r['runtime']} {'CHANGED from '+r['old_best'] if r['best']!=r['old_best'] else ''} | abc {r['abc_error']:.2e} arch {r['archived_error']:.2e} | {r['gpt41']}/3 {r['gpt55']}/3")
    print(rows[0]["metric_keys"]); print("pass, top1, lowest, top3", st, "pool", sum(ok["pool"].values()))
    for a in ("archived", "none", "ab"):
        g = [p for p in order if ok["abc"][p] and not ok[a][p]]; l = [p for p in order if ok[a][p] and not ok["abc"][p]]; n = len(g)+len(l); print(a, "gained", g, "lost", l, "McNemar p", min(1, 2*sum(comb(n, i) for i in range(min(len(g), len(l))+1))/2**n))
    print("archived misses", [p for p in order if ok["pool"][p] and not ok["archived"][p]], "abc misses", [p for p in order if ok["pool"][p] and not ok["abc"][p]])
    for s in ("gpt41", "gpt55"): print(s, "solved", sum(r[s] >= 2 for r in rows), "runs correct", sum(r[s] for r in rows))
