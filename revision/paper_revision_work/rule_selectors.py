"""Post hoc: reference-free selection by fixed rules (no LLM) on the same candidates and evidence as the oracle-free selector. No API calls.
Rules have no tuned parameter. Missing evidence ranks last. Writes tables/rule_selectors.json."""
import json, numpy as np
from collections import defaultdict
from auto_c_analysis_core import auto
INF = float("inf"); rows = json.load(open("tables/evidence_auc_table.json")); pools = defaultdict(list)
for r in rows:
    if r["pool"] in ("multi", "one_shot"): pools[r["pool"], r["problem"], r["trial"]].append(r)
val = lambda r, k: INF if r[k] is None or r[k] != r[k] else r[k]
def ranks(g, k):
    v = np.array([val(r, k) for r in g]); return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])
def pick(g, keys):  # smallest mean rank; exact ties are averaged, not resolved in our favour
    m = sum(ranks(g, k) for k in keys); w = m <= m.min() + 1e-9; return float(np.mean([r["pass"] for r, z in zip(g, w) if z]))
RULES = {"lowest residual (C)": ["residual"], "closest to the other candidates (A)": ["agreement"], "smallest grid change (B)": ["sc_diff"],
         "mean rank of A and B": ["agreement", "sc_diff"], "mean rank of A, B, residual, boundary": ["agreement", "sc_diff", "residual", "boundary"]}
def ci(a, b, rng):
    p = defaultdict(list); [p[k[0]].append(a[k] - b[k]) for k in a]; d = [np.array(v) for v in p.values()]
    s = [np.mean([rng.choice(v, len(v)).mean() for v in d]) for _ in range(10000)]; return [round(100*float(x), 1) for x in (np.mean([v.mean() for v in d]), *np.percentile(s, [2.5, 97.5]))]
out = {}
for pool, cond in (("multi", "multi_abc"), ("one_shot", "one_shot_abc")):
    L = {}
    for name in {k for k in (cond, cond.replace("_abc", "_auto"), cond.replace("_abc", ""))}:
        try: L = {k: float(v["status"] == "pass") for k, v in auto(name).items()} or L
        except Exception: pass
    assert len(L) == 120, len(L)
    P = {(q, int(t)): g for (p, q, t), g in pools.items() if p == pool}; full = {k: P.get(k, []) for k in L}; rng = np.random.default_rng(20261230)
    has = {k for k, g in full.items() if any(r["pass"] for r in g)}; res = {"LLM over A+B+C": (sum(L.values()), None)}
    for n, keys in RULES.items():
        s = {k: pick(g, keys) if g else 0. for k, g in full.items()}; res[n] = (round(sum(s.values()), 1), ci(L, s, rng))
    res["random"] = (round(sum(np.mean([r["pass"] for r in g]) for g in full.values() if g), 1), None); out[pool] = {"contain_correct": len(has), **res}
json.dump(out, open("tables/rule_selectors.json", "w"), indent=1); print(json.dumps(out, indent=1))
