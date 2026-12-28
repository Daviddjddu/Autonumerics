"""Post hoc: probability that k programs drawn at random from a one-shot trial contain a correct one, against the
pipeline's pool. Exact (hypergeometric) per trial; stratified bootstrap over trials. Local, reads tables/generation_quality.json."""
import collections, json
from math import comb
import numpy as np
D = collections.defaultdict(dict)
for s, p, t, E, k in json.load(open("tables/generation_quality.json")): D[s][p, t] = (E, k)
P = sorted({k[0] for k in D["multi"]})
def hit(E, k, m, lim):
    good, m = sum(x[1] and x[0] <= lim for x in E), min(m, k)
    return 1 - comb(k - good, m) / comb(k, m) if k else 0.
def table(s, m, lim): return np.array([[hit(*D[s][p, t], m, lim) for t in range(1, 11)] for p in P])
def boot(v, rng): return np.mean([rng.choice(x, (10000, 10)).mean(1) for x in v], 0)
for lim in (1e9, 1e-3):
    M = table("multi", 999, lim); print("1e-2" if lim > 1 else "1e-3", "pipeline %.1f" % (100 * M.mean()))
    for k in (1, 3, 5, 10, 20, 999):
        rng = np.random.default_rng(1); O = table("one_shot", k, lim); d = 100 * (boot(M, rng) - boot(O, rng))
        print("  k=%-4d %.1f  pipeline minus one-shot %+.1f [%.1f, %.1f]" % (k, 100 * O.mean(), 100 * (M.mean() - O.mean()), *np.percentile(d, [2.5, 97.5])))
