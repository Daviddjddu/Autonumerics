"""All selector versions on the same pools: none, A+B, A+B+automatic C, A+B+hand-written C. Local, no API."""
import collections, json
import numpy as np
import no_diagnostics_analysis as n
from auto_selector import OUT
def auto(cond):
    out = {}
    for d in (OUT / "selection/panel").glob(f"auto__*__{cond}__*"):
        r = json.loads(sorted(d.glob("attempt_*/result.json"))[-1].read_text()); out[r["problem_id"], int(r["trial"])] = r
    return out
solv = {(r[0], r[1], r[2]): r[3] for r in json.load(open("tables/pool_solvable.json"))}
for pool, none, hand in (("multi", n.load(n.NEW/"selector_no_diagnostics","multi_no_diagnostics"), n.load(n.MAIN/"realtime","multi_full")),
                         ("one_shot", n.load(n.NEW/"selector_no_diagnostics","one_shot_no_diagnostics"), n.load(n.SHOT/"matched_budget","one_shot_matched"))):
    V = {"none": none, "A+B": auto(pool+"_ab"), "A+B+auto C": auto(pool+"_abc"), "A+B+hand C": hand}
    good = [k for k in none if any(solv.get((pool, *k), []))]
    print(f"\n== {pool}; pools with a passing candidate {len(good)}")
    for name, d in V.items():
        print(f"  {name:11s} n={len(d)} 1e-2 {sum(n.ok(r,None) for r in d.values()):.0f}  1e-3 {sum(n.ok(r,1e-3) for r in d.values()):.0f}  recovered {sum(n.ok(d[k],None) for k in good):.0f}/{len(good)}")
    for x, y in (("A+B","none"),("A+B+auto C","none"),("A+B+auto C","A+B"),("A+B+auto C","A+B+hand C"),("A+B+hand C","A+B")):
        for lim in (None, 1e-3):
            d, ci = n.compare(V[x], V[y], lim, True); print(f"  {x} minus {y} at {'1e-2' if lim is None else '1e-3'}: {d:+.1f} [{ci[0]:.1f}, {ci[1]:.1f}]", end="")
        print()
    print("  problem".ljust(46), *V)
    for p in sorted({k[0] for k in none}): print("  "+p.ljust(46), *[int(sum(n.ok(d[p,t],None) for t in range(1,11))) for d in V.values()])
