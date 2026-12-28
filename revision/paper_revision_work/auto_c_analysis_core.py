import json
import no_diagnostics_analysis as n
from auto_selector import OUT
def auto(cond):
    out = {}
    for d in (OUT / "selection/panel").glob(f"auto__*__{cond}__*"):
        r = json.loads(sorted(d.glob("attempt_*/result.json"))[-1].read_text()); out[r["problem_id"], int(r["trial"])] = r
    return out
def hand_multi(): return n.load(n.MAIN / "realtime", "multi_full")
def hand_ablation(name): return n.load(n.MAIN / "realtime", name)
