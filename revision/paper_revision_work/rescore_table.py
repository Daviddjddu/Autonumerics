"""Old and corrected scores of the 24-problem comparison: pool bound, selector, direct GPT (median over runs with a valid output)."""
import csv, json, numpy as np
from collections import defaultdict
from original24_table import order, rows, values, table, num, W
from reselect_original24 import aliases
R = defaultdict(dict)
for r in csv.DictReader(open(W/"runs/rescore_20261230/scores.csv")): R[r["system"].split("_")[0], r["problem"]][r["plan"] or r["system"]] = (float(r["rel_l2"]) if r["rel_l2"] else None, r["note"])
cnt = defaultdict(int); wtl = defaultdict(lambda: [0, 0, 0]); out = []
for p, t in zip(order, rows):
    pool = {q: R["pipeline", p].get(q, (None, ""))[0] for q in aliases(p).values()}; best = min((v for v in pool.values() if v is not None), default=np.inf); line = {"problem": p, "pool": best}
    for k in ("none", "ab", "abc"):
        c = json.loads((W/f"runs/auto_layer_c_v2/selection/original24/{p}__{k}.json").read_text())["selection"]["selected_candidate_id"]; line[k] = pool.get(aliases(p).get(c)); line[k] = np.inf if line[k] is None else line[k]
    for m in ("gpt41", "gpt55"):
        v = [x for x, _ in R[m, p].values() if x is not None and np.isfinite(x)]; line[m] = float(np.median(v)) if v else None; line[m+"_n"] = len(v); line[m+"_old"] = num(t[4 if m == "gpt41" else 5])
    out.append(line)
    for k in ("pool", "none", "ab", "abc", "gpt41", "gpt55"): cnt[k] += line[k] is not None and line[k] <= 1e-2
    for m in ("gpt41", "gpt55"):
        if line[m] is not None: a, b = line["abc"], line[m]; wtl[m][0 if a < b else 1 if a == b else 2] += 1
    f = lambda v: "--" if v is None else f"{v:.2e}"
    print(f"{p[:38]:38s} pool {f(best)} none {f(line['none'])} ab {f(line['ab'])} abc {f(line['abc'])} | 4.1 {f(line['gpt41'])} ({line['gpt41_n']}/3) was {f(line['gpt41_old'])} | 5.5 {f(line['gpt55'])} ({line['gpt55_n']}/3) was {f(line['gpt55_old'])}")
print(dict(cnt), dict(wtl)); json.dump(out, open(W/"runs/rescore_20261230/table.json", "w"), indent=1)
