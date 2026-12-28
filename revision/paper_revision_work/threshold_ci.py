"""Pass-rate differences with problem-stratified bootstrap 95% CIs at tau = 1e-2 and 1e-3 (no API calls).

Reads tables/secondary/per_trial_secondary.csv; writes tables/secondary/threshold_ci.json.
"""
import collections, csv, json
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parent
RNG = np.random.default_rng(1)


def main():
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(WORK / "tables/secondary/per_trial_secondary.csv")):
        if r["phase"] == "main":
            ok = r["valid"] == "True" and r["primary_error"]
            data[r["condition"]][r["problem"]].append(float(r["primary_error"]) if ok else np.inf)
    out = {}
    for tau in (1e-2, 1e-3):
        row = {c: float(np.mean([e <= tau for v in d.values() for e in v])) for c, d in data.items()}
        for a, b in (("multi_full", "single_agent"), ("one_shot_bok", "multi_full")):
            probs, draws, point = sorted(data[a]), np.zeros(10000), 0.0
            for p in probs:
                for cond, sign in ((a, 1), (b, -1)):
                    hit = (np.array(data[cond][p]) <= tau).astype(float)
                    point += sign * hit.mean() / len(probs)
                    draws += sign * RNG.choice(hit, (10000, len(hit))).mean(1) / len(probs)
            row[f"{a}-{b}"] = {"diff": float(point), "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}
        out[f"{tau:g}"] = row
    (WORK / "tables/secondary/threshold_ci.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["0.001"]))


if __name__ == "__main__":
    main()
