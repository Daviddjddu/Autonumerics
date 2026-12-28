"""R1.6 sensitivity of the V1 deterministic plan gate, measured on what the gate actually controls.

In V1 the weighted rule score is used only to *reject* plans (verdict == "reject"); the plans that are
executed are the top-5 non-rejected plans ordered by the LLM plan-scorer score (runner_single_prob.py
and runner_ablation_study.py). The accept cutoff (82) only switches the label accept vs.
accept_with_modification and never changes which plans run. So the quantity to perturb is the
dispatch set, not a rule-score ranking.

For each of the 43 frozen stability-ablation baseline pools this script
  1. recomputes the five component scores' weighted total and the reject verdict under a new
     configuration (weights, severe-component floor, reject cutoff),
  2. re-applies V1's dispatch rule with the archived LLM scores held fixed,
  3. compares the dispatch set with the archived one, and
  4. for dispatched plans that were executed in V1, uses their recorded relative L2 error
     (pass = error <= 1e-2) to ask whether every originally passing dispatched plan stays dispatched.
Plans that would newly enter the dispatch set were never executed: their quality is reported as
unmeasured, never imputed. LLM scores are held fixed although the V1 scorer saw the gate verdicts
(first-order counterfactual; stated as a limitation).

No API calls. Writes tables/gate_sensitivity_*.csv and a JSON summary.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
FROZEN = WORK.parent / "AutoNumerics_V1/release/results/paper_result_0711"
NAMES = ("stability_score", "geometry_score", "resolution_score", "cost_score", "operator_compatibility_score")
BASE_W = np.array([.35, .20, .20, .15, .10])
BASE_SEVERE, BASE_REJECT = 45, 50
TOP_K = 5
PASS = 1e-2


def load_pools():
    pools = []
    for case in ("original24_stability_ablation", "hard25_stability_ablation"):
        for path in sorted((FROZEN / case / "baseline").rglob("plan_evaluations.json")):
            directory = path.parent
            evaluations = json.loads(path.read_text())
            if not (isinstance(evaluations, list) and evaluations
                    and all(all(name in row for name in NAMES) for row in evaluations)):
                continue
            scored = {row["plan_id"]: row.get("score") for row in json.loads((directory / "plans_scored.json").read_text())
                      if isinstance(row, dict) and "plan_id" in row}
            executed = {}
            for row in json.loads((directory / "evaluated_plans.json").read_text()):
                error = (row.get("metrics") or {}).get("l2_error")
                executed[row["plan_id"]] = None if error is None else float(error)
            pools.append({"subset": case.split("_")[0], "problem": directory.name,
                          "ids": [row["plan_id"] for row in evaluations],
                          "scores": np.array([[row[name] for name in NAMES] for row in evaluations], float),
                          "labels": [row.get("verdict") for row in evaluations],
                          "llm": [scored.get(row["plan_id"]) for row in evaluations],
                          "executed": executed})
    return pools


def dispatch(pool, weights, severe, reject):
    """V1 rule: reject if a stability/geometry/operator component < severe or weighted total < reject;
    then top-K non-rejected plans by LLM score (stable sort, None last); all rejected -> fall back to all."""
    scores = pool["scores"]
    totals = np.round(scores @ weights, 2)
    rejected = (np.minimum.reduce([scores[:, 0], scores[:, 1], scores[:, 4]]) < severe) | (totals < reject)
    order = sorted(range(len(pool["ids"])), key=lambda i: (pool["llm"][i] is not None, pool["llm"][i] or -1),
                   reverse=True)
    surviving = [i for i in order if not rejected[i]]
    fallback = not surviving
    chosen = (order if fallback else surviving)[:TOP_K]
    return {pool["ids"][i] for i in chosen}, int(rejected.sum()), fallback


def evaluate(pools, baseline, weights, severe, reject):
    changed = sym = rejected_total = fallbacks = unmeasured = 0
    kept_pass = lost_pass = pools_with_pass = 0
    for pool, base in zip(pools, baseline):
        chosen, rejected, fallback = dispatch(pool, weights, severe, reject)
        rejected_total += rejected
        fallbacks += fallback
        if chosen != base:
            changed += 1
            sym += len(chosen ^ base)
        unmeasured += len(chosen - set(pool["executed"]))
        passing = {pid for pid in base if (pool["executed"].get(pid) is not None and pool["executed"][pid] <= PASS)}
        if passing:
            pools_with_pass += 1
            if passing & chosen:
                kept_pass += 1
            else:
                lost_pass += 1
    candidates = sum(len(pool["ids"]) for pool in pools)
    return {"reject_rate": rejected_total / candidates, "fallback_pools": fallbacks,
            "dispatch_changed_pools": changed, "dispatch_changed_frac": changed / len(pools),
            "mean_symmetric_difference": sym / len(pools),
            "unmeasured_dispatched_plans": unmeasured,
            "pools_with_passing_dispatched_plan": pools_with_pass,
            "pools_losing_all_known_passing_plans": lost_pass}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    pools = load_pools()

    # Check 1: the reimplemented rule reproduces the archived verdicts and dispatch sets exactly.
    baseline = []
    verdict_mismatch = dispatch_mismatch = 0
    for pool in pools:
        chosen, _, _ = dispatch(pool, BASE_W, BASE_SEVERE, BASE_REJECT)
        baseline.append(chosen)
        totals = np.round(pool["scores"] @ BASE_W, 2)
        severe = np.minimum.reduce([pool["scores"][:, 0], pool["scores"][:, 1], pool["scores"][:, 4]]) < BASE_SEVERE
        verdict_mismatch += sum((label == "reject") != bool(s or t < BASE_REJECT)
                                for label, s, t in zip(pool["labels"], severe, totals))
        dispatch_mismatch += chosen != set(pool["executed"])
    print(f"pools={len(pools)} candidates={sum(len(p['ids']) for p in pools)} "
          f"verdict mismatches={verdict_mismatch} dispatch mismatches vs archive={dispatch_mismatch}")

    rows = [{"kind": "baseline", "parameter": "-", "value": "-", **evaluate(pools, baseline, BASE_W, BASE_SEVERE, BASE_REJECT)}]
    for i, name in enumerate(NAMES):
        for factor in (0, .5, .75, 1.25, 1.5, 2, 3):
            weights = BASE_W.copy()
            weights[i] *= factor
            weights *= BASE_W.sum() / weights.sum()
            rows.append({"kind": "weight", "parameter": name, "value": factor,
                         **evaluate(pools, baseline, weights, BASE_SEVERE, BASE_REJECT)})
    for value in range(30, 95, 5):
        rows.append({"kind": "threshold", "parameter": "reject_cutoff", "value": value,
                     **evaluate(pools, baseline, BASE_W, BASE_SEVERE, value)})
    for value in range(25, 95, 5):
        rows.append({"kind": "threshold", "parameter": "severe_floor", "value": value,
                     **evaluate(pools, baseline, BASE_W, value, BASE_REJECT)})
    write(WORK / "tables/gate_sensitivity_sweep.csv", rows)

    rng = np.random.default_rng(args.seed)
    random_rows = []
    for concentration in (100, 20, 5):
        for _ in range(args.samples):
            weights = rng.dirichlet(concentration * BASE_W)
            severe = rng.uniform(35, 55)
            reject = rng.uniform(40, 60)
            random_rows.append({"concentration": concentration, "severe": severe, "reject": reject,
                                "weights": json.dumps(np.round(weights, 4).tolist()),
                                **evaluate(pools, baseline, weights, severe, reject)})
    write(WORK / "tables/gate_sensitivity_dirichlet.csv", random_rows)

    summary = {"pools": len(pools), "verdict_mismatch": verdict_mismatch, "dispatch_mismatch": dispatch_mismatch}
    for concentration in (100, 20, 5):
        subset = [row for row in random_rows if row["concentration"] == concentration]
        changed = np.array([row["dispatch_changed_frac"] for row in subset])
        lost = np.array([row["pools_losing_all_known_passing_plans"] for row in subset])
        summary[f"dirichlet_{concentration}"] = {
            "samples": len(subset),
            "dispatch_changed_frac_median": float(np.median(changed)),
            "dispatch_changed_frac_p95": float(np.percentile(changed, 95)),
            "share_samples_no_change": float(np.mean(changed == 0)),
            "pools_losing_all_known_passing_max": int(lost.max()),
            "share_samples_losing_any": float(np.mean(lost > 0))}
    (WORK / "tables/gate_sensitivity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
