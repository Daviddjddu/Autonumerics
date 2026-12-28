"""Small statistics reported in the revision that post_run_analysis.py does not write. No API calls.

- tables/post_run/evidence_auc_by_system.json  within-problem AUC of each evidence type, by system (Table 2)
- tables/post_run/ablation_fisher.json         Fisher exact tests, ablations vs full system (Table 9)
- tables/post_run/table2_wtl_blind.json        historical direct-API comparison recomputed with the
                                                blind-selected candidate (Section 3.6, Table 5, Appendix C)
"""

import argparse
import csv
import json
from pathlib import Path

from scipy.stats import fisher_exact

from post_run_analysis import stratified_auc

WORK = Path(__file__).resolve().parent
EVIDENCE = ("residual", "agreement_median", "self_conv_diff", "self_conv_est", "bc_mismatch")


def evidence_auc(out):
    rows = []
    for r in csv.DictReader(open(out / "candidates.csv")):
        if r["err"] in ("", None):
            continue
        d = {"problem": r["problem"], "condition": r["condition"], "pass": r["pass"] == "True"}
        for k in ("time_residual", "steady_residual", "self_conv_est", "self_conv_diff", "agreement_median",
                  "bc_mismatch"):
            d[k] = float(r[k]) if r[k] not in ("", None) else None
        d["residual"] = d["time_residual"] if d["time_residual"] is not None else d["steady_residual"]
        rows.append(d)
    groups = (("multi_full", lambda r: r["condition"] == "multi_full"),
              ("one_shot_bok", lambda r: r["condition"] == "one_shot_bok"),
              ("ablations", lambda r: r["condition"] not in ("multi_full", "one_shot_bok")),
              ("all", lambda r: True))
    result = []
    for name, keep in groups:
        sub = [r for r in rows if keep(r)]
        line = {"group": name, "n": len(sub)}
        for k in EVIDENCE:
            auc, pairs = stratified_auc(sub, k)
            line[k] = None if auc is None else round(auc, 3)
            line[k + "_pairs"] = pairs
        result.append(line)
    json.dump(result, open(out / "evidence_auc_by_system.json", "w"), indent=1)


def ablation_fisher(root, out):
    trials = list(csv.DictReader(open(root / "tables/realtime/per_trial.csv")))
    problems = {r["problem_id"] for r in trials if r["phase"] == "ablation"}
    multi = [r for r in trials if r["condition"] == "multi_full" and r["problem_id"] in problems]
    multi3 = [r for r in multi if int(r["trial"]) <= 3]
    result = {}
    for condition in ("no_planner_guidance", "no_deterministic_gate", "no_selector_guidance"):
        ablation = [r for r in trials if r["condition"] == condition]
        passed = sum(r["status"] == "pass" for r in ablation)
        for label, reference in (("vs_multi_all10", multi), ("vs_multi_trials1to3", multi3)):
            ref_passed = sum(r["status"] == "pass" for r in reference)
            _, p = fisher_exact([[passed, len(ablation) - passed], [ref_passed, len(reference) - ref_passed]])
            result[f"{condition}_{label}"] = {"ablation": f"{passed}/{len(ablation)}",
                                              "multi": f"{ref_passed}/{len(reference)}", "p_two_sided": round(p, 3)}
    json.dump(result, open(out / "ablation_fisher.json", "w"), indent=1)


def historical_wtl(frozen, out):
    summary = json.load(open(frozen / "residual_evaluation/tables/summary_tables.json"))
    blind = {r["problem_id"]: r for r in csv.DictReader(
        open(frozen / "blind_evaluator/comparisons/oracle_selection/per_problem_comparison.csv"))
        if r["candidate_pool_scope"] == "main"}
    counts = {m: {"autonumerics_lower": 0, "direct_lower": 0, "ties": 0, "valid": 0} for m in ("gpt-4.1", "gpt-5.5")}
    quality_pass = 0
    for row in summary["direct_gpt"]["rows"]:
        b = blind[row["problem_id"]]
        value = float(b["blind_selected_metric_value"]) if b["blind_selected_metric_value"] not in ("", None) else None
        quality_pass += value is not None and value <= 0.01
        for model in counts:
            direct = row["direct"][model]["median_diagnostic"]
            if direct is None or value is None:
                continue
            c = counts[model]
            c["valid"] += 1
            delta = value - float(direct)
            if delta < -1e-12:
                c["autonumerics_lower"] += 1
            elif delta > 1e-12:
                c["direct_lower"] += 1
            else:
                c["ties"] += 1
    json.dump({"blind_quality_pass": quality_pass, "wtl_blind": counts,
               "wtl_oracle_published": summary["direct_gpt"]["comparison_counts_on_valid_direct_results"]},
              open(out / "table2_wtl_blind.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=WORK.parent / "server_results_20261220/paper_revision_work")
    ap.add_argument("--frozen", type=Path, default=WORK.parent / "AutoNumerics_V1/release/results/paper_result_0711")
    ap.add_argument("--out", type=Path, default=WORK / "tables/post_run")
    args = ap.parse_args()
    evidence_auc(args.out)
    ablation_fisher(args.root, args.out)
    historical_wtl(args.frozen, args.out)


if __name__ == "__main__":
    main()
