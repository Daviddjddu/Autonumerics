"""Offline analyses of the 2026-12-20 server runs (R1.3, R1.5, R1.6). No API calls.

1. Score every executed candidate with the private scorer (case_protocol.score); Stefan error = max(L2, interface).
2. Selection: per trial, does any candidate pass (oracle) and did the blind selector pick a passing one.
3. R1.3: rank association between public residual / self-convergence evidence and true error, within problem.
4. R1.6 (1) dispatch robustness on the new multi-agent pools (gate_sensitivity.dispatch, LLM scores recovered
   from api_responses.jsonl stage plan_scorer); (2) calibration of rule components and LLM score vs plan pass;
   (3) ablations vs multi_full, problem-stratified, bootstrap CI.
5. R1.5: arm Pareto points and a one-shot prefix truncated at the multi-agent's actual token use.
Writes tables/post_run/*.csv and summary.json.
"""

import argparse
import csv
import os
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from case_protocol import score
import gate_sensitivity as gs

WORK = Path(__file__).resolve().parent
PASS = 1e-2
RNG = np.random.default_rng(20261220)


def true_error(problem, npz):
    try:
        ev = score(problem, npz)
    except Exception as error:  # invalid output counts as failed, error unknown
        return {"err": None, "pass": False, "invalid": str(error)[:120]}
    err = float(ev["relative_l2"])
    if ev.get("relative_interface_error") is not None:
        err = max(err, float(ev["relative_interface_error"]))
    return {"err": err, "pass": bool(ev["passed"]), "invalid": ""}


def _score_job(args):
    problem, path = args
    return path, true_error(problem, Path(path))


def num(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) and np.isfinite(d) else None


def candidate_dir(attempt, cid):
    if cid.startswith("sample_"):
        return attempt / cid
    dense = sorted(attempt.glob(f"{cid}_r*_dense_*"), key=lambda p: (int(re.search(r"_r(\d+)_", p.name)[1]),
                                                                    int(p.name.rsplit("_", 1)[1])))
    ok = [d for d in dense if json.loads((d / "execution.json").read_text()).get("status") == "succeeded"]
    return ok[-1] if ok else None


def evidence_row(av):
    sc = av.get("self_convergence", {})
    pc = av.get("public_problem_checks", {})
    bcs = [v for v in (pc.get("boundary_conditions") or {}).values() if isinstance(v, (int, float))]
    return {
        "time_residual": num(av, "time_direction_pde_residual", "term_balanced_relative_residual"),
        "steady_residual": num(pc, "steady_pde_residual", "term_balanced_relative_residual"),
        "self_conv_est": num(sc, "estimated_relative_discretization_error_of_base"),
        "self_conv_diff": num(sc, "relative_difference_fine_vs_middle"),
        "agreement_median": num(av, "cross_candidate_agreement", "median_relative_difference_to_others"),
        "bc_mismatch": max(bcs) if bcs else None,
    }


def auc(pos, neg):
    """P(score of a passing candidate < score of a failing one): lower evidence value = better."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return None, 0
    less = (pos[:, None] < neg[None, :]).sum() + .5 * (pos[:, None] == neg[None, :]).sum()
    return float(less / (len(pos) * len(neg))), len(pos) * len(neg)


def spearman(x, y):
    if len(x) < 4:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c) if np.isfinite(c) else None


def stratified_auc(rows, key, label="pass", lower_better=True):
    """Pairs only within a problem; pooled over problems (weighted by pair count)."""
    total = pairs = 0.0
    for prob in {r["problem"] for r in rows}:
        sub = [r for r in rows if r["problem"] == prob and r[key] is not None]
        s = [(r[key] if lower_better else -r[key]) for r in sub]
        a, n = auc([v for v, r in zip(s, sub) if r[label]], [v for v, r in zip(s, sub) if not r[label]])
        if a is not None:
            total += a * n
            pairs += n
    return (total / pairs if pairs else None), int(pairs)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def llm_scores(attempt):
    for line in (attempt / "api_responses.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d.get("stage") != "plan_scorer":
            continue
        text = d["content"]
        m = re.search(r"\[.*\]", text, re.S)
        try:
            rows = json.loads(m[0] if m else text)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(rows, dict):
            rows = next((v for v in rows.values() if isinstance(v, list)), [])
        return {r["plan_id"]: r.get("score") for r in rows if isinstance(r, dict) and "plan_id" in r}
    return {}


def boot_diff(a_by_prob, b_by_prob, n=10000):
    """Problem-stratified difference in pass rate (a - b): mean over problems; resample trials within problem."""
    probs = sorted(set(a_by_prob) & set(b_by_prob))
    point = np.mean([np.mean(a_by_prob[p]) - np.mean(b_by_prob[p]) for p in probs])
    draws = []
    for _ in range(n):
        draws.append(np.mean([RNG.choice(a_by_prob[p], len(a_by_prob[p])).mean()
                              - RNG.choice(b_by_prob[p], len(b_by_prob[p])).mean() for p in probs]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi), probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=WORK.parent / "server_results_20261220/paper_revision_work")
    ap.add_argument("--out", type=Path, default=WORK / "tables/post_run")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    runs = args.root / "runs/realtime"
    trials = list(csv.DictReader(open(args.root / "tables/realtime/per_trial.csv")))
    summary = {}

    # ---- 1. collect candidates and score them
    cands, todo, oneshot = [], [], {}
    for t in trials:
        attempt = sorted((runs / t["job_id"]).glob("attempt_*"))[-1]
        t["_attempt"] = attempt
        lock = attempt / "selection_lock.json"
        t["_selected"] = json.loads(lock.read_text())["solver"].split("/")[0] if lock.exists() else None
        ev_file = attempt / "selection_evidence.json"
        if ev_file.exists():
            for cid, ev in json.loads(ev_file.read_text())["evidence"].items():
                d = candidate_dir(attempt, cid)
                if d is None:
                    continue
                row = {"job_id": t["job_id"], "phase": t["phase"], "problem": t["problem_id"],
                       "condition": t["condition"], "trial": int(t["trial"]), "candidate": cid,
                       "dir": str(d), "selected": d.name == t["_selected"],
                       **evidence_row(ev["numerical_diagnostics"]["available"])}
                cands.append(row)
                todo.append((t["problem_id"], str(d / "solver_output.npz")))
        if t["condition"] == "one_shot_bok":
            info = json.loads((attempt / "one_shot_samples.json").read_text())
            oneshot[t["job_id"]] = info
            for s in info["succeeded"]:
                todo.append((t["problem_id"], str(attempt / s / "solver_output.npz")))
    todo = sorted(set(todo))
    with ProcessPoolExecutor(args.jobs) as pool:
        scored = dict(pool.map(_score_job, todo, chunksize=16))
    for r in cands:
        r.update(scored[str(Path(r["dir"]) / "solver_output.npz")])
        r["dir"] = os.path.relpath(r["dir"], WORK.parent)  # relative to the workspace root: no absolute paths
    write(args.out / "candidates.csv", cands)

    # sanity: the selected candidate's recomputed pass equals the trial's recorded status
    by_job = defaultdict(list)
    for r in cands:
        by_job[r["job_id"]].append(r)
    mismatch = []
    for t in trials:
        sel = [r for r in by_job[t["job_id"]] if r["selected"]]
        if sel and sel[0]["pass"] != (t["status"] == "pass"):
            mismatch.append(t["job_id"])
    summary["selected_rescore_mismatches"] = mismatch

    # ---- 2. selection regret
    sel_rows = []
    for t in trials:
        rs = by_job[t["job_id"]]
        if not rs:
            continue
        sel_rows.append({"job_id": t["job_id"], "phase": t["phase"], "problem": t["problem_id"],
                         "condition": t["condition"], "n_candidates": len(rs),
                         "n_passing": sum(r["pass"] for r in rs), "oracle_pass": any(r["pass"] for r in rs),
                         "selected_pass": t["status"] == "pass", "status": t["status"]})
    write(args.out / "selection.csv", sel_rows)
    sel_sum = {}
    for cond in sorted({r["condition"] for r in sel_rows}):
        rs = [r for r in sel_rows if r["condition"] == cond]
        o = [r for r in rs if r["oracle_pass"]]
        sel_sum[cond] = {"trials_with_candidates": len(rs), "oracle_pass": len(o),
                         "selected_pass_given_oracle": sum(r["selected_pass"] for r in o),
                         "missed": [r["job_id"] for r in o if not r["selected_pass"]],
                         "all_candidates_pass": sum(r["n_passing"] == r["n_candidates"] for r in rs),
                         "mixed_pools": sum(0 < r["n_passing"] < r["n_candidates"] for r in rs)}
    summary["selection"] = sel_sum

    # ---- 3. R1.3 evidence vs true error (candidates with a measured error)
    valid = [r for r in cands if r["err"] is not None]
    for r in valid:
        r["residual"] = r["time_residual"] if r["time_residual"] is not None else r["steady_residual"]
    ev_rows = []
    for key in ("residual", "self_conv_est", "self_conv_diff", "agreement_median", "bc_mismatch"):
        a, n = stratified_auc(valid, key)
        rhos = {}
        for prob in sorted({r["problem"] for r in valid}):
            sub = [r for r in valid if r["problem"] == prob and r[key] is not None and r["err"] > 0]
            rho = spearman(np.log10([r[key] + 1e-300 for r in sub]), np.log10([r["err"] for r in sub]))
            if rho is not None:
                rhos[prob] = (round(rho, 3), len(sub))
        ev_rows.append({"evidence": key, "n_candidates": sum(r[key] is not None for r in valid),
                        "within_problem_auc_pass": None if a is None else round(a, 3), "auc_pairs": n,
                        "median_within_problem_spearman": (round(float(np.median([v[0] for v in rhos.values()])), 3)
                                                           if rhos else None),
                        "per_problem_spearman": json.dumps(rhos)})
    write(args.out / "evidence_vs_error.csv", ev_rows)
    summary["evidence_vs_error"] = {r["evidence"]: {k: r[k] for k in ("n_candidates", "within_problem_auc_pass",
                                    "median_within_problem_spearman")} for r in ev_rows}

    # ---- 4. R1.6 (1) dispatch robustness + (2) calibration on the new multi-agent pools
    pools, plan_rows = [], []
    for t in trials:
        if t["condition"] in ("single_agent", "one_shot_bok") or not (t["_attempt"] / "plans.json").exists():
            continue
        p = json.loads((t["_attempt"] / "plans.json").read_text())
        evals = p["plan_evaluations"]
        if not evals:
            continue
        llm = llm_scores(t["_attempt"])
        cand = {r["candidate"]: r for r in by_job[t["job_id"]]}
        ids = [e["plan_id"] for e in evals]
        for e in evals:
            c = cand.get(e["plan_id"])
            plan_rows.append({"job_id": t["job_id"], "problem": t["problem_id"], "condition": t["condition"],
                              "plan_id": e["plan_id"], "dispatched": e["plan_id"] in p["dispatched"],
                              "verdict": e["verdict"], "total": e["total_score"],
                              **{n: e[n] for n in gs.NAMES}, "llm_score": llm.get(e["plan_id"]),
                              "executed_ok": c is not None, "err": c["err"] if c else None,
                              "pass": bool(c and c["pass"])})
        if p.get("gate_enabled", True):
            pools.append({"problem": t["problem_id"], "ids": ids,
                          "scores": np.array([[e[n] for n in gs.NAMES] for e in evals], float),
                          "labels": [e["verdict"] for e in evals], "llm": [llm.get(i) for i in ids],
                          "executed": {i: cand[i]["err"] for i in ids if i in cand and cand[i]["err"] is not None},
                          "recorded": set(p["dispatched"])})
    write(args.out / "plans.csv", plan_rows)
    base = [gs.dispatch(pl, gs.BASE_W, 45, 50)[0] for pl in pools]
    summary["dispatch_reproduction"] = {"pools": len(pools),
                                        "mismatches": sum(b != pl["recorded"] for b, pl in zip(base, pools))}
    sweep = []
    for i, name in enumerate(gs.NAMES):
        for f in (0, .5, .75, 1.25, 1.5, 2, 3):
            w = gs.BASE_W.copy(); w[i] *= f; w /= w.sum()
            sweep.append({"kind": "weight", "param": name, "value": f, **gs.evaluate(pools, base, w, 45, 50)})
    for c in range(30, 95, 5):
        sweep.append({"kind": "reject_cutoff", "param": "total", "value": c, **gs.evaluate(pools, base, gs.BASE_W, 45, c)})
    for s in range(25, 95, 5):
        sweep.append({"kind": "severe_floor", "param": "components", "value": s, **gs.evaluate(pools, base, gs.BASE_W, s, 50)})
    dir_changed = {}
    for conc in (100, 20, 5):
        ch = [gs.evaluate(pools, base, RNG.dirichlet(gs.BASE_W * conc), 45, 50)["dispatch_changed_pools"]
              for _ in range(2000)]
        dir_changed[conc] = {"samples": 2000, "frac_samples_any_change": float(np.mean(np.array(ch) > 0)),
                             "max_pools_changed": int(max(ch))}
    write(args.out / "dispatch_sweep.csv", sweep)
    summary["dispatch_sweep"] = {
        "max_pools_changed_weight_x0_3": max(r["dispatch_changed_pools"] for r in sweep if r["kind"] == "weight"),
        "pools_losing_all_passing_any_setting": max(r["pools_losing_all_known_passing_plans"] for r in sweep),
        "reject_cutoff_first_change": next((r["value"] for r in sweep if r["kind"] == "reject_cutoff"
                                            and r["dispatch_changed_pools"] and r["value"] > 50), None),
        "severe_floor_first_change": next((r["value"] for r in sweep if r["kind"] == "severe_floor"
                                           and r["dispatch_changed_pools"] and r["value"] > 45), None),
        "dirichlet": dir_changed,
        "baseline_reject_rate": float(np.mean([l == "reject" for pl in pools for l in pl["labels"]])),
    }
    executed = [r for r in plan_rows if r["executed_ok"] and r["err"] is not None]
    cal = {}
    for key in ("total", *gs.NAMES, "llm_score"):
        rows = [dict(r, problem=r["problem"]) for r in executed if r[key] is not None]
        a, n = stratified_auc(rows, key, lower_better=False)
        cal[key] = {"within_problem_auc_pass": None if a is None else round(a, 3), "pairs": n,
                    "n_plans": len(rows), "distinct_values": len({r[key] for r in rows})}
    summary["plan_score_calibration"] = cal

    # ---- 4 (3) ablations vs multi_full, problem-stratified bootstrap
    by = defaultdict(lambda: defaultdict(list))
    for t in trials:
        by[t["condition"]][t["problem_id"]].append(1.0 if t["status"] == "pass" else 0.0)
    abl = {}
    for cond in ("no_planner_guidance", "no_deterministic_gate", "no_selector_guidance"):
        d, lo, hi, probs = boot_diff({p: np.array(v) for p, v in by[cond].items()},
                                     {p: np.array(v) for p, v in by["multi_full"].items()})
        abl[cond] = {"problems": len(probs), "pass_ablation": float(np.mean([np.mean(by[cond][p]) for p in probs])),
                     "pass_multi_full_same_problems": float(np.mean([np.mean(by["multi_full"][p]) for p in probs])),
                     "diff": round(d, 3), "ci95": [round(lo, 3), round(hi, 3)]}
    summary["ablation_vs_multi_full"] = abl
    main_by = {c: {p: np.array(v) for p, v in by[c].items()} for c in ("multi_full", "single_agent", "one_shot_bok")}
    summary["main_pairs"] = {}
    for a, b in (("multi_full", "single_agent"), ("one_shot_bok", "multi_full"), ("one_shot_bok", "single_agent")):
        d, lo, hi, _ = boot_diff(main_by[a], main_by[b])
        summary["main_pairs"][f"{a}-{b}"] = {"diff": round(d, 3), "ci95": [round(lo, 3), round(hi, 3)]}

    # ---- 5. R1.5 Pareto + one-shot prefix at multi-agent token use
    pareto = []
    for cond in ("multi_full", "single_agent", "one_shot_bok"):
        rs = [t for t in trials if t["phase"] == "main" and t["condition"] == cond]
        tok = np.array([float(t["token_total"]) for t in rs])
        pareto.append({"condition": cond, "trials": len(rs), "pass_rate": np.mean([t["status"] == "pass" for t in rs]),
                       "mean_tokens": tok.mean(), "median_tokens": float(np.median(tok)),
                       "mean_cost_usd": np.mean([float(t["estimated_cost_usd"]) for t in rs])})
    multi_tok = defaultdict(list)
    for t in trials:
        if t["phase"] == "main" and t["condition"] == "multi_full":
            multi_tok[t["problem_id"]].append(float(t["token_total"]))
    prefix_rows = []
    for t in trials:
        if t["condition"] != "one_shot_bok":
            continue
        info = oneshot[t["job_id"]]
        budget = float(np.median(multi_tok[t["problem_id"]]))
        cum, ok, passing = 0, [], []
        for k, tok in enumerate(info["sample_tokens"], 1):
            cum += tok
            if cum > budget:
                break
            sid = f"sample_{k:02d}"
            if sid in info["succeeded"]:
                res = scored[str(t["_attempt"] / sid / "solver_output.npz")]
                ok.append(sid)
                passing.append(res["pass"])
        prefix_rows.append({"job_id": t["job_id"], "problem": t["problem_id"], "budget_tokens": budget,
                            "samples_in_prefix": k - (cum > budget), "succeeded_in_prefix": len(ok),
                            "oracle_pass": any(passing), "first_success_pass": bool(passing and passing[0]),
                            "random_success_pass": float(np.mean(passing)) if passing else 0.0,
                            "full_run_pass": t["status"] == "pass"})
    write(args.out / "oneshot_prefix.csv", prefix_rows)
    n = len(prefix_rows)
    summary["oneshot_prefix_at_multi_median_tokens"] = {
        "trials": n, "note": "generation tokens only; blind-selection calls not counted (favours one-shot)",
        "oracle_pass_rate": sum(r["oracle_pass"] for r in prefix_rows) / n,
        "first_success_pass_rate": sum(r["first_success_pass"] for r in prefix_rows) / n,
        "random_success_pass_rate": sum(r["random_success_pass"] for r in prefix_rows) / n,
        "full_run_pass_rate": sum(r["full_run_pass"] for r in prefix_rows) / n,
        "median_samples_in_prefix": float(np.median([r["samples_in_prefix"] for r in prefix_rows]))}
    multi_oracle = [r for r in sel_rows if r["condition"] == "multi_full" and r["phase"] == "main"]
    summary["multi_full_oracle_pass_rate"] = sum(r["oracle_pass"] for r in multi_oracle) / 120
    write(args.out / "pareto.csv", pareto)
    summary["pareto"] = pareto
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
