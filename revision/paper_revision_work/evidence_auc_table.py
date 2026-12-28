"""AUC table of section 3.3: every type of evidence, automatic layer C, matched one-shot pools. Local."""
import json, warnings, numpy as np
from concurrent.futures import ProcessPoolExecutor
import auto_selector as a
from post_run_analysis import stratified_auc, spearman
from evidence_auc_auto import S, num
KINDS = ("residual", "agreement", "sc_diff", "sc_est", "boundary")
def one(job):
    warnings.simplefilter("ignore"); pool, problem, trial = job
    cands, _ = a.load_pool(a.archive_of(S, *job)); new = json.loads(a.evidence_path(*job).read_text())["evidence"]; rows = []
    for name, run, *_ in cands:
        if name not in new: continue
        try: r = a.runner.score(problem, run / "solver_output.npz"); ok, err = bool(r["passed"]), num(r["relative_l2"])
        except (ValueError, KeyError, OSError): ok, err = False, None
        A = new[name]["numerical_diagnostics"]["available"]; c = A.get("public_problem_checks", {}); sc = A.get("self_convergence", {})
        top = lambda v: max(v) if v and None not in v else None
        rows.append({"pool": pool, "problem": problem, "trial": trial, "pass": ok, "err": err,
            "residual": top([num(v["term_balanced_relative_residual"]) for v in c.get("pde_residual", {}).values()]),
            "boundary": top([num(v) for v in c.get("boundary_conditions", {}).values()]),
            "agreement": num((A.get("cross_candidate_agreement") or {}).get("median_relative_difference_to_others")),
            "sc_diff": num(sc.get("relative_difference_fine_vs_middle")), "sc_est": num(sc.get("estimated_relative_discretization_error_of_base"))})
    return rows
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as p: rows = [r for g in p.map(one, a.panel_jobs(S), chunksize=4) for r in g]
    json.dump(rows, open("tables/evidence_auc_table.json", "w"))
    G = {"multi": ["multi"], "one_shot": ["one_shot"], "ablations": ["no_planner_guidance", "no_deterministic_gate", "no_selector_guidance"]}; G["all"] = sum(G.values(), [])
    for g, pools in G.items():
        sub = [r for r in rows if r["pool"] in pools]; print(g, len(sub), sum(r["pass"] for r in sub))
        for k in KINDS:
            v = [r for r in sub if r[k] is not None]; auc, m = stratified_auc(v, k); rho = []
            for q in sorted({r["problem"] for r in v}):
                z = [r for r in v if r["problem"] == q and r["err"] is not None]
                if len(z) > 9: rho.append(spearman(np.log10([r[k] + 1e-300 for r in z]), np.log10([r["err"] + 1e-300 for r in z])))
            print(f"   {k:10s} {auc:.3f} n={len(v)}  median rho {np.nanmedian(rho):.2f}")
